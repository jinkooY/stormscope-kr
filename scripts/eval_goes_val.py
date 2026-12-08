"""Evaluate fine-tuned StormScopeGOES (kr_v1) vs US zero-shot baseline (us_shift) on val/test shards."""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import torch

from stormscope_kr.config import load_config
from stormscope_kr.contracts import GOES_VARS
from stormscope_kr.data.dataset import StormScopeShardDataset
from stormscope_kr.model.coord_norm import (
    build_goes_condition,
    denormalize_goes,
    normalize_goes,
    resolve_batch_invariants,
    resolve_batch_t0_utc,
    resolve_batch_valid_masks,
)
from stormscope_kr.model.flash_unwrapper import unwrap_flash_experts
from stormscope_kr.model.rocm_compat import configure_natten_backend
from stormscope_kr.train.stage_b import (
    DEFAULT_GOES_REGION_CALLS,
    _advance_timestamps,
    _sanitize_predicted_goes_for_rollout,
    build_stage_b_chain_plan,
    unroll_flash_chain_trainable,
)
from stormscope_kr.train.val_eval import _collate_single_sample


def _load_goes_experts(pkg_dir: Path, device: torch.device) -> dict[str, Any]:
    from earth2studio.models.auto import Package
    from earth2studio.models.nn.stormscope_flash import load_flash_experts
    from earth2studio.models.px import StormScopeGOES

    configure_natten_backend()
    pkg = Package("file://" + str(pkg_dir.resolve()).rstrip("/"))
    _, entry = StormScopeGOES._resolve_model_entry(pkg, "3km_10min_flash")
    stages = load_flash_experts(pkg, entry, "goes")
    raw = {s["name"]: s["model"].to(device) for s in stages}
    unwrapped = unwrap_flash_experts(raw, lora_spec=None, block_checkpointing=False)
    for mod in unwrapped.values():
        mod.eval().to(device)
    return unwrapped


@torch.no_grad()
def _eval_package(
    pkg_dir: Path,
    samples: list[dict[str, Any]],
    *,
    coord_norm_profile: str,
    n_input_frames: int,
    n_steps: int,
    device: torch.device,
    precision: str,
    seed: int = 2026,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    experts = _load_goes_experts(pkg_dir, device)
    chain_plan = build_stage_b_chain_plan(experts, region_calls=DEFAULT_GOES_REGION_CALLS)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ac = (
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        if precision == "bf16" and device.type == "cuda"
        else nullcontext()
    )

    lead_indices = {"30": 2, "60": 5, "90": 8, "120": 11}
    acc: dict[str, dict[str, list[float]]] = {
        k: {"rmse_norm": [], "vi006_rmse": [], "vi006_bias": [], "ir105_rmse_k": [], "ir105_bias_k": []}
        for k in lead_indices
    }

    for sample in samples:
        batch = _collate_single_sample(sample, device)
        goes = batch["goes"]
        goes_win = goes[:, :n_input_frames].clone()
        obs_fut = batch["goes_target"] if batch.get("goes_target") is not None else goes[:, n_input_frames:]
        steps = min(int(n_steps), int(obs_fut.shape[1]))
        lat, lon = batch["lat"], batch["lon"]
        t0_utc = resolve_batch_t0_utc(batch, batch_size=1, n_input_frames=n_input_frames)
        _, topo = resolve_batch_invariants(batch)
        _, cond_valid_mask = resolve_batch_valid_masks(batch)
        h, w = int(goes_win.shape[-2]), int(goes_win.shape[-1])
        valid_np = (
            cond_valid_mask[0].detach().cpu().numpy().astype(bool)
            if cond_valid_mask is not None
            else np.ones((h, w), dtype=bool)
        )
        if valid_np.ndim > 2:
            valid_np = valid_np[0]

        preds_phys: list[torch.Tensor] = []
        preds_norm: list[torch.Tensor] = []
        for r_step in range(steps):
            ts_step = _advance_timestamps(t0_utc, 1, minutes=r_step * 10)
            with ac:
                cond = build_goes_condition(
                    goes_win,
                    lat,
                    lon,
                    ts_step,
                    topo,
                    coord_norm_profile=coord_norm_profile,
                    conditioning_valid_mask=cond_valid_mask,
                    lat_cpu=batch.get("_lat_cpu"),
                    lon_cpu=batch.get("_lon_cpu"),
                )
                latents = torch.randn((1, 8, h, w), generator=gen, device="cpu", dtype=goes_win.dtype).to(device)
                pred_norm = unroll_flash_chain_trainable(
                    experts,
                    latents,
                    cond,
                    chain_plan=chain_plan,
                    gradient_checkpointing=False,
                )
            pred_phys = _sanitize_predicted_goes_for_rollout(denormalize_goes(pred_norm.float()), cond_valid_mask)
            preds_norm.append(pred_norm.float().detach().cpu()[0])
            preds_phys.append(pred_phys.detach().cpu()[0])
            goes_win = torch.cat((goes_win[:, 1:], pred_phys.unsqueeze(1)), dim=1)

        obs_cpu = obs_fut[0].float().detach().cpu()
        obs_norm_cpu = normalize_goes(obs_cpu)
        vi_idx = GOES_VARS.index("abi02c")
        ir_idx = GOES_VARS.index("abi13c")
        for lead_lbl, idx in lead_indices.items():
            if idx >= steps:
                continue
            o_p = obs_cpu[idx].numpy()
            p_p = preds_phys[idx].numpy()
            o_n = obs_norm_cpu[idx].numpy()
            p_n = preds_norm[idx].numpy()
            m = valid_np & np.isfinite(o_p).all(axis=0)
            if not m.any():
                continue
            dn = p_n[:, m] - o_n[:, m]
            acc[lead_lbl]["rmse_norm"].append(float(np.sqrt(np.mean(dn * dn))))
            dv = p_p[vi_idx, m] - o_p[vi_idx, m]
            acc[lead_lbl]["vi006_rmse"].append(float(np.sqrt(np.mean(dv * dv))))
            acc[lead_lbl]["vi006_bias"].append(float(np.mean(dv)))
            di = p_p[ir_idx, m] - o_p[ir_idx, m]
            acc[lead_lbl]["ir105_rmse_k"].append(float(np.sqrt(np.mean(di * di))))
            acc[lead_lbl]["ir105_bias_k"].append(float(np.mean(di)))

    del experts
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary: dict[str, Any] = {
        "pkg": str(pkg_dir),
        "coord_norm": coord_norm_profile,
        "n_cases": len(samples),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "leads": {},
    }
    for lead_lbl, metrics in acc.items():
        summary["leads"][lead_lbl] = {
            k: round(float(np.mean(v)), 5) if v else None for k, v in metrics.items()
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate StormScopeGOES package on val/test shards.")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--pkg", required=True, type=Path, help="Fine-tuned GOES package dir.")
    ap.add_argument("--us-baseline-pkg", default=None, type=Path, help="Optional US baseline package dir.")
    ap.add_argument("--shards-dir", required=True, type=Path)
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-cases", type=int, default=18)
    ap.add_argument("--out-json", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", default="bf16")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    ds = StormScopeShardDataset(
        args.shards_dir,
        split=args.split,
        n_input_frames=cfg.data.n_input_frames,
        n_target_frames=cfg.data.n_target_frames,
        coord_norm=cfg.coord_norm_profile,
    )
    # Pick 1 canonical window per episode (first window)
    seen: set[str] = set()
    samples: list[dict[str, Any]] = []
    for idx, win in enumerate(ds.windows):
        if win.episode_id in seen:
            continue
        seen.add(win.episode_id)
        samples.append(ds[idx])
        if len(samples) >= args.max_cases:
            break

    report: dict[str, Any] = {
        "config": cfg.name,
        "split": args.split,
        "n_cases": len(samples),
        "candidate_kr_v1": _eval_package(
            args.pkg,
            samples,
            coord_norm_profile=cfg.coord_norm_profile,
            n_input_frames=cfg.data.n_input_frames,
            n_steps=cfg.data.n_target_frames,
            device=device,
            precision=args.precision,
        ),
    }
    if args.us_baseline_pkg is not None:
        report["us_zeroshot"] = _eval_package(
            args.us_baseline_pkg,
            samples,
            coord_norm_profile="us_shift",
            n_input_frames=cfg.data.n_input_frames,
            n_steps=cfg.data.n_target_frames,
            device=device,
            precision=args.precision,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
