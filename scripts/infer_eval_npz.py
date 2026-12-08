"""Coupled StormScopeGOES + StormScopeMRMS 12-step batch rollout evaluator -> evaluate_gate.py .npz."""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from stormscope_kr.config import load_config
from stormscope_kr.contracts import NO_ECHO_DBZ
from stormscope_kr.data.dataset import StormScopeShardDataset
from stormscope_kr.model.coord_norm import patch_stormscope_coord_norm
from stormscope_kr.model.rocm_compat import configure_natten_backend

FLASH_MODEL_NAME = "3km_10min_flash"
LON_SHIFT_TARGET = -97.5


def graft_korean_grid(
    model: Any,
    *,
    lat: np.ndarray,
    lon_real: np.ndarray,
    lon_feat: np.ndarray,
    valid: np.ndarray,
    cond_valid: np.ndarray,
    topo: np.ndarray,
    prox: np.ndarray,
    coverage: np.ndarray | None = None,
) -> Any:
    """Re-bind StormScopeBase/MRMS/GOES static buffers onto a Korean LCC grid."""
    from earth2studio.models.nn.stormscope_flash import resolve_region

    dev = model.latitudes.device
    dt = model.latitudes.dtype
    to_t = lambda arr, d=dt: torch.as_tensor(np.ascontiguousarray(arr), dtype=d, device=dev)  # noqa: E731
    model.register_buffer("latitudes", to_t(lat))
    model.register_buffer("longitudes", to_t(np.mod(lon_feat, 360.0)))
    model._lat_cpu_copy = np.asarray(lat, dtype=np.float64)
    model._lon_cpu_copy = np.mod(np.asarray(lon_real, dtype=np.float64), 360.0)
    model.register_buffer("valid_mask", to_t(valid, torch.bool))
    model.register_buffer("conditioning_valid_mask", to_t(cond_valid, torch.bool))
    if "topo" in model._buffers:
        model.register_buffer("topo", to_t(topo, model._buffers["topo"].dtype))
    if "nexrad_proximity" in model._buffers:
        model.register_buffer("nexrad_proximity", to_t(prox, model._buffers["nexrad_proximity"].dtype))
    if coverage is not None and "mrms_coverage_mask" in model._buffers:
        model.register_buffer("mrms_coverage_mask", to_t(coverage, torch.bool))
    h, w = lat.shape
    model.y, model.x = np.arange(h), np.arange(w)
    model.region_info = resolve_region(model._lat_cpu_copy, model._lon_cpu_copy, None, 0)
    model.input_interp = None
    model.conditioning_interp = None
    if hasattr(model, "glm_interp"):
        model.glm_interp = None
    model._flash_plan = None
    model._flash_plan_sources = ()
    return model


def _coords_for(model: Any, t0: np.datetime64) -> dict[str, Any]:
    ic = model.input_coords()
    ic["batch"] = np.array([0])
    ic["time"] = np.array([t0])
    return ic


def _select_one_window_per_episode(ds: StormScopeShardDataset) -> list[int]:
    seen: set[str] = set()
    indices: list[int] = []
    for idx, win in enumerate(ds.windows):
        if win.episode_id in seen:
            continue
        seen.add(win.episode_id)
        indices.append(idx)
    return indices


def _episode_month(episode_id: str) -> int | None:
    """Month from an episode id such as ``ep_202112051200`` (``None`` if it carries no timestamp)."""
    m = re.search(r"(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})", episode_id)
    return int(m.group(2)) if m else None


def _select_windows(
    ds: StormScopeShardDataset, *, months: set[int] | None = None, windows_per_episode: int = 1
) -> list[int]:
    """Pick evenly spaced windows per episode (first window when ``windows_per_episode == 1``).

    ``months`` keeps only episodes whose id timestamp falls in those months (e.g. winter train cases).
    """
    by_ep: dict[str, list[int]] = {}
    for idx, win in enumerate(ds.windows):
        if months is not None and _episode_month(win.episode_id) not in months:
            continue
        by_ep.setdefault(win.episode_id, []).append(idx)
    indices: list[int] = []
    for idxs in by_ep.values():
        k = max(1, min(windows_per_episode, len(idxs)))
        if k == 1:
            indices.append(idxs[0])
        else:
            indices.extend(idxs[round(i * (len(idxs) - 1) / (k - 1))] for i in range(k))
    return indices


@torch.no_grad()
def run_coupled_rollout_dataset(
    *,
    mrms_pkg_dir: Path,
    goes_pkg_dir: Path,
    samples: list[dict[str, Any]],
    mrms_coord_profile: str = "kr_v1",
    goes_coord_profile: str = "us_shift",
    n_input_frames: int = 6,
    n_steps: int = 12,
    seed: int = 0,
    device: str = "cuda",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run true coupled StormScopeGOES + StormScopeMRMS rollout on episode samples."""
    from earth2studio.models.auto import Package
    from earth2studio.models.px import StormScopeGOES, StormScopeMRMS

    configure_natten_backend()
    dev = torch.device(device)
    goes_pkg = Package("file://" + str(goes_pkg_dir.resolve()).rstrip("/"))
    mrms_pkg = Package("file://" + str(mrms_pkg_dir.resolve()).rstrip("/"))

    first = samples[0]
    lat = first["lat"].numpy().astype(np.float64)
    lon_real = first["lon"].numpy().astype(np.float64)
    center = float(np.mean((lon_real + 180.0) % 360.0 - 180.0))
    lon_us_shift = lon_real - center + LON_SHIFT_TARGET
    lon_goes = lon_real if goes_coord_profile == "kr_v1" else lon_us_shift
    lon_mrms = lon_real if mrms_coord_profile == "kr_v1" else lon_us_shift

    inv = first["invariants"].numpy()
    topo = inv[0].astype(np.float32)
    prox = inv[1].astype(np.float32)
    sat_valid = first["sat_valid"].numpy().astype(bool)
    radar_valid = first["radar_valid"].numpy().astype(bool)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_load0 = time.perf_counter()
    goes = StormScopeGOES.load_model(goes_pkg, model_name=FLASH_MODEL_NAME, amp=True).to(dev)
    if goes_coord_profile == "kr_v1":
        patch_stormscope_coord_norm(goes, profile="kr_v1")
    graft_korean_grid(
        goes,
        lat=lat,
        lon_real=lon_real,
        lon_feat=lon_goes,
        valid=sat_valid,
        cond_valid=sat_valid,
        topo=topo,
        prox=prox,
    )
    mrms = StormScopeMRMS.load_model(mrms_pkg, model_name=FLASH_MODEL_NAME, amp=True).to(dev)
    patch_stormscope_coord_norm(mrms, profile=mrms_coord_profile)
    graft_korean_grid(
        mrms,
        lat=lat,
        lon_real=lon_real,
        lon_feat=lon_mrms,
        valid=radar_valid,
        cond_valid=sat_valid,
        topo=topo,
        prox=prox,
        coverage=radar_valid,
    )
    load_s = time.perf_counter() - t_load0

    mv = [str(v) for v in mrms.input_coords()["variable"]]
    idx_refc = mv.index("refc")
    h, w = lat.shape
    preds = np.full((len(samples), n_steps, h, w), np.nan, dtype=np.float32)
    case_times: list[float] = []

    for s_idx, sample in enumerate(samples):
        times_utc = sample["times_utc"]
        t0 = np.datetime64(str(times_utc[n_input_frames - 1]).replace("Z", ""))
        xg = sample["goes"][:n_input_frames][None, None].to(device=dev, dtype=torch.float32)
        xm_np = sample["mrms_input"][:n_input_frames].numpy().astype(np.float32)
        rv = sample["radar_valid"].numpy().astype(bool)
        rv_union = rv | radar_valid
        xm_np = np.where(np.isnan(xm_np) & rv_union[None, None], NO_ECHO_DBZ, xm_np)
        if xm_np.shape[1] >= 3:
            raw_glm = sample["mrms_input"][:n_input_frames, 2].numpy().astype(np.float32)
            xm_np[:, 2] = np.where(np.isnan(raw_glm) & rv_union[None], 0.0, raw_glm)
        xm = torch.as_tensor(xm_np[None, None], device=dev, dtype=torch.float32)

        cg = _coords_for(goes, t0)
        cm = _coords_for(mrms, t0)
        torch.manual_seed(seed + s_idx)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0_case = time.perf_counter()
        x, c = xg.clone(), cg
        y, cy = xm.clone(), cm
        for step in range(n_steps):
            pg, pgc = goes(x, c)
            pm, pmc = mrms.call_with_conditioning(y, cy, x, c)
            preds[s_idx, step] = pm[0, 0, -1, idx_refc].float().cpu().numpy()
            x, c = goes.next_input(pg, pgc, x, c)
            y, cy = mrms.next_input(pm, pmc, y, cy)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        case_times.append(time.perf_counter() - t0_case)
        print(
            f"[Infer {mrms_coord_profile}] case {s_idx + 1}/{len(samples)} "
            f"({sample.get('episode_id', '')}, {sample.get('category', '')}) "
            f"time={case_times[-1]:.2f}s",
            file=sys.stderr,
            flush=True,
        )

    peak_res_gib = torch.cuda.max_memory_reserved(dev) / (1024.0**3) if dev.type == "cuda" else 0.0
    peak_alloc_gib = torch.cuda.max_memory_allocated(dev) / (1024.0**3) if dev.type == "cuda" else 0.0
    del goes, mrms
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    telemetry = {
        "peak_cuda_reserved_gib": round(float(peak_res_gib), 3),
        "peak_cuda_allocated_gib": round(float(peak_alloc_gib), 3),
        "cycle_time_s": round(float(np.mean(case_times)) if case_times else 0.0, 3),
        "load_time_s": round(float(load_s), 3),
        "low_vram": False,
        "n_steps": int(n_steps),
        "mdlus_load_ok": True,
    }
    return preds, telemetry


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run coupled StormScopeGOES + StormScopeMRMS 12-step rollout on val/test shards -> .npz."
    )
    ap.add_argument("--config", type=Path, default=Path("configs/kr_3km.yaml"))
    ap.add_argument("--pkg", type=Path, required=True, help="Repacked Korean flash-mdlus-v1 package dir.")
    ap.add_argument("--goes-pkg", type=Path, default=None, help="StormScopeGOES package dir (defaults to --pkg).")
    ap.add_argument(
        "--goes-coord-profile",
        choices=("us_shift", "kr_v1"),
        default="us_shift",
        help="Coord-norm profile for StormScopeGOES (us_shift for base US GOES, kr_v1 for Korean-tuned GOES).",
    )
    ap.add_argument("--us-baseline-pkg", type=Path, default=None, help="Optional unmodified hf_goes_mrms dir for US zero-shot baseline.")
    ap.add_argument("--shards-dir", type=Path, required=True, help="Shards directory (e.g. shards_tier_s/3km).")
    ap.add_argument(
        "--split",
        choices=("val", "test", "train"),
        default="val",
        help="train is for diagnostics only (e.g. reproducing a winter collapse on training data).",
    )
    ap.add_argument("--months", type=int, nargs="+", default=None, help="Keep only episodes in these months.")
    ap.add_argument("--windows-per-episode", type=int, default=1, help="Evenly spaced windows per episode.")
    ap.add_argument("--out-npz", type=Path, required=True)
    ap.add_argument("--telemetry-out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    ds = StormScopeShardDataset(
        args.shards_dir,
        split=args.split,
        n_input_frames=cfg.data.n_input_frames,
        n_target_frames=cfg.data.n_target_frames,
        coord_norm=cfg.coord_norm_profile,
    )
    if args.months is None and args.windows_per_episode == 1:
        indices = _select_one_window_per_episode(ds)
    else:
        indices = _select_windows(
            ds,
            months=set(args.months) if args.months else None,
            windows_per_episode=args.windows_per_episode,
        )
    if args.max_episodes is not None:
        indices = indices[: args.max_episodes]
    if not indices:
        raise ValueError(f"No episodes found in {args.shards_dir} for split={args.split!r}")

    samples = [ds[i] for i in indices]
    goes_pkg = args.goes_pkg or args.pkg

    pred_raw, telemetry = run_coupled_rollout_dataset(
        mrms_pkg_dir=args.pkg,
        goes_pkg_dir=goes_pkg,
        samples=samples,
        mrms_coord_profile=cfg.coord_norm_profile,
        goes_coord_profile=args.goes_coord_profile,
        n_input_frames=cfg.data.n_input_frames,
        n_steps=cfg.data.n_target_frames,
        seed=args.seed,
        device=args.device,
    )

    obs = np.stack([s["mrms_target"][: cfg.data.n_target_frames, 0].numpy() for s in samples], axis=0).astype(np.float32)
    obs_history = np.stack([s["mrms_input"][: cfg.data.n_input_frames, 0].numpy() for s in samples], axis=0).astype(np.float32)
    valid_mask = np.stack([s["radar_valid"].numpy().astype(bool) for s in samples], axis=0)
    hard_negative_mask = np.asarray([str(s.get("category", "")) == "dry_hard_negative" for s in samples], dtype=bool)
    episode_ids = np.asarray([str(s.get("episode_id", "")) for s in samples])
    lead_minutes = np.asarray([10 * (k + 1) for k in range(cfg.data.n_target_frames)], dtype=np.int32)

    save_payload: dict[str, Any] = {
        "pred_raw": pred_raw,
        "obs": obs,
        "obs_history": obs_history,
        "valid_mask": valid_mask,
        "hard_negative_mask": hard_negative_mask,
        "episode_ids": episode_ids,
        "lead_minutes": lead_minutes,
        "dx_m": np.asarray(cfg.grid.dx_m, dtype=np.float32),
    }

    if args.us_baseline_pkg is not None:
        us_pred, _ = run_coupled_rollout_dataset(
            # The baseline is the US original end to end (its own GOES + MRMS, us_shift), as in
            # production. Coupling it with the candidate's Korean GOES (kr_v1) mixed the two.
            mrms_pkg_dir=args.us_baseline_pkg,
            goes_pkg_dir=args.us_baseline_pkg,
            samples=samples,
            mrms_coord_profile="us_shift",
            goes_coord_profile="us_shift",
            n_input_frames=cfg.data.n_input_frames,
            n_steps=cfg.data.n_target_frames,
            seed=args.seed,
            device=args.device,
        )
        save_payload["us_zeroshot_raw"] = us_pred

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **save_payload)

    args.telemetry_out.parent.mkdir(parents=True, exist_ok=True)
    args.telemetry_out.write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "split": args.split,
                "n_episodes": len(samples),
                "n_hard_negative": int(hard_negative_mask.sum()),
                "out_npz": str(args.out_npz),
                "telemetry_out": str(args.telemetry_out),
                "telemetry": telemetry,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
