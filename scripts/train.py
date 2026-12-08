"""CLI entrypoint for StormScope-KR Stage A & Stage B LoRA fine-tuning."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import torch

from stormscope_kr.config import build_grid_from_config, load_config
from stormscope_kr.model.flash_unwrapper import (
    UnwrappedFlashExpert,
    unwrap_flash_experts,
)
from stormscope_kr.model.repack import repack_experts_to_package
from stormscope_kr.model.rocm_compat import configure_natten_backend
from stormscope_kr.train.checkpoint import AtomicCheckpointer
from stormscope_kr.train.stage_a import StageATrainer
from stormscope_kr.train.stage_b import StageBTrainer
from stormscope_kr.train.synthetic_flash import build_synthetic_flash_experts
from stormscope_kr.train.val_eval import (
    build_warmup_cosine_scheduler,
    evaluate_goes_val_rollout_score,
    evaluate_val_rollout_score,
    select_representative_val_samples,
)


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _load_real_experts(pkg_dir: Path, device: torch.device, *, kind: str = "mrms") -> dict[str, Any]:
    from earth2studio.models.auto import Package
    from earth2studio.models.nn.stormscope_flash import load_flash_experts
    from earth2studio.models.px import StormScopeGOES, StormScopeMRMS

    pkg = Package("file://" + str(pkg_dir.resolve()).rstrip("/"))
    model_cls = StormScopeGOES if kind == "goes" else StormScopeMRMS
    _, entry = model_cls._resolve_model_entry(pkg, "3km_10min_flash")
    stages = load_flash_experts(pkg, entry, kind)
    return {s["name"]: s["model"].to(device) for s in stages}


def _make_synthetic_dataloader(
    *,
    n_input_frames: int,
    n_target_frames: int,
    height: int,
    width: int,
    batch_size: int,
    lat: np.ndarray,
    lon: np.ndarray,
    device: torch.device,
) -> list[dict[str, Any]]:
    total_frames = n_input_frames + max(n_target_frames, 2)
    lat_t = torch.as_tensor(lat[:height, :width], dtype=torch.float32, device=device)
    lon_t = torch.as_tensor(lon[:height, :width], dtype=torch.float32, device=device)
    prox = torch.rand((height, width), dtype=torch.float32, device=device)
    topo = torch.rand((height, width), dtype=torch.float32, device=device)
    valid = torch.ones((height, width), dtype=torch.bool, device=device)
    goes = torch.randn((batch_size, total_frames, 8, height, width), dtype=torch.float32, device=device)
    mrms = torch.rand((batch_size, total_frames, 3, height, width), dtype=torch.float32, device=device) * 45.0 - 10.0
    mrms[:, :, 2] = torch.rand((batch_size, total_frames, height, width), device=device) * 2.0
    return [
        {
            "goes": goes,
            "mrms": mrms,
            "lat": lat_t,
            "lon": lon_t,
            "t0_utc": ["2025-07-17T06:00:00Z"] * batch_size,
            "nexrad_proximity": prox,
            "topo": topo,
            "valid_mask": valid,
            "conditioning_valid_mask": valid,
        }
    ]


def _load_shard_dataloader(
    shards_dir: Path,
    *,
    batch_size: int,
    n_input_frames: int,
    n_target_frames: int,
    split: str | None = "train",
    coord_norm: str | None = "kr_v1",
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    allow_empty: bool = False,
) -> Any | None:
    try:
        from stormscope_kr.data.dataset import StormScopeShardDataset
    except ImportError as exc:
        raise RuntimeError(
            "Real shard training requires stormscope_kr.data.dataset (Step 2 data-shard module) "
            "or pass --synthetic for dry-run verification."
        ) from exc

    resolved_split = None if split in (None, "all", "") else split
    ds = StormScopeShardDataset(
        shards_dir,
        split=resolved_split,
        n_input_frames=n_input_frames,
        n_target_frames=n_target_frames,
        coord_norm=coord_norm,
    )
    if len(ds) == 0:
        if allow_empty:
            return None
        raise ValueError(
            f"No shard windows found under {shards_dir} for split={resolved_split!r} "
            f"(n_input_frames={n_input_frames}, n_target_frames={n_target_frames})."
        )
    workers = max(0, int(num_workers))
    return torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=bool(pin_memory),
        persistent_workers=(workers > 0),
    )


def _collect_trainable_params(experts: dict[str, UnwrappedFlashExpert]) -> list[torch.nn.Parameter]:
    params: list[torch.nn.Parameter] = []
    for mod in experts.values():
        params.extend(p for p in mod.parameters() if p.requires_grad)
    return params


def _best_rollout_score_on_disk(stage_ckpt: Any) -> float | None:
    """Rollout score stored with the stage's ``best_val.pt`` (None if absent or unscored)."""
    path = stage_ckpt.best_path()
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001 - a missing score only disables the carry-over
        return None
    score = (payload.get("metrics") or {}).get("rollout_score") if isinstance(payload, dict) else None
    return float(score) if isinstance(score, (int, float)) else None


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _resolve_stage_b_phases(
    cfg_stage_b: Any,
    *,
    max_steps_override: int | None,
    batch_size_override: int | None,
    grad_accum_override: int | None,
    synthetic: bool,
) -> list[dict[str, int]]:
    """Build Stage B rollout curriculum phases bounded cleanly by total max_steps."""
    total_target = max_steps_override if max_steps_override is not None else cfg_stage_b.max_steps
    if (
        synthetic
        or not cfg_stage_b.rollout_curriculum
        or batch_size_override is not None
        or grad_accum_override is not None
    ):
        return [
            {
                "end_step": int(total_target),
                "rollout_steps": int(cfg_stage_b.rollout_steps),
                "batch_size": int(batch_size_override or (1 if synthetic else cfg_stage_b.batch_size)),
                "grad_accum": int(grad_accum_override or (1 if synthetic else cfg_stage_b.grad_accum)),
            }
        ]

    phases: list[dict[str, int]] = []
    cursor = 0
    for item in cfg_stage_b.rollout_curriculum:
        if cursor >= total_target:
            break
        phase_steps = int(item.get("steps", total_target - cursor))
        end_step = min(total_target, cursor + phase_steps)
        if end_step <= cursor:
            continue
        phases.append(
            {
                "end_step": end_step,
                "rollout_steps": int(item.get("rollout_steps", cfg_stage_b.rollout_steps)),
                "batch_size": int(item.get("batch_size", cfg_stage_b.batch_size)),
                "grad_accum": int(item.get("grad_accum", cfg_stage_b.grad_accum)),
            }
        )
        cursor = end_step

    if cursor < total_target:
        last = phases[-1] if phases else {}
        phases.append(
            {
                "end_step": int(total_target),
                "rollout_steps": int(last.get("rollout_steps", cfg_stage_b.rollout_steps)),
                "batch_size": int(last.get("batch_size", cfg_stage_b.batch_size)),
                "grad_accum": int(last.get("grad_accum", cfg_stage_b.grad_accum)),
            }
        )
    return phases


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train StormScope-KR Flash LoRA experts (Stage A / Stage B).")
    ap.add_argument("--config", default="configs/kr_3km.yaml", help="Path to experiment YAML config.")
    ap.add_argument("--stage", choices=("a", "b", "both"), default="a", help="Training stage.")
    ap.add_argument("--synthetic", action="store_true", help="Run dry-run with synthetic experts (and synthetic data if --shards-dir omitted).")
    ap.add_argument("--dry-run", dest="synthetic", action="store_true", help="Alias for --synthetic.")
    ap.add_argument("--pkg", default=None, help="Path to hf_goes_mrms package directory.")
    ap.add_argument("--shards-dir", default=None, help="Directory containing .tar.zst training shards.")
    ap.add_argument("--split", default="train", help="Dataset split to load from shards (default: train; 'all' for all splits).")
    ap.add_argument("--checkpoint-dir", default="checkpoints/kr_run", help="Atomic checkpoint root directory.")
    ap.add_argument("--resume", nargs="?", const="latest", default=None, help="Resume stage from its own latest.pt (or explicit path).")
    ap.add_argument("--max-steps", type=int, default=None, help="Override max_steps from YAML config.")
    ap.add_argument("--batch-size", type=int, default=None, help="Override stage batch_size from YAML config.")
    ap.add_argument("--grad-accum", type=int, default=None, help="Override stage grad_accum from YAML config.")
    ap.add_argument("--checkpoint-every", type=int, default=None, help="Override checkpoint cadence (steps).")
    ap.add_argument("--lr", type=float, default=None, help="Override learning rate from YAML config.")
    ap.add_argument("--num-workers", type=int, default=0, help="PyTorch DataLoader worker count (e.g. 4 on Linux).")
    ap.add_argument("--no-val", action="store_true", help="Disable periodic val evaluation during training.")
    ap.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default=None, help="Training precision.")
    ap.add_argument("--device", default="auto", help="Target device (auto, cpu, cuda).")
    ap.add_argument("--synthetic-grid", type=int, nargs=2, default=[32, 32], metavar=("H", "W"))
    ap.add_argument("--repack-out", default=None, help="Optional output package dir for .mdlus repacking (uses best_val.pt).")
    return ap


def _select_final_checkpoint(
    stage_summaries: dict[str, dict[str, Any]],
    checkpointers: dict[str, Any],
    *,
    fallback: Any,
) -> Any:
    """Return the checkpointer of the stage with the best val rollout score.

    Only stages that ran in this invocation and have a rollout score compete; ties keep the later
    stage. Without any rollout score, the last stage (``fallback``) wins as before.
    """
    best_name: str | None = None
    best_score = -float("inf")
    for name, info in stage_summaries.items():
        score = info.get("best_rollout_score")
        ckpt = checkpointers.get(name)
        if score is None or ckpt is None or not ckpt.best_path().is_file():
            continue
        if float(score) >= best_score:
            best_score = float(score)
            best_name = name
    return checkpointers[best_name] if best_name is not None else fallback


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    device = _resolve_device(args.device)
    natten_info = configure_natten_backend()
    if natten_info["is_rocm"] or natten_info["patched_physicsnemo"]:
        print(f"[Train] NATTEN backend configured: {json.dumps(natten_info)}", file=sys.stderr, flush=True)
    precision = args.precision or (cfg.colab.precision if device.type == "cuda" else "fp32")
    ckpt_every = args.checkpoint_every or cfg.colab.checkpoint_every_steps
    pin_memory = device.type == "cuda"

    if args.pkg is not None:
        raw_experts = _load_real_experts(Path(args.pkg), device, kind=cfg.target_branch)
    elif args.synthetic:
        sh, sw = args.synthetic_grid
        syn_in, syn_out = (61, 8) if cfg.target_branch == "goes" else (75, 3)
        raw_experts = build_synthetic_flash_experts(
            height=sh, width=sw, in_chans=syn_in, out_chans=syn_out
        )
        raw_experts = {k: v.to(device) for k, v in raw_experts.items()}
    else:
        raise SystemExit("Specify --pkg <hf_goes_mrms_dir> for real experts or --synthetic for dry-run.")

    # B1: never enable block_checkpointing during Stage A; toggle per stage right before each loop.
    experts = unwrap_flash_experts(
        raw_experts,
        cfg.lora,
        block_checkpointing=False,
    )
    for mod in experts.values():
        mod.to(device)

    grid = build_grid_from_config(cfg)
    shards_path = Path(args.shards_dir) if args.shards_dir is not None else None
    if shards_path is None and not args.synthetic:
        raise SystemExit("Specify --shards-dir <path> or --synthetic.")

    ckpt_root = Path(args.checkpoint_dir)
    stage_a_ckpt = AtomicCheckpointer(ckpt_root / "stage_a", every_steps=ckpt_every)
    stage_b_ckpt = AtomicCheckpointer(ckpt_root / "stage_b", every_steps=ckpt_every)

    # Prepare lightweight fixed 4-case val rollout scorer (Q4) when val split is available.
    val_rollout_fn = None
    if shards_path is not None and not args.no_val:
        val_rep_samples = select_representative_val_samples(
            shards_path,
            n_input_frames=cfg.data.n_input_frames,
            n_target_frames=cfg.data.n_target_frames,
            coord_norm=cfg.coord_norm_profile,
            max_samples=8,
        )
        if val_rep_samples:
            print(
                f"[Train] Selected {len(val_rep_samples)} fixed representative val cases for 7-NFE rollout scoring: "
                + ", ".join(str(s.get("episode_id", "?")) for s in val_rep_samples),
                file=sys.stderr,
                flush=True,
            )

            def _rollout_cb(cur_experts: dict[str, UnwrappedFlashExpert]) -> dict[str, float]:
                eval_fn = (
                    evaluate_goes_val_rollout_score
                    if cfg.target_branch == "goes"
                    else evaluate_val_rollout_score
                )
                return eval_fn(
                    cur_experts,
                    val_rep_samples,
                    coord_norm_profile=cfg.coord_norm_profile,
                    n_input_frames=cfg.data.n_input_frames,
                    n_steps=cfg.data.n_target_frames,
                    device=device,
                    precision=precision,
                )

            val_rollout_fn = _rollout_cb

    stages = ("a", "b") if args.stage == "both" else (args.stage,)
    summary: dict[str, Any] = {
        "config": cfg.name,
        "device": str(device),
        "precision": precision,
        "natten_backend": natten_info["backend"],
        "stages": {},
    }
    last_stage_ckpt: AtomicCheckpointer | None = None

    for stage_name in stages:
        stage_spec = cfg.stage_a if stage_name == "a" else cfg.stage_b
        stage_ckpt = stage_a_ckpt if stage_name == "a" else stage_b_ckpt
        last_stage_ckpt = stage_ckpt
        lr = args.lr if args.lr is not None else stage_spec.lr
        max_steps = args.max_steps if args.max_steps is not None else stage_spec.max_steps

        # Toggle per-block checkpointing cleanly per stage (B1)
        for mod in experts.values():
            mod.patch_inference_guards(block_checkpointing=stage_spec.block_checkpointing)

        optimizer = torch.optim.AdamW(
            _collect_trainable_params(experts),
            lr=lr,
            weight_decay=stage_spec.weight_decay,
        )
        scheduler = (
            build_warmup_cosine_scheduler(
                optimizer,
                total_steps=max_steps,
                warmup_steps=stage_spec.warmup_steps,
                base_lr=lr,
                min_lr=stage_spec.min_lr,
            )
            if (stage_spec.warmup_steps > 0 or stage_spec.min_lr is not None)
            else None
        )

        start_step = 0
        epoch = 0
        if stage_name == "a":
            if args.resume is not None:
                resume_path = None if args.resume == "latest" else Path(args.resume)
                resumed = stage_ckpt.resume(
                    experts, optimizer, scheduler=scheduler, path=resume_path, map_location=device
                )
                if resumed is not None:
                    start_step = resumed.step
                    epoch = resumed.epoch
                    print(
                        f"[StageA] Resumed from {resumed.checkpoint_path} (step={start_step}, epoch={epoch})",
                        file=sys.stderr,
                        flush=True,
                    )

            batch_a = args.batch_size if args.batch_size is not None else (1 if args.synthetic else stage_spec.batch_size)
            grad_accum_a = args.grad_accum if args.grad_accum is not None else (1 if args.synthetic else stage_spec.grad_accum)
            if shards_path is not None:
                # H2: n_target_frames=1 exposes all 19 transitions/episode instead of discarding last 11 frames.
                loader_a = _load_shard_dataloader(
                    shards_path,
                    batch_size=batch_a,
                    n_input_frames=cfg.data.n_input_frames,
                    n_target_frames=1,
                    split=args.split,
                    coord_norm=cfg.coord_norm_profile,
                    shuffle=True,
                    num_workers=args.num_workers,
                    pin_memory=pin_memory,
                )
                val_loader_a = (
                    None
                    if args.no_val
                    else _load_shard_dataloader(
                        shards_path,
                        batch_size=batch_a,
                        n_input_frames=cfg.data.n_input_frames,
                        n_target_frames=1,
                        split="val",
                        coord_norm=cfg.coord_norm_profile,
                        shuffle=False,
                        num_workers=min(2, args.num_workers),
                        pin_memory=pin_memory,
                        allow_empty=True,
                    )
                )
            else:
                sh, sw = args.synthetic_grid
                loader_a = _make_synthetic_dataloader(
                    n_input_frames=cfg.data.n_input_frames,
                    n_target_frames=1,
                    height=sh,
                    width=sw,
                    batch_size=batch_a,
                    lat=grid.lat,
                    lon=grid.lon,
                    device=device,
                )
                val_loader_a = None

            trainer_a = StageATrainer(
                experts,
                optimizer,
                target_branch=cfg.target_branch,
                scheduler=scheduler,
                coord_norm_profile=cfg.coord_norm_profile,
                n_input_frames=cfg.data.n_input_frames,
                grad_accum=grad_accum_a,
                precision=precision,
                heavy_echo_weights=stage_spec.heavy_echo_weights,
                expert_probs=stage_spec.expert_probs,
                checkpointer=stage_ckpt,
                device=device,
                log_every=stage_spec.log_every_steps,
                eval_every=stage_spec.eval_every_steps,
                rollout_eval_every=stage_spec.rollout_eval_every_steps,
                early_stop_patience=stage_spec.early_stop_patience,
                log_path=stage_ckpt.checkpoint_dir / "train_log.jsonl",
            )
            res = trainer_a.train(
                loader_a,
                max_steps=max_steps,
                start_step=start_step,
                epoch=epoch,
                val_dataloader=val_loader_a,
                val_rollout_fn=val_rollout_fn,
            )
        else:
            # B1: Stage B resumes ONLY from stage_b/latest.pt; on fresh Stage B start, load ONLY
            # experts weights from stage_a best_val.pt (or latest.pt) with step=0 and fresh AdamW.
            resumed_b = None
            if args.resume is not None:
                resume_path = None if args.resume == "latest" else Path(args.resume)
                resumed_b = stage_ckpt.resume(
                    experts, optimizer, scheduler=scheduler, path=resume_path, map_location=device
                )
            if resumed_b is not None:
                start_step = resumed_b.step
                epoch = resumed_b.epoch
                print(
                    f"[StageB] Resumed from {resumed_b.checkpoint_path} (step={start_step}, epoch={epoch})",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                stage_a_init = stage_a_ckpt.best_path()
                if stage_a_init.is_file():
                    loaded_a = stage_a_ckpt.load_experts_only(experts, path=stage_a_init, map_location=device)
                    print(
                        f"[StageB] Initialized experts-only from Stage A {loaded_a.checkpoint_path} "
                        f"(stage_a_step={loaded_a.step}); starting Stage B at step=0",
                        file=sys.stderr,
                        flush=True,
                    )

            phases = _resolve_stage_b_phases(
                stage_spec,
                max_steps_override=args.max_steps,
                batch_size_override=args.batch_size,
                grad_accum_override=args.grad_accum,
                synthetic=args.synthetic,
            )
            cur_step = start_step
            cur_epoch = epoch
            carried_best_score = _best_rollout_score_on_disk(stage_ckpt) if resumed_b is not None else None
            res = {
                "final_step": cur_step,
                "epoch": cur_epoch,
                "history": [],
                "last_loss": None,
                "best_val_loss": None,
                "best_rollout_score": None,
                "stopped_early": False,
            }
            for phase in phases:
                if cur_step >= phase["end_step"]:
                    continue
                r_steps = phase["rollout_steps"]
                b_size = phase["batch_size"]
                g_accum = phase["grad_accum"]
                if shards_path is not None:
                    loader_b = _load_shard_dataloader(
                        shards_path,
                        batch_size=b_size,
                        n_input_frames=cfg.data.n_input_frames,
                        n_target_frames=r_steps,
                        split=args.split,
                        coord_norm=cfg.coord_norm_profile,
                        shuffle=True,
                        num_workers=args.num_workers,
                        pin_memory=pin_memory,
                    )
                    val_loader_b = (
                        None
                        if args.no_val
                        else _load_shard_dataloader(
                            shards_path,
                            batch_size=b_size,
                            n_input_frames=cfg.data.n_input_frames,
                            n_target_frames=r_steps,
                            split="val",
                            coord_norm=cfg.coord_norm_profile,
                            shuffle=False,
                            num_workers=min(2, args.num_workers),
                            pin_memory=pin_memory,
                            allow_empty=True,
                        )
                    )
                else:
                    sh, sw = args.synthetic_grid
                    loader_b = _make_synthetic_dataloader(
                        n_input_frames=cfg.data.n_input_frames,
                        n_target_frames=r_steps,
                        height=sh,
                        width=sw,
                        batch_size=b_size,
                        lat=grid.lat,
                        lon=grid.lon,
                        device=device,
                    )
                    val_loader_b = None

                trainer_b = StageBTrainer(
                    experts,
                    optimizer,
                    target_branch=cfg.target_branch,
                    scheduler=scheduler,
                    coord_norm_profile=cfg.coord_norm_profile,
                    n_input_frames=cfg.data.n_input_frames,
                    rollout_steps=r_steps,
                    heavy_echo_weights=stage_spec.heavy_echo_weights,
                    grad_accum=g_accum,
                    precision=precision,
                    checkpointer=stage_ckpt,
                    device=device,
                    log_every=stage_spec.log_every_steps,
                    eval_every=stage_spec.eval_every_steps,
                    rollout_eval_every=stage_spec.rollout_eval_every_steps,
                    early_stop_patience=stage_spec.early_stop_patience,
                    log_path=stage_ckpt.checkpoint_dir / "train_log.jsonl",
                )
                phase_res = trainer_b.train(
                    loader_b,
                    max_steps=phase["end_step"],
                    start_step=cur_step,
                    epoch=cur_epoch,
                    val_dataloader=val_loader_b,
                    val_rollout_fn=val_rollout_fn,
                    best_rollout_score=carried_best_score,
                )
                if phase_res.get("best_rollout_score") is not None:
                    carried_best_score = phase_res["best_rollout_score"]
                phase_res["best_rollout_score"] = carried_best_score
                cur_step = phase_res["final_step"]
                cur_epoch = phase_res["epoch"]
                res = phase_res
                if phase_res.get("stopped_early"):
                    break

        stage_ckpt.save(
            step=res["final_step"],
            epoch=res["epoch"],
            experts=experts,
            optimizer=optimizer,
            scheduler=scheduler,
            metrics={
                "loss": res["last_loss"],
                "best_val_loss": res.get("best_val_loss"),
                "best_rollout_score": res.get("best_rollout_score"),
            },
        )
        summary["stages"][stage_name] = {
            "final_step": res["final_step"],
            "last_loss": res["last_loss"],
            "best_val_loss": res.get("best_val_loss"),
            "best_rollout_score": res.get("best_rollout_score"),
            "stopped_early": bool(res.get("stopped_early", False)),
            "best_checkpoint": str(stage_ckpt.best_path()),
        }

    # Pick the stage whose best checkpoint has the highest val rollout score (both stages score the
    # same fixed val cases). Stage B is not always better: on the 2026-12-06 MI300X GK2A runs Stage B
    # scored below Stage A, yet the old "last stage wins" rule packaged Stage B.
    final_ckpt = _select_final_checkpoint(
        summary["stages"],
        {"a": stage_a_ckpt, "b": stage_b_ckpt},
        fallback=last_stage_ckpt,
    )
    if final_ckpt is not None:
        final_src = final_ckpt.best_path()
        if final_src.is_file():
            _atomic_copy(final_src, ckpt_root / "latest.pt")
            summary["final_selected_checkpoint"] = str(final_src)

    if args.repack_out is not None:
        if args.pkg is None:
            raise SystemExit("--repack-out requires --pkg <source_pkg_dir>")
        if final_ckpt is not None:
            best_ckpt = final_ckpt.best_path()
            if best_ckpt.is_file():
                final_ckpt.load_experts_only(experts, path=best_ckpt, map_location=device)
                summary["repacked_from"] = str(best_ckpt)
        repack_info = repack_experts_to_package(
            experts, args.pkg, args.repack_out, kind=cfg.target_branch
        )
        summary["repack_dir"] = repack_info["package_dir"]

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
