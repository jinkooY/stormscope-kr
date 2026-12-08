"""Safe GPU reservation launcher for StormScope-KR on a shared multi-GPU server (e.g. 4x RTX A6000 48GB).

Enforces single-GPU isolation (`CUDA_VISIBLE_DEVICES=<gpu>`), pre-flight VRAM occupancy checks via
`nvidia-smi` so other users' GPU jobs are never disturbed, local RAID `.tar.zst` pre-extraction,
Stage A / Stage B resumable training, and automatic `flash-mdlus-v1` repackaging.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
for _p in (str(_SRC), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stormscope_kr.config import load_config
from stormscope_kr.data.dataset import stage_shards

DEFAULT_SERVER_ROOT = Path(os.environ.get("STORMSCOPE_ROOT", "./stormscope_kr"))


def query_nvidia_smi() -> list[dict[str, Any]]:
    """Query `nvidia-smi` for per-GPU memory/utilization without initializing CUDA."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
             env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to query nvidia-smi: {exc}") from exc

    gpus: list[dict[str, Any]] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        idx = int(parts[0])
        used_mib = int(float(parts[2]))
        total_mib = int(float(parts[3]))
        util_pct = int(float(parts[4]))
        gpus.append(
            {
                "index": idx,
                "name": parts[1],
                "memory_used_mib": used_mib,
                "memory_total_mib": total_mib,
                "memory_free_mib": max(0, total_mib - used_mib),
                "utilization_pct": util_pct,
            }
        )
    return gpus


def verify_gpu_idle(
    gpu_id: int,
    *,
    max_used_mib: int = 1024,
    allow_shared_gpu: bool = False,
    gpus: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify that the target GPU exists and is idle (`memory_used_mib <= max_used_mib`)."""
    all_gpus = list(gpus) if gpus is not None else query_nvidia_smi()
    by_idx = {int(g["index"]): g for g in all_gpus}
    if gpu_id not in by_idx:
        valid = sorted(by_idx.keys())
        raise ValueError(f"Requested --gpu {gpu_id} not found; available GPU indices: {valid}")
    info = by_idx[gpu_id]
    if not allow_shared_gpu and int(info["memory_used_mib"]) > max_used_mib:
        raise PermissionError(
            f"GPU {gpu_id} ({info['name']}) currently has {info['memory_used_mib']} MiB in use "
            f"(limit {max_used_mib} MiB). Pick an idle GPU from `--mode status` or pass "
            f"--allow-shared-gpu if the existing process is yours."
        )
    return info


def resolve_shards_dir(
    *,
    config_name: str,
    server_root: Path,
    explicit_shards_dir: Path | None,
    mode: str,
    use_smoke_shards: bool,
) -> Path:
    """Resolve 3km or 2km shard directory on server RAID."""
    if explicit_shards_dir is not None:
        return explicit_shards_dir
    res_sub = "2km" if "2km" in config_name else "3km"
    tier_s_dir = server_root / "shards_tier_s" / res_sub
    smoke_dir = server_root / "shards_smoke" / res_sub

    if use_smoke_shards:
        return smoke_dir
    if (tier_s_dir / "manifest.json").is_file():
        return tier_s_dir
    if mode == "phase0" and (smoke_dir / "manifest.json").is_file():
        return smoke_dir
    raise FileNotFoundError(
        f"Tier S shards not yet built at {tier_s_dir / 'manifest.json'}. "
        f"Check backfill progress with `--mode status` or pass `--use-smoke-shards` "
        f"to run a smoke test on {smoke_dir}."
    )


def print_server_status(server_root: Path, repo_dir: Path) -> dict[str, Any]:
    """Print GPU occupancy table, staged asset readiness, and Tier S backfill progress."""
    try:
        gpus = query_nvidia_smi()
    except Exception as exc:
        gpus = [{"error": str(exc)}]

    pkg_dir = server_root / "hf_goes_mrms"
    smoke_3km = server_root / "shards_smoke" / "3km" / "manifest.json"
    tier_s_3km = server_root / "shards_tier_s" / "3km" / "manifest.json"
    state_db = server_root / "backfill_tier_s" / "backfill_state.sqlite"
    manifest_s = repo_dir / "data" / "manifests" / "manifest_tier_s_150.json"

    backfill_info: dict[str, Any] = {}
    if manifest_s.is_file() and state_db.is_file():
        from scripts.check_backfill_status import inspect_backfill_status

        backfill_info = inspect_backfill_status(
            manifest_s, state_db, shards_dir=server_root / "shards_tier_s"
        )

    report = {
        "gpus": gpus,
        "assets": {
            "hf_goes_mrms_ready": (pkg_dir / "registry.json").is_file(),
            "smoke_shards_3km_ready": smoke_3km.is_file(),
            "tier_s_shards_3km_ready": tier_s_3km.is_file(),
        },
        "backfill_tier_s": backfill_info,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Safe single-GPU RTX A6000 launcher for StormScope-KR on a shared GPU server."
    )
    ap.add_argument(
        "--mode",
        choices=("status", "phase0", "stage_a", "stage_b", "both", "repack"),
        default="status",
        help="Execution mode (default: status).",
    )
    ap.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="Explicit single GPU index to lock (0, 1, 2, or 3). Required for all non-status modes.",
    )
    ap.add_argument("--config", type=Path, default=Path("configs/kr_3km.yaml"))
    ap.add_argument("--server-root", type=Path, default=DEFAULT_SERVER_ROOT)
    ap.add_argument("--pkg", type=Path, default=None, help="Override hf_goes_mrms package dir.")
    ap.add_argument("--shards-dir", type=Path, default=None, help="Override shards dir.")
    ap.add_argument(
        "--use-smoke-shards",
        action="store_true",
        help="Allow training modes to use C1/C2 smoke shards instead of waiting for Tier S shards.",
    )
    ap.add_argument("--checkpoint-dir", type=Path, default=None)
    ap.add_argument("--repack-out", type=Path, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--split", default="train")
    ap.add_argument(
        "--max-used-mib",
        type=int,
        default=1024,
        help="Abort if target GPU has more than this many MiB in use (default: 1024).",
    )
    ap.add_argument(
        "--allow-shared-gpu",
        action="store_true",
        help="Bypass the idle VRAM guard if you intentionally share the GPU with your own process.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate GPU guard and paths and print the target command without executing.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_dir = Path(__file__).resolve().parents[1]
    cfg_path = args.config if args.config.is_absolute() else (repo_dir / args.config)
    cfg = load_config(cfg_path)

    if args.mode == "status":
        print_server_status(args.server_root, repo_dir)
        return 0

    if args.gpu is None:
        print(
            "Error: --gpu <0|1|2|3> is required for GPU execution on a shared server "
            "(run with `--mode status` first to see idle GPUs).",
            file=sys.stderr,
        )
        return 2

    gpu_info = verify_gpu_idle(
        args.gpu,
        max_used_mib=args.max_used_mib,
        allow_shared_gpu=args.allow_shared_gpu,
    )
    print(
        f"[GPU GUARD PASS] Locking CUDA_VISIBLE_DEVICES={args.gpu} "
        f"({gpu_info['name']}, used={gpu_info['memory_used_mib']}/{gpu_info['memory_total_mib']} MiB)",
        flush=True,
    )

    pkg_dir = args.pkg or (args.server_root / "hf_goes_mrms")
    if not (pkg_dir / "registry.json").is_file():
        raise FileNotFoundError(f"Model package registry.json not found at {pkg_dir}")

    ckpt_dir = args.checkpoint_dir or (args.server_root / "checkpoints" / cfg.name)
    repack_dir = args.repack_out or (args.server_root / "repacked" / cfg.name)

    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "EARTH2STUDIO_VERIFY_CHECKPOINT_HASH": "1",
    }

    if args.mode == "phase0":
        shards_dir = resolve_shards_dir(
            config_name=cfg.name,
            server_root=args.server_root,
            explicit_shards_dir=args.shards_dir,
            mode="phase0",
            use_smoke_shards=args.use_smoke_shards,
        )
        cmd = [
            sys.executable,
            "-m",
            "stormscope_kr.train.phase0_check",
            "--config",
            str(cfg_path),
            "--pkg",
            str(pkg_dir),
            "--shards-dir",
            str(shards_dir),
        ]
    elif args.mode == "repack":
        candidates = (
            ckpt_dir / "stage_b" / "best_val.pt",
            ckpt_dir / "stage_b" / "latest.pt",
            ckpt_dir / "stage_a" / "best_val.pt",
            ckpt_dir / "stage_a" / "latest.pt",
            ckpt_dir / "latest.pt",
        )
        chosen_pt = next((p for p in candidates if p.is_file()), None)
        if chosen_pt is None:
            raise FileNotFoundError(f"Checkpoint not found for repack under {ckpt_dir}")
        cmd = [
            sys.executable,
            str(repo_dir / "scripts" / "repack_mdlus.py"),
            "--config",
            str(cfg_path),
            "--kind",
            str(cfg.target_branch),
            "--checkpoint",
            str(chosen_pt),
            "--source-pkg",
            str(pkg_dir),
            "--out-pkg",
            str(repack_dir),
        ]
    else:
        stage_arg = {"stage_a": "a", "stage_b": "b", "both": "both"}[args.mode]
        shards_dir = resolve_shards_dir(
            config_name=cfg.name,
            server_root=args.server_root,
            explicit_shards_dir=args.shards_dir,
            mode=args.mode,
            use_smoke_shards=args.use_smoke_shards,
        )
        if not args.dry_run:
            stage_shards(shards_dir, shards_dir, extract=True, verify_sha256=True)
        cmd = [
            sys.executable,
            str(repo_dir / "scripts" / "train.py"),
            "--config",
            str(cfg_path),
            "--stage",
            stage_arg,
            "--pkg",
            str(pkg_dir),
            "--shards-dir",
            str(shards_dir),
            "--split",
            args.split,
            "--checkpoint-dir",
            str(ckpt_dir),
            "--precision",
            "bf16",
            "--num-workers",
            str(args.num_workers),
            "--resume",
            "--repack-out",
            str(repack_dir),
        ]
        if args.max_steps is not None:
            cmd.extend(["--max-steps", str(args.max_steps)])
        if args.batch_size is not None:
            cmd.extend(["--batch-size", str(args.batch_size)])
        if args.grad_accum is not None:
            cmd.extend(["--grad-accum", str(args.grad_accum)])
        if args.lr is not None:
            cmd.extend(["--lr", str(args.lr)])

    print("+", f"CUDA_VISIBLE_DEVICES={args.gpu}", " ".join(cmd), flush=True)
    if args.dry_run:
        return 0

    proc = subprocess.run(cmd, cwd=str(repo_dir), env=env, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
