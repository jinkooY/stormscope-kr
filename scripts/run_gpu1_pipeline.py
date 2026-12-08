"""Scheduled GPU 1 Option-1 pipeline: Part 1 (3km A/B ablation) -> Part 2 (2km compact warm-start)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
for _p in (str(_SRC), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.run_server_a6000 import DEFAULT_SERVER_ROOT, query_nvidia_smi
from scripts.run_tier_s_pipeline import (
    _atomic_write_json,
    _is_backfill_ready,
    _log,
    _now_kst,
    _parse_iso_kst,
    _run_subprocess_with_deadline,
)


def _resolve_2km_warmstart_pkg(
    *,
    server_root: Path,
    repo_dir: Path,
    gpu_id: int,
    base_env: dict[str, str],
    deadline_kst: datetime,
) -> Path:
    """Resolve Korean 3km warm-start package without interfering with GPU 0."""
    repacked_3km = server_root / "repacked" / "kr_3km"
    if (repacked_3km / "registry.json").is_file():
        _log(f"2km warm-start: using completed GPU 0 package {repacked_3km}")
        return repacked_3km

    # Otherwise, repack the best available 3km checkpoint into a dedicated warmstart dir
    ckpt_candidates = (
        server_root / "checkpoints" / "kr_3km" / "stage_b" / "best_val.pt",
        server_root / "checkpoints" / "kr_3km" / "stage_b" / "latest.pt",
        server_root / "checkpoints" / "kr_3km" / "stage_a" / "best_val.pt",
        server_root / "checkpoints" / "kr_3km" / "stage_a" / "latest.pt",
        server_root / "checkpoints" / "kr_3km_unfreeze_proj" / "stage_b" / "best_val.pt",
        server_root / "checkpoints" / "kr_3km_unfreeze_proj" / "stage_a" / "best_val.pt",
    )
    chosen = next((p for p in ckpt_candidates if p.is_file()), None)
    if chosen is None:
        _log("2km warm-start: no 3km checkpoint found yet; falling back to base hf_goes_mrms")
        return server_root / "hf_goes_mrms"

    warm_out = server_root / "repacked" / "kr_3km_warmstart_2km"
    src_cfg = (
        repo_dir / "configs" / "kr_3km_unfreeze_proj.yaml"
        if "unfreeze_proj" in str(chosen)
        else repo_dir / "configs" / "kr_3km.yaml"
    )
    _log(f"2km warm-start: repacking {chosen} -> {warm_out}")
    rc, _ = _run_subprocess_with_deadline(
        [
            sys.executable,
            str(repo_dir / "scripts" / "repack_mdlus.py"),
            "--config",
            str(src_cfg),
            "--checkpoint",
            str(chosen),
            "--source-pkg",
            str(server_root / "hf_goes_mrms"),
            "--out-pkg",
            str(warm_out),
        ],
        env={**base_env, "CUDA_VISIBLE_DEVICES": str(gpu_id)},
        cwd=repo_dir,
        deadline_kst=deadline_kst,
        step_name="warmstart_repack_3km_to_2km",
    )
    if rc == 0 and (warm_out / "registry.json").is_file():
        return warm_out
    _log(f"2km warm-start repack failed (rc={rc}); falling back to base hf_goes_mrms")
    return server_root / "hf_goes_mrms"


def _run_experiment_block(
    *,
    tag: str,
    cfg_path: Path,
    shards_sub: str,
    pkg_dir: Path | None,
    server_root: Path,
    repo_dir: Path,
    gpu_id: int,
    train_cutoff: datetime,
    eval_deadline: datetime,
    base_env: dict[str, str],
    status: dict[str, Any],
    update_fn: Any,
) -> bool:
    """Run train(--mode both) -> fallback repack -> coupled val infer -> Gate 1-3 eval."""
    py = sys.executable
    gpu_env = {**base_env, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
    cpu_env = {**base_env, "CUDA_VISIBLE_DEVICES": ""}
    repack_dir = server_root / "repacked" / tag

    train_cmd = [
        py,
        str(repo_dir / "scripts" / "run_server_a6000.py"),
        "--mode",
        "both",
        "--gpu",
        str(gpu_id),
        "--config",
        str(cfg_path),
        "--server-root",
        str(server_root),
    ]
    if pkg_dir is not None:
        train_cmd.extend(["--pkg", str(pkg_dir)])

    update_fn(f"{tag}_train", f"Training {tag} on GPU {gpu_id} (cutoff {train_cutoff.isoformat()})")
    rc_train, timed_out = _run_subprocess_with_deadline(
        train_cmd,
        env=base_env,
        cwd=repo_dir,
        deadline_kst=train_cutoff,
        step_name=f"{tag}_train",
    )
    status["steps"][f"{tag}_train"] = {
        "rc": rc_train,
        "timed_out": timed_out,
        "finished_kst": _now_kst().isoformat(),
    }

    if timed_out or not (repack_dir / "registry.json").is_file():
        if rc_train != 0 and not timed_out:
            update_fn(f"{tag}_failed", f"{tag} training failed (rc={rc_train})")
            return False
        repack_cmd = [
            py,
            str(repo_dir / "scripts" / "run_server_a6000.py"),
            "--mode",
            "repack",
            "--gpu",
            str(gpu_id),
            "--config",
            str(cfg_path),
            "--server-root",
            str(server_root),
        ]
        if pkg_dir is not None:
            repack_cmd.extend(["--pkg", str(pkg_dir)])
        update_fn(f"{tag}_repack", f"Repacking best checkpoint for {tag}")
        rc_rep, rep_to = _run_subprocess_with_deadline(
            repack_cmd,
            env=base_env,
            cwd=repo_dir,
            deadline_kst=eval_deadline,
            step_name=f"{tag}_repack",
        )
        status["steps"][f"{tag}_repack"] = {"rc": rc_rep, "timed_out": rep_to, "finished_kst": _now_kst().isoformat()}
        if rc_rep != 0 or not (repack_dir / "registry.json").is_file():
            update_fn(f"{tag}_failed", f"{tag} repack failed (rc={rc_rep})")
            return False

    if _now_kst() >= eval_deadline:
        _log(f"Skipping {tag} eval: reached deadline {eval_deadline.isoformat()}")
        return True

    eval_npz = server_root / f"eval_val_{tag}.npz"
    eval_tel = server_root / f"eval_val_{tag}_telemetry.json"
    update_fn(f"{tag}_infer_val", f"Running coupled val rollout for {tag}")
    rc_inf, inf_to = _run_subprocess_with_deadline(
        [
            py,
            str(repo_dir / "scripts" / "infer_eval_npz.py"),
            "--config",
            str(cfg_path),
            "--pkg",
            str(repack_dir),
            "--goes-pkg",
            str(server_root / "hf_goes_mrms"),
            "--us-baseline-pkg",
            str(server_root / "hf_goes_mrms"),
            "--shards-dir",
            str(server_root / "shards_tier_s" / shards_sub),
            "--split",
            "val",
            "--out-npz",
            str(eval_npz),
            "--telemetry-out",
            str(eval_tel),
            "--device",
            "cuda",
        ],
        env=gpu_env,
        cwd=repo_dir,
        deadline_kst=eval_deadline,
        step_name=f"{tag}_infer_val",
    )
    status["steps"][f"{tag}_infer_val"] = {"rc": rc_inf, "timed_out": inf_to, "finished_kst": _now_kst().isoformat()}
    if rc_inf != 0:
        _log(f"WARNING: {tag} val inference exited with rc={rc_inf}")
        return False

    gate_json = server_root / f"eval_val_{tag}_gate.json"
    gate_md = server_root / f"eval_val_{tag}_gate.md"
    update_fn(f"{tag}_evaluate_gate", f"Scoring Gate 1-3 report for {tag}")
    rc_gate, gate_to = _run_subprocess_with_deadline(
        [
            py,
            str(repo_dir / "scripts" / "evaluate_gate.py"),
            "--npz",
            str(eval_npz),
            "--telemetry",
            str(eval_tel),
            "--config",
            str(cfg_path),
            "--declared-split",
            "val",
            "--out-json",
            str(gate_json),
            "--out-md",
            str(gate_md),
            "--no-fail-exit",
        ],
        env=cpu_env,
        cwd=repo_dir,
        deadline_kst=eval_deadline,
        step_name=f"{tag}_evaluate_gate",
    )
    status["steps"][f"{tag}_evaluate_gate"] = {
        "rc": rc_gate,
        "timed_out": gate_to,
        "gate_json": str(gate_json),
        "gate_md": str(gate_md),
        "finished_kst": _now_kst().isoformat(),
    }
    return rc_gate == 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Scheduled GPU 1 Option-1 pipeline: 3km A/B ablation -> 2km compact warm-start."
    )
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--server-root", type=Path, default=DEFAULT_SERVER_ROOT)
    ap.add_argument("--part1-config", type=Path, default=Path("configs/kr_3km_unfreeze_proj.yaml"))
    ap.add_argument("--part2-config", type=Path, default=Path("configs/kr_2km_compact_pilot.yaml"))
    ap.add_argument("--start-at-kst", type=str, required=True)
    ap.add_argument("--part1-train-cutoff-kst", type=str, required=True)
    ap.add_argument("--part1-eval-deadline-kst", type=str, required=True)
    ap.add_argument("--part2-train-cutoff-kst", type=str, required=True)
    ap.add_argument("--hard-deadline-kst", type=str, required=True)
    ap.add_argument("--max-used-mib", type=int, default=1024)
    ap.add_argument("--poll-seconds", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    repo_dir = Path(__file__).resolve().parents[1]
    server_root = args.server_root
    status_path = server_root / "pipeline_gpu1_status.json"

    start_at = _parse_iso_kst(args.start_at_kst)
    p1_cut = _parse_iso_kst(args.part1_train_cutoff_kst)
    p1_eval_dl = _parse_iso_kst(args.part1_eval_deadline_kst)
    p2_cut = _parse_iso_kst(args.part2_train_cutoff_kst)
    hard_dl = _parse_iso_kst(args.hard_deadline_kst)

    if not (start_at < p1_cut < p1_eval_dl < p2_cut < hard_dl):
        raise ValueError("Require start_at < part1_train_cutoff < part1_eval_deadline < part2_train_cutoff < hard_deadline")

    status: dict[str, Any] = {
        "gpu": args.gpu,
        "plan": "option1_3km_ablation_then_2km_compact_warmstart",
        "start_at_kst": start_at.isoformat(),
        "part1_train_cutoff_kst": p1_cut.isoformat(),
        "part1_eval_deadline_kst": p1_eval_dl.isoformat(),
        "part2_train_cutoff_kst": p2_cut.isoformat(),
        "hard_deadline_kst": hard_dl.isoformat(),
        "state": "initialized",
        "steps": {},
        "updated_kst": _now_kst().isoformat(),
    }

    def _update(state: str, detail: str = "") -> None:
        status["state"] = state
        status["detail"] = detail
        status["updated_kst"] = _now_kst().isoformat()
        _atomic_write_json(status_path, status)

    if args.dry_run:
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0

    _update("waiting_start_time", f"Waiting until {start_at.isoformat()}")
    _log(f"GPU {args.gpu} Option-1 pipeline armed: start={start_at.isoformat()}, hard_deadline={hard_dl.isoformat()}")

    while _now_kst() < start_at:
        rem = (start_at - _now_kst()).total_seconds()
        _update("waiting_start_time", f"{rem/3600.0:.2f}h remaining until {start_at.isoformat()}")
        time.sleep(min(float(args.poll_seconds), max(1.0, rem)))

    while True:
        if _now_kst() >= p1_cut:
            _update("aborted_timeout", "Backfill not ready before part1 cutoff.")
            return 1
        ready, detail = _is_backfill_ready(server_root)
        if ready:
            _log(f"BACKFILL READY: {detail}")
            break
        _update("waiting_backfill", detail)
        time.sleep(args.poll_seconds)

    while True:
        if _now_kst() >= p1_cut:
            _update("aborted_timeout", f"GPU {args.gpu} stayed busy past part1 cutoff.")
            return 1
        gpus = query_nvidia_smi()
        g_info = {int(g["index"]): g for g in gpus}.get(args.gpu)
        if g_info is None:
            _update("failed", f"GPU {args.gpu} not found")
            return 2
        used = int(g_info["memory_used_mib"])
        if used <= args.max_used_mib:
            _log(f"GPU {args.gpu} IDLE ({used}/{g_info['memory_total_mib']} MiB). Launching Part 1!")
            break
        _update("waiting_gpu_idle", f"GPU {args.gpu} busy ({used} MiB); waiting for other project to finish...")
        time.sleep(args.poll_seconds)

    base_env = {**os.environ, "EARTH2STUDIO_VERIFY_CHECKPOINT_HASH": "1"}

    part1_cfg = args.part1_config if args.part1_config.is_absolute() else (repo_dir / args.part1_config)
    part2_cfg = args.part2_config if args.part2_config.is_absolute() else (repo_dir / args.part2_config)

    # Part 1: 3km A/B ablation (unfreeze_input_proj: true)
    p1_ok = _run_experiment_block(
        tag="kr_3km_unfreeze_proj",
        cfg_path=part1_cfg,
        shards_sub="3km",
        pkg_dir=server_root / "hf_goes_mrms",
        server_root=server_root,
        repo_dir=repo_dir,
        gpu_id=args.gpu,
        train_cutoff=p1_cut,
        eval_deadline=p1_eval_dl,
        base_env=base_env,
        status=status,
        update_fn=_update,
    )
    _log(f"Part 1 (kr_3km_unfreeze_proj) finished: ok={p1_ok}")

    # Part 2: 2km compact (368x384) warm-started from Korean 3km
    if _now_kst() < p2_cut:
        warm_pkg = _resolve_2km_warmstart_pkg(
            server_root=server_root,
            repo_dir=repo_dir,
            gpu_id=args.gpu,
            base_env=base_env,
            deadline_kst=p2_cut,
        )
        status["warmstart_2km_pkg"] = str(warm_pkg)
        p2_ok = _run_experiment_block(
            tag="kr_2km_compact_pilot",
            cfg_path=part2_cfg,
            shards_sub="2km",
            pkg_dir=warm_pkg,
            server_root=server_root,
            repo_dir=repo_dir,
            gpu_id=args.gpu,
            train_cutoff=p2_cut,
            eval_deadline=hard_dl,
            base_env=base_env,
            status=status,
            update_fn=_update,
        )
        _log(f"Part 2 (kr_2km_compact_pilot) finished: ok={p2_ok}")
    else:
        p2_ok = False
        _log("Skipped Part 2: past part2_train_cutoff")

    _update(
        "completed" if (p1_ok and p2_ok) else "completed_partial",
        f"Part1(3km_unfreeze_proj)={p1_ok}, Part2(2km_compact)={p2_ok}",
    )
    return 0 if (p1_ok or p2_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
