"""Scheduled sequential GPU 0 runner: wait -> Phase 0 -> Stage A/B -> Repack -> Coupled val Gate 1-3."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
for _p in (str(_SRC), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.run_server_a6000 import DEFAULT_SERVER_ROOT, query_nvidia_smi

KST = timezone(timedelta(hours=9))


def _now_kst() -> datetime:
    return datetime.now(KST)


def _parse_iso_kst(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=KST)
    return dt.astimezone(KST)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _log(msg: str) -> None:
    print(f"[{_now_kst().strftime('%Y-%m-%d %H:%M:%S KST')}] {msg}", flush=True)


def _is_daemon_process_alive() -> bool:
    try:
        proc = subprocess.run(
            ["pgrep", "-f", "run_tier_s_daemon.py"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except Exception:
        return False


def _is_backfill_ready(server_root: Path) -> tuple[bool, str]:
    manifest_3km = server_root / "shards_tier_s" / "3km" / "manifest.json"
    daemon_status = server_root / "backfill_tier_s" / "daemon_status.json"
    daemon_alive = _is_daemon_process_alive()

    all_done = False
    ready_eps = 0
    if daemon_status.is_file():
        try:
            st = json.loads(daemon_status.read_text(encoding="utf-8"))
            all_done = bool(st.get("all_done", False))
            ready_eps = int(st.get("ready_episodes", 0))
        except Exception:
            pass

    if daemon_alive and not all_done:
        return False, f"daemon still running (ready_eps={ready_eps}, all_done={all_done})"
    if not manifest_3km.is_file():
        return False, f"waiting for {manifest_3km}"
    return True, f"shards ready (ready_eps={ready_eps}, all_done={all_done}, daemon_alive={daemon_alive})"


def _run_subprocess_with_deadline(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    deadline_kst: datetime,
    step_name: str,
) -> tuple[int, bool]:
    """Run ``cmd`` and terminate cleanly if ``deadline_kst`` is reached. Returns ``(rc, timed_out)``."""
    _log(f"START {step_name}: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env)
    while True:
        rc = proc.poll()
        if rc is not None:
            _log(f"END {step_name}: rc={rc}")
            return int(rc), False
        if _now_kst() >= deadline_kst:
            _log(f"DEADLINE REACHED ({deadline_kst.isoformat()}) during {step_name}; sending SIGTERM...")
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                _log(f"{step_name} did not exit after SIGTERM; sending SIGKILL...")
                proc.kill()
                proc.wait(timeout=15)
            return int(proc.returncode or -signal.SIGTERM), True
        time.sleep(15)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Scheduled sequential StormScope-KR GPU 0 pipeline (Phase 0 -> Train -> Repack -> Val Eval)."
    )
    ap.add_argument("--gpu", type=int, default=0, help="Target GPU index (default: 0).")
    ap.add_argument("--config", type=Path, default=Path("configs/kr_3km.yaml"))
    ap.add_argument("--server-root", type=Path, default=DEFAULT_SERVER_ROOT)
    ap.add_argument(
        "--start-at-kst",
        type=str,
        required=True,
        help="ISO-8601 KST start time (e.g. 2026-11-21T10:00:00+09:00).",
    )
    ap.add_argument(
        "--train-cutoff-kst",
        type=str,
        required=True,
        help="Soft training cutoff KST so repack + val eval always finish before reservation end.",
    )
    ap.add_argument(
        "--hard-deadline-kst",
        type=str,
        required=True,
        help="Absolute hard deadline KST before reservation ends (e.g. 2026-11-23T06:50:00+09:00).",
    )
    ap.add_argument("--max-used-mib", type=int, default=1024, help="Idle GPU threshold in MiB.")
    ap.add_argument("--poll-seconds", type=int, default=60, help="Polling interval while waiting.")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved schedule and exit without running.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Supervisor itself stays CPU-only

    repo_dir = Path(__file__).resolve().parents[1]
    cfg_path = args.config if args.config.is_absolute() else (repo_dir / args.config)
    server_root = args.server_root
    status_path = server_root / "pipeline_status.json"

    start_at = _parse_iso_kst(args.start_at_kst)
    train_cutoff = _parse_iso_kst(args.train_cutoff_kst)
    hard_deadline = _parse_iso_kst(args.hard_deadline_kst)

    if not (start_at < train_cutoff < hard_deadline):
        raise ValueError(
            f"Require start_at < train_cutoff < hard_deadline; got {start_at}, {train_cutoff}, {hard_deadline}"
        )

    status: dict[str, Any] = {
        "gpu": args.gpu,
        "config": str(cfg_path),
        "start_at_kst": start_at.isoformat(),
        "train_cutoff_kst": train_cutoff.isoformat(),
        "hard_deadline_kst": hard_deadline.isoformat(),
        "state": "initialized",
        "steps": {},
        "updated_kst": _now_kst().isoformat(),
    }

    def _update(state: str, detail: str = "", **extra: Any) -> None:
        status["state"] = state
        status["detail"] = detail
        status["updated_kst"] = _now_kst().isoformat()
        status.update(extra)
        _atomic_write_json(status_path, status)

    if args.dry_run:
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0

    _update("waiting_start_time", f"Waiting until {start_at.isoformat()}")
    _log(f"Pipeline armed for GPU {args.gpu}: start={start_at.isoformat()}, train_cutoff={train_cutoff.isoformat()}, hard_deadline={hard_deadline.isoformat()}")

    # 1. Wait until scheduled start time
    while _now_kst() < start_at:
        remaining_s = (start_at - _now_kst()).total_seconds()
        _update("waiting_start_time", f"{remaining_s/3600.0:.2f}h remaining until {start_at.isoformat()}")
        time.sleep(min(float(args.poll_seconds), max(1.0, remaining_s)))

    # 2. Wait for Tier S backfill daemon to finish (avoid shard race)
    while True:
        if _now_kst() >= train_cutoff:
            _update("aborted_timeout", "Backfill did not complete before train_cutoff.")
            _log("ABORT: Backfill did not complete before train_cutoff.")
            return 1
        ready, detail = _is_backfill_ready(server_root)
        if ready:
            _log(f"BACKFILL READY: {detail}")
            break
        _update("waiting_backfill", detail)
        _log(f"WAITING BACKFILL: {detail}")
        time.sleep(args.poll_seconds)

    # 3. Wait for target GPU to be idle (respect other job if it ran past 07:00)
    while True:
        if _now_kst() >= train_cutoff:
            _update("aborted_timeout", f"GPU {args.gpu} never became idle before train_cutoff.")
            _log(f"ABORT: GPU {args.gpu} stayed busy past train_cutoff.")
            return 1
        gpus = query_nvidia_smi()
        by_idx = {int(g["index"]): g for g in gpus}
        g_info = by_idx.get(args.gpu)
        if g_info is None:
            _update("failed", f"GPU {args.gpu} not found in nvidia-smi.")
            return 2
        used = int(g_info["memory_used_mib"])
        if used <= args.max_used_mib:
            _log(f"GPU {args.gpu} IDLE ({used}/{g_info['memory_total_mib']} MiB). Launching sequential pipeline!")
            break
        detail = f"GPU {args.gpu} busy ({used} MiB > {args.max_used_mib} MiB); waiting..."
        _update("waiting_gpu_idle", detail)
        _log(detail)
        time.sleep(args.poll_seconds)

    py = sys.executable
    base_env = {**os.environ, "EARTH2STUDIO_VERIFY_CHECKPOINT_HASH": "1"}
    gpu_env = {**base_env, "CUDA_VISIBLE_DEVICES": str(args.gpu)}

    # 4. Step 1: Phase 0 kernel & real-shard backward verification
    _update("phase0", "Running Phase 0 kernel + 2-step shard smoke")
    rc, timed_out = _run_subprocess_with_deadline(
        [
            py,
            str(repo_dir / "scripts" / "run_server_a6000.py"),
            "--mode",
            "phase0",
            "--gpu",
            str(args.gpu),
            "--config",
            str(cfg_path),
            "--server-root",
            str(server_root),
        ],
        env=base_env,
        cwd=repo_dir,
        deadline_kst=train_cutoff,
        step_name="phase0",
    )
    status["steps"]["phase0"] = {"rc": rc, "timed_out": timed_out, "finished_kst": _now_kst().isoformat()}
    if rc != 0:
        _update("failed", f"Phase 0 failed (rc={rc}); stopping before training.")
        return rc

    # 5. Step 2: 3km Stage A -> Stage B -> automatic best_val repack
    _update("train_both", f"Running Stage A -> Stage B -> best_val repack (cutoff {train_cutoff.isoformat()})")
    rc_train, train_timed_out = _run_subprocess_with_deadline(
        [
            py,
            str(repo_dir / "scripts" / "run_server_a6000.py"),
            "--mode",
            "both",
            "--gpu",
            str(args.gpu),
            "--config",
            str(cfg_path),
            "--server-root",
            str(server_root),
        ],
        env=base_env,
        cwd=repo_dir,
        deadline_kst=train_cutoff,
        step_name="train_both",
    )
    status["steps"]["train_both"] = {
        "rc": rc_train,
        "timed_out": train_timed_out,
        "finished_kst": _now_kst().isoformat(),
    }

    # Ensure repacked/kr_3km exists (run fallback repack if training hit cutoff)
    repack_dir = server_root / "repacked" / "kr_3km"
    if train_timed_out or not (repack_dir / "registry.json").is_file():
        if rc_train != 0 and not train_timed_out:
            _update("failed", f"Training exited with rc={rc_train} and no repacked package.")
            return rc_train
        _update("repack_fallback", "Repacking best available checkpoint after cutoff")
        rc_rep, rep_to = _run_subprocess_with_deadline(
            [
                py,
                str(repo_dir / "scripts" / "run_server_a6000.py"),
                "--mode",
                "repack",
                "--gpu",
                str(args.gpu),
                "--config",
                str(cfg_path),
                "--server-root",
                str(server_root),
            ],
            env=base_env,
            cwd=repo_dir,
            deadline_kst=hard_deadline,
            step_name="repack_fallback",
        )
        status["steps"]["repack_fallback"] = {"rc": rc_rep, "timed_out": rep_to, "finished_kst": _now_kst().isoformat()}
        if rc_rep != 0:
            _update("failed", f"Fallback repack failed (rc={rc_rep}).")
            return rc_rep

    # 6. Step 3: Coupled StormScopeGOES + StormScopeMRMS 12-step val rollout inference (+ US zero-shot baseline)
    eval_npz = server_root / "eval_val_3km.npz"
    eval_tel = server_root / "eval_val_3km_telemetry.json"
    _update("infer_val", "Running coupled StormScopeGOES + StormScopeMRMS val 12-step rollout")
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
            str(server_root / "shards_tier_s" / "3km"),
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
        deadline_kst=hard_deadline,
        step_name="infer_val",
    )
    status["steps"]["infer_val"] = {"rc": rc_inf, "timed_out": inf_to, "finished_kst": _now_kst().isoformat()}
    if rc_inf != 0:
        _update("failed", f"Coupled val inference failed (rc={rc_inf}, timed_out={inf_to}).")
        return rc_inf

    # 7. Step 4: Gate 1-3 Go/No-Go Evaluation Report (CPU-only)
    gate_json = server_root / "eval_val_3km_gate.json"
    gate_md = server_root / "eval_val_3km_gate.md"
    _update("evaluate_gate", "Scoring val Gate 1-3 Go/No-Go report")
    cpu_env = {**base_env, "CUDA_VISIBLE_DEVICES": ""}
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
        deadline_kst=hard_deadline,
        step_name="evaluate_gate",
    )
    status["steps"]["evaluate_gate"] = {
        "rc": rc_gate,
        "timed_out": gate_to,
        "gate_json": str(gate_json),
        "gate_md": str(gate_md),
        "finished_kst": _now_kst().isoformat(),
    }
    if rc_gate != 0:
        _update("failed", f"evaluate_gate failed (rc={rc_gate}).")
        return rc_gate

    _update("completed", "All steps (Phase 0 -> Stage A/B -> Repack -> Coupled val Gate 1-3) completed cleanly!")
    _log("PIPELINE COMPLETED CLEANLY!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
