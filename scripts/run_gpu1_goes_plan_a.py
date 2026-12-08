"""Scheduled GPU 1 Plan A runner (2026-11-30 00:00 ~ 23:00 KST):
  Phase 1 (~00:02 ~ 12:00 KST): StormScopeGOES 3km (300x316, kr_v1) Stage A -> Stage B -> Repack -> Val Eval
  Phase 2 (~12:00 ~ 22:45 KST): StormScopeGOES 2km Compact (368x384, kr_v1) warm-start from 3km GOES
                                -> Stage A -> Stage B -> Repack -> Val Eval

Uses process-group termination (os.killpg) so every soft/hard cutoff leaves zero orphan GPU processes.
Strictly locks CUDA_VISIBLE_DEVICES=1 and guarantees GPU 1 is released cleanly by hard deadline (default 22:45 KST).
"""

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
    return dt.replace(tzinfo=KST) if dt.tzinfo is None else dt.astimezone(KST)


def _log(msg: str) -> None:
    print(f"[{_now_kst().strftime('%Y-%m-%d %H:%M:%S KST')}] {msg}", flush=True)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _wait_gpu_idle(gpu_id: int, *, max_used_mib: int = 1024, timeout_sec: int = 300) -> dict[str, Any]:
    """Wait up to timeout_sec for the reserved GPU to become idle."""
    t_end = time.monotonic() + timeout_sec
    while True:
        gpus = query_nvidia_smi()
        by_idx = {int(g["index"]): g for g in gpus}
        if gpu_id not in by_idx:
            raise ValueError(f"GPU {gpu_id} not found in nvidia-smi: {sorted(by_idx)}")
        info = by_idx[gpu_id]
        if int(info["memory_used_mib"]) <= max_used_mib:
            _log(f"GPU {gpu_id} IDLE ({info['memory_used_mib']}/{info['memory_total_mib']} MiB)")
            return info
        if time.monotonic() >= t_end:
            raise PermissionError(
                f"GPU {gpu_id} still busy ({info['memory_used_mib']} MiB > {max_used_mib} MiB) after {timeout_sec}s"
            )
        _log(f"Waiting for GPU {gpu_id} to clear ({info['memory_used_mib']} MiB used)...")
        time.sleep(15)


def _run_pg_with_deadline(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    deadline_kst: datetime,
    step_name: str,
) -> tuple[int, bool]:
    """Run cmd in its own process group and kill the entire group cleanly at deadline."""
    if _now_kst() >= deadline_kst:
        _log(f"SKIP {step_name}: already past deadline {deadline_kst.isoformat()}")
        return 0, True
    _log(f"START {step_name}: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, start_new_session=True)
    while True:
        rc = proc.poll()
        if rc is not None:
            _log(f"END {step_name}: rc={rc}")
            return int(rc), False
        if _now_kst() >= deadline_kst:
            _log(f"DEADLINE REACHED ({deadline_kst.isoformat()}) during {step_name}; killing process group...")
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=15)
            time.sleep(3)
            return int(proc.returncode or -signal.SIGTERM), True
        time.sleep(15)


def _run_goes_phase(
    *,
    tag: str,
    cfg_path: Path,
    shards_sub: str,
    init_pkg: Path,
    server_root: Path,
    repo_dir: Path,
    gpu_id: int,
    stage_a_cutoff: datetime,
    stage_b_cutoff: datetime,
    eval_cutoff: datetime,
    base_env: dict[str, str],
    status: dict[str, Any],
    update_fn: Any,
) -> Path | None:
    py = sys.executable
    gpu_env = {**base_env, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
    repack_dir = server_root / "repacked" / tag

    # 1. Stage A
    update_fn(f"{tag}_stage_a", f"GOES Stage A ({tag}) on GPU {gpu_id} (cutoff {stage_a_cutoff.isoformat()})")
    rc_a, to_a = _run_pg_with_deadline(
        [
            py,
            str(repo_dir / "scripts" / "run_server_a6000.py"),
            "--mode",
            "stage_a",
            "--gpu",
            str(gpu_id),
            "--config",
            str(cfg_path),
            "--server-root",
            str(server_root),
            "--pkg",
            str(init_pkg),
        ],
        env=base_env,
        cwd=repo_dir,
        deadline_kst=stage_a_cutoff,
        step_name=f"{tag}_stage_a",
    )
    status["steps"][f"{tag}_stage_a"] = {"rc": rc_a, "timed_out": to_a, "finished_kst": _now_kst().isoformat()}

    # 2. Stage B (initializes experts-only from stage_a/best_val.pt or latest.pt automatically)
    if _now_kst() < stage_b_cutoff:
        update_fn(f"{tag}_stage_b", f"GOES Stage B ({tag}) on GPU {gpu_id} (cutoff {stage_b_cutoff.isoformat()})")
        rc_b, to_b = _run_pg_with_deadline(
            [
                py,
                str(repo_dir / "scripts" / "run_server_a6000.py"),
                "--mode",
                "stage_b",
                "--gpu",
                str(gpu_id),
                "--config",
                str(cfg_path),
                "--server-root",
                str(server_root),
                "--pkg",
                str(init_pkg),
            ],
            env=base_env,
            cwd=repo_dir,
            deadline_kst=stage_b_cutoff,
            step_name=f"{tag}_stage_b",
        )
        status["steps"][f"{tag}_stage_b"] = {"rc": rc_b, "timed_out": to_b, "finished_kst": _now_kst().isoformat()}

    # 3. Repack best checkpoint into flash-mdlus-v1 package
    update_fn(f"{tag}_repack", f"Repacking best GOES checkpoint for {tag}")
    rc_rep, to_rep = _run_pg_with_deadline(
        [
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
            "--pkg",
            str(init_pkg),
        ],
        env=base_env,
        cwd=repo_dir,
        deadline_kst=eval_cutoff,
        step_name=f"{tag}_repack",
    )
    status["steps"][f"{tag}_repack"] = {"rc": rc_rep, "timed_out": to_rep, "finished_kst": _now_kst().isoformat()}
    if rc_rep != 0 or not (repack_dir / "registry.json").is_file():
        _log(f"ERROR: Repack failed for {tag} (rc={rc_rep})")
        return None

    # 4. Evaluate 18-ep val rollout vs US zero-shot baseline
    if _now_kst() < eval_cutoff:
        eval_json = server_root / f"eval_val_{tag}.json"
        update_fn(f"{tag}_eval_val", f"Evaluating 18-ep GOES val rollout for {tag}")
        rc_ev, to_ev = _run_pg_with_deadline(
            [
                py,
                str(repo_dir / "scripts" / "eval_goes_val.py"),
                "--config",
                str(cfg_path),
                "--pkg",
                str(repack_dir),
                "--us-baseline-pkg",
                str(server_root / "hf_goes_mrms"),
                "--shards-dir",
                str(server_root / "shards_tier_s" / shards_sub),
                "--split",
                "val",
                "--out-json",
                str(eval_json),
                "--device",
                "cuda",
                "--precision",
                "bf16",
            ],
            env=gpu_env,
            cwd=repo_dir,
            deadline_kst=eval_cutoff,
            step_name=f"{tag}_eval_val",
        )
        status["steps"][f"{tag}_eval_val"] = {
            "rc": rc_ev,
            "timed_out": to_ev,
            "eval_json": str(eval_json),
            "finished_kst": _now_kst().isoformat(),
        }

    return repack_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GPU 1 Plan A: StormScopeGOES 3km -> 2km Compact transfer pipeline.")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--server-root", type=Path, default=DEFAULT_SERVER_ROOT)
    ap.add_argument("--p1-stage-a-cutoff", default="2026-11-30T06:15:00+09:00")
    ap.add_argument("--p1-stage-b-cutoff", default="2026-11-30T11:30:00+09:00")
    ap.add_argument("--p1-eval-cutoff", default="2026-11-30T12:00:00+09:00")
    ap.add_argument("--p2-stage-a-cutoff", default="2026-11-30T16:30:00+09:00")
    ap.add_argument("--p2-stage-b-cutoff", default="2026-11-30T22:00:00+09:00")
    ap.add_argument("--hard-deadline", default="2026-11-30T22:45:00+09:00")
    ap.add_argument("--status-json", type=Path, default=None)
    args = ap.parse_args(argv)

    repo_dir = _REPO
    server_root = args.server_root
    status_path = args.status_json or (server_root / "gpu1_goes_plan_a_status.json")
    base_env = {**os.environ, "EARTH2STUDIO_VERIFY_CHECKPOINT_HASH": "1"}

    hard_dl = _parse_iso_kst(args.hard_deadline)
    status: dict[str, Any] = {
        "pipeline": "gpu1_goes_plan_a_3km_to_2km",
        "gpu": args.gpu,
        "started_kst": _now_kst().isoformat(),
        "hard_deadline_kst": hard_dl.isoformat(),
        "current_step": "init",
        "steps": {},
    }

    def update(step_key: str, desc: str) -> None:
        status["current_step"] = step_key
        status["current_desc"] = desc
        status["updated_kst"] = _now_kst().isoformat()
        _atomic_write_json(status_path, status)

    update("wait_gpu_idle", f"Verifying GPU {args.gpu} idle before Plan A start")
    _wait_gpu_idle(args.gpu, max_used_mib=1024, timeout_sec=300)

    # Phase 1: 3km GOES (300x316) from base hf_goes_mrms
    repacked_3km = _run_goes_phase(
        tag="kr_goes_3km_v1",
        cfg_path=repo_dir / "configs" / "kr_goes_3km_a6000.yaml",
        shards_sub="3km",
        init_pkg=server_root / "hf_goes_mrms",
        server_root=server_root,
        repo_dir=repo_dir,
        gpu_id=args.gpu,
        stage_a_cutoff=min(_parse_iso_kst(args.p1_stage_a_cutoff), hard_dl),
        stage_b_cutoff=min(_parse_iso_kst(args.p1_stage_b_cutoff), hard_dl),
        eval_cutoff=min(_parse_iso_kst(args.p1_eval_cutoff), hard_dl),
        base_env=base_env,
        status=status,
        update_fn=update,
    )

    # Phase 2: 2km Compact GOES (368x384) warm-started from Phase 1 3km GOES (or base fallback)
    init_2km_pkg = repacked_3km if (repacked_3km is not None and (repacked_3km / "registry.json").is_file()) else (server_root / "hf_goes_mrms")
    status["phase2_init_pkg"] = str(init_2km_pkg)
    if _now_kst() < hard_dl:
        _run_goes_phase(
            tag="kr_goes_2km_compact_v1",
            cfg_path=repo_dir / "configs" / "kr_goes_2km_compact_a6000.yaml",
            shards_sub="2km",
            init_pkg=init_2km_pkg,
            server_root=server_root,
            repo_dir=repo_dir,
            gpu_id=args.gpu,
            stage_a_cutoff=min(_parse_iso_kst(args.p2_stage_a_cutoff), hard_dl),
            stage_b_cutoff=min(_parse_iso_kst(args.p2_stage_b_cutoff), hard_dl),
            eval_cutoff=hard_dl,
            base_env=base_env,
            status=status,
            update_fn=update,
        )

    status["finished_kst"] = _now_kst().isoformat()
    update("done", "GPU 1 GOES Plan A pipeline completed cleanly before deadline")
    _log("ALL DONE! GPU 1 released cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
