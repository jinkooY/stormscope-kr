"""Overnight GPU 1 bonus runner: 2km Stage B bonus -> 3km r=4 bonus -> official Hold-out test eval.

Uses process-group termination (os.killpg) so cutoffs never leave orphan GPU processes.
Strictly locks CUDA_VISIBLE_DEVICES=1 and enforces hard deadline 08:40 KST.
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


def _run_pg_with_deadline(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    deadline_kst: datetime,
    step_name: str,
) -> tuple[int, bool]:
    """Run cmd in its own process group and kill the entire group cleanly at deadline."""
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


def _score_gate_json(gate_path: Path) -> tuple[bool, float]:
    """Return (gate123_all_pass, tiebreak_csi30_sum) from evaluate_gate JSON."""
    if not gate_path.is_file():
        return False, -1.0
    try:
        data = json.loads(gate_path.read_text(encoding="utf-8"))
        gates = data.get("gates", {})
        g1 = bool(gates.get("gate1_core_skill_and_bias", {}).get("passed", False))
        g2 = bool(gates.get("gate2_spatial_realism_and_dry_fa", {}).get("passed", False))
        g3 = bool(gates.get("gate3_baseline_comparison", {}).get("passed", False))
        # Extract +60m and +90m CSI30 for candidate_raw
        metrics = data.get("candidate_raw", {}) or data.get("metrics", {}).get("candidate_raw", {})
        c60 = float(metrics.get("60", {}).get("csi30", 0.0) or 0.0)
        c90 = float(metrics.get("90", {}).get("csi30", 0.0) or 0.0)
        return (g1 and g2 and g3), (c60 + c90)
    except Exception:
        return False, -1.0


def _run_stage_b_bonus_block(
    *,
    tag: str,
    cfg_path: Path,
    shards_sub: str,
    init_pkg: Path,
    server_root: Path,
    repo_dir: Path,
    gpu_id: int,
    train_cutoff: datetime,
    eval_deadline: datetime,
    base_env: dict[str, str],
    status: dict[str, Any],
    update_fn: Any,
) -> bool:
    py = sys.executable
    gpu_env = {**base_env, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
    cpu_env = {**base_env, "CUDA_VISIBLE_DEVICES": ""}
    repack_dir = server_root / "repacked" / tag

    update_fn(f"{tag}_train", f"Stage B bonus {tag} on GPU {gpu_id} (cutoff {train_cutoff.isoformat()})")
    rc_tr, to_tr = _run_pg_with_deadline(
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
        deadline_kst=train_cutoff,
        step_name=f"{tag}_train",
    )
    status["steps"][f"{tag}_train"] = {"rc": rc_tr, "timed_out": to_tr, "finished_kst": _now_kst().isoformat()}

    if to_tr or not (repack_dir / "registry.json").is_file():
        if rc_tr != 0 and not to_tr:
            _log(f"WARNING: {tag} training failed (rc={rc_tr})")
            return False
        update_fn(f"{tag}_repack", f"Repacking best checkpoint for {tag}")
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
            deadline_kst=eval_deadline,
            step_name=f"{tag}_repack",
        )
        status["steps"][f"{tag}_repack"] = {"rc": rc_rep, "timed_out": to_rep, "finished_kst": _now_kst().isoformat()}
        if rc_rep != 0 or not (repack_dir / "registry.json").is_file():
            return False

    if _now_kst() >= eval_deadline:
        return True

    eval_npz = server_root / f"eval_val_{tag}.npz"
    eval_tel = server_root / f"eval_val_{tag}_telemetry.json"
    update_fn(f"{tag}_infer_val", f"Running coupled val rollout for {tag}")
    rc_inf, to_inf = _run_pg_with_deadline(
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
    status["steps"][f"{tag}_infer_val"] = {"rc": rc_inf, "timed_out": to_inf, "finished_kst": _now_kst().isoformat()}
    if rc_inf != 0:
        return False

    gate_json = server_root / f"eval_val_{tag}_gate.json"
    gate_md = server_root / f"eval_val_{tag}_gate.md"
    update_fn(f"{tag}_evaluate_gate", f"Scoring Gate 1-3 val report for {tag}")
    rc_g, to_g = _run_pg_with_deadline(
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
        "rc": rc_g,
        "timed_out": to_g,
        "gate_json": str(gate_json),
        "gate_md": str(gate_md),
        "finished_kst": _now_kst().isoformat(),
    }
    return rc_g == 0


def _run_test_eval(
    *,
    label: str,
    cfg_path: Path,
    pkg_dir: Path,
    shards_sub: str,
    server_root: Path,
    repo_dir: Path,
    gpu_id: int,
    deadline_kst: datetime,
    base_env: dict[str, str],
    status: dict[str, Any],
    update_fn: Any,
) -> bool:
    py = sys.executable
    gpu_env = {**base_env, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
    cpu_env = {**base_env, "CUDA_VISIBLE_DEVICES": ""}
    eval_npz = server_root / f"eval_test_{label}.npz"
    eval_tel = server_root / f"eval_test_{label}_telemetry.json"
    gate_json = server_root / f"eval_test_{label}_gate.json"
    gate_md = server_root / f"eval_test_{label}_gate.md"

    update_fn(f"test_infer_{label}", f"Running official 14-episode Hold-out test for {label} ({pkg_dir.name})")
    rc_inf, to_inf = _run_pg_with_deadline(
        [
            py,
            str(repo_dir / "scripts" / "infer_eval_npz.py"),
            "--config",
            str(cfg_path),
            "--pkg",
            str(pkg_dir),
            "--goes-pkg",
            str(server_root / "hf_goes_mrms"),
            "--us-baseline-pkg",
            str(server_root / "hf_goes_mrms"),
            "--shards-dir",
            str(server_root / "shards_tier_s" / shards_sub),
            "--split",
            "test",
            "--out-npz",
            str(eval_npz),
            "--telemetry-out",
            str(eval_tel),
            "--device",
            "cuda",
        ],
        env=gpu_env,
        cwd=repo_dir,
        deadline_kst=deadline_kst,
        step_name=f"test_infer_{label}",
    )
    status["steps"][f"test_infer_{label}"] = {
        "rc": rc_inf,
        "timed_out": to_inf,
        "pkg": str(pkg_dir),
        "finished_kst": _now_kst().isoformat(),
    }
    if rc_inf != 0:
        return False

    rc_g, to_g = _run_pg_with_deadline(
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
            "test",
            "--out-json",
            str(gate_json),
            "--out-md",
            str(gate_md),
            "--no-fail-exit",
        ],
        env=cpu_env,
        cwd=repo_dir,
        deadline_kst=deadline_kst,
        step_name=f"test_gate_{label}",
    )
    status["steps"][f"test_gate_{label}"] = {
        "rc": rc_g,
        "timed_out": to_g,
        "gate_json": str(gate_json),
        "gate_md": str(gate_md),
        "finished_kst": _now_kst().isoformat(),
    }
    return rc_g == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--server-root", type=Path, default=DEFAULT_SERVER_ROOT)
    ap.add_argument("--step1-cutoff-kst", default="2026-11-25T03:45:00+09:00")
    ap.add_argument("--step1-eval-deadline-kst", default="2026-11-25T04:10:00+09:00")
    ap.add_argument("--step2-cutoff-kst", default="2026-11-25T07:40:00+09:00")
    ap.add_argument("--step2-eval-deadline-kst", default="2026-11-25T08:00:00+09:00")
    ap.add_argument("--hard-deadline-kst", default="2026-11-25T08:40:00+09:00")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    repo_dir = Path(__file__).resolve().parents[1]
    server_root = args.server_root
    status_path = server_root / "pipeline_gpu1_bonus_status.json"

    s1_cut = _parse_iso_kst(args.step1_cutoff_kst)
    s1_eval = _parse_iso_kst(args.step1_eval_deadline_kst)
    s2_cut = _parse_iso_kst(args.step2_cutoff_kst)
    s2_eval = _parse_iso_kst(args.step2_eval_deadline_kst)
    hard_dl = _parse_iso_kst(args.hard_deadline_kst)

    status: dict[str, Any] = {
        "gpu": args.gpu,
        "plan": "overnight_bonus_2km_stageb_then_3km_r4_then_official_test",
        "step1_cutoff_kst": s1_cut.isoformat(),
        "step2_cutoff_kst": s2_cut.isoformat(),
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

    # Confirm GPU 1 is idle
    gpus = query_nvidia_smi()
    g_info = {int(g["index"]): g for g in gpus}.get(args.gpu)
    if g_info is None or int(g_info["memory_used_mib"]) > 1024:
        _update("aborted_gpu_busy", f"GPU {args.gpu} not idle: {g_info}")
        return 1

    base_env = {**os.environ, "EARTH2STUDIO_VERIFY_CHECKPOINT_HASH": "1"}

    # Bonus Step 1: 2km Compact Stage B deepening (r=2 35 + r=4 25) from v1 ALL-PASS package
    ok_2km_bonus = _run_stage_b_bonus_block(
        tag="kr_2km_compact_bonus",
        cfg_path=repo_dir / "configs" / "kr_2km_compact_bonus.yaml",
        shards_sub="2km",
        init_pkg=server_root / "repacked" / "kr_2km_compact_v1_gate123_pass",
        server_root=server_root,
        repo_dir=repo_dir,
        gpu_id=args.gpu,
        train_cutoff=s1_cut,
        eval_deadline=s1_eval,
        base_env=base_env,
        status=status,
        update_fn=_update,
    )

    # Bonus Step 2: 3km r=4 Stage B deepening (r=4 50) from v1 ALL-PASS package
    ok_3km_bonus = False
    if _now_kst() < s2_cut:
        ok_3km_bonus = _run_stage_b_bonus_block(
            tag="kr_3km_r4_bonus",
            cfg_path=repo_dir / "configs" / "kr_3km_r4_bonus.yaml",
            shards_sub="3km",
            init_pkg=server_root / "repacked" / "kr_3km_v1_gate123_pass",
            server_root=server_root,
            repo_dir=repo_dir,
            gpu_id=args.gpu,
            train_cutoff=s2_cut,
            eval_deadline=s2_eval,
            base_env=base_env,
            status=status,
            update_fn=_update,
        )

    # Bonus Step 3: Select best val-passing 3km and 2km packages and run 1x Hold-out test (14 eps)
    v1_3km_pass, v1_3km_s = _score_gate_json(server_root / "eval_val_3km_gate.json")
    bn_3km_pass, bn_3km_s = _score_gate_json(server_root / "eval_val_kr_3km_r4_bonus_gate.json")
    if bn_3km_pass and (not v1_3km_pass or bn_3km_s > v1_3km_s):
        best_3km_pkg = server_root / "repacked" / "kr_3km_r4_bonus"
        best_3km_cfg = repo_dir / "configs" / "kr_3km_r4_bonus.yaml"
    else:
        best_3km_pkg = server_root / "repacked" / "kr_3km_v1_gate123_pass"
        best_3km_cfg = repo_dir / "configs" / "kr_3km_a6000_34h.yaml"

    v1_2km_pass, v1_2km_s = _score_gate_json(server_root / "eval_val_kr_2km_compact_pilot_gate.json")
    bn_2km_pass, bn_2km_s = _score_gate_json(server_root / "eval_val_kr_2km_compact_bonus_gate.json")
    if bn_2km_pass and (not v1_2km_pass or bn_2km_s > v1_2km_s):
        best_2km_pkg = server_root / "repacked" / "kr_2km_compact_bonus"
        best_2km_cfg = repo_dir / "configs" / "kr_2km_compact_bonus.yaml"
    else:
        best_2km_pkg = server_root / "repacked" / "kr_2km_compact_v1_gate123_pass"
        best_2km_cfg = repo_dir / "configs" / "kr_2km_compact_pilot_a6000.yaml"

    status["selected_for_test"] = {
        "3km": {"pkg": str(best_3km_pkg), "v1_score": v1_3km_s, "bonus_score": bn_3km_s, "bonus_pass": bn_3km_pass},
        "2km": {"pkg": str(best_2km_pkg), "v1_score": v1_2km_s, "bonus_score": bn_2km_s, "bonus_pass": bn_2km_pass},
    }

    ok_t3 = False
    ok_t2 = False
    if _now_kst() < hard_dl:
        ok_t3 = _run_test_eval(
            label="3km_final",
            cfg_path=best_3km_cfg,
            pkg_dir=best_3km_pkg,
            shards_sub="3km",
            server_root=server_root,
            repo_dir=repo_dir,
            gpu_id=args.gpu,
            deadline_kst=hard_dl,
            base_env=base_env,
            status=status,
            update_fn=_update,
        )
    if _now_kst() < hard_dl:
        ok_t2 = _run_test_eval(
            label="2km_final",
            cfg_path=best_2km_cfg,
            pkg_dir=best_2km_pkg,
            shards_sub="2km",
            server_root=server_root,
            repo_dir=repo_dir,
            gpu_id=args.gpu,
            deadline_kst=hard_dl,
            base_env=base_env,
            status=status,
            update_fn=_update,
        )

    _update(
        "completed",
        f"2km_bonus={ok_2km_bonus}, 3km_r4_bonus={ok_3km_bonus}, test_3km={ok_t3}, test_2km={ok_t2}",
    )
    _log("GPU 1 OVERNIGHT BONUS PIPELINE COMPLETED CLEANLY!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
