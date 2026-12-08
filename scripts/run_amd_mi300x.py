"""Unified AMD Cloud MI300X (192GB ROCm) runner for StormScope-KR Option A ($100 credit).

Modes:
  - ``phase0``  : 15-min ROCm / NATTEN verification gate (3km GOES + 2km MRMS) before spending budget,
    then a Stage B speed probe (3km and 2km, rollout 6) against the A6000 reference that picks the
    budget plan or tells you to terminate the instance (stop-loss, exit code 3).
  - ``session1``: Tier S (143 eps) — StormScopeGOES 3km -> 2km Compact + 2km Hold-out test 4-Gate + Coupled eval.
  - ``session2``: Option A Tier M (500 eps) — MRMS 3km -> 2km Compact + GOES 3km -> 2km Compact + Coupled 4-Gate
    + Gate 5 (winter echo retention). The 3km MRMS arm starts from the US original by default
    (``--mrms-3km-arms``), ``--mrms-res`` runs 3km or 2km alone, ``--skip-goes`` leaves the satellite
    models to the A6000 server, and ``--live-cases`` runs Gate 6 (live winter regression vs the US original).

Includes process-group wall-clock budget guard (``--max-hours``) so credit never overflows.
Training stops ``--eval-reserve-hours`` before that deadline so the hold-out evaluations always
get budget, and ``--sync-cmd`` runs after every finished stage (not only at the end) so a crash
or budget cutoff never loses packages that were already repacked.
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

from stormscope_kr.config import load_config

KST = timezone(timedelta(hours=9))
DEFAULT_CLOUD_ROOT = Path("/workspace/stormscope_kr")

# A6000 Stage B reference, rollout 6, batch 1, grad_accum 1, bf16 (RTX A6000, 2026-12-03).
A6000_STAGEB_R6_S_PER_STEP: dict[str, float] = {"3km": 48.4, "2km": 71.7}
PROBE_CONFIGS: dict[str, str] = {
    "3km": "configs/kr_3km_tier_m_usbase_mi300x.yaml",
    "2km": "configs/kr_2km_compact_tier_m_mi300x.yaml",
}
EXIT_STOP_LOSS = 3


def _now_kst() -> datetime:
    return datetime.now(KST)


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
    deadline_monotonic: float,
    step_name: str,
    log_path: Path | None = None,
) -> tuple[int, bool]:
    """Run cmd in its own process group and terminate cleanly if wall-clock budget expires."""
    if time.monotonic() >= deadline_monotonic:
        _log(f"SKIP {step_name}: wall-clock budget reached")
        return 0, True
    _log(f"START {step_name}: {' '.join(cmd)}")
    log_fh = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "w", encoding="utf-8")
    try:
        return _wait_pg(cmd, env=env, cwd=cwd, deadline_monotonic=deadline_monotonic, step_name=step_name, log_fh=log_fh)
    finally:
        if log_fh is not None:
            log_fh.close()


def _wait_pg(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    deadline_monotonic: float,
    step_name: str,
    log_fh: Any = None,
) -> tuple[int, bool]:
    out = {} if log_fh is None else {"stdout": log_fh, "stderr": subprocess.STDOUT}
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, start_new_session=True, **out)
    while True:
        rc = proc.poll()
        if rc is not None:
            _log(f"END {step_name}: rc={rc}")
            return int(rc), False
        if time.monotonic() >= deadline_monotonic:
            _log(f"BUDGET DEADLINE REACHED during {step_name}; terminating process group...")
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
            time.sleep(2)
            return int(proc.returncode or -signal.SIGTERM), True
        time.sleep(10)


def _parse_probe_log(text: str) -> dict[str, Any]:
    """Steady-state Stage B s/step (median, first logged step dropped) and NATTEN backend from a train.py log."""
    import re
    import statistics

    secs = [float(m.group(1)) for m in re.finditer(r"\[StageB r=\d+\] step \d+/\d+ .*?s/step=([0-9.]+)", text)]
    steady = secs[1:] if len(secs) > 1 else secs
    backend = None
    m = re.search(r"NATTEN backend configured: (\{.*\})", text)
    if m:
        try:
            backend = json.loads(m.group(1)).get("backend")
        except json.JSONDecodeError:
            backend = None
    return {"s_per_step": statistics.median(steady) if steady else None, "n_logged": len(secs), "natten_backend": backend}


def _speed_verdict(ratios: dict[str, float | None], backends: list[str | None]) -> dict[str, Any]:
    """Map MI300X/A6000 Stage B speed ratios to the budget plan of docs/AMD_READINESS_CHECK_20261203.md §5."""
    if not ratios or any(r is None for r in ratios.values()):
        return {"min_ratio": None, "plan": "stop_loss", "stop_loss": True,
                "reason": "Stage B probe failed or timed out"}
    r = min(float(v) for v in ratios.values())
    if r < 1.5:
        plan, reason = "stop_loss", f"speed ratio {r:.2f} < 1.5"
    elif "sdpa_na2d" in backends and r < 2.0:
        plan, reason = "stop_loss", f"sdpa_na2d fallback and speed ratio {r:.2f} < 2.0"
    elif r >= 3.0:
        plan, reason = "plan1", f"speed ratio {r:.2f} >= 3: current Tier M settings"
    elif r >= 2.0:
        plan, reason = "plan2", f"speed ratio {r:.2f} in [2, 3): shorten Stage B"
    else:
        plan, reason = "plan2_cut_stage_a", f"speed ratio {r:.2f} in [1.5, 2): shorten Stage B and 3km Stage A"
    return {"min_ratio": round(r, 3), "plan": plan, "stop_loss": plan == "stop_loss", "reason": reason}


PLANS = ("plan1", "plan2", "plan2_cut_stage_a")
PLAN2_CUT_STAGE_A_3KM_STEPS = 10_000


def _plan_config(cfg_path: Path, plan: str, work_root: Path) -> Path:
    """Return the training YAML for a budget plan (docs/AMD_READINESS_CHECK_20261203.md §5).

    plan1 keeps the file as is. plan2 halves the 2-step Stage B phase and halves grad_accum of the
    4/6-step phases (half the samples per step). plan2_cut_stage_a also cuts 3km Stage A to 10,000
    steps. The derived file keeps the same name, so checkpoint and repack paths do not change.
    """
    if plan == "plan1":
        return cfg_path
    if plan not in PLANS:
        raise ValueError(f"Unknown plan {plan!r}; expected one of {PLANS}")
    import yaml

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    b = cfg["stage_b"]
    phases = b.get("rollout_curriculum") or []
    for ph in phases:
        if int(ph["rollout_steps"]) <= 2:
            ph["steps"] = max(1, int(ph["steps"]) // 2)
        else:
            ph["grad_accum"] = max(1, int(ph.get("grad_accum", 1)) // 2)
    if phases:
        b["max_steps"] = sum(int(ph["steps"]) for ph in phases)
    if plan == "plan2_cut_stage_a" and "3km" in cfg_path.stem:
        a = cfg["stage_a"]
        a["max_steps"] = min(int(a["max_steps"]), PLAN2_CUT_STAGE_A_3KM_STEPS)
    out = work_root / "plan_configs" / plan / cfg_path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out


def _resolve_plan(requested: str, work_root: Path) -> tuple[str, str]:
    """``auto`` takes Phase 0's ``speed_verdict.plan``; without a verdict it falls back to plan1."""
    if requested != "auto":
        return requested, "explicit"
    phase0 = work_root / "amd_mi300x_phase0_status.json"
    try:
        verdict = json.loads(phase0.read_text(encoding="utf-8")).get("speed_verdict") or {}
    except (OSError, ValueError):
        verdict = {}
    plan = verdict.get("plan")
    if plan is None:
        return "plan1", "default (no Phase 0 speed verdict)"
    return str(plan), f"phase0 speed_verdict ({verdict.get('reason', '')})"


def _write_probe_config(base_cfg: Path, out_cfg: Path, label: str, steps: int) -> None:
    import yaml

    cfg = yaml.safe_load(base_cfg.read_text(encoding="utf-8"))
    cfg["name"] = f"phase0_probe_{label}"
    b = cfg["stage_b"]
    b.update(max_steps=steps, rollout_steps=6, batch_size=1, grad_accum=1, log_every_steps=1,
             eval_every_steps=10**6, rollout_eval_every_steps=10**6, block_checkpointing=False, warmup_steps=1)
    b["rollout_curriculum"] = [dict(steps=steps, rollout_steps=6, batch_size=1, grad_accum=1)]
    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _run_stageb_speed_probe(
    *,
    label: str,
    shards_dir: Path,
    pkg: Path,
    work_root: Path,
    repo_dir: Path,
    env: dict[str, str],
    deadline_monotonic: float,
    steps: int = 4,
) -> dict[str, Any]:
    """Run a few Stage B rollout-6 steps (batch 1) and compare with the A6000 reference."""
    probe_dir = work_root / "phase0_probe" / label
    cfg_path = probe_dir / "probe.yaml"
    log_path = probe_dir / "train.log"
    _write_probe_config(repo_dir / PROBE_CONFIGS[label], cfg_path, label, steps)
    rc, timed_out = _run_pg_with_deadline(
        [sys.executable, str(repo_dir / "scripts" / "train.py"), "--config", str(cfg_path), "--stage", "b",
         "--pkg", str(pkg), "--shards-dir", str(shards_dir), "--checkpoint-dir", str(probe_dir / "ckpt"),
         "--precision", "bf16", "--num-workers", "2", "--no-val", "--device", "cuda"],
        env=env,
        cwd=repo_dir,
        deadline_monotonic=deadline_monotonic,
        step_name=f"phase0_stageb_probe_{label}",
        log_path=log_path,
    )
    parsed = _parse_probe_log(log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else "")
    sec = parsed["s_per_step"] if rc == 0 and not timed_out else None
    ratio = round(A6000_STAGEB_R6_S_PER_STEP[label] / sec, 3) if sec else None
    return {"rc": rc, "timed_out": timed_out, **parsed, "a6000_s_per_step": A6000_STAGEB_R6_S_PER_STEP[label],
            "speed_ratio": ratio, "log": str(log_path)}


def _find_best_ckpt(ckpt_root: Path) -> Path | None:
    for rel in (
        "stage_b/best_val.pt",
        "stage_b/latest.pt",
        "stage_a/best_val.pt",
        "stage_a/latest.pt",
        "latest.pt",
    ):
        cand = ckpt_root / rel
        if cand.is_file():
            return cand
    return None


def _run_train_and_repack(
    *,
    cfg_path: Path,
    shards_dir: Path,
    init_pkg: Path,
    work_root: Path,
    repo_dir: Path,
    env: dict[str, str],
    deadline_monotonic: float,
    status: dict[str, Any],
    update_fn: Any,
    num_workers: int = 8,
) -> Path | None:
    cfg = load_config(cfg_path)
    tag = cfg.name
    ckpt_dir = work_root / "checkpoints" / tag
    repack_dir = work_root / "repacked" / tag
    py = sys.executable

    update_fn(f"{tag}_train", f"Training {tag} (Stage A -> Stage B) on AMD MI300X")
    rc, timed_out = _run_pg_with_deadline(
        [
            py,
            str(repo_dir / "scripts" / "train.py"),
            "--config",
            str(cfg_path),
            "--stage",
            "both",
            "--pkg",
            str(init_pkg),
            "--shards-dir",
            str(shards_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--device",
            "cuda",
            "--precision",
            "bf16",
            "--num-workers",
            str(num_workers),
            "--resume",
            "--repack-out",
            str(repack_dir),
        ],
        env=env,
        cwd=repo_dir,
        deadline_monotonic=deadline_monotonic,
        step_name=f"{tag}_train",
    )
    status["steps"][f"{tag}_train"] = {
        "rc": rc,
        "timed_out": timed_out,
        "finished_kst": _now_kst().isoformat(),
    }

    # If interrupted by budget cutoff before train.py's built-in repack, repack best checkpoint now
    if not (repack_dir / "registry.json").is_file():
        best_ckpt = _find_best_ckpt(ckpt_dir)
        if best_ckpt is not None:
            update_fn(f"{tag}_repack", f"Repacking best checkpoint {best_ckpt.name} for {tag}")
            rc_rep, _ = _run_pg_with_deadline(
                [
                    py,
                    str(repo_dir / "scripts" / "repack_mdlus.py"),
                    "--config",
                    str(cfg_path),
                    "--pkg",
                    str(init_pkg),
                    "--checkpoint",
                    str(best_ckpt),
                    "--out-dir",
                    str(repack_dir),
                ],
                env=env,
                cwd=repo_dir,
                deadline_monotonic=time.monotonic() + 900,  # 15m grace for repack
                step_name=f"{tag}_repack",
            )
            status["steps"][f"{tag}_repack"] = {
                "rc": rc_rep,
                "checkpoint": str(best_ckpt),
                "finished_kst": _now_kst().isoformat(),
            }

    return repack_dir if (repack_dir / "registry.json").is_file() else None


def _run_goes_eval(
    *,
    tag: str,
    cfg_path: Path,
    repack_dir: Path,
    base_pkg: Path,
    shards_dir: Path,
    split: str,
    work_root: Path,
    repo_dir: Path,
    env: dict[str, str],
    deadline_monotonic: float,
    status: dict[str, Any],
    update_fn: Any,
) -> None:
    out_json = work_root / "evals" / f"eval_{split}_{tag}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    update_fn(f"{tag}_eval_{split}", f"Evaluating GOES {tag} on {split} split")
    rc, timed_out = _run_pg_with_deadline(
        [
            sys.executable,
            str(repo_dir / "scripts" / "eval_goes_val.py"),
            "--config",
            str(cfg_path),
            "--pkg",
            str(repack_dir),
            "--us-baseline-pkg",
            str(base_pkg),
            "--shards-dir",
            str(shards_dir),
            "--split",
            split,
            "--out-json",
            str(out_json),
            "--device",
            "cuda",
            "--precision",
            "bf16",
        ],
        env=env,
        cwd=repo_dir,
        deadline_monotonic=deadline_monotonic,
        step_name=f"{tag}_eval_{split}",
    )
    status["steps"][f"{tag}_eval_{split}"] = {
        "rc": rc,
        "timed_out": timed_out,
        "out_json": str(out_json),
        "finished_kst": _now_kst().isoformat(),
    }


def _run_mrms_gate_eval(
    *,
    tag: str,
    cfg_path: Path,
    mrms_pkg: Path,
    goes_pkg: Path,
    goes_coord_profile: str,
    base_pkg: Path,
    shards_dir: Path,
    split: str,
    work_root: Path,
    repo_dir: Path,
    env: dict[str, str],
    deadline_monotonic: float,
    status: dict[str, Any],
    update_fn: Any,
) -> None:
    eval_dir = work_root / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_npz = eval_dir / f"eval_{split}_{tag}.npz"
    out_tel = eval_dir / f"eval_{split}_{tag}_telemetry.json"
    out_gate_json = eval_dir / f"eval_{split}_{tag}_gate.json"
    out_gate_md = eval_dir / f"eval_{split}_{tag}_gate.md"

    update_fn(f"{tag}_infer_{split}", f"Running coupled rollout {tag} ({goes_coord_profile}) on {split}")
    rc_inf, to_inf = _run_pg_with_deadline(
        [
            sys.executable,
            str(repo_dir / "scripts" / "infer_eval_npz.py"),
            "--config",
            str(cfg_path),
            "--pkg",
            str(mrms_pkg),
            "--goes-pkg",
            str(goes_pkg),
            "--goes-coord-profile",
            goes_coord_profile,
            "--us-baseline-pkg",
            str(base_pkg),
            "--shards-dir",
            str(shards_dir),
            "--split",
            split,
            "--out-npz",
            str(out_npz),
            "--telemetry-out",
            str(out_tel),
            "--device",
            "cuda",
        ],
        env=env,
        cwd=repo_dir,
        deadline_monotonic=deadline_monotonic,
        step_name=f"{tag}_infer_{split}",
    )
    status["steps"][f"{tag}_infer_{split}"] = {"rc": rc_inf, "timed_out": to_inf, "out_npz": str(out_npz)}
    if rc_inf != 0 or not out_npz.is_file():
        return

    update_fn(f"{tag}_gate_{split}", f"Running 4-Gate evaluation for {tag} ({split})")
    rc_g, to_g = _run_pg_with_deadline(
        [
            sys.executable,
            str(repo_dir / "scripts" / "evaluate_gate.py"),
            "--npz",
            str(out_npz),
            "--telemetry",
            str(out_tel),
            "--declared-split",
            split,
            "--no-fail-exit",
            "--out-json",
            str(out_gate_json),
            "--out-md",
            str(out_gate_md),
        ],
        env=env,
        cwd=repo_dir,
        deadline_monotonic=time.monotonic() + 600,
        step_name=f"{tag}_gate_{split}",
    )
    status["steps"][f"{tag}_gate_{split}"] = {
        "rc": rc_g,
        "timed_out": to_g,
        "out_gate_json": str(out_gate_json),
        "out_gate_md": str(out_gate_md),
    }

    # Gate 5 (cold-season echo retention). It FAILs on a split with no KST Nov-Mar episodes,
    # which is the point: a summer-only test set must not look like a pass.
    out_g5 = eval_dir / f"eval_{split}_{tag}_gate5.json"
    statics = sorted(shards_dir.glob("static_*.npz"))
    g5_cmd = [
        sys.executable,
        str(repo_dir / "scripts" / "evaluate_winter_gates.py"),
        "gate5",
        "--npz",
        str(out_npz),
        "--out-json",
        str(out_g5),
        "--no-fail-exit",
    ]
    if statics:
        g5_cmd += ["--static", str(statics[0])]
    update_fn(f"{tag}_gate5_{split}", f"Running Gate 5 (winter echo retention) for {tag} ({split})")
    rc_5, to_5 = _run_pg_with_deadline(
        g5_cmd,
        env=env,
        cwd=repo_dir,
        deadline_monotonic=time.monotonic() + 600,
        step_name=f"{tag}_gate5_{split}",
    )
    status["steps"][f"{tag}_gate5_{split}"] = {
        "rc": rc_5,
        "timed_out": to_5,
        "out_json": str(out_g5),
        "passed": _gate_passed(out_g5),
    }


def _gate_passed(path: Path) -> bool | None:
    try:
        return bool(json.loads(path.read_text(encoding="utf-8"))["passed"])
    except (OSError, ValueError, KeyError):
        return None


def _run_live_gate6(
    *,
    tag: str,
    mrms_pkg: Path,
    goes_pkg: Path,
    goes_coord_profile: str,
    base_pkg: Path,
    live_cases: Path,
    live_inv: Path,
    work_root: Path,
    repo_dir: Path,
    env: dict[str, str],
    deadline_monotonic: float,
    status: dict[str, Any],
    update_fn: Any,
) -> None:
    """Gate 6: candidate vs the US original on archived live winter cases (2km compact grid)."""
    out_json = work_root / "evals" / f"gate6_live_{tag}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(repo_dir / "scripts" / "evaluate_winter_gates.py"),
        "gate6",
        "--cases",
        str(live_cases),
        "--inv",
        str(live_inv),
        "--candidate-pkg",
        str(mrms_pkg),
        "--baseline-pkg",
        str(base_pkg),
        "--device",
        "cuda",
        "--out-json",
        str(out_json),
        "--no-fail-exit",
    ]
    if goes_pkg != base_pkg:
        cmd += ["--goes-pkg", str(goes_pkg), "--goes-coord-norm", goes_coord_profile]
    update_fn(f"{tag}_gate6_live", f"Running Gate 6 (live winter regression vs US original) for {tag}")
    rc, to = _run_pg_with_deadline(
        cmd, env=env, cwd=repo_dir, deadline_monotonic=deadline_monotonic, step_name=f"{tag}_gate6_live"
    )
    status["steps"][f"{tag}_gate6_live"] = {
        "rc": rc,
        "timed_out": to,
        "out_json": str(out_json),
        "passed": _gate_passed(out_json),
    }


def _maybe_sync_results(
    sync_cmd: str | None,
    *,
    cwd: Path,
    env: dict[str, str],
    reason: str = "final",
    timeout_s: float = 1800.0,
) -> int | None:
    """Run the artifact sync command; never raises, so a failed upload cannot abort training."""
    if not sync_cmd:
        return None
    _log(f"SYNC RESULTS ({reason}): {sync_cmd}")
    try:
        rc = subprocess.run(sync_cmd, shell=True, cwd=str(cwd), env=env, timeout=timeout_s).returncode
    except subprocess.TimeoutExpired:
        _log(f"SYNC TIMED OUT ({reason}) after {timeout_s:.0f}s; continuing")
        return -1
    except OSError as exc:
        _log(f"SYNC FAILED ({reason}): {exc}; continuing")
        return -1
    _log(f"SYNC FINISHED ({reason}): rc={rc}")
    return int(rc)


def _training_deadline(deadline_monotonic: float, start_monotonic: float, eval_reserve_hours: float) -> float:
    """Deadline for training steps: the hard deadline minus the hold-out eval reserve.

    The reserve is capped at half the total budget so a mis-set flag can never starve training.
    """
    total_s = max(0.0, deadline_monotonic - start_monotonic)
    reserve_s = min(max(0.0, float(eval_reserve_hours)) * 3600.0, 0.5 * total_s)
    return deadline_monotonic - reserve_s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AMD Cloud MI300X Option A runner (Phase 0 / Session 1 / Session 2).")
    ap.add_argument("--mode", choices=("phase0", "session1", "session2"), required=True)
    ap.add_argument("--work-root", type=Path, default=DEFAULT_CLOUD_ROOT)
    ap.add_argument("--shards-root", type=Path, default=None, help="Overrides <work-root>/shards_tier_s or shards_tier_m.")
    ap.add_argument("--base-pkg", type=Path, default=None, help="Base hf_goes_mrms dir (default: <work-root>/hf_goes_mrms).")
    ap.add_argument("--mrms-2km-pkg", type=Path, default=None, help="Existing 2km MRMS pkg for Session 1 coupled eval.")
    ap.add_argument("--mrms-3km-pkg", type=Path, default=None, help="Existing 3km MRMS pkg for Session 2 warm-start.")
    ap.add_argument(
        "--mrms-3km-arms",
        choices=("usbase", "kr", "both"),
        default="usbase",
        help="Session 2 3km MRMS arms: 'usbase' (US original warm start, default), 'kr' (kr_3km_r4_bonus), "
        "or 'both' (usbase first, so a budget cutoff still leaves the most promising arm).",
    )
    ap.add_argument("--mrms-3km-ab", action="store_true", help="Legacy alias for --mrms-3km-arms both.")
    ap.add_argument(
        "--mrms-2km-from",
        choices=("kr", "usbase"),
        default="usbase",
        help="Session 2: which 3km MRMS arm warm-starts the 2km model (falls back to the other trained arm).",
    )
    ap.add_argument(
        "--plan",
        choices=("auto", *PLANS),
        default="auto",
        help="Session 2 budget plan. auto = Phase 0 speed_verdict.plan from amd_mi300x_phase0_status.json "
        "(plan1 without one; refuses to train when Phase 0 said stop_loss).",
    )
    ap.add_argument(
        "--mrms-res",
        choices=("both", "3km", "2km", "none"),
        default="both",
        help="Session 2: train 3km then 2km (default), or only one resolution. Check Gates 1-5 on 3km before "
        "starting a separate '2km' run. 'none' trains no MRMS and reuses the repacked MRMS packages of an "
        "earlier run (e.g. a GOES-only follow-up whose coupled evals then use the Korean GOES).",
    )
    ap.add_argument(
        "--mrms-2km-init-pkg",
        type=Path,
        default=None,
        help="Session 2 '--mrms-res 2km': 3km MRMS pkg for the 2km warm start "
        "(default: <work-root>/repacked/<3km arm tag> from an earlier run, else the US base).",
    )
    ap.add_argument(
        "--skip-goes",
        action="store_true",
        help="Session 2: skip GOES 3km/2km training (satellite runs on the A6000 server); "
        "coupled evals use the US original GOES with us_shift.",
    )
    ap.add_argument("--skip-stageb-probe", action="store_true", help="Phase 0: kernel checks only.")
    ap.add_argument(
        "--probe-only",
        action="store_true",
        help="Phase 0: Stage B speed probe only (run after the Tier M shards are pulled; kernel checks already passed).",
    )
    ap.add_argument("--probe-minutes", type=float, default=10.0, help="Phase 0: wall-clock cap per Stage B probe.")
    ap.add_argument("--live-cases", type=Path, default=None, help="Archived live <t0>/case.npz dir for Gate 6 (2km).")
    ap.add_argument("--live-inv", type=Path, default=None, help="2km compact invariants npz for --live-cases.")
    ap.add_argument("--natten-backend", choices=("auto", "native", "natten_flex", "sdpa"), default="auto")
    ap.add_argument("--max-hours", type=float, default=16.0, help="Hard wall-clock budget cap in hours.")
    ap.add_argument(
        "--eval-reserve-hours",
        type=float,
        default=1.5,
        help="Hours before --max-hours at which training stops, reserved for hold-out evaluation (capped at half the budget).",
    )
    ap.add_argument(
        "--goes-3km-pkg",
        type=Path,
        default=None,
        help="Session 2 GOES 3km init pkg (default: <work-root>/repacked/kr_goes_3km_mi300x, else US base).",
    )
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument(
        "--sync-cmd",
        default=None,
        help="Optional shell command to upload artifacts; run after every finished stage and at the end.",
    )
    ap.add_argument("--sync-timeout-min", type=float, default=30.0, help="Timeout for each --sync-cmd run.")
    args = ap.parse_args(argv)

    repo_dir = _REPO
    work_root = args.work_root
    base_pkg = args.base_pkg or (work_root / "hf_goes_mrms")
    status_path = work_root / f"amd_mi300x_{args.mode}_status.json"
    env = {
        **os.environ,
        "EARTH2STUDIO_VERIFY_CHECKPOINT_HASH": "1",
        "STORMSCOPE_NATTEN_BACKEND": args.natten_backend,
    }
    start = time.monotonic()
    deadline = start + max(0.25, float(args.max_hours)) * 3600.0
    train_deadline = _training_deadline(deadline, start, args.eval_reserve_hours)

    status: dict[str, Any] = {
        "mode": args.mode,
        "started_kst": _now_kst().isoformat(),
        "max_hours": args.max_hours,
        "eval_reserve_hours_effective": round((deadline - train_deadline) / 3600.0, 3),
        "natten_backend_requested": args.natten_backend,
        "current_step": "init",
        "steps": {},
    }

    def update(step_key: str, desc: str) -> None:
        status["current_step"] = step_key
        status["current_desc"] = desc
        status["updated_kst"] = _now_kst().isoformat()
        _atomic_write_json(status_path, status)

    def stage_sync(reason: str) -> None:
        """Upload what is finished so far; the status json is written first so it travels too."""
        if not args.sync_cmd:
            return
        _atomic_write_json(status_path, status)
        rc = _maybe_sync_results(
            args.sync_cmd, cwd=repo_dir, env=env, reason=reason, timeout_s=args.sync_timeout_min * 60.0
        )
        status.setdefault("syncs", []).append({"reason": reason, "rc": rc, "finished_kst": _now_kst().isoformat()})

    if args.mode == "phase0":
        py = sys.executable
        kernel_checks = () if args.probe_only else (
            ("goes_3km", "configs/kr_goes_3km_mi300x.yaml"),
            ("mrms_2km_compact", "configs/kr_2km_compact_tier_m_mi300x.yaml"),
        )
        for label, cfg_rel in kernel_checks:
            update(f"phase0_{label}", f"Phase 0 ROCm/NATTEN kernel check ({label})")
            rc, _ = _run_pg_with_deadline(
                [
                    py,
                    "-m",
                    "stormscope_kr.train.phase0_check",
                    "--config",
                    str(repo_dir / cfg_rel),
                    "--pkg",
                    str(base_pkg),
                    "--natten-backend",
                    args.natten_backend,
                ],
                env=env,
                cwd=repo_dir,
                deadline_monotonic=min(deadline, time.monotonic() + 900),
                step_name=f"phase0_{label}",
            )
            status["steps"][f"phase0_{label}"] = {"rc": rc}
            if rc != 0:
                update("failed", f"Phase 0 failed on {label} (rc={rc}). TERMINATE INSTANCE to save credit.")
                return rc
        if args.skip_stageb_probe:
            update("done", "Phase 0 ROCm/NATTEN checks PASSED (Stage B probe skipped).")
            return 0
        shards_root = args.shards_root or (work_root / "shards_tier_m")
        probes: dict[str, Any] = {}
        for label in ("3km", "2km"):
            update(f"phase0_stageb_probe_{label}", f"Phase 0 Stage B rollout-6 speed probe ({label})")
            probes[label] = _run_stageb_speed_probe(
                label=label,
                shards_dir=shards_root / label,
                pkg=base_pkg,
                work_root=work_root,
                repo_dir=repo_dir,
                env=env,
                deadline_monotonic=min(deadline, time.monotonic() + args.probe_minutes * 60.0),
            )
            status["steps"][f"phase0_stageb_probe_{label}"] = probes[label]
        verdict = _speed_verdict(
            {k: v["speed_ratio"] for k, v in probes.items()}, [v["natten_backend"] for v in probes.values()]
        )
        status["speed_verdict"] = verdict
        if verdict["stop_loss"]:
            update("stop_loss", f"STOP-LOSS: {verdict['reason']}. TERMINATE INSTANCE NOW; train radar on the A6000.")
            _log(f"PHASE 0 STOP-LOSS ({verdict['reason']}) — TERMINATE YOUR AMD CLOUD INSTANCE!")
            return EXIT_STOP_LOSS
        update("done", f"Phase 0 PASSED. Budget plan: {verdict['plan']} ({verdict['reason']}).")
        return 0

    if args.mode == "session1":
        shards_root = args.shards_root or (work_root / "shards_tier_s")
        # 1) StormScopeGOES 3km (300x316)
        cfg_g3 = repo_dir / "configs" / "kr_goes_3km_mi300x.yaml"
        pkg_g3 = _run_train_and_repack(
            cfg_path=cfg_g3,
            shards_dir=shards_root / "3km",
            init_pkg=base_pkg,
            work_root=work_root,
            repo_dir=repo_dir,
            env=env,
            deadline_monotonic=train_deadline,
            status=status,
            update_fn=update,
            num_workers=args.num_workers,
        )
        stage_sync("session1_goes_3km_trained")
        if pkg_g3 is not None:
            _run_goes_eval(
                tag="kr_goes_3km_mi300x",
                cfg_path=cfg_g3,
                repack_dir=pkg_g3,
                base_pkg=base_pkg,
                shards_dir=shards_root / "3km",
                split="val",
                work_root=work_root,
                repo_dir=repo_dir,
                env=env,
                deadline_monotonic=deadline,
                status=status,
                update_fn=update,
            )

        # 2) StormScopeGOES 2km Compact (368x384) warm-started from 3km GOES
        cfg_g2 = repo_dir / "configs" / "kr_goes_2km_compact_mi300x.yaml"
        init_g2 = pkg_g3 if pkg_g3 is not None else base_pkg
        pkg_g2 = _run_train_and_repack(
            cfg_path=cfg_g2,
            shards_dir=shards_root / "2km",
            init_pkg=init_g2,
            work_root=work_root,
            repo_dir=repo_dir,
            env=env,
            deadline_monotonic=train_deadline,
            status=status,
            update_fn=update,
            num_workers=args.num_workers,
        )
        stage_sync("session1_goes_2km_trained")
        if pkg_g2 is not None:
            for sp in ("val", "test"):
                _run_goes_eval(
                    tag="kr_goes_2km_compact_mi300x",
                    cfg_path=cfg_g2,
                    repack_dir=pkg_g2,
                    base_pkg=base_pkg,
                    shards_dir=shards_root / "2km",
                    split=sp,
                    work_root=work_root,
                    repo_dir=repo_dir,
                    env=env,
                    deadline_monotonic=deadline,
                    status=status,
                    update_fn=update,
                )

        # 3) Official Hold-out test (14 eps) for existing 2km Compact MRMS (US GOES vs Korean GOES coupled)
        mrms_2km = args.mrms_2km_pkg or (work_root / "repacked" / "kr_2km_compact_v1_gate123_pass")
        cfg_m2 = repo_dir / "configs" / "kr_2km_compact_pilot_a6000.yaml"
        if (mrms_2km / "registry.json").is_file():
            _run_mrms_gate_eval(
                tag="kr_2km_compact_v1_us_goes",
                cfg_path=cfg_m2,
                mrms_pkg=mrms_2km,
                goes_pkg=base_pkg,
                goes_coord_profile="us_shift",
                base_pkg=base_pkg,
                shards_dir=shards_root / "2km",
                split="test",
                work_root=work_root,
                repo_dir=repo_dir,
                env=env,
                deadline_monotonic=deadline,
                status=status,
                update_fn=update,
            )
            if pkg_g2 is not None:
                _run_mrms_gate_eval(
                    tag="kr_2km_compact_v1_kr_goes_coupled",
                    cfg_path=cfg_m2,
                    mrms_pkg=mrms_2km,
                    goes_pkg=pkg_g2,
                    goes_coord_profile="kr_v1",
                    base_pkg=base_pkg,
                    shards_dir=shards_root / "2km",
                    split="test",
                    work_root=work_root,
                    repo_dir=repo_dir,
                    env=env,
                    deadline_monotonic=deadline,
                    status=status,
                    update_fn=update,
                )

        stage_sync("session1_final")
        status["finished_kst"] = _now_kst().isoformat()
        update("done", "Session 1 complete. Synced artifacts — TERMINATE AMD CLOUD INSTANCE NOW to save credit!")
        _log("SESSION 1 DONE — REMEMBER TO TERMINATE YOUR AMD CLOUD INSTANCE!")
        return 0

    # Session 2: Option A — Tier M (500 eps). Radar first; GOES optional (--skip-goes).
    shards_root = args.shards_root or (work_root / "shards_tier_m")
    arms = ("usbase", "kr") if args.mrms_3km_ab else {"usbase": ("usbase",), "kr": ("kr",), "both": ("usbase", "kr")}[
        args.mrms_3km_arms
    ]
    init_kr = args.mrms_3km_pkg or (work_root / "repacked" / "kr_3km_r4_bonus")
    if not (init_kr / "registry.json").is_file():
        init_kr = base_pkg
    arm_setup = {
        "usbase": (repo_dir / "configs" / "kr_3km_tier_m_usbase_mi300x.yaml", base_pkg, "kr_3km_tier_m_usbase_coupled"),
        "kr": (repo_dir / "configs" / "kr_3km_tier_m_mi300x.yaml", init_kr, "kr_3km_tier_m_coupled"),
    }
    plan, plan_src = _resolve_plan(args.plan, work_root)
    status["train_plan"] = {"plan": plan, "source": plan_src}
    if plan == "stop_loss":
        update("failed", "Phase 0 speed verdict is stop_loss: not training. TERMINATE AMD CLOUD INSTANCE NOW.")
        _log("STOP-LOSS from Phase 0 — refusing Session 2 (pass --plan plan2 to override).")
        return EXIT_STOP_LOSS
    _log(f"Training plan: {plan} ({plan_src})")
    arm_setup = {arm: (_plan_config(cfg, plan, work_root), init, tag) for arm, (cfg, init, tag) in arm_setup.items()}
    status["mrms_plan"] = {"res": args.mrms_res, "arms_3km": list(arms), "skip_goes": bool(args.skip_goes)}

    pkgs_3km: dict[str, Path | None] = {}
    if args.mrms_res in ("both", "3km"):
        for arm in arms:
            cfg_arm, init_arm, _ = arm_setup[arm]
            pkgs_3km[arm] = _run_train_and_repack(
                cfg_path=cfg_arm,
                shards_dir=shards_root / "3km",
                init_pkg=init_arm,
                work_root=work_root,
                repo_dir=repo_dir,
                env=env,
                deadline_monotonic=train_deadline,
                status=status,
                update_fn=update,
                num_workers=args.num_workers,
            )
            stage_sync(f"session2_mrms_3km_{arm}_trained")
    elif args.mrms_res == "none":
        for arm in arms:
            on_disk = work_root / "repacked" / load_config(arm_setup[arm][0]).name
            pkgs_3km[arm] = on_disk if (on_disk / "registry.json").is_file() else None

    cfg_m2 = _plan_config(repo_dir / "configs" / "kr_2km_compact_tier_m_mi300x.yaml", plan, work_root)
    pkg_m2: Path | None = None
    if args.mrms_res == "none":
        on_disk = work_root / "repacked" / load_config(cfg_m2).name
        pkg_m2 = on_disk if (on_disk / "registry.json").is_file() else None
        status["mrms_reused"] = {"3km": {a: str(p) if p else None for a, p in pkgs_3km.items()},
                                 "2km": str(pkg_m2) if pkg_m2 else None}
        if not any(pkgs_3km.values()) and pkg_m2 is None:
            _log("WARNING: --mrms-res none found no repacked MRMS package; coupled evals will be skipped.")
    if args.mrms_res in ("both", "2km"):
        if args.mrms_2km_init_pkg is not None:
            init_m2, init_src = args.mrms_2km_init_pkg, "explicit"
        else:
            init_m2, init_src = None, "us_base"
            for arm in (args.mrms_2km_from, *[a for a in ("usbase", "kr") if a != args.mrms_2km_from]):
                cand = pkgs_3km.get(arm)
                if cand is None:  # 2km-only run: reuse a 3km pkg repacked by an earlier session
                    on_disk = work_root / "repacked" / load_config(arm_setup[arm][0]).name
                    cand = on_disk if (on_disk / "registry.json").is_file() else None
                if cand is not None:
                    init_m2, init_src = cand, arm
                    break
            if init_m2 is None:
                init_m2 = base_pkg
        status["mrms_2km_init"] = {"pkg": str(init_m2), "from": init_src}
        pkg_m2 = _run_train_and_repack(
            cfg_path=cfg_m2,
            shards_dir=shards_root / "2km",
            init_pkg=init_m2,
            work_root=work_root,
            repo_dir=repo_dir,
            env=env,
            deadline_monotonic=train_deadline,
            status=status,
            update_fn=update,
            num_workers=args.num_workers,
        )
        stage_sync("session2_mrms_2km_trained")

    pkg_g3: Path | None = None
    pkg_g2: Path | None = None
    if args.skip_goes:
        status["goes_3km_init"] = {"skipped": True, "reason": "--skip-goes (satellite trains on the A6000 server)"}
    else:
        init_g3 = args.goes_3km_pkg or (work_root / "repacked" / "kr_goes_3km_mi300x")
        if (init_g3 / "registry.json").is_file():
            goes_init_source = "korean_goes_pkg"
        else:
            _log(
                f"WARNING: GOES 3km init pkg {init_g3} not found (Session 1 skipped?); "
                f"Tier M GOES 3km starts from the US zero-shot base {base_pkg}. "
                "configs/kr_goes_3km_tier_m_mi300x.yaml warm_start_from is only a label."
            )
            init_g3 = base_pkg
            goes_init_source = "us_zero_shot_base"
        status["goes_3km_init"] = {"pkg": str(init_g3), "source": goes_init_source}
        cfg_g3 = repo_dir / "configs" / "kr_goes_3km_tier_m_mi300x.yaml"
        pkg_g3 = _run_train_and_repack(
            cfg_path=cfg_g3,
            shards_dir=shards_root / "3km",
            init_pkg=init_g3,
            work_root=work_root,
            repo_dir=repo_dir,
            env=env,
            deadline_monotonic=train_deadline,
            status=status,
            update_fn=update,
            num_workers=args.num_workers,
        )
        stage_sync("session2_goes_3km_trained")
        cfg_g2 = repo_dir / "configs" / "kr_goes_2km_compact_tier_m_mi300x.yaml"
        pkg_g2 = _run_train_and_repack(
            cfg_path=cfg_g2,
            shards_dir=shards_root / "2km",
            init_pkg=pkg_g3 if pkg_g3 is not None else base_pkg,
            work_root=work_root,
            repo_dir=repo_dir,
            env=env,
            deadline_monotonic=train_deadline,
            status=status,
            update_fn=update,
            num_workers=args.num_workers,
        )
        stage_sync("session2_goes_2km_trained")

    # Final Tier M Hold-out test 4-Gate (+ Gate 5) evaluations (budget reserved via --eval-reserve-hours)
    for arm in arms:
        pkg_arm = pkgs_3km.get(arm)
        if pkg_arm is None:
            continue
        cfg_arm, _, eval_tag = arm_setup[arm]
        _run_mrms_gate_eval(
            tag=eval_tag,
            cfg_path=cfg_arm,
            mrms_pkg=pkg_arm,
            goes_pkg=pkg_g3 if pkg_g3 is not None else base_pkg,
            goes_coord_profile="kr_v1" if pkg_g3 is not None else "us_shift",
            base_pkg=base_pkg,
            shards_dir=shards_root / "3km",
            split="test",
            work_root=work_root,
            repo_dir=repo_dir,
            env=env,
            deadline_monotonic=deadline,
            status=status,
            update_fn=update,
        )
        stage_sync(f"session2_eval_3km_{arm}_done")
    if pkg_m2 is not None:
        _run_mrms_gate_eval(
            tag="kr_2km_compact_tier_m_coupled",
            cfg_path=cfg_m2,
            mrms_pkg=pkg_m2,
            goes_pkg=pkg_g2 if pkg_g2 is not None else base_pkg,
            goes_coord_profile="kr_v1" if pkg_g2 is not None else "us_shift",
            base_pkg=base_pkg,
            shards_dir=shards_root / "2km",
            split="test",
            work_root=work_root,
            repo_dir=repo_dir,
            env=env,
            deadline_monotonic=deadline,
            status=status,
            update_fn=update,
        )

    if pkg_m2 is not None and args.live_cases is not None and args.live_inv is not None:
        _run_live_gate6(
            tag="kr_2km_compact_tier_m",
            mrms_pkg=pkg_m2,
            goes_pkg=pkg_g2 if pkg_g2 is not None else base_pkg,
            goes_coord_profile="kr_v1" if pkg_g2 is not None else "us_shift",
            base_pkg=base_pkg,
            live_cases=args.live_cases,
            live_inv=args.live_inv,
            work_root=work_root,
            repo_dir=repo_dir,
            env=env,
            deadline_monotonic=deadline,
            status=status,
            update_fn=update,
        )
    elif pkg_m2 is not None:
        _log("WARNING: Gate 6 (live winter regression) not run (needs --live-cases and --live-inv). "
             "Run it before any promotion.")

    stage_sync("session2_final")
    status["finished_kst"] = _now_kst().isoformat()
    update("done", "Session 2 (Tier M 500 eps) complete. TERMINATE AMD CLOUD INSTANCE NOW!")
    _log("SESSION 2 DONE — REMEMBER TO TERMINATE YOUR AMD CLOUD INSTANCE!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
