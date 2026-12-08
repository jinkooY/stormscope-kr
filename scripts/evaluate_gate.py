"""CLI entrypoint for running the StormScope-KR 4-Gate Go/No-Go evaluation suite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from stormscope_kr.config import load_config
from stormscope_kr.contracts import NO_ECHO_DBZ
from stormscope_kr.eval.gates import (
    GateEvaluationReport,
    GateThresholds,
    evaluate_all_gates,
    evaluate_gates_from_comparison,
)
from stormscope_kr.eval.vram_budget import RuntimeBudgetTelemetry


def _build_synthetic_demo_data(
    fail_mode: bool = False,
) -> tuple[dict[str, np.ndarray], RuntimeBudgetTelemetry]:
    """Generate a deterministic synthetic 4-hour evaluation fixture (precip + Hard Negative)."""
    h, w = 64, 64
    n_in, n_out = 6, 12
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    # Episode 0: translating dual-core storm moving (+1.5, +1.5) px per 10-min step.
    vy, vx = 1.5, 1.5
    obs_hist = np.full((2, n_in, h, w), NO_ECHO_DBZ, dtype=np.float32)
    obs_fut = np.full((2, n_out, h, w), NO_ECHO_DBZ, dtype=np.float32)
    pred_raw = np.full((2, n_out, h, w), NO_ECHO_DBZ, dtype=np.float32)

    def _storm(cy: float, cx: float) -> np.ndarray:
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        core = 52.0 * np.exp(-r2 / (2.0 * 4.5**2)) - 10.0
        return np.maximum(core, NO_ECHO_DBZ).astype(np.float32)

    y0, x0 = 14.0, 14.0
    for t in range(n_in):
        step_from_t0 = t - (n_in - 1)
        obs_hist[0, t] = _storm(y0 + step_from_t0 * vy, x0 + step_from_t0 * vx)
    for s in range(1, n_out + 1):
        # Truth accelerates slightly (+0.15 px/step^2) so pure linear advection drifts by +9/+12 lead.
        cy_true = y0 + s * vy + 0.04 * (s**2)
        cx_true = x0 + s * vx + 0.04 * (s**2)
        obs_fut[0, s - 1] = _storm(cy_true, cx_true)
        if fail_mode:
            # Decayed & noisy raw prediction (fails bias & speckle gates).
            pred_raw[0, s - 1] = np.where(
                obs_fut[0, s - 1] >= 25.0, obs_fut[0, s - 1] - 12.0, NO_ECHO_DBZ
            )
            pred_raw[0, s - 1, 2:10, 50:58] = 25.0  # >15 km isolated spurious echo
        else:
            # Candidate raw captures the non-linear acceleration better than linear advection.
            pred_raw[0, s - 1] = _storm(cy_true - 0.1, cx_true - 0.1)

    # Episode 1: Hard Negative (clear-sky / no-precip).
    if fail_mode:
        pred_raw[1, :, 10:30, 10:30] = 25.0  # >1% false alarm area

    valid_mask = np.ones((2, h, w), dtype=bool)
    hard_negative_mask = np.array([False, True], dtype=bool)
    telemetry = RuntimeBudgetTelemetry(
        peak_cuda_reserved_gib=4.1 if fail_mode else 2.85,
        peak_cuda_allocated_gib=3.4 if fail_mode else 2.20,
        cycle_time_s=420.0 if fail_mode else 210.0,
        low_vram=True,
        n_steps=n_out,
        mdlus_load_ok=True,
    )
    arrays = {
        "pred_raw": pred_raw,
        "obs": obs_fut,
        "obs_history": obs_hist,
        "valid_mask": valid_mask,
        "hard_negative_mask": hard_negative_mask,
    }
    return arrays, telemetry


def _load_telemetry(path: Path | None) -> RuntimeBudgetTelemetry:
    if path is None:
        raise ValueError("--telemetry <json> is required for --npz or --report-json evaluation.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Telemetry JSON at {path} must be an object.")
    return RuntimeBudgetTelemetry.from_dict(raw)


def run_cli(argv: list[str] | None = None) -> tuple[GateEvaluationReport, int]:
    parser = argparse.ArgumentParser(
        description="Evaluate StormScope-KR candidate predictions against the 4 Go/No-Go gates."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--npz", type=Path, help="Input .npz bundle with pred_raw, obs, etc.")
    src_group.add_argument(
        "--report-json",
        type=Path,
        help="Precomputed comparison JSON report to score against Go/No-Go gates.",
    )
    src_group.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Run a deterministic synthetic evaluation fixture for smoke verification.",
    )

    parser.add_argument("--demo-fail", action="store_true", help="With --synthetic-demo, trigger NO-GO.")
    parser.add_argument("--telemetry", type=Path, default=None, help="Gate 4 VRAM/latency JSON path.")
    parser.add_argument("--config", type=Path, default=None, help="Experiment YAML config (for dx_m).")
    parser.add_argument("--dx-m", type=float, default=None, help="Grid spacing in meters.")
    parser.add_argument(
        "--declared-split",
        choices=("val", "test"),
        default=None,
        help="Optional declared split for anti-leakage check.",
    )
    parser.add_argument(
        "--advection-method",
        choices=("cross_corr", "optical_flow"),
        default="cross_corr",
        help="Motion estimation algorithm for Simple Advection baseline.",
    )
    parser.add_argument(
        "--require-external-baselines",
        action="store_true",
        help="Fail Gate 3 if us_zeroshot_mean_pm or steps_p75 are absent.",
    )
    parser.add_argument(
        "--allow-no-dry-cases",
        action="store_true",
        help="Do not fail Gate 2 if zero Hard Negative / dry episodes are present.",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON report path.")
    parser.add_argument("--out-md", type=Path, default=None, help="Output Markdown summary path.")
    parser.add_argument(
        "--no-fail-exit",
        action="store_true",
        help="Always exit with code 0 even when verdict is NO-GO.",
    )

    args = parser.parse_args(argv)

    dx_m = args.dx_m
    if dx_m is None and args.config is not None:
        cfg = load_config(args.config)
        dx_m = cfg.grid.dx_m

    thresholds = GateThresholds(
        require_dry_cases=not args.allow_no_dry_cases,
        require_external_baselines=args.require_external_baselines,
    )

    if args.synthetic_demo:
        arrays, demo_tel = _build_synthetic_demo_data(fail_mode=args.demo_fail)
        telemetry = _load_telemetry(args.telemetry) if args.telemetry else demo_tel
        report = evaluate_all_gates(
            arrays["pred_raw"],
            arrays["obs"],
            telemetry,
            obs_history=arrays["obs_history"],
            valid_mask=arrays["valid_mask"],
            hard_negative_mask=arrays["hard_negative_mask"],
            dx_m=dx_m or 3000.0,
            thresholds=thresholds,
            declared_split=args.declared_split,
            advection_method=args.advection_method,
        )
    elif args.npz is not None:
        with np.load(args.npz, allow_pickle=False) as z:
            keys = set(z.files)
            if "pred_raw" not in keys or "obs" not in keys:
                raise KeyError(f"NPZ {args.npz} must contain 'pred_raw' and 'obs' arrays.")
            pred_raw = z["pred_raw"]
            obs = z["obs"]
            obs_history = z["obs_history"] if "obs_history" in keys else None
            valid_mask = z["valid_mask"] if "valid_mask" in keys else None
            hn_mask = z["hard_negative_mask"] if "hard_negative_mask" in keys else None
            dry_pred = z["dry_pred"] if "dry_pred" in keys else None
            dry_obs = z["dry_obs"] if "dry_obs" in keys else None
            dry_valid_mask = z["dry_valid_mask"] if "dry_valid_mask" in keys else None
            lead_minutes = [int(x) for x in z["lead_minutes"]] if "lead_minutes" in keys else None
            if dx_m is None and "dx_m" in keys:
                dx_m = float(np.asarray(z["dx_m"]).item())

            baselines: dict[str, Any] = {}
            for b_key in (
                "persistence",
                "advection",
                "steps_p75",
                "us_zeroshot_raw",
                "us_zeroshot_mean_pm",
            ):
                if b_key in keys:
                    baselines[b_key] = z[b_key]

        telemetry = _load_telemetry(args.telemetry)
        report = evaluate_all_gates(
            pred_raw,
            obs,
            telemetry,
            obs_history=obs_history,
            baselines=baselines or None,
            valid_mask=valid_mask,
            hard_negative_mask=hn_mask,
            dry_pred=dry_pred,
            dry_obs=dry_obs,
            dry_valid_mask=dry_valid_mask,
            dx_m=dx_m or 3000.0,
            lead_minutes=lead_minutes,
            thresholds=thresholds,
            declared_split=args.declared_split,
            advection_method=args.advection_method,
        )
    else:
        raw_report = json.loads(args.report_json.read_text(encoding="utf-8"))
        comparison = raw_report["comparison"] if "comparison" in raw_report else raw_report
        telemetry = (
            _load_telemetry(args.telemetry)
            if args.telemetry is not None
            else RuntimeBudgetTelemetry.from_dict(raw_report["telemetry"])
        )
        dry_fa = raw_report.get("dry_false_alarm_ratio")
        n_dry = int(raw_report.get("n_dry_frames", 0))
        report = evaluate_gates_from_comparison(
            comparison,
            dry_false_alarm_ratio=float(dry_fa) if dry_fa is not None else None,
            n_dry_frames=n_dry,
            telemetry=telemetry,
            thresholds=thresholds,
        )

    json_text = report.to_json(indent=2)
    md_text = report.to_markdown()

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json_text, encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")

    print(md_text, end="")
    exit_code = 0 if (report.passed or args.no_fail_exit) else 1
    return report, exit_code


def main() -> None:
    _, code = run_cli()
    sys.exit(code)


if __name__ == "__main__":
    main()
