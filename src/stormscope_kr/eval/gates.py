"""Unified 4-Gate Go/No-Go evaluator and Markdown/JSON report builder for StormScope-KR."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

import numpy as np

from stormscope_kr.contracts import assign_episode_split
from stormscope_kr.eval.baselines import compare_baselines
from stormscope_kr.eval.metrics import (
    DEFAULT_FSS_SCALES_KM,
    DEFAULT_SPECKLE_DISTANCE_KM,
    DEFAULT_SPECKLE_ECHO_DBZ,
    DEFAULT_THRESHOLDS_DBZ,
    SOLAR_REGIMES,
    compute_dry_false_alarm,
    evaluate_lead_series_by_solar_regime,
    evaluate_satellite_lead_series,
    resolve_dx_m,
    resolve_solar_regimes,
    to_numpy,
)
from stormscope_kr.eval.vram_budget import (
    MAX_CUDA_RESERVED_GIB,
    OPERATIONAL_CADENCE_MIN,
    REQUIRED_ROLLOUT_STEPS,
    TARGET_CYCLE_TIME_MIN,
    Gate4BudgetResult,
    RuntimeBudgetTelemetry,
    evaluate_vram_budget,
)
from stormscope_kr.grid import TargetGrid


@dataclass(frozen=True)
class GateThresholds:
    """Pre-registered Go/No-Go acceptance criteria (stormscope-eval-gate SKILL.md)."""

    bias_120m_min: float = 0.80
    bias_120m_max: float = 1.15
    dry_false_alarm_max: float = 0.01
    speckle_60m_max: float = 0.027
    speckle_distance_km: float = DEFAULT_SPECKLE_DISTANCE_KM
    speckle_echo_dbz: float = DEFAULT_SPECKLE_ECHO_DBZ
    max_cuda_reserved_gib: float = MAX_CUDA_RESERVED_GIB
    max_cycle_time_min: float = TARGET_CYCLE_TIME_MIN
    operational_cadence_min: float = OPERATIONAL_CADENCE_MIN
    min_rollout_steps: int = REQUIRED_ROLLOUT_STEPS
    require_low_vram: bool = True
    require_mdlus_load: bool = True
    require_dry_cases: bool = True
    require_external_baselines: bool = False
    skill_lead_minutes: tuple[int, ...] = (60, 90)
    bias_lead_min: int = 120
    speckle_lead_min: int = 60


@dataclass(frozen=True)
class GateCheckResult:
    name: str
    passed: bool
    checks: dict[str, bool]
    reasons: list[str]
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "checks": dict(self.checks),
            "reasons": list(self.reasons),
            "metrics": self.metrics,
        }


@dataclass(frozen=True)
class GateEvaluationReport:
    verdict: str  # "GO" or "NO-GO"
    passed: bool
    gate_1_core_skill: GateCheckResult
    gate_2_spatial_realism: GateCheckResult
    gate_3_baseline_comparison: GateCheckResult
    gate_4_operational_budget: Gate4BudgetResult
    skill_md_gates: dict[str, bool]
    split_check: dict[str, Any]
    thresholds: GateThresholds
    lead_series: dict[str, Any]
    solar_stratified: dict[str, Any] | None = None
    satellite_diagnostics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "verdict": self.verdict,
            "passed": self.passed,
            "gates": {
                "gate_1_core_skill": self.gate_1_core_skill.to_dict(),
                "gate_2_spatial_realism": self.gate_2_spatial_realism.to_dict(),
                "gate_3_baseline_comparison": self.gate_3_baseline_comparison.to_dict(),
                "gate_4_operational_budget": self.gate_4_operational_budget.to_dict(),
            },
            "skill_md_gates": dict(self.skill_md_gates),
            "split_check": dict(self.split_check),
            "thresholds": asdict(self.thresholds),
            "lead_series": self.lead_series,
        }
        if self.solar_stratified is not None:
            payload["solar_stratified"] = self.solar_stratified
        if self.satellite_diagnostics is not None:
            payload["satellite_diagnostics"] = self.satellite_diagnostics
        return payload

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(_sanitize_json_value(self.to_dict()), indent=indent, allow_nan=False)

    def to_markdown(self) -> str:
        return render_markdown_report(self)


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _to_float_or_nan(val: Any) -> float:
    if val is None:
        return float("nan")
    return float(val)


def _fmt_float(val: Any, digits: int = 3) -> str:
    if val is None:
        return "N/A"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if math.isnan(f):
        return "NaN"
    return f"{f:.{digits}f}"


def render_markdown_report(report: GateEvaluationReport) -> str:
    """Render a concise human-readable Markdown Go/No-Go summary report."""
    lines: list[str] = []
    lines.append(f"# StormScope-KR Eval Gate Report — **{report.verdict}**")
    lines.append("")
    lines.append("## Gate Summary")
    lines.append("")
    lines.append("| Gate | Status | Key Findings |")
    lines.append("| :--- | :---: | :--- |")

    g1 = report.gate_1_core_skill
    g2 = report.gate_2_spatial_realism
    g3 = report.gate_3_baseline_comparison
    g4 = report.gate_4_operational_budget

    g1_note = (
        f"+120m 20dBZ bias={_fmt_float(g1.metrics.get('bias_120m_20dbz'))} "
        f"(target [{report.thresholds.bias_120m_min:.2f}, {report.thresholds.bias_120m_max:.2f}])"
    )
    g2_note = (
        f"+60m speckle={_fmt_float(g2.metrics.get('speckle_60m_ratio'), 4)} "
        f"(<= {report.thresholds.speckle_60m_max:.3f}); "
        f"dry FA={_fmt_float(g2.metrics.get('dry_false_alarm_ratio'), 4)} "
        f"(<= {report.thresholds.dry_false_alarm_max:.3f})"
    )
    compared = g3.metrics.get("compared_baselines", [])
    if compared:
        verb = "beats" if g3.passed else "compared"
        g3_note = f"{verb}: " + ", ".join(compared)
    else:
        g3_note = "no baselines compared"
    g4_note = (
        f"CUDA reserved={g4.telemetry.peak_cuda_reserved_gib:.2f} GiB "
        f"(<= {g4.max_cuda_reserved_gib:.2f}), "
        f"cycle={g4.telemetry.cycle_time_min:.2f} min "
        f"(<= {g4.max_cycle_time_min:.2f})"
    )

    for label, ok, note in (
        ("Gate 1 — Core Skill & +120m Bias", g1.passed, g1_note),
        ("Gate 2 — Spatial Realism & Dry FA", g2.passed, g2_note),
        ("Gate 3 — Baseline Comparison", g3.passed, g3_note),
        ("Gate 4 — Laptop 6GB `--low-vram` Budget", g4.passed, g4_note),
    ):
        status = "PASS" if ok else "FAIL"
        lines.append(f"| {label} | {status} | {note} |")

    lines.append("")
    lines.append("## SKILL.md Pre-Registered Gate Mapping")
    lines.append("")
    for key, ok in report.skill_md_gates.items():
        lines.append(f"- **{key}**: {'PASS' if ok else 'FAIL'}")

    models = report.lead_series.get("models", {})
    if models:
        lines.append("")
        lines.append("## Lead-Time Skill Table (+60, +90, +120 min)")
        lines.append("")
        lines.append(
            "| Model | +60m CSI20 | +60m CSI30 | +60m CSI40 | +60m FSS9 | +60m FSS33 | "
            "+90m CSI20 | +90m CSI30 | +90m FSS9 | +120m Bias20 |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for model_name, series in models.items():
            s60 = series.get(60) or series.get("60") or {}
            s90 = series.get(90) or series.get("90") or {}
            s120 = series.get(120) or series.get("120") or {}

            def _cat(row: Mapping[str, Any], thr: str, field_name: str) -> Any:
                return row.get("categorical", {}).get(thr, {}).get(field_name)

            def _fss(row: Mapping[str, Any], key: str) -> Any:
                return row.get("fss", {}).get(key)

            lines.append(
                f"| `{model_name}` | "
                f"{_fmt_float(_cat(s60, '20', 'csi'))} | "
                f"{_fmt_float(_cat(s60, '30', 'csi'))} | "
                f"{_fmt_float(_cat(s60, '40', 'csi'))} | "
                f"{_fmt_float(_fss(s60, 'fss20_9km'))} | "
                f"{_fmt_float(_fss(s60, 'fss20_33km'))} | "
                f"{_fmt_float(_cat(s90, '20', 'csi'))} | "
                f"{_fmt_float(_cat(s90, '30', 'csi'))} | "
                f"{_fmt_float(_fss(s90, 'fss20_9km'))} | "
                f"{_fmt_float(_cat(s120, '20', 'frequency_bias'))} |"
            )

    if report.solar_stratified:
        lines.append("")
        lines.append("## Solar-Regime Stratification (Day / Twilight / Night)")
        lines.append("")
        lines.append("| Regime | Frames | +60m CSI20 | +60m Bias20 | +90m CSI20 | +120m Bias20 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for regime in SOLAR_REGIMES:
            reg_block = report.solar_stratified.get(regime) or {}
            n_fr = int(reg_block.get("n_frames", 0))
            reg_leads = reg_block.get("leads") or {}
            r60 = reg_leads.get(60) or reg_leads.get("60") or {}
            r90 = reg_leads.get(90) or reg_leads.get("90") or {}
            r120 = reg_leads.get(120) or reg_leads.get("120") or {}
            lines.append(
                f"| `{regime}` | {n_fr} | "
                f"{_fmt_float(r60.get('categorical', {}).get('20', {}).get('csi'))} | "
                f"{_fmt_float(r60.get('categorical', {}).get('20', {}).get('frequency_bias'))} | "
                f"{_fmt_float(r90.get('categorical', {}).get('20', {}).get('csi'))} | "
                f"{_fmt_float(r120.get('categorical', {}).get('20', {}).get('frequency_bias'))} |"
            )

    if report.satellite_diagnostics:
        sat_leads = report.satellite_diagnostics.get("leads") or {}
        ir_ch = report.satellite_diagnostics.get("ir_channel") or "IR105"
        if sat_leads:
            lines.append("")
            lines.append(f"## Satellite IR Cold-Tail Diagnostics (`{ir_ch}`)")
            lines.append("")
            lines.append(
                "| Lead | MAE (K) | Δp1 (K) | Δp2 (K) | Δp5 (K) | <235K Pred/Obs | <245K Pred/Obs |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for lead_key in sorted(sat_leads.keys(), key=lambda x: int(x)):
                row = sat_leads[lead_key]
                tail = row.get("ir_cold_tail") or {}
                qs = tail.get("quantiles") or {}
                cf = tail.get("cold_fractions") or {}
                c235 = cf.get("lt_235k") or {}
                c245 = cf.get("lt_245k") or {}
                p235 = _fmt_float(
                    None if c235.get("pred_frac") is None else float(c235["pred_frac"]) * 100.0, 1
                )
                o235 = _fmt_float(
                    None if c235.get("obs_frac") is None else float(c235["obs_frac"]) * 100.0, 1
                )
                p245 = _fmt_float(
                    None if c245.get("pred_frac") is None else float(c245["pred_frac"]) * 100.0, 1
                )
                o245 = _fmt_float(
                    None if c245.get("obs_frac") is None else float(c245["obs_frac"]) * 100.0, 1
                )
                lines.append(
                    f"| +{int(lead_key)}m | "
                    f"{_fmt_float(tail.get('mae'), 2)} | "
                    f"{_fmt_float((qs.get('p1') or {}).get('delta'), 2)} | "
                    f"{_fmt_float((qs.get('p2') or {}).get('delta'), 2)} | "
                    f"{_fmt_float((qs.get('p5') or {}).get('delta'), 2)} | "
                    f"{p235}% / {o235}% | {p245}% / {o245}% |"
                )

    all_reasons = (
        g1.reasons + g2.reasons + g3.reasons + g4.reasons + report.split_check.get("reasons", [])
    )
    if all_reasons:
        lines.append("")
        lines.append("## Failure Reasons")
        lines.append("")
        for reason in all_reasons:
            lines.append(f"- {reason}")

    return "\n".join(lines) + "\n"


def _validate_splits(
    episode_windows: Sequence[tuple[datetime, datetime]] | None,
    declared_split: str | None,
    allow_hourly_sat_years: bool = False,
) -> dict[str, Any]:
    reasons: list[str] = []
    assigned_splits: list[str] = []
    if declared_split is not None and declared_split not in ("val", "test"):
        reasons.append(
            f"Declared evaluation split {declared_split!r} is forbidden for gate scoring (must be 'val' or 'test')."
        )
    if episode_windows:
        for idx, (start_utc, end_utc) in enumerate(episode_windows):
            try:
                sp = assign_episode_split(
                    start_utc, end_utc, allow_hourly_sat_years=allow_hourly_sat_years
                )
                assigned_splits.append(sp)
                if sp == "train":
                    reasons.append(
                        f"Episode {idx} ({start_utc.isoformat()}..{end_utc.isoformat()}) belongs to 'train' split (leakage)."
                    )
                if declared_split is not None and sp != declared_split:
                    reasons.append(
                        f"Episode {idx} resolved to split {sp!r}, expected {declared_split!r}."
                    )
            except ValueError as exc:
                reasons.append(f"Episode {idx} failed split contract: {exc}")
    return {
        "passed": len(reasons) == 0,
        "declared_split": declared_split,
        "assigned_splits": assigned_splits,
        "reasons": reasons,
    }


def _extract_row(series: Mapping[Any, Any], lead_min: int) -> Mapping[str, Any]:
    if lead_min in series:
        return series[lead_min]
    key = str(lead_min)
    if key in series:
        return series[key]
    raise KeyError(f"Required lead time +{lead_min} min missing from evaluation series.")


def evaluate_gates_from_comparison(
    comparison: Mapping[str, Any],
    *,
    dry_false_alarm_ratio: float | None,
    n_dry_frames: int,
    telemetry: RuntimeBudgetTelemetry | Mapping[str, Any],
    thresholds: GateThresholds | None = None,
    split_check: Mapping[str, Any] | None = None,
    solar_stratified: Mapping[str, Any] | None = None,
    satellite_diagnostics: Mapping[str, Any] | None = None,
) -> GateEvaluationReport:
    """Score all 4 Go/No-Go gates from a `compare_baselines()` summary + dry FA + telemetry."""
    cfg = thresholds or GateThresholds()
    models: Mapping[str, Any] = comparison["models"]
    cand_series = models["candidate_raw"]

    # --- Gate 1: Core skill & +120m bias ---
    g1_checks: dict[str, bool] = {}
    g1_reasons: list[str] = []
    g1_metrics: dict[str, Any] = {}

    for lead_min in cfg.skill_lead_minutes:
        try:
            row = _extract_row(cand_series, lead_min)
            csi20 = _to_float_or_nan(row["categorical"]["20"]["csi"])
            csi30 = _to_float_or_nan(row["categorical"]["30"]["csi"])
            csi40 = _to_float_or_nan(row["categorical"]["40"]["csi"])
            fss9 = _to_float_or_nan(row["fss"]["fss20_9km"])
            fss33 = _to_float_or_nan(row["fss"]["fss20_33km"])
        except KeyError as exc:
            g1_checks[f"lead_{lead_min}m_present"] = False
            g1_reasons.append(str(exc))
            continue

        g1_checks[f"lead_{lead_min}m_present"] = True
        g1_metrics[f"csi20_{lead_min}m"] = csi20
        g1_metrics[f"csi30_{lead_min}m"] = csi30
        g1_metrics[f"csi40_{lead_min}m"] = csi40
        g1_metrics[f"fss20_9km_{lead_min}m"] = fss9
        g1_metrics[f"fss20_33km_{lead_min}m"] = fss33

        finite_ok = all(math.isfinite(x) for x in (csi20, csi30, fss9, fss33))
        g1_checks[f"lead_{lead_min}m_finite_metrics"] = finite_ok
        if not finite_ok:
            g1_reasons.append(
                f"Lead +{lead_min}m has NaN in core skill metrics (CSI20={csi20}, CSI30={csi30}, FSS9={fss9}, FSS33={fss33})."
            )

    try:
        row_120 = _extract_row(cand_series, cfg.bias_lead_min)
        bias_120 = _to_float_or_nan(row_120["categorical"]["20"]["frequency_bias"])
        g1_metrics["bias_120m_20dbz"] = bias_120
        bias_ok = math.isfinite(bias_120) and (
            cfg.bias_120m_min <= bias_120 <= cfg.bias_120m_max
        )
        g1_checks["bias_120m_in_range"] = bias_ok
        if not bias_ok:
            g1_reasons.append(
                f"+{cfg.bias_lead_min}m 20dBZ frequency bias {bias_120:.3f} outside "
                f"[{cfg.bias_120m_min:.2f}, {cfg.bias_120m_max:.2f}]."
            )
    except KeyError as exc:
        g1_checks["bias_120m_in_range"] = False
        g1_reasons.append(str(exc))

    g1_passed = all(g1_checks.values()) and len(g1_checks) > 0
    gate_1 = GateCheckResult(
        name="gate_1_core_skill",
        passed=g1_passed,
        checks=g1_checks,
        reasons=g1_reasons,
        metrics=g1_metrics,
    )

    # --- Gate 2: Spatial realism (>15km speckle & dry false alarm) ---
    g2_checks: dict[str, bool] = {}
    g2_reasons: list[str] = []
    g2_metrics: dict[str, Any] = {"n_dry_frames": int(n_dry_frames)}

    try:
        row_sp = _extract_row(cand_series, cfg.speckle_lead_min)
        speckle_ratio = _to_float_or_nan(row_sp["speckle"]["spurious_ratio"])
        g2_metrics["speckle_60m_ratio"] = speckle_ratio
        g2_metrics["speckle_60m_pixels"] = int(row_sp["speckle"]["spurious_pixels"])
        g2_metrics["pred_echo_60m_pixels"] = int(row_sp["speckle"]["pred_echo_pixels"])
        speckle_ok = math.isfinite(speckle_ratio) and (speckle_ratio <= cfg.speckle_60m_max)
        g2_checks["speckle_60m_within_limit"] = speckle_ok
        if not speckle_ok:
            g2_reasons.append(
                f"+{cfg.speckle_lead_min}m isolated speckle (> {cfg.speckle_distance_km:.0f} km) "
                f"ratio {speckle_ratio:.4f} > {cfg.speckle_60m_max:.4f}."
            )
    except KeyError as exc:
        g2_checks["speckle_60m_within_limit"] = False
        g2_reasons.append(str(exc))

    if n_dry_frames == 0 or dry_false_alarm_ratio is None:
        g2_metrics["dry_false_alarm_ratio"] = None
        if cfg.require_dry_cases:
            g2_checks["dry_cases_present"] = False
            g2_checks["dry_false_alarm_within_limit"] = False
            g2_reasons.append("No Hard Negative / dry episodes were evaluated.")
        else:
            g2_checks["dry_cases_present"] = True
            g2_checks["dry_false_alarm_within_limit"] = True
    else:
        g2_checks["dry_cases_present"] = True
        g2_metrics["dry_false_alarm_ratio"] = float(dry_false_alarm_ratio)
        dry_ok = math.isfinite(dry_false_alarm_ratio) and (
            dry_false_alarm_ratio <= cfg.dry_false_alarm_max
        )
        g2_checks["dry_false_alarm_within_limit"] = dry_ok
        if not dry_ok:
            g2_reasons.append(
                f"Dry / Hard Negative false-alarm area ratio {dry_false_alarm_ratio:.4f} > "
                f"{cfg.dry_false_alarm_max:.4f}."
            )

    g2_passed = all(g2_checks.values())
    gate_2 = GateCheckResult(
        name="gate_2_spatial_realism",
        passed=g2_passed,
        checks=g2_checks,
        reasons=g2_reasons,
        metrics=g2_metrics,
    )

    # --- Gate 3: Baseline comparison ---
    g3_checks: dict[str, bool] = {}
    g3_reasons: list[str] = []
    required_present = ["persistence", "advection"]
    if cfg.require_external_baselines:
        required_present.extend(["us_zeroshot_mean_pm", "steps_p75"])

    for req_name in required_present:
        present = req_name in models
        g3_checks[f"baseline_present_{req_name}"] = present
        if not present:
            g3_reasons.append(f"Required baseline {req_name!r} missing from comparison.")

    # Baselines that candidate raw must strictly beat on +60/+90m CSI(20,30) & 9km FSS.
    active_beat_baselines = [
        b
        for b in ("persistence", "advection", "us_zeroshot_mean_pm", "steps_p75")
        if b in models
    ]
    g3_metrics: dict[str, Any] = {
        "compared_baselines": [b for b in models if b != "candidate_raw"],
        "strict_beat_baselines": active_beat_baselines,
        "deltas": {},
    }

    for b_name in active_beat_baselines:
        b_series = models[b_name]
        b_deltas: dict[str, float] = {}
        for lead_min in cfg.skill_lead_minutes:
            try:
                c_row = _extract_row(cand_series, lead_min)
                b_row = _extract_row(b_series, lead_min)
            except KeyError as exc:
                g3_checks[f"beats_{b_name}_lead_{lead_min}m"] = False
                g3_reasons.append(str(exc))
                continue

            checks_spec = (
                (
                    "csi20",
                    _to_float_or_nan(c_row["categorical"]["20"]["csi"]),
                    _to_float_or_nan(b_row["categorical"]["20"]["csi"]),
                ),
                (
                    "csi30",
                    _to_float_or_nan(c_row["categorical"]["30"]["csi"]),
                    _to_float_or_nan(b_row["categorical"]["30"]["csi"]),
                ),
                (
                    "fss20_9km",
                    _to_float_or_nan(c_row["fss"]["fss20_9km"]),
                    _to_float_or_nan(b_row["fss"]["fss20_9km"]),
                ),
            )
            for metric_tag, c_val, b_val in checks_spec:
                delta = c_val - b_val
                b_deltas[f"{metric_tag}_{lead_min}m"] = delta
                win = math.isfinite(c_val) and math.isfinite(b_val) and (c_val > b_val)
                chk_name = f"beats_{b_name}_{metric_tag}_{lead_min}m"
                g3_checks[chk_name] = win
                if not win:
                    g3_reasons.append(
                        f"Candidate raw {metric_tag} at +{lead_min}m ({c_val:.4f}) failed to beat "
                        f"{b_name} ({b_val:.4f})."
                    )
        g3_metrics["deltas"][b_name] = b_deltas

    g3_passed = all(g3_checks.values()) and len(active_beat_baselines) > 0
    gate_3 = GateCheckResult(
        name="gate_3_baseline_comparison",
        passed=g3_passed,
        checks=g3_checks,
        reasons=g3_reasons,
        metrics=g3_metrics,
    )

    # --- Gate 4: Operational Laptop 6GB --low-vram Budget ---
    gate_4 = evaluate_vram_budget(
        telemetry,
        max_cuda_reserved_gib=cfg.max_cuda_reserved_gib,
        max_cycle_time_min=cfg.max_cycle_time_min,
        operational_cadence_min=cfg.operational_cadence_min,
        min_steps=cfg.min_rollout_steps,
        require_low_vram=cfg.require_low_vram,
        require_mdlus_load=cfg.require_mdlus_load,
    )

    split_info = dict(split_check) if split_check is not None else {"passed": True, "reasons": []}
    split_ok = bool(split_info.get("passed", True))

    skill_md_gates = {
        "skill_gate_1_uncalibrated_raw_skill": gate_3.passed
        and all(
            k.startswith("lead_") and v for k, v in gate_1.checks.items() if k.startswith("lead_")
        ),
        "skill_gate_2_long_lead_area_bias": bool(gate_1.checks.get("bias_120m_in_range", False)),
        "skill_gate_3_false_alarm_and_speckle": gate_2.passed,
        "skill_gate_4_operational_laptop_budget": gate_4.passed,
    }

    overall_passed = gate_1.passed and gate_2.passed and gate_3.passed and gate_4.passed and split_ok
    verdict = "GO" if overall_passed else "NO-GO"

    return GateEvaluationReport(
        verdict=verdict,
        passed=overall_passed,
        gate_1_core_skill=gate_1,
        gate_2_spatial_realism=gate_2,
        gate_3_baseline_comparison=gate_3,
        gate_4_operational_budget=gate_4,
        skill_md_gates=skill_md_gates,
        split_check=split_info,
        thresholds=cfg,
        lead_series=dict(comparison),
        solar_stratified=dict(solar_stratified) if solar_stratified is not None else None,
        satellite_diagnostics=(
            dict(satellite_diagnostics) if satellite_diagnostics is not None else None
        ),
    )


def evaluate_all_gates(
    pred_raw: Any,
    obs: Any,
    telemetry: RuntimeBudgetTelemetry | Mapping[str, Any],
    *,
    obs_history: Any | None = None,
    baselines: Mapping[str, Any] | None = None,
    valid_mask: Any | None = None,
    hard_negative_mask: Any | None = None,
    dry_pred: Any | None = None,
    dry_obs: Any | None = None,
    dry_valid_mask: Any | None = None,
    dx_m: float | None = None,
    grid: TargetGrid | None = None,
    lead_minutes: Sequence[int] | None = None,
    thresholds: GateThresholds | None = None,
    episode_windows: Sequence[tuple[datetime, datetime]] | None = None,
    declared_split: str | None = None,
    allow_hourly_sat_years: bool = False,
    advection_method: str = "cross_corr",
    solar_regimes: Sequence[Any] | np.ndarray | None = None,
    episode_t0_utc: Sequence[Any] | None = None,
    lat: Any | None = None,
    lon: Any | None = None,
    sat_pred: Any | None = None,
    sat_obs: Any | None = None,
    sat_valid_mask: Any | None = None,
    sat_channel_names: Sequence[str] | None = None,
    ir_channel: str = "abi13c",
) -> GateEvaluationReport:
    """Run complete 4-Gate Go/No-Go evaluation on candidate raw predictions and telemetry."""
    cfg = thresholds or GateThresholds()
    resolved_dx = resolve_dx_m(dx_m=dx_m, grid=grid)

    p_raw = to_numpy(pred_raw, dtype=np.float32)
    o = to_numpy(obs, dtype=np.float32)
    if p_raw.shape != o.shape:
        raise ValueError(f"pred_raw shape {p_raw.shape} != obs shape {o.shape}.")
    if p_raw.ndim == 3:
        p_raw = p_raw[None, ...]
        o = o[None, ...]
        vm_b = (
            to_numpy(valid_mask, dtype=bool)[None, ...]
            if valid_mask is not None and to_numpy(valid_mask, dtype=bool).ndim in (2, 3)
            else None
        )
        hist_b = to_numpy(obs_history, dtype=np.float32)[None, ...] if obs_history is not None else None
        base_b = (
            {k: to_numpy(v, dtype=np.float32)[None, ...] for k, v in baselines.items() if v is not None}
            if baselines
            else {}
        )
    elif p_raw.ndim == 4:
        vm_b = to_numpy(valid_mask, dtype=bool) if valid_mask is not None else None
        hist_b = to_numpy(obs_history, dtype=np.float32) if obs_history is not None else None
        base_b = (
            {k: to_numpy(v, dtype=np.float32) for k, v in baselines.items() if v is not None}
            if baselines
            else {}
        )
    else:
        raise ValueError(f"Expected [T, H, W] or [B, T, H, W] arrays, got shape {p_raw.shape}.")

    b_count, n_steps, h, w = p_raw.shape
    if vm_b is None:
        vm_full = np.ones((b_count, n_steps, h, w), dtype=bool)
    elif vm_b.ndim == 2:
        vm_full = np.broadcast_to(vm_b[None, None, :, :], (b_count, n_steps, h, w)).copy()
    elif vm_b.ndim == 3:
        if vm_b.shape[0] == b_count and vm_b.shape[1:] == (h, w):
            vm_full = np.broadcast_to(vm_b[:, None, :, :], (b_count, n_steps, h, w)).copy()
        else:
            vm_full = np.broadcast_to(vm_b[None, :, :, :], (b_count, n_steps, h, w)).copy()
    else:
        vm_full = vm_b

    # Partition episodes into precipitating vs Hard Negative (dry) episodes.
    if hard_negative_mask is not None:
        hn_mask = to_numpy(hard_negative_mask, dtype=bool).reshape(-1)
        if hn_mask.shape[0] != b_count:
            raise ValueError(f"hard_negative_mask length {hn_mask.shape[0]} != batch size {b_count}.")
    else:
        hn_mask = np.array(
            [
                bool(
                    np.any(vm_full[i] & np.isfinite(o[i]))
                    and not np.any((o[i] >= 20.0) & vm_full[i] & np.isfinite(o[i]))
                )
                for i in range(b_count)
            ],
            dtype=bool,
        )

    precip_idx = np.flatnonzero(~hn_mask)
    dry_idx = np.flatnonzero(hn_mask)

    if precip_idx.size == 0:
        raise ValueError("At least one precipitating episode is required to evaluate Gates 1 & 3.")

    precip_pred = p_raw[precip_idx]
    precip_obs = o[precip_idx]
    precip_vm = vm_full[precip_idx]
    precip_hist = hist_b[precip_idx] if hist_b is not None else None
    precip_baselines = {
        k: (v[precip_idx] if v.ndim == 4 else v) for k, v in base_b.items()
    }

    comparison = compare_baselines(
        precip_pred,
        precip_obs,
        obs_history=precip_hist,
        baselines=precip_baselines,
        valid_mask=precip_vm,
        dx_m=resolved_dx,
        lead_minutes=lead_minutes,
        thresholds_dbz=DEFAULT_THRESHOLDS_DBZ,
        fss_scales_km=DEFAULT_FSS_SCALES_KM,
        advection_method=advection_method,
    )

    # Compute Hard Negative / dry-case false-alarm area ratio (>= 20 dBZ).
    dry_fa_pixels = 0
    dry_valid_pixels = 0
    n_dry_frames = 0
    if dry_idx.size > 0:
        dry_res = compute_dry_false_alarm(
            p_raw[dry_idx],
            obs=o[dry_idx],
            valid_mask=vm_full[dry_idx],
            threshold_dbz=20.0,
            dry_mask=np.ones((dry_idx.size, n_steps), dtype=bool),
        )
        dry_fa_pixels += dry_res.false_alarm_pixels
        dry_valid_pixels += dry_res.valid_pixels
        n_dry_frames += dry_res.n_dry_frames

    if dry_pred is not None:
        ext_dry = compute_dry_false_alarm(
            dry_pred,
            obs=dry_obs,
            valid_mask=dry_valid_mask,
            threshold_dbz=20.0,
            dry_mask=np.ones(to_numpy(dry_pred).shape[:-2], dtype=bool),
        )
        dry_fa_pixels += ext_dry.false_alarm_pixels
        dry_valid_pixels += ext_dry.valid_pixels
        n_dry_frames += ext_dry.n_dry_frames

    dry_fa_ratio = (
        float(dry_fa_pixels / dry_valid_pixels)
        if dry_valid_pixels > 0
        else (0.0 if n_dry_frames > 0 else None)
    )

    split_check = _validate_splits(
        episode_windows=episode_windows,
        declared_split=declared_split,
        allow_hourly_sat_years=allow_hourly_sat_years,
    )

    resolved_regimes: np.ndarray | None = None
    if solar_regimes is not None:
        resolved_regimes = np.asarray(solar_regimes, dtype=object)
    elif episode_t0_utc is not None:
        lat_ref = lat if lat is not None else (grid.lat if grid is not None else np.array([[36.0]]))
        lon_ref = lon if lon is not None else (grid.lon if grid is not None else np.array([[127.5]]))
        leads_ref = list(lead_minutes) if lead_minutes is not None else [10 * (i + 1) for i in range(n_steps)]
        resolved_regimes = resolve_solar_regimes(
            episode_t0_utc,
            lat_ref,
            lon_ref,
            lead_minutes=leads_ref,
        )

    solar_stratified: dict[str, Any] | None = None
    if resolved_regimes is not None:
        precip_regimes = resolved_regimes[precip_idx]
        solar_stratified = evaluate_lead_series_by_solar_regime(
            precip_pred,
            precip_obs,
            precip_regimes,
            valid_mask=precip_vm,
            dx_m=resolved_dx,
            lead_minutes=lead_minutes,
            thresholds_dbz=DEFAULT_THRESHOLDS_DBZ,
            fss_scales_km=DEFAULT_FSS_SCALES_KM,
            speckle_distance_km=cfg.speckle_distance_km,
            speckle_echo_dbz=cfg.speckle_echo_dbz,
        )

    satellite_diagnostics: dict[str, Any] | None = None
    if sat_pred is not None and sat_obs is not None:
        satellite_diagnostics = evaluate_satellite_lead_series(
            sat_pred,
            sat_obs,
            valid_mask=sat_valid_mask,
            channel_names=sat_channel_names,
            ir_channel=ir_channel,
            lead_minutes=lead_minutes,
            solar_regimes=resolved_regimes,
        )

    return evaluate_gates_from_comparison(
        comparison,
        dry_false_alarm_ratio=dry_fa_ratio,
        n_dry_frames=n_dry_frames,
        telemetry=telemetry,
        thresholds=cfg,
        split_check=split_check,
        solar_stratified=solar_stratified,
        satellite_diagnostics=satellite_diagnostics,
    )
