"""Unit and integration tests for StormScope-KR Step 2 eval-gate verification suite."""

from __future__ import annotations

import json
import os
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from stormscope_kr.config import build_grid_from_config, load_config
from stormscope_kr.contracts import NO_ECHO_DBZ
from stormscope_kr.eval.baselines import (
    advection_forecast,
    compare_baselines,
    estimate_motion_field,
    persistence_forecast,
    quantile_map_to_reference,
)
from stormscope_kr.eval.gates import (
    GateThresholds,
    evaluate_all_gates,
    evaluate_gates_from_comparison,
)
from stormscope_kr.eval.metrics import (
    classify_solar_regime,
    compute_contingency,
    compute_csi,
    compute_dry_false_alarm,
    compute_frequency_bias,
    compute_fss,
    compute_ir_cold_tail_stats,
    compute_isolated_spurious_echo,
    evaluate_lead_series_by_solar_regime,
    evaluate_satellite_lead_series,
    fss_window_pixels,
    resolve_solar_regimes,
)
from stormscope_kr.eval.vram_budget import (
    RuntimeBudgetTelemetry,
    evaluate_vram_budget,
    telemetry_from_probe_metrics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_gaussian_storm(h: int, w: int, cy: float, cx: float, peak_dbz: float = 52.0, sigma: float = 4.0) -> np.ndarray:
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    field = peak_dbz * np.exp(-r2 / (2.0 * sigma**2)) - 10.0
    return np.maximum(field, NO_ECHO_DBZ).astype(np.float32)


def test_categorical_csi_and_bias_exact_math():
    obs = np.array(
        [
            [25.0, 35.0, 45.0, -10.0],
            [15.0, 22.0, 32.0, np.nan],
            [-10.0, -10.0, 42.0, 10.0],
            [20.0, 30.0, 40.0, -10.0],
        ],
        dtype=np.float32,
    )
    pred = np.array(
        [
            [25.0, 31.0, 15.0, 25.0],  # 20dBZ: H, H, M, FA | 30dBZ: M, H, M, CN
            [25.0, 10.0, 35.0, 50.0],  # (1,3) is NaN in obs -> masked out!
            [-10.0, -10.0, 41.0, -10.0],
            [21.0, 19.0, 40.0, -10.0],
        ],
        dtype=np.float32,
    )
    valid = np.ones_like(obs, dtype=bool)
    valid[3, 3] = False  # explicitly masked out

    # At 20 dBZ across 14 valid pixels:
    # obs >= 20: (0,0)=25, (0,1)=35, (0,2)=45, (1,1)=22, (1,2)=32, (2,2)=42, (3,0)=20, (3,1)=30, (3,2)=40 -> 9 obs
    # pred >= 20: (0,0)=25, (0,1)=31, (0,3)=25, (1,0)=25, (1,2)=35, (2,2)=41, (3,0)=21, (3,2)=40 -> 8 pred
    # hits: (0,0), (0,1), (1,2), (2,2), (3,0), (3,2) -> 6
    # misses: (0,2), (1,1), (3,1) -> 3
    # false_alarms: (0,3), (1,0) -> 2
    # correct_negatives: 14 - 11 = 3
    c20 = compute_contingency(pred, obs, 20.0, valid)
    assert (c20.hits, c20.misses, c20.false_alarms, c20.correct_negatives) == (6, 3, 2, 3)
    assert compute_csi(pred, obs, 20.0, valid) == pytest.approx(6.0 / 11.0)
    assert compute_frequency_bias(pred, obs, 20.0, valid) == pytest.approx(8.0 / 9.0)

    # At 30 dBZ:
    # obs >= 30: (0,1)=35, (0,2)=45, (1,2)=32, (2,2)=42, (3,1)=30, (3,2)=40 -> 6
    # pred >= 30: (0,1)=31, (1,2)=35, (2,2)=41, (3,2)=40 -> 4 (all hits)
    assert compute_csi(pred, obs, 30.0, valid) == pytest.approx(4.0 / 6.0)

    # At 40 dBZ:
    # obs >= 40: (0,2)=45, (2,2)=42, (3,2)=40 -> 3
    # pred >= 40: (2,2)=41, (3,2)=40 -> 2 (both hits)
    assert compute_csi(pred, obs, 40.0, valid) == pytest.approx(2.0 / 3.0)


def test_fss_window_scaling_and_displacement_skill():
    assert fss_window_pixels(9.0, 3000.0) == 3
    assert fss_window_pixels(33.0, 3000.0) == 11
    assert fss_window_pixels(9.0, 2000.0) == 5
    assert fss_window_pixels(33.0, 2000.0) == 17

    obs = np.full((16, 16), NO_ECHO_DBZ, dtype=np.float32)
    pred = np.full((16, 16), NO_ECHO_DBZ, dtype=np.float32)
    obs[7, 7] = 35.0
    pred[7, 8] = 35.0  # shifted by 1 pixel (3 km)

    # Pixel-exact CSI is 0, but 9km (3x3) and 33km (11x11) FSS reward spatial proximity.
    assert compute_csi(pred, obs, 20.0) == pytest.approx(0.0)
    fss_9 = compute_fss(pred, obs, threshold_dbz=20.0, scale_km=9.0, dx_m=3000.0)
    fss_33 = compute_fss(pred, obs, threshold_dbz=20.0, scale_km=33.0, dx_m=3000.0)
    assert 0.5 < fss_9 < fss_33 < 1.0

    # Verify compatibility with Step 1 TargetGrid object (without modifying grid.py).
    cfg = load_config(REPO_ROOT / "configs" / "kr_3km.yaml")
    grid = build_grid_from_config(cfg)
    assert compute_fss(obs, obs, threshold_dbz=20.0, scale_km=9.0, grid=grid) == pytest.approx(1.0)


def test_isolated_spurious_echo_15km_and_dry_false_alarm():
    obs = np.full((32, 32), NO_ECHO_DBZ, dtype=np.float32)
    obs[15, 10] = 25.0  # single observed echo pixel

    pred = np.full((32, 32), NO_ECHO_DBZ, dtype=np.float32)
    pred[15, 15] = 15.0  # exactly 5 px * 3 km = 15.0 km away -> NOT > 15 km
    res_edge = compute_isolated_spurious_echo(pred, obs, dx_m=3000.0, distance_km=15.0, echo_threshold_dbz=0.0)
    assert res_edge.spurious_pixels == 0
    assert res_edge.spurious_ratio == pytest.approx(0.0)

    pred[15, 16] = 15.0  # 6 px * 3 km = 18.0 km away -> strictly > 15 km -> spurious!
    res_far = compute_isolated_spurious_echo(pred, obs, dx_m=3000.0, distance_km=15.0, echo_threshold_dbz=0.0)
    assert res_far.pred_echo_pixels == 2
    assert res_far.spurious_pixels == 1
    assert res_far.spurious_ratio == pytest.approx(0.5)

    # Dry / Hard Negative false-alarm area ratio (>= 20 dBZ).
    dry_obs = np.full((2, 20, 20), NO_ECHO_DBZ, dtype=np.float32)
    dry_pred = np.full((2, 20, 20), NO_ECHO_DBZ, dtype=np.float32)
    dry_pred[0, 0, :4] = 25.0  # 4 / 800 = 0.005 <= 0.01
    dry_ok = compute_dry_false_alarm(dry_pred, dry_obs, threshold_dbz=20.0)
    assert dry_ok.n_dry_frames == 2
    assert dry_ok.false_alarm_area_ratio == pytest.approx(4.0 / 800.0)

    dry_pred[1, 0:2, 0:5] = 22.0  # +10 -> 14 / 800 = 0.0175 > 0.01
    dry_bad = compute_dry_false_alarm(dry_pred, dry_obs, threshold_dbz=20.0)
    assert dry_bad.false_alarm_area_ratio == pytest.approx(14.0 / 800.0)


@pytest.mark.parametrize("method", ["cross_corr", "optical_flow"])
def test_persistence_and_advection_baselines_on_translating_storm(method: str):
    h, w = 64, 64
    n_in, n_out = 6, 12
    vy_true, vx_true = 1.5, 2.0

    hist = np.stack(
        [_make_gaussian_storm(h, w, 16.0 + (t - (n_in - 1)) * vy_true, 12.0 + (t - (n_in - 1)) * vx_true) for t in range(n_in)],
        axis=0,
    )
    obs = np.stack(
        [_make_gaussian_storm(h, w, 16.0 + s * vy_true, 12.0 + s * vx_true) for s in range(1, n_out + 1)],
        axis=0,
    )

    vy_est, vx_est = estimate_motion_field(hist, dx_m=3000.0, method=method)
    assert float(np.median(vy_est)) == pytest.approx(vy_true, abs=0.35)
    assert float(np.median(vx_est)) == pytest.approx(vx_true, abs=0.35)

    persist = persistence_forecast(hist, n_steps=n_out)
    adv = advection_forecast(hist, n_steps=n_out, dx_m=3000.0, method=method)
    assert persist.shape == (n_out, h, w)
    assert adv.shape == (n_out, h, w)

    # Advection must decisively outperform Persistence at +60 min (index 5) and +90 min (index 8).
    for idx in (5, 8):
        csi_adv = compute_csi(adv[idx], obs[idx], 20.0)
        csi_per = compute_csi(persist[idx], obs[idx], 20.0)
        fss_adv = compute_fss(adv[idx], obs[idx], 20.0, scale_km=9.0, dx_m=3000.0)
        fss_per = compute_fss(persist[idx], obs[idx], 20.0, scale_km=9.0, dx_m=3000.0)
        assert csi_adv > 0.75
        assert csi_adv > csi_per + 0.5
        assert fss_adv > fss_per + 0.5

    # Dry history yields pure NO_ECHO_DBZ without hallucinations.
    dry_hist = np.full((n_in, 32, 32), NO_ECHO_DBZ, dtype=np.float32)
    dry_adv = advection_forecast(dry_hist, n_steps=n_out, dx_m=3000.0, method=method)
    assert np.all(dry_adv == NO_ECHO_DBZ)


def test_vram_budget_gate4_thresholds_and_probe_parser():
    probe_metrics = {
        "low_vram": True,
        "load_s": 12.5,
        "run_s": [140.0],
        "leads": [10 * k for k in range(1, 13)],
        "profile": {
            "vram_peak_alloc_gib": 2.41,
            "vram_peak_reserved_gib": 3.12,
            "cpu_ram_peak_gib": 7.8,
        },
    }
    tel = telemetry_from_probe_metrics(probe_metrics)
    res_ok = evaluate_vram_budget(tel)
    assert res_ok.passed is True
    assert res_ok.vram_margin_gib == pytest.approx(3.5 - 3.12)

    # Exceeding 3.5 GiB CUDA reserved -> FAIL
    res_vram_fail = evaluate_vram_budget(
        RuntimeBudgetTelemetry(peak_cuda_reserved_gib=3.55, cycle_time_s=200.0, low_vram=True)
    )
    assert res_vram_fail.passed is False
    assert res_vram_fail.checks["cuda_reserved_within_budget"] is False

    # Exceeding 6.5 min target publish -> FAIL
    res_lat_fail = evaluate_vram_budget(
        RuntimeBudgetTelemetry(peak_cuda_reserved_gib=2.8, cycle_time_s=400.0, low_vram=True)
    )
    assert res_lat_fail.passed is False
    assert res_lat_fail.checks["cycle_within_target_publish"] is False

    # Missing --low-vram or failed .mdlus load -> FAIL
    assert (
        evaluate_vram_budget(
            RuntimeBudgetTelemetry(peak_cuda_reserved_gib=2.8, cycle_time_s=200.0, low_vram=False)
        ).passed
        is False
    )
    assert (
        evaluate_vram_budget(
            RuntimeBudgetTelemetry(
                peak_cuda_reserved_gib=2.8,
                cycle_time_s=200.0,
                low_vram=True,
                mdlus_load_ok=False,
            )
        ).passed
        is False
    )


def _make_full_gate_fixture(h: int = 64, w: int = 64):
    n_in, n_out = 6, 12
    vy, vx = 1.5, 1.5
    obs_hist = np.full((2, n_in, h, w), NO_ECHO_DBZ, dtype=np.float32)
    obs = np.full((2, n_out, h, w), NO_ECHO_DBZ, dtype=np.float32)
    pred_raw = np.full((2, n_out, h, w), NO_ECHO_DBZ, dtype=np.float32)
    us_raw = np.full((2, n_out, h, w), NO_ECHO_DBZ, dtype=np.float32)
    steps_p75 = np.full((2, n_out, h, w), NO_ECHO_DBZ, dtype=np.float32)

    y0, x0 = 14.0, 14.0
    for t in range(n_in):
        d = t - (n_in - 1)
        obs_hist[0, t] = _make_gaussian_storm(h, w, y0 + d * vy, x0 + d * vx)

    for s in range(1, n_out + 1):
        # Accelerating storm so candidate_raw beats linear advection & external baselines.
        cy_t = y0 + s * vy + 0.04 * (s**2)
        cx_t = x0 + s * vx + 0.04 * (s**2)
        obs[0, s - 1] = _make_gaussian_storm(h, w, cy_t, cx_t)
        pred_raw[0, s - 1] = _make_gaussian_storm(h, w, cy_t - 0.1, cx_t - 0.1)
        # Decaying US zero-shot & lagged STEPS p75 baselines.
        us_raw[0, s - 1] = _make_gaussian_storm(h, w, cy_t - 2.0, cx_t - 2.0, peak_dbz=40.0)
        steps_p75[0, s - 1] = _make_gaussian_storm(h, w, cy_t - 1.5, cx_t - 1.5, peak_dbz=46.0)

    valid_mask = np.ones((2, h, w), dtype=bool)
    us_mean_pm = np.stack(
        [
            np.stack(
                [quantile_map_to_reference(us_raw[b, s], obs_hist[b, -1], valid_mask[b]) for s in range(n_out)],
                axis=0,
            )
            for b in range(2)
        ],
        axis=0,
    )
    hn_mask = np.array([False, True], dtype=bool)
    telemetry = RuntimeBudgetTelemetry(
        peak_cuda_reserved_gib=2.95,
        cycle_time_s=240.0,
        low_vram=True,
        n_steps=n_out,
        mdlus_load_ok=True,
    )
    return {
        "pred_raw": pred_raw,
        "obs": obs,
        "obs_history": obs_hist,
        "valid_mask": valid_mask,
        "hard_negative_mask": hn_mask,
        "us_zeroshot_mean_pm": us_mean_pm,
        "steps_p75": steps_p75,
        "telemetry": telemetry,
    }


def test_unified_4gate_go_and_nogo_scenarios():
    fx = _make_full_gate_fixture()
    baselines = {
        "us_zeroshot_mean_pm": fx["us_zeroshot_mean_pm"],
        "steps_p75": fx["steps_p75"],
    }
    test_windows = [
        (
            datetime(2025, 8, 13, 1, 0, tzinfo=timezone.utc),
            datetime(2025, 8, 13, 5, 0, tzinfo=timezone.utc),
        ),
        (
            datetime(2026, 8, 22, 6, 0, tzinfo=timezone.utc),
            datetime(2026, 8, 22, 10, 0, tzinfo=timezone.utc),
        ),
    ]

    report_go = evaluate_all_gates(
        fx["pred_raw"],
        fx["obs"],
        fx["telemetry"],
        obs_history=fx["obs_history"],
        baselines=baselines,
        valid_mask=fx["valid_mask"],
        hard_negative_mask=fx["hard_negative_mask"],
        dx_m=3000.0,
        thresholds=GateThresholds(require_external_baselines=True),
        episode_windows=test_windows,
        declared_split="test",
    )
    assert report_go.verdict == "GO"
    assert report_go.passed is True
    assert all(report_go.skill_md_gates.values())

    # Strictly valid RFC 8259 JSON + round-trip re-scoring.
    parsed = json.loads(report_go.to_json())
    assert parsed["verdict"] == "GO"
    re_scored = evaluate_gates_from_comparison(
        parsed["lead_series"],
        dry_false_alarm_ratio=parsed["gates"]["gate_2_spatial_realism"]["metrics"]["dry_false_alarm_ratio"],
        n_dry_frames=parsed["gates"]["gate_2_spatial_realism"]["metrics"]["n_dry_frames"],
        telemetry=fx["telemetry"],
        thresholds=GateThresholds(require_external_baselines=True),
    )
    assert re_scored.verdict == "GO"

    # NO-GO 1: +120 min frequency bias decay (0.35 US zero-shot style).
    decayed_pred = fx["pred_raw"].copy()
    decayed_pred[0, -1] = NO_ECHO_DBZ
    report_bias_fail = evaluate_all_gates(
        decayed_pred,
        fx["obs"],
        fx["telemetry"],
        obs_history=fx["obs_history"],
        valid_mask=fx["valid_mask"],
        hard_negative_mask=fx["hard_negative_mask"],
        dx_m=3000.0,
    )
    assert report_bias_fail.verdict == "NO-GO"
    assert report_bias_fail.gate_1_core_skill.passed is False

    # NO-GO 2: >15 km isolated spurious echo at +60 min (index 5).
    speckle_pred = fx["pred_raw"].copy()
    speckle_pred[0, 5, 2:10, 50:58] = 25.0
    report_speckle_fail = evaluate_all_gates(
        speckle_pred,
        fx["obs"],
        fx["telemetry"],
        obs_history=fx["obs_history"],
        valid_mask=fx["valid_mask"],
        hard_negative_mask=fx["hard_negative_mask"],
        dx_m=3000.0,
    )
    assert report_speckle_fail.verdict == "NO-GO"
    assert report_speckle_fail.gate_2_spatial_realism.checks["speckle_60m_within_limit"] is False

    # NO-GO 3: Train split leakage rejection.
    train_windows = [
        (
            datetime(2022, 8, 17, 4, 0, tzinfo=timezone.utc),
            datetime(2022, 8, 17, 8, 0, tzinfo=timezone.utc),
        ),
        test_windows[1],
    ]
    report_leak = evaluate_all_gates(
        fx["pred_raw"],
        fx["obs"],
        fx["telemetry"],
        obs_history=fx["obs_history"],
        valid_mask=fx["valid_mask"],
        hard_negative_mask=fx["hard_negative_mask"],
        dx_m=3000.0,
        episode_windows=train_windows,
        declared_split="test",
    )
    assert report_leak.verdict == "NO-GO"
    assert report_leak.split_check["passed"] is False


def test_evaluate_gate_cli_end_to_end(tmp_path: Path):
    script = REPO_ROOT / "scripts" / "evaluate_gate.py"
    out_json = tmp_path / "gate_report.json"
    out_md = tmp_path / "gate_report.md"

    # 1. Synthetic demo GO -> exit 0
    proc_go = subprocess.run(
        [
            sys.executable,
            str(script),
            "--synthetic-demo",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
    )
    assert proc_go.returncode == 0, proc_go.stderr
    assert out_json.is_file() and out_md.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8"))["verdict"] == "GO"
    assert "**GO**" in out_md.read_text(encoding="utf-8")

    # 2. Synthetic demo NO-GO -> exit 1
    proc_fail = subprocess.run(
        [sys.executable, str(script), "--synthetic-demo", "--demo-fail"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
    )
    assert proc_fail.returncode == 1
    assert "**NO-GO**" in proc_fail.stdout

    # 3. NPZ + probe-style telemetry JSON + YAML config -> exit 0
    fx = _make_full_gate_fixture()
    npz_path = tmp_path / "eval_bundle.npz"
    np.savez(
        npz_path,
        pred_raw=fx["pred_raw"],
        obs=fx["obs"],
        obs_history=fx["obs_history"],
        valid_mask=fx["valid_mask"],
        hard_negative_mask=fx["hard_negative_mask"],
        us_zeroshot_mean_pm=fx["us_zeroshot_mean_pm"],
        steps_p75=fx["steps_p75"],
    )
    tel_path = tmp_path / "probe_metrics.json"
    tel_path.write_text(
        json.dumps(
            {
                "low_vram": True,
                "load_s": 10.0,
                "run_s": [180.0],
                "leads": [10 * k for k in range(1, 13)],
                "profile": {
                    "vram_peak_reserved_gib": 3.05,
                    "vram_peak_alloc_gib": 2.35,
                },
            }
        ),
        encoding="utf-8",
    )
    proc_npz = subprocess.run(
        [
            sys.executable,
            str(script),
            "--npz",
            str(npz_path),
            "--telemetry",
            str(tel_path),
            "--config",
            str(REPO_ROOT / "configs" / "kr_3km.yaml"),
            "--declared-split",
            "test",
            "--require-external-baselines",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
    )
    assert proc_npz.returncode == 0, proc_npz.stderr
    assert "**GO**" in proc_npz.stdout

    # 4. Precomputed --report-json re-evaluation round-trip -> exit 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    summary_payload = {
        "comparison": saved["lead_series"],
        "dry_false_alarm_ratio": saved["gates"]["gate_2_spatial_realism"]["metrics"]["dry_false_alarm_ratio"],
        "n_dry_frames": saved["gates"]["gate_2_spatial_realism"]["metrics"]["n_dry_frames"],
        "telemetry": saved["gates"]["gate_4_operational_budget"]["telemetry"],
    }
    summary_path = tmp_path / "summary_input.json"
    summary_path.write_text(json.dumps(summary_payload), encoding="utf-8")
    proc_json = subprocess.run(
        [sys.executable, str(script), "--report-json", str(summary_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
    )
    assert proc_json.returncode == 0, proc_json.stderr
    assert "**GO**" in proc_json.stdout


def test_solar_regime_classification_and_resolution():
    assert classify_solar_regime(0.50) == "day"
    assert classify_solar_regime(0.10) == "day"
    assert classify_solar_regime(0.02) == "twilight"
    assert classify_solar_regime(-0.05) == "night"
    assert classify_solar_regime(-0.40) == "night"

    lat = np.full((4, 4), 36.0, dtype=np.float32)
    lon = np.full((4, 4), 127.5, dtype=np.float32)
    # 2025-11-15: 03:00Z = 12:00 KST (day), 08:25Z = 17:25 KST (twilight), 15:00Z = 00:00 KST (night)
    regimes = resolve_solar_regimes(
        ["2025-11-15T03:00:00Z", "2025-11-15T08:25:00Z", "2025-11-15T15:00:00Z"],
        lat,
        lon,
    )
    assert list(regimes) == ["day", "twilight", "night"]


def test_satellite_ir_cold_tail_and_day_night_stratification():
    # Two episodes (day, night), 2 leads (+10m, +90m), 2 channels (abi02c=VI006, abi13c=IR105)
    h, w = 20, 20
    base_ir = np.linspace(233.0, 285.0, h * w, dtype=np.float32).reshape(h, w)
    obs = np.zeros((2, 2, 2, h, w), dtype=np.float32)
    obs[:, :, 0] = 0.45  # VI006 albedo
    obs[:, :, 1] = base_ir  # IR105 BT [K]

    pred = obs.copy()
    # Day episode (index 0): IR105 cold tail (< 250 K) overcools by -9 K at +90m while VI006 stays accurate.
    cold_mask = base_ir < 250.0
    pred[0, 1, 1, cold_mask] -= 9.0
    pred[0, 1, 0] -= 0.01  # tiny VI006 change

    # Direct single-frame check
    tail = compute_ir_cold_tail_stats(pred[0, 1, 1], obs[0, 1, 1])
    assert tail["quantiles"]["p1"]["delta"] == pytest.approx(-9.0, abs=1e-4)
    assert tail["quantiles"]["p5"]["delta"] == pytest.approx(-9.0, abs=1e-4)
    assert tail["cold_fractions"]["lt_235k"]["pred_frac"] > tail["cold_fractions"]["lt_235k"]["obs_frac"] * 3.0

    # Lead-series + channel separation + day/night stratification
    sat_res = evaluate_satellite_lead_series(
        pred,
        obs,
        channel_names=("abi02c", "abi13c"),
        ir_channel="abi13c",
        lead_minutes=[10, 90],
        solar_regimes=["day", "night"],
    )
    day_90 = sat_res["by_solar_regime"]["day"]["leads"][90]
    night_90 = sat_res["by_solar_regime"]["night"]["leads"][90]

    assert day_90["channels"]["abi02c"]["mae"] < 0.02
    assert day_90["ir_cold_tail"]["quantiles"]["p2"]["delta"] == pytest.approx(-9.0, abs=1e-4)
    assert night_90["ir_cold_tail"]["quantiles"]["p2"]["delta"] == pytest.approx(0.0, abs=1e-5)
    assert sat_res["by_solar_regime"]["twilight"]["n_frames"] == 0


def test_evaluate_all_gates_includes_solar_and_satellite_diagnostics():
    # Minimal 2-episode (1 precip day, 1 precip night) + 1 dry episode fixture
    h, w = 24, 24
    leads = [10 * k for k in range(1, 13)]
    obs = np.full((3, 12, h, w), NO_ECHO_DBZ, dtype=np.float32)
    for t in range(12):
        storm = _make_gaussian_storm(h, w, 12.0, 6.0 + 0.5 * t, peak_dbz=50.0, sigma=3.0)
        obs[0, t] = storm
        obs[1, t] = storm
    pred = obs.copy()  # perfect candidate

    sat_obs = np.full((3, 12, 2, h, w), 260.0, dtype=np.float32)
    sat_obs[:, :, 0] = 0.3
    sat_obs[:, :, 1, :4, :4] = 234.0
    sat_pred = sat_obs.copy()
    sat_pred[0, -1, 1, :4, :4] = 226.0  # daytime cold-tail drift at +120m

    telemetry = RuntimeBudgetTelemetry(
        peak_cuda_reserved_gib=2.8,
        cycle_time_s=270.0,
        n_steps=12,
        low_vram=True,
        mdlus_load_ok=True,
    )
    lat = np.full((h, w), 36.0, dtype=np.float32)
    lon = np.full((h, w), 127.5, dtype=np.float32)

    report = evaluate_all_gates(
        pred,
        obs,
        telemetry,
        lead_minutes=leads,
        dx_m=3000.0,
        episode_t0_utc=[
            "2025-07-20T03:00:00Z",  # day
            "2025-07-20T15:00:00Z",  # night
            "2025-07-20T03:00:00Z",  # dry day
        ],
        lat=lat,
        lon=lon,
        sat_pred=sat_pred,
        sat_obs=sat_obs,
        sat_channel_names=("abi02c", "abi13c"),
        ir_channel="abi13c",
    )
    assert report.solar_stratified is not None
    assert report.solar_stratified["day"]["n_frames"] == 12
    assert report.solar_stratified["night"]["n_frames"] == 12
    assert report.satellite_diagnostics is not None
    assert report.satellite_diagnostics["ir_channel"] == "abi13c"

    md = report.to_markdown()
    assert "Solar-Regime Stratification" in md
    assert "Satellite IR Cold-Tail Diagnostics" in md
    parsed = json.loads(report.to_json())
    assert "solar_stratified" in parsed
    assert "satellite_diagnostics" in parsed
