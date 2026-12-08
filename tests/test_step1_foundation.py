"""Step 1 guard tests: physical contracts, operational grid parity, splits, key safety, and customizations."""

from __future__ import annotations

import importlib.util
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

from stormscope_kr.config import build_grid_from_config, load_config
from stormscope_kr.contracts import assign_episode_split, validate_backfill_key_slot
from stormscope_kr.grid import MULTIPLE, MIN_PX

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
# Optional: path to the operational case builder used for an exact grid parity check.
REF_GRID_SCRIPT = Path(os.environ.get("STORMSCOPE_REF_GRID_SCRIPT", "__missing__"))


def _load_reference_builder():
    if not REF_GRID_SCRIPT.exists():
        pytest.skip(f"Reference grid script not found at {REF_GRID_SCRIPT}")
    spec = importlib.util.spec_from_file_location("h2026_grid_ref", REF_GRID_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    parent = str(REF_GRID_SCRIPT.parent)
    sys.path.insert(0, parent)
    sys.modules["h2026_grid_ref"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        if parent in sys.path:
            sys.path.remove(parent)
    return mod


def test_grid_parity_with_operational_builder():
    ref_mod = _load_reference_builder()

    cfg_3km = load_config(CONFIGS_DIR / "kr_3km.yaml")
    grid_3km = build_grid_from_config(cfg_3km)
    ref_3km = ref_mod.make_target_grid(
        lat_min=32.0, lat_max=40.0, lon_min=123.0, lon_max=133.0, dx_m=3000.0
    )
    assert grid_3km.shape == (300, 316)
    assert ref_3km.shape == (300, 316)
    np.testing.assert_allclose(grid_3km.x_m, ref_3km.x_m, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(grid_3km.y_m, ref_3km.y_m, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(grid_3km.lat, ref_3km.lat, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(grid_3km.lon, ref_3km.lon, atol=1e-9, rtol=0.0)

    cfg_2km_full = load_config(CONFIGS_DIR / "kr_2km_full.yaml")
    grid_2km_full = build_grid_from_config(cfg_2km_full)
    ref_2km_full = ref_mod.make_target_grid(
        lat_min=32.0, lat_max=40.0, lon_min=123.0, lon_max=133.0, dx_m=2000.0
    )
    assert grid_2km_full.shape == (452, 472)
    assert ref_2km_full.shape == (452, 472)
    np.testing.assert_allclose(grid_2km_full.x_m, ref_2km_full.x_m, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(grid_2km_full.y_m, ref_2km_full.y_m, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(grid_2km_full.lat, ref_2km_full.lat, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(grid_2km_full.lon, ref_2km_full.lon, atol=1e-9, rtol=0.0)


@pytest.mark.parametrize(
    ("config_name", "expected_shape"),
    [
        ("kr_3km.yaml", (300, 316)),
        ("kr_2km_compact.yaml", (368, 384)),
        ("kr_2km_full.yaml", (452, 472)),
    ],
)
def test_all_experiment_grid_invariants(config_name: str, expected_shape: tuple[int, int]):
    cfg = load_config(CONFIGS_DIR / config_name)
    grid = build_grid_from_config(cfg)
    h, w = grid.shape
    assert (h, w) == expected_shape
    assert h >= MIN_PX and w >= MIN_PX
    assert h % MULTIPLE == 0 and w % MULTIPLE == 0
    assert np.all(np.diff(grid.lat, axis=0) > 0), "row 0 must be South"
    assert np.all(np.diff(grid.lon, axis=1) > 0), "col 0 must be West"
    assert np.all(np.isfinite(grid.lat)) and np.all(np.isfinite(grid.lon))


def test_anti_leakage_episode_splits():
    # Valid train episodes
    assert (
        assign_episode_split(
            datetime(2021, 7, 17, 4, 0, tzinfo=timezone.utc),
            datetime(2021, 7, 17, 8, 0, tzinfo=timezone.utc),
        )
        == "train"
    )
    assert (
        assign_episode_split(
            datetime(2022, 8, 17, 4, 0, tzinfo=timezone.utc),
            datetime(2022, 8, 17, 8, 0, tzinfo=timezone.utc),
        )
        == "train"
    )
    assert (
        assign_episode_split(
            datetime(2025, 3, 15, 0, 0, tzinfo=timezone.utc),
            datetime(2025, 3, 15, 4, 0, tzinfo=timezone.utc),
        )
        == "train"
    )

    # Valid val episode
    assert (
        assign_episode_split(
            datetime(2025, 6, 20, 6, 0, tzinfo=timezone.utc),
            datetime(2025, 6, 20, 10, 0, tzinfo=timezone.utc),
        )
        == "val"
    )

    # Winter val (2024-11..12) and winter test (2023-11..2024-03): NAS HSR has no 10-min files
    # after 2025-10. Both are inside the hourly-GK2A years but exempt from that rejection.
    for hourly in (False, True):
        assert (
            assign_episode_split(
                datetime(2024, 12, 10, 3, 0, tzinfo=timezone.utc),
                datetime(2024, 12, 10, 7, 0, tzinfo=timezone.utc),
                allow_hourly_sat_years=hourly,
            )
            == "val"
        )
        assert (
            assign_episode_split(
                datetime(2024, 1, 10, 3, 0, tzinfo=timezone.utc),
                datetime(2024, 1, 10, 7, 0, tzinfo=timezone.utc),
                allow_hourly_sat_years=hourly,
            )
            == "test"
        )
    # Other hourly-GK2A months, 2025-09..12 and episodes straddling a winter window stay out.
    for a, b in (
        (datetime(2024, 6, 10, 3, 0), datetime(2024, 6, 10, 7, 0)),
        (datetime(2025, 11, 10, 3, 0), datetime(2025, 11, 10, 7, 0)),
        (datetime(2024, 10, 31, 22, 0), datetime(2024, 11, 1, 2, 0)),
        (datetime(2024, 12, 31, 13, 0), datetime(2024, 12, 31, 17, 0)),  # guard before train
    ):
        with pytest.raises(ValueError):
            assign_episode_split(a.replace(tzinfo=timezone.utc), b.replace(tzinfo=timezone.utc))

    # Valid test episodes (2025 C3 & 2026 V1/C5)
    assert (
        assign_episode_split(
            datetime(2025, 8, 13, 1, 0, tzinfo=timezone.utc),
            datetime(2025, 8, 13, 5, 0, tzinfo=timezone.utc),
        )
        == "test"
    )
    assert (
        assign_episode_split(
            datetime(2026, 8, 22, 6, 0, tzinfo=timezone.utc),
            datetime(2026, 8, 22, 10, 0, tzinfo=timezone.utc),
        )
        == "test"
    )

    # Reject boundary-straddling and 12h guard-gap violations
    with pytest.raises(ValueError):
        assign_episode_split(
            datetime(2025, 5, 31, 22, 0, tzinfo=timezone.utc),
            datetime(2025, 6, 1, 2, 0, tzinfo=timezone.utc),
        )
    with pytest.raises(ValueError):
        assign_episode_split(
            datetime(2025, 5, 31, 13, 0, tzinfo=timezone.utc),
            datetime(2025, 5, 31, 17, 0, tzinfo=timezone.utc),
        )
    with pytest.raises(ValueError):
        assign_episode_split(
            datetime(2025, 7, 15, 11, 0, tzinfo=timezone.utc),
            datetime(2025, 7, 15, 15, 0, tzinfo=timezone.utc),
        )

    # Reject hourly-only GK2A years (2023-05..2024-12) by default
    with pytest.raises(ValueError):
        assign_episode_split(
            datetime(2024, 7, 10, 6, 0, tzinfo=timezone.utc),
            datetime(2024, 7, 10, 10, 0, tzinfo=timezone.utc),
        )
    assert (
        assign_episode_split(
            datetime(2024, 7, 10, 6, 0, tzinfo=timezone.utc),
            datetime(2024, 7, 10, 10, 0, tzinfo=timezone.utc),
            allow_hourly_sat_years=True,
        )
        == "train"
    )


def test_kma_backfill_key_safety_guard():
    assert validate_backfill_key_slot(1, "KMA_API_KEY") == 1
    assert validate_backfill_key_slot("2", "KMA_API_KEY2") == 2

    with pytest.raises(PermissionError):
        validate_backfill_key_slot(3)
    with pytest.raises(PermissionError):
        validate_backfill_key_slot("3")
    with pytest.raises(PermissionError):
        validate_backfill_key_slot(1, "KMA_API_KEY3")

    for bad_slot in (0, 4, "abc", True):
        with pytest.raises(ValueError):
            validate_backfill_key_slot(bad_slot)
