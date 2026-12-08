"""kr_v1 coord-norm patches must hit the attributes earth2studio StormScope actually reads.

2026-12-05: the live runtime (and Gate 4 benchmark) patched ``central_lat``/``lat_scale``/... which
StormScope does not have, so the Korean model silently ran with US constants and erased echoes.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from stormscope_kr.contracts import KR_COORD_NORM
from stormscope_kr.model.coord_norm import patch_stormscope_coord_norm

ROOT = Path(__file__).resolve().parents[1]
ATTRS = {
    "central_lat": "_CENTRAL_LAT_CONSTANT",
    "lat_scale": "_LAT_SCALE",
    "central_lon": "_CENTRAL_LON_CONSTANT",
    "lon_scale": "_LON_SCALE",
}


class _FakeStormScope:
    """Mimics earth2studio StormScopeBase: US constants as class attributes."""

    _CENTRAL_LAT_CONSTANT = 38.5
    _LAT_SCALE = 15.0
    _CENTRAL_LON_CONSTANT = 262.5
    _LON_SCALE = 36.0


def _load_gate4():
    sys.modules.setdefault("resource", types.ModuleType("resource"))  # Unix-only import in the script
    spec = importlib.util.spec_from_file_location("benchmark_laptop_gate4", ROOT / "scripts" / "benchmark_laptop_gate4.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_src_patch_sets_stormscope_attributes():
    m = patch_stormscope_coord_norm(_FakeStormScope(), profile="kr_v1")
    for key, attr in ATTRS.items():
        assert getattr(m, attr) == KR_COORD_NORM[key]


def test_gate4_patch_sets_stormscope_attributes():
    gate4 = _load_gate4()
    m = _FakeStormScope()
    gate4._patch_kr_v1_coord_norm(m)
    for key, attr in ATTRS.items():
        assert getattr(m, attr) == KR_COORD_NORM[key]
    assert _FakeStormScope._CENTRAL_LON_CONSTANT == 262.5  # instance patch, class untouched


def test_gate4_patch_fails_loudly_without_attributes():
    gate4 = _load_gate4()
    with pytest.raises(AttributeError):
        gate4._patch_kr_v1_coord_norm(object())


def test_real_earth2studio_has_coord_norm_attributes():
    px = pytest.importorskip("earth2studio.models.px")
    for cls in (px.StormScopeMRMS, px.StormScopeGOES):
        for attr in ATTRS.values():
            assert hasattr(cls, attr), f"{cls.__name__} lacks {attr}"


def test_condition_parity_compare_flags_latlon_shift():
    torch = pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("check_condition_parity", ROOT / "scripts" / "check_condition_parity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    train = torch.zeros(1, 72, 4, 4)
    same = mod.compare(train.clone(), train, mod.MRMS_GROUPS, tol=1e-3)
    assert all(r["ok"] for r in same)
    shifted = train.clone()
    shifted[:, 66:68] += 3.75  # the 2026-12-05 live bug: lat/lon features off
    rows = {r["group"]: r for r in mod.compare(shifted, train, mod.MRMS_GROUPS, tol=1e-3)}
    assert not rows["latlon"]["ok"] and all(r["ok"] for g, r in rows.items() if g != "latlon")
    nan = train.clone()
    nan[:, 0, 0, 0] = float("nan")
    assert not {r["group"]: r for r in mod.compare(nan, train, mod.MRMS_GROUPS, tol=1e-3)}["goes_obs"]["ok"]
