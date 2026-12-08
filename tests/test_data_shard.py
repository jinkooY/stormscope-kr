"""Tests for Step 2 data-shard pipeline: readers, kr_invariants_v2, dual shards, and Dataset."""

from __future__ import annotations

import gzip
import json
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from scripts.build_shards import main as build_shards_main
from stormscope_kr.config import build_grid_from_config, load_config
from stormscope_kr.contracts import (
    CMX_HEADER_BYTES,
    GK2A_FOR_GOES,
    GOES_MEANS,
    GOES_STDS,
    GOES_VARS,
    KMA_RADAR_SITES_BASE,
    MISSING_COMPOSITE_RADAR_CODES,
    MRMS_MEANS,
    MRMS_STDS,
    MRMS_VARS,
    NO_ECHO_DBZ,
    RADAR_RAW_NO_ECHO_MAX,
    RADAR_RAW_OUTSIDE,
    RADAR_REF_NX,
    RADAR_REF_NY,
    TOPO_ICPT,
    TOPO_SLOPE,
)
from stormscope_kr.data.dataset import (
    StormScopeDataset,
    StormScopeShardDataset,
    StormScopeShardIterableDataset,
    stage_shards,
)
from stormscope_kr.data.invariants import (
    KMA_RADAR_SITES_V2,
    compute_radar_proximity,
    generate_kr_invariants_v2,
    load_invariants_npz,
    save_invariants_npz,
)
from stormscope_kr.data.readers import (
    C1,
    C2,
    GK2A_CAL_IR,
    GK2A_CAL_VNIR,
    KO_N,
    KST,
    find_radar_file,
    grid_lightning_glm,
    is_night_frame,
    load_lightning_events,
    read_gk2a_channel_on_grid,
    read_gk2a_frame,
    read_kma_radar,
    regrid_radar,
)
from stormscope_kr.data.shard_builder import (
    EpisodeRawSpec,
    build_dual_resolution_shards,
    read_episode_dual_resolution,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def _write_hsr_bin(path: Path, raw_i16: np.ndarray) -> Path:
    ny, nx = raw_i16.shape
    header = struct.pack("<hh", nx, ny)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + np.asarray(raw_i16, dtype="<i2").tobytes())
    return path


def _write_cmx_bin_gz(path: Path, raw_i16: np.ndarray) -> Path:
    assert raw_i16.shape == (RADAR_REF_NY, RADAR_REF_NX)
    header = b"\x00" * CMX_HEADER_BYTES
    payload = header + np.asarray(raw_i16, dtype="<i2").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(payload, compresslevel=1))
    return path


def _write_gk2a_nc(path: Path, dn_arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(str(path), mode="w") as ds:
        ny, nx = dn_arr.shape
        ds.createDimension("dim_y", ny)
        ds.createDimension("dim_x", nx)
        var = ds.createVariable("image_pixel_values", "u2", ("dim_y", "dim_x"), fill_value=65535)
        var[:] = dn_arr
    return path


def _write_etopo_nc(path: Path, lat: np.ndarray, lon: np.ndarray, elev: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(str(path), mode="w") as ds:
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        v_la = ds.createVariable("latitude", "f4", ("lat",))
        v_lo = ds.createVariable("longitude", "f4", ("lon",))
        v_z = ds.createVariable("altitude", "f4", ("lat", "lon"))
        v_la[:] = lat
        v_lo[:] = lon
        v_z[:] = elev
    return path


def test_kma_radar_hsr_and_cmx_readers_and_regridding(tmp_path: Path):
    grid_3km = build_grid_from_config(load_config(CONFIGS_DIR / "kr_3km.yaml"))
    grid_2km = build_grid_from_config(load_config(CONFIGS_DIR / "kr_2km_compact.yaml"))

    # Full standard 2881x2305 CMX (.bin.gz with 1024B header) + HSR (.bin with 4B header)
    raw = np.full((RADAR_REF_NY, RADAR_REF_NX), RADAR_RAW_NO_ECHO_MAX, dtype=np.int16)
    # Mark far outer edge as outside coverage (-30000)
    raw[:10, :] = RADAR_RAW_OUTSIDE
    # Place echo band around radar center (1680, 1120) increasing northward (row 0 = South)
    raw[1500:1700, 1000:1250] = 2500  # 25.0 dBZ
    raw[1700:1900, 1000:1250] = 4250  # 42.5 dBZ
    raw[1400:1450, 1000:1250] = -25000  # (-30000, -20000] -> -10.0 dBZ

    t_utc = datetime(2025, 3, 15, 3, 0, tzinfo=timezone.utc)
    kst_str = t_utc.astimezone(KST).strftime("%Y%m%d%H%M")
    hsr_path = _write_hsr_bin(
        tmp_path / "hsr" / "2025" / "03" / f"RDR_HSR_MSK_{kst_str}.bin", raw
    )
    cmx_path = _write_cmx_bin_gz(
        tmp_path / "cmx" / "2025" / "03" / f"RDR_CMX_{kst_str}.bin.gz", raw
    )

    assert find_radar_file(tmp_path / "hsr", t_utc, product="HSR") == hsr_path
    assert find_radar_file(tmp_path / "cmx", t_utc, product="CMX") == cmx_path

    hsr_dbz = read_kma_radar(hsr_path)
    cmx_dbz = read_kma_radar(cmx_path)
    assert hsr_dbz.shape == (RADAR_REF_NY, RADAR_REF_NX)
    assert cmx_dbz.shape == (RADAR_REF_NY, RADAR_REF_NX)
    assert np.isnan(hsr_dbz[0, 0])
    assert hsr_dbz[1420, 1100] == pytest.approx(NO_ECHO_DBZ)
    assert cmx_dbz[1600, 1100] == pytest.approx(25.0)
    assert cmx_dbz[1800, 1100] == pytest.approx(42.5)

    r3, v3 = regrid_radar(cmx_dbz, grid_3km, sampling="nearest")
    r2, v2 = regrid_radar(cmx_dbz, grid_2km, sampling="max")
    assert r3.shape == (300, 316) and r3.dtype == np.float32
    assert r2.shape == (368, 384) and r2.dtype == np.float32
    assert v3.any() and v2.any()
    assert np.nanmax(r3) == pytest.approx(42.5)
    assert np.nanmax(r2) == pytest.approx(42.5)
    # Row 0 is South, so 42.5 dBZ (north of center) appears at higher row indices than 25.0 dBZ
    row_25 = np.where(np.isclose(r3, 25.0))[0].mean()
    row_42 = np.where(np.isclose(r3, 42.5))[0].mean()
    assert row_42 > row_25


def test_gk2a_l1b_reader_wv069_v31_and_night_vi(tmp_path: Path):
    grid = build_grid_from_config(load_config(CONFIGS_DIR / "kr_3km.yaml"))

    # Expected WV069 brightness temperature from NMSC v3.1 constants for DN=1500
    dn_wv069_val = 1500
    p69 = GK2A_CAL_IR["WV069"]
    rad69 = p69["gain"] * dn_wv069_val + p69["offset"]
    te69 = C2 * p69["nu"] / np.log(C1 * (p69["nu"] ** 3) / rad69 + 1.0)
    expected_bt69 = np.float32(p69["c0"] + p69["c1"] * te69 + p69["c2"] * (te69 ** 2))

    # Construct KO NetCDF files: row 0 = North, increasing southward for gradient check
    north_to_south = np.linspace(1200, 2200, KO_N, dtype=np.uint16)[:, None]
    dn_ir_grad = np.broadcast_to(north_to_south, (KO_N, KO_N)).copy()
    dn_wv069 = np.full((KO_N, KO_N), dn_wv069_val, dtype=np.uint16)
    dn_vi006 = np.full((KO_N * 4, KO_N * 4), 300, dtype=np.uint16)  # 0.5 km native
    dn_vi004 = np.full((KO_N * 2, KO_N * 2), 200, dtype=np.uint16)  # 1 km native
    dn_vi008 = np.full((KO_N * 2, KO_N * 2), 250, dtype=np.uint16)  # 1 km native

    day_t = datetime(2025, 6, 15, 3, 0, tzinfo=timezone.utc)  # 12:00 KST (day)
    night_t = datetime(2025, 6, 15, 15, 0, tzinfo=timezone.utc)  # 00:00 KST (night)
    assert not is_night_frame(grid.lat, grid.lon, day_t)
    assert is_night_frame(grid.lat, grid.lon, night_t)

    sat_root = tmp_path / "sat"
    day_stem = day_t.strftime("%Y%m%d%H%M")
    night_stem = night_t.strftime("%Y%m%d%H%M")

    for ch in ("SW038", "WV063", "WV073", "IR105"):
        _write_gk2a_nc(sat_root / "nc" / ch / f"{day_stem}.nc", dn_ir_grad)
        _write_gk2a_nc(sat_root / "nc" / ch / f"{night_stem}.nc", dn_ir_grad)
    _write_gk2a_nc(sat_root / "nc" / "WV069" / f"{day_stem}.nc", dn_wv069)
    _write_gk2a_nc(sat_root / "nc" / "WV069" / f"{night_stem}.nc", dn_wv069)
    _write_gk2a_nc(sat_root / "nc" / "VI004" / f"{day_stem}.nc", dn_vi004)
    _write_gk2a_nc(sat_root / "nc" / "VI006" / f"{day_stem}.nc", dn_vi006)
    _write_gk2a_nc(sat_root / "nc" / "VI008" / f"{day_stem}.nc", dn_vi008)
    # Intentionally omit VI004/VI008 on night frame (matching backfill skip) + write VI006
    _write_gk2a_nc(sat_root / "nc" / "VI006" / f"{night_stem}.nc", dn_vi006)

    # Verify WV069 NMSC v3.1 calibration directly
    bt69_grid, valid69 = read_gk2a_channel_on_grid(
        sat_root / "nc" / "WV069" / f"{day_stem}.nc", "WV069", grid
    )
    assert valid69.all()
    np.testing.assert_allclose(bt69_grid, expected_bt69, rtol=1e-5, atol=1e-4)

    # Verify daytime frame: VI* albedo + IR BT + row 0 = South orientation
    day_arr, sat_valid = read_gk2a_frame(sat_root, day_t, grid)
    assert day_arr.shape == (8, 300, 316)
    p_vi4 = GK2A_CAL_VNIR["VI004"]
    p_vi6 = GK2A_CAL_VNIR["VI006"]
    expected_alb4 = (p_vi4["gain"] * 200.0 + p_vi4["offset"]) * p_vi4["alb"]
    expected_alb6 = (p_vi6["gain"] * 300.0 + p_vi6["offset"]) * p_vi6["alb"]
    np.testing.assert_allclose(day_arr[0], expected_alb4, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(day_arr[1], expected_alb6, rtol=1e-5, atol=1e-5)
    assert np.all(day_arr[1] > 0.0)
    # IR105 has negative gain: higher DN at South (i=899) -> lower BT at South (row 0) -> BT increases Northward
    ir105 = day_arr[GK2A_FOR_GOES.index("IR105")]
    assert ir105[-1, 150] > ir105[0, 150]

    # Verify nighttime frame: VI004, VI006, VI008 zero-filled inside sat_valid; IR/WV preserved
    night_arr, _ = read_gk2a_frame(sat_root, night_t, grid)
    for vi_idx in (0, 1, 2):
        assert np.all(night_arr[vi_idx, sat_valid] == 0.0)
    np.testing.assert_allclose(
        night_arr[GK2A_FOR_GOES.index("WV069")], expected_bt69, rtol=1e-5, atol=1e-4
    )


def test_kma_lightning_glm_grid_and_dedup(tmp_path: Path):
    grid = build_grid_from_config(load_config(CONFIGS_DIR / "kr_3km.yaml"))
    t_target = datetime(2025, 6, 20, 6, 0, tzinfo=timezone.utc)
    # KST for 06:00Z is 15:00 KST; window [t-5m, t) is 14:55:00..14:59:59 KST
    lgt_dir = tmp_path / "lightning"
    lgt_dir.mkdir(parents=True)

    # Overlapping JSON files with a duplicate and an out-of-window strike
    ev1 = {
        "events": [
            {"tm": "20250620145700", "lat": 36.55, "lon": 127.55},  # inside [t-5m, t)
            {"tm": "20250620145800", "lat": 36.55, "lon": 127.55},  # inside [t-5m, t)
            {"tm": "20250620150100", "lat": 36.55, "lon": 127.55},  # outside [t-5m, t)
        ]
    }
    ev2 = {
        "events": [
            {"tm": "20250620145700", "lat": 36.55, "lon": 127.55},  # exact duplicate
        ]
    }
    (lgt_dir / "202506201455.json").write_text(json.dumps(ev1), encoding="utf-8")
    (lgt_dir / "202506201500.json").write_text(json.dumps(ev2), encoding="utf-8")
    # Also include an lgt_pnt.php whitespace-delimited file
    (lgt_dir / "lgt_extra.txt").write_text(
        "#START7777\n20250620145900 127.55 36.55 -15.0 G 0.0\n",
        encoding="utf-8",
    )

    events = load_lightning_events(lgt_dir, t_target - timedelta(minutes=10), t_target)
    assert len(events) == 4  # 3 inside + 1 outside (duplicate removed)

    glm = grid_lightning_glm(events, [t_target], grid, scale=30.0)
    assert glm.shape == (1, 300, 316) and glm.dtype == np.float32
    # 3 strikes in the 0.1 deg cell * scale 30 = 90 max at cell center; bilinear peak near 36.55N, 127.55E
    assert 60.0 <= float(glm.max()) <= 90.0
    max_y, max_x = np.unravel_index(int(np.argmax(glm[0])), grid.shape)
    assert abs(float(grid.lat[max_y, max_x]) - 36.55) < 0.15
    assert abs(float(grid.lon[max_y, max_x]) - 127.55) < 0.15


def test_kr_invariants_v2_all_26_sites_and_topo(tmp_path: Path):
    grid = build_grid_from_config(load_config(CONFIGS_DIR / "kr_3km.yaml"))

    # Verify the 23 volume-data sites + 3 UF-only sites of the KMA API Hub are present
    assert len(KMA_RADAR_SITES_V2) == 26
    for code in KMA_RADAR_SITES_BASE:
        assert code in KMA_RADAR_SITES_V2
    for code in MISSING_COMPOSITE_RADAR_CODES:
        assert code in KMA_RADAR_SITES_V2

    # Build synthetic ETOPO1 NetCDF covering Korea (30..42N, 120..136E)
    et_lat = np.linspace(30.0, 42.0, 49, dtype=np.float32)
    et_lon = np.linspace(120.0, 136.0, 65, dtype=np.float32)
    la2, lo2 = np.meshgrid(et_lat, et_lon, indexing="ij")
    et_z = ((la2 - 34.0) * 150.0 + (lo2 - 126.0) * 50.0).astype(np.float32)
    etopo_nc = _write_etopo_nc(tmp_path / "etopo1_synth.nc", et_lat, et_lon, et_z)

    inv = generate_kr_invariants_v2(grid, etopo_path=etopo_nc)
    assert inv["lsm_or_topo"].shape == (300, 316)
    assert inv["radar_proximity"].shape == (300, 316)
    assert inv["invariants"].shape == (2, 300, 316)
    assert inv["meta"]["n_sites"] == 26
    assert set(MISSING_COMPOSITE_RADAR_CODES).issubset(inv["meta"]["sites"])

    expected_topo = np.clip(TOPO_SLOPE * inv["elev_m"] + TOPO_ICPT, 0.0, 1.0)
    np.testing.assert_allclose(inv["lsm_or_topo"], expected_topo, atol=1e-6)
    assert 0.0 <= float(inv["radar_proximity"].min()) <= float(inv["radar_proximity"].max()) <= 1.0

    # Adding the 7 missing stations strictly increases unclipped proximity near Deokjeokdo (37.24, 126.12)
    base_prox = compute_radar_proximity(
        np.array([[37.236]]), np.array([[126.120]]), sites=KMA_RADAR_SITES_BASE, norm=100.0
    )
    v2_prox = compute_radar_proximity(
        np.array([[37.236]]), np.array([[126.120]]), sites=KMA_RADAR_SITES_V2, norm=100.0
    )
    assert float(v2_prox[0, 0]) > float(base_prox[0, 0])

    saved = save_invariants_npz(inv, tmp_path / "kr_invariants_v2.npz")
    loaded = load_invariants_npz(saved)
    np.testing.assert_allclose(loaded["invariants"], inv["invariants"])


def _make_synthetic_episode_files(
    root: Path,
    episode_id: str,
    t0_utc: datetime,
    n_frames: int = 18,
) -> EpisodeRawSpec:
    times = tuple(t0_utc + timedelta(minutes=10 * k) for k in range(n_frames))
    hsr_dir = root / episode_id / "hsr"
    cmx_dir = root / episode_id / "cmx"
    sat_dir = root / episode_id / "sat"
    lgt_dir = root / episode_id / "lgt"
    lgt_dir.mkdir(parents=True, exist_ok=True)

    # Use smaller valid HSR raw grid (e.g. 576x461 proportional to 2881x2305, dx=500m) for fast tests
    # Wait: radar_index maps TargetGrid (-450km..+450km) / 500m = ~1800px; using full 2881x2305 ensures
    # exact coverage alignment and takes <10ms in numpy.
    raw_base = np.full((RADAR_REF_NY, RADAR_REF_NX), RADAR_RAW_NO_ECHO_MAX, dtype=np.int16)
    raw_base[1600:1760, 1050:1200] = 2800  # 28.0 dBZ
    raw_cmx = np.full((RADAR_REF_NY, RADAR_REF_NX), RADAR_RAW_NO_ECHO_MAX, dtype=np.int16)
    raw_cmx[1600:1760, 1050:1200] = 3400  # 34.0 dBZ

    dn_ir = np.full((KO_N, KO_N), 1500, dtype=np.uint16)
    dn_vi4 = np.full((KO_N, KO_N), 220, dtype=np.uint16)
    dn_vi6 = np.full((KO_N, KO_N), 310, dtype=np.uint16)
    dn_vi8 = np.full((KO_N, KO_N), 260, dtype=np.uint16)

    lgt_events = []
    for k, t in enumerate(times):
        stem = t.strftime("%Y%m%d%H%M")
        _write_hsr_bin(hsr_dir / f"{stem}.bin", raw_base)
        _write_cmx_bin_gz(cmx_dir / f"{stem}.bin.gz", raw_cmx)
        for ch in ("SW038", "WV063", "WV069", "WV073", "IR105"):
            _write_gk2a_nc(sat_dir / "nc" / ch / f"{stem}.nc", dn_ir)
        _write_gk2a_nc(sat_dir / "nc" / "VI004" / f"{stem}.nc", dn_vi4)
        _write_gk2a_nc(sat_dir / "nc" / "VI006" / f"{stem}.nc", dn_vi6)
        _write_gk2a_nc(sat_dir / "nc" / "VI008" / f"{stem}.nc", dn_vi8)

        ev_kst = (t - timedelta(minutes=2)).astimezone(KST).strftime("%Y%m%d%H%M%S")
        lgt_events.append({"tm": ev_kst, "lat": 36.2, "lon": 127.6})

    (lgt_dir / f"{times[0].astimezone(KST).strftime('%Y%m%d%H%M')}.json").write_text(
        json.dumps({"events": lgt_events}), encoding="utf-8"
    )
    return EpisodeRawSpec(
        episode_id=episode_id,
        times_utc=times,
        category="convective",
        hsr_dir=hsr_dir,
        cmx_dir=cmx_dir,
        sat_roots=(sat_dir,),
        lightning_dir=lgt_dir,
    )


def test_single_pass_dual_shards_compact_and_full_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import stormscope_kr.data.shard_builder as sb

    ep_train = _make_synthetic_episode_files(
        tmp_path / "raw", "ep_train_001", datetime(2025, 3, 15, 2, 0, tzinfo=timezone.utc), 18
    )
    ep_val = _make_synthetic_episode_files(
        tmp_path / "raw", "ep_val_001", datetime(2025, 6, 20, 3, 0, tzinfo=timezone.utc), 18
    )

    # Anti-leakage guard: straddling 2025-05-31 22:00..2025-06-01 01:00 must fail
    bad_ep = EpisodeRawSpec(
        episode_id="ep_leak",
        times_utc=tuple(
            datetime(2025, 5, 31, 22, 0, tzinfo=timezone.utc) + timedelta(minutes=10 * k)
            for k in range(18)
        ),
    )
    grid_3km = build_grid_from_config(load_config(CONFIGS_DIR / "kr_3km.yaml"))
    grid_2km_c = build_grid_from_config(load_config(CONFIGS_DIR / "kr_2km_compact.yaml"))
    with pytest.raises(ValueError):
        read_episode_dual_resolution(bad_ep, grid_3km, grid_2km_c)

    # Spy on raw readers to prove single-pass I/O (each file read once for BOTH 3km and 2km)
    call_log = {"radar": 0, "gk2a": 0, "lgt": 0}
    orig_radar = sb.read_kma_radar
    orig_gk2a = sb.read_gk2a_dn
    orig_lgt = sb.load_lightning_events

    def spy_radar(*args, **kwargs):
        call_log["radar"] += 1
        return orig_radar(*args, **kwargs)

    def spy_gk2a(*args, **kwargs):
        call_log["gk2a"] += 1
        return orig_gk2a(*args, **kwargs)

    def spy_lgt(*args, **kwargs):
        call_log["lgt"] += 1
        return orig_lgt(*args, **kwargs)

    monkeypatch.setattr(sb, "read_kma_radar", spy_radar)
    monkeypatch.setattr(sb, "read_gk2a_dn", spy_gk2a)
    monkeypatch.setattr(sb, "load_lightning_events", spy_lgt)

    out_compact = tmp_path / "shards_compact"
    summary = build_dual_resolution_shards(
        [ep_train, ep_val],
        out_compact,
        two_km_mode="compact",
        episodes_per_shard=1,
        land_mask_3km=np.ones((300, 316), dtype=bool),
        land_mask_2km=np.ones((368, 384), dtype=bool),
    )

    # 2 episodes * 18 frames * (1 HSR + 1 CMX) = 72 radar reads (NOT 144!)
    # 2 episodes * 18 frames * 8 GK2A channels = 288 satellite reads (NOT 576!)
    # 2 episodes * 1 lightning load = 2 (NOT 4!)
    assert call_log == {"radar": 72, "gk2a": 288, "lgt": 2}
    assert summary["resolutions"]["3km"]["manifest"]["shape"] == [300, 316]
    assert summary["resolutions"]["2km"]["manifest"]["shape"] == [368, 384]
    assert summary["resolutions"]["3km"]["manifest"]["n_shards"] == 2
    assert summary["resolutions"]["2km"]["manifest"]["n_shards"] == 2

    for shard_file in (out_compact / "3km").glob("*.tar.zst"):
        assert shard_file.read_bytes()[:4] == ZSTD_MAGIC
    for shard_file in (out_compact / "2km").glob("*.tar.zst"):
        assert shard_file.read_bytes()[:4] == ZSTD_MAGIC

    # Test full 2km mode (452x472) via CLI scripts/build_shards.py
    manifest_in = tmp_path / "episodes_manifest.json"
    manifest_in.write_text(
        json.dumps(
            [
                {
                    "episode_id": ep_train.episode_id,
                    "times_utc": [t.isoformat() for t in ep_train.times_utc],
                    "category": ep_train.category,
                    "hsr_dir": str(ep_train.hsr_dir),
                    "cmx_dir": str(ep_train.cmx_dir),
                    "sat_roots": [str(r) for r in ep_train.sat_roots],
                    "lightning_dir": str(ep_train.lightning_dir),
                }
            ]
        ),
        encoding="utf-8",
    )
    out_full = tmp_path / "shards_full"
    rc = build_shards_main(
        [
            "--manifest",
            str(manifest_in),
            "--out-dir",
            str(out_full),
            "--two-km-mode",
            "full",
        ]
    )
    assert rc == 0
    m2_full = json.loads((out_full / "2km" / "manifest.json").read_text(encoding="utf-8"))
    assert m2_full["grid_name"] == "kr_2km_full"
    assert m2_full["shape"] == [452, 472]


def test_nvme_staging_and_pytorch_datasets(tmp_path: Path):
    ep_train = _make_synthetic_episode_files(
        tmp_path / "raw", "ep_ds_001", datetime(2025, 3, 15, 2, 0, tzinfo=timezone.utc), 20
    )
    ep_val = _make_synthetic_episode_files(
        tmp_path / "raw", "ep_ds_002", datetime(2025, 6, 20, 3, 0, tzinfo=timezone.utc), 18
    )
    shard_out = tmp_path / "drive_shards"
    build_dual_resolution_shards(
        [ep_train, ep_val],
        shard_out,
        two_km_mode="compact",
        episodes_per_shard=1,
        land_mask_3km=np.ones((300, 316), dtype=bool),
        land_mask_2km=np.ones((368, 384), dtype=bool),
    )

    # 1. Stage 3km train shards to local NVMe dir & verify idempotency
    nvme_dir = tmp_path / "nvme_3km"
    stage_shards(shard_out / "3km", nvme_dir, split="train", extract=True, verify_sha256=True)
    assert (nvme_dir / "extracted" / "shard_train_kr_3km_0000" / "ep_ds_001.npz").is_file()
    # Second call should be a fast no-op
    stage_shards(shard_out / "3km", nvme_dir, split="train", extract=True, verify_sha256=True)

    # 2. Map-style Dataset over staged dir (20 frames, 6+12=18 window -> 3 windows)
    ds_staged = StormScopeShardDataset(
        nvme_dir,
        split="train",
        n_input_frames=6,
        n_target_frames=12,
        stride_frames=1,
        normalize=False,
    )
    assert len(ds_staged) == 3
    loader = DataLoader(ds_staged, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    assert batch["goes"].shape == (2, 6, len(GOES_VARS), 300, 316)
    assert batch["mrms"].shape == (2, 18, len(MRMS_VARS), 300, 316)
    assert batch["mrms_input"].shape == (2, 6, 3, 300, 316)
    assert batch["mrms_target"].shape == (2, 12, 3, 300, 316)
    assert batch["invariants"].shape == (2, 2, 300, 316)
    assert batch["lat"].shape == (2, 300, 316)
    assert batch["lon"].shape == (2, 300, 316)
    assert batch["radar_valid"].dtype == torch.bool
    assert batch["sat_valid"].dtype == torch.bool
    # Verify physical channel values before normalization (within valid coverage mask)
    rv = batch["radar_valid"][0]
    assert rv.any()
    assert float(batch["mrms"][0, 0, 0][rv].max()) == pytest.approx(34.0, abs=0.2)  # refc (CMX)
    assert float(batch["mrms"][0, 0, 1][rv].max()) == pytest.approx(28.0, abs=0.2)  # refc_base (HSR)
    assert float(batch["mrms"][0, 0, 2].max()) > 0.0  # glm_density

    # 3. Direct .tar.zst reading with normalize=True on 2km val split
    ds_norm = StormScopeShardDataset(
        shard_out / "2km",
        split="val",
        n_input_frames=6,
        n_target_frames=12,
        normalize=True,
        coord_norm="kr_v1",
    )
    assert len(ds_norm) == 1
    sample_n = ds_norm[0]
    assert sample_n["goes"].shape == (6, 8, 368, 384)
    assert sample_n["invariants"].shape == (2, 368, 384)
    # Check normalized refc matches (34.0 - mean) / std
    expected_norm_refc = (34.0 - MRMS_MEANS["refc"]) / MRMS_STDS["refc"]
    rv2 = sample_n["radar_valid"]
    sv2 = sample_n["sat_valid"]
    assert float(sample_n["mrms"][0, 0][rv2].max()) == pytest.approx(expected_norm_refc, abs=0.05)
    # Check normalized ABI01c (VI004)
    p4 = GK2A_CAL_VNIR["VI004"]
    raw_alb4 = (p4["gain"] * 220.0 + p4["offset"]) * p4["alb"]
    expected_norm_abi01 = (raw_alb4 - GOES_MEANS["abi01c"]) / GOES_STDS["abi01c"]
    assert float(sample_n["goes"][0, 0][sv2].mean()) == pytest.approx(expected_norm_abi01, abs=0.02)

    # 4. Streaming IterableDataset directly from .tar.zst shards
    iter_ds = StormScopeShardIterableDataset(
        shard_out / "3km", split="train", n_input_frames=6, n_target_frames=12
    )
    streamed = list(iter_ds)
    assert len(streamed) == 3
    assert streamed[0]["episode_id"] == "ep_ds_001"
    assert streamed[0]["goes"].shape == (6, 8, 300, 316)


def test_zst_backend_clean_error_when_missing(monkeypatch: pytest.MonkeyPatch):
    import builtins
    import shutil
    import stormscope_kr.data.shard_builder as sb

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "zstandard":
            raise ImportError("simulated missing zstandard")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    with pytest.raises(RuntimeError, match="zstandard"):
        sb.detect_zst_backend()


def test_stormscope_dataset_alias_and_invariants_dir_embedding(tmp_path: Path):
    assert StormScopeDataset is StormScopeShardDataset

    grid_3km = build_grid_from_config(load_config(CONFIGS_DIR / "kr_3km.yaml"))
    grid_2km = build_grid_from_config(load_config(CONFIGS_DIR / "kr_2km_compact.yaml"))
    inv_dir = tmp_path / "invariants"
    for g, name in ((grid_3km, "kr_3km"), (grid_2km, "kr_2km_compact")):
        inv = generate_kr_invariants_v2(g, land_mask=np.ones(g.shape, dtype=bool))
        save_invariants_npz(inv, inv_dir / f"kr_invariants_v2_{name}.npz")

    ep_train = _make_synthetic_episode_files(
        tmp_path / "raw", "ep_inv_001", datetime(2025, 3, 15, 2, 0, tzinfo=timezone.utc), 18
    )
    out_dir = tmp_path / "shards"
    build_dual_resolution_shards([ep_train], out_dir, two_km_mode="compact", invariants_dir=inv_dir)

    ds = StormScopeDataset(out_dir / "3km", split="train", n_input_frames=6, n_target_frames=12)
    assert len(ds) == 1
    assert ds[0]["invariants"].shape == (2, 300, 316)


def test_truncated_radar_file_is_treated_as_missing(tmp_path):
    """A truncated NAS HSR file (seen 2026-12-03) must cost one frame, not abort the shard build."""
    import struct

    from stormscope_kr.data.shard_builder import _read_radar_or_none

    bad = tmp_path / "RDR_HSR_MSK_202506270000.bin"
    bad.write_bytes(struct.pack("<hh", 2305, 2881) + b"\x00" * 1000)
    assert _read_radar_or_none(bad, "HSR") is None
    empty = tmp_path / "RDR_HSR_MSK_202212261340.bin"
    empty.write_bytes(b"")
    assert _read_radar_or_none(empty, "HSR") is None
    good = tmp_path / "RDR_HSR_MSK_202506270010.bin"
    good.write_bytes(struct.pack("<hh", 4, 3) + np.zeros(12, dtype="<i2").tobytes())
    assert _read_radar_or_none(good, "HSR").shape == (3, 4)


def test_radar_gap_substitutions_select_missing_and_corrupt_frames():
    """Gemini H8: episodes with a NaN CMX/HSR frame are dropped from shards (builder skips them)."""
    from stormscope_kr.data.shard_builder import radar_gap_substitutions

    subs = ["interp_sat_1step:202506270010", "corrupt_hsr:202506270020", "missing_cmx:202506270030", "missing_sat:x"]
    assert radar_gap_substitutions(subs) == ["corrupt_hsr:202506270020", "missing_cmx:202506270030"]
    assert radar_gap_substitutions(["interp_sat_1step:202506270010"]) == []
