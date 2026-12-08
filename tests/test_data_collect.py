"""Comprehensive synthetic tests for Step 2 data-collect pipeline (R2)."""

from __future__ import annotations

import gzip
import json
import logging
import sqlite3
import struct
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest

from stormscope_kr.contracts import (
    CMX_HEADER_BYTES,
    HSR_HEADER_BYTES,
    NO_ECHO_DBZ,
    RADAR_RAW_NO_ECHO_MAX,
    RADAR_RAW_OUTSIDE,
)
from stormscope_kr.data.kma_backfill import (
    DEFAULT_DAILY_BYTE_CAP,
    BackfillConfig,
    KmaKeyCredential,
    SafeKmaBackfiller,
    TransportResponse,
    env_var_for_slot,
    load_backfill_credentials,
    max_domain_cos_zenith,
    redact_secrets,
    should_skip_nighttime_visible,
)
from stormscope_kr.data.nas_scanner import (
    API_GK2A_CHANNELS,
    NAS_GK2A_CHANNELS,
    REGIME_ORDER,
    ScanConfig,
    build_manifest,
    compute_regime_quotas,
    decode_hsr_binary,
    scan_candidate_episodes,
    stratified_sample_episodes,
    write_manifest_json,
    write_manifest_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9))


def _make_hsr_bytes(grid_int16: np.ndarray) -> bytes:
    ny, nx = grid_int16.shape
    header = struct.pack("<2h", nx, ny)
    return header + np.asarray(grid_int16, dtype="<i2").tobytes()


def _write_hsr_episode(
    hsr_root: Path,
    start_utc: datetime,
    grid_builder,
    *,
    n_frames: int = 24,
    cadence_min: int = 10,
) -> None:
    for i in range(n_frames):
        ts_utc = start_utc + timedelta(minutes=i * cadence_min)
        ts_kst = ts_utc.astimezone(KST)
        out_path = (
            hsr_root
            / f"{ts_kst:%Y}"
            / f"{ts_kst:%m}"
            / f"RDR_HSR_MSK_{ts_kst:%Y%m%d%H%M}.bin"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arr = grid_builder(i)
        out_path.write_bytes(_make_hsr_bytes(arr))


def _regime_grid(regime: str, ny: int = 40, nx: int = 40) -> np.ndarray:
    arr = np.full((ny, nx), -25000, dtype=np.int16)  # valid no-echo -> -10 dBZ
    arr[0, :] = RADAR_RAW_OUTSIDE  # border outside radar coverage -> NaN
    if regime == "convective":
        arr[10:22, 10:22] = 2800  # 28 dBZ stratiform shield
        arr[14:18, 14:18] = 4800  # 48 dBZ intense convective core
    elif regime == "frontal_stratiform":
        arr[6:32, 6:32] = 2600  # widespread 26 dBZ stratiform echo
    elif regime == "winter_snow_yeongdong":
        arr[12:30, 26:36] = 2400  # 24 dBZ east coast / winter snow band
    elif regime == "dry_hard_negative":
        pass  # pure no-echo (-10 dBZ)
    else:
        raise ValueError(regime)
    return arr


class FakeClock:
    def __init__(self, start_utc: datetime) -> None:
        self.now_utc = start_utc
        self.mono = 1000.0
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self.now_utc

    def monotonic(self) -> float:
        return self.mono

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.mono += seconds
        self.now_utc = self.now_utc + timedelta(seconds=seconds)

    def advance(self, seconds: float) -> None:
        self.mono += seconds
        self.now_utc = self.now_utc + timedelta(seconds=seconds)


class FakeTransport:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, params: Mapping[str, Any], timeout: float) -> TransportResponse:
        self.calls.append((url, dict(params)))
        return self.handler(url, params, timeout)


def test_decode_hsr_binary_contracts():
    raw = np.array(
        [
            [RADAR_RAW_OUTSIDE, -29999, RADAR_RAW_NO_ECHO_MAX, -1500],
            [0, 2000, 3550, 5000],
        ],
        dtype=np.int16,
    )
    payload = _make_hsr_bytes(raw)
    assert len(payload) == HSR_HEADER_BYTES + 2 * 4 * 2

    dbz = decode_hsr_binary(payload)
    assert dbz.shape == (2, 4)
    assert np.isnan(dbz[0, 0])
    assert dbz[0, 1] == pytest.approx(NO_ECHO_DBZ)
    assert dbz[0, 2] == pytest.approx(NO_ECHO_DBZ)
    assert dbz[0, 3] == pytest.approx(-15.0)
    assert dbz[1, 0] == pytest.approx(0.0)
    assert dbz[1, 1] == pytest.approx(20.0)
    assert dbz[1, 2] == pytest.approx(35.5)
    assert dbz[1, 3] == pytest.approx(50.0)

    with pytest.raises(ValueError):
        decode_hsr_binary(payload[:-2])


def test_nas_scanner_splits_leakage_and_missing_inventory(tmp_path: Path):
    nas_root = tmp_path / "nas"
    hsr_root = nas_root / "radar_bin"
    cmx_root = nas_root / "radar_vert" / "cmx"
    sat_root = nas_root / "sat_nc"

    # Valid train (2021), val (2025-06), test (2025-08)
    train_start = datetime(2021, 7, 10, 0, 0, tzinfo=timezone.utc)
    val_start = datetime(2025, 6, 10, 0, 0, tzinfo=timezone.utc)
    test_start = datetime(2025, 8, 5, 0, 0, tzinfo=timezone.utc)
    # Invalid: 2024 hourly-only year, 2025-10 excluded, 2025-05-31 11:00Z straddles 12h guard
    gap_2024 = datetime(2024, 7, 10, 0, 0, tzinfo=timezone.utc)
    excluded_oct = datetime(2025, 10, 5, 0, 0, tzinfo=timezone.utc)
    guard_straddle = datetime(2025, 5, 31, 11, 0, tzinfo=timezone.utc)

    for dt, reg in (
        (train_start, "convective"),
        (val_start, "frontal_stratiform"),
        (test_start, "dry_hard_negative"),
        (gap_2024, "convective"),
        (excluded_oct, "convective"),
        (guard_straddle, "convective"),
    ):
        _write_hsr_episode(hsr_root, dt, lambda _i, r=reg: _regime_grid(r))

    # Populate NAS CMX (:00 and :30 only) and NAS GK2A 4ch for train_start
    for i in range(24):
        ts_utc = train_start + timedelta(minutes=10 * i)
        ts_kst = ts_utc.astimezone(KST)
        if ts_kst.minute in (0, 30):
            cmx_p = cmx_root / f"{ts_kst:%Y}" / f"{ts_kst:%m}" / f"RDR_CMX_{ts_kst:%Y%m%d%H%M}.bin.gz"
            cmx_p.parent.mkdir(parents=True, exist_ok=True)
            cmx_p.write_bytes(b"gz")
        for ch in NAS_GK2A_CHANNELS:
            sat_p = sat_root / ch / f"{ts_utc:%Y}" / f"{ts_utc:%m}" / f"GK2A_{ch}_KO_{ts_utc:%Y%m%d%H%M}.nc"
            sat_p.parent.mkdir(parents=True, exist_ok=True)
            sat_p.write_bytes(b"nc")

    cfg = ScanConfig.from_nas_root(nas_root, allowed_years=(2021, 2022, 2024, 2025))
    scan_res = scan_candidate_episodes(cfg)
    cands = scan_res["candidates"]
    splits = {c.episode_id: c.split for c in cands}

    assert splits == {
        "ep_202107100000_train": "train",
        "ep_202506100000_val": "val",
        "ep_202508050000_test": "test",
    }
    assert scan_res["rejection_counts"].get("hourly_sat_gap", 0) >= 1
    assert scan_res["rejection_counts"].get("split_boundary_or_out_of_window", 0) >= 2

    train_ep = next(c for c in cands if c.split == "train")
    assert train_ep.regime == "convective"
    assert train_ep.hsr_completeness == 1.0
    assert train_ep.cmx_nas_completeness == pytest.approx(8 / 24, abs=1e-4)
    assert train_ep.gk2a_nas_completeness == 1.0
    # 16 missing 10-min CMX frames (:10, :20, :40, :50)
    assert len(train_ep.missing_inventory["cmx"]) == 16
    # 4 API GK2A channels * 24 frames = 96 missing GK2A items
    assert len(train_ep.missing_inventory["gk2a"]) == 24 * len(API_GK2A_CHANNELS)
    assert len(train_ep.missing_inventory["lightning"]) >= 4


def test_stratified_sampling_45_25_20_10_and_manifest_io(tmp_path: Path):
    hsr_root = tmp_path / "radar_bin"

    # Build 20 cleanly separated 4h episodes across the 4 regimes:
    # 10 convective (July 2021), 6 frontal (Aug 2021), 5 winter (Jan 2022), 4 dry (May 2022)
    base_times = [
        (datetime(2021, 7, 1 + i, 0, 0, tzinfo=timezone.utc), "convective")
        for i in range(10)
    ] + [
        (datetime(2021, 8, 1 + i, 0, 0, tzinfo=timezone.utc), "frontal_stratiform")
        for i in range(6)
    ] + [
        (datetime(2022, 1, 1 + i, 0, 0, tzinfo=timezone.utc), "winter_snow_yeongdong")
        for i in range(5)
    ] + [
        (datetime(2022, 5, 1 + i, 0, 0, tzinfo=timezone.utc), "dry_hard_negative")
        for i in range(4)
    ]
    for dt, reg in base_times:
        _write_hsr_episode(hsr_root, dt, lambda _i, r=reg: _regime_grid(r))

    quotas = compute_regime_quotas(20)
    assert quotas == {
        "convective": 9,
        "frontal_stratiform": 5,
        "winter_snow_yeongdong": 4,
        "dry_hard_negative": 2,
    }
    assert compute_regime_quotas(100) == {
        "convective": 45,
        "frontal_stratiform": 25,
        "winter_snow_yeongdong": 20,
        "dry_hard_negative": 10,
    }

    cfg = ScanConfig(hsr_root=hsr_root, allowed_years=(2021, 2022))
    m1 = build_manifest(cfg, target_count=20, seed=123)
    m2 = build_manifest(cfg, target_count=20, seed=123)
    assert m1["episodes"] == m2["episodes"]
    assert m1["sampling_summary"]["selected_count"] == 20
    assert m1["sampling_summary"]["selected_by_regime"] == quotas

    # Verify pairwise non-overlapping
    selected_cands = scan_candidate_episodes(cfg)["candidates"]
    picked, _ = stratified_sample_episodes(selected_cands, 20, seed=123)
    for a, b in zip(picked, picked[1:]):
        assert a.end_utc < b.start_utc

    json_path = write_manifest_json(m1, tmp_path / "manifest.json")
    jsonl_path = write_manifest_jsonl(m1, tmp_path / "manifest.jsonl")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded["episodes"]) == 20
    jsonl_lines = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(jsonl_lines) == 20
    assert set(ep["regime"] for ep in jsonl_lines) == set(REGIME_ORDER)


def test_key3_rejection_and_secret_masking(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    with pytest.raises(PermissionError):
        env_var_for_slot(3)
    with pytest.raises(PermissionError):
        load_backfill_credentials([3], environ={"KMA_API_KEY": "a", "KMA_API_KEY2": "b"})
    with pytest.raises(PermissionError):
        BackfillConfig(
            out_root=tmp_path / "out",
            state_db_path=tmp_path / "state.sqlite",
            slots=(3,),
        )
    with pytest.raises(PermissionError):
        KmaKeyCredential(slot=1, env_var_name="KMA_API_KEY" + "3", secret="nope")

    # Verify .env loader ignores slot-3 line and loads KEY1/KEY2 only
    env_file = tmp_path / ".env"
    env_file.write_text(
        "KMA_API_KEY=pub_secret_111\nKMA_API_KEY2=priv_secret_222\nKMA_API_KEY3=forbidden_live_333\n",
        encoding="utf-8",
    )
    creds = load_backfill_credentials((1, 2), env_file=env_file, environ={})
    assert set(creds.keys()) == {1, 2}
    assert "forbidden_live_333" not in repr(creds)
    assert "pub_secret_111" not in repr(creds[1])

    # Static check: no KEY3 string literal in backfill module or CLI
    for rel in ("src/stormscope_kr/data/kma_backfill.py", "scripts/run_backfill.py"):
        src_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "KMA_API_KEY3" not in src_text

    # AuthKey redaction in URLs, exceptions, logs, and SQLite
    raw_secret = "TOP_SECRET_KMA_TOKEN_9876"
    masked = redact_secrets(
        f"https://apihub.kma.go.kr/api/typ01/url/sat_file_down2.php?tm=202507150300&authKey={raw_secret}",
        secrets=(raw_secret,),
    )
    assert raw_secret not in masked
    assert "authKey=***" in masked

    def failing_transport(url: str, params: Mapping[str, Any], timeout: float):
        raise RuntimeError(f"GET {url}?authKey={params['authKey']} timed out")

    manifest = {
        "episodes": [
            {
                "episode_id": "ep_mask_test",
                "missing_inventory": {
                    "cmx": [],
                    "gk2a": [{"channel": "WV069", "timestamp_utc": "2025-07-15T03:00:00Z"}],
                    "lightning": [],
                },
            }
        ]
    }
    cfg = BackfillConfig(
        out_root=tmp_path / "out",
        state_db_path=tmp_path / "mask_state.sqlite",
        slots=(2,),
    )
    runner = SafeKmaBackfiller(
        cfg,
        {2: KmaKeyCredential(slot=2, env_var_name="KMA_API_KEY2", secret=raw_secret)},
        transport=FakeTransport(failing_transport),
    )
    with caplog.at_level(logging.WARNING, logger="stormscope_kr.data.kma_backfill"):
        res = runner.run_manifest(manifest)
    runner.close()

    assert res["failed"] == 1
    assert raw_secret not in caplog.text
    conn = sqlite3.connect(str(cfg.state_db_path))
    rows = conn.execute("SELECT last_error FROM tasks").fetchall()
    conn.close()
    assert len(rows) == 1
    assert raw_secret not in (rows[0][0] or "")
    assert "authKey=***" in (rows[0][0] or "")


def test_nighttime_vi_skip_and_sat_spacing(tmp_path: Path):
    # 2025-07-15 15:00Z == 2025-07-16 00:00 KST (midnight in Korea)
    night_dt = datetime(2025, 7, 15, 15, 0, tzinfo=timezone.utc)
    # 2025-07-15 03:00Z == 2025-07-15 12:00 KST (solar noon in Korea)
    day_dt = datetime(2025, 7, 15, 3, 0, tzinfo=timezone.utc)

    assert max_domain_cos_zenith(night_dt) <= -0.05
    assert max_domain_cos_zenith(day_dt) > 0.5
    assert should_skip_nighttime_visible("gk2a", "VI004", night_dt)[0] is True
    assert should_skip_nighttime_visible("gk2a", "VI008", night_dt)[0] is True
    assert should_skip_nighttime_visible("gk2a", "WV069", night_dt)[0] is False
    assert should_skip_nighttime_visible("gk2a", "VI004", day_dt)[0] is False

    # Spacing floor < 5.0s must raise ValueError
    with pytest.raises(ValueError):
        BackfillConfig(
            out_root=tmp_path / "out",
            state_db_path=tmp_path / "s.sqlite",
            sat_interval_s=4.5,
        )

    hdf5_payload = b"\x89HDF\r\n\x1a\n" + b"\x00" * 1024
    clock = FakeClock(datetime(2025, 7, 15, 4, 0, tzinfo=timezone.utc))
    transport = FakeTransport(
        lambda url, params, timeout: TransportResponse(status_code=200, content=hdf5_payload)
    )
    cfg = BackfillConfig(
        out_root=tmp_path / "out",
        state_db_path=tmp_path / "night_spacing.sqlite",
        slots=(2,),
        sat_interval_s=6.0,
    )
    manifest = {
        "episodes": [
            {
                "episode_id": "ep_day_night",
                "missing_inventory": {
                    "cmx": [],
                    "gk2a": [
                        {"channel": "VI004", "timestamp_utc": "2025-07-15T15:00:00Z"},  # skip
                        {"channel": "VI008", "timestamp_utc": "2025-07-15T15:00:00Z"},  # skip
                        {"channel": "WV069", "timestamp_utc": "2025-07-15T15:00:00Z"},  # fetch
                        {"channel": "VI004", "timestamp_utc": "2025-07-15T03:00:00Z"},  # fetch
                    ],
                    "lightning": [],
                },
            }
        ]
    }
    runner = SafeKmaBackfiller(
        cfg,
        {2: KmaKeyCredential(slot=2, env_var_name="KMA_API_KEY2", secret="key2_val")},
        transport=transport,
        now_fn=clock.now,
        monotonic_fn=clock.monotonic,
        sleep_fn=clock.sleep,
    )
    res = runner.run_manifest(manifest)
    runner.close()

    assert res["skipped_night_zero"] == 2
    assert res["completed"] == 2
    assert res["requests_sent"] == 2
    assert len(transport.calls) == 2
    # Consecutive sat_file_down2.php calls must enforce >= 6.0s sleep
    assert len(clock.sleeps) == 1
    assert clock.sleeps[0] >= 6.0


def test_http_429_30min_cooldown_and_resume_idempotency(tmp_path: Path):
    start_clock = datetime(2025, 7, 20, 3, 0, tzinfo=timezone.utc)
    clock = FakeClock(start_clock)
    hdf5_payload = b"\x89HDF\r\n\x1a\n" + b"\x00" * 1024
    lgt_payload = b"#START7777\n20250720120000 127.0 37.5 -12.3 G 1.2\n"

    mode = {"gk2a_429": True}

    def handler(url: str, params: Mapping[str, Any], timeout: float) -> TransportResponse:
        if "sat_file_down2.php" in url and mode["gk2a_429"]:
            return TransportResponse(status_code=429, content=b"rate limit")
        if "sat_file_down2.php" in url:
            return TransportResponse(status_code=200, content=hdf5_payload)
        if "lgt_pnt.php" in url:
            return TransportResponse(status_code=200, content=lgt_payload)
        raise AssertionError(f"Unexpected URL {url}")

    manifest = {
        "episodes": [
            {
                "episode_id": "ep_429",
                "missing_inventory": {
                    "cmx": [],
                    "gk2a": [
                        {"channel": "WV069", "timestamp_utc": "2025-07-20T03:00:00Z"},
                        {"channel": "WV073", "timestamp_utc": "2025-07-20T03:00:00Z"},
                    ],
                    "lightning": ["2025-07-20T03:00:00Z"],
                },
            }
        ]
    }
    cfg = BackfillConfig(
        out_root=tmp_path / "out",
        state_db_path=tmp_path / "cd_state.sqlite",
        slots=(2,),
        sat_interval_s=5.0,
    )
    cred = {2: KmaKeyCredential(slot=2, env_var_name="KMA_API_KEY2", secret="key2_val")}

    # Run 1: First gk2a hits 429 -> second gk2a deferred without calling HTTP; lightning still runs!
    t1 = FakeTransport(handler)
    r1 = SafeKmaBackfiller(
        cfg, cred, transport=t1, now_fn=clock.now, monotonic_fn=clock.monotonic, sleep_fn=clock.sleep
    )
    s1 = r1.run_manifest(manifest)
    r1.close()
    assert s1["http_429"] == 1
    assert s1["deferred_cooldown"] == 2
    assert s1["completed"] == 1  # lightning succeeded
    assert len(t1.calls) == 2  # 1 gk2a (429) + 1 lightning (200)

    # Run 2 (+10 min): new instance must still honor persisted 30-min cooldown (0 HTTP calls)
    clock.advance(600)
    mode["gk2a_429"] = False
    t2 = FakeTransport(handler)
    r2 = SafeKmaBackfiller(
        cfg, cred, transport=t2, now_fn=clock.now, monotonic_fn=clock.monotonic, sleep_fn=clock.sleep
    )
    s2 = r2.run_manifest(manifest)
    r2.close()
    assert s2["requests_sent"] == 0
    assert s2["deferred_cooldown"] == 2
    assert len(t2.calls) == 0

    # Run 3 (+21 min => +31 min total): cooldown expired -> downloads remaining 2 gk2a tasks
    clock.advance(1260)
    t3 = FakeTransport(handler)
    r3 = SafeKmaBackfiller(
        cfg, cred, transport=t3, now_fn=clock.now, monotonic_fn=clock.monotonic, sleep_fn=clock.sleep
    )
    s3 = r3.run_manifest(manifest)
    r3.close()
    assert s3["completed"] == 2
    assert s3["requests_sent"] == 2
    assert len(t3.calls) == 2

    # Run 4: idempotent resume -> 0 HTTP requests
    t4 = FakeTransport(handler)
    r4 = SafeKmaBackfiller(
        cfg, cred, transport=t4, now_fn=clock.now, monotonic_fn=clock.monotonic, sleep_fn=clock.sleep
    )
    s4 = r4.run_manifest(manifest)
    r4.close()
    assert s4["actionable"] == 0
    assert s4["requests_sent"] == 0
    assert len(t4.calls) == 0


def test_daily_4_5gb_cap_persisted_in_sqlite(tmp_path: Path):
    assert DEFAULT_DAILY_BYTE_CAP == 4_500_000_000

    clock = FakeClock(datetime(2025, 7, 21, 3, 0, tzinfo=timezone.utc))
    # Cap > 4.5 GB must be rejected
    with pytest.raises(ValueError):
        BackfillConfig(
            out_root=tmp_path / "out",
            state_db_path=tmp_path / "bad_cap.sqlite",
            daily_byte_cap=5_000_000_000,
        )

    # Create valid gzipped CMX payload (1024 + 2*2305*2881 zeros compresses to ~13 KB)
    raw_cmx = b"\x00" * (CMX_HEADER_BYTES + 2 * 2305 * 2881)
    gz_cmx = gzip.compress(raw_cmx, compresslevel=1)
    hdf5_payload = b"\x89HDF\r\n\x1a\n" + b"\x00" * 1024

    # Use a small cap (e.g. 2000 bytes) to trigger cap after 1st GK2A response on slot 2,
    # verifying fallback to slot 1 and daily_cap deferral once both slots hit cap.
    cfg = BackfillConfig(
        out_root=tmp_path / "out",
        state_db_path=tmp_path / "cap_state.sqlite",
        slots=(2, 1),
        sat_interval_s=5.0,
        daily_byte_cap=2000,
    )
    creds = {
        2: KmaKeyCredential(slot=2, env_var_name="KMA_API_KEY2", secret="s2"),
        1: KmaKeyCredential(slot=1, env_var_name="KMA_API_KEY", secret="s1"),
    }
    manifest = {
        "episodes": [
            {
                "episode_id": "ep_cap",
                "missing_inventory": {
                    "cmx": ["2025-07-21T03:10:00Z"],
                    "gk2a": [
                        {"channel": "WV069", "timestamp_utc": "2025-07-21T03:00:00Z"},
                        {"channel": "WV073", "timestamp_utc": "2025-07-21T03:00:00Z"},
                        {"channel": "VI004", "timestamp_utc": "2025-07-21T03:00:00Z"},
                    ],
                    "lightning": [],
                },
            }
        ]
    }
    transport = FakeTransport(
        lambda url, params, timeout: TransportResponse(
            status_code=200,
            content=gz_cmx if "rdr_cmp_file.php" in url else hdf5_payload,
        )
    )
    runner = SafeKmaBackfiller(
        cfg, creds, transport=transport, now_fn=clock.now, monotonic_fn=clock.monotonic, sleep_fn=clock.sleep
    )
    res = runner.run_manifest(manifest)
    runner.close()

    # Slot 2 handles task 1 (exceeds 2000B cap? wait: task 1 is 1032B < 2000B, task 2 is 1032B -> 2064B >= 2000B),
    # then slot 1 handles task 3 (1032B) and task 4 (gz_cmx > 10KB -> >= 2000B), so all 4 complete across the 2 keys;
    # a subsequent task on the same KST date must immediately defer with deferred_daily_cap!
    assert res["completed"] == 4

    manifest2 = {
        "episodes": [
            {
                "episode_id": "ep_cap2",
                "missing_inventory": {
                    "cmx": [],
                    "gk2a": [{"channel": "WV069", "timestamp_utc": "2025-07-21T04:00:00Z"}],
                    "lightning": [],
                },
            }
        ]
    }
    t2 = FakeTransport(
        lambda url, params, timeout: TransportResponse(status_code=200, content=hdf5_payload)
    )
    r2 = SafeKmaBackfiller(
        cfg, creds, transport=t2, now_fn=clock.now, monotonic_fn=clock.monotonic, sleep_fn=clock.sleep
    )
    res2 = r2.run_manifest(manifest2)
    r2.close()
    assert res2["deferred_daily_cap"] == 1
    assert res2["requests_sent"] == 0
    assert len(t2.calls) == 0


def test_slot1_20gb_per_slot_daily_cap_override(tmp_path: Path):
    cfg = BackfillConfig(
        out_root=tmp_path / "out",
        state_db_path=tmp_path / "slot1_cap.sqlite",
        slots=(1, 2),
        daily_byte_cap=4_500_000_000,
        daily_byte_cap_by_slot={1: 20_000_000_000},
    )
    assert cfg.daily_cap_for_slot(1) == 20_000_000_000
    assert cfg.daily_cap_for_slot(2) == 4_500_000_000

    with pytest.raises(ValueError):
        BackfillConfig(
            out_root=tmp_path / "out",
            state_db_path=tmp_path / "bad_slot1.sqlite",
            daily_byte_cap_by_slot={1: 26_000_000_000},
        )
    with pytest.raises(ValueError):
        BackfillConfig(
            out_root=tmp_path / "out",
            state_db_path=tmp_path / "bad_slot2.sqlite",
            daily_byte_cap_by_slot={2: 5_000_000_000},
        )


def test_parallel_per_slot_group_lanes(tmp_path: Path):
    """Verify 6-lane (2 slots x 3 products) parallel backfill writes all files cleanly."""
    manifest = {
        "episodes": [
            {
                "episode_id": "ep_par_1",
                "missing_inventory": {
                    "gk2a": [
                        {"channel": "IR105", "timestamp_utc": "2025-07-15T03:00:00Z"},
                        {"channel": "WV069", "timestamp_utc": "2025-07-15T03:00:00Z"},
                        {"channel": "IR105", "timestamp_utc": "2025-07-15T03:10:00Z"},
                        {"channel": "WV069", "timestamp_utc": "2025-07-15T03:10:00Z"},
                    ],
                    "cmx": ["2025-07-15T03:00:00Z", "2025-07-15T03:10:00Z"],
                    "lightning": ["2025-07-15T03:00:00Z", "2025-07-15T03:10:00Z"],
                },
            }
        ]
    }
    used_hosts: set[str] = set()

    def ok_transport(url: str, params: Mapping[str, Any], timeout: float):
        used_hosts.add(url.split("/")[2])
        if "sat_file_down2" in url:
            return TransportResponse(200, b"\x89HDF\r\n\x1a\n" + b"x" * 2048, {})
        if "rdr_cmp_file" in url:
            return TransportResponse(200, gzip.compress(b"\x00" * 1024), {})
        return TransportResponse(200, b"#START7777\n202507150300 127.0 37.5 10.0 G 0.0\n#7777END\n", {})

    cfg = BackfillConfig(
        out_root=tmp_path / "out",
        state_db_path=tmp_path / "par_state.sqlite",
        slots=(1, 2),
        sat_interval_s=5.0,
        cmx_interval_s=2.0,
        lightning_interval_s=0.5,
        parallel_workers=6,
        strict_cmx_size=False,
    )
    creds = {
        1: KmaKeyCredential(slot=1, env_var_name="KMA_API_KEY", secret="secret_1"),
        2: KmaKeyCredential(slot=2, env_var_name="KMA_API_KEY2", secret="secret_2"),
    }
    runner = SafeKmaBackfiller(
        cfg,
        creds,
        transport=FakeTransport(ok_transport),
        sleep_fn=lambda _s: None,
    )
    res = runner.run_manifest(manifest)
    runner.close()

    assert res["completed"] == 8
    assert res["failed"] == 0
    assert res["store_summary"].get("completed") == 8
    assert used_hosts == {"apihub-pub.kma.go.kr", "apihub.kma.go.kr"}


def test_clis_help_and_dry_run(tmp_path: Path):
    for script_rel in ("scripts/scan_episodes.py", "scripts/run_backfill.py"):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / script_rel), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "usage:" in proc.stdout.lower()

    # scan_episodes.py dry-run & manifest write
    nas_root = tmp_path / "nas"
    _write_hsr_episode(
        nas_root / "radar_bin",
        datetime(2021, 7, 15, 0, 0, tzinfo=timezone.utc),
        lambda _i: _regime_grid("convective"),
    )
    manifest_out = tmp_path / "out_manifest.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/scan_episodes.py"),
            "--nas-root",
            str(nas_root),
            "--target-count",
            "1",
            "--dry-run",
            "--out",
            str(manifest_out),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    assert not manifest_out.exists()

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/scan_episodes.py"),
            "--nas-root",
            str(nas_root),
            "--config",
            str(REPO_ROOT / "configs/kr_3km.yaml"),
            "--target-count",
            "1",
            "--out",
            str(manifest_out),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    assert manifest_out.is_file()

    # run_backfill.py dry-run: no DB created, no live keys required
    backfill_root = tmp_path / "bf"
    bf_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/run_backfill.py"),
            "--manifest",
            str(manifest_out),
            "--out-root",
            str(backfill_root),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    bf_summary = json.loads(bf_proc.stdout)
    assert bf_summary["dry_run"] is True
    assert bf_summary["planned_requests"] > 0
    assert not (backfill_root / "backfill_state.sqlite").exists()

    # run_backfill.py --slots 3 must fail with PermissionError
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/run_backfill.py"),
            "--manifest",
            str(manifest_out),
            "--out-root",
            str(backfill_root),
            "--slots",
            "3",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode != 0
    assert "PermissionError" in bad_proc.stderr


def test_quota_text_fallback_switches_slots_and_lazy_subset_scan(tmp_path: Path):
    # 1. Quota-exceeded text on HTTP 200 triggers slot switch (2 -> 1) without failing
    hdf5_payload = b"\x89HDF\r\n\x1a\n" + b"\x00" * 1024
    clock = FakeClock(datetime(2025, 7, 22, 3, 0, tzinfo=timezone.utc))
    seen_slots: list[str] = []

    def handler(url: str, params: Mapping[str, Any], timeout: float) -> TransportResponse:
        seen_slots.append(str(params["authKey"]))
        if params["authKey"] == "key2_val":
            return TransportResponse(status_code=200, content="일일 호출 한도 초과".encode("utf-8"))
        return TransportResponse(status_code=200, content=hdf5_payload)

    manifest = {
        "episodes": [
            {
                "episode_id": "ep_quota_switch",
                "missing_inventory": {
                    "cmx": [],
                    "gk2a": [{"channel": "WV069", "timestamp_utc": "2025-07-22T03:00:00Z"}],
                    "lightning": [],
                },
            }
        ]
    }
    cfg = BackfillConfig(
        out_root=tmp_path / "bf_quota",
        state_db_path=tmp_path / "quota.sqlite",
        slots=(2, 1),
        sat_interval_s=5.0,
    )
    creds = {
        2: KmaKeyCredential(slot=2, env_var_name="KMA_API_KEY2", secret="key2_val"),
        1: KmaKeyCredential(slot=1, env_var_name="KMA_API_KEY", secret="key1_val"),
    }
    runner = SafeKmaBackfiller(
        cfg,
        creds,
        transport=FakeTransport(handler),
        now_fn=clock.now,
        monotonic_fn=clock.monotonic,
        sleep_fn=clock.sleep,
    )
    res = runner.run_manifest(manifest)
    runner.close()
    assert res["completed"] == 1
    assert res["failed"] == 0
    assert seen_slots == ["key2_val", "key1_val"]

    # 2. Lazy NAS scan + strict subset (Tier S -> Tier M) + min_per_split
    hsr_root = tmp_path / "lazy_nas" / "radar_bin"
    for day, reg in [
        (datetime(2021, 7, 1, 0, 0, tzinfo=timezone.utc), "convective"),
        (datetime(2021, 7, 2, 0, 0, tzinfo=timezone.utc), "frontal_stratiform"),
        (datetime(2022, 1, 1, 0, 0, tzinfo=timezone.utc), "winter_snow_yeongdong"),
        (datetime(2022, 5, 1, 0, 0, tzinfo=timezone.utc), "dry_hard_negative"),
        (datetime(2025, 6, 5, 0, 0, tzinfo=timezone.utc), "convective"),
        (datetime(2025, 8, 5, 0, 0, tzinfo=timezone.utc), "convective"),
    ]:
        _write_hsr_episode(hsr_root, day, lambda _i, r=reg: _regime_grid(r))

    scan_cfg = ScanConfig.from_nas_root(tmp_path / "lazy_nas", allowed_years=(2021, 2022, 2025))
    cache_path = tmp_path / "candidates_cache.json"
    m_small = build_manifest(
        scan_cfg,
        target_count=4,
        seed=42,
        lazy_nas=True,
        hsr_frame_stride=6,
        min_per_split={"val": 1, "test": 1},
        candidates_cache_path=cache_path,
    )
    assert cache_path.is_file()
    small_ids = {ep["episode_id"] for ep in m_small["episodes"]}
    assert len(small_ids) == 4
    assert m_small["sampling_summary"]["selected_by_split"].get("val", 0) >= 1
    assert m_small["sampling_summary"]["selected_by_split"].get("test", 0) >= 1

    from stormscope_kr.data.nas_scanner import candidate_from_dict

    m_large = build_manifest(
        scan_cfg,
        target_count=6,
        seed=42,
        lazy_nas=True,
        seed_episodes=[candidate_from_dict(ep) for ep in m_small["episodes"]],
        candidates_cache_path=cache_path,
    )
    large_ids = {ep["episode_id"] for ep in m_large["episodes"]}
    assert small_ids.issubset(large_ids)
    assert len(large_ids) == 6
