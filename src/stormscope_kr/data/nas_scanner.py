"""NAS HSR episode scanner and stratified 4-regime sampler for StormScope-KR."""

from __future__ import annotations

import gzip
import json
import math
import os
import random
import re
import struct
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from stormscope_kr.contracts import (
    GK2A_FOR_GOES,
    HSR_HEADER_BYTES,
    NO_ECHO_DBZ,
    RADAR_RAW_NO_ECHO_MAX,
    RADAR_RAW_OUTSIDE,
    assign_episode_split,
)

KST = timezone(timedelta(hours=9))

NAS_GK2A_CHANNELS: tuple[str, ...] = ("IR105", "SW038", "WV063", "VI006")
API_GK2A_CHANNELS: tuple[str, ...] = ("VI004", "VI008", "WV069", "WV073")

REGIME_WEIGHTS: dict[str, float] = {
    "convective": 0.45,
    "frontal_stratiform": 0.25,
    "winter_snow_yeongdong": 0.20,
    "dry_hard_negative": 0.10,
}

REGIME_ORDER: tuple[str, ...] = (
    "convective",
    "frontal_stratiform",
    "winter_snow_yeongdong",
    "dry_hard_negative",
)

DEFAULT_ALLOWED_YEARS: tuple[int, ...] = (2021, 2022, 2025)

_HSR_KST_RE = re.compile(r"^RDR_HSR_MSK_(\d{12})\.bin(?:\.gz)?$")
_UTC_BIN_RE = re.compile(r"^(\d{12})\.bin(?:\.gz)?$")


@dataclass(frozen=True)
class RegimeThresholds:
    """Thresholds for classifying 4-hour HSR episodes into the 4 meteorological regimes."""

    dry_max_area_20dbz_frac: float = 0.002
    dry_max_dbz: float = 20.0
    dry_max_p99_dbz: float = 15.0
    winter_months: tuple[int, ...] = (11, 12, 1, 2, 3)
    winter_min_echo_frac: float = 0.002
    winter_min_max_dbz: float = 15.0
    convective_min_max_dbz: float = 42.0
    convective_min_area_35dbz_frac: float = 0.002
    convective_min_area_40dbz_frac: float = 0.0005
    convective_core_ratio: float = 0.08
    convective_ratio_min_dbz: float = 35.0
    frontal_min_area_20dbz_frac: float = 0.005


@dataclass(frozen=True)
class HsrFrameSummary:
    """Lightweight summary extracted from one decoded HSR binary frame."""

    timestamp_utc: datetime
    path: str
    ny: int
    nx: int
    valid_pixels: int
    area_15dbz_frac: float
    area_20dbz_frac: float
    area_30dbz_frac: float
    area_35dbz_frac: float
    area_40dbz_frac: float
    echo_frac: float
    max_dbz: float
    p99_dbz: float
    west_sea_echo_frac: float
    east_coast_echo_frac: float


@dataclass(frozen=True)
class CandidateEpisode:
    """A 4-hour candidate episode with split, regime, stats, and missing inventory."""

    episode_id: str
    split: str
    regime: str
    start_utc: str
    end_utc: str
    timestamps_utc: tuple[str, ...]
    hsr_completeness: float
    cmx_nas_completeness: float
    gk2a_nas_completeness: float
    radar_stats: dict[str, float]
    missing_inventory: dict[str, list[Any]]
    signal_score: float


@dataclass(frozen=True)
class ScanConfig:
    """Configuration for scanning NAS archives or local fixtures."""

    hsr_root: Path
    cmx_root: Path | None = None
    sat_root: Path | None = None
    lightning_root: Path | None = None
    episode_hours: int = 4
    cadence_min: int = 10
    min_hsr_completeness: float = 0.90
    allowed_years: tuple[int, ...] = DEFAULT_ALLOWED_YEARS
    allow_hourly_sat_years: bool = False
    anchor_step_min: int = 60
    thresholds: RegimeThresholds = field(default_factory=RegimeThresholds)

    @classmethod
    def from_nas_root(
        cls,
        nas_root: str | Path,
        *,
        episode_hours: int = 4,
        cadence_min: int = 10,
        min_hsr_completeness: float = 0.90,
        allowed_years: tuple[int, ...] = DEFAULT_ALLOWED_YEARS,
        allow_hourly_sat_years: bool = False,
        anchor_step_min: int = 60,
        thresholds: RegimeThresholds | None = None,
    ) -> "ScanConfig":
        root = Path(nas_root)
        return cls(
            hsr_root=root / "radar_bin",
            cmx_root=root / "radar_vert" / "cmx",
            sat_root=root / "sat_nc",
            lightning_root=None,
            episode_hours=episode_hours,
            cadence_min=cadence_min,
            min_hsr_completeness=min_hsr_completeness,
            allowed_years=allowed_years,
            allow_hourly_sat_years=allow_hourly_sat_years,
            anchor_step_min=anchor_step_min,
            thresholds=thresholds or RegimeThresholds(),
        )


def decode_hsr_binary(data: bytes) -> np.ndarray:
    """Decode a KMA HSR binary payload (4B int16 header + int16*100 dBZ grid, row 0 = South)."""
    if len(data) < HSR_HEADER_BYTES:
        raise ValueError(f"HSR payload too short ({len(data)} bytes < {HSR_HEADER_BYTES}).")
    nx, ny = struct.unpack("<2h", data[:HSR_HEADER_BYTES])
    if nx <= 0 or ny <= 0:
        raise ValueError(f"Invalid HSR header dimensions: nx={nx}, ny={ny}.")
    expected_bytes = HSR_HEADER_BYTES + nx * ny * 2
    if len(data) < expected_bytes:
        raise ValueError(
            f"Truncated HSR payload: got {len(data)} bytes, expected at least {expected_bytes} for {ny}x{nx}."
        )
    raw = np.frombuffer(
        data, dtype="<i2", count=nx * ny, offset=HSR_HEADER_BYTES
    ).reshape((ny, nx))
    dbz = (raw.astype(np.float32) / 100.0)
    dbz[raw <= RADAR_RAW_NO_ECHO_MAX] = NO_ECHO_DBZ
    dbz[raw <= RADAR_RAW_OUTSIDE] = np.nan
    return dbz


def read_hsr_file(path: Path) -> np.ndarray:
    """Read and decode an HSR `.bin` or `.bin.gz` file."""
    raw_bytes = path.read_bytes()
    if path.name.endswith(".gz"):
        raw_bytes = gzip.decompress(raw_bytes)
    return decode_hsr_binary(raw_bytes)


def _exact_int16_p99(mapped: np.ndarray, valid_count: int) -> float:
    """Compute exact 99th percentile on int16*100 radar values via O(N) histogram."""
    if valid_count <= 0:
        return NO_ECHO_DBZ
    mx = int(mapped.max())
    mn = int(mapped.min())
    if mn >= -20000 and mx <= 15000:
        counts = np.bincount((mapped.astype(np.int32) + 20000).ravel(), minlength=35001)
        csum = np.cumsum(counts)
        target = 0.99 * (valid_count - 1)
        lo_idx = int(target)
        hi_idx = min(valid_count - 1, lo_idx + 1)
        v_lo = int(np.searchsorted(csum, lo_idx + 1)) - 20000
        v_hi = int(np.searchsorted(csum, hi_idx + 1)) - 20000
        return float(v_lo + (target - lo_idx) * (v_hi - v_lo)) / 100.0
    return float(np.percentile(mapped.astype(np.float32) / 100.0, 99.0))


def summarize_hsr_frame(path: Path, timestamp_utc: datetime) -> HsrFrameSummary:
    """Decode one HSR file and extract precipitation coverage and intensity metrics."""
    raw_bytes = path.read_bytes()
    if path.name.endswith(".gz"):
        raw_bytes = gzip.decompress(raw_bytes)
    if len(raw_bytes) < HSR_HEADER_BYTES:
        raise ValueError(f"HSR payload too short ({len(raw_bytes)} bytes < {HSR_HEADER_BYTES}).")
    nx, ny = struct.unpack("<2h", raw_bytes[:HSR_HEADER_BYTES])
    if nx <= 0 or ny <= 0:
        raise ValueError(f"Invalid HSR header dimensions: nx={nx}, ny={ny}.")
    expected_bytes = HSR_HEADER_BYTES + nx * ny * 2
    if len(raw_bytes) < expected_bytes:
        raise ValueError(
            f"Truncated HSR payload: got {len(raw_bytes)} bytes, expected at least {expected_bytes} for {ny}x{nx}."
        )
    raw = np.frombuffer(raw_bytes, dtype="<i2", count=nx * ny, offset=HSR_HEADER_BYTES).reshape((ny, nx))
    valid = raw > RADAR_RAW_OUTSIDE
    valid_count = int(valid.sum())
    if valid_count == 0:
        return HsrFrameSummary(
            timestamp_utc=timestamp_utc,
            path=str(path),
            ny=ny,
            nx=nx,
            valid_pixels=0,
            area_15dbz_frac=0.0,
            area_20dbz_frac=0.0,
            area_30dbz_frac=0.0,
            area_35dbz_frac=0.0,
            area_40dbz_frac=0.0,
            echo_frac=0.0,
            max_dbz=NO_ECHO_DBZ,
            p99_dbz=NO_ECHO_DBZ,
            west_sea_echo_frac=0.0,
            east_coast_echo_frac=0.0,
        )

    vals_raw = raw[valid]
    mapped = np.where(vals_raw <= RADAR_RAW_NO_ECHO_MAX, -1000, vals_raw)
    inv_valid = 1.0 / float(valid_count)
    area_15 = float((mapped >= 1500).sum()) * inv_valid
    area_20 = float((mapped >= 2000).sum()) * inv_valid
    area_30 = float((mapped >= 3000).sum()) * inv_valid
    area_35 = float((mapped >= 3500).sum()) * inv_valid
    area_40 = float((mapped >= 4000).sum()) * inv_valid
    echo_frac = float((mapped > -1000).sum()) * inv_valid
    max_dbz = float(mapped.max()) / 100.0
    p99_dbz = _exact_int16_p99(mapped, valid_count)

    # Normalized West Sea / East Coast slices (row 0 = South, col 0 = West)
    west_cols = max(1, int(nx * 0.35))
    east_cols = min(nx - 1, int(nx * 0.65))
    north_rows = min(ny - 1, int(ny * 0.50))

    west_mask = valid[:, :west_cols]
    west_echo = (
        float((raw[:, :west_cols][west_mask] >= 1500).sum()) / float(west_mask.sum())
        if west_mask.any()
        else 0.0
    )
    east_mask = valid[north_rows:, east_cols:]
    east_echo = (
        float((raw[north_rows:, east_cols:][east_mask] >= 1500).sum()) / float(east_mask.sum())
        if east_mask.any()
        else 0.0
    )

    return HsrFrameSummary(
        timestamp_utc=timestamp_utc,
        path=str(path),
        ny=ny,
        nx=nx,
        valid_pixels=valid_count,
        area_15dbz_frac=area_15,
        area_20dbz_frac=area_20,
        area_30dbz_frac=area_30,
        area_35dbz_frac=area_35,
        area_40dbz_frac=area_40,
        echo_frac=echo_frac,
        max_dbz=max_dbz,
        p99_dbz=p99_dbz,
        west_sea_echo_frac=west_echo,
        east_coast_echo_frac=east_echo,
    )


def parse_hsr_timestamp_utc(path: Path) -> datetime | None:
    """Parse UTC timestamp from a NAS KST filename (`RDR_HSR_MSK_<KST>.bin`) or UTC fixture."""
    name = path.name
    m_kst = _HSR_KST_RE.match(name)
    if m_kst:
        dt_kst = datetime.strptime(m_kst.group(1), "%Y%m%d%H%M").replace(tzinfo=KST)
        return dt_kst.astimezone(timezone.utc)
    m_utc = _UTC_BIN_RE.match(name)
    if m_utc:
        return datetime.strptime(m_utc.group(1), "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    return None


def _collect_scandir_files(root: Path, allowed_years: tuple[int, ...] | None) -> list[Path]:
    """Fast recursive file listing using os.scandir with year pruning and thread parallelism."""
    if not root.exists():
        return []
    year_filter: set[str] | None = None
    if allowed_years:
        year_filter = {str(y) for y in allowed_years}
        # Include Jan of y+1 in case Dec 31 UTC crosses into Jan 1 KST
        extra_years = {str(y + 1) for y in allowed_years}
    else:
        extra_years = set()

    scan_dirs: list[Path] = []
    direct_files: list[Path] = []
    for entry in os.scandir(root):
        if entry.is_file(follow_symlinks=False):
            direct_files.append(Path(entry.path))
        elif entry.is_dir(follow_symlinks=False):
            name = entry.name
            if year_filter is not None and name.isdigit() and len(name) == 4:
                if name in year_filter:
                    for sub in os.scandir(entry.path):
                        if sub.is_dir(follow_symlinks=False):
                            scan_dirs.append(Path(sub.path))
                        elif sub.is_file(follow_symlinks=False):
                            direct_files.append(Path(sub.path))
                elif name in extra_years:
                    jan = Path(entry.path) / "01"
                    if jan.is_dir():
                        scan_dirs.append(jan)
            else:
                scan_dirs.append(Path(entry.path))

    def _walk_dir(d: Path) -> list[Path]:
        out: list[Path] = []
        stack = [d]
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for e in it:
                        if e.is_file(follow_symlinks=False):
                            out.append(Path(e.path))
                        elif e.is_dir(follow_symlinks=False):
                            stack.append(Path(e.path))
            except OSError:
                continue
        return out

    if len(scan_dirs) > 1:
        with ThreadPoolExecutor(max_workers=min(16, len(scan_dirs))) as ex:
            for sub_files in ex.map(_walk_dir, scan_dirs):
                direct_files.extend(sub_files)
    elif len(scan_dirs) == 1:
        direct_files.extend(_walk_dir(scan_dirs[0]))
    return direct_files


def discover_hsr_files(
    hsr_root: Path,
    allowed_years: tuple[int, ...] = DEFAULT_ALLOWED_YEARS,
) -> dict[datetime, Path]:
    """Discover HSR radar files under `hsr_root` and index by UTC timestamp."""
    if not hsr_root.exists():
        return {}
    allowed_set = set(allowed_years) if allowed_years else None
    found: dict[datetime, Path] = {}
    for candidate in sorted(_collect_scandir_files(hsr_root, allowed_years or None)):
        if not (candidate.name.endswith(".bin") or candidate.name.endswith(".bin.gz")):
            continue
        ts_utc = parse_hsr_timestamp_utc(candidate)
        if ts_utc is None:
            continue
        if allowed_set is not None and ts_utc.year not in allowed_set:
            # Also allow Dec 31 KST/UTC boundary if adjacent year is in allowed_set
            ts_kst = ts_utc.astimezone(KST)
            if ts_kst.year not in allowed_set:
                continue
        # Prefer uncompressed .bin if both exist
        if ts_utc not in found or not candidate.name.endswith(".gz"):
            found[ts_utc] = candidate
    return dict(sorted(found.items(), key=lambda kv: kv[0]))


def _find_cmx_file(cmx_root: Path | None, ts_utc: datetime) -> Path | None:
    if cmx_root is None:
        return None
    ts_kst = ts_utc.astimezone(KST)
    kstem = ts_kst.strftime("%Y%m%d%H%M")
    ustem = ts_utc.strftime("%Y%m%d%H%M")
    candidates = (
        cmx_root / f"{ts_kst:%Y}" / f"{ts_kst:%m}" / f"RDR_CMX_{kstem}.bin.gz",
        cmx_root / f"{ts_kst:%Y}" / f"{ts_kst:%m}" / f"RDR_CMX_{kstem}.bin",
        cmx_root / f"RDR_CMX_{kstem}.bin.gz",
        cmx_root / f"RDR_CMX_{kstem}.bin",
        cmx_root / f"{ts_utc:%Y%m%d}" / f"{ustem}.bin.gz",
        cmx_root / f"{ustem}.bin.gz",
        cmx_root / f"{ustem}.bin",
    )
    for p in candidates:
        if p.is_file():
            return p
    return None


def _find_sat_file(sat_root: Path | None, ch: str, ts_utc: datetime) -> Path | None:
    if sat_root is None:
        return None
    ustem = ts_utc.strftime("%Y%m%d%H%M")
    candidates = (
        sat_root / ch / f"{ts_utc:%Y}" / f"{ts_utc:%m}" / f"GK2A_{ch}_KO_{ustem}.nc",
        sat_root / "nc" / ch / f"{ustem}.nc",
        sat_root / ch / f"{ustem}.nc",
    )
    for p in candidates:
        if p.is_file():
            return p
    return None


def _find_lightning_file(lightning_root: Path | None, kst_center: datetime) -> Path | None:
    if lightning_root is None:
        return None
    kstem = kst_center.strftime("%Y%m%d%H%M")
    for p in (
        lightning_root / f"{kstem}.json",
        lightning_root / f"{kst_center:%Y}" / f"{kst_center:%m}" / f"{kstem}.json",
    ):
        if p.is_file():
            return p
    return None


def classify_episode_regime(
    frames: Sequence[HsrFrameSummary],
    start_utc: datetime,
    thresholds: RegimeThresholds = RegimeThresholds(),
) -> str:
    """Classify a 4-hour episode into one of the 4 meteorological regimes."""
    if not frames:
        return "dry_hard_negative"

    max_area_15 = max(f.area_15dbz_frac for f in frames)
    max_area_20 = max(f.area_20dbz_frac for f in frames)
    max_area_35 = max(f.area_35dbz_frac for f in frames)
    max_area_40 = max(f.area_40dbz_frac for f in frames)
    max_dbz = max(f.max_dbz for f in frames)
    max_p99 = max(f.p99_dbz for f in frames)

    # 1. Dry / Non-meteorological hard negative
    if (
        max_area_20 < thresholds.dry_max_area_20dbz_frac
        and max_dbz < thresholds.dry_max_dbz
        and max_p99 < thresholds.dry_max_p99_dbz
    ):
        return "dry_hard_negative"

    if (
        max_area_20 < thresholds.dry_max_area_20dbz_frac
        and max_area_15 < 0.005
        and max_p99 < thresholds.dry_max_p99_dbz
    ):
        return "dry_hard_negative"

    # 2. Winter Snow / Lake-Effect / Yeongdong (cold season precipitation)
    month_kst = start_utc.astimezone(KST).month
    if month_kst in thresholds.winter_months and (
        max_area_15 >= thresholds.winter_min_echo_frac
        or (max_dbz >= thresholds.winter_min_max_dbz and max_p99 >= thresholds.winter_min_max_dbz)
    ):
        # Unless extreme summer-like severe convection (> 50 dBZ) in transition months
        if month_kst in (12, 1, 2, 3) or max_p99 < thresholds.convective_min_max_dbz:
            return "winter_snow_yeongdong"

    # 3. Convective (guard against single-pixel radar clutter spikes via area or p99)
    core_ratio = max_area_35 / max(max_area_20, 1e-6)
    if (
        max_area_35 >= thresholds.convective_min_area_35dbz_frac
        or max_area_40 >= thresholds.convective_min_area_40dbz_frac
        or (max_dbz >= thresholds.convective_min_max_dbz and max_p99 >= thresholds.convective_ratio_min_dbz)
        or (
            core_ratio >= thresholds.convective_core_ratio
            and max_dbz >= thresholds.convective_ratio_min_dbz
            and max_area_35 >= 0.0002
        )
    ):
        return "convective"

    # 4. Frontal / Stratiform vs residual dry clutter
    if max_area_20 >= thresholds.frontal_min_area_20dbz_frac or max_area_15 >= thresholds.frontal_min_area_20dbz_frac:
        return "frontal_stratiform"

    return "dry_hard_negative"


def compute_regime_quotas(
    total_count: int,
    weights: dict[str, float] | None = None,
) -> dict[str, int]:
    """Compute exact integer stratum quotas summing to `total_count` via largest-remainder."""
    if total_count < 0:
        raise ValueError(f"total_count must be >= 0, got {total_count}")
    w = weights or REGIME_WEIGHTS
    weight_sum = sum(w[r] for r in REGIME_ORDER)
    if weight_sum <= 0:
        raise ValueError("Regime weights must sum to > 0.")

    raw_targets = {r: (w[r] / weight_sum) * total_count for r in REGIME_ORDER}
    quotas = {r: int(math.floor(raw_targets[r])) for r in REGIME_ORDER}
    remainder = total_count - sum(quotas.values())
    if remainder > 0:
        by_frac = sorted(
            REGIME_ORDER,
            key=lambda r: (raw_targets[r] - quotas[r], w[r]),
            reverse=True,
        )
        for r in by_frac[:remainder]:
            quotas[r] += 1
    return quotas


def _build_missing_inventory(
    cfg: ScanConfig,
    frame_times_utc: Sequence[datetime],
    hsr_index: dict[datetime, Path],
    inv_cache: "_NasInventoryCache | None" = None,
) -> tuple[dict[str, list[Any]], float, float]:
    missing_hsr: list[str] = []
    missing_cmx: list[str] = []
    missing_gk2a: list[dict[str, str]] = []

    cmx_found = 0
    gk2a_nas_found = 0
    gk2a_nas_total = len(frame_times_utc) * len(NAS_GK2A_CHANNELS)

    for ts in frame_times_utc:
        ts_iso = ts.isoformat().replace("+00:00", "Z")
        if ts not in hsr_index:
            missing_hsr.append(ts_iso)
        has_cmx = (
            inv_cache.has_cmx(ts)
            if inv_cache is not None
            else (_find_cmx_file(cfg.cmx_root, ts) is not None)
        )
        if has_cmx:
            cmx_found += 1
        else:
            missing_cmx.append(ts_iso)

        for ch in GK2A_FOR_GOES:
            in_nas = (
                inv_cache.has_sat(ch, ts)
                if inv_cache is not None
                else (_find_sat_file(cfg.sat_root, ch, ts) is not None)
            )
            if ch in NAS_GK2A_CHANNELS and in_nas:
                gk2a_nas_found += 1
            if not in_nas:
                missing_gk2a.append({"channel": ch, "timestamp_utc": ts_iso})

    # Lightning windows: 1-hour windows (dtm=30) covering [start - 10m, end]
    missing_lightning: list[str] = []
    if frame_times_utc:
        win_start = frame_times_utc[0] - timedelta(minutes=10)
        win_end = frame_times_utc[-1]
        cursor = win_start + timedelta(minutes=30)
        while cursor <= win_end + timedelta(minutes=30):
            kst_center = cursor.astimezone(KST)
            has_lgt = (
                inv_cache.has_lightning(kst_center)
                if inv_cache is not None
                else (_find_lightning_file(cfg.lightning_root, kst_center) is not None)
            )
            if not has_lgt:
                missing_lightning.append(cursor.isoformat().replace("+00:00", "Z"))
            cursor += timedelta(minutes=60)

    n = max(1, len(frame_times_utc))
    cmx_comp = cmx_found / float(n)
    gk2a_comp = gk2a_nas_found / float(max(1, gk2a_nas_total))
    inventory = {
        "hsr": missing_hsr,
        "cmx": missing_cmx,
        "gk2a": missing_gk2a,
        "lightning": missing_lightning,
    }
    return inventory, cmx_comp, gk2a_comp


class _NasInventoryCache:
    """Thread-safe month-directory scandir cache for fast CMX/GK2A/Lightning checks."""

    def __init__(self, cfg: ScanConfig) -> None:
        self.cfg = cfg
        self._cmx_dirs: dict[tuple[str, str], set[str]] = {}
        self._sat_dirs: dict[tuple[str, str, str], set[str]] = {}
        self._lgt_dirs: dict[tuple[str, str], set[str]] = {}

    @staticmethod
    def _scan_dir_names(d: Path) -> set[str]:
        if not d.is_dir():
            return set()
        try:
            with os.scandir(d) as it:
                return {e.name for e in it if e.is_file(follow_symlinks=False)}
        except OSError:
            return set()

    def preload(self, all_times_utc: Sequence[datetime]) -> None:
        cmx_ym: set[tuple[str, str]] = set()
        sat_keys: set[tuple[str, str, str]] = set()
        lgt_ym: set[tuple[str, str]] = set()
        for ts in all_times_utc:
            ts_kst = ts.astimezone(KST)
            cmx_ym.add((f"{ts_kst:%Y}", f"{ts_kst:%m}"))
            lgt_ym.add((f"{ts_kst:%Y}", f"{ts_kst:%m}"))
            for ch in NAS_GK2A_CHANNELS:
                sat_keys.add((ch, f"{ts:%Y}", f"{ts:%m}"))

        jobs: list[tuple[str, tuple[str, ...], Path]] = []
        if self.cfg.cmx_root is not None:
            for y, m in sorted(cmx_ym):
                if (y, m) not in self._cmx_dirs:
                    jobs.append(("cmx", (y, m), self.cfg.cmx_root / y / m))
        if self.cfg.sat_root is not None:
            for ch, y, m in sorted(sat_keys):
                if (ch, y, m) not in self._sat_dirs:
                    jobs.append(("sat", (ch, y, m), self.cfg.sat_root / ch / y / m))
        if self.cfg.lightning_root is not None:
            for y, m in sorted(lgt_ym):
                if (y, m) not in self._lgt_dirs:
                    jobs.append(("lgt", (y, m), self.cfg.lightning_root / y / m))

        if not jobs:
            return
        with ThreadPoolExecutor(max_workers=min(16, len(jobs))) as ex:
            results = list(ex.map(lambda j: self._scan_dir_names(j[2]), jobs))
        for (kind, key, _), names in zip(jobs, results):
            if kind == "cmx":
                self._cmx_dirs[(key[0], key[1])] = names
            elif kind == "sat":
                self._sat_dirs[(key[0], key[1], key[2])] = names
            else:
                self._lgt_dirs[(key[0], key[1])] = names

    def has_cmx(self, ts_utc: datetime) -> bool:
        if self.cfg.cmx_root is None:
            return False
        ts_kst = ts_utc.astimezone(KST)
        key = (f"{ts_kst:%Y}", f"{ts_kst:%m}")
        if key not in self._cmx_dirs:
            self._cmx_dirs[key] = self._scan_dir_names(self.cfg.cmx_root / key[0] / key[1])
        names = self._cmx_dirs[key]
        kstem = ts_kst.strftime("%Y%m%d%H%M")
        if f"RDR_CMX_{kstem}.bin.gz" in names or f"RDR_CMX_{kstem}.bin" in names:
            return True
        if names:
            return False
        return _find_cmx_file(self.cfg.cmx_root, ts_utc) is not None

    def has_sat(self, ch: str, ts_utc: datetime) -> bool:
        if self.cfg.sat_root is None:
            return False
        if ch not in NAS_GK2A_CHANNELS:
            # 4 API channels (VI004, VI008, WV069, WV073) are not on NAS sat_nc
            ch_dir = self.cfg.sat_root / ch
            if not ch_dir.is_dir():
                return False
        key = (ch, f"{ts_utc:%Y}", f"{ts_utc:%m}")
        if key not in self._sat_dirs:
            self._sat_dirs[key] = self._scan_dir_names(self.cfg.sat_root / ch / key[1] / key[2])
        names = self._sat_dirs[key]
        ustem = ts_utc.strftime("%Y%m%d%H%M")
        if f"GK2A_{ch}_KO_{ustem}.nc" in names:
            return True
        if names:
            return False
        return _find_sat_file(self.cfg.sat_root, ch, ts_utc) is not None

    def has_lightning(self, kst_center: datetime) -> bool:
        if self.cfg.lightning_root is None:
            return False
        key = (f"{kst_center:%Y}", f"{kst_center:%m}")
        if key not in self._lgt_dirs:
            self._lgt_dirs[key] = self._scan_dir_names(self.cfg.lightning_root / key[0] / key[1])
        names = self._lgt_dirs[key]
        if f"{kst_center:%Y%m%d%H%M}.json" in names:
            return True
        if names:
            return False
        return _find_lightning_file(self.cfg.lightning_root, kst_center) is not None


def scan_candidate_episodes(cfg: ScanConfig) -> dict[str, Any]:
    """Scan HSR radar archive and build all valid, non-leaking 4-hour candidate episodes."""
    hsr_index = discover_hsr_files(cfg.hsr_root, allowed_years=cfg.allowed_years)
    sorted_times = sorted(hsr_index.keys())

    expected_frames = (cfg.episode_hours * 60) // cfg.cadence_min
    if expected_frames <= 0:
        raise ValueError("episode_hours * 60 must be >= cadence_min.")

    frame_summaries: dict[datetime, HsrFrameSummary] = {}
    corrupt_files: list[dict[str, str]] = []
    for ts in sorted_times:
        path = hsr_index[ts]
        try:
            frame_summaries[ts] = summarize_hsr_frame(path, ts)
        except Exception as exc:
            corrupt_files.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})

    valid_times = sorted(frame_summaries.keys())
    valid_set = set(valid_times)

    candidates: list[CandidateEpisode] = []
    rejection_counts: dict[str, int] = defaultdict(int)
    seen_starts: set[datetime] = set()

    # Consider timestamps aligned to anchor_step_min, plus any start timestamp where an aligned
    # start is not available (so synthetic fixtures starting at arbitrary minutes are captured).
    step = timedelta(minutes=cfg.cadence_min)
    for start_utc in valid_times:
        if cfg.anchor_step_min > 0 and (start_utc.minute % cfg.anchor_step_min) != 0:
            # Still allow if no aligned timestamp exists within +-anchor_step_min before it
            prev_aligned = start_utc.replace(
                minute=(start_utc.minute // cfg.anchor_step_min) * cfg.anchor_step_min,
                second=0,
                microsecond=0,
            )
            if prev_aligned in valid_set:
                continue
        if start_utc in seen_starts:
            continue
        seen_starts.add(start_utc)

        frame_times = [start_utc + i * step for i in range(expected_frames)]
        end_utc = frame_times[-1]

        try:
            split = assign_episode_split(
                start_utc,
                end_utc,
                allow_hourly_sat_years=cfg.allow_hourly_sat_years,
            )
        except ValueError as exc:
            msg = str(exc)
            if "2023-05..2024-12" in msg:
                rejection_counts["hourly_sat_gap"] += 1
            else:
                rejection_counts["split_boundary_or_out_of_window"] += 1
            continue

        present_summaries = [frame_summaries[t] for t in frame_times if t in frame_summaries]
        hsr_comp = len(present_summaries) / float(expected_frames)
        if hsr_comp < cfg.min_hsr_completeness:
            rejection_counts["low_hsr_completeness"] += 1
            continue

        regime = classify_episode_regime(present_summaries, start_utc, cfg.thresholds)
        inventory, cmx_comp, gk2a_comp = _build_missing_inventory(cfg, frame_times, hsr_index)

        max_dbz = max(f.max_dbz for f in present_summaries)
        mean_echo = float(np.mean([f.echo_frac for f in present_summaries]))
        max_20 = max(f.area_20dbz_frac for f in present_summaries)
        max_30 = max(f.area_30dbz_frac for f in present_summaries)
        max_40 = max(f.area_40dbz_frac for f in present_summaries)
        signal_score = max_20 + 2.0 * max_30 + 4.0 * max_40

        ep_id = f"ep_{start_utc:%Y%m%d%H%M}_{split}"
        candidates.append(
            CandidateEpisode(
                episode_id=ep_id,
                split=split,
                regime=regime,
                start_utc=start_utc.isoformat().replace("+00:00", "Z"),
                end_utc=end_utc.isoformat().replace("+00:00", "Z"),
                timestamps_utc=tuple(t.isoformat().replace("+00:00", "Z") for t in frame_times),
                hsr_completeness=round(hsr_comp, 4),
                cmx_nas_completeness=round(cmx_comp, 4),
                gk2a_nas_completeness=round(gk2a_comp, 4),
                radar_stats={
                    "max_dbz": round(max_dbz, 3),
                    "mean_echo_frac": round(mean_echo, 6),
                    "max_area_20dbz_frac": round(max_20, 6),
                    "max_area_30dbz_frac": round(max_30, 6),
                    "max_area_40dbz_frac": round(max_40, 6),
                },
                missing_inventory=inventory,
                signal_score=round(signal_score, 6),
            )
        )

    return {
        "hsr_files_discovered": len(hsr_index),
        "hsr_files_valid": len(frame_summaries),
        "corrupt_files": corrupt_files,
        "rejection_counts": dict(rejection_counts),
        "candidates": candidates,
    }


def candidate_from_dict(raw: Mapping[str, Any]) -> CandidateEpisode:
    """Reconstruct a ``CandidateEpisode`` from a manifest or cache JSON dict."""
    return CandidateEpisode(
        episode_id=str(raw["episode_id"]),
        split=str(raw["split"]),
        regime=str(raw["regime"]),
        start_utc=str(raw["start_utc"]),
        end_utc=str(raw["end_utc"]),
        timestamps_utc=tuple(str(t) for t in raw["timestamps_utc"]),
        hsr_completeness=float(raw["hsr_completeness"]),
        cmx_nas_completeness=float(raw["cmx_nas_completeness"]),
        gk2a_nas_completeness=float(raw["gk2a_nas_completeness"]),
        radar_stats={str(k): float(v) for k, v in dict(raw["radar_stats"]).items()},
        missing_inventory=dict(raw["missing_inventory"]),
        signal_score=float(raw["signal_score"]),
    )


def _sample_indices(expected_frames: int, stride: int) -> list[int]:
    if stride <= 1:
        return list(range(expected_frames))
    idxs = list(range(0, expected_frames, stride))
    if (expected_frames - 1) not in idxs:
        idxs.append(expected_frames - 1)
    return idxs


def _collect_lazy_windows(
    cfg: ScanConfig,
    hsr_index: dict[datetime, Path],
) -> tuple[list[tuple[datetime, datetime, str, list[datetime], float]], dict[str, int]]:
    sorted_times = sorted(hsr_index.keys())
    time_set = set(sorted_times)
    expected_frames = (cfg.episode_hours * 60) // cfg.cadence_min
    if expected_frames <= 0:
        raise ValueError("episode_hours * 60 must be >= cadence_min.")

    step = timedelta(minutes=cfg.cadence_min)
    rejection_counts: dict[str, int] = defaultdict(int)
    seen_starts: set[datetime] = set()
    windows: list[tuple[datetime, datetime, str, list[datetime], float]] = []

    for start_utc in sorted_times:
        if cfg.anchor_step_min > 0 and (start_utc.minute % cfg.anchor_step_min) != 0:
            prev_aligned = start_utc.replace(
                minute=(start_utc.minute // cfg.anchor_step_min) * cfg.anchor_step_min,
                second=0,
                microsecond=0,
            )
            if prev_aligned in time_set:
                continue
        if start_utc in seen_starts:
            continue
        seen_starts.add(start_utc)

        frame_times = [start_utc + i * step for i in range(expected_frames)]
        end_utc = frame_times[-1]
        try:
            split = assign_episode_split(
                start_utc,
                end_utc,
                allow_hourly_sat_years=cfg.allow_hourly_sat_years,
            )
        except ValueError as exc:
            msg = str(exc)
            if "2023-05..2024-12" in msg:
                rejection_counts["hourly_sat_gap"] += 1
            else:
                rejection_counts["split_boundary_or_out_of_window"] += 1
            continue

        present_cnt = sum(1 for t in frame_times if t in hsr_index)
        hsr_comp = present_cnt / float(expected_frames)
        if hsr_comp < cfg.min_hsr_completeness:
            rejection_counts["low_hsr_completeness"] += 1
            continue
        windows.append((start_utc, end_utc, split, frame_times, hsr_comp))

    return windows, dict(rejection_counts)


def scan_candidate_episodes_lazy(
    cfg: ScanConfig,
    *,
    target_count: int = 150,
    seed: int = 42,
    hsr_frame_stride: int = 6,
    max_candidates: int = 1800,
    seed_episodes: Sequence[CandidateEpisode] | None = None,
    min_per_split: Mapping[str, int] | None = None,
    candidates_cache_path: Path | None = None,
) -> dict[str, Any]:
    """Fast CIFS-friendly lazy NAS scan evaluating strided HSR frames on a balanced pool."""
    hsr_index = discover_hsr_files(cfg.hsr_root, allowed_years=cfg.allowed_years)
    valid_windows, rejection_counts = _collect_lazy_windows(cfg, hsr_index)
    expected_frames = (cfg.episode_hours * 60) // cfg.cadence_min
    sample_idx = _sample_indices(expected_frames, max(1, int(hsr_frame_stride)))

    cached_by_id: dict[str, CandidateEpisode] = {}
    if candidates_cache_path is not None and candidates_cache_path.is_file():
        raw_cache = json.loads(candidates_cache_path.read_text(encoding="utf-8"))
        for item in raw_cache.get("candidates", []):
            ep = candidate_from_dict(item)
            cached_by_id[ep.episode_id] = ep
    for ep in seed_episodes or ():
        cached_by_id[ep.episode_id] = ep

    rng = random.Random(seed)
    buckets: dict[str, list[tuple[datetime, datetime, str, list[datetime], float]]] = {
        "val": [],
        "test": [],
        "train_winter": [],
        "train_warm": [],
    }
    for win in valid_windows:
        start_utc, _, split, _, _ = win
        if split in ("val", "test"):
            buckets[split].append(win)
        elif start_utc.astimezone(KST).month in cfg.thresholds.winter_months:
            buckets["train_winter"].append(win)
        else:
            buckets["train_warm"].append(win)

    for b in buckets.values():
        rng.shuffle(b)

    # Pick non-overlapping candidate windows across buckets in balanced rounds
    chosen_pool: list[tuple[datetime, datetime, str, list[datetime], float]] = []
    occupied: list[tuple[datetime, datetime]] = []
    for ep in list(seed_episodes or ()) + list(cached_by_id.values()):
        occupied.append(
            (
                datetime.fromisoformat(ep.start_utc.replace("Z", "+00:00")),
                datetime.fromisoformat(ep.end_utc.replace("Z", "+00:00")),
            )
        )
    min_gap = timedelta(minutes=cfg.cadence_min)

    def _can_pick(s: datetime, e: datetime) -> bool:
        return not any(not (e + min_gap <= os_ or oe + min_gap <= s) for os_, oe in occupied)

    # Target bucket shares proportional to needed val/test + winter/warm regimes
    val_cap = max(int((min_per_split or {}).get("val", 15)) * 3, min(len(buckets["val"]), max_candidates // 6))
    test_cap = max(int((min_per_split or {}).get("test", 15)) * 3, min(len(buckets["test"]), max_candidates // 6))
    rem = max(0, max_candidates - val_cap - test_cap)
    winter_cap = int(rem * 0.34)
    warm_cap = rem - winter_cap
    bucket_caps = {
        "val": val_cap,
        "test": test_cap,
        "train_winter": winter_cap,
        "train_warm": warm_cap,
    }
    bucket_picked: dict[str, list[tuple[datetime, datetime, str, list[datetime], float]]] = {
        k: [] for k in bucket_caps
    }
    for b_name in ("val", "test", "train_winter", "train_warm"):
        for win in buckets[b_name]:
            if len(bucket_picked[b_name]) >= bucket_caps[b_name]:
                break
            s, e, _, _, _ = win
            if _can_pick(s, e):
                occupied.append((s, e))
                bucket_picked[b_name].append(win)

    # Interleave buckets proportionally so every evaluation batch covers all splits/seasons
    round_weights = {"val": 1, "test": 1, "train_winter": 3, "train_warm": 4}
    b_cursors = {k: 0 for k in bucket_caps}
    while any(b_cursors[k] < len(bucket_picked[k]) for k in bucket_caps):
        for b_name in ("val", "test", "train_winter", "train_warm"):
            for _ in range(round_weights[b_name]):
                idx = b_cursors[b_name]
                if idx >= len(bucket_picked[b_name]):
                    break
                chosen_pool.append(bucket_picked[b_name][idx])
                b_cursors[b_name] = idx + 1

    # Top up up to max_candidates from remaining non-overlapping windows if any bucket fell short
    if len(chosen_pool) < max_candidates:
        leftover = [w for b_name in ("train_warm", "train_winter", "val", "test") for w in buckets[b_name]]
        for win in leftover:
            if len(chosen_pool) >= max_candidates:
                break
            s, e, _, _, _ = win
            if _can_pick(s, e):
                occupied.append((s, e))
                chosen_pool.append(win)

    # Filter windows not already in cache, evaluate sampled HSR frames in batches until quotas covered
    quotas = compute_regime_quotas(target_count)
    need_per_regime = {r: int(math.ceil(quotas[r] * 1.15)) + 5 for r in REGIME_ORDER}
    need_val = int((min_per_split or {}).get("val", 0))
    need_test = int((min_per_split or {}).get("test", 0))

    candidates_map: dict[str, CandidateEpisode] = dict(cached_by_id)
    corrupt_files: list[dict[str, str]] = []
    frame_cache: dict[datetime, HsrFrameSummary] = {}

    def _enough_candidates() -> bool:
        reg_counts = {r: 0 for r in REGIME_ORDER}
        sp_counts = defaultdict(int)
        for c in candidates_map.values():
            reg_counts[c.regime] += 1
            sp_counts[c.split] += 1
        return (
            all(reg_counts[r] >= need_per_regime[r] for r in REGIME_ORDER)
            and sp_counts["val"] >= need_val
            and sp_counts["test"] >= need_test
        )

    pending_wins = [
        w for w in chosen_pool if f"ep_{w[0]:%Y%m%d%H%M}_{w[2]}" not in candidates_map
    ]
    batch_size = 240
    min_sampled_ok = max(1, int(math.ceil(len(sample_idx) * cfg.min_hsr_completeness)))
    for start_i in range(0, len(pending_wins), batch_size):
        if _enough_candidates():
            break
        batch_wins = pending_wins[start_i : start_i + batch_size]
        needed_ts: list[datetime] = []
        seen_ts: set[datetime] = set()
        for _, _, _, ftimes, _ in batch_wins:
            for idx in sample_idx:
                ts = ftimes[idx]
                if ts in hsr_index and ts not in frame_cache and ts not in seen_ts:
                    seen_ts.add(ts)
                    needed_ts.append(ts)

        def _read_one(ts: datetime) -> tuple[datetime, HsrFrameSummary | None, str | None]:
            p = hsr_index[ts]
            try:
                return ts, summarize_hsr_frame(p, ts), None
            except Exception as exc:
                return ts, None, f"{p}: {type(exc).__name__}: {exc}"

        if needed_ts:
            with ThreadPoolExecutor(max_workers=12) as ex:
                for ts, summ, err in ex.map(_read_one, needed_ts):
                    if summ is not None:
                        frame_cache[ts] = summ
                    elif err is not None:
                        corrupt_files.append({"path": err.split(": ", 1)[0], "error": err})

        for start_utc, end_utc, split, frame_times, hsr_comp in batch_wins:
            sampled_summaries = [
                frame_cache[frame_times[idx]]
                for idx in sample_idx
                if frame_times[idx] in frame_cache
            ]
            if len(sampled_summaries) < min_sampled_ok:
                continue
            regime = classify_episode_regime(sampled_summaries, start_utc, cfg.thresholds)
            max_dbz = max(f.max_dbz for f in sampled_summaries)
            mean_echo = float(np.mean([f.echo_frac for f in sampled_summaries]))
            max_20 = max(f.area_20dbz_frac for f in sampled_summaries)
            max_30 = max(f.area_30dbz_frac for f in sampled_summaries)
            max_40 = max(f.area_40dbz_frac for f in sampled_summaries)
            signal_score = max_20 + 2.0 * max_30 + 4.0 * max_40
            ep_id = f"ep_{start_utc:%Y%m%d%H%M}_{split}"
            candidates_map[ep_id] = CandidateEpisode(
                episode_id=ep_id,
                split=split,
                regime=regime,
                start_utc=start_utc.isoformat().replace("+00:00", "Z"),
                end_utc=end_utc.isoformat().replace("+00:00", "Z"),
                timestamps_utc=tuple(t.isoformat().replace("+00:00", "Z") for t in frame_times),
                hsr_completeness=round(hsr_comp, 4),
                cmx_nas_completeness=0.0,
                gk2a_nas_completeness=0.0,
                radar_stats={
                    "max_dbz": round(max_dbz, 3),
                    "mean_echo_frac": round(mean_echo, 6),
                    "max_area_20dbz_frac": round(max_20, 6),
                    "max_area_30dbz_frac": round(max_30, 6),
                    "max_area_40dbz_frac": round(max_40, 6),
                },
                missing_inventory={"hsr": [], "cmx": [], "gk2a": [], "lightning": []},
                signal_score=round(signal_score, 6),
            )

    all_candidates = sorted(candidates_map.values(), key=lambda c: (c.start_utc, c.episode_id))
    if candidates_cache_path is not None:
        candidates_cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_c = candidates_cache_path.with_suffix(candidates_cache_path.suffix + ".tmp")
        tmp_c.write_text(
            json.dumps(
                {
                    "hsr_files_discovered": len(hsr_index),
                    "completeness_valid_windows": len(valid_windows),
                    "rejection_counts": rejection_counts,
                    "candidates": [asdict(c) for c in all_candidates],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        tmp_c.replace(candidates_cache_path)

    return {
        "hsr_files_discovered": len(hsr_index),
        "hsr_files_valid": len(frame_cache),
        "corrupt_files": corrupt_files,
        "rejection_counts": rejection_counts,
        "candidates": all_candidates,
        "hsr_index": hsr_index,
        "completeness_valid_windows": len(valid_windows),
    }


def populate_selected_inventories(
    cfg: ScanConfig,
    selected: Sequence[CandidateEpisode],
    hsr_index: dict[datetime, Path] | None = None,
) -> list[CandidateEpisode]:
    """Populate exact CMX/GK2A/Lightning missing_inventory for selected episodes via month cache."""
    if not selected:
        return []
    resolved_hsr = (
        hsr_index
        if hsr_index is not None
        else discover_hsr_files(cfg.hsr_root, allowed_years=cfg.allowed_years)
    )
    all_ts: list[datetime] = []
    parsed_frames: list[list[datetime]] = []
    for ep in selected:
        fts = [
            datetime.fromisoformat(t.replace("Z", "+00:00")).astimezone(timezone.utc)
            for t in ep.timestamps_utc
        ]
        parsed_frames.append(fts)
        all_ts.extend(fts)

    inv_cache = _NasInventoryCache(cfg)
    inv_cache.preload(all_ts)

    enriched: list[CandidateEpisode] = []
    for ep, fts in zip(selected, parsed_frames):
        inv, cmx_comp, gk2a_comp = _build_missing_inventory(
            cfg, fts, resolved_hsr, inv_cache=inv_cache
        )
        enriched.append(
            CandidateEpisode(
                episode_id=ep.episode_id,
                split=ep.split,
                regime=ep.regime,
                start_utc=ep.start_utc,
                end_utc=ep.end_utc,
                timestamps_utc=ep.timestamps_utc,
                hsr_completeness=ep.hsr_completeness,
                cmx_nas_completeness=round(cmx_comp, 4),
                gk2a_nas_completeness=round(gk2a_comp, 4),
                radar_stats=ep.radar_stats,
                missing_inventory=inv,
                signal_score=ep.signal_score,
            )
        )
    return enriched


def _overlaps(a: CandidateEpisode, b: CandidateEpisode, min_gap_min: int = 10) -> bool:
    a_start = datetime.fromisoformat(a.start_utc.replace("Z", "+00:00"))
    a_end = datetime.fromisoformat(a.end_utc.replace("Z", "+00:00"))
    b_start = datetime.fromisoformat(b.start_utc.replace("Z", "+00:00"))
    b_end = datetime.fromisoformat(b.end_utc.replace("Z", "+00:00"))
    gap = timedelta(minutes=min_gap_min)
    return not (a_end + gap <= b_start or b_end + gap <= a_start)


def stratified_sample_episodes(
    candidates: Sequence[CandidateEpisode],
    target_count: int,
    *,
    seed: int = 42,
    weights: dict[str, float] | None = None,
    allow_shortfall_rebalance: bool = True,
    require_non_overlapping: bool = True,
    cadence_min: int = 10,
    seed_episodes: Sequence[CandidateEpisode] | None = None,
    min_per_split: Mapping[str, int] | None = None,
) -> tuple[list[CandidateEpisode], dict[str, Any]]:
    """Sample `target_count` non-overlapping episodes across the 4 regimes (45/25/20/10%)."""
    if target_count < 0:
        raise ValueError(f"target_count must be >= 0, got {target_count}")
    if target_count == 0 or (not candidates and not seed_episodes):
        return [], {
            "target_count": target_count,
            "selected_count": 0,
            "quotas": compute_regime_quotas(target_count, weights),
            "selected_by_regime": {r: 0 for r in REGIME_ORDER},
            "selected_by_split": {},
            "shortfall_by_regime": compute_regime_quotas(target_count, weights),
        }

    rng = random.Random(seed)
    w = weights or REGIME_WEIGHTS
    quotas = compute_regime_quotas(target_count, w)

    by_regime: dict[str, list[CandidateEpisode]] = {r: [] for r in REGIME_ORDER}
    for cand in sorted(candidates, key=lambda c: (c.start_utc, c.episode_id)):
        by_regime[cand.regime].append(cand)

    for r in REGIME_ORDER:
        rng.shuffle(by_regime[r])

    selected: list[CandidateEpisode] = []
    selected_by_regime: dict[str, int] = {r: 0 for r in REGIME_ORDER}
    split_counts: dict[str, int] = defaultdict(int)
    used_ids: set[str] = set()

    def can_add(cand: CandidateEpisode) -> bool:
        if not require_non_overlapping:
            return True
        return not any(_overlaps(cand, existing, min_gap_min=cadence_min) for existing in selected)

    # Pre-seed prior tier episodes first (e.g., Tier S subset inside Tier M)
    if seed_episodes:
        for cand in sorted(seed_episodes, key=lambda c: (c.start_utc, c.episode_id)):
            if len(selected) >= target_count:
                break
            if cand.episode_id in used_ids:
                continue
            if can_add(cand):
                selected.append(cand)
                used_ids.add(cand.episode_id)
                selected_by_regime[cand.regime] += 1
                split_counts[cand.split] += 1

    # First pass: fulfill each stratum quota (starting with rarer regimes first so dry/winter aren't crowded out)
    pick_order = ("dry_hard_negative", "winter_snow_yeongdong", "frontal_stratiform", "convective")
    non_winter_order = ("dry_hard_negative", "frontal_stratiform", "convective")
    for r in pick_order:
        need = quotas[r]
        if selected_by_regime[r] >= need:
            continue

        if min_per_split and r in non_winter_order:
            rem_nw = non_winter_order[non_winter_order.index(r) :]
            rem_w_sum = sum(w[rr] for rr in rem_nw) or 1.0
            for sp in sorted(min_per_split.keys()):
                target_sp = int(min_per_split[sp])
                deficit = max(0, target_sp - split_counts[sp])
                if deficit <= 0:
                    continue
                sp_cap = min(
                    need - selected_by_regime[r],
                    max(1, int(round(deficit * (w[r] / rem_w_sum)))) if r != "convective" else deficit,
                )
                picked_sp = 0
                for cand in by_regime[r]:
                    if picked_sp >= sp_cap or selected_by_regime[r] >= need:
                        break
                    if cand.split != sp or cand.episode_id in used_ids:
                        continue
                    if can_add(cand):
                        selected.append(cand)
                        used_ids.add(cand.episode_id)
                        selected_by_regime[r] += 1
                        split_counts[cand.split] += 1
                        picked_sp += 1

        for cand in by_regime[r]:
            if selected_by_regime[r] >= need:
                break
            if cand.episode_id in used_ids:
                continue
            if can_add(cand):
                selected.append(cand)
                used_ids.add(cand.episode_id)
                selected_by_regime[r] += 1
                split_counts[cand.split] += 1

    shortfall_by_regime = {
        r: max(0, quotas[r] - selected_by_regime[r]) for r in REGIME_ORDER
    }

    # Optional second pass: fill remaining target_count from non-empty strata if shortfall occurred
    if allow_shortfall_rebalance and len(selected) < target_count:
        remaining = [
            c
            for r in REGIME_ORDER
            for c in by_regime[r]
            if c.episode_id not in used_ids
        ]
        rng.shuffle(remaining)
        for cand in remaining:
            if len(selected) >= target_count:
                break
            if can_add(cand):
                selected.append(cand)
                used_ids.add(cand.episode_id)
                selected_by_regime[cand.regime] += 1
                split_counts[cand.split] += 1

    selected.sort(key=lambda c: (c.start_utc, c.episode_id))
    final_splits: dict[str, int] = defaultdict(int)
    for ep in selected:
        final_splits[ep.split] += 1

    summary = {
        "target_count": target_count,
        "selected_count": len(selected),
        "quotas": quotas,
        "selected_by_regime": selected_by_regime,
        "selected_by_split": dict(sorted(final_splits.items())),
        "shortfall_by_regime": shortfall_by_regime,
        "seeded_count": len(seed_episodes) if seed_episodes else 0,
    }
    return selected, summary


def build_manifest(
    cfg: ScanConfig,
    *,
    target_count: int = 150,
    seed: int = 42,
    allow_shortfall_rebalance: bool = True,
    seed_episodes: Sequence[CandidateEpisode] | None = None,
    min_per_split: Mapping[str, int] | None = None,
    lazy_nas: bool = False,
    hsr_frame_stride: int = 6,
    max_lazy_candidates: int = 1800,
    candidates_cache_path: Path | None = None,
) -> dict[str, Any]:
    """Run NAS HSR scan and return a deterministic JSON-serializable manifest."""
    if lazy_nas:
        scan_res = scan_candidate_episodes_lazy(
            cfg,
            target_count=target_count,
            seed=seed,
            hsr_frame_stride=hsr_frame_stride,
            max_candidates=max_lazy_candidates,
            seed_episodes=seed_episodes,
            min_per_split=min_per_split,
            candidates_cache_path=candidates_cache_path,
        )
    else:
        scan_res = scan_candidate_episodes(cfg)

    candidates: list[CandidateEpisode] = scan_res["candidates"]
    selected, sampling_summary = stratified_sample_episodes(
        candidates,
        target_count=target_count,
        seed=seed,
        allow_shortfall_rebalance=allow_shortfall_rebalance,
        cadence_min=cfg.cadence_min,
        seed_episodes=seed_episodes,
        min_per_split=min_per_split,
    )
    if lazy_nas:
        selected = populate_selected_inventories(
            cfg, selected, hsr_index=scan_res.get("hsr_index")
        )

    candidate_by_regime: dict[str, int] = {r: 0 for r in REGIME_ORDER}
    candidate_by_split: dict[str, int] = defaultdict(int)
    for c in candidates:
        candidate_by_regime[c.regime] += 1
        candidate_by_split[c.split] += 1

    scan_summary: dict[str, Any] = {
        "hsr_files_discovered": scan_res["hsr_files_discovered"],
        "hsr_files_valid": scan_res["hsr_files_valid"],
        "corrupt_file_count": len(scan_res["corrupt_files"]),
        "rejection_counts": scan_res["rejection_counts"],
        "candidate_count": len(candidates),
        "candidate_by_regime": candidate_by_regime,
        "candidate_by_split": dict(sorted(candidate_by_split.items())),
    }
    if "completeness_valid_windows" in scan_res:
        scan_summary["completeness_valid_windows"] = scan_res["completeness_valid_windows"]

    return {
        "schema_version": "stormscope_kr_manifest_v1",
        "scan_params": {
            "hsr_root": str(cfg.hsr_root),
            "episode_hours": cfg.episode_hours,
            "cadence_min": cfg.cadence_min,
            "min_hsr_completeness": cfg.min_hsr_completeness,
            "allowed_years": list(cfg.allowed_years),
            "allow_hourly_sat_years": cfg.allow_hourly_sat_years,
            "seed": seed,
            "target_count": target_count,
            "regime_weights": dict(REGIME_WEIGHTS),
            "lazy_nas": lazy_nas,
            "hsr_frame_stride": hsr_frame_stride if lazy_nas else 1,
        },
        "scan_summary": scan_summary,
        "sampling_summary": sampling_summary,
        "episodes": [asdict(ep) for ep in selected],
    }


def write_manifest_json(manifest: dict[str, Any], out_path: Path) -> Path:
    """Write deterministic manifest JSON atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return out_path


def write_manifest_jsonl(manifest: dict[str, Any], out_path: Path) -> Path:
    """Write deterministic manifest JSONL (one episode JSON per line) atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    lines = [json.dumps(ep, separators=(",", ":")) for ep in manifest.get("episodes", [])]
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    tmp.replace(out_path)
    return out_path
