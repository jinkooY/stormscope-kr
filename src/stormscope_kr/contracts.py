"""Canonical physical constants, API key guards, and anti-leakage split contracts."""

from __future__ import annotations

from datetime import datetime, timezone

# Projection shared with KMA radar composites and GK2A KO products.
LCC_PROJ: str = (
    "+proj=lcc +lat_1=30 +lat_2=60 +lat_0=38 +lon_0=126 +x_0=0 +y_0=0 "
    "+ellps=WGS84 +units=m +no_defs"
)

# Canonical channel names and ordering (matches StormScope 3km_10min_flash).
GOES_VARS: tuple[str, ...] = (
    "abi01c",
    "abi02c",
    "abi03c",
    "abi07c",
    "abi08c",
    "abi09c",
    "abi10c",
    "abi13c",
)
GK2A_FOR_GOES: tuple[str, ...] = (
    "VI004",
    "VI006",
    "VI008",
    "SW038",
    "WV063",
    "WV069",
    "WV073",
    "IR105",
)
MRMS_VARS: tuple[str, ...] = ("refc", "refc_base", "glm_density")

# Exact HF normalization constants (STORMSCOPE_GOES_MRMS_NOTES.md §3.1).
GOES_MEANS: dict[str, float] = {
    "abi01c": 0.08988,
    "abi02c": 0.06727,
    "abi03c": 0.08482,
    "abi07c": 283.19574,
    "abi08c": 236.43109,
    "abi09c": 245.13492,
    "abi10c": 253.13161,
    "abi13c": 277.25555,
}
GOES_STDS: dict[str, float] = {
    "abi01c": 0.13961,
    "abi02c": 0.12361,
    "abi03c": 0.14792,
    "abi07c": 18.26702,
    "abi08c": 7.90891,
    "abi09c": 9.81273,
    "abi10c": 11.65215,
    "abi13c": 20.39836,
}
MRMS_MEANS: dict[str, float] = {
    "refc": -8.00983,
    "refc_base": -8.50491,
}
MRMS_STDS: dict[str, float] = {
    "refc": 7.0792,
    "refc_base": 6.18721,
}

# KMA composite 500 m radar grid constants.
RADAR_DX_M: float = 500.0
RADAR_REF_NY: int = 2881
RADAR_REF_NX: int = 2305
RADAR_REF_CY: int = 1680
RADAR_REF_CX: int = 1120
RADAR_RAW_OUTSIDE: int = -30000
RADAR_RAW_NO_ECHO_MAX: int = -20000
NO_ECHO_DBZ: float = -10.0
HSR_HEADER_BYTES: int = 4
CMX_HEADER_BYTES: int = 1024

# Static invariant scaling constants reverse-engineered from HRRR.
TOPO_SLOPE: float = 1.0229736787981671e-4
TOPO_ICPT: float = 0.5814877835572065
PROX_SIGMA_KM: float = 198.0
PROX_NORM: float = 11.231892863420121

# Coordinate normalization profiles.
KR_COORD_NORM: dict[str, float] = {
    "central_lat": 36.0,
    "lat_scale": 15.0,
    "central_lon": 127.5,
    "lon_scale": 36.0,
}
US_COORD_NORM: dict[str, float] = {
    "central_lat": 38.5,
    "lat_scale": 15.0,
    "central_lon": 262.5,
    "lon_scale": 36.0,
}

# The 23 radar sites with volume data on the KMA API Hub.
KMA_RADAR_SITES_BASE: dict[str, tuple[float, float]] = {
    "BRI": (37.9673, 124.6275),
    "BSL": (35.6945, 128.5356),
    "GDK": (38.1180, 127.4330),
    "GNG": (37.8177, 128.8657),
    "GRS": (37.8580, 127.9595),
    "GSN": (33.2943, 126.1631),
    "JNI": (34.4725, 126.3240),
    "KAR": (34.5185, 127.3603),
    "KSN": (36.0127, 126.7838),
    "KWJ": (35.1247, 126.8010),
    "KWK": (37.4442, 126.9635),
    "MHS": (35.0346, 127.1829),
    "MYN": (36.1794, 128.9977),
    "PSN": (35.1189, 129.0000),
    "SAN": (36.7016, 126.4923),
    "SBS": (36.9280, 128.4414),
    "SCN": (35.0869, 128.0767),
    "SDS": (36.2209, 127.5389),
    "SSP": (33.3872, 126.8796),
    "TAG": (35.9007, 128.6691),
    "WNJ": (37.4316, 127.9697),
    "YBS": (37.5592, 127.2610),
    "YCN": (36.6272, 128.3509),
}

# Sites distributed by the KMA API Hub in UF format only, added to KMA_RADAR_SITES_BASE (26 sites).
MISSING_COMPOSITE_RADAR_CODES: tuple[str, ...] = (
    "DJK",
    "MIL",
    "SRI",
)

# Anti-leakage temporal split boundaries (UTC, inclusive).
_TRAIN_WINDOWS: tuple[tuple[datetime, datetime], ...] = (
    (
        datetime(2021, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2022, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
    ),
    (
        datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2025, 5, 31, 12, 0, tzinfo=timezone.utc),
    ),
)
_VAL_WINDOWS: tuple[tuple[datetime, datetime], ...] = (
    (
        datetime(2025, 6, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2025, 7, 15, 12, 0, tzinfo=timezone.utc),
    ),
)
_TEST_WINDOWS: tuple[tuple[datetime, datetime], ...] = (
    (
        datetime(2025, 7, 16, 0, 0, tzinfo=timezone.utc),
        datetime(2025, 8, 31, 23, 59, 59, tzinfo=timezone.utc),
    ),
    (
        datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
    ),
)
_HOURLY_SAT_GAP_WINDOWS: tuple[tuple[datetime, datetime], ...] = (
    (
        datetime(2023, 5, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2024, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
    ),
)
# Winter val/test (2026-12-02 review): the summer-only val/test let the Korean MRMS models
# erase every winter echo within +60 min unnoticed. NAS HSR has 10-min files for 2023-11..
# 2024-03 and 2024-11..12 but none after 2025-10, so the winter splits use those two seasons.
# NAS GK2A is hourly there; the KMA API backfill supplies 10-min GK2A, so these windows are
# exempt from the hourly-GK2A rejection. Neither overlaps train (2021-2022, 2025-01..05).
_WINTER_VAL_WINDOWS: tuple[tuple[datetime, datetime], ...] = (
    (
        datetime(2024, 11, 1, 0, 0, tzinfo=timezone.utc),
        # 12 h guard before train starts on 2025-01-01 00:00Z.
        datetime(2024, 12, 31, 12, 0, tzinfo=timezone.utc),
    ),
)
_WINTER_TEST_WINDOWS: tuple[tuple[datetime, datetime], ...] = (
    (
        datetime(2023, 11, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2024, 3, 31, 23, 59, 59, tzinfo=timezone.utc),
    ),
)

_EXTRA_HOURLY_TRAIN_WINDOW: tuple[datetime, datetime] = (
    datetime(2023, 1, 1, 0, 0, tzinfo=timezone.utc),
    datetime(2024, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _in_any_window(
    start: datetime, end: datetime, windows: tuple[tuple[datetime, datetime], ...]
) -> bool:
    return any(w_start <= start and end <= w_end for w_start, w_end in windows)


def validate_backfill_key_slot(slot: int | str, env_var_name: str = "") -> int:
    """Ensure KMA historical backfill only uses personal slots 1 or 2, never live KEY3."""
    normalized_env = env_var_name.strip().upper()
    if "KEY3" in normalized_env:
        raise PermissionError(
            "KMA_API_KEY3 is strictly reserved for live operational use."
        )
    if isinstance(slot, bool):
        raise ValueError(f"Invalid KMA API key slot: {slot!r}")
    try:
        slot_num = int(str(slot).strip())
    except ValueError as exc:
        raise ValueError(f"Invalid KMA API key slot: {slot!r}") from exc
    if slot_num == 3:
        raise PermissionError(
            "API key slot 3 (KMA_API_KEY3) is strictly reserved for live operational use."
        )
    if slot_num not in (1, 2):
        raise ValueError(f"Unsupported KMA API key slot {slot_num}; expected 1 or 2.")
    return slot_num


def assign_episode_split(
    start_utc: datetime,
    end_utc: datetime,
    allow_hourly_sat_years: bool = False,
) -> str:
    """Assign an episode [start_utc, end_utc] to 'train', 'val', or 'test' with 12h guard gaps."""
    start = _to_utc(start_utc)
    end = _to_utc(end_utc)
    if start > end:
        raise ValueError(f"Episode start_utc ({start}) must be <= end_utc ({end}).")

    # Winter eval seasons come first: they sit inside the hourly-GK2A years and must never
    # turn into train episodes, even with allow_hourly_sat_years=True.
    if _in_any_window(start, end, _WINTER_VAL_WINDOWS):
        return "val"
    if _in_any_window(start, end, _WINTER_TEST_WINDOWS):
        return "test"

    if not allow_hourly_sat_years and any(
        not (end < g_start or start > g_end)
        for g_start, g_end in _HOURLY_SAT_GAP_WINDOWS
    ):
        raise ValueError(
            f"Episode {start.isoformat()}..{end.isoformat()} overlaps 2023-05..2024-12 "
            "(hourly-only NAS GK2A data; pass allow_hourly_sat_years=True to override)."
        )

    if _in_any_window(start, end, _TRAIN_WINDOWS):
        return "train"
    if allow_hourly_sat_years and _in_any_window(
        start, end, (_EXTRA_HOURLY_TRAIN_WINDOW,)
    ):
        return "train"
    if _in_any_window(start, end, _VAL_WINDOWS):
        return "val"
    if _in_any_window(start, end, _TEST_WINDOWS):
        return "test"

    raise ValueError(
        f"Episode {start.isoformat()}..{end.isoformat()} falls outside valid splits or "
        "straddles a 12-hour split guard boundary."
    )
