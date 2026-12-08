"""Raw meteorological readers for KMA Radar (HSR/CMX), GK2A L1B KO NetCDF, and KMA Lightning."""

from __future__ import annotations

import gzip
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import netCDF4
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

from stormscope_kr.contracts import (
    CMX_HEADER_BYTES,
    GK2A_FOR_GOES,
    GOES_VARS,
    HSR_HEADER_BYTES,
    NO_ECHO_DBZ,
    RADAR_DX_M,
    RADAR_RAW_NO_ECHO_MAX,
    RADAR_RAW_OUTSIDE,
    RADAR_REF_CX,
    RADAR_REF_CY,
    RADAR_REF_NX,
    RADAR_REF_NY,
)
from stormscope_kr.grid import TargetGrid

KST = timezone(timedelta(hours=9))

# GK2A KO 2 km LCC 900x900 grid constants (row 0 = North).
KO_N: int = 900
KO_DX_M: float = 2000.0
KO_HALF_M: float = 899000.0

# Planck radiation constants for NMSC GK-2A AMI Calibration Table v3.1.
C1: float = 1.19104e-5
C2: float = 1.43878

# NMSC GK-2A AMI Calibration Table v3.1 (20191115, ir133_srf_shift).
GK2A_CAL_IR: dict[str, dict[str, float]] = {
    "SW038": {
        "nu": 2612.677374,
        "gain": -0.0010829651728272,
        "offset": 17.69998741,
        "c0": -0.4478439398,
        "c1": 1.0006556809,
        "c2": -6.338241e-8,
    },
    "WV063": {
        "nu": 1617.60924253134,
        "gain": -0.0108914673328399,
        "offset": 44.1777038574218,
        "c0": -1.76279494011147,
        "c1": 1.00414910562278,
        "c2": -9.83310914319385e-07,
    },
    "WV069": {
        "nu": 1441.57542876017,
        "gain": -0.00818779878318309,
        "offset": 66.7480773925781,
        "c0": -0.334311414359106,
        "c1": 1.00097359874468,
        "c2": -4.94603070252304e-07,
    },
    "WV073": {
        "nu": 1365.24999202444,
        "gain": -0.0096982717514038,
        "offset": 79.0608520507812,
        "c0": -0.0613124859696595,
        "c1": 1.00019008722941,
        "c2": -1.05863656750499e-07,
    },
    "IR087": {
        "nu": 1164.949393,
        "gain": -0.01448065508157,
        "offset": 118.0509033,
        "c0": -0.1414185282,
        "c1": 1.0005223291,
        "c2": -3.628728e-7,
    },
    "IR096": {
        "nu": 1039.96021677611,
        "gain": -0.0178435463458299,
        "offset": 145.464874267578,
        "c0": -0.114017728158198,
        "c1": 1.00047380585402,
        "c2": -3.74931509928403e-07,
    },
    "IR105": {
        "nu": 966.1533839,
        "gain": -0.01981969550252,
        "offset": 161.5801392,
        "c0": -0.1428664485,
        "c1": 1.0006406957,
        "c2": -5.504433e-7,
    },
    "IR123": {
        "nu": 810.6090079,
        "gain": -0.023379972204566,
        "offset": 190.6496277,
        "c0": -0.4581138857,
        "c1": 1.0024552098,
        "c2": -2.530643e-6,
    },
    "IR133": {
        "nu": 752.792487755131,
        "gain": -0.0243037566542625,
        "offset": 198.224365234375,
        "c0": -0.0923380404285149,
        "c1": 1.00052560645485,
        "c2": -5.6276499798765e-07,
    },
}

GK2A_CAL_VNIR: dict[str, dict[str, float]] = {
    "VI004": {
        "wl": 0.4702,
        "gain": 0.363545805215835,
        "offset": -7.27090454101562,
        "alb": 0.001558245,
    },
    "VI005": {
        "wl": 0.5086,
        "gain": 0.343625485897064,
        "offset": -6.87249755859375,
        "alb": 0.0016595767,
    },
    "VI006": {
        "wl": 0.6394,
        "gain": 0.154856294393539,
        "offset": -6.19424438476562,
        "alb": 0.001924484,
    },
    "VI008": {
        "wl": 0.863,
        "gain": 0.0457241721451282,
        "offset": -3.65792846679687,
        "alb": 0.0032723873,
    },
    "NR013": {
        "wl": 1.374,
        "gain": 0.0346878096461296,
        "offset": -1.38751220703125,
        "alb": 0.0087081313,
    },
    "NR016": {
        "wl": 1.6092,
        "gain": 0.0498007982969284,
        "offset": -0.996017456054687,
        "alb": 0.0129512876,
    },
}

VI_CHANNELS: tuple[str, ...] = ("VI004", "VI006", "VI008")
NIGHT_COS_ZENITH_THRESHOLD: float = -0.05

GLM_RES_DEG: float = 0.1
GLM_BIN_MIN: int = 5
DEFAULT_GLM_SCALE: float = 30.0
DEFAULT_GLM_OFFSET_MIN: int = -5


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def cos_solar_zenith(lat_deg: np.ndarray, lon_deg: np.ndarray, t_utc: datetime) -> np.ndarray:
    """Compute cosine of the solar zenith angle over (lat_deg, lon_deg) at UTC timestamp."""
    t = _to_utc(t_utc)
    doy = t.timetuple().tm_yday
    hour_utc = t.hour + t.minute / 60.0 + t.second / 3600.0
    gamma = 2.0 * math.pi / 365.0 * (doy - 1 + (hour_utc - 12.0) / 24.0)

    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.00148 * math.sin(3.0 * gamma)
    )
    eq_time_min = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )

    lat_rad = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    solar_time_min = hour_utc * 60.0 + eq_time_min + 4.0 * lon_arr
    hour_angle = np.radians((solar_time_min / 4.0) - 180.0)
    cos_z = np.sin(lat_rad) * math.sin(decl) + np.cos(lat_rad) * math.cos(decl) * np.cos(hour_angle)
    return cos_z


def is_night_frame(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    t_utc: datetime,
    threshold: float = NIGHT_COS_ZENITH_THRESHOLD,
) -> bool:
    """Return True when the domain maximum cos(solar_zenith) <= threshold."""
    return float(np.nanmax(cos_solar_zenith(lat_deg, lon_deg, t_utc))) <= threshold


# ── KMA Radar Readers (HSR / CMX) ───────────────────────────────────────────


def raw_to_dbz(raw: np.ndarray) -> np.ndarray:
    """Decode KMA int16*100 radar codes: -30000 -> NaN, (-30000, -20000] -> -10.0 dBZ."""
    raw_i32 = np.asarray(raw, dtype=np.int32)
    out = (raw_i32 / 100.0).astype(np.float32)
    out[raw_i32 <= RADAR_RAW_NO_ECHO_MAX] = NO_ECHO_DBZ
    out[raw_i32 <= RADAR_RAW_OUTSIDE] = np.nan
    return out


def decode_kma_radar_bytes(
    data: bytes,
    product: str | None = None,
    shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Decode KMA HSR (4B header) or CMX (1024B header) raw binary bytes into dBZ (row 0 = South)."""
    std_bytes = RADAR_REF_NX * RADAR_REF_NY * 2
    kind = product.upper() if product is not None else None

    if kind == "CMX" or (kind is None and len(data) == CMX_HEADER_BYTES + std_bytes):
        off = CMX_HEADER_BYTES
        if shape is not None:
            ny, nx = int(shape[0]), int(shape[1])
        else:
            ny, nx = RADAR_REF_NY, RADAR_REF_NX
        needed = off + nx * ny * 2
        if len(data) < needed:
            raise ValueError(
                f"CMX binary too short: expected >= {needed} bytes for ({ny}, {nx}), got {len(data)}"
            )
    elif kind == "HSR" or kind is None:
        if len(data) < HSR_HEADER_BYTES:
            raise ValueError(f"HSR binary shorter than {HSR_HEADER_BYTES}B header: {len(data)}")
        nx = int(np.frombuffer(data[0:2], dtype="<i2")[0])
        ny = int(np.frombuffer(data[2:4], dtype="<i2")[0])
        off = HSR_HEADER_BYTES
        if shape is not None and (ny, nx) != shape:
            raise ValueError(f"HSR header shape {(ny, nx)} != expected {shape}")
        if nx <= 0 or ny <= 0 or len(data) < off + nx * ny * 2:
            raise ValueError(
                f"HSR header/length mismatch: nx={nx}, ny={ny}, len={len(data)}"
            )
    else:
        raise ValueError(f"Unsupported radar product {product!r}; expected 'HSR' or 'CMX'.")

    raw = np.frombuffer(data[off : off + nx * ny * 2], dtype="<i2").reshape(ny, nx)
    return raw_to_dbz(raw)


def read_kma_radar(
    path: str | Path,
    product: str | None = None,
    shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Read a KMA `.bin` or `.bin.gz` radar file into float32 dBZ (row 0 = South)."""
    p = Path(path)
    raw_bytes = p.read_bytes()
    if p.name.endswith(".gz"):
        raw_bytes = gzip.decompress(raw_bytes)
    inferred = product
    if inferred is None:
        upper = p.name.upper()
        if "CMX" in upper:
            inferred = "CMX"
        elif "HSR" in upper:
            inferred = "HSR"
    return decode_kma_radar_bytes(raw_bytes, product=inferred, shape=shape)


def radar_origin(ny: int, nx: int) -> tuple[int, int]:
    """Proportional LCC origin pixel matching KMA 2881x2305 standard composite grid."""
    return (
        round(ny * RADAR_REF_CY / RADAR_REF_NY),
        round(nx * RADAR_REF_CX / RADAR_REF_NX),
    )


def radar_index(
    grid: TargetGrid,
    ny: int = RADAR_REF_NY,
    nx: int = RADAR_REF_NX,
    dx_m: float = RADAR_DX_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map TargetGrid cell centers to KMA radar (row, col, valid) with row 0 = South."""
    cy, cx = radar_origin(ny, nx)
    xx, yy = grid.mesh()
    row = np.rint(cy + yy / dx_m).astype(np.int64)
    col = np.rint(cx + xx / dx_m).astype(np.int64)
    valid = (row >= 0) & (row < ny) & (col >= 0) & (col < nx)
    return np.clip(row, 0, ny - 1), np.clip(col, 0, nx - 1), valid


def regrid_radar(
    dbz: np.ndarray,
    grid: TargetGrid,
    sampling: str = "nearest",
    block: int = 6,
    src_dx_m: float = RADAR_DX_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Regrid raw radar dBZ onto TargetGrid. Returns (dbz_float32, valid_mask_bool)."""
    ny, nx = dbz.shape
    row, col, in_bounds = radar_index(grid, ny=ny, nx=nx, dx_m=src_dx_m)
    if sampling == "nearest":
        out = dbz[row, col]
    elif sampling in ("max", "mean"):
        offs = np.arange(block) - block // 2
        stack = []
        for dr in offs:
            for dc in offs:
                r = np.clip(row + dr, 0, ny - 1)
                c = np.clip(col + dc, 0, nx - 1)
                stack.append(dbz[r, c])
        st = np.stack(stack)
        with np.errstate(all="ignore"):
            if sampling == "max":
                out = np.nanmax(st, axis=0)
            else:
                z = np.nanmean(np.power(10.0, st / 10.0), axis=0)
                out = 10.0 * np.log10(z)
        out = np.where(np.all(np.isnan(st), axis=0), np.nan, out)
    else:
        raise ValueError(f"Unsupported radar sampling mode: {sampling!r}")

    out = np.asarray(out, dtype=np.float32)
    out[~in_bounds] = np.nan
    valid = in_bounds & np.isfinite(out)
    return out, valid


def find_radar_file(root: str | Path, t_utc: datetime, product: str = "HSR") -> Path | None:
    """Locate KMA HSR or CMX file under UTC or NAS KST directory layouts."""
    root_p = Path(root)
    utc_t = _to_utc(t_utc)
    stem = utc_t.strftime("%Y%m%d%H%M")
    for sub in (root_p, root_p / utc_t.strftime("%Y%m%d")):
        for ext in (".bin.gz", ".bin"):
            cand = sub / f"{stem}{ext}"
            if cand.is_file():
                return cand

    kst_t = utc_t.astimezone(KST)
    kstem = kst_t.strftime("%Y%m%d%H%M")
    prod_upper = product.upper()
    prefixes = ("RDR_HSR_MSK_", "RDR_HSR_", "RDR_") if prod_upper == "HSR" else ("RDR_CMX_", "RDR_")
    for sub in (root_p, root_p / kst_t.strftime("%Y") / kst_t.strftime("%m")):
        if not sub.is_dir():
            continue
        for prefix in prefixes:
            for ext in (".bin.gz", ".bin"):
                cand = sub / f"{prefix}{kstem}{ext}"
                if cand.is_file():
                    return cand
    return None


# ── GK2A L1B KO NetCDF Reader ───────────────────────────────────────────────


def ko_index(grid: TargetGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map TargetGrid cell centers to GK2A KO 2 km (i, j, valid) where row 0 = North."""
    xx, yy = grid.mesh()
    j = np.rint((xx + KO_HALF_M) / KO_DX_M).astype(np.int64)
    i = np.rint((KO_HALF_M - yy) / KO_DX_M).astype(np.int64)
    valid = (i >= 0) & (i < KO_N) & (j >= 0) & (j < KO_N)
    return np.clip(i, 0, KO_N - 1), np.clip(j, 0, KO_N - 1), valid


def read_gk2a_dn(nc_path: str | Path, variable: str = "image_pixel_values") -> np.ndarray:
    """Read raw digital numbers from a GK2A L1B KO NetCDF file as float64 (fill -> NaN)."""
    with netCDF4.Dataset(str(nc_path), mode="r") as ds:
        if variable not in ds.variables:
            raise KeyError(f"{nc_path}: missing variable {variable!r}")
        arr = ds.variables[variable][:]
    return np.ma.filled(np.asarray(arr, dtype=np.float64), np.nan)


def calibrate_gk2a_dn(
    dn: np.ndarray,
    channel: str,
    extra_cal: Mapping[str, Mapping[str, float]] | None = None,
) -> np.ndarray:
    """Calibrate GK2A L1B DN -> 2 km 900x900 float32 (BT [K] for IR/WV/SW, albedo for VI*)."""
    ch = channel.upper()
    extra = extra_cal or {}
    cal_ir = {**GK2A_CAL_IR, **{k.upper(): dict(v) for k, v in extra.items() if "nu" in v}}
    cal_vn = {**GK2A_CAL_VNIR, **{k.upper(): dict(v) for k, v in extra.items() if "alb" in v}}

    dn_f64 = np.asarray(dn, dtype=np.float64)
    if ch in cal_ir:
        p = cal_ir[ch]
        rad = p["gain"] * dn_f64 + p["offset"]
        with np.errstate(invalid="ignore", divide="ignore"):
            te = C2 * p["nu"] / np.log(C1 * (p["nu"] ** 3) / np.where(rad > 0, rad, np.nan) + 1.0)
            field = p["c0"] + p["c1"] * te + p["c2"] * (te ** 2)
    elif ch in cal_vn:
        p = cal_vn[ch]
        field = (p["gain"] * dn_f64 + p["offset"]) * p["alb"]
    else:
        raise KeyError(f"No NMSC v3.1 calibration constants for GK2A channel {channel!r}")

    if field.ndim != 2 or field.shape[0] != field.shape[1] or field.shape[0] % KO_N != 0:
        raise ValueError(
            f"Unexpected GK2A KO array shape {field.shape}; expected square multiple of {KO_N}"
        )
    factor = field.shape[0] // KO_N
    if factor > 1:
        with np.errstate(all="ignore"):
            field = np.nanmean(
                field.reshape(KO_N, factor, KO_N, factor),
                axis=(1, 3),
            )
    return field.astype(np.float32)


def sample_ko_to_grid(field_2km: np.ndarray, grid: TargetGrid) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbor sample a 900x900 KO field (row 0 = North) onto TargetGrid (row 0 = South)."""
    if field_2km.shape != (KO_N, KO_N):
        raise ValueError(f"Expected 2 km KO field shape {(KO_N, KO_N)}, got {field_2km.shape}")
    i, j, valid = ko_index(grid)
    out = field_2km[i, j].astype(np.float32)
    out[~valid] = np.nan
    return out, valid


def read_gk2a_channel_on_grid(
    nc_path: str | Path,
    channel: str,
    grid: TargetGrid,
    extra_cal: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read, calibrate, and regrid one GK2A L1B KO NetCDF file onto TargetGrid."""
    dn = read_gk2a_dn(nc_path)
    field_2km = calibrate_gk2a_dn(dn, channel=channel, extra_cal=extra_cal)
    return sample_ko_to_grid(field_2km, grid)


def find_sat_file(root: str | Path, channel: str, t_utc: datetime) -> Path | None:
    """Locate GK2A KO NetCDF under flat or NAS sat_nc directory layouts."""
    root_p = Path(root)
    utc_t = _to_utc(t_utc)
    stem = utc_t.strftime("%Y%m%d%H%M")
    yyyy = utc_t.strftime("%Y")
    mm = utc_t.strftime("%m")
    ch = channel.upper()
    candidates = (
        root_p / "nc" / ch / f"{stem}.nc",
        root_p / ch / f"{stem}.nc",
        root_p / ch / yyyy / mm / f"GK2A_{ch}_KO_{stem}.nc",
        root_p / "sat_nc" / ch / yyyy / mm / f"GK2A_{ch}_KO_{stem}.nc",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def read_gk2a_frame(
    sat_roots: Sequence[str | Path] | str | Path,
    t_utc: datetime,
    grid: TargetGrid,
    channels: Sequence[str] = GK2A_FOR_GOES,
    zero_night_vi: bool = True,
    night_cos_zenith_threshold: float = NIGHT_COS_ZENITH_THRESHOLD,
    extra_cal: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one GK2A timestamp across 8 GOES-mapped channels -> ([C, H, W] float32, sat_valid)."""
    roots = [Path(sat_roots)] if isinstance(sat_roots, (str, Path)) else [Path(r) for r in sat_roots]
    h, w = grid.shape
    out = np.full((len(channels), h, w), np.nan, dtype=np.float32)
    _, _, sat_valid = ko_index(grid)

    night = zero_night_vi and is_night_frame(
        grid.lat, grid.lon, t_utc, threshold=night_cos_zenith_threshold
    )

    for idx, ch in enumerate(channels):
        ch_u = ch.upper()
        if night and ch_u in VI_CHANNELS:
            layer = np.full((h, w), np.nan, dtype=np.float32)
            layer[sat_valid] = 0.0
            out[idx] = layer
            continue

        nc_path = next((p for p in (find_sat_file(r, ch_u, t_utc) for r in roots) if p is not None), None)
        if nc_path is not None:
            layer, _ = read_gk2a_channel_on_grid(nc_path, ch_u, grid, extra_cal=extra_cal)
            out[idx] = layer
    return out, sat_valid


# ── KMA Lightning Reader (0.1 deg -> bilinear onto TargetGrid) ──────────────


def _parse_event_time_utc(raw_tm: str) -> datetime:
    s = raw_tm.strip()
    if s.isdigit() and len(s) >= 14:
        return datetime.strptime(s[:14], "%Y%m%d%H%M%S").replace(tzinfo=KST).astimezone(timezone.utc)
    if s.isdigit() and len(s) == 12:
        return datetime.strptime(s, "%Y%m%d%H%M").replace(tzinfo=KST).astimezone(timezone.utc)
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return _to_utc(dt)


def _parse_lightning_text(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 3:
            continue
        try:
            events.append({"tm": parts[0], "lon": float(parts[1]), "lat": float(parts[2])})
        except ValueError:
            continue
    return events


def load_lightning_events(
    root: str | Path,
    t_first_utc: datetime,
    t_last_utc: datetime,
) -> list[tuple[datetime, float, float]]:
    """Load deduplicated KMA lightning events (utc_dt, lat, lon) from JSON or lgt_pnt.php text."""
    root_p = Path(root)
    if not root_p.exists():
        return []
    t_lo = _to_utc(t_first_utc) - timedelta(minutes=45)
    t_hi = _to_utc(t_last_utc) + timedelta(minutes=45)
    lo_kst = t_lo.astimezone(KST).strftime("%Y%m%d%H%M")
    hi_kst = t_hi.astimezone(KST).strftime("%Y%m%d%H%M")

    seen: set[tuple[str, float, float]] = set()
    out: list[tuple[datetime, float, float]] = []

    files = sorted(
        p for p in root_p.rglob("*") if p.is_file() and p.suffix.lower() in (".json", ".txt", ".dat", ".lgt")
    )
    for p in files:
        stem12 = p.stem[:12]
        if len(stem12) == 12 and stem12.isdigit() and not (lo_kst <= stem12 <= hi_kst):
            continue
        try:
            raw_text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        raw_events: list[dict[str, Any]]
        if p.suffix.lower() == ".json":
            try:
                payload = json.loads(raw_text)
                raw_events = payload.get("events") if isinstance(payload, dict) else payload
                if not isinstance(raw_events, list):
                    continue
            except ValueError:
                continue
        else:
            raw_events = _parse_lightning_text(raw_text)

        for ev in raw_events:
            try:
                tm_raw = str(ev["tm"])
                lat_val = round(float(ev["lat"]), 4)
                lon_val = round(float(ev["lon"]), 4)
                ev_utc = _parse_event_time_utc(tm_raw)
            except (KeyError, TypeError, ValueError):
                continue
            if not (t_lo <= ev_utc <= t_hi):
                continue
            key = (ev_utc.strftime("%Y%m%d%H%M%S"), lat_val, lon_val)
            if key in seen:
                continue
            seen.add(key)
            out.append((ev_utc, lat_val, lon_val))
    return out


def grid_lightning_glm(
    events: Sequence[tuple[datetime, float, float]],
    times_utc: Sequence[datetime],
    grid: TargetGrid,
    scale: float = DEFAULT_GLM_SCALE,
    offset_min: int = DEFAULT_GLM_OFFSET_MIN,
    bin_min: int = GLM_BIN_MIN,
    sigma_km: float = 0.0,
) -> np.ndarray:
    """Grid lightning onto TargetGrid via 0.1 deg histogram over [t-5m, t) + bilinear interp."""
    lat2d = grid.lat
    lon2d = grid.lon
    out = np.zeros((len(times_utc), *lat2d.shape), dtype=np.float32)
    if not events:
        return out

    lat_edges = np.arange(
        math.floor(float(np.nanmin(lat2d))) - 1.0,
        math.ceil(float(np.nanmax(lat2d))) + 1.0 + 1e-9,
        GLM_RES_DEG,
    )
    lon_edges = np.arange(
        math.floor(float(np.nanmin(lon2d))) - 1.0,
        math.ceil(float(np.nanmax(lon2d))) + 1.0 + 1e-9,
        GLM_RES_DEG,
    )
    lat_c = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lon_c = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    pts = np.column_stack([lat2d.ravel(), lon2d.ravel()])
    mean_lat = float(np.nanmean(lat2d))

    norm_events = [(_to_utc(tm), la, lo) for tm, la, lo in events]
    for k, t in enumerate(times_utc):
        lo_t = _to_utc(t) + timedelta(minutes=offset_min)
        hi_t = lo_t + timedelta(minutes=bin_min)
        sel = [(la, lo) for tm, la, lo in norm_events if lo_t <= tm < hi_t]
        if not sel:
            continue
        la_arr, lo_arr = np.asarray(sel, dtype=np.float64).T
        hist, _, _ = np.histogram2d(la_arr, lo_arr, bins=[lat_edges, lon_edges])
        if sigma_km > 0.0:
            sy = sigma_km / 111.2 / GLM_RES_DEG
            sx = sy / max(math.cos(math.radians(mean_lat)), 1e-6)
            hist = gaussian_filter(hist, (sy, sx), mode="constant", truncate=3.0)
        interp = RegularGridInterpolator(
            (lat_c, lon_c), hist, method="linear", bounds_error=False, fill_value=0.0
        )
        out[k] = interp(pts).reshape(lat2d.shape) * float(scale)

    return np.nan_to_num(out, nan=0.0).astype(np.float32)


__all__ = [
    "C1",
    "C2",
    "DEFAULT_GLM_OFFSET_MIN",
    "DEFAULT_GLM_SCALE",
    "GK2A_CAL_IR",
    "GK2A_CAL_VNIR",
    "GLM_BIN_MIN",
    "GLM_RES_DEG",
    "GOES_VARS",
    "GK2A_FOR_GOES",
    "KO_DX_M",
    "KO_HALF_M",
    "KO_N",
    "KST",
    "NIGHT_COS_ZENITH_THRESHOLD",
    "VI_CHANNELS",
    "calibrate_gk2a_dn",
    "cos_solar_zenith",
    "decode_kma_radar_bytes",
    "find_radar_file",
    "find_sat_file",
    "grid_lightning_glm",
    "is_night_frame",
    "ko_index",
    "load_lightning_events",
    "radar_index",
    "radar_origin",
    "raw_to_dbz",
    "read_gk2a_channel_on_grid",
    "read_gk2a_dn",
    "read_gk2a_frame",
    "read_kma_radar",
    "regrid_radar",
    "sample_ko_to_grid",
]
