"""Korean static invariants generator (`kr_invariants_v2`: lsm_or_topo & radar_proximity).

Radar sites: exactly the sites whose data the KMA API Hub distributes, 26 in total: the 23 sites
with radar volume files (``KMA_RADAR_SITES_BASE``) plus three sites distributed in UF format only
(``DJK`` Deokjeokdo, ``MIL`` Mangilsan, ``SRI`` Surisan). Only the location is used, to build the
radar-proximity map.

Note: the released StormScope-KR checkpoints were trained with a proximity map that also contained
four sites that are not in the KMA API data; see the model card for the measured effect of the 26-site map.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator

from stormscope_kr.contracts import (
    KMA_RADAR_SITES_BASE,
    LCC_PROJ,
    MISSING_COMPOSITE_RADAR_CODES,
    PROX_NORM,
    PROX_SIGMA_KM,
    TOPO_ICPT,
    TOPO_SLOPE,
)
from stormscope_kr.grid import TargetGrid

EARTH_R_KM: float = 6371.0
DEM_PROJ: str = (
    "+proj=tmerc +lat_0=38 +lon_0=127 +k=1 +x_0=200000 +y_0=600000 "
    "+ellps=GRS80 +units=m +no_defs"
)

KMA_RADAR_SITES_ADDED: dict[str, tuple[float, float]] = {
    "DJK": (37.2360, 126.1200),
    "MIL": (36.9380, 126.4500),
    "SRI": (37.3490, 126.9160),
}

KMA_RADAR_SITE_PROVENANCE: dict[str, dict[str, Any]] = {
    "DJK": {
        "name": "Deokjeokdo",
        "operator": "see KMA API Hub",
        "source": "KMA API Hub radar data (UF format)",
    },
    "MIL": {
        "name": "Mangilsan",
        "operator": "see KMA API Hub",
        "source": "KMA API Hub radar data (UF format)",
    },
    "SRI": {
        "name": "Surisan",
        "operator": "see KMA API Hub",
        "source": "KMA API Hub radar data (UF format)",
    },
}

assert tuple(KMA_RADAR_SITES_ADDED.keys()) == MISSING_COMPOSITE_RADAR_CODES

KMA_RADAR_SITES_V2: dict[str, tuple[float, float]] = {
    **KMA_RADAR_SITES_BASE,
    **KMA_RADAR_SITES_ADDED,
}


def elevation_to_topo(elev_m: np.ndarray) -> np.ndarray:
    """Scale elevation in meters (including bathymetry) using HRRR-derived linear contracts."""
    z = np.asarray(elev_m, dtype=np.float64)
    return np.clip(TOPO_SLOPE * z + TOPO_ICPT, 0.0, 1.0).astype(np.float32)


def compute_radar_proximity(
    lat: np.ndarray,
    lon: np.ndarray,
    sites: Mapping[str, tuple[float, float]] | Iterable[tuple[float, float]] | None = None,
    sigma_km: float = PROX_SIGMA_KM,
    norm: float = PROX_NORM,
) -> np.ndarray:
    """Compute Gaussian radar network proximity density in [0, 1] using kr_invariants_v2 sites."""
    if sites is None:
        coords = list(KMA_RADAR_SITES_V2.values())
    elif isinstance(sites, Mapping):
        coords = list(sites.values())
    else:
        coords = list(sites)

    la = np.radians(np.asarray(lat, dtype=np.float64))
    lo = np.radians(np.asarray(lon, dtype=np.float64))
    acc = np.zeros(la.shape, dtype=np.float64)
    denom = 2.0 * float(sigma_km) * float(sigma_km)
    for slat, slon in coords:
        a = math.radians(float(slat))
        b = math.radians(float(slon))
        cos_ang = np.clip(
            np.sin(la) * math.sin(a) + np.cos(la) * math.cos(a) * np.cos(lo - b),
            -1.0,
            1.0,
        )
        dist_km = EARTH_R_KM * np.arccos(cos_ang)
        acc += np.exp(-(dist_km * dist_km) / denom)
    return np.clip(acc / float(norm), 0.0, 1.0).astype(np.float32)


def interpolate_etopo_arrays(
    etopo_lat: np.ndarray,
    etopo_lon: np.ndarray,
    etopo_z: np.ndarray,
    grid: TargetGrid,
) -> np.ndarray:
    """Bilinearly interpolate an ETOPO-style (lat, lon, z) grid onto TargetGrid."""
    interp = RegularGridInterpolator(
        (np.asarray(etopo_lat, dtype=np.float64), np.asarray(etopo_lon, dtype=np.float64)),
        np.asarray(etopo_z, dtype=np.float64),
        bounds_error=False,
        fill_value=np.nan,
    )
    pts = np.stack([grid.lat.ravel(), grid.lon.ravel()], axis=-1)
    return interp(pts).reshape(grid.shape)


def read_etopo_netcdf(etopo_path: str | Path, grid: TargetGrid) -> np.ndarray:
    """Read ETOPO1 NetCDF elevation onto TargetGrid."""
    import netCDF4

    with netCDF4.Dataset(str(etopo_path), mode="r") as ds:
        lat_name = next((k for k in ("latitude", "lat", "y") if k in ds.variables), None)
        lon_name = next((k for k in ("longitude", "lon", "x") if k in ds.variables), None)
        z_name = next((k for k in ("altitude", "elevation", "z", "Band1") if k in ds.variables), None)
        if lat_name is None or lon_name is None or z_name is None:
            raise KeyError(
                f"{etopo_path}: expected lat/lon/elevation variables, got {list(ds.variables)}"
            )
        la = np.asarray(ds.variables[lat_name][:], dtype=np.float64)
        lo = np.asarray(ds.variables[lon_name][:], dtype=np.float64)
        z = np.asarray(ds.variables[z_name][:], dtype=np.float64)
    return interpolate_etopo_arrays(la, lo, z, grid)


def _dem_cell_mean(
    dem_path: Path,
    grid: TargetGrid,
    decimate: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate local 90 m DEM onto TargetGrid cells (requires rasterio)."""
    import rasterio

    with rasterio.open(dem_path) as src:
        h, w = src.height // decimate, src.width // decimate
        arr = src.read(1, out_shape=(h, w)).astype(np.float64)
        transform = src.transform * src.transform.scale(src.width / w, src.height / h)
        nodata = src.nodata

    cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    ex, ny_ = transform * (cols, rows)
    tr = Transformer.from_crs(DEM_PROJ, LCC_PROJ, always_xy=True)
    x_lcc, y_lcc = tr.transform(ex.ravel(), ny_.ravel())

    dx = float(grid.dx_m)
    j = np.rint((x_lcc - grid.x_m[0]) / dx).astype(np.int64)
    i = np.rint((y_lcc - grid.y_m[0]) / dx).astype(np.int64)
    gh, gw = grid.shape
    ok = (i >= 0) & (i < gh) & (j >= 0) & (j < gw)
    vals = arr.ravel()
    valid = ok & np.isfinite(vals)
    if nodata is not None:
        valid &= vals != nodata
    land = valid & (vals > 0.0)
    idx = i * gw + j
    n_all = np.bincount(idx[valid], minlength=gh * gw).reshape(gh, gw)
    n_land = np.bincount(idx[land], minlength=gh * gw).reshape(gh, gw)
    s_land = np.bincount(idx[land], weights=vals[land], minlength=gh * gw).reshape(gh, gw)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_land = s_land / n_land
        frac = n_land / np.maximum(n_all, 1)
    return mean_land, frac, n_all


def compute_lsm_or_topo(
    grid: TargetGrid,
    *,
    elev_m: np.ndarray | None = None,
    etopo_path: str | Path | None = None,
    dem_path: str | Path | None = None,
    land_mask: np.ndarray | None = None,
    land_frac_min: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute StormScope ``lsm_or_topo`` [0, 1] and elevation [m] on TargetGrid."""
    if elev_m is not None:
        z = np.asarray(elev_m, dtype=np.float64)
        if z.shape != grid.shape:
            raise ValueError(f"elev_m shape {z.shape} != grid shape {grid.shape}")
    elif etopo_path is not None:
        z = read_etopo_netcdf(etopo_path, grid)
        if dem_path is not None:
            mean_land, frac, n_all = _dem_cell_mean(Path(dem_path), grid)
            use = (n_all > 0) & (frac >= land_frac_min) & np.isfinite(mean_land)
            z = z.copy()
            z[use] = mean_land[use]
    elif land_mask is not None:
        mask = np.asarray(land_mask, dtype=bool)
        if mask.shape != grid.shape:
            raise ValueError(f"land_mask shape {mask.shape} != grid shape {grid.shape}")
        z = np.where(mask, 200.0, 0.0)
    else:
        raise ValueError(
            "Provide one of elev_m, etopo_path, or land_mask to compute lsm_or_topo."
        )

    if np.isnan(z).any():
        raise ValueError(f"Elevation grid contains {int(np.isnan(z).sum())} NaN pixels.")
    topo = elevation_to_topo(z)
    return topo, z.astype(np.float32)


def generate_kr_invariants_v2(
    grid: TargetGrid,
    *,
    elev_m: np.ndarray | None = None,
    etopo_path: str | Path | None = None,
    dem_path: str | Path | None = None,
    land_mask: np.ndarray | None = None,
    land_frac_min: float = 0.5,
    sites: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Generate ``kr_invariants_v2`` static channels (lsm_or_topo, radar_proximity) for TargetGrid."""
    grid.validate()
    lsm_or_topo, elev_arr = compute_lsm_or_topo(
        grid,
        elev_m=elev_m,
        etopo_path=etopo_path,
        dem_path=dem_path,
        land_mask=land_mask,
        land_frac_min=land_frac_min,
    )
    active_sites = dict(KMA_RADAR_SITES_V2 if sites is None else sites)
    radar_proximity = compute_radar_proximity(grid.lat, grid.lon, sites=active_sites)
    stacked = np.stack([lsm_or_topo, radar_proximity], axis=0).astype(np.float32)

    meta = {
        "version": "kr_invariants_v2",
        "grid_shape": list(grid.shape),
        "dx_m": float(grid.dx_m),
        "topo_slope": TOPO_SLOPE,
        "topo_icpt": TOPO_ICPT,
        "prox_sigma_km": PROX_SIGMA_KM,
        "prox_norm": PROX_NORM,
        "n_sites": len(active_sites),
        "sites": sorted(active_sites.keys()),
        "added_small_radar_sites": list(MISSING_COMPOSITE_RADAR_CODES),
        "provenance": KMA_RADAR_SITE_PROVENANCE,
    }
    return {
        "lsm_or_topo": lsm_or_topo,
        "radar_proximity": radar_proximity,
        "invariants": stacked,
        "elev_m": elev_arr,
        "lat": grid.lat.astype(np.float32),
        "lon": grid.lon.astype(np.float32),
        "meta": meta,
    }


def save_invariants_npz(invariants: Mapping[str, Any], out_path: str | Path) -> Path:
    """Save ``generate_kr_invariants_v2`` output to a compressed .npz file."""
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dst,
        lsm_or_topo=invariants["lsm_or_topo"],
        radar_proximity=invariants["radar_proximity"],
        invariants=invariants["invariants"],
        elev_m=invariants["elev_m"],
        lat=invariants["lat"],
        lon=invariants["lon"],
        meta_json=np.array(json.dumps(invariants["meta"], ensure_ascii=False)),
    )
    return dst


def load_invariants_npz(path: str | Path) -> dict[str, Any]:
    """Load saved ``kr_invariants_v2`` .npz file."""
    with np.load(path, allow_pickle=False) as z:
        out: dict[str, Any] = {
            "lsm_or_topo": z["lsm_or_topo"].astype(np.float32),
            "radar_proximity": z["radar_proximity"].astype(np.float32),
            "invariants": z["invariants"].astype(np.float32),
            "elev_m": z["elev_m"].astype(np.float32),
            "lat": z["lat"].astype(np.float32),
            "lon": z["lon"].astype(np.float32),
        }
        if "meta_json" in z:
            out["meta"] = json.loads(str(z["meta_json"]))
    return out


__all__ = [
    "DEM_PROJ",
    "EARTH_R_KM",
    "KMA_RADAR_SITE_PROVENANCE",
    "KMA_RADAR_SITES_ADDED",
    "KMA_RADAR_SITES_V2",
    "compute_lsm_or_topo",
    "compute_radar_proximity",
    "elevation_to_topo",
    "generate_kr_invariants_v2",
    "interpolate_etopo_arrays",
    "load_invariants_npz",
    "read_etopo_netcdf",
    "save_invariants_npz",
]
