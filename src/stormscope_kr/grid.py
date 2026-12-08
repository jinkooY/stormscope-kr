"""LCC target grid generation matching the operational GK2A + KMA radar case builder."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pyproj import Transformer

from stormscope_kr.contracts import LCC_PROJ

MIN_PX: int = 200
MULTIPLE: int = 4


@dataclass(frozen=True)
class TargetGrid:
    """Regular LCC grid with row 0 at the South edge (StormScope convention)."""

    x_m: np.ndarray  # (W,) LCC easting in meters, West -> East
    y_m: np.ndarray  # (H,) LCC northing in meters, South -> North (row0 = South)
    lat: np.ndarray  # (H, W) float64 degrees North
    lon: np.ndarray  # (H, W) float64 degrees East
    dx_m: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.lat.shape

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x_m, self.y_m)

    def validate(self) -> None:
        h, w = self.shape
        if h < MIN_PX or w < MIN_PX:
            raise ValueError(f"Grid dimensions {(h, w)} must be >= {MIN_PX} px.")
        if h % MULTIPLE != 0 or w % MULTIPLE != 0:
            raise ValueError(
                f"Grid dimensions {(h, w)} must be multiples of {MULTIPLE}."
            )
        if self.x_m.shape != (w,) or self.y_m.shape != (h,):
            raise ValueError("1D coordinate vectors do not match 2D lat/lon shape.")
        if self.lat.shape != self.lon.shape:
            raise ValueError("lat and lon shapes must match.")
        if not np.all(np.diff(self.lat, axis=0) > 0):
            raise ValueError("Expected row 0 = South (lat must strictly increase along axis 0).")
        if not np.all(np.diff(self.lon, axis=1) > 0):
            raise ValueError("Expected col 0 = West (lon must strictly increase along axis 1).")


def _round_px(n: int) -> int:
    n = max(int(n), MIN_PX)
    return int(math.ceil(n / MULTIPLE) * MULTIPLE)


def make_target_grid(
    lat_min: float = 32.0,
    lat_max: float = 40.0,
    lon_min: float = 123.0,
    lon_max: float = 133.0,
    dx_m: float = 3000.0,
) -> TargetGrid:
    """Build a regular LCC grid covering the lat/lon box, rounded to Flash constraints.

    Matches the operational case builder's make_target_grid
    so coordinates and pixel phase stay identical to existing v2 datasets.
    """
    if not (lat_min < lat_max and lon_min < lon_max):
        raise ValueError("Invalid bounding box: lat_min < lat_max and lon_min < lon_max required.")
    if dx_m <= 0:
        raise ValueError("dx_m must be positive.")

    to_xy = Transformer.from_crs("EPSG:4326", LCC_PROJ, always_xy=True)
    to_ll = Transformer.from_crs(LCC_PROJ, "EPSG:4326", always_xy=True)

    # Sample the full perimeter because LCC meridians/parallels curve.
    s = np.linspace(0.0, 1.0, 101)
    edge_lon = np.concatenate(
        [
            lon_min + (lon_max - lon_min) * s,
            np.full_like(s, lon_max),
            lon_max - (lon_max - lon_min) * s,
            np.full_like(s, lon_min),
        ]
    )
    edge_lat = np.concatenate(
        [
            np.full_like(s, lat_min),
            lat_min + (lat_max - lat_min) * s,
            np.full_like(s, lat_max),
            lat_max - (lat_max - lat_min) * s,
        ]
    )
    ex, ey = to_xy.transform(edge_lon, edge_lat)
    x0, x1, y0, y1 = ex.min(), ex.max(), ey.min(), ey.max()
    nx = _round_px(math.ceil((x1 - x0) / dx_m) + 1)
    ny = _round_px(math.ceil((y1 - y0) / dx_m) + 1)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    # Snap grid center to clean dx_m multiples relative to LCC origin.
    cx, cy = round(cx / dx_m) * dx_m, round(cy / dx_m) * dx_m
    x = cx + (np.arange(nx) - (nx - 1) / 2.0) * dx_m
    y = cy + (np.arange(ny) - (ny - 1) / 2.0) * dx_m
    xx, yy = np.meshgrid(x, y)
    lon, lat = to_ll.transform(xx, yy)
    grid = TargetGrid(
        x_m=x,
        y_m=y,
        lat=lat.astype("float64"),
        lon=lon.astype("float64"),
        dx_m=float(dx_m),
    )
    grid.validate()
    return grid


def make_centered_grid(
    center_lat: float,
    center_lon: float,
    height: int,
    width: int,
    dx_m: float,
) -> TargetGrid:
    """Build an exact (height, width) LCC grid centered near (center_lat, center_lon)."""
    if height < MIN_PX or width < MIN_PX:
        raise ValueError(f"Centered grid dimensions {(height, width)} must be >= {MIN_PX}.")
    if height % MULTIPLE != 0 or width % MULTIPLE != 0:
        raise ValueError(
            f"Centered grid dimensions {(height, width)} must be multiples of {MULTIPLE}."
        )
    if dx_m <= 0:
        raise ValueError("dx_m must be positive.")

    to_xy = Transformer.from_crs("EPSG:4326", LCC_PROJ, always_xy=True)
    to_ll = Transformer.from_crs(LCC_PROJ, "EPSG:4326", always_xy=True)

    cx_raw, cy_raw = to_xy.transform(center_lon, center_lat)
    cx = round(cx_raw / dx_m) * dx_m
    cy = round(cy_raw / dx_m) * dx_m
    x = cx + (np.arange(width) - (width - 1) / 2.0) * dx_m
    y = cy + (np.arange(height) - (height - 1) / 2.0) * dx_m
    xx, yy = np.meshgrid(x, y)
    lon, lat = to_ll.transform(xx, yy)
    grid = TargetGrid(
        x_m=x,
        y_m=y,
        lat=lat.astype("float64"),
        lon=lon.astype("float64"),
        dx_m=float(dx_m),
    )
    grid.validate()
    return grid
