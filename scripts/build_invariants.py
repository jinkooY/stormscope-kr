"""Generate and verify `kr_invariants_v2` static `.npz` files for Korean StormScope grids."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from stormscope_kr.config import build_grid_from_config, load_config
from stormscope_kr.data.invariants import (
    generate_kr_invariants_v2,
    load_invariants_npz,
    save_invariants_npz,
)

DEFAULT_CONFIGS: tuple[str, ...] = (
    "configs/kr_3km.yaml",
    "configs/kr_2km_compact.yaml",
    "configs/kr_2km_full.yaml",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build and validate kr_invariants_v2 static .npz files for StormScope-KR."
    )
    ap.add_argument(
        "--configs",
        type=Path,
        nargs="+",
        default=[Path(p) for p in DEFAULT_CONFIGS],
        help="Experiment YAML configs (default: kr_3km, kr_2km_compact, kr_2km_full).",
    )
    ap.add_argument(
        "--etopo",
        type=Path,
        required=True,
        help="Path to ETOPO1 Korea NetCDF (e.g., etopo1_korea.nc).",
    )
    ap.add_argument(
        "--dem",
        type=Path,
        default=None,
        help="Optional local 90 m DEM (.img/.tif) for land cell elevation override.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/invariants"),
        help="Output directory (default: data/invariants).",
    )
    ap.add_argument(
        "--land-frac-min",
        type=float,
        default=0.5,
        help="Minimum DEM land fraction per grid cell to override ETOPO1 (default: 0.5).",
    )
    return ap.parse_args(argv)


def _verify_saved_invariants(path: Path, expected_shape: tuple[int, int]) -> dict[str, object]:
    loaded = load_invariants_npz(path)
    inv = loaded["invariants"]
    topo = loaded["lsm_or_topo"]
    prox = loaded["radar_proximity"]
    elev = loaded["elev_m"]
    meta = loaded.get("meta", {})

    assert inv.shape == (2, *expected_shape), f"{path}: shape {inv.shape} != (2, {expected_shape})"
    assert topo.shape == expected_shape and prox.shape == expected_shape
    assert np.isfinite(inv).all(), f"{path}: invariants contain non-finite values"
    assert np.isfinite(elev).all(), f"{path}: elev_m contains non-finite values"
    assert 0.0 <= float(topo.min()) <= float(topo.max()) <= 1.0
    assert 0.0 <= float(prox.min()) <= float(prox.max()) <= 1.0
    assert int(meta.get("n_sites", 0)) == 26, f"{path}: expected n_sites == 26, got {meta.get('n_sites')}"

    return {
        "file": str(path),
        "shape": list(inv.shape),
        "size_bytes": path.stat().st_size,
        "nan_count": int(np.isnan(inv).sum()),
        "lsm_or_topo_minmax": [round(float(topo.min()), 6), round(float(topo.max()), 6)],
        "radar_proximity_minmax": [round(float(prox.min()), 6), round(float(prox.max()), 6)],
        "elev_m_minmax": [round(float(elev.min()), 2), round(float(elev.max()), 2)],
        "n_sites": int(meta["n_sites"]),
        "version": meta.get("version"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.etopo.is_file():
        raise FileNotFoundError(f"ETOPO1 file not found: {args.etopo}")
    if args.dem is not None and not args.dem.is_file():
        raise FileNotFoundError(f"DEM file not found: {args.dem}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []
    for cfg_path in args.configs:
        cfg = load_config(cfg_path)
        grid = build_grid_from_config(cfg)
        inv = generate_kr_invariants_v2(
            grid,
            etopo_path=args.etopo,
            dem_path=args.dem,
            land_frac_min=args.land_frac_min,
        )
        out_path = args.out_dir / f"kr_invariants_v2_{cfg.name}.npz"
        save_invariants_npz(inv, out_path)
        stats = _verify_saved_invariants(out_path, grid.shape)
        stats["config_name"] = cfg.name
        stats["dx_m"] = float(grid.dx_m)
        results.append(stats)

    print(json.dumps({"invariants": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
