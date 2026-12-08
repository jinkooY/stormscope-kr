"""CLI to build single-pass 3km + 2km `.tar.zst` shards from an episode manifest JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from stormscope_kr.data.readers import DEFAULT_GLM_OFFSET_MIN, DEFAULT_GLM_SCALE
from stormscope_kr.data.shard_builder import (
    DEFAULT_TWO_KM_MODE,
    EpisodeRawSpec,
    build_dual_resolution_shards,
)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Single-pass builder emitting both 3km (300x316) and 2km "
            "(kr_2km_compact 368x384 by default, or kr_2km_full 452x472) .tar.zst shards."
        )
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Input episode list JSON (list of episode dicts or {'episodes': [...]})",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output root directory (creates 3km/ and 2km/ subdirectories)",
    )
    ap.add_argument(
        "--two-km-mode",
        choices=("compact", "full"),
        default=DEFAULT_TWO_KM_MODE,
        help=(
            "2km grid mode: 'compact' = kr_2km_compact (368x384, default) or "
            "'full' = kr_2km_full (452x472)"
        ),
    )
    ap.add_argument(
        "--episodes-per-shard",
        type=int,
        default=50,
        help="Maximum episodes bundled per .tar.zst shard (default: 50)",
    )
    ap.add_argument(
        "--zstd-level",
        type=int,
        default=3,
        help="Zstandard compression level (default: 3)",
    )
    ap.add_argument(
        "--configs-dir",
        type=Path,
        default=None,
        help="Optional override directory containing kr_3km.yaml and kr_2km_*.yaml",
    )
    ap.add_argument(
        "--radar-sampling",
        choices=("nearest", "max", "mean"),
        default="nearest",
        help="Radar regridding mode onto TargetGrid (default: nearest)",
    )
    ap.add_argument(
        "--glm-scale",
        type=float,
        default=DEFAULT_GLM_SCALE,
        help="KMA lightning stroke -> GLM event scale factor (default: 30.0)",
    )
    ap.add_argument(
        "--glm-offset-min",
        type=int,
        default=DEFAULT_GLM_OFFSET_MIN,
        help="5-min lightning window start offset in minutes (default: -5 for [t-5m, t))",
    )
    ap.add_argument(
        "--etopo",
        type=Path,
        default=None,
        help="Optional ETOPO1 NetCDF path to embed kr_invariants_v2 into static grid files",
    )
    ap.add_argument(
        "--dem",
        type=Path,
        default=None,
        help="Optional 90m local DEM path (used alongside --etopo if rasterio is installed)",
    )
    ap.add_argument(
        "--invariants-dir",
        type=Path,
        default=None,
        help="Optional directory containing prebuilt kr_invariants_v2_<grid>.npz files",
    )
    ap.add_argument(
        "--hsr-dir",
        type=Path,
        nargs="+",
        default=None,
        help="Fallback HSR root directory/directories when not embedded per episode",
    )
    ap.add_argument(
        "--cmx-dir",
        type=Path,
        nargs="+",
        default=None,
        help="Fallback CMX root directory/directories when not embedded per episode",
    )
    ap.add_argument(
        "--sat-root",
        type=Path,
        nargs="+",
        default=None,
        help="Fallback GK2A satellite root directory/directories",
    )
    ap.add_argument(
        "--lightning-dir",
        type=Path,
        nargs="+",
        default=None,
        help="Fallback KMA lightning directory/directories",
    )
    return ap.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        raw_episodes = payload["episodes"]
        scan_params = payload.get("scan_params", {})
    else:
        raw_episodes = payload
        scan_params = {}
    fallback_hsr = args.hsr_dir or scan_params.get("hsr_root")
    episodes = [
        EpisodeRawSpec.from_dict(
            item,
            hsr_dir=fallback_hsr,
            cmx_dir=args.cmx_dir,
            sat_roots=args.sat_root,
            lightning_paths=args.lightning_dir,
            allow_hourly_sat_years=scan_params.get("allow_hourly_sat_years"),
        )
        for item in raw_episodes
    ]

    summary = build_dual_resolution_shards(
        episodes,
        args.out_dir,
        two_km_mode=args.two_km_mode,
        episodes_per_shard=args.episodes_per_shard,
        zstd_level=args.zstd_level,
        configs_dir=args.configs_dir,
        radar_sampling=args.radar_sampling,
        glm_scale=args.glm_scale,
        glm_offset_min=args.glm_offset_min,
        etopo_path=args.etopo,
        dem_path=args.dem,
        invariants_dir=args.invariants_dir,
    )
    m3 = summary["resolutions"]["3km"]["manifest"]
    m2 = summary["resolutions"]["2km"]["manifest"]
    print(
        f"Built shards ({summary['zstd_backend']}): "
        f"3km={m3['n_episodes']} eps in {m3['n_shards']} shards ({m3['shape']}), "
        f"2km={m2['n_episodes']} eps in {m2['n_shards']} shards ({m2['shape']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
