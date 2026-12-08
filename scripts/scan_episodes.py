"""CLI entrypoint for NAS HSR episode scanning and stratified manifest generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from stormscope_kr.config import load_config
from stormscope_kr.data.nas_scanner import (
    DEFAULT_ALLOWED_YEARS,
    ScanConfig,
    build_manifest,
    candidate_from_dict,
    write_manifest_json,
    write_manifest_jsonl,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Scan KMA HSR radar archives across 2021/2022/2025.01~08, assign anti-leakage "
            "splits, and produce a stratified 4-regime (45/25/20/10%) episode manifest."
        )
    )
    ap.add_argument(
        "--nas-root",
        type=Path,
        default=None,
        help="Root of NAS KMA archive (containing radar_bin/, radar_vert/cmx/, sat_nc/).",
    )
    ap.add_argument(
        "--hsr-root",
        type=Path,
        default=None,
        help="Explicit HSR radar directory (overrides --nas-root/radar_bin).",
    )
    ap.add_argument("--cmx-root", type=Path, default=None, help="Optional CMX radar directory.")
    ap.add_argument("--sat-root", type=Path, default=None, help="Optional GK2A sat_nc directory.")
    ap.add_argument(
        "--lightning-root",
        type=Path,
        default=None,
        help="Optional local lightning JSON directory.",
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional experiment YAML config (e.g. configs/kr_3km.yaml).",
    )
    ap.add_argument(
        "--target-count",
        type=int,
        default=None,
        help="Number of episodes to sample (defaults to config pilot_episodes or 150).",
    )
    ap.add_argument("--seed", type=int, default=42, help="Deterministic sampling RNG seed.")
    ap.add_argument(
        "--min-completeness",
        type=float,
        default=0.90,
        help="Minimum fraction of expected HSR frames per 4h episode (default 0.90).",
    )
    ap.add_argument(
        "--years",
        type=str,
        default=",".join(str(y) for y in DEFAULT_ALLOWED_YEARS),
        help="Comma-separated years to include (default: 2021,2022,2025).",
    )
    ap.add_argument(
        "--anchor-step-min",
        type=int,
        default=60,
        help="Candidate start alignment stride in minutes (default: 60).",
    )
    ap.add_argument(
        "--no-rebalance",
        action="store_true",
        help="Do not backfill stratum shortfalls from other regimes.",
    )
    ap.add_argument(
        "--lazy-nas",
        action="store_true",
        help="Use CIFS-fast lazy HSR sampling and on-demand CMX/GK2A month inventory.",
    )
    ap.add_argument(
        "--hsr-frame-stride",
        type=int,
        default=6,
        help="Frame stride for --lazy-nas HSR regime evaluation (default: 6 -> 5 frames/4h).",
    )
    ap.add_argument(
        "--max-lazy-candidates",
        type=int,
        default=1800,
        help="Maximum candidate windows to evaluate in --lazy-nas mode (default: 1800).",
    )
    ap.add_argument(
        "--candidates-cache",
        type=Path,
        default=None,
        help="Optional JSON cache path for evaluated lazy-NAS candidates.",
    )
    ap.add_argument(
        "--include-manifest",
        type=Path,
        default=None,
        help="Optional prior manifest JSON whose episodes must be included as a strict subset.",
    )
    ap.add_argument(
        "--min-val",
        type=int,
        default=0,
        help="Minimum number of val-split episodes to target during sampling.",
    )
    ap.add_argument(
        "--min-test",
        type=int,
        default=0,
        help="Minimum number of test-split episodes to target during sampling.",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output manifest JSON path.")
    ap.add_argument("--out-jsonl", type=Path, default=None, help="Optional output manifest JSONL path.")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and print summary JSON without writing manifest files.",
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if args.nas_root is None and args.hsr_root is None:
        print("Error: either --nas-root or --hsr-root must be provided.", file=sys.stderr)
        return 2

    episode_hours = 4
    cadence_min = 10
    allow_hourly = False
    target_count = args.target_count

    if args.config is not None:
        exp_cfg = load_config(args.config)
        episode_hours = exp_cfg.data.episode_hours
        cadence_min = exp_cfg.data.cadence_min
        allow_hourly = exp_cfg.data.allow_hourly_sat_years
        if target_count is None:
            target_count = exp_cfg.data.pilot_episodes

    if target_count is None:
        target_count = 150

    allowed_years = tuple(
        int(part.strip()) for part in args.years.split(",") if part.strip()
    )

    if args.nas_root is not None:
        base_cfg = ScanConfig.from_nas_root(
            args.nas_root,
            episode_hours=episode_hours,
            cadence_min=cadence_min,
            min_hsr_completeness=args.min_completeness,
            allowed_years=allowed_years,
            allow_hourly_sat_years=allow_hourly,
            anchor_step_min=args.anchor_step_min,
        )
        scan_cfg = ScanConfig(
            hsr_root=args.hsr_root or base_cfg.hsr_root,
            cmx_root=args.cmx_root or base_cfg.cmx_root,
            sat_root=args.sat_root or base_cfg.sat_root,
            lightning_root=args.lightning_root,
            episode_hours=episode_hours,
            cadence_min=cadence_min,
            min_hsr_completeness=args.min_completeness,
            allowed_years=allowed_years,
            allow_hourly_sat_years=allow_hourly,
            anchor_step_min=args.anchor_step_min,
        )
    else:
        assert args.hsr_root is not None
        scan_cfg = ScanConfig(
            hsr_root=args.hsr_root,
            cmx_root=args.cmx_root,
            sat_root=args.sat_root,
            lightning_root=args.lightning_root,
            episode_hours=episode_hours,
            cadence_min=cadence_min,
            min_hsr_completeness=args.min_completeness,
            allowed_years=allowed_years,
            allow_hourly_sat_years=allow_hourly,
            anchor_step_min=args.anchor_step_min,
        )

    seed_eps = None
    if args.include_manifest is not None:
        prior = json.loads(args.include_manifest.read_text(encoding="utf-8"))
        seed_eps = [candidate_from_dict(ep) for ep in prior.get("episodes", [])]

    min_per_split: dict[str, int] = {}
    if args.min_val > 0:
        min_per_split["val"] = args.min_val
    if args.min_test > 0:
        min_per_split["test"] = args.min_test

    manifest = build_manifest(
        scan_cfg,
        target_count=target_count,
        seed=args.seed,
        allow_shortfall_rebalance=not args.no_rebalance,
        seed_episodes=seed_eps,
        min_per_split=min_per_split or None,
        lazy_nas=args.lazy_nas,
        hsr_frame_stride=args.hsr_frame_stride,
        max_lazy_candidates=args.max_lazy_candidates,
        candidates_cache_path=args.candidates_cache,
    )

    summary = {
        "scan_summary": manifest["scan_summary"],
        "sampling_summary": manifest["sampling_summary"],
    }
    print(json.dumps(summary, indent=2))

    if args.dry_run:
        return 0

    if args.out is not None:
        write_manifest_json(manifest, args.out)
    if args.out_jsonl is not None:
        write_manifest_jsonl(manifest, args.out_jsonl)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
