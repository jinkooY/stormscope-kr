"""CLI entrypoint for SQLite-resumable safe KMA API backfill (KEY1/KEY2 only)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from stormscope_kr.contracts import validate_backfill_key_slot
from stormscope_kr.data.kma_backfill import (
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_SAT_INTERVAL_S,
    SafeKmaBackfiller,
    BackfillConfig,
    load_backfill_credentials,
    redact_secrets,
)


def _load_manifest(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        episodes = [json.loads(line) for line in text.splitlines() if line.strip()]
        return {"episodes": episodes}
    data = json.loads(text)
    if not isinstance(data, dict) or "episodes" not in data:
        raise ValueError(f"Invalid manifest format in {path}: expected JSON object with 'episodes'.")
    return data


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Execute SQLite-resumable KMA API backfill from a manifest using ONLY "
            "personal key slots 1 and 2 (never live slot 3)."
        )
    )
    ap.add_argument("--manifest", type=Path, required=True, help="Path to manifest .json or .jsonl.")
    ap.add_argument("--out-root", type=Path, required=True, help="Destination root for backfilled files.")
    ap.add_argument(
        "--state-db",
        type=Path,
        default=None,
        help="SQLite state DB path (default: <out-root>/backfill_state.sqlite).",
    )
    ap.add_argument(
        "--slots",
        type=int,
        nargs="+",
        default=[2, 1],
        help="Ordered KMA API key slots to use (only 1 and/or 2 allowed; default: 2 1).",
    )
    ap.add_argument("--env-file", type=Path, default=None, help="Optional .env file for API keys.")
    ap.add_argument(
        "--sat-interval",
        type=float,
        default=DEFAULT_SAT_INTERVAL_S,
        help="Minimum spacing in seconds between sat_file_down2.php calls (>= 5.0).",
    )
    ap.add_argument(
        "--daily-cap-gb",
        type=float,
        default=4.5,
        help="Daily transfer cap per key in decimal GB (<= 4.5).",
    )
    ap.add_argument(
        "--cooldown-min",
        type=float,
        default=DEFAULT_COOLDOWN_SECONDS / 60.0,
        help="Cooldown duration in minutes after HTTP 429 (>= 30.0).",
    )
    ap.add_argument(
        "--max-requests",
        type=int,
        default=None,
        help="Optional cap on HTTP requests during this invocation.",
    )
    ap.add_argument(
        "--include-failed",
        action="store_true",
        help="Also retry previously failed tasks from the SQLite queue.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan tasks and count night/existing skips without HTTP calls or DB writes.",
    )
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)

    validated_slots = tuple(validate_backfill_key_slot(s) for s in args.slots)
    state_db = args.state_db or (args.out_root / "backfill_state.sqlite")
    daily_byte_cap = int(round(args.daily_cap_gb * 1_000_000_000))
    cooldown_seconds = int(round(args.cooldown_min * 60.0))

    cfg = BackfillConfig(
        out_root=args.out_root,
        state_db_path=state_db,
        slots=validated_slots,
        sat_interval_s=args.sat_interval,
        cooldown_seconds=cooldown_seconds,
        daily_byte_cap=daily_byte_cap,
    )

    manifest = _load_manifest(args.manifest)
    try:
        creds = load_backfill_credentials(
            validated_slots,
            env_file=args.env_file,
            allow_missing=args.dry_run,
        )
    except Exception as exc:
        print(f"Credential error: {redact_secrets(str(exc))}", file=sys.stderr)
        return 2

    runner = SafeKmaBackfiller(cfg, creds, dry_run=args.dry_run)
    try:
        summary = runner.run_manifest(
            manifest,
            dry_run=args.dry_run,
            max_requests=args.max_requests,
            include_failed=args.include_failed,
        )
    finally:
        runner.close()

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
