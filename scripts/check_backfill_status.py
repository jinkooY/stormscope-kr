"""Safe status reporter for StormScope-KR SQLite backfill & dual-res shard generation."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from stormscope_kr.data.kma_backfill import KST, redact_secrets, tasks_from_manifest


def _load_manifest(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return {"episodes": [json.loads(ln) for ln in text.splitlines() if ln.strip()]}
    return json.loads(text)


def inspect_backfill_status(
    manifest_path: Path,
    state_db_path: Path,
    *,
    shards_dir: Path | None = None,
) -> dict[str, Any]:
    """Summarize task completion, per-slot daily usage, cooldowns, and episode readiness."""
    manifest = _load_manifest(manifest_path)
    episodes = manifest.get("episodes", [])
    tasks = tasks_from_manifest(manifest)

    # Map each unique task_key to its status in SQLite (or pending if not yet enqueued)
    status_by_key: dict[str, str] = {}
    daily_rows: list[dict[str, Any]] = []
    cooldown_rows: list[dict[str, Any]] = []
    recent_errors: list[str] = []

    if state_db_path.is_file():
        conn = sqlite3.connect(f"file:{state_db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            for row in conn.execute("SELECT task_key, status FROM tasks"):
                status_by_key[str(row["task_key"])] = str(row["status"])
            for row in conn.execute(
                "SELECT usage_date, key_slot, bytes_transferred, request_count "
                "FROM daily_usage ORDER BY usage_date DESC, key_slot ASC LIMIT 10"
            ):
                slot = int(row["key_slot"])
                if slot not in (1, 2):
                    continue
                daily_rows.append(
                    {
                        "usage_date_kst": str(row["usage_date"]),
                        "slot": slot,
                        "gb_transferred": round(int(row["bytes_transferred"]) / 1e9, 4),
                        "request_count": int(row["request_count"]),
                    }
                )
            for row in conn.execute(
                "SELECT key_slot, api_group, cooldown_until_utc, last_status "
                "FROM group_state ORDER BY key_slot, api_group"
            ):
                slot = int(row["key_slot"])
                if slot not in (1, 2):
                    continue
                cooldown_rows.append(
                    {
                        "slot": slot,
                        "api_group": str(row["api_group"]),
                        "cooldown_until_utc": row["cooldown_until_utc"],
                        "last_status": row["last_status"],
                    }
                )
            for row in conn.execute(
                "SELECT task_key, status, last_error, updated_utc FROM tasks "
                "WHERE status IN ('failed', 'deferred_cooldown', 'deferred_daily_cap') "
                "ORDER BY updated_utc DESC LIMIT 5"
            ):
                err = redact_secrets(str(row["last_error"] or ""))
                recent_errors.append(
                    f"{row['updated_utc']} {row['task_key']} [{row['status']}]: {err}"
                )
        finally:
            conn.close()

    done_statuses = {"completed", "skipped_night_zero", "skipped_existing"}
    task_counts: Counter[str] = Counter()
    for t in tasks:
        st = status_by_key.get(t.task_key, "not_enqueued")
        task_counts[st] += 1

    # Episode-level readiness
    ready_episode_ids: list[str] = []
    for ep in episodes:
        ep_id = str(ep.get("episode_id", ""))
        inv = ep.get("missing_inventory", {}) or {}
        ep_keys: list[str] = []
        for ts_iso in inv.get("cmx", []):
            norm = (
                datetime.fromisoformat(str(ts_iso).replace("Z", "+00:00"))
                .astimezone(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )
            ep_keys.append(f"cmx:CMX:{norm}")
        for item in inv.get("gk2a", []):
            norm = (
                datetime.fromisoformat(str(item["timestamp_utc"]).replace("Z", "+00:00"))
                .astimezone(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )
            ep_keys.append(f"gk2a:{str(item['channel']).strip().upper()}:{norm}")
        for ts_iso in inv.get("lightning", []):
            norm = (
                datetime.fromisoformat(str(ts_iso).replace("Z", "+00:00"))
                .astimezone(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )
            ep_keys.append(f"lightning:LGT:{norm}")

        if all(status_by_key.get(k) in done_statuses for k in ep_keys):
            ready_episode_ids.append(ep_id)

    total_tasks = len(tasks)
    done_tasks = sum(task_counts[s] for s in done_statuses)
    report: dict[str, Any] = {
        "checked_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "checked_kst": datetime.now(KST).isoformat(),
        "manifest_episodes": len(episodes),
        "episodes_backfill_complete": len(ready_episode_ids),
        "unique_tasks_total": total_tasks,
        "unique_tasks_done": done_tasks,
        "completion_pct": round(100.0 * done_tasks / max(1, total_tasks), 2),
        "task_status_counts": dict(sorted(task_counts.items())),
        "daily_usage": daily_rows,
        "group_state": cooldown_rows,
        "recent_non_ok": recent_errors,
    }

    if shards_dir is not None:
        shard_info: dict[str, Any] = {"dir": str(shards_dir), "exists": shards_dir.is_dir()}
        for res in ("3km", "2km"):
            m_path = shards_dir / res / "manifest.json"
            if m_path.is_file():
                m_data = json.loads(m_path.read_text(encoding="utf-8"))
                shard_info[res] = {
                    "n_episodes": m_data.get("n_episodes"),
                    "n_shards": m_data.get("n_shards"),
                    "shape": m_data.get("shape"),
                }
        report["shards"] = shard_info

    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Inspect StormScope-KR KMA backfill SQLite progress safely.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--state-db", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = inspect_backfill_status(
        args.manifest, args.state_db, shards_dir=args.shards_dir
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
