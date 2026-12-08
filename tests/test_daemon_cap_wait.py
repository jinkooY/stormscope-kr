"""The daemon must not sleep for an hour when one slot is capped and the other is only in 429 cooldown."""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_tier_s_daemon import _uncapped_slot_wait_seconds  # noqa: E402

NOW = datetime(2026, 12, 1, 5, 16, 18, tzinfo=timezone.utc)  # 14:16 KST
CAPS = {1: 20_000_000_000, 2: 4_000_000_000}


def _db(tmp_path: Path, usage: dict[int, int], cooldowns: dict[tuple[int, str], datetime | None]) -> Path:
    db = tmp_path / "state.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE daily_usage (usage_date TEXT, key_slot INTEGER, bytes_transferred INTEGER, request_count INTEGER)")
    conn.execute("CREATE TABLE group_state (key_slot INTEGER, api_group TEXT, cooldown_until_utc TEXT, last_request_utc TEXT, last_status INTEGER)")
    for slot, used in usage.items():
        conn.execute("INSERT INTO daily_usage VALUES ('2026-12-01', ?, ?, 0)", (slot, used))
    conn.execute("INSERT INTO daily_usage VALUES ('2026-11-30', 1, 99000000000, 0)")  # other day ignored
    for (slot, group), until in cooldowns.items():
        iso = None if until is None else until.isoformat().replace("+00:00", "Z")
        conn.execute("INSERT INTO group_state VALUES (?, ?, ?, NULL, 429)", (slot, group, iso))
    conn.commit()
    conn.close()
    return db


def test_capped_plus_cooling_waits_for_cooldown_not_midnight(tmp_path):
    db = _db(
        tmp_path,
        {1: 10_490_000_000, 2: 4_000_000_000},
        {
            (1, "gk2a"): NOW + timedelta(minutes=24),
            (1, "cmx"): NOW + timedelta(minutes=30),
            (2, "cmx"): NOW + timedelta(minutes=5),  # capped slot: must be ignored
        },
    )
    wait = _uncapped_slot_wait_seconds(db, NOW, CAPS)
    assert wait is not None
    assert abs(wait - (24 * 60 + 5)) < 1


def test_all_slots_capped_returns_none(tmp_path):
    db = _db(tmp_path, {1: 20_000_000_000, 2: 4_100_000_000}, {(1, "cmx"): NOW + timedelta(minutes=10)})
    assert _uncapped_slot_wait_seconds(db, NOW, CAPS) is None


def test_open_slot_without_active_cooldown_retries_soon(tmp_path):
    db = _db(tmp_path, {2: 4_000_000_000}, {(1, "gk2a"): NOW - timedelta(minutes=1), (1, "cmx"): None})
    assert _uncapped_slot_wait_seconds(db, NOW, CAPS) == 60.0


def test_missing_db_returns_none(tmp_path):
    assert _uncapped_slot_wait_seconds(tmp_path / "nope.sqlite", NOW, CAPS) is None
