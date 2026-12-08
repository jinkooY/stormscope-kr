"""Resumable supervisor daemon for Tier S KMA backfill -> dual-res shard build -> Google Drive sync."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from stormscope_kr.contracts import validate_backfill_key_slot
from stormscope_kr.data.kma_backfill import (
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_SAT_INTERVAL_S,
    KST,
    BackfillConfig,
    SafeKmaBackfiller,
    load_backfill_credentials,
    redact_secrets,
)
from stormscope_kr.data.shard_builder import EpisodeRawSpec, build_dual_resolution_shards

log = logging.getLogger("stormscope_kr.tier_s_daemon")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _requeue_transient_failures(state_db: Path, *, max_attempts: int = 10) -> int:
    """Re-queue transient HTTP 5xx/timeout failures, skipping permanent Invalid payload responses."""
    import sqlite3

    if not state_db.is_file():
        return 0
    conn = sqlite3.connect(str(state_db), timeout=30.0)
    try:
        with conn:
            cur = conn.execute(
                """
                UPDATE tasks
                SET status = 'pending'
                WHERE status = 'failed'
                  AND attempts < ?
                  AND (last_error IS NULL OR last_error NOT LIKE 'Invalid % payload%')
                """,
                (max_attempts,),
            )
            return int(cur.rowcount)
    finally:
        conn.close()


def _parse_iso_utc(raw: str) -> datetime:
    return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).astimezone(timezone.utc)


def _episode_bounds_utc(ep: dict[str, Any]) -> tuple[datetime, datetime] | None:
    if ep.get("start_utc") and ep.get("end_utc"):
        return _parse_iso_utc(str(ep["start_utc"])), _parse_iso_utc(str(ep["end_utc"]))
    times = ep.get("times_utc")
    if isinstance(times, list) and len(times) >= 3:
        parsed = [_parse_iso_utc(str(t)) for t in times]
        return min(parsed), max(parsed)
    return None


def _find_ready_episode_dicts(
    manifest: dict[str, Any],
    state_db: Path,
    *,
    allow_isolated_gk2a_wol_gap: bool = True,
) -> list[dict[str, Any]]:
    """Return episode dicts ready for sharding.

    Radar (``cmx``) and ``lightning`` tasks must be 100% done. When
    ``allow_isolated_gk2a_wol_gap`` is True, an episode whose only remaining
    non-done tasks are permanent ``Invalid gk2a payload`` failures at a single
    strictly interior timestamp (both ``t-10m`` and ``t+10m`` present) is also
    admitted so ``shard_builder`` can linearly interpolate that isolated WOL frame.
    """
    import sqlite3

    if not state_db.is_file():
        return []
    done_statuses = {"completed", "skipped_night_zero", "skipped_existing"}
    conn = sqlite3.connect(f"file:{state_db}?mode=ro", uri=True)
    try:
        state_by_key = {
            str(k): (str(s), str(err or ""))
            for k, s, err in conn.execute("SELECT task_key, status, last_error FROM tasks")
        }
    finally:
        conn.close()

    ready: list[dict[str, Any]] = []
    for ep in manifest.get("episodes", []):
        inv = ep.get("missing_inventory", {}) or {}
        strict_keys: list[str] = []
        for ts_iso in inv.get("cmx", []):
            norm = _parse_iso_utc(str(ts_iso)).isoformat().replace("+00:00", "Z")
            strict_keys.append(f"cmx:CMX:{norm}")
        for ts_iso in inv.get("lightning", []):
            norm = _parse_iso_utc(str(ts_iso)).isoformat().replace("+00:00", "Z")
            strict_keys.append(f"lightning:LGT:{norm}")

        if not all(state_by_key.get(k, ("", ""))[0] in done_statuses for k in strict_keys):
            continue

        non_done_gk2a: list[tuple[datetime, str, str]] = []
        for item in inv.get("gk2a", []):
            dt = _parse_iso_utc(str(item["timestamp_utc"]))
            norm = dt.isoformat().replace("+00:00", "Z")
            key = f"gk2a:{str(item['channel']).strip().upper()}:{norm}"
            st, err = state_by_key.get(key, ("", ""))
            if st not in done_statuses:
                non_done_gk2a.append((dt, st, err))

        if not non_done_gk2a:
            ready.append(ep)
            continue

        if not allow_isolated_gk2a_wol_gap:
            continue

        # Admit ONLY if all non-done GK2A tasks are permanent Invalid payload gaps at
        # one strictly interior timestamp so ±10 min linear interpolation is valid.
        if not all(st == "failed" and err.startswith("Invalid gk2a payload") for _, st, err in non_done_gk2a):
            continue
        gap_times = sorted({dt for dt, _, _ in non_done_gk2a})
        if len(gap_times) != 1:
            continue
        bounds = _episode_bounds_utc(ep)
        if bounds is None:
            continue
        t_start, t_end = bounds
        t_gap = gap_times[0]
        if t_start < t_gap < t_end:
            ready.append(ep)
    return ready


def _next_kst_midnight_sleep_seconds(now_utc: datetime) -> float:
    now_kst = now_utc.astimezone(KST)
    next_day = (now_kst + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    return max(60.0, (next_day - now_kst).total_seconds())


def _earliest_cooldown_sleep_seconds(state_db: Path, now_utc: datetime) -> float | None:
    import sqlite3

    if not state_db.is_file():
        return None
    conn = sqlite3.connect(f"file:{state_db}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT cooldown_until_utc FROM group_state WHERE cooldown_until_utc IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()
    future_waits: list[float] = []
    for (raw_iso,) in rows:
        dt = datetime.fromisoformat(str(raw_iso).replace("Z", "+00:00")).astimezone(timezone.utc)
        delta = (dt - now_utc).total_seconds()
        if delta > 0:
            future_waits.append(delta)
    return (min(future_waits) + 5.0) if future_waits else None


def _build_and_sync_shards(
    ready_eps: list[dict[str, Any]],
    *,
    nas_root: Path,
    backfill_root: Path,
    shards_out: Path,
    two_km_mode: str,
    episodes_per_shard: int,
    invariants_dir: Path | None,
    rclone_dest: str | None,
) -> dict[str, Any]:
    specs = [
        EpisodeRawSpec.from_dict(
            ep,
            hsr_dir=nas_root / "radar_bin",
            cmx_dir=[nas_root / "radar_vert" / "cmx", backfill_root / "nas" / "radar_vert" / "cmx"],
            sat_roots=[nas_root / "sat_nc", backfill_root / "sat_api"],
            lightning_dir=backfill_root / "lightning",
        )
        for ep in ready_eps
    ]
    summary = build_dual_resolution_shards(
        specs,
        shards_out,
        two_km_mode=two_km_mode,
        episodes_per_shard=episodes_per_shard,
        invariants_dir=invariants_dir,
    )
    if rclone_dest:
        rclone_bin = shutil.which("rclone") or str(Path.home() / ".local" / "bin" / "rclone")
        cmd = [
            rclone_bin,
            "copy",
            str(shards_out),
            rclone_dest,
            "--transfers",
            "4",
            "--create-empty-src-dirs",
        ]
        log.info("Syncing %d episodes in shards to %s", len(ready_eps), rclone_dest)
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        summary["rclone_returncode"] = res.returncode
        if res.returncode != 0:
            log.warning("rclone sync failed (rc=%s): %s", res.returncode, res.stderr.strip()[:500])
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tier S resumable backfill + auto-shard/upload daemon.")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--nas-root", type=Path, required=True)
    ap.add_argument("--backfill-root", type=Path, required=True)
    ap.add_argument("--shards-out", type=Path, required=True)
    ap.add_argument("--env-file", type=Path, required=True)
    ap.add_argument("--slots", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--sat-interval", type=float, default=max(6.5, DEFAULT_SAT_INTERVAL_S))
    ap.add_argument("--cmx-interval", type=float, default=2.5)
    ap.add_argument("--timeout", type=float, default=25.0)
    ap.add_argument("--parallel-workers", type=int, default=1)
    ap.add_argument("--daily-cap-gb", type=float, default=4.5)
    ap.add_argument("--slot1-daily-cap-gb", type=float, default=10.0)
    ap.add_argument("--cooldown-min", type=float, default=DEFAULT_COOLDOWN_SECONDS / 60.0)
    ap.add_argument("--batch-requests", type=int, default=200)
    ap.add_argument("--shard-batch-episodes", type=int, default=50)
    ap.add_argument("--episodes-per-shard", type=int, default=50)
    ap.add_argument("--two-km-mode", choices=("compact", "full"), default="compact")
    ap.add_argument("--invariants-dir", type=Path, default=None)
    ap.add_argument("--rclone-dest", type=str, default=None)
    ap.add_argument("--once", action="store_true", help="Run a single batch and exit (for smoke tests).")
    return ap.parse_args(argv)


def _uncapped_slot_wait_seconds(
    state_db: Path, now_utc: datetime, slot_caps: dict[int, int]
) -> float | None:
    """Wait until a slot that still has daily budget leaves its 429 cooldown.

    The backfiller labels a task ``deferred_daily_cap`` whenever ANY slot it tried was capped, even
    if another slot was merely cooling down after a 429. Returns None when every slot really is at its
    daily cap (sleep until KST midnight); otherwise the seconds until the earliest cooldown of an
    under-cap slot ends (60 s minimum, so a stale/absent cooldown just triggers a quick retry).
    """
    import sqlite3

    if not state_db.is_file():
        return None
    usage_date = now_utc.astimezone(KST).strftime("%Y-%m-%d")
    conn = sqlite3.connect(f"file:{state_db}?mode=ro", uri=True)
    try:
        used = dict(
            conn.execute(
                "SELECT key_slot, bytes_transferred FROM daily_usage WHERE usage_date = ?", (usage_date,)
            ).fetchall()
        )
        open_slots = [s for s, cap in slot_caps.items() if int(used.get(s, 0)) < int(cap)]
        if not open_slots:
            return None
        marks = ",".join("?" * len(open_slots))
        rows = conn.execute(
            f"SELECT cooldown_until_utc FROM group_state "
            f"WHERE cooldown_until_utc IS NOT NULL AND key_slot IN ({marks})",
            open_slots,
        ).fetchall()
    finally:
        conn.close()
    waits = []
    for (raw_iso,) in rows:
        dt = datetime.fromisoformat(str(raw_iso).replace("Z", "+00:00")).astimezone(timezone.utc)
        delta = (dt - now_utc).total_seconds()
        if delta > 0:
            waits.append(delta)
    return max(60.0, min(waits) + 5.0) if waits else 60.0


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    validated_slots = tuple(validate_backfill_key_slot(s) for s in args.slots)
    state_db = args.backfill_root / "backfill_state.sqlite"
    status_json = args.backfill_root / "daemon_status.json"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    total_episodes = len(manifest.get("episodes", []))
    creds = load_backfill_credentials(validated_slots, env_file=args.env_file, allow_missing=False)
    cfg = BackfillConfig(
        out_root=args.backfill_root,
        state_db_path=state_db,
        slots=validated_slots,
        sat_interval_s=args.sat_interval,
        cmx_interval_s=args.cmx_interval,
        timeout_s=args.timeout,
        parallel_workers=args.parallel_workers,
        cooldown_seconds=int(round(args.cooldown_min * 60.0)),
        daily_byte_cap=int(round(args.daily_cap_gb * 1_000_000_000)),
        daily_byte_cap_by_slot={1: int(round(args.slot1_daily_cap_gb * 1_000_000_000))},
    )

    last_sharded_count = 0
    existing_3km = args.shards_out / "3km" / "manifest.json"
    if existing_3km.is_file():
        try:
            last_sharded_count = int(json.loads(existing_3km.read_text(encoding="utf-8")).get("n_episodes", 0))
        except Exception:
            last_sharded_count = 0

    while True:
        runner = SafeKmaBackfiller(cfg, creds, dry_run=False)
        try:
            summary = runner.run_manifest(
                manifest,
                dry_run=False,
                max_requests=args.batch_requests,
                include_failed=False,
            )
        finally:
            runner.close()

        requeued = _requeue_transient_failures(state_db, max_attempts=10)
        ready_eps = _find_ready_episode_dicts(manifest, state_db)
        store_summary = summary.get("store_summary", {})
        pending_count = int(store_summary.get("pending", 0)) + requeued
        cd_count = int(store_summary.get("deferred_cooldown", 0))
        cap_count = int(store_summary.get("deferred_daily_cap", 0))
        failed_count = max(0, int(store_summary.get("failed", 0)) - requeued)
        all_done = pending_count == 0 and cd_count == 0 and cap_count == 0

        should_shard = len(ready_eps) > last_sharded_count and (
            all_done
            or (len(ready_eps) - last_sharded_count) >= args.shard_batch_episodes
            or len(ready_eps) >= total_episodes
        )
        shard_summary: dict[str, Any] | None = None
        if should_shard and ready_eps:
            shard_summary = _build_and_sync_shards(
                ready_eps,
                nas_root=args.nas_root,
                backfill_root=args.backfill_root,
                shards_out=args.shards_out,
                two_km_mode=args.two_km_mode,
                episodes_per_shard=args.episodes_per_shard,
                invariants_dir=args.invariants_dir,
                rclone_dest=args.rclone_dest,
            )
            last_sharded_count = len(ready_eps)

        _atomic_write_json(
            status_json,
            {
                "updated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "updated_kst": datetime.now(KST).isoformat(),
                "last_batch": summary,
                "ready_episodes": len(ready_eps),
                "total_episodes": total_episodes,
                "sharded_episodes": last_sharded_count,
                "last_shard_build": shard_summary,
                "all_done": all_done,
                "failed_count": failed_count,
            },
        )
        log.info(
            "Batch done: req=%s ok=%s ready_eps=%d/%d store=%s",
            summary.get("requests_sent"),
            summary.get("completed"),
            len(ready_eps),
            total_episodes,
            redact_secrets(json.dumps(store_summary)),
        )

        if args.once or all_done:
            break

        now_utc = datetime.now(timezone.utc)
        if summary.get("requests_sent", 0) == 0:
            if cd_count > 0:
                cd_wait = _earliest_cooldown_sleep_seconds(state_db, now_utc) or 1805.0
                log.info("All actionable tasks in cooldown; sleeping %.0fs", cd_wait)
                time.sleep(min(cd_wait, 1860.0))
            elif cap_count > 0:
                slot_caps = {s: cfg.daily_cap_for_slot(s) for s in validated_slots}
                open_wait = _uncapped_slot_wait_seconds(state_db, now_utc, slot_caps)
                if open_wait is not None:
                    log.info(
                        "Some slots capped, others in 429 cooldown; sleeping %.0fs until a slot reopens",
                        open_wait,
                    )
                    time.sleep(min(open_wait, 1860.0))
                else:
                    cap_wait = _next_kst_midnight_sleep_seconds(now_utc)
                    log.info("Daily cap reached on all slots; sleeping %.0fs until 00:05 KST", cap_wait)
                    time.sleep(min(cap_wait, 3600.0))
            else:
                time.sleep(30.0)
        else:
            time.sleep(1.0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
