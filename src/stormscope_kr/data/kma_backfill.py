"""SQLite-backed safe KMA API backfiller using ONLY KEY1/KEY2."""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np

from stormscope_kr.contracts import (
    CMX_HEADER_BYTES,
    RADAR_REF_NX,
    RADAR_REF_NY,
    validate_backfill_key_slot,
)

KST = timezone(timedelta(hours=9))

MIN_SAT_INTERVAL_FLOOR_S: float = 5.0
DEFAULT_SAT_INTERVAL_S: float = 6.0
DEFAULT_COOLDOWN_SECONDS: int = 1800
DEFAULT_DAILY_BYTE_CAP: int = 4_500_000_000  # 4.5 GB / day / key (slot 2 default)
SLOT1_MAX_DAILY_BYTE_CAP: int = 25_000_000_000  # 25.0 GB / day for slot 1 (apihub-pub, user confirmed 20 GB/day)
NIGHT_COS_ZENITH_THRESHOLD: float = -0.05
NIGHT_VISIBLE_CHANNELS: frozenset[str] = frozenset({"VI004", "VI008"})

_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_EXPECTED_CMX_RAW_BYTES = CMX_HEADER_BYTES + 2 * RADAR_REF_NX * RADAR_REF_NY
_QUOTA_TEXT_RE = re.compile(r"(한도|초과|limit|exceed|quota|traffic)", re.IGNORECASE)

_SLOT_ENV_MAP: dict[int, str] = {
    1: "KMA_API_KEY",
    2: "KMA_API_KEY2",
}
_SLOT_HOST_MAP: dict[int, str] = {
    1: "apihub-pub.kma.go.kr",
    2: "apihub.kma.go.kr",
}

_AUTHKEY_RE = re.compile(r"(?i)(authKey\s*[=:]\s*)([^&\s'\"<>]+)")

log = logging.getLogger("stormscope_kr.data.kma_backfill")


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Mask any `authKey=...` query parameters and explicit secret values in text."""
    out = _AUTHKEY_RE.sub(r"\1***", str(text))
    for secret in secrets:
        if secret:
            out = out.replace(secret, "***")
    return out


class SecretRedactingFilter(logging.Filter):
    """Logging filter that guarantees authKey and API secrets are never logged."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s)

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, self._secrets)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a, self._secrets) if isinstance(a, str) else a
                    for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v, self._secrets) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def env_var_for_slot(slot: int | str) -> str:
    """Return the validated env var name for slot 1 or 2 (rejects slot 3)."""
    slot_num = validate_backfill_key_slot(slot)
    return _SLOT_ENV_MAP[slot_num]


def endpoint_url_for_product(slot: int | str, product: str) -> str:
    """Build the KMA API endpoint URL for a product on slot 1 or 2."""
    slot_num = validate_backfill_key_slot(slot, env_var_for_slot(slot))
    host = _SLOT_HOST_MAP[slot_num]
    prod = product.strip().lower()
    if prod == "gk2a":
        return f"https://{host}/api/typ01/url/sat_file_down2.php"
    if prod == "cmx":
        return f"https://{host}/api/typ04/url/rdr_cmp_file.php"
    if prod == "lightning":
        return f"https://{host}/api/typ01/url/lgt_pnt.php"
    raise ValueError(f"Unsupported backfill product {product!r}")


@dataclass(frozen=True)
class KmaKeyCredential:
    """Validated personal backfill API credential (ONLY slot 1 or 2)."""

    slot: int
    env_var_name: str
    secret: str

    def __post_init__(self) -> None:
        validated = validate_backfill_key_slot(self.slot, self.env_var_name)
        expected_env = _SLOT_ENV_MAP[validated]
        if self.env_var_name.strip().upper() != expected_env:
            raise PermissionError(
                f"Slot {validated} must use {expected_env}, got {self.env_var_name!r}."
            )
        if not self.secret.strip():
            raise ValueError(f"API secret for {expected_env} must not be empty.")

    def __repr__(self) -> str:
        return f"KmaKeyCredential(slot={self.slot}, env_var_name={self.env_var_name!r}, secret='***')"


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key_name = k.strip()
        # Safety: never load any KEY3 entry into memory
        if "KEY3" in key_name.upper():
            continue
        values[key_name] = v.split("#", 1)[0].strip().strip('"').strip("'")
    return values


def load_backfill_credentials(
    slots: Sequence[int | str] = (2, 1),
    *,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
    allow_missing: bool = False,
) -> dict[int, KmaKeyCredential]:
    """Load validated KEY1/KEY2 credentials from environ / .env without ever touching KEY3."""
    file_vals = _parse_env_file(env_file) if env_file is not None else {}
    env_src = environ if environ is not None else os.environ

    creds: dict[int, KmaKeyCredential] = {}
    for raw_slot in slots:
        slot_num = validate_backfill_key_slot(raw_slot)
        env_name = _SLOT_ENV_MAP[slot_num]
        validate_backfill_key_slot(slot_num, env_name)
        raw_val = env_src.get(env_name) or file_vals.get(env_name) or ""
        cleaned = raw_val.split("#", 1)[0].strip().strip('"').strip("'")
        if not cleaned:
            if allow_missing:
                continue
            raise ValueError(f"Missing required environment variable {env_name} for slot {slot_num}.")
        creds[slot_num] = KmaKeyCredential(slot=slot_num, env_var_name=env_name, secret=cleaned)
    return creds


def max_domain_cos_zenith(
    timestamp_utc: datetime,
    lat_min: float = 32.0,
    lat_max: float = 40.0,
    lon_min: float = 123.0,
    lon_max: float = 133.0,
) -> float:
    """Compute the maximum cos(solar_zenith_angle) over the Korean target domain."""
    dt = (
        timestamp_utc.replace(tzinfo=timezone.utc)
        if timestamp_utc.tzinfo is None
        else timestamp_utc.astimezone(timezone.utc)
    )
    doy = dt.timetuple().tm_yday
    decl = math.radians(-23.45 * math.cos(math.radians(360.0 / 365.0 * (doy + 10))))
    utc_hours = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    lats = np.linspace(lat_min, lat_max, 9)
    lons = np.linspace(lon_min, lon_max, 11)
    lon_g, lat_g = np.meshgrid(lons, lats)
    ha = np.radians((utc_hours + lon_g / 15.0 - 12.0) * 15.0)
    la = np.radians(lat_g)
    cos_z = np.sin(la) * math.sin(decl) + np.cos(la) * math.cos(decl) * np.cos(ha)
    return float(np.max(np.clip(cos_z, -1.0, 1.0)))


def should_skip_nighttime_visible(
    product: str,
    channel: str,
    timestamp_utc: datetime,
    threshold: float = NIGHT_COS_ZENITH_THRESHOLD,
) -> tuple[bool, float]:
    """Return `(True, cos_zenith)` when a visible GK2A channel should be skipped at night."""
    cos_z = max_domain_cos_zenith(timestamp_utc)
    if product.strip().lower() == "gk2a" and channel.strip().upper() in NIGHT_VISIBLE_CHANNELS:
        return (cos_z <= threshold), cos_z
    return False, cos_z


@dataclass(frozen=True)
class TransportResponse:
    """Normalized HTTP response returned by an HttpTransport."""

    status_code: int
    content: bytes
    headers: Mapping[str, str] = field(default_factory=dict)


class HttpTransport(Protocol):
    """Pluggable HTTP GET interface for live KMA calls or offline test doubles."""

    def get(
        self,
        url: str,
        params: Mapping[str, Any],
        timeout: float,
    ) -> TransportResponse:
        ...


class UrllibTransport:
    """Default stdlib urllib HTTP transport."""

    def get(
        self,
        url: str,
        params: Mapping[str, Any],
        timeout: float,
    ) -> TransportResponse:
        query = urllib.parse.urlencode(params)
        req = urllib.request.Request(
            f"{url}?{query}",
            headers={"User-Agent": "StormScope-KR-Backfill/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                headers = {k: v for k, v in resp.headers.items()}
                return TransportResponse(
                    status_code=int(getattr(resp, "status", 200)),
                    content=resp.read(),
                    headers=headers,
                )
        except urllib.error.HTTPError as exc:
            body = exc.read() if exc.fp is not None else b""
            headers = {k: v for k, v in exc.headers.items()} if exc.headers else {}
            return TransportResponse(status_code=int(exc.code), content=body, headers=headers)


@dataclass(frozen=True)
class BackfillTask:
    """A single atomic file backfill job derived from a manifest."""

    task_key: str
    episode_id: str
    product: str  # "gk2a" | "cmx" | "lightning"
    channel: str  # e.g. "VI004" for gk2a, "CMX" for cmx, "LGT" for lightning
    timestamp_utc: str
    target_relpath: str

    @property
    def dt_utc(self) -> datetime:
        return datetime.fromisoformat(self.timestamp_utc.replace("Z", "+00:00")).astimezone(
            timezone.utc
        )


@dataclass(frozen=True)
class BackfillConfig:
    """Configuration for safe KMA API backfill execution."""

    out_root: Path
    state_db_path: Path
    slots: tuple[int, ...] = (2, 1)
    sat_interval_s: float = DEFAULT_SAT_INTERVAL_S
    cmx_interval_s: float = 1.0
    lightning_interval_s: float = 1.0
    cooldown_seconds: int = DEFAULT_COOLDOWN_SECONDS
    daily_byte_cap: int = DEFAULT_DAILY_BYTE_CAP
    daily_byte_cap_by_slot: Mapping[int, int] | None = None
    timeout_s: float = 60.0
    strict_cmx_size: bool = True
    night_cos_zenith_threshold: float = NIGHT_COS_ZENITH_THRESHOLD
    parallel_workers: int = 1

    def daily_cap_for_slot(self, slot: int) -> int:
        """Return the configured daily byte cap for a validated key slot."""
        slot_num = int(slot)
        if self.daily_byte_cap_by_slot and slot_num in self.daily_byte_cap_by_slot:
            return int(self.daily_byte_cap_by_slot[slot_num])
        return int(self.daily_byte_cap)

    def __post_init__(self) -> None:
        if not self.slots:
            raise ValueError("At least one key slot (1 or 2) must be configured.")
        for s in self.slots:
            validate_backfill_key_slot(s, _SLOT_ENV_MAP.get(int(s), ""))
        if self.sat_interval_s < MIN_SAT_INTERVAL_FLOOR_S:
            raise ValueError(
                f"sat_interval_s={self.sat_interval_s} violates minimum {MIN_SAT_INTERVAL_FLOOR_S}s "
                "spacing rule for sat_file_down2.php."
            )
        if self.cmx_interval_s < 0.0 or self.lightning_interval_s < 0.0:
            raise ValueError("Request spacing intervals must be non-negative.")
        if self.cooldown_seconds < DEFAULT_COOLDOWN_SECONDS:
            raise ValueError(
                f"cooldown_seconds={self.cooldown_seconds} must be >= {DEFAULT_COOLDOWN_SECONDS} (30 min)."
            )
        if self.daily_byte_cap <= 0 or self.daily_byte_cap > DEFAULT_DAILY_BYTE_CAP:
            raise ValueError(
                f"daily_byte_cap={self.daily_byte_cap} must be in (0, {DEFAULT_DAILY_BYTE_CAP}]."
            )
        if self.daily_byte_cap_by_slot is not None:
            for raw_slot, raw_cap in self.daily_byte_cap_by_slot.items():
                slot_num = validate_backfill_key_slot(raw_slot, _SLOT_ENV_MAP.get(int(raw_slot), ""))
                cap_int = int(raw_cap)
                max_cap = SLOT1_MAX_DAILY_BYTE_CAP if slot_num == 1 else DEFAULT_DAILY_BYTE_CAP
                if cap_int <= 0 or cap_int > max_cap:
                    raise ValueError(
                        f"daily_byte_cap_by_slot[{slot_num}]={cap_int} must be in (0, {max_cap}]."
                    )


def _target_relpath(product: str, channel: str, ts_utc: datetime) -> str:
    prod = product.strip().lower()
    if prod == "gk2a":
        ch = channel.strip().upper()
        return f"sat_api/nc/{ch}/{ts_utc:%Y%m%d%H%M}.nc"
    if prod == "cmx":
        ts_kst = ts_utc.astimezone(KST)
        return f"nas/radar_vert/cmx/{ts_kst:%Y}/{ts_kst:%m}/RDR_CMX_{ts_kst:%Y%m%d%H%M}.bin.gz"
    if prod == "lightning":
        ts_kst = ts_utc.astimezone(KST)
        return f"lightning/{ts_kst:%Y%m%d%H%M}.json"
    raise ValueError(f"Unsupported product {product!r}")


def tasks_from_manifest(manifest: Mapping[str, Any]) -> list[BackfillTask]:
    """Extract deduplicated BackfillTask items from a `nas_scanner` manifest."""
    tasks_by_key: dict[str, BackfillTask] = {}
    for ep in manifest.get("episodes", []):
        ep_id = str(ep.get("episode_id", ""))
        inv = ep.get("missing_inventory", {}) or {}

        for ts_iso in inv.get("cmx", []):
            ts_utc = datetime.fromisoformat(str(ts_iso).replace("Z", "+00:00")).astimezone(
                timezone.utc
            )
            norm_iso = ts_utc.isoformat().replace("+00:00", "Z")
            tkey = f"cmx:CMX:{norm_iso}"
            tasks_by_key.setdefault(
                tkey,
                BackfillTask(
                    task_key=tkey,
                    episode_id=ep_id,
                    product="cmx",
                    channel="CMX",
                    timestamp_utc=norm_iso,
                    target_relpath=_target_relpath("cmx", "CMX", ts_utc),
                ),
            )

        for item in inv.get("gk2a", []):
            ch = str(item["channel"]).strip().upper()
            ts_utc = datetime.fromisoformat(
                str(item["timestamp_utc"]).replace("Z", "+00:00")
            ).astimezone(timezone.utc)
            norm_iso = ts_utc.isoformat().replace("+00:00", "Z")
            tkey = f"gk2a:{ch}:{norm_iso}"
            tasks_by_key.setdefault(
                tkey,
                BackfillTask(
                    task_key=tkey,
                    episode_id=ep_id,
                    product="gk2a",
                    channel=ch,
                    timestamp_utc=norm_iso,
                    target_relpath=_target_relpath("gk2a", ch, ts_utc),
                ),
            )

        for ts_iso in inv.get("lightning", []):
            ts_utc = datetime.fromisoformat(str(ts_iso).replace("Z", "+00:00")).astimezone(
                timezone.utc
            )
            norm_iso = ts_utc.isoformat().replace("+00:00", "Z")
            tkey = f"lightning:LGT:{norm_iso}"
            tasks_by_key.setdefault(
                tkey,
                BackfillTask(
                    task_key=tkey,
                    episode_id=ep_id,
                    product="lightning",
                    channel="LGT",
                    timestamp_utc=norm_iso,
                    target_relpath=_target_relpath("lightning", "LGT", ts_utc),
                ),
            )

    return sorted(tasks_by_key.values(), key=lambda t: (t.timestamp_utc, t.product, t.channel))


def _is_quota_exceeded_body(content: bytes) -> bool:
    """Detect KMA HTTP-200 quota/traffic exceeded text error payloads."""
    if not content or len(content) >= 4096:
        return False
    text = content.decode("utf-8", errors="ignore")
    return bool(_QUOTA_TEXT_RE.search(text))


def _validate_payload(product: str, content: bytes, *, strict_cmx_size: bool = True) -> tuple[bool, bytes]:
    """Validate downloaded KMA response bytes and return `(is_valid, bytes_to_write)`."""
    prod = product.strip().lower()
    if prod == "gk2a":
        ok = len(content) >= 1000 and content.startswith(_HDF5_MAGIC)
        return ok, content
    if prod == "cmx":
        if not content.startswith(b"\x1f\x8b"):
            return False, b""
        try:
            raw = gzip.decompress(content)
        except Exception:
            return False, b""
        if strict_cmx_size:
            if len(raw) != _EXPECTED_CMX_RAW_BYTES:
                return False, b""
        elif len(raw) < CMX_HEADER_BYTES:
            return False, b""
        return True, content
    if prod == "lightning":
        text = content.decode("utf-8", errors="replace")
        if "#START7777" not in text:
            return False, b""
        events = []
        for line in text.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 5:
                continue
            try:
                events.append(
                    {
                        "tm": parts[0],
                        "lon": float(parts[1]),
                        "lat": float(parts[2]),
                        "st_ka": float(parts[3]),
                        "type": parts[4],
                        "ht_km": float(parts[5]) if len(parts) > 5 else 0.0,
                    }
                )
            except (ValueError, IndexError):
                continue
        encoded = json.dumps({"events": events}, ensure_ascii=False).encode("utf-8")
        return True, encoded
    return False, b""


class BackfillStateStore:
    """SQLite persistence layer for backfill tasks, 429 cooldowns, and daily byte caps."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS tasks (
                    task_key TEXT PRIMARY KEY,
                    episode_id TEXT NOT NULL,
                    product TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    target_relpath TEXT NOT NULL,
                    status TEXT NOT NULL,
                    key_slot INTEGER,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    bytes_written INTEGER NOT NULL DEFAULT 0,
                    cos_zenith REAL,
                    last_error TEXT,
                    updated_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS group_state (
                    key_slot INTEGER NOT NULL,
                    api_group TEXT NOT NULL,
                    cooldown_until_utc TEXT,
                    last_request_utc TEXT,
                    last_status INTEGER,
                    PRIMARY KEY (key_slot, api_group)
                );
                CREATE TABLE IF NOT EXISTS daily_usage (
                    usage_date TEXT NOT NULL,
                    key_slot INTEGER NOT NULL,
                    bytes_transferred INTEGER NOT NULL DEFAULT 0,
                    request_count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (usage_date, key_slot)
                );
                """
            )

    def close(self) -> None:
        self._conn.close()

    def enqueue_tasks(self, tasks: Sequence[BackfillTask], now_utc: datetime) -> int:
        now_iso = now_utc.isoformat().replace("+00:00", "Z")
        inserted = 0
        with self._conn:
            for t in tasks:
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO tasks (
                        task_key, episode_id, product, channel, timestamp_utc,
                        target_relpath, status, updated_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                    """,
                    (
                        t.task_key,
                        t.episode_id,
                        t.product,
                        t.channel,
                        t.timestamp_utc,
                        t.target_relpath,
                        now_iso,
                    ),
                )
                inserted += cur.rowcount
        return inserted

    def list_actionable_tasks(self, *, include_failed: bool = False) -> list[BackfillTask]:
        statuses = ("pending", "deferred_cooldown", "deferred_daily_cap")
        if include_failed:
            statuses = statuses + ("failed",)
        placeholders = ",".join("?" for _ in statuses)
        rows = self._conn.execute(
            f"""
            SELECT task_key, episode_id, product, channel, timestamp_utc, target_relpath
            FROM tasks
            WHERE status IN ({placeholders})
            ORDER BY timestamp_utc ASC, product ASC, channel ASC
            """,
            statuses,
        ).fetchall()
        return [
            BackfillTask(
                task_key=r["task_key"],
                episode_id=r["episode_id"],
                product=r["product"],
                channel=r["channel"],
                timestamp_utc=r["timestamp_utc"],
                target_relpath=r["target_relpath"],
            )
            for r in rows
        ]

    def update_task(
        self,
        task_key: str,
        *,
        status: str,
        now_utc: datetime,
        key_slot: int | None = None,
        increment_attempts: bool = False,
        bytes_written: int | None = None,
        cos_zenith: float | None = None,
        last_error: str | None = None,
        secrets: Iterable[str] = (),
    ) -> None:
        sanitized_err = redact_secrets(last_error, secrets) if last_error is not None else None
        now_iso = now_utc.isoformat().replace("+00:00", "Z")
        with self._conn:
            self._conn.execute(
                """
                UPDATE tasks
                SET status = ?,
                    key_slot = COALESCE(?, key_slot),
                    attempts = attempts + ?,
                    bytes_written = COALESCE(?, bytes_written),
                    cos_zenith = COALESCE(?, cos_zenith),
                    last_error = ?,
                    updated_utc = ?
                WHERE task_key = ?
                """,
                (
                    status,
                    key_slot,
                    1 if increment_attempts else 0,
                    bytes_written,
                    cos_zenith,
                    sanitized_err,
                    now_iso,
                    task_key,
                ),
            )

    def get_cooldown_until(self, key_slot: int, api_group: str) -> datetime | None:
        validate_backfill_key_slot(key_slot)
        row = self._conn.execute(
            "SELECT cooldown_until_utc FROM group_state WHERE key_slot = ? AND api_group = ?",
            (key_slot, api_group),
        ).fetchone()
        if row is None or not row["cooldown_until_utc"]:
            return None
        return datetime.fromisoformat(row["cooldown_until_utc"].replace("Z", "+00:00")).astimezone(
            timezone.utc
        )

    def set_group_cooldown(
        self,
        key_slot: int,
        api_group: str,
        cooldown_until_utc: datetime,
        now_utc: datetime,
        status_code: int = 429,
    ) -> None:
        validate_backfill_key_slot(key_slot)
        cd_iso = cooldown_until_utc.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        now_iso = now_utc.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO group_state (key_slot, api_group, cooldown_until_utc, last_request_utc, last_status)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key_slot, api_group) DO UPDATE SET
                    cooldown_until_utc = excluded.cooldown_until_utc,
                    last_request_utc = excluded.last_request_utc,
                    last_status = excluded.last_status
                """,
                (key_slot, api_group, cd_iso, now_iso, status_code),
            )

    def record_group_request(
        self, key_slot: int, api_group: str, now_utc: datetime, status_code: int
    ) -> None:
        validate_backfill_key_slot(key_slot)
        now_iso = now_utc.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO group_state (key_slot, api_group, last_request_utc, last_status)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key_slot, api_group) DO UPDATE SET
                    last_request_utc = excluded.last_request_utc,
                    last_status = excluded.last_status
                """,
                (key_slot, api_group, now_iso, status_code),
            )

    def get_daily_usage(self, usage_date: str, key_slot: int) -> tuple[int, int]:
        validate_backfill_key_slot(key_slot)
        row = self._conn.execute(
            "SELECT bytes_transferred, request_count FROM daily_usage WHERE usage_date = ? AND key_slot = ?",
            (usage_date, key_slot),
        ).fetchone()
        if row is None:
            return 0, 0
        return int(row["bytes_transferred"]), int(row["request_count"])

    def add_daily_usage(self, usage_date: str, key_slot: int, num_bytes: int) -> tuple[int, int]:
        validate_backfill_key_slot(key_slot)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO daily_usage (usage_date, key_slot, bytes_transferred, request_count)
                VALUES (?, ?, ?, 1)
                ON CONFLICT(usage_date, key_slot) DO UPDATE SET
                    bytes_transferred = daily_usage.bytes_transferred + excluded.bytes_transferred,
                    request_count = daily_usage.request_count + 1
                """,
                (usage_date, key_slot, max(0, int(num_bytes))),
            )
        return self.get_daily_usage(usage_date, key_slot)

    def status_summary(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM tasks GROUP BY status"
        ).fetchall()
        return {str(r["status"]): int(r["cnt"]) for r in rows}


def _parse_retry_after(headers: Mapping[str, str], now_utc: datetime, floor_seconds: int) -> int:
    raw = ""
    for k, v in headers.items():
        if k.lower() == "retry-after":
            raw = str(v).strip()
            break
    if raw.isascii() and raw.isdecimal():
        return max(floor_seconds, int(raw))
    return floor_seconds


class SafeKmaBackfiller:
    """Rate-limited, SQLite-resumable KMA API backfiller restricted to KEY1/KEY2."""

    def __init__(
        self,
        config: BackfillConfig,
        credentials: Mapping[int, KmaKeyCredential] | None = None,
        *,
        transport: HttpTransport | None = None,
        now_fn: Callable[[], datetime] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        dry_run: bool = False,
    ) -> None:
        self.config = config
        self.credentials: dict[int, KmaKeyCredential] = {}
        if credentials:
            for slot, cred in credentials.items():
                validate_backfill_key_slot(slot, cred.env_var_name)
                self.credentials[int(slot)] = cred
        self.transport = transport or UrllibTransport()
        self.now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self.monotonic_fn = monotonic_fn or time.monotonic
        self.sleep_fn = sleep_fn or time.sleep
        self._store: BackfillStateStore | None = (
            None if (dry_run and not config.state_db_path.exists()) else BackfillStateStore(config.state_db_path)
        )
        self._last_request_mono: dict[tuple[int, str], float] = {}
        self._state_lock = threading.RLock()
        self._secrets = tuple(c.secret for c in self.credentials.values())

        # Ensure module logger redacts any loaded credential secrets
        if not any(isinstance(f, SecretRedactingFilter) for f in log.filters):
            log.addFilter(SecretRedactingFilter(self._secrets))

    @property
    def store(self) -> BackfillStateStore:
        if self._store is None:
            self._store = BackfillStateStore(self.config.state_db_path)
        return self._store

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None

    def _usage_date(self, now_utc: datetime) -> str:
        return now_utc.astimezone(KST).strftime("%Y-%m-%d")

    def _min_interval_for_group(self, api_group: str) -> float:
        if api_group == "gk2a":
            return self.config.sat_interval_s
        if api_group == "cmx":
            return self.config.cmx_interval_s
        return self.config.lightning_interval_s

    def _wait_for_spacing(self, api_group: str, slot: int = 0) -> None:
        min_interval = self._min_interval_for_group(api_group)
        if min_interval <= 0.0:
            return
        key = (int(slot), api_group)
        last_mono = self._last_request_mono.get(key)
        if last_mono is not None:
            elapsed = self.monotonic_fn() - last_mono
            remaining = min_interval - elapsed
            if remaining > 0.0:
                self.sleep_fn(remaining)
        self._last_request_mono[key] = self.monotonic_fn()

    def _select_slot_for_group(
        self, api_group: str, now_utc: datetime
    ) -> tuple[int | None, str | None]:
        """Choose an eligible validated slot (1 or 2) respecting cooldown and daily 4.5GB cap."""
        usage_date = self._usage_date(now_utc)
        saw_cooldown = False
        saw_cap = False
        for slot in self.config.slots:
            validate_backfill_key_slot(slot, _SLOT_ENV_MAP[slot])
            if slot not in self.credentials:
                continue
            cd_until = self.store.get_cooldown_until(slot, api_group)
            if cd_until is not None and now_utc < cd_until:
                saw_cooldown = True
                continue
            used_bytes, _ = self.store.get_daily_usage(usage_date, slot)
            if used_bytes >= self.config.daily_cap_for_slot(slot):
                saw_cap = True
                continue
            return slot, None

        if saw_cooldown and not saw_cap:
            return None, "deferred_cooldown"
        if saw_cap:
            return None, "deferred_daily_cap"
        if saw_cooldown:
            return None, "deferred_cooldown"
        return None, "no_credentials"

    def _request_params(
        self, task: BackfillTask, cred: KmaKeyCredential
    ) -> tuple[str, dict[str, Any]]:
        url = endpoint_url_for_product(cred.slot, task.product)
        dt_utc = task.dt_utc
        if task.product == "gk2a":
            params = {
                "typ": "bin",
                "lvl": "l1b",
                "are": "ko",
                "chn": task.channel.lower(),
                "tm": dt_utc.strftime("%Y%m%d%H%M"),
                "authKey": cred.secret,
            }
            return url, params
        if task.product == "cmx":
            dt_kst = dt_utc.astimezone(KST)
            params = {
                "tm": dt_kst.strftime("%Y%m%d%H%M"),
                "cmp": "cmx",
                "data": "bin",
                "authKey": cred.secret,
            }
            return url, params
        if task.product == "lightning":
            dt_kst = dt_utc.astimezone(KST)
            params = {
                "tm": dt_kst.strftime("%Y%m%d%H%M"),
                "dtm": 30,
                "gc": "T",
                "authKey": cred.secret,
            }
            return url, params
        raise ValueError(f"Unsupported task product: {task.product!r}")

    def run_manifest(
        self,
        manifest: Mapping[str, Any],
        *,
        dry_run: bool = False,
        max_requests: int | None = None,
        include_failed: bool = False,
    ) -> dict[str, Any]:
        """Enqueue missing products from manifest and execute safe backfill."""
        tasks = tasks_from_manifest(manifest)
        if dry_run:
            return self.run_pending(
                dry_run=True,
                max_requests=max_requests,
                include_failed=include_failed,
                enqueued_new=0,
                dry_run_tasks=tasks,
            )
        now_utc = self.now_fn()
        inserted = self.store.enqueue_tasks(tasks, now_utc)
        return self.run_pending(
            dry_run=False,
            max_requests=max_requests,
            include_failed=include_failed,
            enqueued_new=inserted,
        )

    def _execute_task_with_slot_fallback(
        self,
        task: BackfillTask,
        target_path: Path,
        now_utc: datetime,
        stats: dict[str, Any],
        max_requests: int | None,
    ) -> None:
        """Execute a task on the first eligible slot, switching slots if quota text is returned."""
        while True:
            slot, defer_reason = self._select_slot_for_group(task.product, now_utc)
            if slot is None:
                status = (
                    defer_reason
                    if defer_reason in ("deferred_cooldown", "deferred_daily_cap")
                    else "failed"
                )
                self.store.update_task(
                    task.task_key,
                    status=status,
                    now_utc=now_utc,
                    last_error=f"Deferred/unavailable: {defer_reason}",
                    secrets=self._secrets,
                )
                if status in stats:
                    stats[status] += 1
                return
            if max_requests is not None and stats["requests_sent"] >= max_requests:
                return

            cred = self.credentials[slot]
            validate_backfill_key_slot(cred.slot, cred.env_var_name)
            self._wait_for_spacing(task.product, slot=slot)
            req_now = self.now_fn()
            url, params = self._request_params(task, cred)

            stats["requests_sent"] += 1
            try:
                resp = self.transport.get(url, params, self.config.timeout_s)
            except Exception as exc:
                safe_err = redact_secrets(f"{type(exc).__name__}: {exc}", self._secrets)
                log.warning("Backfill request error for %s: %s", task.task_key, safe_err)
                self.store.update_task(
                    task.task_key,
                    status="failed",
                    now_utc=req_now,
                    key_slot=slot,
                    increment_attempts=True,
                    last_error=safe_err,
                    secrets=self._secrets,
                )
                stats["failed"] += 1
                return

            usage_date = self._usage_date(req_now)
            self.store.add_daily_usage(usage_date, slot, len(resp.content))

            if resp.status_code == 429:
                cd_sec = _parse_retry_after(resp.headers, req_now, self.config.cooldown_seconds)
                cd_until = req_now + timedelta(seconds=cd_sec)
                self.store.set_group_cooldown(slot, task.product, cd_until, req_now, 429)
                self.store.update_task(
                    task.task_key,
                    status="deferred_cooldown",
                    now_utc=req_now,
                    key_slot=slot,
                    increment_attempts=True,
                    last_error=f"HTTP 429 cooldown until {cd_until.isoformat()}",
                    secrets=self._secrets,
                )
                stats["http_429"] += 1
                stats["deferred_cooldown"] += 1
                log.warning(
                    "HTTP 429 on slot %s group %s; cooldown until %s",
                    slot,
                    task.product,
                    cd_until.isoformat(),
                )
                return

            self.store.record_group_request(slot, task.product, req_now, resp.status_code)
            if resp.status_code != 200:
                self.store.update_task(
                    task.task_key,
                    status="failed",
                    now_utc=req_now,
                    key_slot=slot,
                    increment_attempts=True,
                    last_error=f"HTTP {resp.status_code}",
                    secrets=self._secrets,
                )
                stats["failed"] += 1
                return

            valid, write_bytes = _validate_payload(
                task.product,
                resp.content,
                strict_cmx_size=self.config.strict_cmx_size,
            )
            if not valid:
                if _is_quota_exceeded_body(resp.content):
                    used_bytes, _ = self.store.get_daily_usage(usage_date, slot)
                    remaining = max(0, self.config.daily_cap_for_slot(slot) - used_bytes)
                    if remaining > 0:
                        self.store.add_daily_usage(usage_date, slot, remaining)
                    log.warning(
                        "Quota-limit text response on slot %s for %s; marking slot capped for %s.",
                        slot,
                        task.task_key,
                        usage_date,
                    )
                    now_utc = req_now
                    if max_requests is not None and stats["requests_sent"] >= max_requests:
                        self.store.update_task(
                            task.task_key,
                            status="deferred_daily_cap",
                            now_utc=req_now,
                            key_slot=slot,
                            increment_attempts=True,
                            last_error=f"Quota text on slot {slot}; paused at max_requests={max_requests}",
                            secrets=self._secrets,
                        )
                        stats["deferred_daily_cap"] += 1
                        return
                    continue
                self.store.update_task(
                    task.task_key,
                    status="failed",
                    now_utc=req_now,
                    key_slot=slot,
                    increment_attempts=True,
                    last_error=f"Invalid {task.product} payload ({len(resp.content)} bytes)",
                    secrets=self._secrets,
                )
                stats["failed"] += 1
                return

            target_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target_path.with_suffix(target_path.suffix + ".part")
            tmp_path.write_bytes(write_bytes)
            tmp_path.replace(target_path)

            self.store.update_task(
                task.task_key,
                status="completed",
                now_utc=req_now,
                key_slot=slot,
                increment_attempts=True,
                bytes_written=len(write_bytes),
                last_error=None,
                secrets=self._secrets,
            )
            stats["completed"] += 1
            return

    def _is_slot_available_locked(
        self, slot: int, api_group: str, now_utc: datetime
    ) -> tuple[bool, str | None]:
        """Check whether a single validated slot is eligible (caller holds _state_lock)."""
        validate_backfill_key_slot(slot, _SLOT_ENV_MAP[slot])
        if slot not in self.credentials:
            return False, "no_credentials"
        cd_until = self.store.get_cooldown_until(slot, api_group)
        if cd_until is not None and now_utc < cd_until:
            return False, "deferred_cooldown"
        used_bytes, _ = self.store.get_daily_usage(self._usage_date(now_utc), slot)
        if used_bytes >= self.config.daily_cap_for_slot(slot):
            return False, "deferred_daily_cap"
        return True, None

    def _run_parallel_lanes(
        self,
        pending_tasks: Sequence[BackfillTask],
        stats: dict[str, Any],
        max_requests: int | None,
    ) -> None:
        """Execute pending tasks across independent per-(slot, product) worker lanes."""
        queues: dict[str, deque[BackfillTask]] = {
            "gk2a": deque(),
            "cmx": deque(),
            "lightning": deque(),
        }
        for t in pending_tasks:
            queues.setdefault(t.product, deque()).append(t)

        def _lane_worker(slot: int, product: str) -> None:
            cred = self.credentials[slot]
            validate_backfill_key_slot(cred.slot, cred.env_var_name)
            q = queues[product]
            while True:
                with self._state_lock:
                    if max_requests is not None and stats["requests_sent"] >= max_requests:
                        return
                    now_utc = self.now_fn()
                    ok, _reason = self._is_slot_available_locked(slot, product, now_utc)
                    if not ok:
                        return
                    if not q:
                        return
                    task = q.popleft()
                    stats["requests_sent"] += 1

                target_path = self.config.out_root / task.target_relpath
                self._wait_for_spacing(product, slot=slot)
                req_now = self.now_fn()
                url, params = self._request_params(task, cred)

                try:
                    resp = self.transport.get(url, params, self.config.timeout_s)
                except Exception as exc:
                    safe_err = redact_secrets(f"{type(exc).__name__}: {exc}", self._secrets)
                    log.warning("Backfill request error for %s: %s", task.task_key, safe_err)
                    with self._state_lock:
                        self.store.update_task(
                            task.task_key,
                            status="failed",
                            now_utc=req_now,
                            key_slot=slot,
                            increment_attempts=True,
                            last_error=safe_err,
                            secrets=self._secrets,
                        )
                        stats["failed"] += 1
                    continue

                usage_date = self._usage_date(req_now)
                with self._state_lock:
                    self.store.add_daily_usage(usage_date, slot, len(resp.content))

                if resp.status_code == 429:
                    cd_sec = _parse_retry_after(resp.headers, req_now, self.config.cooldown_seconds)
                    cd_until = req_now + timedelta(seconds=cd_sec)
                    with self._state_lock:
                        self.store.set_group_cooldown(slot, product, cd_until, req_now, 429)
                        self.store.update_task(
                            task.task_key,
                            status="deferred_cooldown",
                            now_utc=req_now,
                            key_slot=slot,
                            increment_attempts=True,
                            last_error=f"HTTP 429 cooldown until {cd_until.isoformat()}",
                            secrets=self._secrets,
                        )
                        stats["http_429"] += 1
                        stats["deferred_cooldown"] += 1
                    log.warning(
                        "HTTP 429 on slot %s group %s; cooldown until %s",
                        slot,
                        product,
                        cd_until.isoformat(),
                    )
                    return

                with self._state_lock:
                    self.store.record_group_request(slot, product, req_now, resp.status_code)

                if resp.status_code != 200:
                    with self._state_lock:
                        self.store.update_task(
                            task.task_key,
                            status="failed",
                            now_utc=req_now,
                            key_slot=slot,
                            increment_attempts=True,
                            last_error=f"HTTP {resp.status_code}",
                            secrets=self._secrets,
                        )
                        stats["failed"] += 1
                    continue

                valid, write_bytes = _validate_payload(
                    task.product,
                    resp.content,
                    strict_cmx_size=self.config.strict_cmx_size,
                )
                if not valid:
                    if _is_quota_exceeded_body(resp.content):
                        with self._state_lock:
                            used_bytes, _ = self.store.get_daily_usage(usage_date, slot)
                            remaining = max(0, self.config.daily_cap_for_slot(slot) - used_bytes)
                            if remaining > 0:
                                self.store.add_daily_usage(usage_date, slot, remaining)
                            q.appendleft(task)
                        log.warning(
                            "Quota-limit text response on slot %s for %s; marking slot capped for %s.",
                            slot,
                            task.task_key,
                            usage_date,
                        )
                        return
                    with self._state_lock:
                        self.store.update_task(
                            task.task_key,
                            status="failed",
                            now_utc=req_now,
                            key_slot=slot,
                            increment_attempts=True,
                            last_error=f"Invalid {task.product} payload ({len(resp.content)} bytes)",
                            secrets=self._secrets,
                        )
                        stats["failed"] += 1
                    continue

                target_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = target_path.with_suffix(
                    target_path.suffix + f".{os.getpid()}.{threading.get_ident()}.part"
                )
                tmp_path.write_bytes(write_bytes)
                tmp_path.replace(target_path)

                with self._state_lock:
                    self.store.update_task(
                        task.task_key,
                        status="completed",
                        now_utc=req_now,
                        key_slot=slot,
                        increment_attempts=True,
                        bytes_written=len(write_bytes),
                        last_error=None,
                        secrets=self._secrets,
                    )
                    stats["completed"] += 1

        lanes: list[tuple[int, str]] = []
        for product in ("gk2a", "cmx", "lightning"):
            if not queues.get(product):
                continue
            for slot in self.config.slots:
                if slot in self.credentials:
                    lanes.append((slot, product))

        max_lanes = max(1, int(self.config.parallel_workers))
        threads = [
            threading.Thread(
                target=_lane_worker,
                args=(slot, prod),
                name=f"kma_s{slot}_{prod}",
                daemon=True,
            )
            for slot, prod in lanes[:max_lanes]
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        # If any product still has queued tasks because all slots entered cooldown/cap (not max_requests)
        if max_requests is None or stats["requests_sent"] < max_requests:
            now_utc = self.now_fn()
            for product, q in queues.items():
                if not q:
                    continue
                slot, defer_reason = self._select_slot_for_group(product, now_utc)
                if slot is not None:
                    continue
                status = (
                    defer_reason
                    if defer_reason in ("deferred_cooldown", "deferred_daily_cap")
                    else "failed"
                )
                while q:
                    task = q.popleft()
                    self.store.update_task(
                        task.task_key,
                        status=status,
                        now_utc=now_utc,
                        last_error=f"Deferred/unavailable: {defer_reason}",
                        secrets=self._secrets,
                    )
                    if status in stats:
                        stats[status] += 1

    def run_pending(
        self,
        *,
        dry_run: bool = False,
        max_requests: int | None = None,
        include_failed: bool = False,
        enqueued_new: int = 0,
        dry_run_tasks: Sequence[BackfillTask] | None = None,
    ) -> dict[str, Any]:
        """Process actionable tasks in SQLite state store."""
        if dry_run and dry_run_tasks is not None:
            actionable = list(dry_run_tasks)
        else:
            actionable = (
                self.store.list_actionable_tasks(include_failed=include_failed)
                if self._store is not None
                else []
            )
        stats: dict[str, Any] = {
            "dry_run": dry_run,
            "enqueued_new": enqueued_new,
            "actionable": len(actionable),
            "planned_requests": 0,
            "requests_sent": 0,
            "completed": 0,
            "skipped_night_zero": 0,
            "skipped_existing": 0,
            "deferred_cooldown": 0,
            "deferred_daily_cap": 0,
            "failed": 0,
            "http_429": 0,
        }

        ready_for_http: list[BackfillTask] = []
        for task in actionable:
            now_utc = self.now_fn()
            target_path = self.config.out_root / task.target_relpath

            # 1. Existing file check
            if target_path.is_file() and target_path.stat().st_size > 0:
                if not dry_run:
                    self.store.update_task(
                        task.task_key,
                        status="skipped_existing",
                        now_utc=now_utc,
                        bytes_written=target_path.stat().st_size,
                    )
                stats["skipped_existing"] += 1
                continue

            # 2. Nighttime visible channel skip (cos_zenith <= -0.05)
            skip_night, cos_z = should_skip_nighttime_visible(
                task.product,
                task.channel,
                task.dt_utc,
                threshold=self.config.night_cos_zenith_threshold,
            )
            if skip_night:
                if not dry_run:
                    self.store.update_task(
                        task.task_key,
                        status="skipped_night_zero",
                        now_utc=now_utc,
                        cos_zenith=cos_z,
                    )
                stats["skipped_night_zero"] += 1
                continue

            if dry_run:
                stats["planned_requests"] += 1
                continue

            if self.config.parallel_workers > 1:
                ready_for_http.append(task)
                continue

            if max_requests is not None and stats["requests_sent"] >= max_requests:
                break

            self._execute_task_with_slot_fallback(
                task, target_path, now_utc, stats, max_requests
            )

        if not dry_run and self.config.parallel_workers > 1 and ready_for_http:
            self._run_parallel_lanes(ready_for_http, stats, max_requests)

        stats["store_summary"] = (
            self._store.status_summary() if self._store is not None else {}
        )
        return stats
