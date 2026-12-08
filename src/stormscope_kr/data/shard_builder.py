"""Single-pass dual-resolution (3km + 2km) `.tar.zst` shard builder for StormScope-KR."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from stormscope_kr.config import build_grid_from_config, load_config
from stormscope_kr.contracts import (
    GK2A_FOR_GOES,
    GOES_VARS,
    MRMS_VARS,
    assign_episode_split,
)
from stormscope_kr.data.invariants import generate_kr_invariants_v2, load_invariants_npz
from stormscope_kr.data.readers import (
    DEFAULT_GLM_OFFSET_MIN,
    DEFAULT_GLM_SCALE,
    VI_CHANNELS,
    calibrate_gk2a_dn,
    find_radar_file,
    find_sat_file,
    grid_lightning_glm,
    is_night_frame,
    ko_index,
    load_lightning_events,
    read_gk2a_dn,
    read_kma_radar,
    regrid_radar,
    sample_ko_to_grid,
)
from stormscope_kr.grid import TargetGrid

log = logging.getLogger(__name__)

# Sensible default for 2 km training: kr_2km_compact (368x384) covers mainland Korea
# while using ~32% fewer pixels than kr_2km_full (452x472), keeping shards ~1.5 MB/frame
# and allowing larger batch sizes on Colab G4 (96 GB) / A100 (40 GB). Pass mode="full"
# to emit kr_2km_full (452x472) instead.
DEFAULT_TWO_KM_MODE: str = "compact"
TWO_KM_CONFIG_MAP: dict[str, str] = {
    "compact": "kr_2km_compact.yaml",
    "full": "kr_2km_full.yaml",
}


def _repo_configs_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "configs"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ── .tar.zst Backend (zstandard -> zstd CLI -> bsdtar --zstd) ──────────────


def _tar_supports_zstd() -> bool:
    tar_bin = shutil.which("tar")
    if tar_bin is None:
        return False
    try:
        res = subprocess.run(
            [tar_bin, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        out = (res.stdout + "\n" + res.stderr).lower()
        return "libzstd" in out
    except OSError:
        return False


def detect_zst_backend() -> str:
    """Return available `.tar.zst` backend: 'zstandard', 'zstd_cli', or 'tar_zstd'."""
    try:
        import zstandard  # noqa: F401

        return "zstandard"
    except ImportError:
        pass
    if shutil.which("zstd") is not None:
        return "zstd_cli"
    if _tar_supports_zstd():
        return "tar_zstd"
    raise RuntimeError(
        "No Zstandard backend found for .tar.zst I/O. Install Python package "
        "'zstandard' (`pip install zstandard`), `zstd` CLI, or `tar` with libzstd support."
    )


def create_tar_zst_from_dir(src_dir: Path, dst_archive: Path, level: int = 3) -> Path:
    """Pack all regular files in ``src_dir`` atomically into a `.tar.zst` archive."""
    dst_archive.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive = dst_archive.with_name(f".{dst_archive.name}.{os.getpid()}.tmp")
    members = sorted(p for p in src_dir.iterdir() if p.is_file())
    backend = detect_zst_backend()

    try:
        if backend == "zstandard":
            import zstandard as zstd

            cctx = zstd.ZstdCompressor(level=int(level))
            with tmp_archive.open("wb") as raw_fh:
                with cctx.stream_writer(raw_fh, closefd=False) as z_fh:
                    with tarfile.open(fileobj=z_fh, mode="w|") as tf:
                        for p in members:
                            tf.add(p, arcname=p.name)
        elif backend == "zstd_cli":
            tar_buf = io.BytesIO()
            with tarfile.open(fileobj=tar_buf, mode="w") as tf:
                for p in members:
                    tf.add(p, arcname=p.name)
            subprocess.run(
                ["zstd", "-q", f"-{int(level)}", "-f", "-o", str(tmp_archive)],
                input=tar_buf.getvalue(),
                check=True,
                capture_output=True,
            )
        else:  # tar_zstd (e.g., Windows bsdtar with libzstd)
            names = [p.name for p in members]
            subprocess.run(
                ["tar", "--zstd", "-cf", str(tmp_archive), "-C", str(src_dir), *names],
                check=True,
                capture_output=True,
            )
        os.replace(tmp_archive, dst_archive)
    except Exception:
        if tmp_archive.exists():
            tmp_archive.unlink()
        raise
    return dst_archive


def extract_tar_zst(archive_path: Path, dst_dir: Path) -> Path:
    """Extract a `.tar.zst` archive cleanly into ``dst_dir``."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    backend = detect_zst_backend()
    if backend == "zstandard":
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        with archive_path.open("rb") as raw_fh:
            with dctx.stream_reader(raw_fh) as z_fh:
                with tarfile.open(fileobj=z_fh, mode="r|") as tf:
                    tf.extractall(dst_dir, filter="data")
    elif backend == "zstd_cli":
        proc = subprocess.run(
            ["zstd", "-dc", str(archive_path)],
            check=True,
            capture_output=True,
        )
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
            tf.extractall(dst_dir, filter="data")
    else:
        subprocess.run(
            ["tar", "--zstd", "-xf", str(archive_path), "-C", str(dst_dir)],
            check=True,
            capture_output=True,
        )
    return dst_dir


def iter_tar_zst_members(archive_path: Path) -> Iterator[tuple[str, bytes]]:
    """Yield ``(member_name, raw_bytes)`` pairs from a `.tar.zst` archive."""
    backend = detect_zst_backend()
    if backend == "zstandard":
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        with archive_path.open("rb") as raw_fh:
            with dctx.stream_reader(raw_fh) as z_fh:
                with tarfile.open(fileobj=z_fh, mode="r|") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        extracted = tf.extractfile(member)
                        if extracted is not None:
                            yield member.name, extracted.read()
        return

    if backend == "zstd_cli":
        proc = subprocess.run(
            ["zstd", "-dc", str(archive_path)],
            check=True,
            capture_output=True,
        )
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                extracted = tf.extractfile(member)
                if extracted is not None:
                    yield member.name, extracted.read()
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        extract_tar_zst(archive_path, tmp_dir)
        for p in sorted(tmp_dir.rglob("*")):
            if p.is_file():
                yield p.relative_to(tmp_dir).as_posix(), p.read_bytes()


# ── Episode & Dual-Resolution Single-Pass Builder ──────────────────────────


def _parse_utc_timestamp(val: Any) -> datetime:
    if isinstance(val, datetime):
        return val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val.astimezone(timezone.utc)
    s = str(val).strip()
    if "T" in s or "-" in s:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return datetime.strptime(s, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)


def _normalize_path_seq(val: Any) -> tuple[Path, ...]:
    if val is None:
        return ()
    if isinstance(val, (str, Path)):
        return (Path(val),) if str(val).strip() else ()
    return tuple(Path(p) for p in val if p is not None and str(p).strip())


@dataclass(frozen=True)
class EpisodeRawSpec:
    """Raw input descriptor for one meteorological episode (typically 4 h @ 10 min)."""

    episode_id: str
    times_utc: tuple[datetime, ...]
    category: str = "unknown"
    hsr_dir: Path | None = None
    cmx_dir: Path | None = None
    hsr_files: tuple[Path | None, ...] | None = None
    cmx_files: tuple[Path | None, ...] | None = None
    sat_roots: tuple[Path, ...] = ()
    lightning_dir: Path | None = None
    allow_hourly_sat_years: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    lightning_files: tuple[Path, ...] | None = None
    hsr_dirs: tuple[Path, ...] = ()
    cmx_dirs: tuple[Path, ...] = ()

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        hsr_dir: Sequence[str | Path] | str | Path | None = None,
        cmx_dir: Sequence[str | Path] | str | Path | None = None,
        sat_roots: Sequence[str | Path] | str | Path | None = None,
        lightning_dir: str | Path | None = None,
        lightning_paths: Sequence[str | Path] | str | Path | None = None,
        allow_hourly_sat_years: bool | None = None,
    ) -> "EpisodeRawSpec":
        raw_times = raw.get("times_utc")
        if raw_times is None:
            raw_times = raw.get("timestamps_utc")
        if raw_times is None:
            raise KeyError("times_utc")
        times = tuple(_parse_utc_timestamp(t) for t in raw_times)

        raw_cat = raw.get("category")
        if raw_cat is None:
            raw_cat = raw.get("regime", "unknown")

        hsr_files = (
            tuple(Path(p) if p is not None else None for p in raw["hsr_files"])
            if raw.get("hsr_files") is not None
            else None
        )
        cmx_files = (
            tuple(Path(p) if p is not None else None for p in raw["cmx_files"])
            if raw.get("cmx_files") is not None
            else None
        )

        raw_hsr_seq = raw.get("hsr_dirs") or raw.get("hsr_roots") or raw.get("hsr_dir") or raw.get("hsr_root") or hsr_dir
        res_hsr_dirs = _normalize_path_seq(raw_hsr_seq)
        res_hsr_dir = res_hsr_dirs[0] if res_hsr_dirs else None

        raw_cmx_seq = raw.get("cmx_dirs") or raw.get("cmx_roots") or raw.get("cmx_dir") or raw.get("cmx_root") or cmx_dir
        res_cmx_dirs = _normalize_path_seq(raw_cmx_seq)
        res_cmx_dir = res_cmx_dirs[0] if res_cmx_dirs else None

        raw_sat = raw.get("sat_roots")
        if raw_sat is None:
            raw_sat = raw.get("sat_root")
        res_sat_roots = _normalize_path_seq(raw_sat) or _normalize_path_seq(sat_roots)

        res_lgt_dir_val = raw.get("lightning_dir") or raw.get("lightning_root") or lightning_dir
        res_lgt_dir = Path(res_lgt_dir_val) if res_lgt_dir_val else None

        res_lgt_paths_val = raw.get("lightning_paths")
        if res_lgt_paths_val is None:
            res_lgt_paths_val = lightning_paths
        res_lgt_files: tuple[Path, ...] | None = None
        if res_lgt_paths_val is not None:
            paths = _normalize_path_seq(res_lgt_paths_val)
            if paths:
                if res_lgt_dir is None and len(paths) == 1 and paths[0].is_dir():
                    res_lgt_dir = paths[0]
                else:
                    res_lgt_files = paths

        if "allow_hourly_sat_years" in raw:
            res_allow_hourly = bool(raw["allow_hourly_sat_years"])
        elif allow_hourly_sat_years is not None:
            res_allow_hourly = bool(allow_hourly_sat_years)
        else:
            res_allow_hourly = False

        meta = dict(raw.get("metadata", {}))
        for extra_k in ("split", "regime", "start_utc", "end_utc", "signal_score"):
            if extra_k in raw and extra_k not in meta:
                meta[extra_k] = raw[extra_k]

        return cls(
            episode_id=str(raw["episode_id"]),
            times_utc=times,
            category=str(raw_cat),
            hsr_dir=res_hsr_dir,
            cmx_dir=res_cmx_dir,
            hsr_files=hsr_files,
            cmx_files=cmx_files,
            sat_roots=res_sat_roots,
            lightning_dir=res_lgt_dir,
            allow_hourly_sat_years=res_allow_hourly,
            metadata=meta,
            lightning_files=res_lgt_files,
            hsr_dirs=res_hsr_dirs,
            cmx_dirs=res_cmx_dirs,
        )


@dataclass
class EpisodeArrays:
    """In-memory dual/single-resolution episode arrays ready for `.tar.zst` packing."""

    episode_id: str
    split: str
    category: str
    grid_name: str
    dx_m: float
    shape: tuple[int, int]
    times_utc: tuple[str, ...]
    goes: np.ndarray  # [T, 8, H, W] float16
    mrms: np.ndarray  # [T, 3, H, W] float16
    radar_valid: np.ndarray  # [H, W] bool
    sat_valid: np.ndarray  # [H, W] bool
    substitutions: list[str]
    extra_meta: dict[str, Any] = field(default_factory=dict)


def _read_radar_or_none(path: Path, product: str) -> np.ndarray | None:
    """Read a KMA radar file; return ``None`` (treated as a missing frame) when it is truncated or corrupt.

    The NAS holds a few hundred truncated ``RDR_HSR_MSK_*.bin`` files (0 B to ~10 MB instead of
    13,281,414 B). One of them aborted a 7-hour final shard build on 2026-12-03, so a bad file now
    costs one frame instead of the whole build.
    """
    try:
        return read_kma_radar(path, product=product)
    except (ValueError, OSError, EOFError, gzip.BadGzipFile) as exc:
        log.warning("Unreadable %s file %s (%s); treating the frame as missing", product, path, exc)
        return None


RADAR_GAP_PREFIXES = ("missing_cmx:", "missing_hsr:", "corrupt_cmx:", "corrupt_hsr:")


def radar_gap_substitutions(substitutions: Sequence[str]) -> list[str]:
    """Substitutions that leave a whole CMX/HSR frame NaN.

    Such a frame must not reach training: ``normalize_mrms_state`` turns NaN inside radar coverage
    into -10 dBZ, so a gap would teach "erase every echo within 10 minutes" (Gemini H8, 2026-12-03).
    """
    return [s for s in substitutions if s.startswith(RADAR_GAP_PREFIXES)]


def _resolve_radar_path(
    spec: EpisodeRawSpec,
    idx: int,
    t_utc: datetime,
    product: str,
) -> Path | None:
    explicit = spec.hsr_files if product == "HSR" else spec.cmx_files
    if explicit is not None:
        return explicit[idx] if idx < len(explicit) else None
    primary = spec.hsr_dir if product == "HSR" else spec.cmx_dir
    extra = spec.hsr_dirs if product == "HSR" else spec.cmx_dirs
    roots: list[Path] = []
    for cand in (primary, *extra):
        if cand is not None and cand not in roots:
            roots.append(cand)
    for root in roots:
        found = find_radar_file(root, t_utc, product=product)
        if found is not None:
            return found
    return None


def _interpolate_isolated_sat_frames(
    goes_arr: np.ndarray,
    sat_valid: np.ndarray,
    times_utc: Sequence[datetime],
    subs: list[str],
) -> int:
    """Linearly interpolate strictly isolated 1-step interior GK2A gaps (e.g. WOL scans).

    Only fills frame ``k`` (``0 < k < T - 1``) for channel ``c`` when ``k`` is missing
    (not finite on ``sat_valid``) while both immediate neighbors ``k - 1`` and ``k + 1``
    are originally finite on ``sat_valid``. Adjacent gaps and boundary frames are never
    interpolated, and radar targets (CMX/HSR) are never touched.
    """
    n_t = goes_arr.shape[0]
    if n_t < 3 or not np.any(sat_valid):
        return 0

    # Snapshot original per-(t, c) finite status before writing so adjacent gaps never chain.
    valid_present = np.zeros((n_t, len(GK2A_FOR_GOES)), dtype=bool)
    for k in range(n_t):
        for c_idx in range(len(GK2A_FOR_GOES)):
            valid_present[k, c_idx] = bool(np.all(np.isfinite(goes_arr[k, c_idx, sat_valid])))

    n_interp = 0
    for k in range(1, n_t - 1):
        ts_tag = times_utc[k].strftime("%Y%m%d%H%M")
        for c_idx, ch in enumerate(GK2A_FOR_GOES):
            if (not valid_present[k, c_idx]) and valid_present[k - 1, c_idx] and valid_present[k + 1, c_idx]:
                goes_arr[k, c_idx] = 0.5 * (goes_arr[k - 1, c_idx] + goes_arr[k + 1, c_idx])
                missing_tag = f"missing_sat:{ch}:{ts_tag}"
                interp_tag = f"interp_sat_1step:{ch}:{ts_tag}"
                if missing_tag in subs:
                    subs[subs.index(missing_tag)] = interp_tag
                else:
                    subs.append(interp_tag)
                n_interp += 1
    return n_interp


def read_episode_dual_resolution(
    spec: EpisodeRawSpec,
    grid_3km: TargetGrid,
    grid_2km: TargetGrid,
    *,
    grid_3km_name: str = "kr_3km",
    grid_2km_name: str = "kr_2km_compact",
    radar_sampling: str = "nearest",
    glm_scale: float = DEFAULT_GLM_SCALE,
    glm_offset_min: int = DEFAULT_GLM_OFFSET_MIN,
    extra_cal: Mapping[str, Mapping[str, float]] | None = None,
    interpolate_isolated_sat_gaps: bool = True,
) -> tuple[EpisodeArrays, EpisodeArrays, dict[str, int]]:
    """Read raw episode files ONCE and emit aligned 3km and 2km EpisodeArrays.

    Returns ``(ep_3km, ep_2km, read_counts)``.
    """
    if not spec.times_utc:
        raise ValueError(f"Episode {spec.episode_id} has empty times_utc.")
    split = assign_episode_split(
        spec.times_utc[0],
        spec.times_utc[-1],
        allow_hourly_sat_years=spec.allow_hourly_sat_years,
    )

    n_t = len(spec.times_utc)
    h3, w3 = grid_3km.shape
    h2, w2 = grid_2km.shape

    goes_3 = np.full((n_t, len(GOES_VARS), h3, w3), np.nan, dtype=np.float32)
    goes_2 = np.full((n_t, len(GOES_VARS), h2, w2), np.nan, dtype=np.float32)
    mrms_3 = np.full((n_t, len(MRMS_VARS), h3, w3), np.nan, dtype=np.float32)
    mrms_2 = np.full((n_t, len(MRMS_VARS), h2, w2), np.nan, dtype=np.float32)

    radar_valid_3 = np.zeros((h3, w3), dtype=bool)
    radar_valid_2 = np.zeros((h2, w2), dtype=bool)
    _, _, sat_valid_3 = ko_index(grid_3km)
    _, _, sat_valid_2 = ko_index(grid_2km)

    subs_3: list[str] = []
    subs_2: list[str] = []
    read_counts = {"hsr_files": 0, "cmx_files": 0, "sat_files": 0, "lightning_loads": 0}

    # MRMS channel indices: ("refc", "refc_base", "glm_density") -> CMX, HSR, GLM
    idx_refc = MRMS_VARS.index("refc")
    idx_base = MRMS_VARS.index("refc_base")
    idx_glm = MRMS_VARS.index("glm_density")

    for k, t_utc in enumerate(spec.times_utc):
        # 1. Read CMX once -> regrid to both 3km and 2km
        cmx_path = _resolve_radar_path(spec, k, t_utc, "CMX")
        raw_cmx = _read_radar_or_none(cmx_path, "CMX") if cmx_path is not None else None
        if raw_cmx is None and cmx_path is not None:
            subs_3.append(f"corrupt_cmx:{t_utc.strftime('%Y%m%d%H%M')}")
            subs_2.append(f"corrupt_cmx:{t_utc.strftime('%Y%m%d%H%M')}")
        elif raw_cmx is not None:
            read_counts["cmx_files"] += 1
            r3, v3 = regrid_radar(raw_cmx, grid_3km, sampling=radar_sampling)
            r2, v2 = regrid_radar(raw_cmx, grid_2km, sampling=radar_sampling)
            mrms_3[k, idx_refc] = r3
            mrms_2[k, idx_refc] = r2
            radar_valid_3 |= v3
            radar_valid_2 |= v2
        else:
            subs_3.append(f"missing_cmx:{t_utc.strftime('%Y%m%d%H%M')}")
            subs_2.append(f"missing_cmx:{t_utc.strftime('%Y%m%d%H%M')}")

        # 2. Read HSR once -> regrid to both 3km and 2km
        hsr_path = _resolve_radar_path(spec, k, t_utc, "HSR")
        raw_hsr = _read_radar_or_none(hsr_path, "HSR") if hsr_path is not None else None
        if raw_hsr is None and hsr_path is not None:
            subs_3.append(f"corrupt_hsr:{t_utc.strftime('%Y%m%d%H%M')}")
            subs_2.append(f"corrupt_hsr:{t_utc.strftime('%Y%m%d%H%M')}")
        elif raw_hsr is not None:
            read_counts["hsr_files"] += 1
            b3, vb3 = regrid_radar(raw_hsr, grid_3km, sampling=radar_sampling)
            b2, vb2 = regrid_radar(raw_hsr, grid_2km, sampling=radar_sampling)
            mrms_3[k, idx_base] = b3
            mrms_2[k, idx_base] = b2
            radar_valid_3 |= vb3
            radar_valid_2 |= vb2
        else:
            subs_3.append(f"missing_hsr:{t_utc.strftime('%Y%m%d%H%M')}")
            subs_2.append(f"missing_hsr:{t_utc.strftime('%Y%m%d%H%M')}")

        # 3. Read GK2A 8ch once -> sample calibrated 2km field onto both 3km and 2km
        night_3 = is_night_frame(grid_3km.lat, grid_3km.lon, t_utc)
        night_2 = is_night_frame(grid_2km.lat, grid_2km.lon, t_utc)
        for c_idx, ch in enumerate(GK2A_FOR_GOES):
            if night_3 and night_2 and ch in VI_CHANNELS:
                goes_3[k, c_idx, sat_valid_3] = 0.0
                goes_2[k, c_idx, sat_valid_2] = 0.0
                continue

            nc_path = next(
                (p for p in (find_sat_file(r, ch, t_utc) for r in spec.sat_roots) if p is not None),
                None,
            )
            field_2km: np.ndarray | None = None
            if nc_path is not None:
                dn = read_gk2a_dn(nc_path)
                field_2km = calibrate_gk2a_dn(dn, channel=ch, extra_cal=extra_cal)
                read_counts["sat_files"] += 1

            if night_3 and ch in VI_CHANNELS:
                goes_3[k, c_idx, sat_valid_3] = 0.0
            elif field_2km is not None:
                g3, _ = sample_ko_to_grid(field_2km, grid_3km)
                goes_3[k, c_idx] = g3
            else:
                subs_3.append(f"missing_sat:{ch}:{t_utc.strftime('%Y%m%d%H%M')}")

            if night_2 and ch in VI_CHANNELS:
                goes_2[k, c_idx, sat_valid_2] = 0.0
            elif field_2km is not None:
                g2, _ = sample_ko_to_grid(field_2km, grid_2km)
                goes_2[k, c_idx] = g2
            else:
                subs_2.append(f"missing_sat:{ch}:{t_utc.strftime('%Y%m%d%H%M')}")

    if interpolate_isolated_sat_gaps:
        _interpolate_isolated_sat_frames(goes_3, sat_valid_3, spec.times_utc, subs_3)
        _interpolate_isolated_sat_frames(goes_2, sat_valid_2, spec.times_utc, subs_2)

    # 4. Load lightning events once per episode -> grid onto both 3km and 2km
    if spec.lightning_dir is not None or spec.lightning_files:
        events: list[tuple[datetime, float, float]] = []
        if spec.lightning_dir is not None:
            events.extend(
                load_lightning_events(spec.lightning_dir, spec.times_utc[0], spec.times_utc[-1])
            )
            read_counts["lightning_loads"] += 1
        if spec.lightning_files:
            from stormscope_kr.data.readers import _parse_event_time_utc, _parse_lightning_text

            for lp in spec.lightning_files:
                if lp.is_dir():
                    events.extend(load_lightning_events(lp, spec.times_utc[0], spec.times_utc[-1]))
                elif lp.is_file():
                    raw_text = lp.read_text(encoding="utf-8", errors="replace")
                    if lp.suffix.lower() == ".json":
                        payload = json.loads(raw_text)
                        raw_ev = payload.get("events") if isinstance(payload, dict) else payload
                    else:
                        raw_ev = _parse_lightning_text(raw_text)
                    for ev in raw_ev or ():
                        try:
                            events.append(
                                (
                                    _parse_event_time_utc(str(ev["tm"])),
                                    round(float(ev["lat"]), 4),
                                    round(float(ev["lon"]), 4),
                                )
                            )
                        except (KeyError, TypeError, ValueError):
                            continue
            read_counts["lightning_loads"] += 1
        mrms_3[:, idx_glm] = grid_lightning_glm(
            events, spec.times_utc, grid_3km, scale=glm_scale, offset_min=glm_offset_min
        )
        mrms_2[:, idx_glm] = grid_lightning_glm(
            events, spec.times_utc, grid_2km, scale=glm_scale, offset_min=glm_offset_min
        )
    else:
        mrms_3[:, idx_glm] = 0.0
        mrms_2[:, idx_glm] = 0.0
        subs_3.append("glm_density=0 (no lightning_dir)")
        subs_2.append("glm_density=0 (no lightning_dir)")

    iso_times = tuple(t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") for t in spec.times_utc)
    ep_3km = EpisodeArrays(
        episode_id=spec.episode_id,
        split=split,
        category=spec.category,
        grid_name=grid_3km_name,
        dx_m=float(grid_3km.dx_m),
        shape=grid_3km.shape,
        times_utc=iso_times,
        goes=goes_3.astype(np.float16),
        mrms=mrms_3.astype(np.float16),
        radar_valid=radar_valid_3,
        sat_valid=sat_valid_3,
        substitutions=subs_3,
        extra_meta=dict(spec.metadata),
    )
    ep_2km = EpisodeArrays(
        episode_id=spec.episode_id,
        split=split,
        category=spec.category,
        grid_name=grid_2km_name,
        dx_m=float(grid_2km.dx_m),
        shape=grid_2km.shape,
        times_utc=iso_times,
        goes=goes_2.astype(np.float16),
        mrms=mrms_2.astype(np.float16),
        radar_valid=radar_valid_2,
        sat_valid=sat_valid_2,
        substitutions=subs_2,
        extra_meta=dict(spec.metadata),
    )
    return ep_3km, ep_2km, read_counts


def _write_episode_to_dir(ep: EpisodeArrays, dst_dir: Path) -> dict[str, Any]:
    npz_path = dst_dir / f"{ep.episode_id}.npz"
    meta_path = dst_dir / f"{ep.episode_id}.json"
    np.savez(
        npz_path,
        goes=ep.goes,
        mrms=ep.mrms,
        radar_valid=ep.radar_valid,
        sat_valid=ep.sat_valid,
        times_utc=np.asarray(ep.times_utc),
    )
    ep_meta = {
        "episode_id": ep.episode_id,
        "split": ep.split,
        "category": ep.category,
        "grid_name": ep.grid_name,
        "dx_m": ep.dx_m,
        "shape": list(ep.shape),
        "row0": "south",
        "goes_vars": list(GOES_VARS),
        "mrms_vars": list(MRMS_VARS),
        "times_utc": list(ep.times_utc),
        "substitutions": ep.substitutions,
        "extra": ep.extra_meta,
    }
    meta_path.write_text(json.dumps(ep_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return ep_meta


def _default_invariants_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "invariants"


def _save_static_grid(
    out_res_dir: Path,
    res_name: str,
    grid: TargetGrid,
    *,
    etopo_path: Path | None = None,
    dem_path: Path | None = None,
    elev_m: np.ndarray | None = None,
    land_mask: np.ndarray | None = None,
    invariants_dir: Path | None = None,
) -> Path:
    static_path = out_res_dir / f"static_{res_name}.npz"
    payload: dict[str, Any] = {
        "lat": grid.lat.astype(np.float32),
        "lon": grid.lon.astype(np.float32),
        "x_m": grid.x_m.astype(np.float64),
        "y_m": grid.y_m.astype(np.float64),
        "dx_m": np.float32(grid.dx_m),
    }
    if any(x is not None for x in (elev_m, etopo_path, land_mask)):
        inv = generate_kr_invariants_v2(
            grid,
            elev_m=elev_m,
            etopo_path=etopo_path,
            dem_path=dem_path,
            land_mask=land_mask,
        )
        payload["lsm_or_topo"] = inv["lsm_or_topo"]
        payload["radar_proximity"] = inv["radar_proximity"]
        payload["invariants"] = inv["invariants"]
        payload["elev_m"] = inv["elev_m"]
        payload["invariants_meta_json"] = np.array(json.dumps(inv["meta"], ensure_ascii=False))
    else:
        inv_root = Path(invariants_dir) if invariants_dir is not None else _default_invariants_dir()
        inv_file = inv_root / f"kr_invariants_v2_{res_name}.npz"
        if inv_file.is_file():
            inv = load_invariants_npz(inv_file)
            if inv["invariants"].shape != (2, *grid.shape):
                raise ValueError(
                    f"Precomputed invariants {inv_file} shape {inv['invariants'].shape} != (2, {grid.shape})"
                )
            if not np.allclose(inv["lat"], grid.lat.astype(np.float32), atol=1e-4):
                raise ValueError(f"Precomputed invariants {inv_file} lat grid mismatch for {res_name}")
            payload["lsm_or_topo"] = inv["lsm_or_topo"]
            payload["radar_proximity"] = inv["radar_proximity"]
            payload["invariants"] = inv["invariants"]
            payload["elev_m"] = inv["elev_m"]
            if "meta" in inv:
                payload["invariants_meta_json"] = np.array(json.dumps(inv["meta"], ensure_ascii=False))
    np.savez_compressed(static_path, **payload)
    return static_path


def resolve_dual_grids(
    two_km_mode: str = DEFAULT_TWO_KM_MODE,
    configs_dir: Path | None = None,
) -> tuple[TargetGrid, TargetGrid, str, str]:
    """Load 3km and selected 2km TargetGrids from canonical experiment configs."""
    if two_km_mode not in TWO_KM_CONFIG_MAP:
        raise ValueError(
            f"Unsupported two_km_mode {two_km_mode!r}; expected one of {tuple(TWO_KM_CONFIG_MAP)}."
        )
    cfg_dir = configs_dir or _repo_configs_dir()
    cfg_3 = load_config(cfg_dir / "kr_3km.yaml")
    cfg_2 = load_config(cfg_dir / TWO_KM_CONFIG_MAP[two_km_mode])
    return (
        build_grid_from_config(cfg_3),
        build_grid_from_config(cfg_2),
        cfg_3.name,
        cfg_2.name,
    )


def build_dual_resolution_shards(
    episodes: Sequence[EpisodeRawSpec],
    out_dir: str | Path,
    *,
    two_km_mode: str = DEFAULT_TWO_KM_MODE,
    episodes_per_shard: int = 50,
    zstd_level: int = 3,
    configs_dir: Path | None = None,
    radar_sampling: str = "nearest",
    glm_scale: float = DEFAULT_GLM_SCALE,
    glm_offset_min: int = DEFAULT_GLM_OFFSET_MIN,
    extra_cal: Mapping[str, Mapping[str, float]] | None = None,
    etopo_path: Path | None = None,
    dem_path: Path | None = None,
    elev_m_3km: np.ndarray | None = None,
    elev_m_2km: np.ndarray | None = None,
    land_mask_3km: np.ndarray | None = None,
    land_mask_2km: np.ndarray | None = None,
    invariants_dir: Path | None = None,
) -> dict[str, Any]:
    """Build 3km and 2km `.tar.zst` shards + manifests in a single pass over raw episodes."""
    if episodes_per_shard < 1:
        raise ValueError("episodes_per_shard must be >= 1")

    grid_3km, grid_2km, name_3km, name_2km = resolve_dual_grids(
        two_km_mode=two_km_mode, configs_dir=configs_dir
    )

    out_root = Path(out_dir)
    dir_3km = out_root / "3km"
    dir_2km = out_root / "2km"
    dir_3km.mkdir(parents=True, exist_ok=True)
    dir_2km.mkdir(parents=True, exist_ok=True)

    static_3km = _save_static_grid(
        dir_3km,
        name_3km,
        grid_3km,
        etopo_path=etopo_path,
        dem_path=dem_path,
        elev_m=elev_m_3km,
        land_mask=land_mask_3km,
        invariants_dir=invariants_dir,
    )
    static_2km = _save_static_grid(
        dir_2km,
        name_2km,
        grid_2km,
        etopo_path=etopo_path,
        dem_path=dem_path,
        elev_m=elev_m_2km,
        land_mask=land_mask_2km,
        invariants_dir=invariants_dir,
    )

    # Group episodes deterministically by split while reading each raw episode once.
    grouped_3km: dict[str, list[EpisodeArrays]] = {}
    grouped_2km: dict[str, list[EpisodeArrays]] = {}
    total_reads = {"hsr_files": 0, "cmx_files": 0, "sat_files": 0, "lightning_loads": 0}
    dropped_radar_gap: list[dict[str, Any]] = []

    for spec in episodes:
        ep3, ep2, rc = read_episode_dual_resolution(
            spec,
            grid_3km,
            grid_2km,
            grid_3km_name=name_3km,
            grid_2km_name=name_2km,
            radar_sampling=radar_sampling,
            glm_scale=glm_scale,
            glm_offset_min=glm_offset_min,
            extra_cal=extra_cal,
        )
        for k in total_reads:
            total_reads[k] += rc[k]
        gaps = radar_gap_substitutions(ep3.substitutions)
        if gaps:
            log.warning("Dropping %s: %d missing/corrupt radar frame(s) %s", ep3.episode_id, len(gaps), gaps[:4])
            dropped_radar_gap.append({"episode_id": ep3.episode_id, "split": ep3.split, "gaps": gaps})
            continue
        grouped_3km.setdefault(ep3.split, []).append(ep3)
        grouped_2km.setdefault(ep2.split, []).append(ep2)

    def _emit_resolution_shards(
        res_dir: Path,
        res_name: str,
        grid: TargetGrid,
        static_path: Path,
        grouped: dict[str, list[EpisodeArrays]],
    ) -> dict[str, Any]:
        shards_meta: list[dict[str, Any]] = []
        for split in sorted(grouped.keys()):
            eps = sorted(grouped[split], key=lambda e: e.episode_id)
            for shard_idx, start in enumerate(range(0, len(eps), episodes_per_shard)):
                chunk = eps[start : start + episodes_per_shard]
                shard_name = f"shard_{split}_{res_name}_{shard_idx:04d}.tar.zst"
                shard_path = res_dir / shard_name
                ep_metas: list[dict[str, Any]] = []
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_dir = Path(tmp)
                    for ep in chunk:
                        ep_metas.append(_write_episode_to_dir(ep, tmp_dir))
                    create_tar_zst_from_dir(tmp_dir, shard_path, level=zstd_level)
                shards_meta.append(
                    {
                        "shard_file": shard_name,
                        "split": split,
                        "n_episodes": len(chunk),
                        "size_bytes": shard_path.stat().st_size,
                        "sha256": _sha256_file(shard_path),
                        "episodes": ep_metas,
                    }
                )
        manifest = {
            "grid_name": res_name,
            "dx_m": float(grid.dx_m),
            "shape": list(grid.shape),
            "row0": "south",
            "goes_vars": list(GOES_VARS),
            "mrms_vars": list(MRMS_VARS),
            "static_file": static_path.name,
            "n_shards": len(shards_meta),
            "n_episodes": sum(s["n_episodes"] for s in shards_meta),
            "shards": shards_meta,
        }
        (res_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return manifest

    manifest_3km = _emit_resolution_shards(dir_3km, name_3km, grid_3km, static_3km, grouped_3km)
    manifest_2km = _emit_resolution_shards(dir_2km, name_2km, grid_2km, static_2km, grouped_2km)

    summary = {
        "two_km_mode": two_km_mode,
        "zstd_backend": detect_zst_backend(),
        "read_counts": total_reads,
        "n_dropped_radar_gap_episodes": len(dropped_radar_gap),
        "dropped_radar_gap_episodes": dropped_radar_gap,
        "resolutions": {
            "3km": {"dir": str(dir_3km), "manifest": manifest_3km},
            "2km": {"dir": str(dir_2km), "manifest": manifest_2km},
        },
    }
    (out_root / "build_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


__all__ = [
    "DEFAULT_TWO_KM_MODE",
    "EpisodeArrays",
    "EpisodeRawSpec",
    "TWO_KM_CONFIG_MAP",
    "RADAR_GAP_PREFIXES",
    "build_dual_resolution_shards",
    "create_tar_zst_from_dir",
    "detect_zst_backend",
    "extract_tar_zst",
    "iter_tar_zst_members",
    "radar_gap_substitutions",
    "read_episode_dual_resolution",
    "resolve_dual_grids",
]
