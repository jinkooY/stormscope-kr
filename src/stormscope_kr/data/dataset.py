"""Local NVMe shard staging and PyTorch Dataset / IterableDataset for StormScope-KR."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from stormscope_kr.contracts import (
    GOES_MEANS,
    GOES_STDS,
    GOES_VARS,
    KR_COORD_NORM,
    MRMS_MEANS,
    MRMS_STDS,
    MRMS_VARS,
    US_COORD_NORM,
)
from stormscope_kr.data.invariants import load_invariants_npz
from stormscope_kr.data.shard_builder import extract_tar_zst, iter_tar_zst_members


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_if_needed(src: Path, dst: Path, expected_sha256: str | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        same_size = dst.stat().st_size == src.stat().st_size
        if same_size and (expected_sha256 is None or _sha256_file(dst) == expected_sha256):
            return
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def stage_shards(
    source_dir: str | Path,
    local_stage_dir: str | Path,
    *,
    split: str | None = None,
    extract: bool = True,
    verify_sha256: bool = True,
    manifest_name: str = "manifest.json",
) -> Path:
    """Copy `.tar.zst` shards + static assets from Drive/NAS to local NVMe and optionally extract."""
    src_root = Path(source_dir)
    dst_root = Path(local_stage_dir)
    dst_root.mkdir(parents=True, exist_ok=True)

    manifest_src = src_root / manifest_name
    shard_entries: list[dict[str, Any]] = []
    if manifest_src.is_file():
        manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
        _copy_if_needed(manifest_src, dst_root / manifest_name)
        static_file = manifest.get("static_file")
        if static_file and (src_root / static_file).is_file():
            _copy_if_needed(src_root / static_file, dst_root / static_file)
        for entry in manifest.get("shards", []):
            if split is not None and entry.get("split") != split:
                continue
            shard_entries.append(entry)
    else:
        for p in sorted(src_root.glob("static_*.npz")):
            _copy_if_needed(p, dst_root / p.name)
        for p in sorted(src_root.glob("*.tar.zst")):
            if split is not None and f"_{split}_" not in p.name:
                continue
            shard_entries.append({"shard_file": p.name, "sha256": None})

    extracted_root = dst_root / "extracted"
    for entry in shard_entries:
        fname = str(entry["shard_file"])
        src_shard = src_root / fname
        if not src_shard.is_file():
            raise FileNotFoundError(f"Missing shard referenced in manifest: {src_shard}")
        expected_sha = entry.get("sha256") if verify_sha256 else None
        dst_shard = dst_root / fname
        _copy_if_needed(src_shard, dst_shard, expected_sha)
        if verify_sha256 and expected_sha is not None:
            actual = _sha256_file(dst_shard)
            if actual != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for staged shard {dst_shard}: {actual} != {expected_sha}"
                )

        if extract:
            shard_stem = fname[:-8] if fname.endswith(".tar.zst") else Path(fname).stem
            target_dir = extracted_root / shard_stem
            marker = target_dir / ".staged.ok"
            marker_val = expected_sha or f"size:{dst_shard.stat().st_size}"
            if marker.is_file() and marker.read_text(encoding="utf-8").strip() == marker_val:
                continue
            if target_dir.exists():
                shutil.rmtree(target_dir)
            extract_tar_zst(dst_shard, target_dir)
            marker.write_text(marker_val, encoding="utf-8")

    return dst_root


def _load_static_bundle(
    root: Path,
    invariants_path: str | Path | None = None,
    invariants: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    bundle: dict[str, np.ndarray] = {}
    manifest_path = root / "manifest.json"
    static_candidates: list[Path] = []
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sf = manifest.get("static_file")
        if sf:
            static_candidates.append(root / sf)
    static_candidates.extend(sorted(root.glob("static_*.npz")))
    for cand in static_candidates:
        if cand.is_file():
            with np.load(cand, allow_pickle=False) as z:
                for key in ("lat", "lon", "invariants"):
                    if key in z:
                        bundle[key] = z[key].astype(np.float32)
            break

    if invariants_path is not None:
        inv_dict = load_invariants_npz(invariants_path)
        bundle["invariants"] = inv_dict["invariants"].astype(np.float32)
        bundle.setdefault("lat", inv_dict["lat"].astype(np.float32))
        bundle.setdefault("lon", inv_dict["lon"].astype(np.float32))
    if invariants is not None:
        bundle["invariants"] = np.asarray(invariants, dtype=np.float32)
    return bundle


def _normalize_goes(goes: np.ndarray) -> np.ndarray:
    means = np.asarray([GOES_MEANS[v] for v in GOES_VARS], dtype=np.float32)[:, None, None]
    stds = np.asarray([GOES_STDS[v] for v in GOES_VARS], dtype=np.float32)[:, None, None]
    return (goes - means[None, ...]) / stds[None, ...]


def _normalize_mrms(mrms: np.ndarray) -> np.ndarray:
    out = mrms.copy()
    for idx, var in enumerate(MRMS_VARS):
        if var in MRMS_MEANS:
            out[:, idx] = (out[:, idx] - MRMS_MEANS[var]) / MRMS_STDS[var]
        elif var == "glm_density":
            out[:, idx] = np.log1p(np.clip(out[:, idx], 0.0, None))
    return out


def _normalize_coords(lat: np.ndarray, lon: np.ndarray, profile: str) -> tuple[np.ndarray, np.ndarray]:
    if profile == "kr_v1":
        cfg = KR_COORD_NORM
    elif profile == "us_shift":
        cfg = US_COORD_NORM
    else:
        raise ValueError(f"Unknown coord_norm profile: {profile!r}")
    lat_n = ((lat - cfg["central_lat"]) / cfg["lat_scale"]).astype(np.float32)
    lon_n = ((lon - cfg["central_lon"]) / cfg["lon_scale"]).astype(np.float32)
    return lat_n, lon_n


def _build_window_sample(
    ep_id: str,
    split: str,
    npz_data: Mapping[str, np.ndarray],
    start: int,
    n_input_frames: int,
    n_target_frames: int,
    *,
    static_bundle: Mapping[str, np.ndarray],
    normalize: bool,
    coord_norm: str | None,
    category: str = "",
) -> dict[str, Any]:
    end = start + n_input_frames + n_target_frames
    goes_win = np.asarray(npz_data["goes"][start:end], dtype=np.float32)
    mrms_win = np.asarray(npz_data["mrms"][start:end], dtype=np.float32)
    if normalize:
        goes_win = _normalize_goes(goes_win)
        mrms_win = _normalize_mrms(mrms_win)

    goes_t = torch.from_numpy(goes_win)
    mrms_t = torch.from_numpy(mrms_win)
    times_raw = npz_data["times_utc"][start:end]
    times_list = [str(x) for x in times_raw.tolist()]

    sample: dict[str, Any] = {
        "episode_id": ep_id,
        "split": split,
        "category": category,
        "window_start": int(start),
        "times_utc": times_list,
        "goes": goes_t[:n_input_frames],
        "goes_target": goes_t[n_input_frames:],
        "mrms": mrms_t,
        "mrms_input": mrms_t[:n_input_frames],
        "mrms_target": mrms_t[n_input_frames:],
        "radar_valid": torch.from_numpy(np.asarray(npz_data["radar_valid"], dtype=bool)),
        "sat_valid": torch.from_numpy(np.asarray(npz_data["sat_valid"], dtype=bool)),
    }
    if "lat" in static_bundle and "lon" in static_bundle:
        lat_arr = static_bundle["lat"]
        lon_arr = static_bundle["lon"]
        sample["lat"] = torch.from_numpy(lat_arr)
        sample["lon"] = torch.from_numpy(lon_arr)
        if coord_norm is not None:
            lat_n, lon_n = _normalize_coords(lat_arr, lon_arr, coord_norm)
            sample["lat_norm"] = torch.from_numpy(lat_n)
            sample["lon_norm"] = torch.from_numpy(lon_n)
    if "invariants" in static_bundle:
        sample["invariants"] = torch.from_numpy(static_bundle["invariants"])
    return sample


@dataclass(frozen=True)
class _EpisodeWindowIndex:
    episode_id: str
    split: str
    npz_path: Path | None
    shard_path: Path | None
    member_name: str
    window_start: int
    category: str = ""


class StormScopeShardDataset(Dataset[dict[str, Any]]):
    """Map-style PyTorch Dataset over staged or `.tar.zst` StormScope-KR shards."""

    def __init__(
        self,
        shard_root: str | Path,
        *,
        split: str | None = None,
        n_input_frames: int = 6,
        n_target_frames: int = 12,
        stride_frames: int = 1,
        stage_to_dir: str | Path | None = None,
        invariants_path: str | Path | None = None,
        invariants: np.ndarray | None = None,
        normalize: bool = False,
        coord_norm: str | None = "kr_v1",
        verify_sha256: bool = True,
    ) -> None:
        if n_input_frames < 1 or n_target_frames < 1 or stride_frames < 1:
            raise ValueError("n_input_frames, n_target_frames, and stride_frames must be >= 1.")

        src_root = Path(shard_root)
        if stage_to_dir is not None:
            self.root = stage_shards(
                src_root,
                stage_to_dir,
                split=split,
                extract=True,
                verify_sha256=verify_sha256,
            )
        else:
            self.root = src_root

        self.split = split
        self.n_input_frames = int(n_input_frames)
        self.n_target_frames = int(n_target_frames)
        self.stride_frames = int(stride_frames)
        self.normalize = bool(normalize)
        self.coord_norm = coord_norm
        self.static_bundle = _load_static_bundle(
            self.root, invariants_path=invariants_path, invariants=invariants
        )
        self._archive_cache: dict[Path, dict[str, bytes]] = {}
        self.windows: list[_EpisodeWindowIndex] = self._build_index()

    def _build_index(self) -> list[_EpisodeWindowIndex]:
        win_len = self.n_input_frames + self.n_target_frames
        index: list[_EpisodeWindowIndex] = []
        manifest_path = self.root / "manifest.json"
        extracted_root = self.root / "extracted"

        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for shard_entry in manifest.get("shards", []):
                shard_split = str(shard_entry.get("split", ""))
                if self.split is not None and shard_split != self.split:
                    continue
                shard_file = str(shard_entry["shard_file"])
                shard_path = self.root / shard_file
                shard_stem = shard_file[:-8] if shard_file.endswith(".tar.zst") else Path(shard_file).stem
                extracted_dir = extracted_root / shard_stem
                for ep in shard_entry.get("episodes", []):
                    ep_id = str(ep["episode_id"])
                    ep_split = str(ep.get("split", shard_split))
                    ep_cat = str(ep.get("category", ""))
                    n_frames = len(ep["times_utc"])
                    if n_frames < win_len:
                        continue
                    npz_file = extracted_dir / f"{ep_id}.npz"
                    for start in range(0, n_frames - win_len + 1, self.stride_frames):
                        index.append(
                            _EpisodeWindowIndex(
                                episode_id=ep_id,
                                split=ep_split,
                                npz_path=npz_file if npz_file.is_file() else None,
                                shard_path=shard_path,
                                member_name=f"{ep_id}.npz",
                                window_start=start,
                                category=ep_cat,
                            )
                        )
            return index

        # Fallback: scan extracted directory or .tar.zst shards without manifest.
        if extracted_root.is_dir():
            for npz_file in sorted(extracted_root.rglob("*.npz")):
                ep_id = npz_file.stem
                meta_file = npz_file.with_suffix(".json")
                ep_split = "unknown"
                ep_cat = ""
                if meta_file.is_file():
                    meta_obj = json.loads(meta_file.read_text(encoding="utf-8"))
                    ep_split = str(meta_obj.get("split", "unknown"))
                    ep_cat = str(meta_obj.get("category", ""))
                if self.split is not None and ep_split != self.split:
                    continue
                with np.load(npz_file, allow_pickle=False) as z:
                    n_frames = int(z["goes"].shape[0])
                for start in range(0, n_frames - win_len + 1, self.stride_frames):
                    index.append(
                        _EpisodeWindowIndex(
                            episode_id=ep_id,
                            split=ep_split,
                            npz_path=npz_file,
                            shard_path=None,
                            member_name=npz_file.name,
                            window_start=start,
                            category=ep_cat,
                        )
                    )
            return index

        for shard_path in sorted(self.root.glob("*.tar.zst")):
            members = self._get_archive_members(shard_path)
            for name, raw in sorted(members.items()):
                if not name.endswith(".npz"):
                    continue
                ep_id = Path(name).stem
                meta_name = f"{ep_id}.json"
                ep_split = "unknown"
                ep_cat = ""
                if meta_name in members:
                    meta_obj = json.loads(members[meta_name].decode("utf-8"))
                    ep_split = str(meta_obj.get("split", "unknown"))
                    ep_cat = str(meta_obj.get("category", ""))
                if self.split is not None and ep_split != self.split:
                    continue
                with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                    n_frames = int(z["goes"].shape[0])
                for start in range(0, n_frames - win_len + 1, self.stride_frames):
                    index.append(
                        _EpisodeWindowIndex(
                            episode_id=ep_id,
                            split=ep_split,
                            npz_path=None,
                            shard_path=shard_path,
                            member_name=name,
                            window_start=start,
                            category=ep_cat,
                        )
                    )
        return index

    def _get_archive_members(self, shard_path: Path) -> dict[str, bytes]:
        if shard_path not in self._archive_cache:
            self._archive_cache[shard_path] = dict(iter_tar_zst_members(shard_path))
        return self._archive_cache[shard_path]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.windows[idx]
        if item.npz_path is not None and item.npz_path.is_file():
            with np.load(item.npz_path, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
        elif item.shard_path is not None:
            members = self._get_archive_members(item.shard_path)
            with np.load(io.BytesIO(members[item.member_name]), allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
        else:
            raise FileNotFoundError(f"Cannot locate data for episode {item.episode_id}")

        return _build_window_sample(
            item.episode_id,
            item.split,
            arrays,
            item.window_start,
            self.n_input_frames,
            self.n_target_frames,
            static_bundle=self.static_bundle,
            normalize=self.normalize,
            coord_norm=self.coord_norm,
            category=item.category,
        )


class StormScopeShardIterableDataset(IterableDataset[dict[str, Any]]):
    """Streaming IterableDataset reading `.tar.zst` shards sequentially across DataLoader workers."""

    def __init__(
        self,
        shard_root: str | Path,
        *,
        split: str | None = None,
        n_input_frames: int = 6,
        n_target_frames: int = 12,
        stride_frames: int = 1,
        invariants_path: str | Path | None = None,
        invariants: np.ndarray | None = None,
        normalize: bool = False,
        coord_norm: str | None = "kr_v1",
        shuffle_shards: bool = False,
        seed: int = 0,
    ) -> None:
        self.root = Path(shard_root)
        self.split = split
        self.n_input_frames = int(n_input_frames)
        self.n_target_frames = int(n_target_frames)
        self.stride_frames = int(stride_frames)
        self.normalize = bool(normalize)
        self.coord_norm = coord_norm
        self.shuffle_shards = bool(shuffle_shards)
        self.seed = int(seed)
        self.static_bundle = _load_static_bundle(
            self.root, invariants_path=invariants_path, invariants=invariants
        )

    def _list_shards(self) -> list[tuple[Path, str]]:
        manifest_path = self.root / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            out: list[tuple[Path, str]] = []
            for entry in manifest.get("shards", []):
                sp = str(entry.get("split", "unknown"))
                if self.split is not None and sp != self.split:
                    continue
                out.append((self.root / str(entry["shard_file"]), sp))
            return out

        out = []
        for p in sorted(self.root.glob("*.tar.zst")):
            if self.split is not None and f"_{self.split}_" not in p.name:
                continue
            out.append((p, self.split or "unknown"))
        return out

    def __iter__(self) -> Iterator[dict[str, Any]]:
        shards = self._list_shards()
        if self.shuffle_shards and shards:
            rng = np.random.default_rng(self.seed)
            order = rng.permutation(len(shards))
            shards = [shards[i] for i in order]

        worker = get_worker_info()
        if worker is not None:
            shards = shards[worker.id :: worker.num_workers]

        win_len = self.n_input_frames + self.n_target_frames
        for shard_path, default_split in shards:
            metas: dict[str, dict[str, Any]] = {}
            npz_buffers: dict[str, bytes] = {}
            for name, raw in iter_tar_zst_members(shard_path):
                stem = Path(name).stem
                if name.endswith(".json"):
                    metas[stem] = json.loads(raw.decode("utf-8"))
                elif name.endswith(".npz"):
                    npz_buffers[stem] = raw

            for ep_id in sorted(npz_buffers.keys()):
                meta = metas.get(ep_id, {})
                ep_split = str(meta.get("split", default_split))
                with np.load(io.BytesIO(npz_buffers[ep_id]), allow_pickle=False) as z:
                    arrays = {k: z[k] for k in z.files}
                n_frames = int(arrays["goes"].shape[0])
                for start in range(0, n_frames - win_len + 1, self.stride_frames):
                    yield _build_window_sample(
                        ep_id,
                        ep_split,
                        arrays,
                        start,
                        self.n_input_frames,
                        self.n_target_frames,
                        static_bundle=self.static_bundle,
                        normalize=self.normalize,
                        coord_norm=self.coord_norm,
                    )


StormScopeDataset = StormScopeShardDataset


__all__ = [
    "StormScopeDataset",
    "StormScopeShardDataset",
    "StormScopeShardIterableDataset",
    "stage_shards",
]
