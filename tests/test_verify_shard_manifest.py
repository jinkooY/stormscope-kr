"""Tests for scripts/verify_shard_manifest.py (used before Drive upload and after MI300X pull)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_shard_manifest.py"


@pytest.fixture()
def vsm():
    spec = importlib.util.spec_from_file_location("verify_shard_manifest_under_test", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _make_res(root: Path, res: str, shards: dict[str, tuple[bytes, int]]) -> Path:
    d = root / res
    d.mkdir(parents=True)
    entries = []
    for name, (payload, n_eps) in shards.items():
        (d / name).write_bytes(payload)
        entries.append(
            {
                "shard_file": name,
                "n_episodes": n_eps,
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    static = f"static_kr_{res}.npz"
    (d / static).write_bytes(b"static")
    manifest = {
        "static_file": static,
        "n_shards": len(entries),
        "n_episodes": sum(e["n_episodes"] for e in entries),
        "shards": entries,
    }
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return d


@pytest.fixture()
def good_root(tmp_path: Path) -> Path:
    for res in ("3km", "2km"):
        _make_res(
            tmp_path,
            res,
            {
                f"shard_train_kr_{res}_0000.tar.zst": (b"a" * 100, 3),
                f"shard_test_kr_{res}_0000.tar.zst": (b"b" * 50, 2),
            },
        )
    return tmp_path


def test_consistent_dir_passes(vsm, good_root):
    assert vsm.main([str(good_root), "--require-same-episodes"]) == 0


def test_corrupted_shard_fails_hash_but_not_size_only(vsm, good_root):
    p = good_root / "3km" / "shard_train_kr_3km_0000.tar.zst"
    p.write_bytes(b"x" * 100)  # same size, different content
    assert vsm.main([str(good_root)]) == 1
    assert vsm.main([str(good_root), "--no-hash"]) == 0


def test_truncated_missing_and_stray_shards_fail(vsm, good_root):
    (good_root / "2km" / "shard_test_kr_2km_0000.tar.zst").write_bytes(b"b" * 10)
    problems, _ = vsm.verify_resolution(good_root / "2km")
    assert any("size" in p for p in problems)

    (good_root / "3km" / "shard_test_kr_3km_0000.tar.zst").unlink()
    (good_root / "3km" / "shard_train_kr_3km_0009.tar.zst").write_bytes(b"old")
    problems, _ = vsm.verify_resolution(good_root / "3km")
    assert any("missing" in p for p in problems)
    assert any("stale shard" in p for p in problems)


def test_episode_count_mismatch_across_resolutions(vsm, tmp_path):
    _make_res(tmp_path, "3km", {"shard_train_kr_3km_0000.tar.zst": (b"a", 4)})
    _make_res(tmp_path, "2km", {"shard_train_kr_2km_0000.tar.zst": (b"a", 3)})
    assert vsm.main([str(tmp_path)]) == 0
    assert vsm.main([str(tmp_path), "--require-same-episodes"]) == 1


def test_missing_root_or_resolutions(vsm, tmp_path):
    assert vsm.main([str(tmp_path / "nope")]) == 2
    assert vsm.main([str(tmp_path)]) == 2
