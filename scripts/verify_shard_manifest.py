#!/usr/bin/env python3
"""Verify a dual-resolution shard directory against its manifest.json files (stdlib only).

Checks, for each ``<shards_root>/{3km,2km}/manifest.json``:
  - every listed ``shard_file`` exists with the recorded ``size_bytes`` (and ``sha256`` unless --no-hash)
  - the ``static_file`` exists
  - no stray ``shard_*.tar.zst`` files sit next to the manifest (left over from an older build)

Used before uploading shards to Google Drive (catches a daemon rebuild in progress) and after
pulling them onto the MI300X instance (catches truncated or corrupted transfers).

Exit code 0 = all resolutions consistent, 1 = mismatch, 2 = usage / missing manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

RESOLUTIONS = ("3km", "2km")


def _sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def verify_resolution(res_dir: Path, *, check_hash: bool = True) -> tuple[list[str], dict]:
    """Return (problems, summary) for one resolution directory."""
    problems: list[str] = []
    manifest_path = res_dir / "manifest.json"
    if not manifest_path.is_file():
        return [f"{res_dir}: manifest.json missing"], {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = manifest.get("shards") or []

    listed: set[str] = set()
    n_eps = 0
    total_bytes = 0
    for entry in shards:
        name = entry["shard_file"]
        listed.add(name)
        n_eps += int(entry.get("n_episodes", 0))
        path = res_dir / name
        if not path.is_file():
            problems.append(f"{res_dir.name}/{name}: missing")
            continue
        size = path.stat().st_size
        total_bytes += size
        want_size = entry.get("size_bytes")
        if want_size is not None and size != int(want_size):
            problems.append(f"{res_dir.name}/{name}: size {size} != manifest {want_size}")
            continue
        want_sha = entry.get("sha256")
        if check_hash and want_sha and _sha256(path) != want_sha:
            problems.append(f"{res_dir.name}/{name}: sha256 mismatch")

    static_file = manifest.get("static_file")
    if static_file and not (res_dir / Path(static_file).name).is_file():
        problems.append(f"{res_dir.name}/{static_file}: static file missing")

    stray = sorted(p.name for p in res_dir.glob("shard_*.tar.zst") if p.name not in listed)
    for name in stray:
        problems.append(f"{res_dir.name}/{name}: not listed in manifest (stale shard)")

    if int(manifest.get("n_episodes", n_eps)) != n_eps:
        problems.append(f"{res_dir.name}: manifest n_episodes {manifest.get('n_episodes')} != sum over shards {n_eps}")

    summary = {"n_shards": len(shards), "n_episodes": n_eps, "bytes": total_bytes}
    return problems, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("shards_root", type=Path, help="Directory containing 3km/ and 2km/ subdirectories.")
    ap.add_argument("--no-hash", action="store_true", help="Skip sha256 (size/existence checks only).")
    ap.add_argument(
        "--require-same-episodes",
        action="store_true",
        help="Fail unless 3km and 2km hold the same episode count.",
    )
    args = ap.parse_args(argv)

    if not args.shards_root.is_dir():
        print(f"ERROR: {args.shards_root} is not a directory", file=sys.stderr)
        return 2

    all_problems: list[str] = []
    counts: dict[str, int] = {}
    found_any = False
    for res in RESOLUTIONS:
        res_dir = args.shards_root / res
        if not res_dir.is_dir():
            all_problems.append(f"{res}: directory missing")
            continue
        found_any = True
        problems, summary = verify_resolution(res_dir, check_hash=not args.no_hash)
        all_problems.extend(problems)
        if summary:
            counts[res] = summary["n_episodes"]
            print(
                f"[{res}] shards={summary['n_shards']} episodes={summary['n_episodes']} "
                f"size={summary['bytes'] / 1e9:.2f} GB problems={len(problems)}"
            )
    if not found_any:
        print(f"ERROR: no 3km/ or 2km/ under {args.shards_root}", file=sys.stderr)
        return 2
    if args.require_same_episodes and len(set(counts.values())) > 1:
        all_problems.append(f"episode counts differ across resolutions: {counts}")

    for p in all_problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    print("OK" if not all_problems else f"FAILED ({len(all_problems)} problems)")
    return 0 if not all_problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
