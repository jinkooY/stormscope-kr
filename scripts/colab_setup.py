"""Colab Ultra environment installer & NVMe stager with wheel-cache + index fallback."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Sequence

REQUIRED_RUNTIME_IMPORTS: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy>=1.26"),
    ("yaml", "PyYAML>=6.0"),
    ("pyproj", "pyproj>=3.6"),
    ("netCDF4", "netCDF4>=1.6"),
    ("scipy", "scipy>=1.11"),
    ("zstandard", "zstandard>=0.22"),
    ("einops", "einops>=0.7"),
    ("safetensors", "safetensors>=0.4"),
    ("earth2grid", "earth2grid"),
    ("earth2studio", "earth2studio<=0.20.0"),
    ("physicsnemo", "nvidia-physicsnemo"),
    ("natten", "natten"),
)


def _run(cmd: Sequence[str], *, check: bool = True, env: dict[str, str] | None = None) -> int:
    print("+", " ".join(str(x) for x in cmd), flush=True)
    proc = subprocess.run([str(x) for x in cmd], env=env, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(map(str, cmd))}")
    return int(proc.returncode)


def _detect_torch_and_gpu() -> tuple[str, str, str, list[str]]:
    import torch

    base_ver = torch.__version__.split("+")[0]
    cuda_ver = str(torch.version.cuda or "")
    sm_arch = ""
    arch_list: list[str] = []
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        sm_arch = f"sm_{props.major}{props.minor}"
        arch_list = list(torch.cuda.get_arch_list()) if hasattr(torch.cuda, "get_arch_list") else []
        print(f"Detected GPU={props.name} arch={sm_arch} torch={torch.__version__} cuda={cuda_ver}")
    else:
        print(f"Detected CPU-only torch={torch.__version__}")
    return base_ver, cuda_ver, sm_arch, arch_list


def _ensure_blackwell_torch_if_needed(sm_arch: str, arch_list: list[str]) -> None:
    if sm_arch == "sm_120" and arch_list and "sm_120" not in arch_list:
        print("Blackwell G4 (sm_120) missing in current torch arch_list; upgrading torch from cu128...", flush=True)
        _run([
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            "torch>=2.8",
            "--index-url",
            "https://download.pytorch.org/whl/cu128",
        ])


def _write_torch_constraint(constraint_path: Path) -> str:
    import torch

    base_ver = torch.__version__.split("+")[0]
    constraint_path.write_text(f"torch=={base_ver}\n", encoding="utf-8")
    return base_ver


def _install_earth2grid(wheels_dir: Path, constraint_path: Path) -> None:
    try:
        __import__("earth2grid")
        return
    except ImportError:
        pass

    e2g_whls = sorted(wheels_dir.glob("earth2grid-*.whl")) if wheels_dir.is_dir() else []
    env_cpu = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    if e2g_whls:
        rc = _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-deps",
                "--no-index",
                str(e2g_whls[-1]),
            ],
            check=False,
            env=env_cpu,
        )
        if rc == 0:
            return

    e2g_tar = wheels_dir / "e2g.tar.gz"
    if e2g_tar.is_file():
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(e2g_tar, "r:gz") as tf:
                try:
                    tf.extractall(tmp, filter="data")
                except TypeError:
                    tf.extractall(tmp)
            src_dirs = [p for p in Path(tmp).iterdir() if p.is_dir()]
            if src_dirs:
                _run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "-c",
                        str(constraint_path),
                        "--no-build-isolation",
                        "--no-deps",
                        str(src_dirs[0]),
                    ],
                    env=env_cpu,
                )


def _missing_specs() -> list[str]:
    missing: list[str] = []
    for mod_name, pip_spec in REQUIRED_RUNTIME_IMPORTS:
        try:
            __import__(mod_name)
        except ImportError:
            missing.append(pip_spec)
    return missing


def install_runtime(*, repo_dir: Path, wheels_dir: Path, extras: str) -> None:
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    print(f"Colab setup: Python {sys.version.split()[0]} ({py_tag}) repo={repo_dir} wheels={wheels_dir}")

    _, _, sm_arch, arch_list = _detect_torch_and_gpu()
    _ensure_blackwell_torch_if_needed(sm_arch, arch_list)

    constraint_path = Path(tempfile.gettempdir()) / "stormscope_torch_constraint.txt"
    _write_torch_constraint(constraint_path)
    _install_earth2grid(wheels_dir, constraint_path)

    target = str(repo_dir) if not extras else f"{repo_dir}[{extras}]"

    # 1. Try cached wheels offline first (fast path when matching Python/CUDA wheels exist)
    if wheels_dir.is_dir() and any(wheels_dir.glob("*.whl")):
        rc = _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-index",
                "--find-links",
                str(wheels_dir),
                "-c",
                str(constraint_path),
                "-e",
                target,
            ],
            check=False,
        )
        if rc == 0 and not _missing_specs():
            print("Installed StormScope-KR offline from cached wheels.")
            return

    # 2. Fallback: install editable package + only missing runtime deps from wheels + PyPI + NATTEN index
    _run([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--no-deps",
        "-e",
        str(repo_dir),
    ])
    missing = _missing_specs()
    if missing:
        print(f"Installing missing packages with index fallback: {missing}", flush=True)
        find_links_args = ["--find-links", str(wheels_dir)] if wheels_dir.is_dir() else []
        natten_only = [m for m in missing if m == "natten"]
        other_pkgs = [m for m in missing if m != "natten"]
        if natten_only:
            import torch

            torch_base = torch.__version__.split("+")[0]
            parts = torch_base.split(".")
            torch_mm = f"torch{parts[0]}{parts[1]}0"
            cu_raw = str(torch.version.cuda or "").replace(".", "")
            cu_tag = f"cu{cu_raw}" if cu_raw else "cpu"
            natten_tag = f"+{torch_mm}{cu_tag}"
            natten_idx = f"https://shi-labs.com/natten/whl/{cu_tag}/{torch_mm}/index.html"
            installed_natten = False
            for extra_args in (
                ["-f", "https://whl.natten.org", f"natten==0.21.7{natten_tag}"],
                ["-f", "https://whl.natten.org", "natten<=0.21.7", "--only-binary", "natten"],
                ["--extra-index-url", natten_idx, "natten<=0.21.7", "--only-binary", "natten"],
                ["natten<=0.21.7"],
            ):
                rc = _run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        *find_links_args,
                        "-c",
                        str(constraint_path),
                        *extra_args,
                    ],
                    check=False,
                )
                if rc == 0:
                    installed_natten = True
                    break
            if not installed_natten:
                raise RuntimeError("Failed to install natten wheel compatible with current torch/CUDA.")
        if other_pkgs:
            _run([
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                *find_links_args,
                "-c",
                str(constraint_path),
                *other_pkgs,
            ])

    still_missing = _missing_specs()
    if still_missing:
        raise RuntimeError(f"Post-install verification failed; missing modules: {still_missing}")
    print("All required runtime modules verified successfully.")


def _copy_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    if shutil.which("rsync"):
        _run(["rsync", "-a", f"{src}/", f"{dst}/"])
    else:
        shutil.copytree(src, dst, dirs_exist_ok=True)


def stage_assets(
    *,
    pkg_src: Path | None,
    pkg_dst: Path,
    shards_src: Path | None,
    fallback_shards_src: Path | None,
    shards_dst: Path,
) -> None:
    if pkg_src is not None and pkg_src.is_dir():
        _copy_tree(pkg_src, pkg_dst)
        print(f"Staged model package -> {pkg_dst}")

    chosen_shards: Path | None = None
    if shards_src is not None and (shards_src / "manifest.json").is_file():
        chosen_shards = shards_src
    elif fallback_shards_src is not None and (fallback_shards_src / "manifest.json").is_file():
        chosen_shards = fallback_shards_src
    elif shards_src is not None and shards_src.is_dir() and any(shards_src.glob("*.tar.zst")):
        chosen_shards = shards_src

    if chosen_shards is not None:
        _copy_tree(chosen_shards, shards_dst)
        print(f"Staged shards ({chosen_shards}) -> {shards_dst}")
    else:
        print("Warning: no shards manifest found at primary or fallback source.", file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Setup StormScope-KR Colab runtime and stage NVMe assets.")
    ap.add_argument("--repo-dir", type=Path, default=Path.cwd())
    ap.add_argument("--wheels-dir", type=Path, default=Path("/content/drive/MyDrive/stormscope_kr/wheels"))
    ap.add_argument("--extras", default="data,train", help="Optional extras string (e.g., 'data,train').")
    ap.add_argument("--stage-only", action="store_true", help="Skip pip install and only stage NVMe assets.")
    ap.add_argument("--pkg-src", type=Path, default=None)
    ap.add_argument("--pkg-dst", type=Path, default=Path("/content/local_pkg"))
    ap.add_argument("--shards-src", type=Path, default=None)
    ap.add_argument("--fallback-shards-src", type=Path, default=None)
    ap.add_argument("--shards-dst", type=Path, default=Path("/content/local_data/kr_3km"))
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.stage_only:
        install_runtime(repo_dir=args.repo_dir, wheels_dir=args.wheels_dir, extras=args.extras)
    if args.pkg_src is not None or args.shards_src is not None or args.fallback_shards_src is not None:
        stage_assets(
            pkg_src=args.pkg_src,
            pkg_dst=args.pkg_dst,
            shards_src=args.shards_src,
            fallback_shards_src=args.fallback_shards_src,
            shards_dst=args.shards_dst,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
