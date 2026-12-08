"""Repack LoRA-trained StormScope Flash experts into flash-mdlus-v1 (.mdlus + registry.json)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import torch

from stormscope_kr.model.flash_unwrapper import UnwrappedFlashExpert
from stormscope_kr.model.lora import extract_merged_state_dict


def compute_file_sha256(path: str | Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _cast_state_dict_to_reference(
    state_dict: dict[str, torch.Tensor],
    reference_state_dict: dict[str, torch.Tensor],
    *,
    verify_keys: bool = True,
) -> dict[str, torch.Tensor]:
    if verify_keys:
        missing = sorted(set(reference_state_dict) - set(state_dict))
        unexpected = sorted(set(state_dict) - set(reference_state_dict))
        if missing or unexpected:
            raise KeyError(
                f"Merged state_dict keys do not match source .mdlus: "
                f"missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
    casted: dict[str, torch.Tensor] = {}
    schedule_buffers = {"sigma_grid", "time_grid", "block_boundaries"}
    for key, val in state_dict.items():
        ref = reference_state_dict.get(key)
        if key in schedule_buffers and ref is not None:
            casted[key] = ref.detach().cpu().contiguous()
            continue
        tensor = val.detach().cpu()
        if ref is not None and tensor.dtype != ref.dtype:
            tensor = tensor.to(dtype=ref.dtype)
        casted[key] = tensor.contiguous()
    return casted


def repack_mdlus_file(
    source_mdlus_path: str | Path,
    output_mdlus_path: str | Path,
    merged_state_dict: dict[str, torch.Tensor],
    *,
    args_override: Mapping[str, Any] | None = None,
    metadata_override: Mapping[str, Any] | None = None,
    verify_keys: bool = True,
    match_reference_dtypes: bool = True,
) -> dict[str, Any]:
    """Write a ``flash-mdlus-v1`` ``.mdlus`` ZIP archive using ``args.json`` & ``metadata.json`` from ``source_mdlus_path``."""
    src = Path(source_mdlus_path)
    dst = Path(output_mdlus_path)
    if dst.suffix != ".mdlus":
        raise ValueError(f"Output checkpoint path must end with .mdlus, got {dst}")

    with zipfile.ZipFile(src, "r") as zf:
        args_bytes = zf.read("args.json")
        metadata_bytes = zf.read("metadata.json")
        if verify_keys or match_reference_dtypes:
            ref_buf = io.BytesIO(zf.read("model.pt"))
            ref_sd = torch.load(ref_buf, map_location="cpu", weights_only=False)
        else:
            ref_sd = {}

    if args_override is not None:
        args_bytes = json.dumps(args_override).encode("utf-8")
    if metadata_override is not None:
        metadata_bytes = json.dumps(metadata_override).encode("utf-8")

    if match_reference_dtypes and ref_sd:
        final_sd = _cast_state_dict_to_reference(merged_state_dict, ref_sd, verify_keys=verify_keys)
    elif verify_keys and ref_sd:
        missing = sorted(set(ref_sd) - set(merged_state_dict))
        unexpected = sorted(set(merged_state_dict) - set(ref_sd))
        if missing or unexpected:
            raise KeyError(
                f"Merged state_dict keys mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
        final_sd = {k: v.detach().cpu().contiguous() for k, v in merged_state_dict.items()}
    else:
        final_sd = {k: v.detach().cpu().contiguous() for k, v in merged_state_dict.items()}

    model_buf = io.BytesIO()
    torch.save(final_sd, model_buf)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_STORED) as out_zf:
        out_zf.writestr("model.pt", model_buf.getvalue())
        out_zf.writestr("args.json", args_bytes)
        out_zf.writestr("metadata.json", metadata_bytes)

    _atomic_write_bytes(dst, zip_buf.getvalue())
    size_bytes = dst.stat().st_size
    sha256 = compute_file_sha256(dst)
    return {
        "path": str(dst),
        "deployment_size_bytes": int(size_bytes),
        "deployment_sha256": sha256,
        "deployment_format": "flash-mdlus-v1",
    }


def update_registry_json(
    source_registry_path: str | Path,
    output_registry_path: str | Path,
    updated_experts: Mapping[str, Mapping[str, Any]],
    *,
    kind: str = "mrms",
    model_name: str = "3km_10min_flash",
) -> dict[str, Any]:
    """Update ``deployment_size_bytes``, ``deployment_sha256``, and ``deployment_format`` in ``registry.json``."""
    src = Path(source_registry_path)
    dst = Path(output_registry_path)
    registry = json.loads(src.read_text(encoding="utf-8"))

    if kind not in registry or "models" not in registry[kind]:
        raise KeyError(f"registry.json missing '{kind}.models' section")
    models = registry[kind]["models"]
    if model_name not in models:
        raise KeyError(f"registry.json missing model '{kind}.models.{model_name}'")

    entry = deepcopy(models[model_name])
    checkpoints = entry.get("checkpoints", [])
    by_name = {spec["name"]: spec for spec in checkpoints}
    for region, info in updated_experts.items():
        if region not in by_name:
            raise KeyError(f"Checkpoint spec for expert '{region}' not found in registry.json")
        spec = by_name[region]
        spec["deployment_format"] = str(info.get("deployment_format", "flash-mdlus-v1"))
        spec["deployment_size_bytes"] = int(info["deployment_size_bytes"])
        spec["deployment_sha256"] = str(info["deployment_sha256"])
        if "rel_path" in info and info["rel_path"]:
            spec["path"] = str(info["rel_path"])

    registry[kind]["models"][model_name] = entry
    _atomic_write_bytes(dst, (json.dumps(registry, indent=2) + "\n").encode("utf-8"))
    return registry


def repack_experts_to_package(
    experts: Mapping[str, Any],
    source_pkg_dir: str | Path,
    output_pkg_dir: str | Path,
    *,
    kind: str = "mrms",
    model_name: str = "3km_10min_flash",
    copy_static_assets: bool = True,
    verify_keys: bool = True,
) -> dict[str, Any]:
    """Repack trained experts into a complete ``flash-mdlus-v1`` package directory."""
    src_root = Path(source_pkg_dir)
    out_root = Path(output_pkg_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    src_registry_path = src_root / "registry.json"
    registry = json.loads(src_registry_path.read_text(encoding="utf-8"))
    entry = registry[kind]["models"][model_name]

    if copy_static_assets:
        for item in src_root.iterdir():
            if item.is_file() and item.name != "registry.json":
                shutil.copy2(item, out_root / item.name)

    updated_records: dict[str, dict[str, Any]] = {}
    for spec in entry["checkpoints"]:
        region = spec["name"]
        rel_path = spec["path"]
        src_mdlus = src_root / rel_path
        dst_mdlus = out_root / rel_path
        if region in experts:
            expert = experts[region]
            if isinstance(expert, UnwrappedFlashExpert):
                merged_sd = expert.extract_merged_state_dict()
            elif isinstance(expert, dict):
                merged_sd = expert
            else:
                merged_sd = extract_merged_state_dict(expert)
        else:
            # Copy unmodified expert verbatim if not provided
            dst_mdlus.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_mdlus, dst_mdlus)
            updated_records[region] = {
                "path": str(dst_mdlus),
                "deployment_size_bytes": dst_mdlus.stat().st_size,
                "deployment_sha256": compute_file_sha256(dst_mdlus),
                "deployment_format": "flash-mdlus-v1",
            }
            continue

        info = repack_mdlus_file(
            src_mdlus,
            dst_mdlus,
            merged_sd,
            verify_keys=verify_keys,
        )
        updated_records[region] = info

    out_registry = update_registry_json(
        src_registry_path,
        out_root / "registry.json",
        updated_records,
        kind=kind,
        model_name=model_name,
    )
    return {
        "package_dir": str(out_root),
        "experts": updated_records,
        "registry": out_registry,
    }
