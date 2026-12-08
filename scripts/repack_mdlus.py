"""CLI to merge LoRA checkpoint weights and repack into flash-mdlus-v1 (.mdlus + registry.json)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch

from stormscope_kr.config import load_config
from stormscope_kr.model.flash_unwrapper import unwrap_flash_experts
from stormscope_kr.model.lora import load_trainable_state_dict
from stormscope_kr.model.repack import repack_experts_to_package


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Merge trained LoRA adapters into base Flash experts and repack flash-mdlus-v1."
    )
    ap.add_argument("--checkpoint", required=True, help="Path to AtomicCheckpointer .pt file (e.g., latest.pt).")
    ap.add_argument("--source-pkg", required=True, help="Source StormScope package dir containing base .mdlus & registry.json.")
    ap.add_argument("--out-pkg", required=True, help="Output directory for repacked .mdlus & updated registry.json.")
    ap.add_argument("--config", default="configs/kr_3km.yaml", help="Experiment YAML config (for LoRASpec).")
    ap.add_argument("--kind", choices=("mrms", "goes"), default="mrms", help="StormScope model branch.")
    ap.add_argument("--model-name", default="3km_10min_flash", help="Variant name inside registry.json.")
    ap.add_argument("--no-copy-assets", action="store_true", help="Do not copy static .npy/config.json files.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)

    from earth2studio.models.auto import Package
    from earth2studio.models.nn.stormscope_flash import load_flash_experts
    from earth2studio.models.px import StormScopeGOES, StormScopeMRMS

    src_pkg_dir = Path(args.source_pkg).resolve()
    pkg = Package("file://" + str(src_pkg_dir).rstrip("/"))
    model_cls = StormScopeMRMS if args.kind == "mrms" else StormScopeGOES
    _, entry = model_cls._resolve_model_entry(pkg, args.model_name)
    stages = load_flash_experts(pkg, entry, args.kind)
    raw_experts: dict[str, Any] = {s["name"]: s["model"] for s in stages}

    unwrapped = unwrap_flash_experts(raw_experts, cfg.lora)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_experts = ckpt.get("experts", {})
    for name, mod in unwrapped.items():
        if name in saved_experts:
            load_trainable_state_dict(mod, saved_experts[name], strict=True)

    result = repack_experts_to_package(
        unwrapped,
        src_pkg_dir,
        args.out_pkg,
        kind=args.kind,
        model_name=args.model_name,
        copy_static_assets=not args.no_copy_assets,
    )
    print(
        json.dumps(
            {
                "package_dir": result["package_dir"],
                "experts": result["experts"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
