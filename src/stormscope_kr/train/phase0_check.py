"""Phase 0 GPU/NATTEN/FlashDiT forward+backward verification utility."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from stormscope_kr.config import build_grid_from_config, load_config
from stormscope_kr.model.flash_unwrapper import unwrap_flash_experts
from stormscope_kr.model.rocm_compat import configure_natten_backend
from stormscope_kr.train.stage_a import StageATrainer, stage_a_flow_matching_step


def _switch_natten_fallback_backend() -> str | None:
    """Switch NATTEN to PyTorch/FlexAttention fallback if default FNA kernel fails on sm_120."""
    try:
        import natten

        if hasattr(natten, "set_backend"):
            natten.set_backend("flex-attention")
            return "flex-attention"
        if hasattr(natten, "use_flex_attention"):
            natten.use_flex_attention(True)
            return "flex-attention"
    except Exception:
        return None
    return None


def _run_step_once(
    experts: dict[str, Any],
    batch: dict[str, Any],
    coord_norm_profile: str,
    n_input_frames: int,
    target_branch: str = "mrms",
) -> tuple[float, int]:
    for mod in experts.values():
        mod.zero_grad(set_to_none=True)
    loss, info = stage_a_flow_matching_step(
        experts,
        batch,
        target_branch=target_branch,
        coord_norm_profile=coord_norm_profile,
        n_input_frames=n_input_frames,
        use_heavy_echo_weights=False,
        expert_name="low",
        interval_idx=0,
    )
    loss.backward()
    grad_nonzero = sum(
        1
        for p in experts["low"].parameters()
        if p.requires_grad and p.grad is not None and float(p.grad.abs().max()) > 0
    )
    if not torch.isfinite(loss) or grad_nonzero <= 0:
        raise RuntimeError(f"Non-finite loss or zero gradients: loss={loss.item()} grads={grad_nonzero}")
    return float(info["loss"]), grad_nonzero


def run_phase0_kernel_check(
    *,
    config_path: str | Path = "configs/kr_3km.yaml",
    pkg_dir: str | Path | None = None,
    shards_dir: str | Path | None = None,
    height: int = 200,
    width: int = 200,
    natten_backend_mode: str | None = None,
) -> dict[str, Any]:
    """Verify CUDA/ROCm arch, NATTEN forward+backward, and optional real-shard Stage A overfit smoke."""
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    natten_info = configure_natten_backend(natten_backend_mode)
    report: dict[str, Any] = {
        "torch_version": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "is_rocm": bool(natten_info["is_rocm"]),
        "natten_setup": natten_info,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "target_branch": cfg.target_branch,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        report["gpu_name"] = props.name
        report["sm_arch"] = getattr(props, "gcnArchName", None) or f"sm_{props.major}{props.minor}"
        report["vram_gib"] = round(props.total_memory / (1024**3), 2)
        torch.cuda.reset_peak_memory_stats(device)

    if pkg_dir is not None:
        from earth2studio.models.auto import Package
        from earth2studio.models.nn.stormscope_flash import load_flash_experts
        from earth2studio.models.px import StormScopeGOES, StormScopeMRMS

        pkg = Package("file://" + str(Path(pkg_dir).resolve()).rstrip("/"))
        model_cls = StormScopeGOES if cfg.target_branch == "goes" else StormScopeMRMS
        _, entry = model_cls._resolve_model_entry(pkg, "3km_10min_flash")
        stages = load_flash_experts(pkg, entry, cfg.target_branch)
        raw_experts = {s["name"]: s["model"].to(device) for s in stages}
        grid = build_grid_from_config(cfg)
        h, w = (height, width) if (height, width) != (200, 200) else grid.shape
        lat = torch.as_tensor(grid.lat[:h, :w], dtype=torch.float32, device=device)
        lon = torch.as_tensor(grid.lon[:h, :w], dtype=torch.float32, device=device)
    else:
        raise ValueError("Pass --pkg <hf_goes_mrms_dir> for real FlashModel Phase 0 kernel check.")

    experts = unwrap_flash_experts(raw_experts, cfg.lora, block_checkpointing=cfg.stage_a.block_checkpointing)
    for mod in experts.values():
        mod.train()

    batch = {
        "goes": torch.randn((1, cfg.data.n_input_frames + 1, 8, h, w), device=device),
        "mrms": torch.randn((1, cfg.data.n_input_frames + 1, 3, h, w), device=device),
        "lat": lat,
        "lon": lon,
        "t0_utc": ["2025-07-17T06:00:00Z"],
        "nexrad_proximity": torch.rand((h, w), device=device),
        "topo": torch.rand((h, w), device=device),
        "already_normalized": True,
    }
    natten_backend = str(natten_info["backend"])
    t0 = time.perf_counter()
    try:
        loss_val, grad_nonzero = _run_step_once(
            experts, batch, cfg.coord_norm_profile, cfg.data.n_input_frames, target_branch=cfg.target_branch
        )
    except RuntimeError as exc:
        fb = _switch_natten_fallback_backend()
        if fb is None:
            fb_info = configure_natten_backend("sdpa")
            fb = str(fb_info["backend"])
        natten_backend = fb
        report["natten_fallback_reason"] = str(exc)
        loss_val, grad_nonzero = _run_step_once(
            experts, batch, cfg.coord_norm_profile, cfg.data.n_input_frames, target_branch=cfg.target_branch
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        report["peak_vram_gib"] = round(torch.cuda.max_memory_reserved(device) / (1024**3), 3)
    report["step_time_s"] = round(time.perf_counter() - t0, 3)

    report["natten_backend"] = natten_backend
    report["stage_a_loss"] = loss_val
    report["nonzero_grad_tensors"] = grad_nonzero

    if shards_dir is not None:
        from torch.utils.data import DataLoader
        from stormscope_kr.data.dataset import StormScopeDataset

        ds = StormScopeDataset(
            shards_dir,
            split=None,
            n_input_frames=cfg.data.n_input_frames,
            n_target_frames=cfg.data.n_target_frames,
            coord_norm=cfg.coord_norm_profile,
        )
        if len(ds) == 0:
            raise ValueError(f"No shard windows found under {shards_dir}")
        loader = DataLoader(ds, batch_size=1, shuffle=False)
        params = [p for m in experts.values() for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.stage_a.lr)
        trainer = StageATrainer(
            experts,
            opt,
            coord_norm_profile=cfg.coord_norm_profile,
            n_input_frames=cfg.data.n_input_frames,
            precision=cfg.colab.precision if device.type == "cuda" else "fp32",
            device=device,
        )
        res = trainer.train(loader, max_steps=2)
        report["shard_smoke_windows"] = len(ds)
        report["shard_smoke_losses"] = [h_item["loss"] for h_item in res["history"]]

    report["status"] = "PASS" if grad_nonzero > 0 else "FAIL"
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="StormScope-KR Phase 0 NATTEN/FlashDiT kernel check.")
    ap.add_argument("--config", default="configs/kr_3km.yaml")
    ap.add_argument("--pkg", required=True, help="Path to StormScope hf_goes_mrms package directory.")
    ap.add_argument("--shards-dir", default=None, help="Optional staged shard dir for 2-step smoke check.")
    ap.add_argument("--height", type=int, default=200)
    ap.add_argument("--width", type=int, default=200)
    ap.add_argument(
        "--natten-backend",
        default=None,
        choices=("auto", "native", "natten_flex", "sdpa"),
        help="Override NATTEN backend (defaults to STORMSCOPE_NATTEN_BACKEND or auto).",
    )
    args = ap.parse_args(argv)
    report = run_phase0_kernel_check(
        config_path=args.config,
        pkg_dir=args.pkg,
        shards_dir=args.shards_dir,
        height=args.height,
        width=args.width,
        natten_backend_mode=args.natten_backend,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
