"""Unit & smoke tests for StormScopeGOES (target_branch='goes') LoRA training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from stormscope_kr.config import LoRASpec, load_config
from stormscope_kr.model.coord_norm import build_goes_condition, denormalize_goes, normalize_goes
from stormscope_kr.model.flash_unwrapper import unwrap_flash_experts
from stormscope_kr.train.stage_a import StageATrainer, stage_a_flow_matching_step
from stormscope_kr.train.stage_b import StageBTrainer, stage_b_unrolled_step
from stormscope_kr.train.synthetic_flash import build_synthetic_flash_experts
from stormscope_kr.train.val_eval import evaluate_goes_val_rollout_score


def _make_goes_batch(batch_size: int = 2, n_frames: int = 10, h: int = 16, w: int = 16) -> dict:
    lat = torch.linspace(32.5, 39.0, h).unsqueeze(1).expand(h, w)
    lon = torch.linspace(123.5, 132.0, w).unsqueeze(0).expand(h, w)
    goes = torch.zeros((batch_size, n_frames, 8, h, w), dtype=torch.float32)
    goes[:, :, :3] = 0.25  # VI* albedo
    goes[:, :, 3:] = 275.0  # IR/WV/SW brightness temp K
    goes = goes + 0.01 * torch.randn_like(goes)
    topo = torch.rand((h, w), dtype=torch.float32)
    prox = torch.rand((h, w), dtype=torch.float32)
    valid = torch.ones((h, w), dtype=torch.bool)
    return {
        "goes": goes,
        "lat": lat,
        "lon": lon,
        "t0_utc": ["2025-06-15T03:00:00Z"] * batch_size,
        "topo": topo,
        "nexrad_proximity": prox,
        "sat_valid": valid,
        "valid_mask": valid,
    }


def test_build_goes_condition_and_denorm_roundtrip() -> None:
    batch = _make_goes_batch(batch_size=2, n_frames=8, h=16, w=16)
    cond = build_goes_condition(
        batch["goes"][:, :6],
        batch["lat"],
        batch["lon"],
        batch["t0_utc"],
        batch["topo"],
        coord_norm_profile="kr_v1",
        conditioning_valid_mask=batch["sat_valid"],
    )
    assert cond.shape == (2, 53, 16, 16)
    assert torch.isfinite(cond).all()

    raw = batch["goes"][:, 6]
    norm = normalize_goes(raw)
    rt = denormalize_goes(norm)
    assert torch.allclose(raw, rt, atol=1e-4)


def test_goes_stage_a_and_stage_b_and_val_rollout() -> None:
    raw_experts = build_synthetic_flash_experts(
        height=16, width=16, in_chans=61, out_chans=8, embed_dim=32, depth=2, num_heads=4
    )
    lora = LoRASpec(
        rank=4,
        alpha=8,
        dropout=0.0,
        unfreeze_input_proj=False,
        unfreeze_output_heads=True,
        unfreeze_adaln=True,
    )
    experts = unwrap_flash_experts(raw_experts, lora)
    batch = _make_goes_batch(batch_size=2, n_frames=10, h=16, w=16)

    loss_a, info_a = stage_a_flow_matching_step(
        experts,
        batch,
        target_branch="goes",
        coord_norm_profile="kr_v1",
        n_input_frames=6,
    )
    assert torch.isfinite(loss_a)
    loss_a.backward()
    grad_count = sum(
        1 for ex in experts.values() for p in ex.parameters() if p.requires_grad and p.grad is not None
    )
    assert grad_count > 0
    for ex in experts.values():
        ex.zero_grad(set_to_none=True)

    loss_b, info_b = stage_b_unrolled_step(
        experts,
        batch,
        target_branch="goes",
        coord_norm_profile="kr_v1",
        n_input_frames=6,
        rollout_steps=2,
        ensemble_size=2,
    )
    assert torch.isfinite(loss_b)
    assert info_b["nfe"] == 5
    loss_b.backward()

    # Deterministic 5-NFE rollout eval on single-sample format
    sample = {
        "goes": batch["goes"][0],
        "lat": batch["lat"],
        "lon": batch["lon"],
        "t0_utc": "2025-06-15T03:00:00Z",
        "topo": batch["topo"],
        "nexrad_proximity": batch["nexrad_proximity"],
        "sat_valid": batch["sat_valid"],
    }
    metrics = evaluate_goes_val_rollout_score(
        experts, [sample], coord_norm_profile="kr_v1", n_input_frames=6, n_steps=4, device="cpu", precision="fp32"
    )
    assert np.isfinite(metrics["rollout_score"])
    assert metrics["n_cases"] == 1.0


def test_goes_a6000_configs_load() -> None:
    repo = Path(__file__).resolve().parents[1]
    c3 = load_config(repo / "configs" / "kr_goes_3km_a6000.yaml")
    c2 = load_config(repo / "configs" / "kr_goes_2km_compact_a6000.yaml")
    assert c3.target_branch == "goes" and c3.grid.expected_shape == (300, 316) and c3.stage_b.nfe == 5
    assert c2.target_branch == "goes" and c2.grid.expected_shape == (368, 384) and c2.warm_start_from == "kr_goes_3km_v1"


def test_nan_goes_target_channel_is_excluded_from_stage_a_and_b_loss() -> None:
    """Gemini J3-c: a missing GK2A target channel must not be scored as the normalized mean (0.0)."""
    from stormscope_kr.train.losses import finite_goes_target_mask

    tgt = torch.zeros(1, 8, 4, 4)
    tgt[0, 2] = float("nan")
    tgt[0, 5, 1, 1] = float("nan")
    m = finite_goes_target_mask(tgt, torch.ones(4, 4, dtype=torch.bool))
    assert m.shape == (1, 8, 4, 4)
    assert int(m[0, 2].sum()) == 0 and not bool(m[0, 5, 1, 1]) and int(m.sum()) == 8 * 16 - 16 - 1

    raw_experts = build_synthetic_flash_experts(
        height=16, width=16, in_chans=61, out_chans=8, embed_dim=32, depth=2, num_heads=4
    )
    lora = LoRASpec(rank=4, alpha=8, dropout=0.0, unfreeze_input_proj=False,
                    unfreeze_output_heads=True, unfreeze_adaln=True)
    experts = unwrap_flash_experts(raw_experts, lora)

    batch = _make_goes_batch(batch_size=1, n_frames=8, h=16, w=16)
    batch["goes"][:, 6] = float("nan")  # whole target frame missing
    loss_a, _ = stage_a_flow_matching_step(
        experts, batch, target_branch="goes", coord_norm_profile="kr_v1", n_input_frames=6,
        expert_name="middle", interval_idx=1,
    )
    assert float(loss_a.detach()) == 0.0

    batch = _make_goes_batch(batch_size=1, n_frames=8, h=16, w=16)
    batch["goes"][:, 6] = float("nan")  # first rollout target missing, second present
    loss_b, info_b = stage_b_unrolled_step(
        experts, batch, target_branch="goes", coord_norm_profile="kr_v1", n_input_frames=6,
        rollout_steps=2, ensemble_size=2,
    )
    assert info_b["step_losses"][0] == 0.0 and info_b["step_losses"][1] > 0.0
    assert torch.isfinite(loss_b)
