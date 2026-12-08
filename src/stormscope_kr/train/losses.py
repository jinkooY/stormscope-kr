"""Training losses for Stage A (flow-matching) and Stage B (weighted Fair-CRPS)."""

from __future__ import annotations

from typing import Sequence

import torch


def _broadcast_mask_4d(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    m = mask.to(device=target.device, dtype=torch.bool)
    if m.ndim == 2:
        return m.unsqueeze(0).unsqueeze(0)
    if m.ndim == 3:
        return m.unsqueeze(1)
    if m.ndim == 4:
        return m
    raise ValueError(f"Expected 2D/3D/4D mask for 4D tensor, got shape {tuple(m.shape)}")


def finite_radar_target_mask(target_phys: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    """``valid_mask`` AND finite physical refc/refc_base target, as ``[B, 1, H, W]`` bool.

    Second line of defence behind the shard builder: a NaN target pixel must never be scored as the
    -10 dBZ that ``normalize_mrms_state`` substitutes for it (Gemini H8, 2026-12-03).
    """
    finite = torch.isfinite(target_phys[:, :2]).all(dim=1, keepdim=True)
    if valid_mask is None:
        return finite
    return finite & _broadcast_mask_4d(valid_mask, finite)


def finite_goes_target_mask(target_phys: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    """``valid_mask`` AND finite physical GOES target, per channel, as ``[B, C, H, W]`` bool.

    ``normalize_goes`` turns a missing (NaN) satellite channel into 0.0, the normalized mean, so an
    unmasked gap would teach "predict a flat mean field" (Gemini J3-c, 2026-12-03; same class as H8).
    """
    finite = torch.isfinite(target_phys)
    if valid_mask is None:
        return finite
    return finite & _broadcast_mask_4d(valid_mask, finite)


def compute_heavy_echo_weights(
    refc_dbz: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    thresholds: tuple[float, float, float] = (20.0, 30.0, 40.0),
    tier_weights: tuple[float, float, float, float] = (1.0, 2.0, 4.0, 8.0),
) -> torch.Tensor:
    """Compute spatial loss weights emphasizing convective cores (20/30/40+ dBZ)."""
    if len(thresholds) != 3 or len(tier_weights) != 4:
        raise ValueError("Expected 3 dBZ thresholds and 4 tier weights.")
    if refc_dbz.ndim == 3:
        refc = refc_dbz.unsqueeze(1)
    elif refc_dbz.ndim == 4 and refc_dbz.shape[1] == 1:
        refc = refc_dbz
    else:
        raise ValueError(f"Expected refc_dbz [B, H, W] or [B, 1, H, W], got {tuple(refc_dbz.shape)}")

    w0, w20, w30, w40 = (float(x) for x in tier_weights)
    t20, t30, t40 = (float(x) for x in thresholds)

    weights = torch.full_like(refc, w0, dtype=torch.float32)
    weights = torch.where(refc >= t20, torch.full_like(weights, w20), weights)
    weights = torch.where(refc >= t30, torch.full_like(weights, w30), weights)
    weights = torch.where(refc >= t40, torch.full_like(weights, w40), weights)

    if valid_mask is not None:
        mask = _broadcast_mask_4d(valid_mask, weights)
        weights = torch.where(mask, weights, torch.zeros_like(weights))
    return weights


def _combine_mask_and_weights(
    ref_tensor: torch.Tensor,
    valid_mask: torch.Tensor | None,
    spatial_weights: torch.Tensor | None,
) -> torch.Tensor:
    weight = torch.ones(
        (ref_tensor.shape[0], 1, ref_tensor.shape[-2], ref_tensor.shape[-1]),
        device=ref_tensor.device,
        dtype=torch.float32,
    )
    if valid_mask is not None:
        mask = _broadcast_mask_4d(valid_mask, weight)
        weight = torch.where(mask, weight, torch.zeros_like(weight))
    if spatial_weights is not None:
        sw = spatial_weights.to(device=ref_tensor.device, dtype=torch.float32)
        if sw.ndim == 2:
            sw = sw.unsqueeze(0).unsqueeze(0)
        elif sw.ndim == 3:
            sw = sw.unsqueeze(1)
        elif sw.ndim != 4:
            raise ValueError(f"Expected 2D/3D/4D spatial_weights, got shape {tuple(sw.shape)}")
        weight = weight * sw
    return weight.expand(ref_tensor.shape[0], ref_tensor.shape[1], ref_tensor.shape[-2], ref_tensor.shape[-1])


def interval_flow_matching_loss(
    v_pred: torch.Tensor,
    v_target: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    spatial_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted MSE flow-velocity loss on interval predictions."""
    if v_pred.shape != v_target.shape:
        raise ValueError(f"Shape mismatch: v_pred={tuple(v_pred.shape)} vs v_target={tuple(v_target.shape)}")
    sq_err = (v_pred.to(torch.float32) - v_target.to(torch.float32)).square()
    weights = _combine_mask_and_weights(sq_err, valid_mask, spatial_weights)
    denom = weights.sum().clamp_min(1e-6)
    return (sq_err * weights).sum() / denom


def almost_fair_crps_loss(
    ensemble_preds: torch.Tensor | Sequence[torch.Tensor],
    target: torch.Tensor,
    *,
    fairness_alpha: float = 0.95,
    valid_mask: torch.Tensor | None = None,
    spatial_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute Almost-Fair CRPS (afCRPS) across an ensemble of size ``M >= 2``.

    ``afCRPS = (1/M) sum_m |x_m - y| - alpha / (2*M*(M-1)) sum_{m != m'} |x_m - x_{m'}|``
    When ``fairness_alpha == 1.0``, this is the exact unbiased Fair-CRPS.
    """
    if isinstance(ensemble_preds, torch.Tensor):
        ens = ensemble_preds
    else:
        ens = torch.stack(list(ensemble_preds), dim=0)

    if ens.ndim != target.ndim + 1:
        raise ValueError(
            f"Expected ensemble_preds [M, B, C, H, W] matching target [B, C, H, W], "
            f"got {tuple(ens.shape)} vs {tuple(target.shape)}"
        )
    m_size = ens.shape[0]
    if m_size < 2:
        raise ValueError(f"Fair-CRPS requires ensemble size M >= 2, got {m_size}")
    if not 0.0 <= fairness_alpha <= 1.0:
        raise ValueError(f"fairness_alpha must lie in [0, 1], got {fairness_alpha}")

    ens_fp32 = ens.to(torch.float32)
    tgt_fp32 = target.to(torch.float32)

    skill = torch.abs(ens_fp32 - tgt_fp32.unsqueeze(0)).mean(dim=0)
    pair_diff = torch.abs(ens_fp32.unsqueeze(0) - ens_fp32.unsqueeze(1))
    spread = pair_diff.sum(dim=(0, 1)) / float(2 * m_size * (m_size - 1))
    crps = skill - float(fairness_alpha) * spread

    weights = _combine_mask_and_weights(crps, valid_mask, spatial_weights)
    denom = weights.sum().clamp_min(1e-6)
    return (crps * weights).sum() / denom
