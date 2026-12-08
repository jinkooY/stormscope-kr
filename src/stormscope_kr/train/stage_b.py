"""Stage B training: 7-NFE gradient-checkpointed chain unrolling + 2-step Fair-CRPS."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from stormscope_kr.contracts import NO_ECHO_DBZ
from stormscope_kr.model.coord_norm import (
    broadcast_spatial_mask,
    build_goes_condition,
    build_mrms_condition,
    denormalize_goes,
    denormalize_mrms_state,
    normalize_goes,
    normalize_mrms_state,
    resolve_batch_invariants,
    resolve_batch_t0_utc,
    resolve_batch_valid_masks,
)
from stormscope_kr.model.flash_unwrapper import UnwrappedFlashExpert
from stormscope_kr.train.checkpoint import AtomicCheckpointer
from stormscope_kr.train.losses import (
    almost_fair_crps_loss,
    compute_heavy_echo_weights,
    finite_goes_target_mask,
    finite_radar_target_mask,
)

DEFAULT_MRMS_REGION_CALLS: dict[str, int] = {"high": 1, "middle": 1, "low": 5}
DEFAULT_GOES_REGION_CALLS: dict[str, int] = {"high": 1, "middle": 1, "low": 3}
EXPERT_ORDER: tuple[str, ...] = ("high", "middle", "low")


def _balanced_block_boundaries(num_intervals: int, n_calls: int, alignment: int) -> list[int]:
    if n_calls < 1 or num_intervals % alignment != 0 or n_calls > num_intervals // alignment:
        raise ValueError(
            f"Cannot partition {num_intervals} intervals into {n_calls} calls with alignment={alignment}"
        )
    base, remainder = divmod(num_intervals // alignment, n_calls)
    boundaries = [0]
    cursor = 0
    for idx in range(n_calls):
        cursor += alignment * (base + int(idx < remainder))
        boundaries.append(cursor)
    return boundaries


def build_stage_b_chain_plan(
    experts: Mapping[str, UnwrappedFlashExpert],
    region_calls: Mapping[str, int] | None = None,
) -> list[tuple[str, int, int]]:
    """Build the 7-NFE ``[(expert_name, start_idx, end_idx), ...]`` schedule for ``mrms``."""
    calls = dict(region_calls or DEFAULT_MRMS_REGION_CALLS)
    if set(experts) != set(EXPERT_ORDER):
        raise ValueError(f"Expected experts {EXPERT_ORDER}, got {tuple(experts.keys())}")
    if set(calls) != set(EXPERT_ORDER):
        raise ValueError(f"region_calls must specify {EXPERT_ORDER}, got {tuple(calls.keys())}")

    # Validate handoff continuity between high -> middle -> low
    for left, right in zip(EXPERT_ORDER[:-1], EXPERT_ORDER[1:]):
        if not torch.isclose(experts[left].sigma_grid[-1], experts[right].sigma_grid[0], rtol=1e-5, atol=1e-6):
            raise ValueError(f"Sigma handoff mismatch between {left} and {right}")

    # Use alignment=16 for production 16/32/80 experts; fall back to 1 for compact synthetic fixtures
    can_align_16 = all(
        experts[name].num_intervals % 16 == 0 and (experts[name].num_intervals // 16) >= calls[name]
        for name in EXPERT_ORDER
    )
    alignment = 16 if can_align_16 else 1

    plan: list[tuple[str, int, int]] = []
    for name in EXPERT_ORDER:
        boundaries = _balanced_block_boundaries(experts[name].num_intervals, calls[name], alignment)
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            plan.append((name, start, end))
    return plan


def unroll_flash_chain_trainable(
    experts: Mapping[str, UnwrappedFlashExpert],
    latents: torch.Tensor,
    condition: torch.Tensor,
    *,
    chain_plan: list[tuple[str, int, int]] | None = None,
    gradient_checkpointing: bool = True,
) -> torch.Tensor:
    """Unroll the 7-NFE Flash chain with gradient checkpointing across each NFE step."""
    plan = chain_plan if chain_plan is not None else build_stage_b_chain_plan(experts)
    first_time = experts[EXPERT_ORDER[0]].time_grid[0].to(device=latents.device, dtype=latents.dtype)
    state = latents * (1.0 - first_time)

    prev_name: str | None = None
    condition_patch: torch.Tensor | None = None
    use_ckpt = gradient_checkpointing and torch.is_grad_enabled()

    for name, start_idx, end_idx in plan:
        expert = experts[name]
        if name != prev_name:
            # Recompute differentiable condition patch once per expert transition
            if hasattr(expert.dit, "prepare_condition_patch"):
                condition_patch = expert.prepare_condition_patch_trainable(condition)
            else:
                condition_patch = None
            prev_name = name

        if use_ckpt:
            if condition_patch is not None:
                state = grad_checkpoint(
                    lambda s, cp, ex=expert, si=start_idx, ei=end_idx: ex.forward_block(
                        s, si, ei, condition=None, condition_patch=cp
                    ),
                    state,
                    condition_patch,
                    use_reentrant=False,
                )
            else:
                state = grad_checkpoint(
                    lambda s, cond, ex=expert, si=start_idx, ei=end_idx: ex.forward_block(
                        s, si, ei, condition=cond, condition_patch=None
                    ),
                    state,
                    condition,
                    use_reentrant=False,
                )
        else:
            state = expert.forward_block(
                state,
                start_idx,
                end_idx,
                condition=condition if condition_patch is None else None,
                condition_patch=condition_patch,
            )
    return state


def _advance_timestamps(t0_utc: Any, batch_size: int, minutes: int) -> list[datetime]:
    from stormscope_kr.model.coord_norm import _to_utc_datetime

    if isinstance(t0_utc, (list, tuple, np.ndarray)) and not isinstance(t0_utc, np.datetime64):
        ts_list = [_to_utc_datetime(t) for t in t0_utc]
    else:
        ts_list = [_to_utc_datetime(t0_utc)] * batch_size
    delta = timedelta(minutes=minutes)
    return [dt + delta for dt in ts_list]


def _sanitize_predicted_mrms_for_rollout(
    pred_phys: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Keep predicted dBZ & GLM physically consistent before feeding the next rollout step."""
    radar = pred_phys[:, :2, :, :]
    glm = torch.clamp(pred_phys[:, 2:3, :, :], min=0.0)
    sanitized = torch.cat((radar, glm), dim=1)
    if valid_mask is not None:
        mask = broadcast_spatial_mask(valid_mask, sanitized)
        fill_radar = torch.full_like(radar, NO_ECHO_DBZ)
        fill_glm = torch.zeros_like(glm)
        fill = torch.cat((fill_radar, fill_glm), dim=1)
        sanitized = torch.where(mask, sanitized, fill)
    return sanitized


def _sanitize_predicted_goes_for_rollout(
    pred_phys: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Keep predicted GOES visible reflectance (>=0) & IR brightness temperature finite."""
    vis = torch.clamp(pred_phys[:, :3, :, :], min=0.0, max=1.5)
    ir = torch.clamp(pred_phys[:, 3:, :, :], min=150.0, max=350.0)
    sanitized = torch.cat((vis, ir), dim=1)
    if valid_mask is not None:
        mask = broadcast_spatial_mask(valid_mask, sanitized)
        sanitized = torch.where(mask, sanitized, torch.zeros_like(sanitized))
    return sanitized


def stage_b_unrolled_step(
    experts: Mapping[str, UnwrappedFlashExpert],
    batch: Mapping[str, Any],
    *,
    target_branch: str = "mrms",
    coord_norm_profile: str = "kr_v1",
    n_input_frames: int = 6,
    rollout_steps: int = 2,
    ensemble_size: int = 2,
    fairness_alpha: float = 0.95,
    heavy_echo_weights: tuple[float, float, float, float] = (1.0, 2.0, 4.0, 8.0),
    gradient_checkpointing: bool = True,
    step_minutes: int = 10,
    region_calls: Mapping[str, int] | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run Stage B: NFE gradient-checkpointed chain + multi-step autoregressive Fair-CRPS."""
    if rollout_steps < 1:
        raise ValueError(f"rollout_steps must be >= 1, got {rollout_steps}")
    if ensemble_size < 2:
        raise ValueError(f"Stage B Fair-CRPS requires ensemble_size >= 2, got {ensemble_size}")
    if target_branch not in ("mrms", "goes"):
        raise ValueError(f"Unsupported target_branch: {target_branch!r} (expected 'mrms' or 'goes')")

    goes = batch["goes"]
    if "goes_target" in batch and batch["goes_target"] is not None:
        raw_gt = batch["goes_target"]
        gt_seq = raw_gt.unsqueeze(1) if raw_gt.ndim == 4 else raw_gt
        goes_all = torch.cat((goes[:, :n_input_frames], gt_seq), dim=1)
    else:
        goes_all = goes

    lat = batch["lat"]
    lon = batch["lon"]
    valid_mask, cond_valid_mask = resolve_batch_valid_masks(batch)
    already_norm = bool(batch.get("already_normalized", False))

    if target_branch == "goes":
        batch_size, _, _, height, width = goes_all.shape
        if goes_all.shape[1] < n_input_frames + rollout_steps:
            raise ValueError(
                f"Expected at least {n_input_frames + rollout_steps} GOES frames in batch, got {goes_all.shape[1]}"
            )
        t0_utc = resolve_batch_t0_utc(batch, batch_size=batch_size, n_input_frames=n_input_frames)
        _, topo = resolve_batch_invariants(batch)
        eff_calls = region_calls if region_calls is not None else DEFAULT_GOES_REGION_CALLS
        chain_plan = build_stage_b_chain_plan(experts, region_calls=eff_calls)
        member_goes_windows: list[torch.Tensor] = [
            goes_all[:, :n_input_frames].clone() for _ in range(ensemble_size)
        ]
        total_loss = torch.zeros((), device=goes_all.device, dtype=torch.float32)
        step_losses: list[float] = []
        is_temporal_cvm = (
            cond_valid_mask is not None and cond_valid_mask.ndim == 4 and cond_valid_mask.shape[1] > 1
        )
        for r_step in range(rollout_steps):
            cvm_target = (
                cond_valid_mask[:, n_input_frames + r_step : n_input_frames + r_step + 1]
                if is_temporal_cvm
                else cond_valid_mask
            )
            cvm_in = (
                cond_valid_mask[:, r_step : r_step + n_input_frames]
                if is_temporal_cvm
                else cond_valid_mask
            )
            target_phys = goes_all[:, n_input_frames + r_step]
            target_norm = (
                target_phys
                if already_norm
                else normalize_goes(target_phys, conditioning_valid_mask=cvm_target)
            )
            ts_step = _advance_timestamps(t0_utc, batch_size, minutes=r_step * step_minutes)
            member_preds_norm: list[torch.Tensor] = []
            for m_idx in range(ensemble_size):
                cond = build_goes_condition(
                    member_goes_windows[m_idx],
                    lat,
                    lon,
                    ts_step,
                    topo,
                    coord_norm_profile=coord_norm_profile,
                    conditioning_valid_mask=cvm_in,
                    step_minutes=step_minutes,
                    already_normalized=already_norm,
                    lat_cpu=batch.get("_lat_cpu"),
                    lon_cpu=batch.get("_lon_cpu"),
                )
                latent_shape = (batch_size, 8, height, width)
                if generator is not None:
                    latents = torch.randn(
                        latent_shape, generator=generator, device="cpu", dtype=goes_all.dtype
                    ).to(goes_all.device)
                else:
                    latents = torch.randn(latent_shape, device=goes_all.device, dtype=goes_all.dtype)
                pred_norm = unroll_flash_chain_trainable(
                    experts,
                    latents,
                    cond,
                    chain_plan=chain_plan,
                    gradient_checkpointing=gradient_checkpointing,
                )
                member_preds_norm.append(pred_norm)
                if r_step + 1 < rollout_steps:
                    next_frame = (
                        pred_norm
                        if already_norm
                        else _sanitize_predicted_goes_for_rollout(denormalize_goes(pred_norm), cvm_target)
                    )
                    member_goes_windows[m_idx] = torch.cat(
                        (member_goes_windows[m_idx][:, 1:], next_frame.unsqueeze(1)), dim=1
                    )
            step_loss = almost_fair_crps_loss(
                member_preds_norm,
                target_norm,
                fairness_alpha=fairness_alpha,
                valid_mask=cvm_target if already_norm else finite_goes_target_mask(target_phys, cvm_target),
                spatial_weights=None,
            )
            total_loss = total_loss + step_loss
            step_losses.append(float(step_loss.detach().item()))

        mean_loss = total_loss / float(rollout_steps)
        return mean_loss, {
            "loss": float(mean_loss.detach().item()),
            "nfe": len(chain_plan),
            "rollout_steps": rollout_steps,
            "step_losses": step_losses,
        }

    if "mrms" in batch and batch["mrms"] is not None:
        mrms = batch["mrms"]
    elif "mrms_input" in batch and "mrms_target" in batch:
        raw_tgt = batch["mrms_target"]
        tgt_seq = raw_tgt.unsqueeze(1) if raw_tgt.ndim == 4 else raw_tgt
        mrms = torch.cat((batch["mrms_input"][:, :n_input_frames], tgt_seq), dim=1)
    else:
        raise KeyError("Batch must provide 'mrms' (or 'mrms_input' + 'mrms_target').")

    batch_size, _, _, height, width = mrms.shape
    t0_utc = resolve_batch_t0_utc(batch, batch_size=batch_size, n_input_frames=n_input_frames)
    prox, topo = resolve_batch_invariants(batch)

    if mrms.shape[1] < n_input_frames + rollout_steps:
        raise ValueError(
            f"Expected at least {n_input_frames + rollout_steps} MRMS frames, got {mrms.shape[1]}"
        )

    chain_plan = build_stage_b_chain_plan(experts, region_calls=region_calls)

    # Maintain per-member MRMS state windows for autoregressive rollout
    member_mrms_windows: list[torch.Tensor] = [
        mrms[:, :n_input_frames].clone() for _ in range(ensemble_size)
    ]

    total_loss = torch.zeros((), device=mrms.device, dtype=torch.float32)
    step_losses: list[float] = []

    is_temporal_vm = valid_mask is not None and valid_mask.ndim == 4 and valid_mask.shape[1] > 1
    is_temporal_cvm = (
        cond_valid_mask is not None and cond_valid_mask.ndim == 4 and cond_valid_mask.shape[1] > 1
    )

    for r_step in range(rollout_steps):
        vm_target = (
            valid_mask[:, n_input_frames + r_step : n_input_frames + r_step + 1]
            if is_temporal_vm
            else valid_mask
        )
        vm_in = valid_mask[:, r_step : r_step + n_input_frames] if is_temporal_vm else valid_mask
        cvm_in = (
            cond_valid_mask[:, r_step : r_step + n_input_frames]
            if is_temporal_cvm
            else cond_valid_mask
        )

        target_phys = mrms[:, n_input_frames + r_step]
        target_norm = (
            target_phys
            if already_norm
            else normalize_mrms_state(target_phys, valid_mask=vm_target)
        )
        heavy_weights = compute_heavy_echo_weights(
            target_phys[:, 0], valid_mask=vm_target, tier_weights=heavy_echo_weights
        )

        # Select GOES conditioning window for this step (advances into goes_target if present)
        goes_end = r_step + n_input_frames
        if goes_all.shape[1] >= goes_end:
            goes_win = goes_all[:, r_step:goes_end]
        else:
            pad_count = goes_end - goes_all.shape[1]
            tail = goes_all[:, -1:].expand(-1, pad_count, -1, -1, -1)
            goes_win = torch.cat((goes_all[:, r_step:], tail), dim=1)

        ts_step = _advance_timestamps(t0_utc, batch_size, minutes=r_step * step_minutes)

        member_preds_norm: list[torch.Tensor] = []
        for m_idx in range(ensemble_size):
            cond = build_mrms_condition(
                goes_win,
                member_mrms_windows[m_idx],
                lat,
                lon,
                ts_step,
                prox,
                topo,
                coord_norm_profile=coord_norm_profile,
                valid_mask=vm_in,
                conditioning_valid_mask=cvm_in,
                step_minutes=step_minutes,
                already_normalized=already_norm,
                lat_cpu=batch.get("_lat_cpu"),
                lon_cpu=batch.get("_lon_cpu"),
            )
            latent_shape = (batch_size, 3, height, width)
            if generator is not None:
                latents = torch.randn(latent_shape, generator=generator, device="cpu", dtype=mrms.dtype).to(
                    mrms.device
                )
            else:
                latents = torch.randn(latent_shape, device=mrms.device, dtype=mrms.dtype)

            pred_norm = unroll_flash_chain_trainable(
                experts,
                latents,
                cond,
                chain_plan=chain_plan,
                gradient_checkpointing=gradient_checkpointing,
            )
            member_preds_norm.append(pred_norm)

            if r_step + 1 < rollout_steps:
                if already_norm:
                    next_frame = pred_norm
                else:
                    next_frame = _sanitize_predicted_mrms_for_rollout(
                        denormalize_mrms_state(pred_norm), vm_target
                    )
                member_mrms_windows[m_idx] = torch.cat(
                    (member_mrms_windows[m_idx][:, 1:], next_frame.unsqueeze(1)), dim=1
                )

        step_loss = almost_fair_crps_loss(
            member_preds_norm,
            target_norm,
            fairness_alpha=fairness_alpha,
            valid_mask=vm_target if already_norm else finite_radar_target_mask(target_phys, vm_target),
            spatial_weights=heavy_weights,
        )
        total_loss = total_loss + step_loss
        step_losses.append(float(step_loss.detach().item()))

    mean_loss = total_loss / float(rollout_steps)
    return mean_loss, {
        "loss": float(mean_loss.detach().item()),
        "nfe": len(chain_plan),
        "rollout_steps": rollout_steps,
        "step_losses": step_losses,
    }


def _autocast_context(device: torch.device, precision: str) -> Any:
    if precision == "bf16":
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    if precision == "fp16" and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    lat_val = batch.get("lat")
    lon_val = batch.get("lon")
    if isinstance(lat_val, torch.Tensor) and lat_val.device.type == "cpu":
        out["_lat_cpu"] = lat_val.detach().numpy()
    elif isinstance(lat_val, np.ndarray):
        out["_lat_cpu"] = lat_val
    if isinstance(lon_val, torch.Tensor) and lon_val.device.type == "cpu":
        out["_lon_cpu"] = lon_val.detach().numpy()
    elif isinstance(lon_val, np.ndarray):
        out["_lon_cpu"] = lon_val

    non_blocking = device.type == "cuda"
    for k, v in batch.items():
        out[k] = v.to(device=device, non_blocking=non_blocking) if isinstance(v, torch.Tensor) else v
    return out


class StageBTrainer:
    """Stage B training loop with 7-NFE checkpointed unrolling, logging, val eval, and checkpointing."""

    def __init__(
        self,
        experts: Mapping[str, UnwrappedFlashExpert],
        optimizer: torch.optim.Optimizer,
        *,
        target_branch: str = "mrms",
        scheduler: Any | None = None,
        coord_norm_profile: str = "kr_v1",
        n_input_frames: int = 6,
        rollout_steps: int = 2,
        ensemble_size: int = 2,
        fairness_alpha: float = 0.95,
        heavy_echo_weights: tuple[float, float, float, float] = (1.0, 1.5, 2.5, 4.0),
        gradient_checkpointing: bool = True,
        grad_accum: int = 1,
        max_grad_norm: float = 1.0,
        precision: str = "fp32",
        checkpointer: AtomicCheckpointer | None = None,
        device: torch.device | str = "cpu",
        log_every: int = 50,
        eval_every: int = 500,
        rollout_eval_every: int = 500,
        early_stop_patience: int = 0,
        log_path: str | Path | None = None,
    ) -> None:
        self.experts = dict(experts)
        self.optimizer = optimizer
        self.target_branch = str(target_branch)
        self.scheduler = scheduler
        self.coord_norm_profile = coord_norm_profile
        self.n_input_frames = int(n_input_frames)
        self.rollout_steps = int(rollout_steps)
        self.ensemble_size = int(ensemble_size)
        self.fairness_alpha = float(fairness_alpha)
        self.heavy_echo_weights = tuple(float(x) for x in heavy_echo_weights)  # type: ignore[assignment]
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.grad_accum = max(1, int(grad_accum))
        self.max_grad_norm = float(max_grad_norm)
        self.precision = precision
        self.checkpointer = checkpointer
        self.device = torch.device(device)
        self.log_every = max(0, int(log_every))
        self.eval_every = max(0, int(eval_every))
        self.rollout_eval_every = max(0, int(rollout_eval_every))
        self.early_stop_patience = max(0, int(early_stop_patience))
        self.log_path = Path(log_path) if log_path is not None else None

    def _trainable_params(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for mod in self.experts.values():
            params.extend(p for p in mod.parameters() if p.requires_grad)
        return params

    def _append_log(self, record: Mapping[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    @torch.no_grad()
    def evaluate_val_loss(
        self,
        val_dataloader: Iterable[Mapping[str, Any]],
        *,
        max_batches: int = 16,
        seed: int = 5678,
    ) -> float:
        for mod in self.experts.values():
            mod.eval()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        losses: list[float] = []
        for b_idx, raw_batch in enumerate(val_dataloader):
            if b_idx >= max_batches:
                break
            batch = _move_batch_to_device(raw_batch, self.device)
            with _autocast_context(self.device, self.precision):
                loss, _ = stage_b_unrolled_step(
                    self.experts,
                    batch,
                    target_branch=self.target_branch,
                    coord_norm_profile=self.coord_norm_profile,
                    n_input_frames=self.n_input_frames,
                    rollout_steps=self.rollout_steps,
                    ensemble_size=self.ensemble_size,
                    fairness_alpha=self.fairness_alpha,
                    heavy_echo_weights=self.heavy_echo_weights,
                    gradient_checkpointing=False,
                    generator=gen,
                )
            losses.append(float(loss.detach().item()))
        for mod in self.experts.values():
            mod.train()
        return float(np.mean(losses)) if losses else float("nan")

    def train(
        self,
        dataloader: Iterable[Mapping[str, Any]],
        *,
        max_steps: int,
        start_step: int = 0,
        epoch: int = 0,
        val_dataloader: Iterable[Mapping[str, Any]] | None = None,
        val_rollout_fn: Callable[[Mapping[str, UnwrappedFlashExpert]], dict[str, float]] | None = None,
        best_rollout_score: float | None = None,
    ) -> dict[str, Any]:
        """Train until ``max_steps``.

        ``best_rollout_score`` carries the best score of earlier curriculum phases (or of the run
        being resumed), so a later phase only overwrites ``best_val.pt`` when it actually beats it.
        The rollout score always scores the same fixed 12-step val rollout, so it is comparable
        across phases with different training rollout lengths. Teacher-forced val loss is not
        (it grows with the rollout length), so it still restarts per phase.
        """
        for mod in self.experts.values():
            mod.train()

        step = int(start_step)
        micro_step = 0
        self.optimizer.zero_grad(set_to_none=True)
        history: list[dict[str, Any]] = []
        best_val_loss = float("inf")
        best_rollout_score = -float("inf") if best_rollout_score is None else float(best_rollout_score)
        no_improve_evals = 0
        stopped_early = False
        window_losses: list[float] = []
        t_window = time.perf_counter()

        data_iter = iter(dataloader)
        while step < max_steps:
            try:
                raw_batch = next(data_iter)
            except StopIteration:
                epoch += 1
                data_iter = iter(dataloader)
                raw_batch = next(data_iter)

            batch = _move_batch_to_device(raw_batch, self.device)
            with _autocast_context(self.device, self.precision):
                loss, info = stage_b_unrolled_step(
                    self.experts,
                    batch,
                    target_branch=self.target_branch,
                    coord_norm_profile=self.coord_norm_profile,
                    n_input_frames=self.n_input_frames,
                    rollout_steps=self.rollout_steps,
                    ensemble_size=self.ensemble_size,
                    fairness_alpha=self.fairness_alpha,
                    heavy_echo_weights=self.heavy_echo_weights,
                    gradient_checkpointing=self.gradient_checkpointing,
                )
                scaled_loss = loss / float(self.grad_accum)

            scaled_loss.backward()
            micro_step += 1

            if micro_step % self.grad_accum == 0:
                if self.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self._trainable_params(), self.max_grad_norm)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                step += 1
                lr_now = float(self.optimizer.param_groups[0]["lr"])
                info["step"] = step
                info["epoch"] = epoch
                info["lr"] = lr_now
                history.append(info)
                window_losses.append(float(info["loss"]))

                if self.log_every > 0 and (step % self.log_every == 0 or step == max_steps):
                    elapsed = max(1e-6, time.perf_counter() - t_window)
                    sec_per_step = elapsed / max(1, len(window_losses))
                    avg_loss = float(np.mean(window_losses))
                    peak_gib = (
                        torch.cuda.max_memory_allocated(self.device) / (1024.0**3)
                        if self.device.type == "cuda"
                        else 0.0
                    )
                    rec = {
                        "stage": "stage_b",
                        "rollout_steps": self.rollout_steps,
                        "step": step,
                        "max_steps": max_steps,
                        "epoch": epoch,
                        "loss": round(avg_loss, 5),
                        "lr": lr_now,
                        "sec_per_step": round(sec_per_step, 3),
                        "peak_vram_gib": round(peak_gib, 2),
                    }
                    print(
                        f"[StageB r={self.rollout_steps}] step {step}/{max_steps} ep={epoch} "
                        f"loss={avg_loss:.4f} lr={lr_now:.2e} "
                        f"s/step={sec_per_step:.2f} vram={peak_gib:.2f}GiB",
                        file=sys.stderr,
                        flush=True,
                    )
                    self._append_log(rec)
                    window_losses.clear()
                    t_window = time.perf_counter()

                eval_metrics: dict[str, Any] = {
                    "loss": info["loss"],
                    "lr": lr_now,
                    "rollout_steps": self.rollout_steps,
                }
                is_best = False
                ran_val = False
                if val_dataloader is not None and self.eval_every > 0 and step % self.eval_every == 0:
                    val_loss = self.evaluate_val_loss(val_dataloader)
                    eval_metrics["val_loss"] = val_loss
                    ran_val = True
                    improved = val_loss < best_val_loss
                    if improved:
                        best_val_loss = val_loss
                        if val_rollout_fn is None:
                            is_best = True
                            no_improve_evals = 0
                    elif val_rollout_fn is None:
                        no_improve_evals += 1
                    print(
                        f"[StageB][VAL] step {step} val_loss={val_loss:.4f} best={best_val_loss:.4f}",
                        file=sys.stderr,
                        flush=True,
                    )

                if val_rollout_fn is not None and self.rollout_eval_every > 0 and step % self.rollout_eval_every == 0:
                    for mod in self.experts.values():
                        mod.eval()
                    r_metrics = val_rollout_fn(self.experts)
                    for mod in self.experts.values():
                        mod.train()
                    eval_metrics.update(r_metrics)
                    r_score = float(r_metrics.get("rollout_score", -float("inf")))
                    ran_val = True
                    if r_score > best_rollout_score:
                        best_rollout_score = r_score
                        is_best = True
                        no_improve_evals = 0
                    else:
                        no_improve_evals += 1
                    print(
                        f"[StageB][ROLLOUT] step {step} score={r_score:.4f} "
                        f"best={best_rollout_score:.4f} no_improve={no_improve_evals} metrics={r_metrics}",
                        file=sys.stderr,
                        flush=True,
                    )
                    self._append_log({"stage": "stage_b_val", "step": step, **eval_metrics})
                elif ran_val:
                    self._append_log({"stage": "stage_b_val", "step": step, **eval_metrics})

                if self.checkpointer is not None and (self.checkpointer.should_save(step) or is_best):
                    self.checkpointer.save(
                        step=step,
                        epoch=epoch,
                        experts=self.experts,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        metrics=eval_metrics,
                        is_best=is_best,
                    )

                if (
                    ran_val
                    and self.early_stop_patience > 0
                    and no_improve_evals >= self.early_stop_patience
                ):
                    print(
                        f"[StageB] Early stopping triggered at step {step} "
                        f"(patience={self.early_stop_patience})",
                        file=sys.stderr,
                        flush=True,
                    )
                    stopped_early = True
                    break

        return {
            "final_step": step,
            "epoch": epoch,
            "history": history,
            "last_loss": history[-1]["loss"] if history else None,
            "best_val_loss": None if best_val_loss == float("inf") else best_val_loss,
            "best_rollout_score": None if best_rollout_score == -float("inf") else best_rollout_score,
            "stopped_early": stopped_early,
        }
