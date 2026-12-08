"""Stage A training: interval flow-velocity matching across high/middle/low Flash experts."""

from __future__ import annotations

from contextlib import nullcontext
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import torch
import torch.nn as nn

from stormscope_kr.model.coord_norm import (
    build_goes_condition,
    build_mrms_condition,
    normalize_goes,
    normalize_mrms_state,
    resolve_batch_invariants,
    resolve_batch_t0_utc,
    resolve_batch_valid_masks,
)
from stormscope_kr.model.flash_unwrapper import UnwrappedFlashExpert
from stormscope_kr.train.checkpoint import AtomicCheckpointer
from stormscope_kr.train.losses import (
    compute_heavy_echo_weights,
    finite_goes_target_mask,
    finite_radar_target_mask,
    interval_flow_matching_loss,
)


def sample_expert_and_interval(
    experts: Mapping[str, UnwrappedFlashExpert],
    *,
    expert_probs: Mapping[str, float] | None = None,
    generator: torch.Generator | None = None,
) -> tuple[str, int]:
    """Sample an expert (custom probabilities or interval-proportional) and uniform interval index."""
    names = list(experts.keys())
    counts = [experts[n].num_intervals for n in names]
    total = sum(counts)
    if total <= 0:
        raise ValueError("Experts must have positive total interval count.")

    if expert_probs is not None:
        raw_w = [max(0.0, float(expert_probs.get(n, 0.0))) for n in names]
        w_sum = sum(raw_w)
        if w_sum > 0.0:
            probs = torch.tensor([w / w_sum for w in raw_w], dtype=torch.float64)
            ex_idx = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
            chosen = names[ex_idx]
            iv_idx = int(torch.randint(0, experts[chosen].num_intervals, (1,), generator=generator).item())
            return chosen, iv_idx

    idx_global = int(torch.randint(0, total, (1,), generator=generator).item())
    cursor = 0
    for name, count in zip(names, counts):
        if idx_global < cursor + count:
            return name, idx_global - cursor
        cursor += count
    return names[-1], counts[-1] - 1


def _extract_stage_a_tensors(
    batch: Mapping[str, Any],
    n_input_frames: int,
    *,
    target_lead_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Any, torch.Tensor, torch.Tensor]:
    if target_lead_idx < 0:
        raise ValueError(f"target_lead_idx must be >= 0, got {target_lead_idx}")

    goes = batch["goes"]
    if "goes_target" in batch and batch["goes_target"] is not None:
        goes_all = torch.cat((goes[:, :n_input_frames], batch["goes_target"]), dim=1)
    else:
        goes_all = goes

    goes_end = target_lead_idx + n_input_frames
    if goes_all.shape[1] >= goes_end:
        goes_in = goes_all[:, target_lead_idx:goes_end]
    elif goes_all.shape[1] > target_lead_idx:
        pad_count = goes_end - goes_all.shape[1]
        tail = goes_all[:, -1:].expand(-1, pad_count, -1, -1, -1)
        goes_in = torch.cat((goes_all[:, target_lead_idx:], tail), dim=1)
    else:
        raise ValueError(
            f"Expected at least {n_input_frames} GOES frames in batch, got {goes.shape[1]}"
        )

    if target_lead_idx == 0 and "mrms_target" in batch and batch["mrms_target"] is not None:
        if "mrms_input" in batch and batch["mrms_input"] is not None:
            mrms_src = batch["mrms_input"]
        else:
            mrms_src = batch["mrms"]
        if mrms_src.shape[1] < n_input_frames:
            raise ValueError(
                f"Expected at least {n_input_frames} MRMS input frames, got {mrms_src.shape[1]}"
            )
        mrms_in = mrms_src[:, :n_input_frames]
        raw_target = batch["mrms_target"]
        if raw_target.ndim == 4:
            mrms_target = raw_target
        elif raw_target.ndim == 5:
            if raw_target.shape[1] < 1:
                raise ValueError("mrms_target has 0 target frames.")
            mrms_target = raw_target[:, 0]
        else:
            raise ValueError(
                f"Expected mrms_target [B, 3, H, W] or [B, T_out, 3, H, W], got {tuple(raw_target.shape)}"
            )
    else:
        if "mrms_input" in batch and batch["mrms_input"] is not None and "mrms_target" in batch and batch["mrms_target"] is not None:
            raw_tgt = batch["mrms_target"]
            tgt_seq = raw_tgt.unsqueeze(1) if raw_tgt.ndim == 4 else raw_tgt
            mrms_all = torch.cat((batch["mrms_input"][:, :n_input_frames], tgt_seq), dim=1)
        else:
            mrms_all = batch["mrms"]
        target_frame = n_input_frames + target_lead_idx
        if mrms_all.shape[1] <= target_frame:
            raise ValueError(
                f"Expected at least {target_frame + 1} MRMS frames in batch, got {mrms_all.shape[1]}"
            )
        mrms_in = mrms_all[:, target_lead_idx : target_lead_idx + n_input_frames]
        mrms_target = mrms_all[:, target_frame]

    batch_size = goes_in.shape[0]
    t0_utc = resolve_batch_t0_utc(
        batch,
        batch_size=batch_size,
        n_input_frames=n_input_frames,
        offset_frames=target_lead_idx,
    )
    prox, topo = resolve_batch_invariants(batch)
    return (
        goes_in,
        mrms_in,
        mrms_target,
        batch["lat"],
        batch["lon"],
        t0_utc,
        prox,
        topo,
    )


def stage_a_flow_matching_step(
    experts: Mapping[str, UnwrappedFlashExpert],
    batch: Mapping[str, Any],
    *,
    target_branch: str = "mrms",
    coord_norm_profile: str = "kr_v1",
    n_input_frames: int = 6,
    target_lead_idx: int = 0,
    use_heavy_echo_weights: bool = True,
    heavy_echo_weights: tuple[float, float, float, float] = (1.0, 2.0, 4.0, 8.0),
    expert_probs: Mapping[str, float] | None = None,
    expert_name: str | None = None,
    interval_idx: int | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute one Stage A flow-matching loss across the selected expert and interval."""
    already_norm = bool(batch.get("already_normalized", False))

    if expert_name is None:
        expert_name, sampled_k = sample_expert_and_interval(
            experts, expert_probs=expert_probs, generator=generator
        )
        if interval_idx is None:
            interval_idx = sampled_k
    expert = experts[expert_name]
    if interval_idx is None:
        interval_idx = int(torch.randint(0, expert.num_intervals, (1,), generator=generator).item())

    valid_mask, cond_valid_mask = resolve_batch_valid_masks(batch)

    if target_branch == "goes":
        goes = batch["goes"]
        if "goes_target" in batch and batch["goes_target"] is not None:
            raw_gt = batch["goes_target"]
            gt_seq = raw_gt.unsqueeze(1) if raw_gt.ndim == 4 else raw_gt
            goes_all = torch.cat((goes[:, :n_input_frames], gt_seq), dim=1)
        else:
            goes_all = goes
        target_frame = n_input_frames + target_lead_idx
        if goes_all.shape[1] <= target_frame:
            raise ValueError(
                f"Expected at least {target_frame + 1} GOES frames in batch, got {goes_all.shape[1]}"
            )
        goes_in = goes_all[:, target_lead_idx : target_lead_idx + n_input_frames]
        goes_target = goes_all[:, target_frame]
        t0_utc = resolve_batch_t0_utc(
            batch,
            batch_size=goes_in.shape[0],
            n_input_frames=n_input_frames,
            offset_frames=target_lead_idx,
        )
        _, topo = resolve_batch_invariants(batch)
        if cond_valid_mask is not None and cond_valid_mask.ndim == 4 and cond_valid_mask.shape[1] > 1:
            sat_mask_in = cond_valid_mask[:, target_lead_idx : target_lead_idx + n_input_frames]
            sat_mask_target = cond_valid_mask[:, target_frame : target_frame + 1]
        else:
            sat_mask_in = cond_valid_mask
            sat_mask_target = cond_valid_mask

        condition = build_goes_condition(
            goes_in,
            batch["lat"],
            batch["lon"],
            t0_utc,
            topo,
            coord_norm_profile=coord_norm_profile,
            conditioning_valid_mask=sat_mask_in,
            already_normalized=already_norm,
            lat_cpu=batch.get("_lat_cpu"),
            lon_cpu=batch.get("_lon_cpu"),
        )
        x0 = goes_target if already_norm else normalize_goes(goes_target, conditioning_valid_mask=sat_mask_target)
        loss_valid_mask = sat_mask_target if already_norm else finite_goes_target_mask(goes_target, sat_mask_target)
        spatial_weights = None
    elif target_branch == "mrms":
        (
            goes_in,
            mrms_in,
            mrms_target,
            lat,
            lon,
            t0_utc,
            prox,
            topo,
        ) = _extract_stage_a_tensors(batch, n_input_frames, target_lead_idx=target_lead_idx)

        if valid_mask is not None and valid_mask.ndim == 4 and valid_mask.shape[1] > 1:
            valid_mask_in = valid_mask[:, target_lead_idx : target_lead_idx + n_input_frames]
            valid_mask_target = valid_mask[:, n_input_frames + target_lead_idx : n_input_frames + target_lead_idx + 1]
        else:
            valid_mask_in = valid_mask
            valid_mask_target = valid_mask
        if cond_valid_mask is not None and cond_valid_mask.ndim == 4 and cond_valid_mask.shape[1] > 1:
            cond_valid_mask_in = cond_valid_mask[:, target_lead_idx : target_lead_idx + n_input_frames]
        else:
            cond_valid_mask_in = cond_valid_mask

        condition = build_mrms_condition(
            goes_in,
            mrms_in,
            lat,
            lon,
            t0_utc,
            prox,
            topo,
            coord_norm_profile=coord_norm_profile,
            valid_mask=valid_mask_in,
            conditioning_valid_mask=cond_valid_mask_in,
            already_normalized=already_norm,
            lat_cpu=batch.get("_lat_cpu"),
            lon_cpu=batch.get("_lon_cpu"),
        )
        x0 = mrms_target if already_norm else normalize_mrms_state(mrms_target, valid_mask=valid_mask_target)
        loss_valid_mask = (
            valid_mask_target if already_norm else finite_radar_target_mask(mrms_target, valid_mask_target)
        )
        spatial_weights = (
            compute_heavy_echo_weights(
                mrms_target[:, 0], valid_mask=valid_mask_target, tier_weights=heavy_echo_weights
            )
            if use_heavy_echo_weights
            else None
        )
    else:
        raise ValueError(f"Unsupported target_branch: {target_branch!r} (expected 'mrms' or 'goes')")

    t_k = expert.time_grid[interval_idx].to(device=x0.device, dtype=x0.dtype)
    if generator is not None:
        noise = torch.randn(x0.shape, generator=generator, device="cpu", dtype=x0.dtype).to(x0.device)
    else:
        noise = torch.randn_like(x0)

    x_t = t_k * x0 + (1.0 - t_k) * noise
    v_target = x0 - noise
    v_pred = expert.forward_velocity(x_t, interval_idx=interval_idx, condition=condition)

    loss = interval_flow_matching_loss(
        v_pred,
        v_target,
        valid_mask=loss_valid_mask,
        spatial_weights=spatial_weights,
    )
    return loss, {
        "loss": float(loss.detach().item()),
        "expert": expert_name,
        "interval_idx": int(interval_idx),
        "flow_time": float(t_k.detach().item()),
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
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device=device, non_blocking=non_blocking)
        else:
            out[k] = v
    return out


class StageATrainer:
    """Stage A training loop with gradient accumulation, logging, val eval, and atomic checkpointing."""

    def __init__(
        self,
        experts: Mapping[str, UnwrappedFlashExpert],
        optimizer: torch.optim.Optimizer,
        *,
        target_branch: str = "mrms",
        scheduler: Any | None = None,
        coord_norm_profile: str = "kr_v1",
        n_input_frames: int = 6,
        grad_accum: int = 1,
        max_grad_norm: float = 1.0,
        precision: str = "fp32",
        heavy_echo_weights: tuple[float, float, float, float] = (1.0, 2.0, 4.0, 8.0),
        expert_probs: Mapping[str, float] | None = None,
        checkpointer: AtomicCheckpointer | None = None,
        device: torch.device | str = "cpu",
        log_every: int = 50,
        eval_every: int = 500,
        rollout_eval_every: int = 1000,
        early_stop_patience: int = 0,
        log_path: str | Path | None = None,
    ) -> None:
        self.experts = dict(experts)
        self.optimizer = optimizer
        self.target_branch = str(target_branch)
        self.scheduler = scheduler
        self.coord_norm_profile = coord_norm_profile
        self.n_input_frames = int(n_input_frames)
        self.grad_accum = max(1, int(grad_accum))
        self.max_grad_norm = float(max_grad_norm)
        self.precision = precision
        self.heavy_echo_weights = tuple(float(x) for x in heavy_echo_weights)  # type: ignore[assignment]
        self.expert_probs = dict(expert_probs) if expert_probs is not None else None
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
        max_batches: int = 32,
        seed: int = 1234,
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
                loss, _ = stage_a_flow_matching_step(
                    self.experts,
                    batch,
                    target_branch=self.target_branch,
                    coord_norm_profile=self.coord_norm_profile,
                    n_input_frames=self.n_input_frames,
                    heavy_echo_weights=self.heavy_echo_weights,
                    expert_probs=self.expert_probs,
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
    ) -> dict[str, Any]:
        for mod in self.experts.values():
            mod.train()

        step = int(start_step)
        micro_step = 0
        self.optimizer.zero_grad(set_to_none=True)
        history: list[dict[str, Any]] = []
        best_val_loss = float("inf")
        best_rollout_score = -float("inf")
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
                loss, info = stage_a_flow_matching_step(
                    self.experts,
                    batch,
                    target_branch=self.target_branch,
                    coord_norm_profile=self.coord_norm_profile,
                    n_input_frames=self.n_input_frames,
                    heavy_echo_weights=self.heavy_echo_weights,
                    expert_probs=self.expert_probs,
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
                        "stage": "stage_a",
                        "step": step,
                        "max_steps": max_steps,
                        "epoch": epoch,
                        "loss": round(avg_loss, 5),
                        "lr": lr_now,
                        "sec_per_step": round(sec_per_step, 3),
                        "peak_vram_gib": round(peak_gib, 2),
                    }
                    print(
                        f"[StageA] step {step}/{max_steps} ep={epoch} "
                        f"loss={avg_loss:.4f} lr={lr_now:.2e} "
                        f"s/step={sec_per_step:.2f} vram={peak_gib:.2f}GiB",
                        file=sys.stderr,
                        flush=True,
                    )
                    self._append_log(rec)
                    window_losses.clear()
                    t_window = time.perf_counter()

                eval_metrics: dict[str, Any] = {"loss": info["loss"], "lr": lr_now}
                is_best = False
                ran_val = False
                ran_rollout = False
                if val_dataloader is not None and self.eval_every > 0 and step % self.eval_every == 0:
                    val_loss = self.evaluate_val_loss(val_dataloader)
                    eval_metrics["val_loss"] = val_loss
                    ran_val = True
                    improved = val_loss < best_val_loss
                    if improved:
                        best_val_loss = val_loss
                    if val_rollout_fn is None:
                        # Without a rollout score, val_loss picks the best checkpoint and drives patience.
                        if improved:
                            no_improve_evals = 0
                            is_best = True
                        else:
                            no_improve_evals += 1
                    print(
                        f"[StageA][VAL] step {step} val_loss={val_loss:.4f} "
                        f"best={best_val_loss:.4f} no_improve={no_improve_evals}",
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
                    ran_rollout = True
                    # With a rollout score, it alone picks the best checkpoint and drives early stopping
                    # (Gemini G5, 2026-12-03): val_loss noise must not stop training while the rollout
                    # score is still improving, nor ignore a collapsing rollout score.
                    if r_score > best_rollout_score:
                        best_rollout_score = r_score
                        is_best = True
                        no_improve_evals = 0
                    else:
                        no_improve_evals += 1
                    print(
                        f"[StageA][ROLLOUT] step {step} score={r_score:.4f} "
                        f"best={best_rollout_score:.4f} metrics={r_metrics}",
                        file=sys.stderr,
                        flush=True,
                    )
                    self._append_log({"stage": "stage_a_val", "step": step, **eval_metrics})
                elif ran_val:
                    self._append_log({"stage": "stage_a_val", "step": step, **eval_metrics})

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
                    (ran_rollout if val_rollout_fn is not None else ran_val)
                    and self.early_stop_patience > 0
                    and no_improve_evals >= self.early_stop_patience
                ):
                    print(
                        f"[StageA] Early stopping triggered at step {step} "
                        f"(patience={self.early_stop_patience}, best_val_loss={best_val_loss:.4f})",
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
