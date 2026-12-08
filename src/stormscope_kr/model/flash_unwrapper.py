"""Training unwrapper for earth2studio FlashModel / FlashDiT / _FlashDiTBlock."""

from __future__ import annotations

import types
from contextlib import nullcontext
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from stormscope_kr.config import LoRASpec
from stormscope_kr.model.lora import (
    DEFAULT_LORA_TARGET_SUBSTRINGS,
    LoRALinear,
    extract_merged_state_dict,
    inject_lora,
)


def sigma_to_flow_time(sigma: Any) -> torch.Tensor:
    """Map non-negative EDM sigma to bounded linear-flow time ``t in (0, 1]``."""
    sigma_tensor = torch.as_tensor(sigma)
    if not torch.compiler.is_compiling() and bool((sigma_tensor < 0).any()):
        raise ValueError("sigma cannot be negative")
    return (1.0 + sigma_tensor).reciprocal()


def flow_time_to_sigma(time: Any) -> torch.Tensor:
    """Map linear-flow time ``t in (0, 1]`` to EDM sigma."""
    time_tensor = torch.as_tensor(time)
    if not torch.compiler.is_compiling() and bool(((time_tensor <= 0) | (time_tensor > 1)).any()):
        raise ValueError("flow time must lie in (0, 1]")
    return (1.0 - time_tensor) / time_tensor


def compute_edm_flow_coefficients(
    sigma: torch.Tensor,
    sigma_data: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute EDM-to-flow preconditioning coefficients matching ``FlashModel``."""
    sigma_4d = sigma.reshape(-1, 1, 1, 1)
    time_4d = sigma_to_flow_time(sigma_4d)
    noise_time = sigma_4d * time_4d
    denom = noise_time.square() + (sigma_data**2) * time_4d.square()
    velocity_skip = ((sigma_data**2) * time_4d - noise_time) / denom
    inv_sqrt_denom = denom.rsqrt()
    velocity_out = sigma_data * inv_sqrt_denom
    c_noise = sigma.log() / 4.0
    return time_4d, velocity_skip, velocity_out, inv_sqrt_denom, c_noise


def _build_rope_tables(dit: nn.Module, latent_hw: tuple[int, int], device: torch.device) -> tuple[Any, Any]:
    rope = getattr(dit, "rope", None)
    if rope is None:
        return None, None
    try:
        from physicsnemo.nn.module.rope import build_axial_rope_cos_sin_2d

        return build_axial_rope_cos_sin_2d(
            *latent_hw,
            rope.head_dim,
            theta=rope.theta,
            device=device,
        )
    except ImportError:
        cos = getattr(rope, "rope_cos", None)
        sin = getattr(rope, "rope_sin", None)
        if isinstance(cos, torch.Tensor):
            cos = cos.to(device=device)
        if isinstance(sin, torch.Tensor):
            sin = sin.to(device=device)
        return cos, sin


def _make_trainable_block_forward(block: nn.Module) -> Any:
    """Create a bound replacement for ``_FlashDiTBlock.forward`` allowing ``p_dropout``."""

    def _trainable_block_forward(
        self: nn.Module,
        x: torch.Tensor,
        c: torch.Tensor,
        attn_kwargs: dict[str, Any] | None = None,
        p_dropout: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift, scale, gate, shift_mlp, scale_mlp, gate_mlp = self.adaptive_modulation(c).chunk(6, dim=1)
        attention_input = self.modulation(self.pre_attention_norm(x), scale, shift)
        attention_kwargs = dict(attn_kwargs or {})
        invalid_token_mask = attention_kwargs.pop("invalid_token_mask", None)
        mask_token = getattr(self.attention, "mask_token", None)
        if invalid_token_mask is not None and mask_token is not None:
            attention_input = torch.where(
                invalid_token_mask[..., None],
                mask_token.to(attention_input),
                attention_input,
            )
        attended = self.attention(attention_input, **attention_kwargs)
        p_drop = float(p_dropout) if p_dropout is not None else 0.0
        if p_drop > 0.0 and self.training:
            attended = F.dropout(attended, p=p_drop, training=True)

        gate = gate.unsqueeze(1)
        gate_mlp = gate_mlp.unsqueeze(1)
        x = x + self.drop_path(gate * attended)
        mlp = self.linear(self.modulation(self.pre_mlp_norm(x), scale_mlp, shift_mlp))
        if p_drop > 0.0 and self.training:
            mlp = F.dropout(mlp, p=p_drop, training=True)
        return x + self.drop_path(gate_mlp * mlp)

    return types.MethodType(_trainable_block_forward, block)


def _make_trainable_features_from_tokens(
    dit: nn.Module,
    *,
    block_checkpointing: bool = False,
    p_dropout_ref: list[float | None] | None = None,
) -> Any:
    """Create a bound replacement for ``FlashDiT.forward_features_from_tokens`` bypassing ``training=True`` guard."""

    def _trainable_forward_features_from_tokens(
        self: nn.Module,
        tokens: torch.Tensor,
        latent_hw: tuple[int, int],
        time_step_cond: torch.Tensor | None,
        *,
        training: bool = False,  # noqa: ARG001 - deliberately permitted for fine-tuning
    ) -> torch.Tensor:
        if time_step_cond is None:
            time_step_cond = torch.zeros(tokens.shape[0], device=tokens.device, dtype=tokens.dtype)
        condition = self.conditioning_embedder(time_step_cond)
        cos, sin = _build_rope_tables(self, latent_hw, tokens.device)
        attention_kwargs = {
            "latent_hw": latent_hw,
            "rope_cos": cos,
            "rope_sin": sin,
            "invalid_token_mask": getattr(self, "invalid_token_mask_flat", None),
        }
        p_drop = p_dropout_ref[0] if p_dropout_ref is not None else None
        use_ckpt = block_checkpointing and torch.is_grad_enabled() and self.training
        for block in self.blocks:
            if use_ckpt:
                tokens = grad_checkpoint(
                    lambda tok, cond, blk=block: blk(
                        tok, cond, attn_kwargs=attention_kwargs, p_dropout=p_drop
                    ),
                    tokens,
                    condition,
                    use_reentrant=False,
                )
            else:
                tokens = block(tokens, condition, attn_kwargs=attention_kwargs, p_dropout=p_drop)
        projection = self.detokenizer.proj_layer
        shift, scale = projection.adaptive_modulation(condition).chunk(2, dim=1)
        return projection.modulation(projection.proj_layer_norm(tokens), scale, shift)

    return types.MethodType(_trainable_forward_features_from_tokens, dit)


def _configure_trainable_params(
    expert: nn.Module,
    lora_spec: LoRASpec | None,
    *,
    target_substrings: tuple[str, ...] = DEFAULT_LORA_TARGET_SUBSTRINGS,
) -> dict[str, Any]:
    """Freeze base parameters, inject LoRA, and unfreeze modules per ``LoRASpec``."""
    expert.requires_grad_(False)
    dit = expert.model

    lora_targets: list[str] = []
    if lora_spec is not None and lora_spec.rank > 0:
        search_root = getattr(dit, "blocks", dit)
        lora_targets = inject_lora(
            search_root,
            lora_spec,
            target_substrings=target_substrings,
            freeze_base=True,
        )

    if lora_spec is not None:
        if lora_spec.unfreeze_input_proj:
            tokenizer = getattr(dit, "tokenizer", None)
            if tokenizer is not None and hasattr(tokenizer, "x_embedder"):
                tokenizer.x_embedder.requires_grad_(True)

        if lora_spec.unfreeze_output_heads:
            if hasattr(expert, "head_weight") and isinstance(expert.head_weight, nn.Parameter):
                expert.head_weight.requires_grad_(True)
            if hasattr(expert, "head_bias") and isinstance(expert.head_bias, nn.Parameter):
                expert.head_bias.requires_grad_(True)

        if lora_spec.unfreeze_adaln:
            if hasattr(dit, "conditioning_embedder"):
                dit.conditioning_embedder.requires_grad_(True)
            for block in getattr(dit, "blocks", []):
                if hasattr(block, "adaptive_modulation"):
                    block.adaptive_modulation.requires_grad_(True)
            detok = getattr(dit, "detokenizer", None)
            if detok is not None and hasattr(detok, "proj_layer"):
                proj_layer = detok.proj_layer
                if hasattr(proj_layer, "adaptive_modulation"):
                    proj_layer.adaptive_modulation.requires_grad_(True)

    trainable_count = sum(p.numel() for p in expert.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in expert.parameters())
    return {
        "lora_layers": lora_targets,
        "trainable_params": trainable_count,
        "total_params": total_count,
    }


class UnwrappedFlashExpert(nn.Module):
    """Trainable wrapper around a ``FlashModel`` (or compatible mock) expert.

    Bypasses inference-only guards in ``FlashDiT.forward_features_from_tokens`` and
    ``_FlashDiTBlock.forward``, removes ``@torch.no_grad()`` barriers around
    ``prepare_condition_patch`` and ``prepare_inference_block``, and enables
    differentiable single-interval (Stage A) and fused-block (Stage B) passes.
    """

    def __init__(
        self,
        expert: nn.Module,
        lora_spec: LoRASpec | None = None,
        *,
        target_substrings: tuple[str, ...] = DEFAULT_LORA_TARGET_SUBSTRINGS,
        block_checkpointing: bool = False,
        p_dropout: float | None = None,
    ) -> None:
        super().__init__()
        self.expert = expert
        self.dit = expert.model
        self.lora_spec = lora_spec
        self._p_dropout_ref: list[float | None] = [p_dropout]
        self._saved_dit_forward_features_from_tokens: Any | None = None
        self._saved_block_forwards: list[tuple[nn.Module, Any]] = []

        self.patch_inference_guards(block_checkpointing=block_checkpointing)
        self.adapter_summary = _configure_trainable_params(
            self.expert,
            lora_spec,
            target_substrings=target_substrings,
        )

    @property
    def sigma_grid(self) -> torch.Tensor:
        return self.expert.sigma_grid

    @property
    def time_grid(self) -> torch.Tensor:
        return self.expert.time_grid

    @property
    def sigma_data(self) -> float:
        return float(getattr(self.expert, "sigma_data", 0.5))

    @property
    def num_intervals(self) -> int:
        return int(self.expert.num_intervals)

    def patch_inference_guards(self, *, block_checkpointing: bool = False) -> None:
        """Install trainable instance-level overrides on ``FlashDiT`` and its blocks."""
        # FlashDiT.prepare_tokens & _split_patch_projection cast inputs to float32 under autocast(False)
        tokenizer = getattr(self.dit, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.to(torch.float32)
        for buf_name in ("sigma_grid", "time_grid"):
            buf = getattr(self.expert, buf_name, None)
            if isinstance(buf, torch.Tensor) and buf.dtype != torch.float32:
                self.expert.register_buffer(buf_name, buf.to(torch.float32))

        if self._saved_dit_forward_features_from_tokens is None and hasattr(
            self.dit, "forward_features_from_tokens"
        ):
            self._saved_dit_forward_features_from_tokens = self.dit.forward_features_from_tokens
        self.dit.forward_features_from_tokens = _make_trainable_features_from_tokens(
            self.dit,
            block_checkpointing=block_checkpointing,
            p_dropout_ref=self._p_dropout_ref,
        )

        if not self._saved_block_forwards:
            for block in getattr(self.dit, "blocks", []):
                self._saved_block_forwards.append((block, block.forward))
                block.forward = _make_trainable_block_forward(block)

    def restore_inference_guards(self) -> None:
        """Restore original ``FlashDiT`` / ``_FlashDiTBlock`` inference-only methods."""
        if self._saved_dit_forward_features_from_tokens is not None:
            self.dit.forward_features_from_tokens = self._saved_dit_forward_features_from_tokens
            self._saved_dit_forward_features_from_tokens = None
        for block, orig_fwd in self._saved_block_forwards:
            block.forward = orig_fwd
        self._saved_block_forwards.clear()

    def set_image_size(self, height: int, width: int) -> None:
        cur_h = getattr(self.dit, "_height", None)
        cur_w = getattr(self.dit, "_width", None)
        if (cur_h, cur_w) != (height, width) and hasattr(self.dit, "set_image_size"):
            self.dit.set_image_size(height, width)

    def _trunk_dtype(self) -> torch.dtype:
        blocks = getattr(self.dit, "blocks", None)
        if blocks is not None and len(blocks) > 0:
            for p in blocks[0].parameters():
                return p.dtype if p.dtype in (torch.float16, torch.bfloat16) else torch.float32
        if hasattr(self.expert, "_trunk_dtype"):
            return self.expert._trunk_dtype()
        dtype = next(self.dit.parameters()).dtype
        return dtype if dtype in (torch.float16, torch.bfloat16) else torch.float32

    def prepare_condition_patch_trainable(self, condition: torch.Tensor) -> torch.Tensor:
        """Differentiable version of ``FlashModel.prepare_condition_patch`` (preserves grad to ``input_proj``)."""
        trunk_dtype = self._trunk_dtype()
        return self.dit.prepare_condition_patch(
            condition.to(device=self.expert.head_weight.device, dtype=trunk_dtype),
            state_channels=self.dit._out_chans,
            output_dtype=trunk_dtype,
        )

    def _run_features(
        self,
        model_input_state: torch.Tensor,
        c_noise: torch.Tensor,
        condition: torch.Tensor | None = None,
        condition_patch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        height, width = model_input_state.shape[-2:]
        self.set_image_size(height, width)
        trunk_dtype = self._trunk_dtype()
        t_embed = self.dit.conditioning_embedder.t_embedder
        time_embed_dtype = (
            t_embed.mlp[0].weight.dtype if hasattr(t_embed, "mlp") else t_embed.freqs.dtype
        )
        time_cond = c_noise.to(device=model_input_state.device, dtype=time_embed_dtype)

        if condition_patch is not None:
            return self.dit.forward_features_with_condition_patch(
                model_input_state.to(trunk_dtype),
                condition_patch.to(device=model_input_state.device, dtype=trunk_dtype),
                time_cond,
                training=self.training,
            )

        if condition is not None:
            full_input = torch.cat(
                (model_input_state, condition.to(device=model_input_state.device, dtype=model_input_state.dtype)),
                dim=1,
            )
        else:
            full_input = model_input_state

        return self.dit.forward_features(
            full_input.to(trunk_dtype),
            time_cond,
            p_dropout=None,
            training=self.training,
        )

    def _project_features(
        self,
        features: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        autocast_ctx = (
            torch.amp.autocast(device_type=features.device.type, enabled=False)
            if features.device.type in ("cuda", "cpu")
            else nullcontext()
        )
        with autocast_ctx:
            projected = torch.einsum(
                "bnh,oh->bno",
                features.to(torch.float32),
                weight.to(device=features.device, dtype=torch.float32),
            )
            projected = projected + bias.to(device=features.device, dtype=torch.float32)[None, None]
        return self.dit.unpatchify(projected, height, width)

    def forward_velocity(
        self,
        state: torch.Tensor,
        interval_idx: int,
        condition: torch.Tensor | None = None,
        *,
        condition_patch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict flow velocity ``v_theta(x_t, sigma_k, cond)`` for interval ``interval_idx``."""
        if not 0 <= interval_idx < self.num_intervals:
            raise IndexError(f"interval_idx {interval_idx} out of range [0, {self.num_intervals})")
        state_fp32 = state.to(torch.float64 if state.dtype == torch.float64 else torch.float32)
        sigma = self.sigma_grid[interval_idx].to(device=state_fp32.device, dtype=state_fp32.dtype)
        sigma_batch = sigma.reshape(1).expand(state_fp32.shape[0])
        _, velocity_skip, velocity_out, inv_sqrt_denom, c_noise = compute_edm_flow_coefficients(
            sigma_batch, sigma_data=self.sigma_data
        )
        model_input = inv_sqrt_denom * state_fp32
        features = self._run_features(model_input, c_noise, condition=condition, condition_patch=condition_patch)
        height, width = state_fp32.shape[-2:]
        raw_out = self._project_features(
            features,
            self.expert.head_weight[interval_idx],
            self.expert.head_bias[interval_idx],
            height,
            width,
        )
        return (velocity_skip * state_fp32 + velocity_out * raw_out.to(state_fp32.dtype)).to(state.dtype)

    def forward_block(
        self,
        state: torch.Tensor,
        start_index: int,
        end_index: int,
        condition: torch.Tensor | None = None,
        *,
        condition_patch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable Flash block update over intervals ``[start_index, end_index)``."""
        if start_index < 0 or end_index <= start_index or end_index > self.num_intervals:
            raise IndexError(f"Invalid Flash block [{start_index}, {end_index}) for {self.num_intervals} intervals")
        state_fp32 = state.to(torch.float64 if state.dtype == torch.float64 else torch.float32)
        sigma = self.sigma_grid[start_index].to(device=state_fp32.device, dtype=state_fp32.dtype)
        sigma_batch = sigma.reshape(1).expand(state_fp32.shape[0])
        _, velocity_skip, velocity_out, inv_sqrt_denom, c_noise = compute_edm_flow_coefficients(
            sigma_batch, sigma_data=self.sigma_data
        )

        coefficients = (self.time_grid[start_index + 1 : end_index + 1] - self.time_grid[start_index:end_index]).to(
            device=self.expert.head_weight.device, dtype=self.expert.head_weight.dtype
        )
        weight = torch.einsum("k,koh->oh", coefficients, self.expert.head_weight[start_index:end_index])
        bias = torch.einsum("k,ko->o", coefficients, self.expert.head_bias[start_index:end_index])
        delta = (self.time_grid[end_index] - self.time_grid[start_index]).to(
            device=state_fp32.device, dtype=state_fp32.dtype
        )

        model_input = inv_sqrt_denom * state_fp32
        features = self._run_features(model_input, c_noise, condition=condition, condition_patch=condition_patch)
        height, width = state_fp32.shape[-2:]
        residual = self._project_features(features, weight, bias, height, width)
        next_state = state_fp32 + delta * velocity_skip * state_fp32 + velocity_out * residual.to(state_fp32.dtype)
        return next_state.to(state.dtype)

    def extract_merged_state_dict(self) -> dict[str, torch.Tensor]:
        """Return a clean ``FlashModel`` state dict with LoRA weights merged into base linears."""
        return extract_merged_state_dict(self.expert)

    def count_lora_layers(self) -> int:
        return sum(1 for m in self.expert.modules() if isinstance(m, LoRALinear))


def unwrap_flash_experts(
    experts: Mapping[str, nn.Module],
    lora_spec: LoRASpec | None = None,
    *,
    target_substrings: tuple[str, ...] = DEFAULT_LORA_TARGET_SUBSTRINGS,
    block_checkpointing: bool = False,
    p_dropout: float | None = None,
) -> dict[str, UnwrappedFlashExpert]:
    """Wrap a dict of ``{'high', 'middle', 'low'}`` Flash experts for training."""
    return {
        name: UnwrappedFlashExpert(
            expert,
            lora_spec=lora_spec,
            target_substrings=target_substrings,
            block_checkpointing=block_checkpointing,
            p_dropout=p_dropout,
        )
        for name, expert in experts.items()
    }
