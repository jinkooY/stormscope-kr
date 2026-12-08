"""Lightweight pure-PyTorch synthetic FlashModel/FlashDiT fixture for CPU dry-runs & Windows tests."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from stormscope_kr.model.flash_unwrapper import sigma_to_flow_time


class _SyntheticTanhEmbedder(nn.Module):
    def __init__(self, freq_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.register_buffer("freqs", torch.arange(freq_dim // 2, dtype=torch.float32))
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t.unsqueeze(-1).float() * (self.freqs.unsqueeze(0) + 1.0)
        emb = torch.cat((torch.cos(args), torch.sin(args)), dim=-1)
        return self.mlp(emb)


class _SyntheticConditioningEmbedder(nn.Module):
    def __init__(self, freq_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.t_embedder = _SyntheticTanhEmbedder(freq_dim, embed_dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.t_embedder(t)


class _SyntheticXEmbedder(nn.Module):
    def __init__(self, in_chans: int, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.img_size = (32, 32)


class _SyntheticTokenizer(nn.Module):
    def __init__(self, in_chans: int, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        self.x_embedder = _SyntheticXEmbedder(in_chans, embed_dim, patch_size)
        self.input_size = (32, 32)
        self.h_patches = 8
        self.w_patches = 8
        self.num_patches = 64

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.x_embedder.proj(x).flatten(2).transpose(1, 2)


class _SyntheticAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.q_norm = nn.LayerNorm(self.head_dim, elementwise_affine=True, eps=1e-5)
        self.k_norm = nn.LayerNorm(self.head_dim, elementwise_affine=True, eps=1e-5)
        self.mask_token = None

    def forward(self, x: torch.Tensor, **_: Any) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self.q_norm(q)
        k = self.k_norm(k)
        attn = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class _SyntheticMlp(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class _SyntheticFlashDiTBlock(nn.Module):
    """Mirrors ``_FlashDiTBlock`` structure and its ``p_dropout`` inference-only guard."""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.attention = _SyntheticAttention(embed_dim, num_heads)
        self.pre_attention_norm = nn.LayerNorm(embed_dim)
        self.pre_mlp_norm = nn.LayerNorm(embed_dim)
        self.linear = _SyntheticMlp(embed_dim)
        self.adaptive_modulation = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 6 * embed_dim))
        self.drop_path = nn.Identity()

    @staticmethod
    def modulation(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        attn_kwargs: dict[str, Any] | None = None,
        p_dropout: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        if p_dropout not in (None, 0, 0.0):
            raise ValueError("the packaged Flash DiT supports inference only")
        shift, scale, gate, shift_mlp, scale_mlp, gate_mlp = self.adaptive_modulation(c).chunk(6, dim=1)
        attn_in = self.modulation(self.pre_attention_norm(x), scale, shift)
        attended = self.attention(attn_in, **(attn_kwargs or {}))
        x = x + gate.unsqueeze(1) * attended
        mlp_out = self.linear(self.modulation(self.pre_mlp_norm(x), scale_mlp, shift_mlp))
        return x + gate_mlp.unsqueeze(1) * mlp_out


class _SyntheticProjLayer(nn.Module):
    def __init__(self, embed_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj_layer_norm = nn.LayerNorm(embed_dim)
        self.output_projection = nn.Linear(embed_dim, out_dim)
        self.adaptive_modulation = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 2 * embed_dim))

    @staticmethod
    def modulation(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class _SyntheticDetokenizer(nn.Module):
    def __init__(self, embed_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj_layer = _SyntheticProjLayer(embed_dim, out_dim)
        self.input_size = (32, 32)
        self.h_patches = 8
        self.w_patches = 8


class SyntheticFlashDiT(nn.Module):
    """Mirrors ``FlashDiT`` including its ``training=True`` inference-only guard."""

    def __init__(
        self,
        *,
        height: int = 32,
        width: int = 32,
        patch_size: int = 4,
        in_chans: int = 75,
        base_out_chans: int = 3,
        embed_dim: int = 32,
        depth: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self._height = height
        self._width = width
        self._patch_size = patch_size
        self._in_chans = in_chans
        self._out_chans = base_out_chans
        self.tokenizer = _SyntheticTokenizer(in_chans, embed_dim, patch_size)
        self.conditioning_embedder = _SyntheticConditioningEmbedder(16, embed_dim)
        self.blocks = nn.ModuleList([_SyntheticFlashDiTBlock(embed_dim, num_heads) for _ in range(depth)])
        self.detokenizer = _SyntheticDetokenizer(embed_dim, base_out_chans * patch_size * patch_size)
        self.invalid_token_mask_flat = None

    def set_image_size(self, height: int, width: int) -> None:
        self._height, self._width = height, width
        lh, lw = height // self._patch_size, width // self._patch_size
        self.tokenizer.input_size = (height, width)
        self.tokenizer.h_patches, self.tokenizer.w_patches = lh, lw
        self.tokenizer.num_patches = lh * lw

    def prepare_patch_tokens(self, patch: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        return patch.flatten(2).transpose(1, 2), (patch.shape[-2], patch.shape[-1])

    def prepare_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        tokens = self.tokenizer(x.to(self.tokenizer.x_embedder.proj.weight.dtype))
        return tokens.to(x.dtype), (x.shape[-2] // self._patch_size, x.shape[-1] // self._patch_size)

    def _split_patch_projection(
        self,
        x: torch.Tensor,
        *,
        channel_start: int,
        channel_stop: int,
        include_bias: bool,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        proj = self.tokenizer.x_embedder.proj
        out = F.conv2d(
            x.to(proj.weight.dtype),
            proj.weight[:, channel_start:channel_stop],
            proj.bias if include_bias else None,
            stride=proj.stride,
            padding=proj.padding,
        )
        return out.to(output_dtype)

    def prepare_condition_patch(
        self,
        condition: torch.Tensor,
        *,
        state_channels: int,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        return self._split_patch_projection(
            condition,
            channel_start=state_channels,
            channel_stop=self._in_chans,
            include_bias=False,
            output_dtype=output_dtype,
        )

    def forward_features_from_tokens(
        self,
        tokens: torch.Tensor,
        latent_hw: tuple[int, int],
        time_step_cond: torch.Tensor | None,
        *,
        training: bool = False,
    ) -> torch.Tensor:
        if training:
            raise ValueError("the packaged Flash DiT supports inference only")
        if time_step_cond is None:
            time_step_cond = torch.zeros(tokens.shape[0], device=tokens.device, dtype=tokens.dtype)
        condition = self.conditioning_embedder(time_step_cond)
        for blk in self.blocks:
            tokens = blk(tokens, condition)
        proj = self.detokenizer.proj_layer
        shift, scale = proj.adaptive_modulation(condition).chunk(2, dim=1)
        return proj.modulation(proj.proj_layer_norm(tokens), scale, shift)

    def forward_features(
        self,
        x: torch.Tensor,
        time_step_cond: torch.Tensor | None = None,
        *,
        p_dropout: float | None = None,
        training: bool = False,
    ) -> torch.Tensor:
        if p_dropout not in (None, 0, 0.0):
            raise ValueError("the StormScope Flash DiT does not use labels, points, or dropout")
        tokens, latent_hw = self.prepare_tokens(x)
        return self.forward_features_from_tokens(tokens, latent_hw, time_step_cond, training=training)

    def forward_features_with_condition_patch(
        self,
        state_input: torch.Tensor,
        condition_patch: torch.Tensor,
        time_step_cond: torch.Tensor | None = None,
        *,
        training: bool = False,
        **_: Any,
    ) -> torch.Tensor:
        state_patch = self._split_patch_projection(
            state_input,
            channel_start=0,
            channel_stop=state_input.shape[1],
            include_bias=True,
            output_dtype=state_input.dtype,
        )
        tokens, latent_hw = self.prepare_patch_tokens(state_patch + condition_patch)
        return self.forward_features_from_tokens(tokens, latent_hw, time_step_cond, training=training)

    def unpatchify(self, tokens: torch.Tensor, height: int | None = None, width: int | None = None) -> torch.Tensor:
        h = height or self._height
        w = width or self._width
        ph, pw = h // self._patch_size, w // self._patch_size
        b = tokens.shape[0]
        tokens = tokens.reshape(b, ph, pw, self._patch_size, self._patch_size, self._out_chans)
        return tokens.permute(0, 5, 1, 3, 2, 4).reshape(b, self._out_chans, h, w)


class SyntheticFlashModel(nn.Module):
    """Mirrors ``FlashModel`` for pure-PyTorch CPU verification."""

    def __init__(
        self,
        *,
        sigma_grid: torch.Tensor,
        block_boundaries: list[int],
        height: int = 32,
        width: int = 32,
        in_chans: int = 75,
        out_chans: int = 3,
        embed_dim: int = 32,
        depth: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.model = SyntheticFlashDiT(
            height=height,
            width=width,
            in_chans=in_chans,
            base_out_chans=out_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
        )
        self.sigma_data = 0.5
        sigmas = sigma_grid.to(torch.float32)
        self.num_intervals = int(sigmas.numel() - 1)
        self.register_buffer("sigma_grid", sigmas.contiguous())
        self.register_buffer("time_grid", sigma_to_flow_time(sigmas).contiguous())
        self.register_buffer("block_boundaries", torch.tensor(block_boundaries, dtype=torch.long))
        proj = self.model.detokenizer.proj_layer.output_projection
        self.head_weight = nn.Parameter(proj.weight.detach().unsqueeze(0).repeat(self.num_intervals, 1, 1))
        self.head_bias = nn.Parameter(proj.bias.detach().unsqueeze(0).repeat(self.num_intervals, 1))
        self.eval().requires_grad_(False)


def build_synthetic_flash_experts(
    *,
    height: int = 32,
    width: int = 32,
    in_chans: int = 75,
    out_chans: int = 3,
    embed_dim: int = 32,
    depth: int = 2,
    num_heads: int = 4,
    interval_counts: tuple[int, int, int] = (4, 4, 5),
) -> dict[str, SyntheticFlashModel]:
    """Create ``high``, ``middle``, ``low`` synthetic Flash experts with continuous sigma handoffs."""
    n_hi, n_mid, n_lo = interval_counts
    # Uniform flow-time grid from sigma=800 -> 0
    t_total = torch.linspace(1.0 / 801.0, 1.0, n_hi + n_mid + n_lo + 1, dtype=torch.float32)
    sigmas_all = (1.0 - t_total) / t_total
    sigmas_all[0] = 800.0
    sigmas_all[-1] = 0.0

    s_hi = sigmas_all[: n_hi + 1]
    s_mid = sigmas_all[n_hi : n_hi + n_mid + 1]
    s_lo = sigmas_all[n_hi + n_mid :]

    return {
        "high": SyntheticFlashModel(
            sigma_grid=s_hi,
            block_boundaries=[0, n_hi],
            height=height,
            width=width,
            in_chans=in_chans,
            out_chans=out_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
        ),
        "middle": SyntheticFlashModel(
            sigma_grid=s_mid,
            block_boundaries=[0, n_mid],
            height=height,
            width=width,
            in_chans=in_chans,
            out_chans=out_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
        ),
        "low": SyntheticFlashModel(
            sigma_grid=s_lo,
            block_boundaries=list(range(0, n_lo + 1)),
            height=height,
            width=width,
            in_chans=in_chans,
            out_chans=out_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
        ),
    }
