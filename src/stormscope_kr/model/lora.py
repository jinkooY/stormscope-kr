"""Parameter-efficient LoRA injection, merging, and state extraction for FlashDiT."""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from stormscope_kr.config import LoRASpec

DEFAULT_LORA_TARGET_SUBSTRINGS: tuple[str, ...] = (
    "attention.qkv",
    "attention.proj",
    "linear.layers.0",
    "linear.layers.2",
)


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around an ``nn.Linear`` layer."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: int = 32,
        dropout: float = 0.0,
        *,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.alpha = int(alpha)
        self.scaling = float(alpha) / float(rank)
        self.lora_dropout: nn.Module = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        if freeze_base:
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dropped = self.lora_dropout(x)
        a_out = F.linear(dropped, self.lora_A.to(dtype=dropped.dtype, device=dropped.device))
        b_out = F.linear(a_out, self.lora_B.to(dtype=a_out.dtype, device=a_out.device))
        return out + b_out * self.scaling

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        """Return ``W_base + scaling * (B @ A)`` in the base weight dtype without mutating base."""
        delta = (
            self.lora_B.detach().to(torch.float32) @ self.lora_A.detach().to(torch.float32)
        ) * self.scaling
        merged = self.base.weight.detach().to(torch.float32) + delta
        return merged.to(dtype=self.base.weight.dtype, device=self.base.weight.device)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """Create a standard ``nn.Linear`` containing merged base + LoRA weights."""
        linear = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        linear.weight.copy_(self.merged_weight())
        if self.base.bias is not None and linear.bias is not None:
            linear.bias.copy_(self.base.bias.detach())
        return linear


def _matches_target(full_name: str, target_substrings: Iterable[str]) -> bool:
    return any(sub in full_name for sub in target_substrings)


def inject_lora(
    module: nn.Module,
    lora_spec: LoRASpec,
    *,
    target_substrings: Iterable[str] = DEFAULT_LORA_TARGET_SUBSTRINGS,
    freeze_base: bool = True,
) -> list[str]:
    """Replace matching ``nn.Linear`` submodules inside ``module`` with ``LoRALinear``.

    Returns the sorted list of replaced module paths.
    """
    if lora_spec.rank <= 0:
        return []
    targets = tuple(target_substrings)
    replaced: list[str] = []

    def _recurse(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, LoRALinear):
                continue
            if isinstance(child, nn.Linear) and _matches_target(full_name, targets):
                wrapped = LoRALinear(
                    child,
                    rank=lora_spec.rank,
                    alpha=lora_spec.alpha,
                    dropout=lora_spec.dropout,
                    freeze_base=freeze_base,
                )
                setattr(parent, child_name, wrapped)
                replaced.append(full_name)
            else:
                _recurse(child, full_name)

    _recurse(module, "")
    return sorted(replaced)


def merge_lora(module: nn.Module) -> int:
    """In-place merge all ``LoRALinear`` layers back into plain ``nn.Linear`` modules."""
    merged_count = 0

    def _recurse(parent: nn.Module) -> None:
        nonlocal merged_count
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.merge_to_linear())
                merged_count += 1
            else:
                _recurse(child)

    _recurse(module)
    return merged_count


def extract_merged_state_dict(
    module: nn.Module,
    *,
    strip_prefix: str = "",
) -> dict[str, torch.Tensor]:
    """Extract a deployment-clean ``state_dict`` with LoRA weights folded into base linears.

    Does NOT mutate ``module``, so training can continue after snapshotting.
    """
    lora_map: dict[str, LoRALinear] = {}
    for mod_name, mod in module.named_modules():
        if isinstance(mod, LoRALinear):
            lora_map[mod_name] = mod

    raw_sd = module.state_dict()
    merged_sd: dict[str, torch.Tensor] = {}

    for key, val in raw_sd.items():
        # Skip raw LoRA adapter tensors and handle LoRALinear.base.* remapping
        matched_lora_prefix = None
        for mod_name in lora_map:
            prefix_dot = f"{mod_name}."
            if key.startswith(prefix_dot):
                matched_lora_prefix = mod_name
                break

        if matched_lora_prefix is not None:
            suffix = key[len(matched_lora_prefix) + 1 :]
            if suffix in ("lora_A", "lora_B"):
                continue
            if suffix == "base.weight":
                out_key = f"{matched_lora_prefix}.weight"
                tensor = lora_map[matched_lora_prefix].merged_weight().cpu()
            elif suffix == "base.bias":
                out_key = f"{matched_lora_prefix}.bias"
                tensor = val.detach().clone().cpu()
            else:
                continue
        else:
            out_key = key
            tensor = val.detach().clone().cpu()

        if strip_prefix and out_key.startswith(strip_prefix):
            out_key = out_key[len(strip_prefix) :]
        merged_sd[out_key] = tensor

    return merged_sd


def trainable_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return a CPU state dict containing only parameters with ``requires_grad=True``."""
    return {
        name: param.detach().clone().cpu()
        for name, param in module.named_parameters()
        if param.requires_grad
    }


def load_trainable_state_dict(
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
    *,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load saved trainable parameters into ``module`` without touching frozen weights."""
    param_map = dict(module.named_parameters())
    missing = [name for name, p in param_map.items() if p.requires_grad and name not in state_dict]
    unexpected = [name for name in state_dict if name not in param_map]
    if strict and (missing or unexpected):
        raise KeyError(
            f"Trainable state_dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    with torch.no_grad():
        for name, tensor in state_dict.items():
            if name in param_map:
                param = param_map[name]
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))
    return missing, unexpected
