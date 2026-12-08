"""AMD ROCm (MI300X / gfx942) NATTEN 2D compatibility layer for StormScope FlashDiT.

StormScope ``3km_10min_flash`` uses ``physicsnemo.nn.module.dit_layers.RopeNatten2DSelfAttention``,
which dispatches 2D sliding-window neighborhood attention through module-level ``_na2d_func``.
On NVIDIA GPUs, native NATTEN CUTLASS/FNA kernels run untouched. On AMD ROCm GPUs where native
NATTEN CUDA kernels are unavailable, this module transparently patches ``_na2d_func`` with an
exact 2D sliding-window neighborhood attention backed by PyTorch SDPA (or ``flex_attention``).

Because only the functional attention kernel is substituted (no module hierarchy or parameter
name changes), all trained LoRA/AdaLN/head weights remain 100% compatible with NVIDIA
``flash-mdlus-v1`` deployment packages.
"""

from __future__ import annotations

import os
import sys
import types
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F

_MASK_CACHE: dict[tuple[int, int, int, int, int, int, str], torch.Tensor] = {}
_ORIGINAL_DIT_NA2D: Any = None


def is_rocm_runtime() -> bool:
    """Return True when running under PyTorch built for AMD ROCm/HIP."""
    return getattr(torch.version, "hip", None) is not None


def _normalize_pair(value: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"Expected 2-element pair, got {value!r}")
        return int(value[0]), int(value[1])
    v = int(value)
    return v, v


def _axis_window_mask_1d(length: int, kernel: int, dilation: int = 1, *, device: torch.device) -> torch.Tensor:
    """Build exact NATTEN 1D sliding-window boolean mask ``[L, L]`` (True = attend).

    Matches NATTEN's clamped-window boundary semantics:
    - For ``dilation == 1`` and ``kernel < length``: query ``i`` attends to
      ``[start, start + kernel - 1]`` where ``start = clamp(i - kernel // 2, 0, length - kernel)``.
    - For ``kernel >= length`` (with ``dilation == 1``): full attention over ``[0, length - 1]``.
    """
    if kernel <= 0 or dilation <= 0:
        raise ValueError(f"kernel ({kernel}) and dilation ({dilation}) must be positive")
    idx = torch.arange(length, device=device)
    if dilation == 1:
        if kernel >= length:
            return torch.ones((length, length), dtype=torch.bool, device=device)
        radius = kernel // 2
        start = (idx - radius).clamp(min=0, max=length - kernel)
        end = start + kernel  # exclusive
        return (idx.unsqueeze(0) >= start.unsqueeze(1)) & (idx.unsqueeze(0) < end.unsqueeze(1))

    # Dilated sliding window fallback
    span = (kernel - 1) * dilation + 1
    if span >= length:
        offsets = torch.arange(kernel, device=device) * dilation
        start = torch.zeros_like(idx)
        allowed = (start.unsqueeze(1) + offsets.unsqueeze(0)).clamp(max=length - 1)
        mask = torch.zeros((length, length), dtype=torch.bool, device=device)
        mask.scatter_(1, allowed, True)
        return mask
    radius = (kernel // 2) * dilation
    start = (idx - radius).clamp(min=0, max=length - span)
    offsets = torch.arange(kernel, device=device) * dilation
    allowed = start.unsqueeze(1) + offsets.unsqueeze(0)
    mask = torch.zeros((length, length), dtype=torch.bool, device=device)
    mask.scatter_(1, allowed, True)
    return mask


def build_na2d_window_mask(
    h: int,
    w: int,
    kernel_size: int | tuple[int, int],
    *,
    dilation: int | tuple[int, int] = 1,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return cached boolean 2D neighborhood attention mask of shape ``[h*w, h*w]``."""
    kh, kw = _normalize_pair(kernel_size)
    dh, dw = _normalize_pair(dilation)
    dev = torch.device(device)
    key = (int(h), int(w), kh, kw, dh, dw, str(dev))
    cached = _MASK_CACHE.get(key)
    if cached is not None:
        return cached
    mh = _axis_window_mask_1d(h, kh, dh, device=dev)
    mw = _axis_window_mask_1d(w, kw, dw, device=dev)
    mask = (mh[:, None, :, None] & mw[None, :, None, :]).reshape(h * w, h * w).contiguous()
    if len(_MASK_CACHE) >= 32:
        _MASK_CACHE.clear()
    _MASK_CACHE[key] = mask
    return mask


def sdpa_na2d(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: int | tuple[int, int],
    dilation: int | tuple[int, int] = 1,
    scale: float | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Exact 2D neighborhood attention in NATTEN ``[B, H, W, heads, D]`` layout via PyTorch SDPA."""
    if q.ndim != 5:
        raise ValueError(f"Expected 5D tensor [B, H, W, heads, D], got shape {tuple(q.shape)}")
    b, h, w, heads, d = q.shape
    kh, kw = _normalize_pair(kernel_size)
    dh, dw = _normalize_pair(dilation)

    q_4d = q.permute(0, 3, 1, 2, 4).reshape(b, heads, h * w, d).contiguous()
    k_4d = k.permute(0, 3, 1, 2, 4).reshape(b, heads, h * w, d).contiguous()
    v_4d = v.permute(0, 3, 1, 2, 4).reshape(b, heads, h * w, d).contiguous()

    # Fast path: kernel covers the entire spatial grid -> unmasked Flash/CK SDPA
    if dh == 1 and dw == 1 and kh >= h and kw >= w:
        out_4d = F.scaled_dot_product_attention(q_4d, k_4d, v_4d, attn_mask=None, scale=scale)
    else:
        mask = build_na2d_window_mask(h, w, (kh, kw), dilation=(dh, dw), device=q.device)
        out_4d = F.scaled_dot_product_attention(
            q_4d,
            k_4d,
            v_4d,
            attn_mask=mask.unsqueeze(0).unsqueeze(0),
            scale=scale,
        )
    return out_4d.reshape(b, heads, h, w, d).permute(0, 2, 3, 1, 4).contiguous()


def _probe_native_na2d(device: torch.device) -> tuple[bool, str]:
    """Run a tiny forward+backward probe on native ``natten.functional.na2d``."""
    try:
        from natten.functional import na2d
    except Exception as exc:
        return False, f"natten import failed: {exc}"
    try:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        q = torch.randn((1, 8, 8, 2, 16), device=device, dtype=dtype, requires_grad=True)
        k = torch.randn((1, 8, 8, 2, 16), device=device, dtype=dtype, requires_grad=True)
        v = torch.randn((1, 8, 8, 2, 16), device=device, dtype=dtype, requires_grad=True)
        out = na2d(q, k, v, kernel_size=3)
        loss = out.float().square().mean()
        loss.backward()
        if not torch.isfinite(loss) or q.grad is None or not torch.isfinite(q.grad).all():
            return False, "native na2d produced non-finite loss/grad"
        return True, "native na2d forward+backward ok"
    except Exception as exc:
        return False, f"native na2d failed: {exc}"


def _patch_physicsnemo_na2d(fn: Any) -> bool:
    """Replace ``physicsnemo.nn.module.dit_layers._na2d_func`` with ``fn``."""
    global _ORIGINAL_DIT_NA2D
    try:
        import physicsnemo.nn.module.dit_layers as dit_layers
    except Exception:
        return False
    if _ORIGINAL_DIT_NA2D is None and hasattr(dit_layers, "_na2d_func"):
        _ORIGINAL_DIT_NA2D = dit_layers._na2d_func
    dit_layers._na2d_func = fn
    return True


def _ensure_natten_importable() -> bool:
    """Register a stub ``natten`` module when NATTEN is not installed.

    earth2studio's ``StormScopeGOES/MRMS.load_model`` runs ``import natten`` as a
    hard precondition even though, with the sdpa_na2d patch, NATTEN is never
    called. Without this stub, inference on ROCm (no NATTEN wheel) fails before
    the model is built. Returns True when a stub was installed.
    """
    if "natten" in sys.modules:
        return False
    try:
        import natten  # noqa: F401

        return False
    except Exception:
        stub = types.ModuleType("natten")
        stub.__stormscope_stub__ = True  # type: ignore[attr-defined]
        sys.modules["natten"] = stub
        return True


def _use_sdpa(info: dict[str, Any]) -> None:
    info["backend"] = "sdpa_na2d"
    info["patched_physicsnemo"] = _patch_physicsnemo_na2d(sdpa_na2d)
    info["natten_stub"] = _ensure_natten_importable()


def restore_native_na2d() -> bool:
    """Restore the original ``physicsnemo.nn.module.dit_layers._na2d_func`` if previously patched."""
    global _ORIGINAL_DIT_NA2D
    if _ORIGINAL_DIT_NA2D is None:
        return False
    try:
        import physicsnemo.nn.module.dit_layers as dit_layers

        dit_layers._na2d_func = _ORIGINAL_DIT_NA2D
        return True
    except Exception:
        return False


def configure_natten_backend(mode: str | None = None) -> dict[str, Any]:
    """Configure NATTEN 2D backend for NVIDIA CUDA or AMD ROCm (MI300X).

    Parameters
    ----------
    mode:
        One of ``"auto"``, ``"native"``, ``"natten_flex"``, ``"sdpa"``.
        Defaults to ``os.environ.get("STORMSCOPE_NATTEN_BACKEND", "auto")``.
    """
    resolved_mode = (mode or os.environ.get("STORMSCOPE_NATTEN_BACKEND", "auto")).strip().lower()
    rocm = is_rocm_runtime()
    hip_version = getattr(torch.version, "hip", None)
    info: dict[str, Any] = {
        "requested_mode": resolved_mode,
        "is_rocm": rocm,
        "hip_version": hip_version,
        "backend": "native",
        "patched_physicsnemo": False,
        "reason": "",
    }

    if resolved_mode == "native":
        restore_native_na2d()
        info["reason"] = "explicit native backend"
        return info

    if resolved_mode == "sdpa":
        _use_sdpa(info)
        info["reason"] = "explicit PyTorch SDPA 2D neighborhood attention"
        return info

    if resolved_mode == "natten_flex":
        try:
            import natten

            if hasattr(natten, "set_backend"):
                natten.set_backend("flex-attention")
            elif hasattr(natten, "use_flex_attention"):
                natten.use_flex_attention(True)
            info["backend"] = "natten_flex"
            info["reason"] = "explicit NATTEN flex-attention backend"
            return info
        except Exception as exc:
            _use_sdpa(info)
            info["reason"] = f"natten_flex unavailable ({exc}); fell back to sdpa_na2d"
            return info

    # Default "auto" mode: untouched on NVIDIA CUDA; probe + safe fallback on AMD ROCm
    if not rocm:
        info["reason"] = "NVIDIA CUDA runtime detected; using native NATTEN"
        return info

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ok, msg = _probe_native_na2d(dev)
    if ok:
        info["backend"] = "native"
        info["reason"] = f"ROCm runtime: {msg}"
        return info

    # Try NATTEN's built-in flex-attention backend first
    try:
        import natten

        if hasattr(natten, "set_backend"):
            natten.set_backend("flex-attention")
        elif hasattr(natten, "use_flex_attention"):
            natten.use_flex_attention(True)
        ok_flex, msg_flex = _probe_native_na2d(dev)
        if ok_flex:
            info["backend"] = "natten_flex"
            info["reason"] = f"ROCm runtime: switched to NATTEN flex ({msg_flex})"
            return info
    except Exception:
        pass

    # Guaranteed ROCm fallback: exact 2D sliding-window SDPA
    _use_sdpa(info)
    info["reason"] = f"ROCm runtime: native na2d failed ({msg}); patched physicsnemo with sdpa_na2d"
    return info
