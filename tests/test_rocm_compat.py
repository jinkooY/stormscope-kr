"""Tests for AMD ROCm NATTEN 2D compatibility layer and MI300X Option A configs."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from stormscope_kr.config import load_config
from stormscope_kr.model.rocm_compat import (
    build_na2d_window_mask,
    configure_natten_backend,
    sdpa_na2d,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reference_na2d_naive(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kernel_size: int | tuple[int, int],
) -> torch.Tensor:
    """Brute-force reference 2D sliding-window attention with NATTEN clamped border semantics."""
    b, h, w, heads, d = q.shape
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    scale = 1.0 / math.sqrt(d)
    out = torch.zeros_like(q)

    def _span(pos: int, length: int, ksz: int) -> tuple[int, int]:
        if ksz >= length:
            return 0, length
        start = max(0, min(pos - ksz // 2, length - ksz))
        return start, start + ksz

    for i in range(h):
        r0, r1 = _span(i, h, kh)
        for j in range(w):
            c0, c1 = _span(j, w, kw)
            q_ij = q[:, i, j, :, :]  # [B, heads, D]
            k_win = k[:, r0:r1, c0:c1, :, :].reshape(b, -1, heads, d)
            v_win = v[:, r0:r1, c0:c1, :, :].reshape(b, -1, heads, d)
            logits = torch.einsum("bhd,bnhd->bhn", q_ij, k_win) * scale
            probs = torch.softmax(logits, dim=-1)
            out[:, i, j, :, :] = torch.einsum("bhn,bnhd->bhd", probs, v_win)
    return out


@pytest.mark.parametrize(
    ("h", "w", "kernel"),
    [
        (6, 7, 3),
        (8, 6, (5, 3)),
        (5, 5, 7),  # kernel >= grid -> full attention fast path
    ],
)
def test_sdpa_na2d_matches_naive_reference_and_backprops(h: int, w: int, kernel: int | tuple[int, int]) -> None:
    torch.manual_seed(42)
    q = torch.randn((2, h, w, 3, 16), dtype=torch.float32, requires_grad=True)
    k = torch.randn((2, h, w, 3, 16), dtype=torch.float32, requires_grad=True)
    v = torch.randn((2, h, w, 3, 16), dtype=torch.float32, requires_grad=True)

    out_sdpa = sdpa_na2d(q, k, v, kernel_size=kernel)
    out_ref = _reference_na2d_naive(q.detach(), k.detach(), v.detach(), kernel_size=kernel)

    assert out_sdpa.shape == q.shape
    torch.testing.assert_close(out_sdpa, out_ref, atol=1e-5, rtol=1e-5)

    loss = out_sdpa.square().mean()
    loss.backward()
    for t in (q, k, v):
        assert t.grad is not None
        assert torch.isfinite(t.grad).all()
        assert float(t.grad.abs().max()) > 0.0


def test_build_na2d_window_mask_exact_counts() -> None:
    mask = build_na2d_window_mask(10, 12, kernel_size=5, device="cpu")
    assert mask.shape == (120, 120)
    assert mask.dtype == torch.bool
    # Every query (including corners/borders) attends to exactly 5x5 = 25 neighbors
    assert torch.all(mask.sum(dim=-1) == 25)


def test_configure_natten_backend_patches_and_restores(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_dit = SimpleNamespace(_na2d_func=lambda *a, **kw: "original")
    import sys

    fake_pkg = SimpleNamespace(nn=SimpleNamespace(module=SimpleNamespace(dit_layers=dummy_dit)))
    monkeypatch.setitem(sys.modules, "physicsnemo", fake_pkg)
    monkeypatch.setitem(sys.modules, "physicsnemo.nn", fake_pkg.nn)
    monkeypatch.setitem(sys.modules, "physicsnemo.nn.module", fake_pkg.nn.module)
    monkeypatch.setitem(sys.modules, "physicsnemo.nn.module.dit_layers", dummy_dit)

    info = configure_natten_backend("sdpa")
    assert info["backend"] == "sdpa_na2d"
    assert info["patched_physicsnemo"] is True
    assert dummy_dit._na2d_func is sdpa_na2d

    info_native = configure_natten_backend("native")
    assert info_native["backend"] == "native"
    assert dummy_dit._na2d_func() == "original"


def test_sdpa_backend_makes_natten_importable_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """earth2studio load_model does a hard ``import natten``; sdpa mode must satisfy it."""
    import builtins
    import sys

    real_import = builtins.__import__

    def _no_natten(name, *args, **kwargs):
        if name == "natten" or name.startswith("natten."):
            raise ModuleNotFoundError("No module named 'natten'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "natten", raising=False)
    monkeypatch.setattr(builtins, "__import__", _no_natten)
    info = configure_natten_backend("sdpa")
    monkeypatch.setattr(builtins, "__import__", real_import)

    assert info["backend"] == "sdpa_na2d"
    assert info["natten_stub"] is True
    import natten  # noqa: F401  (resolved from sys.modules stub)

    assert getattr(natten, "HAS_LIBNATTEN", True) is not False
    assert getattr(sys.modules["natten"], "__stormscope_stub__", False) is True


@pytest.mark.parametrize(
    ("rel_path", "expected_branch", "expected_shape"),
    [
        ("configs/kr_goes_3km_mi300x.yaml", "goes", (300, 316)),
        ("configs/kr_goes_2km_compact_mi300x.yaml", "goes", (368, 384)),
        ("configs/kr_3km_tier_m_mi300x.yaml", "mrms", (300, 316)),
        ("configs/kr_2km_compact_tier_m_mi300x.yaml", "mrms", (368, 384)),
        ("configs/kr_goes_3km_tier_m_mi300x.yaml", "goes", (300, 316)),
        ("configs/kr_goes_2km_compact_tier_m_mi300x.yaml", "goes", (368, 384)),
    ],
)
def test_mi300x_configs_load_cleanly(rel_path: str, expected_branch: str, expected_shape: tuple[int, int]) -> None:
    cfg = load_config(REPO_ROOT / rel_path)
    assert cfg.target_branch == expected_branch
    assert cfg.coord_norm_profile == "kr_v1"
    assert tuple(cfg.grid.expected_shape) == expected_shape
    assert cfg.stage_a.batch_size * cfg.stage_a.grad_accum == 8
    assert cfg.colab.precision == "bf16"
