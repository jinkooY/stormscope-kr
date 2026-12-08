"""Step 2 model-train tests: unwrapper, LoRA, kr_v1 coord norm, Stage A/B, checkpointer, repack, notebooks, CLI."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from stormscope_kr.config import LoRASpec, load_config
from stormscope_kr.contracts import KR_COORD_NORM, US_COORD_NORM
from stormscope_kr.model.coord_norm import (
    build_mrms_condition,
    compute_cos_zenith_grid,
    denormalize_mrms_state,
    normalize_latlon,
    normalize_mrms_state,
)
from stormscope_kr.model.flash_unwrapper import UnwrappedFlashExpert, unwrap_flash_experts
from stormscope_kr.model.lora import LoRALinear, extract_merged_state_dict, inject_lora, merge_lora
from stormscope_kr.model.repack import compute_file_sha256, repack_experts_to_package
from stormscope_kr.train.checkpoint import AtomicCheckpointer
from stormscope_kr.train.losses import (
    almost_fair_crps_loss,
    compute_heavy_echo_weights,
    interval_flow_matching_loss,
)
from stormscope_kr.train.stage_a import StageATrainer, stage_a_flow_matching_step
from stormscope_kr.train.stage_b import (
    StageBTrainer,
    build_stage_b_chain_plan,
    stage_b_unrolled_step,
    unroll_flash_chain_trainable,
)
from stormscope_kr.train.synthetic_flash import SyntheticFlashModel, build_synthetic_flash_experts

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_batch(
    *,
    batch_size: int = 1,
    n_frames: int = 8,
    height: int = 32,
    width: int = 32,
) -> dict[str, object]:
    lat = np.linspace(33.0, 39.0, height, dtype=np.float64)[:, None].repeat(width, axis=1)
    lon = np.linspace(124.0, 131.0, width, dtype=np.float64)[None, :].repeat(height, axis=0)
    valid = torch.ones((height, width), dtype=torch.bool)
    goes = torch.randn((batch_size, n_frames, 8, height, width), dtype=torch.float32)
    mrms = torch.rand((batch_size, n_frames, 3, height, width), dtype=torch.float32) * 50.0 - 10.0
    mrms[:, :, 2] = torch.rand((batch_size, n_frames, height, width), dtype=torch.float32) * 3.0
    return {
        "goes": goes,
        "mrms": mrms,
        "lat": torch.from_numpy(lat),
        "lon": torch.from_numpy(lon),
        "t0_utc": ["2025-07-17T06:00:00Z"] * batch_size,
        "nexrad_proximity": torch.rand((height, width), dtype=torch.float32),
        "topo": torch.rand((height, width), dtype=torch.float32),
        "valid_mask": valid,
        "conditioning_valid_mask": valid,
    }


def test_unwrapper_bypasses_inference_guards_and_selective_unfreeze():
    raw_experts = build_synthetic_flash_experts(height=32, width=32)
    raw = raw_experts["low"]

    # Confirm the raw synthetic FlashDiT enforces the exact same inference-only guards
    dummy_tokens = torch.randn(1, 64, 32)
    with pytest.raises(ValueError, match="inference only"):
        raw.model.forward_features_from_tokens(dummy_tokens, (8, 8), None, training=True)
    with pytest.raises(ValueError, match="inference only"):
        raw.model.blocks[0](dummy_tokens, torch.randn(1, 32), p_dropout=0.1)

    spec = LoRASpec(
        rank=4,
        alpha=8,
        dropout=0.05,
        unfreeze_input_proj=True,
        unfreeze_output_heads=True,
        unfreeze_adaln=True,
    )
    unwrapped = UnwrappedFlashExpert(raw, lora_spec=spec, p_dropout=0.1)
    unwrapped.train()

    # After unwrapping, training=True and p_dropout no longer raise
    out_tok = raw.model.forward_features_from_tokens(dummy_tokens, (8, 8), None, training=True)
    assert out_tok.shape == dummy_tokens.shape
    blk_out = raw.model.blocks[0](dummy_tokens, torch.randn(1, 32), p_dropout=0.1)
    assert blk_out.shape == dummy_tokens.shape

    # Check selective unfreezing
    assert raw.model.tokenizer.x_embedder.proj.weight.requires_grad
    assert raw.head_weight.requires_grad
    assert raw.head_bias.requires_grad
    assert raw.model.blocks[0].adaptive_modulation[1].weight.requires_grad
    assert unwrapped.count_lora_layers() > 0

    # Frozen base weights inside LoRALinear must stay frozen
    for mod in raw.modules():
        if isinstance(mod, LoRALinear):
            assert not mod.base.weight.requires_grad
            assert mod.lora_A.requires_grad
            assert mod.lora_B.requires_grad

    # Gradient flow through forward_velocity
    x_t = torch.randn(1, 3, 32, 32)
    cond = torch.randn(1, 72, 32, 32)
    v_pred = unwrapped.forward_velocity(x_t, interval_idx=2, condition=cond)
    v_pred.square().mean().backward()

    assert raw.model.tokenizer.x_embedder.proj.weight.grad is not None
    assert float(raw.model.tokenizer.x_embedder.proj.weight.grad.abs().sum()) > 0
    assert raw.head_weight.grad is not None
    assert float(raw.head_weight.grad[2].abs().sum()) > 0
    assert float(raw.head_weight.grad[0].abs().sum()) == 0  # Only interval 2 used

    # Restore restores inference-only guards
    unwrapped.restore_inference_guards()
    with pytest.raises(ValueError, match="inference only"):
        raw.model.forward_features_from_tokens(dummy_tokens, (8, 8), None, training=True)


def test_lora_injection_identity_merge_and_non_destructive_extract():
    layer = nn.Linear(16, 24)
    model = nn.Sequential(nn.ModuleDict({"attention": nn.ModuleDict({"qkv": layer})}))
    # Build nested attr cleanly
    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = nn.Module()
            self.attention.qkv = nn.Linear(16, 24)
            self.attention.proj = nn.Linear(24, 16)

    blk = _Block()
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        ref_before = blk.attention.proj(blk.attention.qkv(x))

    spec = LoRASpec(
        rank=4,
        alpha=8,
        dropout=0.0,
        unfreeze_input_proj=False,
        unfreeze_output_heads=False,
        unfreeze_adaln=False,
    )
    replaced = inject_lora(blk, spec)
    assert replaced == ["attention.proj", "attention.qkv"]

    # Zero-init B -> exact identity at initialization
    with torch.no_grad():
        out_init = blk.attention.proj(blk.attention.qkv(x))
    torch.testing.assert_close(out_init, ref_before, atol=1e-6, rtol=1e-6)

    # Perturb lora_B so delta != 0, then verify non-destructive extract + in-place merge parity
    with torch.no_grad():
        blk.attention.qkv.lora_B.normal_(std=0.2)
        blk.attention.proj.lora_B.normal_(std=0.2)
        out_lora = blk.attention.proj(blk.attention.qkv(x))

    merged_sd = extract_merged_state_dict(blk)
    assert set(merged_sd.keys()) == {
        "attention.qkv.weight",
        "attention.qkv.bias",
        "attention.proj.weight",
        "attention.proj.bias",
    }

    merged_count = merge_lora(blk)
    assert merged_count == 2
    assert isinstance(blk.attention.qkv, nn.Linear)
    with torch.no_grad():
        out_merged = blk.attention.proj(blk.attention.qkv(x))
    torch.testing.assert_close(out_merged, out_lora, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(blk.attention.qkv.weight, merged_sd["attention.qkv.weight"])


def test_coord_norm_kr_v1_vs_us_shift_and_condition_shape():
    lat = np.array([[36.0, 36.0], [38.5, 38.5]], dtype=np.float64)
    lon = np.array([[127.5, -97.5], [127.5, 262.5]], dtype=np.float64)

    nlat_kr, nlon_kr = normalize_latlon(lat, lon, profile="kr_v1")
    assert np.isclose(nlat_kr[0, 0], 0.0)
    assert np.isclose(nlon_kr[0, 0], 0.0)

    nlat_us, nlon_us = normalize_latlon(lat, lon, profile="us_shift")
    assert np.isclose(nlat_us[1, 1], 0.0)
    # 262.5 wraps to -97.5 in [-180, 180); (-97.5 - 262.5) / 36.0 = -10.0 (StormScopeBase parity)
    assert np.isclose(nlon_us[1, 1], (-97.5 - US_COORD_NORM["central_lon"]) / US_COORD_NORM["lon_scale"])
    assert np.isclose(nlon_us[0, 1], -10.0)

    cz = compute_cos_zenith_grid("2025-07-17T03:00:00Z", lon, lat)
    assert cz.shape == (2, 2)
    assert np.all((cz >= -1.0) & (cz <= 1.0))

    batch = _make_sample_batch(batch_size=2, n_frames=6, height=32, width=32)
    cond = build_mrms_condition(
        batch["goes"],
        batch["mrms"],
        batch["lat"],
        batch["lon"],
        batch["t0_utc"],
        batch["nexrad_proximity"],
        batch["topo"],
        coord_norm_profile="kr_v1",
        valid_mask=batch["valid_mask"],
        conditioning_valid_mask=batch["conditioning_valid_mask"],
    )
    assert cond.shape == (2, 72, 32, 32)
    assert torch.isfinite(cond).all()

    # Check state normalization / denormalization round-trip
    raw_state = torch.tensor([[[[25.0]], [[18.0]], [[1.5]]]], dtype=torch.float32)
    norm_state = normalize_mrms_state(raw_state)
    rec_state = denormalize_mrms_state(norm_state)
    torch.testing.assert_close(rec_state, raw_state, atol=1e-5, rtol=1e-5)
    assert KR_COORD_NORM["central_lat"] == 36.0


def test_stage_a_flow_matching_loss_and_trainer_step():
    raw_experts = build_synthetic_flash_experts(height=32, width=32)
    cfg = load_config(REPO_ROOT / "configs" / "kr_3km.yaml")
    experts = unwrap_flash_experts(raw_experts, cfg.lora)
    batch = _make_sample_batch(batch_size=1, n_frames=7, height=32, width=32)

    loss, info = stage_a_flow_matching_step(
        experts,
        batch,
        coord_norm_profile=cfg.coord_norm_profile,
        n_input_frames=6,
        expert_name="middle",
        interval_idx=1,
    )
    assert torch.isfinite(loss) and float(loss.detach()) > 0.0
    assert info["expert"] == "middle"

    params = [p for m in experts.values() for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)
    trainer = StageATrainer(experts, opt, n_input_frames=6, grad_accum=1)
    res = trainer.train([batch], max_steps=2)
    assert res["final_step"] == 2
    assert len(res["history"]) == 2


def test_stage_b_7nfe_grad_ckpt_2step_fair_crps_and_heavy_echo_weighting():
    # Production-like interval counts (16, 32, 80) -> alignment=16, 7 NFE = 1 + 1 + 5
    raw_experts = build_synthetic_flash_experts(
        height=32, width=32, interval_counts=(16, 32, 80)
    )
    cfg = load_config(REPO_ROOT / "configs" / "kr_3km.yaml")
    experts = unwrap_flash_experts(raw_experts, cfg.lora, block_checkpointing=True)

    plan = build_stage_b_chain_plan(experts)
    assert len(plan) == 7
    assert [p[0] for p in plan] == ["high", "middle", "low", "low", "low", "low", "low"]
    assert plan[0] == ("high", 0, 16)
    assert plan[1] == ("middle", 0, 32)
    assert plan[2:] == [
        ("low", 0, 16),
        ("low", 16, 32),
        ("low", 32, 48),
        ("low", 48, 64),
        ("low", 64, 80),
    ]

    # Heavy echo weights prioritize 40 dBZ > 30 dBZ > 20 dBZ > <20 dBZ
    refc_dbz = torch.tensor([[[5.0, 22.0, 35.0, 45.0]]])
    hw = compute_heavy_echo_weights(refc_dbz)
    assert hw[0, 0, 0, 0] < hw[0, 0, 0, 1] < hw[0, 0, 0, 2] < hw[0, 0, 0, 3]

    # Fair-CRPS properties: identical ensemble members -> MAE, diverse members reduce spread penalty
    tgt = torch.zeros(1, 3, 4, 4)
    m1 = torch.ones(1, 3, 4, 4)
    m2 = -torch.ones(1, 3, 4, 4)
    crps_identical = almost_fair_crps_loss([m1, m1], tgt, fairness_alpha=1.0)
    assert torch.isclose(crps_identical, torch.tensor(1.0))
    crps_diverse = almost_fair_crps_loss([m1, m2], tgt, fairness_alpha=1.0)
    # (1 + 1)/2 - 0.5 * 2 = 0.0 for symmetric +-1 around 0 under Fair-CRPS!
    assert torch.isclose(crps_diverse, torch.tensor(0.0))

    # Full 7-NFE grad-ckpt + 2-step autoregressive Stage B step + backward into all 3 experts
    batch = _make_sample_batch(batch_size=1, n_frames=8, height=32, width=32)
    loss, info = stage_b_unrolled_step(
        experts,
        batch,
        coord_norm_profile=cfg.coord_norm_profile,
        n_input_frames=6,
        rollout_steps=2,
        ensemble_size=2,
        gradient_checkpointing=True,
    )
    assert torch.isfinite(loss)
    assert info["nfe"] == 7
    assert info["rollout_steps"] == 2
    assert len(info["step_losses"]) == 2
    loss.backward()

    for name in ("high", "middle", "low"):
        grads = [p.grad for p in experts[name].parameters() if p.requires_grad and p.grad is not None]
        assert len(grads) > 0, f"No gradients reached expert {name}"
        assert any(float(g.abs().sum()) > 0 for g in grads)


def test_atomic_checkpointer_500_step_and_resume(tmp_path: Path):
    raw_experts = build_synthetic_flash_experts(height=32, width=32)
    cfg = load_config(REPO_ROOT / "configs" / "kr_3km.yaml")
    experts = unwrap_flash_experts(raw_experts, cfg.lora)
    params = [p for m in experts.values() for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)

    ckpt_dir = tmp_path / "ckpts"
    ckpter = AtomicCheckpointer(ckpt_dir, every_steps=500, keep_top_k=2)
    assert not ckpter.should_save(499)
    assert ckpter.should_save(500)
    assert ckpter.should_save(1000)

    # Mutate a trainable LoRA parameter and step optimizer
    with torch.no_grad():
        for p in params:
            p.add_(0.123)
    saved_val = params[0].detach().clone()

    step_path = ckpter.save(step=500, epoch=2, experts=experts, optimizer=opt, metrics={"loss": 0.42}, is_best=True)
    assert step_path.is_file()
    assert (ckpt_dir / "latest.pt").is_file()
    assert (ckpt_dir / "latest_meta.json").is_file()
    assert list(ckpt_dir.glob("*.tmp.*")) == []

    # Save 3 best snapshots and verify keep_top_k=2 pruning
    ckpter.save(step=600, epoch=2, experts=experts, optimizer=opt, metrics={"loss": 0.30}, is_best=True)
    ckpter.save(step=700, epoch=3, experts=experts, optimizer=opt, metrics={"loss": 0.20}, is_best=True)
    best_files = sorted(ckpt_dir.glob("best_val_step_*.pt"))
    assert [p.name for p in best_files] == ["best_val_step_0000600.pt", "best_val_step_0000700.pt"]

    # Zero parameters, then resume from step 500
    with torch.no_grad():
        for p in params:
            p.zero_()
    resumed = ckpter.resume(experts, opt, path=step_path)
    assert resumed is not None
    assert resumed.step == 500
    assert resumed.epoch == 2
    torch.testing.assert_close(params[0], saved_val)


def test_repack_mdlus_v1_and_registry_json(tmp_path: Path):
    src_pkg = tmp_path / "src_pkg"
    out_pkg = tmp_path / "out_pkg"
    raw_experts = build_synthetic_flash_experts(height=32, width=32)

    # Create synthetic flash-mdlus-v1 source package matching registry.json schema
    ckpt_entries = []
    for idx, region in enumerate(("low", "middle", "high")):
        rel = f"checkpoints/mrms/3km_10min_flash/expert_{idx}.mdlus"
        mdlus_path = src_pkg / rel
        mdlus_path.parent.mkdir(parents=True, exist_ok=True)
        sd_buf = io.BytesIO()
        torch.save(raw_experts[region].state_dict(), sd_buf)
        args_json = json.dumps({"__name__": "SyntheticFlashModel", "__args__": {"region": region}}).encode("utf-8")
        meta_json = json.dumps({"physicsnemo_version": "2.2.2", "mdlus_file_version": "1.0"}).encode("utf-8")
        with zipfile.ZipFile(mdlus_path, "w", zipfile.ZIP_STORED) as zf:
            zf.writestr("model.pt", sd_buf.getvalue())
            zf.writestr("args.json", args_json)
            zf.writestr("metadata.json", meta_json)
        ckpt_entries.append(
            {
                "name": region,
                "path": rel,
                "deployment_format": "flash-mdlus-v1",
                "deployment_size_bytes": mdlus_path.stat().st_size,
                "deployment_sha256": compute_file_sha256(mdlus_path),
            }
        )

    src_registry = {
        "mrms": {
            "models": {
                "3km_10min_flash": {
                    "flash": True,
                    "checkpoints": ckpt_entries,
                }
            }
        }
    }
    (src_pkg / "registry.json").write_text(json.dumps(src_registry, indent=2), encoding="utf-8")
    (src_pkg / "config.json").write_text('{"kr": true}', encoding="utf-8")

    # Wrap with LoRA, modify LoRA weights, and repack
    expected_keys = {region: set(mod.state_dict().keys()) for region, mod in raw_experts.items()}
    cfg = load_config(REPO_ROOT / "configs" / "kr_3km.yaml")
    unwrapped = unwrap_flash_experts(raw_experts, cfg.lora)
    with torch.no_grad():
        for mod in unwrapped["low"].modules():
            if isinstance(mod, LoRALinear):
                mod.lora_B.fill_(0.05)

    res = repack_experts_to_package(unwrapped, src_pkg, out_pkg, kind="mrms", model_name="3km_10min_flash")
    out_reg = json.loads((out_pkg / "registry.json").read_text(encoding="utf-8"))
    assert (out_pkg / "config.json").is_file()

    for spec in out_reg["mrms"]["models"]["3km_10min_flash"]["checkpoints"]:
        p = out_pkg / spec["path"]
        assert p.is_file()
        assert spec["deployment_format"] == "flash-mdlus-v1"
        assert spec["deployment_size_bytes"] == p.stat().st_size
        assert spec["deployment_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
        with zipfile.ZipFile(p, "r") as zf:
            assert set(zf.namelist()) == {"model.pt", "args.json", "metadata.json"}
            repacked_sd = torch.load(io.BytesIO(zf.read("model.pt")), map_location="cpu", weights_only=False)
            assert not any("lora_A" in k or "lora_B" in k for k in repacked_sd)
            assert set(repacked_sd.keys()) == expected_keys[spec["name"]]


@pytest.mark.parametrize(
    "nb_name",
    ["colab_phase0_check.ipynb", "colab_train_launcher.ipynb"],
)
def test_colab_notebooks_thin_under_20_lines(nb_name: str):
    nb_path = REPO_ROOT / "notebooks" / nb_name
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 1
    total_code_lines = sum(len("".join(c["source"]).splitlines()) for c in code_cells)
    assert 1 <= total_code_lines <= 20, f"{nb_name} has {total_code_lines} code lines (limit 20)"


def test_scripts_cli_help_and_synthetic_dry_run(tmp_path: Path):
    for script in (
        "scripts/train.py",
        "scripts/repack_mdlus.py",
        "scripts/build_invariants.py",
        "scripts/check_backfill_status.py",
        "scripts/run_tier_s_daemon.py",
        "scripts/colab_setup.py",
        "scripts/run_server_a6000.py",
    ):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / script), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    ckpt_dir = tmp_path / "dry_run_ckpts"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "--config",
            str(REPO_ROOT / "configs" / "kr_3km.yaml"),
            "--stage",
            "both",
            "--synthetic",
            "--max-steps",
            "1",
            "--checkpoint-every",
            "1",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["stages"]["a"]["final_step"] == 1
    assert summary["stages"]["b"]["final_step"] == 1
    assert (ckpt_dir / "latest.pt").is_file()

    # Verify server A6000 GPU guard rejects busy GPUs and requires explicit --gpu
    from scripts.run_server_a6000 import verify_gpu_idle

    fake_gpus = [
        {"index": 0, "name": "NVIDIA RTX A6000", "memory_used_mib": 32000, "memory_total_mib": 49140, "utilization_pct": 95},
        {"index": 2, "name": "NVIDIA RTX A6000", "memory_used_mib": 15, "memory_total_mib": 49140, "utilization_pct": 0},
    ]
    with pytest.raises(PermissionError, match="32000 MiB"):
        verify_gpu_idle(0, max_used_mib=1024, gpus=fake_gpus)
    idle_info = verify_gpu_idle(2, max_used_mib=1024, gpus=fake_gpus)
    assert idle_info["index"] == 2


def test_nan_radar_target_is_excluded_from_stage_a_and_b_loss():
    """Gemini H8: a NaN (missing/corrupt) target frame must not be scored as -10 dBZ 'no echo'."""
    from stormscope_kr.train.losses import finite_radar_target_mask

    raw_experts = build_synthetic_flash_experts(height=32, width=32, interval_counts=(16, 32, 80))
    cfg = load_config(REPO_ROOT / "configs" / "kr_3km.yaml")
    experts = unwrap_flash_experts(raw_experts, cfg.lora)

    tgt = torch.zeros(2, 3, 4, 4)
    tgt[0, 0, 1, 1] = float("nan")
    tgt[1, 1] = float("nan")
    m = finite_radar_target_mask(tgt, torch.ones(4, 4, dtype=torch.bool))
    assert m.shape == (2, 1, 4, 4)
    assert not bool(m[0, 0, 1, 1]) and int(m[0].sum()) == 15 and int(m[1].sum()) == 0

    batch = _make_sample_batch(batch_size=1, n_frames=7, height=32, width=32)
    batch["mrms"][:, 6, :2] = float("nan")  # whole target frame missing
    loss, _ = stage_a_flow_matching_step(
        experts, batch, coord_norm_profile=cfg.coord_norm_profile, n_input_frames=6,
        expert_name="middle", interval_idx=1,
    )
    assert float(loss.detach()) == 0.0

    batch = _make_sample_batch(batch_size=1, n_frames=8, height=32, width=32)
    batch["mrms"][:, 6, :2] = float("nan")  # first rollout target missing, second present
    loss, info = stage_b_unrolled_step(
        experts, batch, coord_norm_profile=cfg.coord_norm_profile, n_input_frames=6,
        rollout_steps=2, ensemble_size=2, gradient_checkpointing=True,
    )
    assert info["step_losses"][0] == 0.0 and info["step_losses"][1] > 0.0
    assert torch.isfinite(loss)


def test_stage_b_gradient_crosses_rollout_steps():
    """Gemini I11: the step-2 loss must back-propagate through the step-1 prediction.

    The oldest input frame (index 0) leaves the window before step 2, so it can only influence the
    step-2 loss through the step-1 prediction. Step 1's own loss is masked out via a NaN target.
    """
    raw_experts = build_synthetic_flash_experts(height=32, width=32, interval_counts=(16, 32, 80))
    cfg = load_config(REPO_ROOT / "configs" / "kr_3km.yaml")
    experts = unwrap_flash_experts(raw_experts, cfg.lora)
    batch = _make_sample_batch(batch_size=1, n_frames=8, height=32, width=32)
    mrms = batch["mrms"].clone()
    mrms[:, 6, :2] = float("nan")
    mrms.requires_grad_(True)
    batch["mrms"] = mrms
    loss, info = stage_b_unrolled_step(
        experts, batch, coord_norm_profile=cfg.coord_norm_profile, n_input_frames=6,
        rollout_steps=2, ensemble_size=2, gradient_checkpointing=True,
    )
    assert info["step_losses"][0] == 0.0
    loss.backward()
    g0 = mrms.grad[:, 0, :2]
    assert torch.isfinite(g0).all()
    assert float(g0.abs().sum()) > 0.0
