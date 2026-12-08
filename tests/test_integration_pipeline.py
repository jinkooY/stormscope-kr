"""End-to-end cross-module integration tests across data-collect, data-shard, model-train, and eval-gate."""

from __future__ import annotations

import gzip
import json
import math
import struct
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from stormscope_kr.config import load_config
from stormscope_kr.contracts import (
    CMX_HEADER_BYTES,
    RADAR_RAW_NO_ECHO_MAX,
    RADAR_REF_NX,
    RADAR_REF_NY,
)
from stormscope_kr.data.dataset import StormScopeShardDataset
from stormscope_kr.data.nas_scanner import ScanConfig, build_manifest, write_manifest_json
from stormscope_kr.data.readers import KO_N, KST
from stormscope_kr.data.shard_builder import (
    EpisodeRawSpec,
    build_dual_resolution_shards,
    read_episode_dual_resolution,
    resolve_dual_grids,
)
from stormscope_kr.eval.gates import GateEvaluationReport, evaluate_all_gates
from stormscope_kr.eval.vram_budget import RuntimeBudgetTelemetry
from stormscope_kr.model.coord_norm import build_mrms_condition, denormalize_mrms_state
from stormscope_kr.model.flash_unwrapper import unwrap_flash_experts
from stormscope_kr.train.stage_a import StageATrainer, stage_a_flow_matching_step
from stormscope_kr.train.stage_b import (
    StageBTrainer,
    build_stage_b_chain_plan,
    stage_b_unrolled_step,
    unroll_flash_chain_trainable,
)
from stormscope_kr.train.synthetic_flash import build_synthetic_flash_experts

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"


def _write_hsr_bin(path: Path, raw_i16: np.ndarray) -> Path:
    ny, nx = raw_i16.shape
    header = struct.pack("<2h", nx, ny)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + np.asarray(raw_i16, dtype="<i2").tobytes())
    return path


def _write_cmx_bin_gz(path: Path, raw_i16: np.ndarray) -> Path:
    header = b"\x00" * CMX_HEADER_BYTES
    payload = header + np.asarray(raw_i16, dtype="<i2").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(payload, compresslevel=1))
    return path


def _write_gk2a_nc(path: Path, dn_arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(str(path), mode="w") as ds:
        ny, nx = dn_arr.shape
        ds.createDimension("dim_y", ny)
        ds.createDimension("dim_x", nx)
        var = ds.createVariable("image_pixel_values", "u2", ("dim_y", "dim_x"), fill_value=65535)
        var[:] = dn_arr
    return path


def _build_nas_episode_fixture(
    nas_root: Path,
    lgt_dir: Path,
    start_utc: datetime,
    *,
    n_frames: int = 24,
    convective: bool = True,
) -> list[datetime]:
    hsr_root = nas_root / "radar_bin"
    cmx_root = nas_root / "radar_vert" / "cmx"
    sat_root = nas_root / "sat_nc"
    lgt_dir.mkdir(parents=True, exist_ok=True)

    raw_hsr = np.full((RADAR_REF_NY, RADAR_REF_NX), RADAR_RAW_NO_ECHO_MAX, dtype=np.int16)
    raw_cmx = np.full((RADAR_REF_NY, RADAR_REF_NX), RADAR_RAW_NO_ECHO_MAX, dtype=np.int16)
    if convective:
        raw_hsr[1580:1760, 1040:1220] = 3200  # 32.0 dBZ
        raw_hsr[1640:1700, 1090:1150] = 4600  # 46.0 dBZ convective core
        raw_cmx[1580:1760, 1040:1220] = 3400  # 34.0 dBZ
        raw_cmx[1640:1700, 1090:1150] = 4800  # 48.0 dBZ

    dn_ir = np.full((KO_N, KO_N), 1500, dtype=np.uint16)
    dn_vi4 = np.full((KO_N, KO_N), 220, dtype=np.uint16)
    dn_vi6 = np.full((KO_N, KO_N), 310, dtype=np.uint16)
    dn_vi8 = np.full((KO_N, KO_N), 260, dtype=np.uint16)

    times: list[datetime] = []
    lgt_events: list[dict[str, Any]] = []
    for k in range(n_frames):
        ts_utc = start_utc + timedelta(minutes=10 * k)
        times.append(ts_utc)
        ts_kst = ts_utc.astimezone(KST)
        kstem = ts_kst.strftime("%Y%m%d%H%M")
        ustem = ts_utc.strftime("%Y%m%d%H%M")

        _write_hsr_bin(hsr_root / f"{ts_kst:%Y}" / f"{ts_kst:%m}" / f"RDR_HSR_MSK_{kstem}.bin", raw_hsr)
        _write_cmx_bin_gz(cmx_root / f"{ts_kst:%Y}" / f"{ts_kst:%m}" / f"RDR_CMX_{kstem}.bin.gz", raw_cmx)

        for ch in ("SW038", "WV063", "WV069", "WV073", "IR105"):
            _write_gk2a_nc(sat_root / ch / f"{ts_utc:%Y}" / f"{ts_utc:%m}" / f"GK2A_{ch}_KO_{ustem}.nc", dn_ir)
        _write_gk2a_nc(sat_root / "VI004" / f"{ts_utc:%Y}" / f"{ts_utc:%m}" / f"GK2A_VI004_KO_{ustem}.nc", dn_vi4)
        _write_gk2a_nc(sat_root / "VI006" / f"{ts_utc:%Y}" / f"{ts_utc:%m}" / f"GK2A_VI006_KO_{ustem}.nc", dn_vi6)
        _write_gk2a_nc(sat_root / "VI008" / f"{ts_utc:%Y}" / f"{ts_utc:%m}" / f"GK2A_VI008_KO_{ustem}.nc", dn_vi8)

        if convective:
            ev_kst = (ts_utc - timedelta(minutes=2)).astimezone(KST).strftime("%Y%m%d%H%M%S")
            lgt_events.append({"tm": ev_kst, "lat": 36.2, "lon": 127.6})

    lgt_file = lgt_dir / f"{times[0].astimezone(KST).strftime('%Y%m%d%H%M')}.json"
    lgt_file.write_text(json.dumps({"events": lgt_events}), encoding="utf-8")
    return times


def test_nas_scanner_to_dual_shards_to_stage_a_and_b_dataloader(tmp_path: Path):
    nas_root = tmp_path / "nas"
    lgt_dir = tmp_path / "lightning"
    _build_nas_episode_fixture(
        nas_root,
        lgt_dir,
        datetime(2025, 4, 15, 2, 0, tzinfo=timezone.utc),  # train split, non-winter -> convective
        n_frames=24,
        convective=True,
    )
    _build_nas_episode_fixture(
        nas_root,
        lgt_dir,
        datetime(2025, 6, 20, 3, 0, tzinfo=timezone.utc),  # val split
        n_frames=24,
        convective=True,
    )

    scan_cfg = ScanConfig(
        hsr_root=nas_root / "radar_bin",
        cmx_root=nas_root / "radar_vert" / "cmx",
        sat_root=nas_root / "sat_nc",
        lightning_root=lgt_dir,
        allowed_years=(2025,),
    )
    manifest = build_manifest(scan_cfg, target_count=10, seed=7)
    manifest_path = write_manifest_json(manifest, tmp_path / "scan_manifest.json")
    loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(loaded_manifest["episodes"]) == 2

    # Feed nas_scanner manifest records directly into EpisodeRawSpec.from_dict
    specs = [
        EpisodeRawSpec.from_dict(
            ep,
            hsr_dir=nas_root / "radar_bin",
            cmx_dir=nas_root / "radar_vert" / "cmx",
            sat_roots=(nas_root / "sat_nc",),
            lightning_paths=[lgt_dir],
        )
        for ep in loaded_manifest["episodes"]
    ]
    assert all(s.category == "convective" for s in specs)
    assert all(len(s.times_utc) == 24 for s in specs)

    grid_3km, grid_2km, name_3km, name_2km = resolve_dual_grids("compact", CONFIGS_DIR)
    ep3, ep2, rc = read_episode_dual_resolution(
        specs[0],
        grid_3km,
        grid_2km,
        grid_3km_name=name_3km,
        grid_2km_name=name_2km,
    )
    assert ep3.shape == (300, 316)
    assert ep2.shape == (368, 384)
    assert rc["hsr_files"] == 24 and rc["cmx_files"] == 24

    shards_root = tmp_path / "shards"
    build_dual_resolution_shards(
        specs,
        shards_root,
        two_km_mode="compact",
        episodes_per_shard=2,
        land_mask_3km=np.ones((300, 316), dtype=bool),
        land_mask_2km=np.ones((368, 384), dtype=bool),
    )

    ds_train = StormScopeShardDataset(
        shards_root / "3km",
        split="train",
        n_input_frames=6,
        n_target_frames=12,
        stride_frames=1,
    )
    # 24 frames with 6+12=18 window -> 7 windows
    assert len(ds_train) == 7
    loader = DataLoader(ds_train, batch_size=2, shuffle=False, drop_last=True)

    cfg = load_config(CONFIGS_DIR / "kr_3km.yaml")
    raw_experts = build_synthetic_flash_experts(
        height=300,
        width=316,
        embed_dim=16,
        depth=1,
        num_heads=2,
        interval_counts=(16, 32, 80),
    )
    experts = unwrap_flash_experts(raw_experts, cfg.lora, block_checkpointing=True)
    trainable_params = [p for m in experts.values() for p in m.parameters() if p.requires_grad]

    # Stage A 1-step training directly on DataLoader(StormScopeShardDataset)
    opt_a = torch.optim.AdamW(trainable_params, lr=1e-3)
    trainer_a = StageATrainer(experts, opt_a, coord_norm_profile=cfg.coord_norm_profile, n_input_frames=6)
    res_a = trainer_a.train(loader, max_steps=1)
    assert res_a["final_step"] == 1
    assert math.isfinite(res_a["last_loss"]) and res_a["last_loss"] > 0.0

    # Verify Stage A non-zero gradients and radar_valid / sat_valid mask sensitivity
    sample_batch = next(iter(loader))
    opt_a.zero_grad(set_to_none=True)
    loss_a, _ = stage_a_flow_matching_step(
        experts,
        sample_batch,
        coord_norm_profile=cfg.coord_norm_profile,
        n_input_frames=6,
        expert_name="low",
        interval_idx=0,
        generator=torch.Generator().manual_seed(42),
    )
    loss_a.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in trainable_params)

    # Confirm radar_valid mask actually modulates Stage A loss
    masked_batch = dict(sample_batch)
    rv = sample_batch["radar_valid"].clone()
    rv[:, :150, :] = False
    masked_batch["radar_valid"] = rv
    loss_a_masked, _ = stage_a_flow_matching_step(
        experts,
        masked_batch,
        coord_norm_profile=cfg.coord_norm_profile,
        n_input_frames=6,
        expert_name="low",
        interval_idx=0,
        generator=torch.Generator().manual_seed(42),
    )
    assert not torch.isclose(loss_a.detach(), loss_a_masked.detach())

    # Stage B 1-step 7-NFE training directly on DataLoader(StormScopeShardDataset)
    opt_b = torch.optim.AdamW(trainable_params, lr=1e-3)
    trainer_b = StageBTrainer(
        experts,
        opt_b,
        coord_norm_profile=cfg.coord_norm_profile,
        n_input_frames=6,
        rollout_steps=2,
        ensemble_size=2,
        gradient_checkpointing=True,
    )
    res_b = trainer_b.train(loader, max_steps=1)
    assert res_b["final_step"] == 1
    assert res_b["history"][0]["nfe"] == 7
    assert math.isfinite(res_b["last_loss"])

    # Verify gradients reach all 3 experts (high, middle, low) on Stage B shard batch
    opt_b.zero_grad(set_to_none=True)
    loss_b, _ = stage_b_unrolled_step(
        experts,
        sample_batch,
        coord_norm_profile=cfg.coord_norm_profile,
        n_input_frames=6,
        rollout_steps=2,
        ensemble_size=2,
        gradient_checkpointing=True,
        generator=torch.Generator().manual_seed(11),
    )
    loss_b.backward()
    for name in ("high", "middle", "low"):
        grads = [p.grad for p in experts[name].parameters() if p.requires_grad and p.grad is not None]
        assert grads and any(float(g.abs().sum()) > 0 for g in grads), f"No grad for {name}"


def test_train_cli_against_tar_zst_shards_stage_a_and_b(tmp_path: Path):
    nas_root = tmp_path / "nas"
    lgt_dir = tmp_path / "lightning"
    _build_nas_episode_fixture(
        nas_root,
        lgt_dir,
        datetime(2025, 4, 16, 2, 0, tzinfo=timezone.utc),  # train
        n_frames=24,
        convective=True,
    )
    scan_cfg = ScanConfig(
        hsr_root=nas_root / "radar_bin",
        cmx_root=nas_root / "radar_vert" / "cmx",
        sat_root=nas_root / "sat_nc",
        lightning_root=lgt_dir,
        allowed_years=(2025,),
    )
    manifest = build_manifest(scan_cfg, target_count=1, seed=1)
    specs = [
        EpisodeRawSpec.from_dict(
            ep,
            hsr_dir=nas_root / "radar_bin",
            cmx_dir=nas_root / "radar_vert" / "cmx",
            sat_roots=(nas_root / "sat_nc",),
            lightning_dir=lgt_dir,
        )
        for ep in manifest["episodes"]
    ]
    shards_root = tmp_path / "shards"
    build_dual_resolution_shards(
        specs,
        shards_root,
        two_km_mode="compact",
        land_mask_3km=np.ones((300, 316), dtype=bool),
        land_mask_2km=np.ones((368, 384), dtype=bool),
    )

    ckpt_dir = tmp_path / "cli_ckpts"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "--config",
            str(CONFIGS_DIR / "kr_3km.yaml"),
            "--stage",
            "both",
            "--shards-dir",
            str(shards_root / "3km"),
            "--split",
            "train",
            "--synthetic",
            "--batch-size",
            "1",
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
    assert math.isfinite(summary["stages"]["a"]["last_loss"])
    assert math.isfinite(summary["stages"]["b"]["last_loss"])
    assert (ckpt_dir / "latest.pt").is_file()


def test_batch_adapters_static_dims_masks_and_goes_target_advancement():
    h, w, b = 32, 32, 2
    t_in, t_out = 6, 4
    lat_2d = np.linspace(33.0, 39.0, h, dtype=np.float32)[:, None].repeat(w, axis=1)
    lon_2d = np.linspace(124.0, 131.0, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    topo_2d = torch.rand((h, w), dtype=torch.float32)
    prox_2d = torch.rand((h, w), dtype=torch.float32)

    goes_in = torch.randn((b, t_in, 8, h, w), dtype=torch.float32)
    goes_tgt = torch.randn((b, t_out, 8, h, w), dtype=torch.float32)
    mrms_all = torch.rand((b, t_in + t_out, 3, h, w), dtype=torch.float32) * 35.0 - 10.0

    # 1. Exact parity in build_mrms_condition between 2D [H, W] and collated 3D [B, H, W] / 4D [B, 1, H, W]
    t0_list = ["2025-07-17T06:00:00Z", "2025-07-17T07:00:00Z"]
    rv_3d = torch.ones((b, h, w), dtype=torch.bool)
    rv_3d[1, :10, :] = False
    sv_3d = torch.ones((b, h, w), dtype=torch.bool)
    sv_3d[0, :, :8] = False

    cond_2d = build_mrms_condition(
        goes_in,
        mrms_all[:, :t_in],
        torch.from_numpy(lat_2d),
        torch.from_numpy(lon_2d),
        t0_list,
        prox_2d,
        topo_2d,
        valid_mask=rv_3d,
        conditioning_valid_mask=sv_3d,
    )
    cond_3d = build_mrms_condition(
        goes_in,
        mrms_all[:, :t_in],
        torch.from_numpy(lat_2d).unsqueeze(0).expand(b, -1, -1),
        torch.from_numpy(lon_2d).unsqueeze(0).expand(b, -1, -1),
        t0_list,
        prox_2d.unsqueeze(0).expand(b, -1, -1),
        topo_2d.unsqueeze(0).expand(b, -1, -1),
        valid_mask=rv_3d,
        conditioning_valid_mask=sv_3d,
    )
    cond_4d = build_mrms_condition(
        goes_in,
        mrms_all[:, :t_in],
        torch.from_numpy(lat_2d).view(1, 1, h, w).expand(b, 1, -1, -1),
        torch.from_numpy(lon_2d).view(1, 1, h, w).expand(b, 1, -1, -1),
        t0_list,
        prox_2d.view(1, 1, h, w).expand(b, 1, -1, -1),
        topo_2d.view(1, 1, h, w).expand(b, 1, -1, -1),
        valid_mask=rv_3d.unsqueeze(1),
        conditioning_valid_mask=sv_3d.unsqueeze(1),
    )
    torch.testing.assert_close(cond_2d, cond_3d)
    torch.testing.assert_close(cond_2d, cond_4d)
    # Verify per-sample sat_valid masking zeroes channel block for sample 0 cols < 8 only
    assert torch.all(cond_3d[0, :48, :, :8] == 0.0)
    assert not torch.all(cond_3d[1, :48, :, :8] == 0.0)

    # 2. Verify Stage A accepts (T, B) DataLoader tuples, (B, T) lists, invariants [B, 2, H, W], and 4D/5D mrms_target
    cfg = load_config(CONFIGS_DIR / "kr_3km.yaml")
    experts = unwrap_flash_experts(build_synthetic_flash_experts(height=h, width=w), cfg.lora)
    times_bt = [[f"2025-07-17T0{6 + s}:{(k * 10):02d}:00Z" for k in range(6)] + [f"2025-07-17T0{7 + s}:{(k * 10):02d}:00Z" for k in range(4)] for s in range(b)]
    times_tb = [tuple(times_bt[s][k] for s in range(b)) for k in range(t_in + t_out)]
    invariants_b2 = torch.stack((topo_2d, prox_2d), dim=0).unsqueeze(0).expand(b, -1, -1, -1)

    batch_tb = {
        "goes": goes_in,
        "goes_target": goes_tgt,
        "mrms": mrms_all,
        "mrms_input": mrms_all[:, :t_in],
        "mrms_target": mrms_all[:, t_in:],  # 5D
        "lat": torch.from_numpy(lat_2d).unsqueeze(0).expand(b, -1, -1),
        "lon": torch.from_numpy(lon_2d).unsqueeze(0).expand(b, -1, -1),
        "times_utc": times_tb,
        "invariants": invariants_b2,
        "radar_valid": rv_3d,
        "sat_valid": sv_3d,
    }
    batch_bt = dict(batch_tb, times_utc=times_bt, mrms_target=mrms_all[:, t_in])  # 4D + (B, T)

    loss_tb, _ = stage_a_flow_matching_step(
        experts, batch_tb, n_input_frames=t_in, expert_name="low", interval_idx=0, generator=torch.Generator().manual_seed(9)
    )
    loss_bt, _ = stage_a_flow_matching_step(
        experts, batch_bt, n_input_frames=t_in, expert_name="low", interval_idx=0, generator=torch.Generator().manual_seed(9)
    )
    torch.testing.assert_close(loss_tb, loss_bt)

    # 3. Verify Stage B consumes batch["goes_target"] during +10m -> +20m rollout
    batch_gt_a = dict(batch_tb)
    batch_gt_b = dict(batch_tb)
    batch_gt_b["goes_target"] = goes_tgt + 5.0  # alters frame used at rollout step 1
    loss_sb_a, _ = stage_b_unrolled_step(
        experts, batch_gt_a, n_input_frames=t_in, rollout_steps=2, generator=torch.Generator().manual_seed(3)
    )
    loss_sb_b, _ = stage_b_unrolled_step(
        experts, batch_gt_b, n_input_frames=t_in, rollout_steps=2, generator=torch.Generator().manual_seed(3)
    )
    assert not torch.isclose(loss_sb_a, loss_sb_b)

    # Fallback when goes_target is absent still succeeds cleanly
    batch_no_gt = {k: v for k, v in batch_tb.items() if k != "goes_target"}
    loss_sb_fallback, _ = stage_b_unrolled_step(
        experts, batch_no_gt, n_input_frames=t_in, rollout_steps=2, generator=torch.Generator().manual_seed(3)
    )
    assert torch.isfinite(loss_sb_fallback)


def test_model_rollout_to_eval_gate_compatibility(tmp_path: Path):
    nas_root = tmp_path / "nas"
    lgt_dir = tmp_path / "lightning"
    _build_nas_episode_fixture(
        nas_root,
        lgt_dir,
        datetime(2025, 7, 20, 2, 0, tzinfo=timezone.utc),  # test split precip
        n_frames=24,
        convective=True,
    )
    _build_nas_episode_fixture(
        nas_root,
        lgt_dir,
        datetime(2025, 7, 21, 2, 0, tzinfo=timezone.utc),  # test split dry hard negative
        n_frames=24,
        convective=False,
    )

    scan_cfg = ScanConfig(
        hsr_root=nas_root / "radar_bin",
        cmx_root=nas_root / "radar_vert" / "cmx",
        sat_root=nas_root / "sat_nc",
        lightning_root=lgt_dir,
        allowed_years=(2025,),
    )
    scan_res = build_manifest(scan_cfg, target_count=2, seed=5)
    specs = [
        EpisodeRawSpec.from_dict(
            ep,
            hsr_dir=nas_root / "radar_bin",
            cmx_dir=nas_root / "radar_vert" / "cmx",
            sat_roots=(nas_root / "sat_nc",),
            lightning_dir=lgt_dir,
        )
        for ep in scan_res["episodes"]
    ]
    shards_root = tmp_path / "shards"
    build_dual_resolution_shards(
        specs,
        shards_root,
        two_km_mode="compact",
        land_mask_3km=np.ones((300, 316), dtype=bool),
        land_mask_2km=np.ones((368, 384), dtype=bool),
    )

    ds_test = StormScopeShardDataset(
        shards_root / "3km",
        split="test",
        n_input_frames=6,
        n_target_frames=12,
    )
    # Pick 1 sample from the precipitating episode (index 0) and 1 from the dry Hard Negative episode (index -1)
    from torch.utils.data._utils.collate import default_collate

    batch = default_collate([ds_test[0], ds_test[-1]])

    cfg = load_config(CONFIGS_DIR / "kr_3km.yaml")
    experts = unwrap_flash_experts(
        build_synthetic_flash_experts(height=300, width=316, embed_dim=8, depth=1, num_heads=2),
        cfg.lora,
    )
    for m in experts.values():
        m.eval()
    plan = build_stage_b_chain_plan(experts)

    # Locate the convective storm center on the 300x316 grid so our 64x64 eval patch covers the storm
    b = batch["mrms_input"].shape[0]
    storm_ys, storm_xs = torch.where(batch["mrms_target"][0, 0, 0] >= 30.0)
    assert storm_ys.numel() > 0, "Expected >= 30 dBZ echo in precipitating test episode"
    cy = int(storm_ys.float().mean().item())
    cx = int(storm_xs.float().mean().item())
    y0 = max(0, min(300 - 64, cy - 32))
    x0 = max(0, min(316 - 64, cx - 32))
    h_sl, w_sl = slice(y0, y0 + 64), slice(x0, x0 + 64)
    goes_all = torch.cat((batch["goes"][:, :, :, h_sl, w_sl], batch["goes_target"][:, :, :, h_sl, w_sl]), dim=1)
    mrms_win = batch["mrms_input"][:, :, :, h_sl, w_sl].clone()
    lat_sub = batch["lat"][:, h_sl, w_sl]
    lon_sub = batch["lon"][:, h_sl, w_sl]
    topo_sub = batch["invariants"][:, 0, h_sl, w_sl]
    prox_sub = batch["invariants"][:, 1, h_sl, w_sl]
    rv_sub = batch["radar_valid"][:, h_sl, w_sl]
    sv_sub = batch["sat_valid"][:, h_sl, w_sl]
    t0_list = list(batch["times_utc"][5])

    preds_refc: list[torch.Tensor] = []
    with torch.no_grad():
        for step_idx in range(12):
            cond = build_mrms_condition(
                goes_all[:, step_idx : step_idx + 6],
                mrms_win,
                lat_sub,
                lon_sub,
                t0_list,
                prox_sub,
                topo_sub,
                valid_mask=rv_sub,
                conditioning_valid_mask=sv_sub,
            )
            latents = torch.randn((b, 3, 64, 64), dtype=torch.float32)
            pred_norm = unroll_flash_chain_trainable(
                experts, latents, cond, chain_plan=plan, gradient_checkpointing=False
            )
            pred_phys = denormalize_mrms_state(pred_norm)
            preds_refc.append(pred_phys[:, 0])
            mrms_win = torch.cat((mrms_win[:, 1:], pred_phys.unsqueeze(1)), dim=1)

    pred_rollout = torch.stack(preds_refc, dim=1)  # [B, 12, H, W]
    obs_fut = batch["mrms_target"][:, :, 0, h_sl, w_sl]  # [B, 12, H, W]
    obs_hist = batch["mrms_input"][:, :, 0, h_sl, w_sl]  # [B, 6, H, W]
    assert pred_rollout.shape == (2, 12, 64, 64)
    assert obs_fut.shape == (2, 12, 64, 64)

    telemetry = RuntimeBudgetTelemetry(
        peak_cuda_reserved_gib=2.8,
        peak_cuda_allocated_gib=2.1,
        cycle_time_s=180.0,
        low_vram=True,
        n_steps=12,
        mdlus_load_ok=True,
    )
    report = evaluate_all_gates(
        pred_rollout,
        obs_fut,
        telemetry,
        obs_history=obs_hist,
        valid_mask=rv_sub,
        dx_m=3000.0,
        declared_split="test",
    )
    assert isinstance(report, GateEvaluationReport)
    assert report.verdict in ("GO", "NO-GO")
    assert report.split_check["passed"] is True
    assert "gate_1_core_skill" in report.to_dict()["gates"]
    parsed_json = json.loads(report.to_json())
    assert parsed_json["verdict"] == report.verdict
    assert "StormScope-KR Eval Gate Report" in report.to_markdown()
