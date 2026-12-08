"""Unit tests for Argon-reviewed Tier S pre-training fixes (H2, B1-B4, Q1-Q5)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from stormscope_kr.config import load_config
from stormscope_kr.data.shard_builder import _interpolate_isolated_sat_frames
from stormscope_kr.model.flash_unwrapper import unwrap_flash_experts
from stormscope_kr.train.checkpoint import AtomicCheckpointer
from stormscope_kr.train.synthetic_flash import build_synthetic_flash_experts
from stormscope_kr.train.val_eval import build_warmup_cosine_scheduler, evaluate_val_rollout_score

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_q1_isolated_sat_interpolation_rules():
    t0 = datetime(2025, 4, 17, 0, 0, tzinfo=timezone.utc)
    times = [t0 + timedelta(minutes=10 * k) for k in range(8)]
    goes = np.ones((8, 8, 4, 4), dtype=np.float32)
    for k in range(8):
        goes[k] = float(k * 10)
    sat_valid = np.ones((4, 4), dtype=bool)

    # Frame 0 (boundary) missing, frame 2 (isolated interior) missing, frames 5 & 6 (adjacent) missing
    goes[0, 0] = np.nan
    goes[2, :] = np.nan
    goes[5, 1] = np.nan
    goes[6, 1] = np.nan

    subs = ["missing_sat:VI004:202504170000", "missing_sat:IR105:202504170020"]
    n_interp = _interpolate_isolated_sat_frames(goes, sat_valid, times, subs)

    # Only isolated frame 2 across 8 channels must be interpolated
    assert n_interp == 8
    np.testing.assert_allclose(goes[2], 20.0, atol=1e-5)
    assert "interp_sat_1step:IR105:202504170020" in subs
    assert "missing_sat:IR105:202504170020" not in subs
    # Boundary frame 0 and adjacent frames 5 & 6 MUST remain NaN
    assert np.all(np.isnan(goes[0, 0]))
    assert np.all(np.isnan(goes[5, 1]))
    assert np.all(np.isnan(goes[6, 1]))


def test_b4_and_daemon_wol_ready_filter(tmp_path: Path):
    sys.path.insert(0, str(REPO_ROOT))
    from scripts.run_tier_s_daemon import _find_ready_episode_dicts, _requeue_transient_failures

    db = tmp_path / "state.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE tasks (
            task_key TEXT PRIMARY KEY,
            episode_id TEXT,
            product TEXT,
            channel TEXT,
            timestamp_utc TEXT,
            target_relpath TEXT,
            status TEXT,
            key_slot INTEGER,
            attempts INTEGER,
            bytes_written INTEGER,
            cos_zenith REAL,
            last_error TEXT,
            updated_utc TEXT
        )
        """
    )
    rows = [
        # Ep 1: isolated interior WOL gap (235B) -> READY
        ("gk2a:IR105:2025-04-17T00:40:00Z", "ep_wol_ok", "gk2a", "IR105", "2025-04-17T00:40:00Z", "", "failed", 1, 4, 0, 0.5, "Invalid gk2a payload (235 bytes)", ""),
        ("gk2a:SW038:2025-04-17T00:40:00Z", "ep_wol_ok", "gk2a", "SW038", "2025-04-17T00:40:00Z", "", "failed", 1, 4, 0, 0.5, "Invalid gk2a payload (235 bytes)", ""),
        ("cmx:CMX:2025-04-17T00:40:00Z", "ep_wol_ok", "cmx", "CMX", "2025-04-17T00:40:00Z", "", "completed", 1, 1, 100, None, None, ""),
        # Ep 2: boundary k=0 WOL gap -> NOT READY
        ("gk2a:IR105:2022-09-10T06:00:00Z", "ep_boundary", "gk2a", "IR105", "2022-09-10T06:00:00Z", "", "failed", 1, 4, 0, 0.5, "Invalid gk2a payload (235 bytes)", ""),
        # Ep 3: transient HTTP 504 -> NOT READY, and MUST be requeued by B4
        ("gk2a:IR105:2025-05-05T10:10:00Z", "ep_504", "gk2a", "IR105", "2025-05-05T10:10:00Z", "", "failed", 1, 4, 0, 0.5, "HTTP 504", ""),
        # Ep 4: invalid CMX payload -> NEVER READY, NEVER requeued
        ("cmx:CMX:2022-03-05T11:20:00Z", "ep_cmx_fail", "cmx", "CMX", "2022-03-05T11:20:00Z", "", "failed", 1, 4, 0, None, "Invalid cmx payload (55 bytes)", ""),
    ]
    conn.executemany("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()

    manifest = {
        "episodes": [
            {
                "episode_id": "ep_wol_ok",
                "start_utc": "2025-04-16T21:00:00Z",
                "end_utc": "2025-04-17T01:00:00Z",
                "missing_inventory": {
                    "cmx": ["2025-04-17T00:40:00Z"],
                    "gk2a": [
                        {"channel": "IR105", "timestamp_utc": "2025-04-17T00:40:00Z"},
                        {"channel": "SW038", "timestamp_utc": "2025-04-17T00:40:00Z"},
                    ],
                    "lightning": [],
                },
            },
            {
                "episode_id": "ep_boundary",
                "start_utc": "2022-09-10T06:00:00Z",
                "end_utc": "2022-09-10T10:00:00Z",
                "missing_inventory": {
                    "cmx": [],
                    "gk2a": [{"channel": "IR105", "timestamp_utc": "2022-09-10T06:00:00Z"}],
                    "lightning": [],
                },
            },
            {
                "episode_id": "ep_504",
                "start_utc": "2025-05-05T08:00:00Z",
                "end_utc": "2025-05-05T12:00:00Z",
                "missing_inventory": {
                    "cmx": [],
                    "gk2a": [{"channel": "IR105", "timestamp_utc": "2025-05-05T10:10:00Z"}],
                    "lightning": [],
                },
            },
            {
                "episode_id": "ep_cmx_fail",
                "start_utc": "2022-03-05T09:00:00Z",
                "end_utc": "2022-03-05T13:00:00Z",
                "missing_inventory": {
                    "cmx": ["2022-03-05T11:20:00Z"],
                    "gk2a": [],
                    "lightning": [],
                },
            },
        ]
    }

    ready = _find_ready_episode_dicts(manifest, db, allow_isolated_gk2a_wol_gap=True)
    assert [e["episode_id"] for e in ready] == ["ep_wol_ok"]

    requeued = _requeue_transient_failures(db, max_attempts=10)
    assert requeued == 1  # ONLY ep_504 (HTTP 504), never Invalid payloads


def test_b1_stage_both_with_resume_runs_stage_b(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpts_b1"
    # Stage A runs 3 steps, then Stage B runs 2 steps with --resume enabled!
    proc_a = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "--config",
            str(REPO_ROOT / "configs" / "kr_3km.yaml"),
            "--stage",
            "a",
            "--synthetic",
            "--max-steps",
            "3",
            "--checkpoint-every",
            "3",
            "--resume",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_a.returncode == 0, proc_a.stderr
    sum_a = json.loads(proc_a.stdout)
    assert sum_a["stages"]["a"]["final_step"] == 3
    assert (ckpt_dir / "stage_a" / "latest.pt").is_file()

    # Now Stage B with --resume MUST NOT skip (previously loaded stage A step=3 >= max_steps=2!)
    proc_b = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "--config",
            str(REPO_ROOT / "configs" / "kr_3km.yaml"),
            "--stage",
            "b",
            "--synthetic",
            "--max-steps",
            "2",
            "--checkpoint-every",
            "2",
            "--resume",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_b.returncode == 0, proc_b.stderr
    sum_b = json.loads(proc_b.stdout)
    assert sum_b["stages"]["b"]["final_step"] == 2
    assert (ckpt_dir / "stage_b" / "latest.pt").is_file()
    assert (ckpt_dir / "latest.pt").is_file()


def test_q2_q3_q4_config_scheduler_rollout_eval_and_infer_cli(tmp_path: Path):
    cfg = load_config(REPO_ROOT / "configs" / "kr_3km.yaml")
    assert cfg.lora.unfreeze_input_proj is False
    assert cfg.stage_a.max_steps == 10000
    assert cfg.stage_a.expert_probs == {"high": 0.20, "middle": 0.30, "low": 0.50}
    assert cfg.stage_b.max_steps == 2500
    assert cfg.stage_b.heavy_echo_weights == (1.0, 1.5, 2.5, 4.0)
    assert cfg.stage_b.block_checkpointing is False
    assert len(cfg.stage_b.rollout_curriculum) == 2

    # Warmup + cosine scheduler sanity
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-4)
    sched = build_warmup_cosine_scheduler(opt, total_steps=100, warmup_steps=10, base_lr=1e-4, min_lr=1e-5)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[9]
    assert abs(lrs[9] - 1e-4) < 1e-7
    assert abs(lrs[-1] - 1e-5) < 2e-6

    # Q4 lightweight rollout scorer on synthetic experts
    raw = build_synthetic_flash_experts(height=16, width=16)
    experts = unwrap_flash_experts(raw, cfg.lora, block_checkpointing=False)
    sample = {
        "category": "convective",
        "goes": torch.randn((6, 8, 16, 16)),
        "goes_target": torch.randn((4, 8, 16, 16)),
        "mrms_input": torch.full((6, 3, 16, 16), 25.0),
        "mrms_target": torch.full((4, 3, 16, 16), 25.0),
        "lat": torch.linspace(33.0, 39.0, 16).unsqueeze(1).expand(16, 16),
        "lon": torch.linspace(124.0, 131.0, 16).unsqueeze(0).expand(16, 16),
        "times_utc": [f"2025-06-15T06:{10 * k:02d}:00Z" if k < 6 else f"2025-06-15T07:{10 * (k - 6):02d}:00Z" for k in range(10)],
        "invariants": torch.rand((2, 16, 16)),
        "radar_valid": torch.ones((16, 16), dtype=torch.bool),
        "sat_valid": torch.ones((16, 16), dtype=torch.bool),
    }
    res = evaluate_val_rollout_score(experts, [sample], n_steps=4, device="cpu", precision="fp32")
    assert np.isfinite(res["rollout_score"])
    assert res["n_cases"] == 1.0

    # Checkpoint best_path & load_experts_only
    ckpt = AtomicCheckpointer(tmp_path / "ckpt_best", every_steps=1)
    ckpt.save(step=1, epoch=0, experts=experts, is_best=True, metrics={"val_loss": 0.5})
    assert ckpt.best_path().name == "best_val.pt"
    loaded = ckpt.load_experts_only(experts)
    assert loaded.step == 1

    # B3 infer_eval_npz.py CLI help & scheduled sequential pipeline dry-run
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "infer_eval_npz.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    proc_pipe = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_tier_s_pipeline.py"),
            "--gpu",
            "0",
            "--start-at-kst",
            "2026-11-21T10:00:00+09:00",
            "--train-cutoff-kst",
            "2026-11-23T04:30:00+09:00",
            "--hard-deadline-kst",
            "2026-11-23T06:50:00+09:00",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_pipe.returncode == 0, proc_pipe.stderr
    pipe_cfg = json.loads(proc_pipe.stdout)
    assert pipe_cfg["gpu"] == 0
    assert pipe_cfg["start_at_kst"].startswith("2026-11-21T10:00:00")

    # GPU 1 Option-1 configs & pipeline dry-run
    cfg_ab = load_config(REPO_ROOT / "configs" / "kr_3km_unfreeze_proj.yaml")
    assert cfg_ab.lora.unfreeze_input_proj is True
    cfg_2km = load_config(REPO_ROOT / "configs" / "kr_2km_compact_pilot.yaml")
    assert cfg_2km.grid.expected_shape == (368, 384)
    assert cfg_2km.stage_a.max_steps == 6000
    proc_g1 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_gpu1_pipeline.py"),
            "--gpu",
            "1",
            "--start-at-kst",
            "2026-11-21T09:05:00+09:00",
            "--part1-train-cutoff-kst",
            "2026-11-22T04:30:00+09:00",
            "--part1-eval-deadline-kst",
            "2026-11-22T06:00:00+09:00",
            "--part2-train-cutoff-kst",
            "2026-11-22T22:00:00+09:00",
            "--hard-deadline-kst",
            "2026-11-22T23:50:00+09:00",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_g1.returncode == 0, proc_g1.stderr
    assert json.loads(proc_g1.stdout)["gpu"] == 1
