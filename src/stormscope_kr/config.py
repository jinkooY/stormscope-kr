"""Typed YAML configuration loader for StormScope-KR experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from stormscope_kr.contracts import KR_COORD_NORM, US_COORD_NORM
from stormscope_kr.grid import TargetGrid, make_centered_grid, make_target_grid


@dataclass(frozen=True)
class GridSpec:
    mode: str  # "bbox" or "centered"
    dx_m: float
    expected_shape: tuple[int, int]
    lat_min: float | None = None
    lat_max: float | None = None
    lon_min: float | None = None
    lon_max: float | None = None
    center_lat: float | None = None
    center_lon: float | None = None
    height: int | None = None
    width: int | None = None


@dataclass(frozen=True)
class DataSplitSpec:
    episode_hours: int
    cadence_min: int
    n_input_frames: int
    n_target_frames: int
    pilot_episodes: int
    full_episodes: int
    allow_hourly_sat_years: bool = False


@dataclass(frozen=True)
class LoRASpec:
    rank: int
    alpha: int
    dropout: float
    unfreeze_input_proj: bool
    unfreeze_output_heads: bool
    unfreeze_adaln: bool


@dataclass(frozen=True)
class StageSpec:
    name: str
    objective: str
    max_steps: int
    batch_size: int
    grad_accum: int
    lr: float
    nfe: int
    rollout_steps: int
    warmup_steps: int = 0
    min_lr: float | None = None
    weight_decay: float = 0.01
    heavy_echo_weights: tuple[float, float, float, float] = (1.0, 2.0, 4.0, 8.0)
    expert_probs: dict[str, float] | None = None
    eval_every_steps: int = 500
    rollout_eval_every_steps: int = 1000
    early_stop_patience: int = 0
    log_every_steps: int = 50
    block_checkpointing: bool = False
    rollout_curriculum: tuple[dict[str, int], ...] = ()


@dataclass(frozen=True)
class ColabSpec:
    preferred_runtime_stage_a: str
    preferred_runtime_stage_b: str
    precision: str
    checkpoint_every_steps: int
    drive_root: str
    local_stage_dir: str


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    target_branch: str
    coord_norm_profile: str
    coord_norm: dict[str, float]
    warm_start_from: str | None
    grid: GridSpec
    data: DataSplitSpec
    lora: LoRASpec
    stage_a: StageSpec
    stage_b: StageSpec
    colab: ColabSpec


def _parse_grid(raw: dict[str, Any]) -> GridSpec:
    expected = raw["expected_shape"]
    if len(expected) != 2:
        raise ValueError(f"expected_shape must have length 2, got {expected!r}")
    mode = str(raw["mode"])
    if mode not in ("bbox", "centered"):
        raise ValueError(f"Unsupported grid.mode {mode!r}; expected 'bbox' or 'centered'.")
    return GridSpec(
        mode=mode,
        dx_m=float(raw["dx_m"]),
        expected_shape=(int(expected[0]), int(expected[1])),
        lat_min=float(raw["lat_min"]) if raw.get("lat_min") is not None else None,
        lat_max=float(raw["lat_max"]) if raw.get("lat_max") is not None else None,
        lon_min=float(raw["lon_min"]) if raw.get("lon_min") is not None else None,
        lon_max=float(raw["lon_max"]) if raw.get("lon_max") is not None else None,
        center_lat=float(raw["center_lat"]) if raw.get("center_lat") is not None else None,
        center_lon=float(raw["center_lon"]) if raw.get("center_lon") is not None else None,
        height=int(raw["height"]) if raw.get("height") is not None else None,
        width=int(raw["width"]) if raw.get("width") is not None else None,
    )


def _parse_stage(raw: dict[str, Any]) -> StageSpec:
    raw_weights = raw.get("heavy_echo_weights")
    if raw_weights is not None:
        if len(raw_weights) != 4:
            raise ValueError(f"heavy_echo_weights must have 4 values, got {raw_weights!r}")
        weights_tuple = tuple(float(x) for x in raw_weights)
    else:
        weights_tuple = (1.0, 2.0, 4.0, 8.0)

    raw_probs = raw.get("expert_probs")
    expert_probs = {str(k): float(v) for k, v in raw_probs.items()} if isinstance(raw_probs, dict) else None

    raw_curr = raw.get("rollout_curriculum") or []
    curriculum = tuple(
        {str(k): int(v) for k, v in phase.items()}
        for phase in raw_curr
        if isinstance(phase, dict)
    )

    return StageSpec(
        name=str(raw["name"]),
        objective=str(raw["objective"]),
        max_steps=int(raw["max_steps"]),
        batch_size=int(raw["batch_size"]),
        grad_accum=int(raw["grad_accum"]),
        lr=float(raw["lr"]),
        nfe=int(raw["nfe"]),
        rollout_steps=int(raw["rollout_steps"]),
        warmup_steps=int(raw.get("warmup_steps", 0)),
        min_lr=float(raw["min_lr"]) if raw.get("min_lr") is not None else None,
        weight_decay=float(raw.get("weight_decay", 0.01)),
        heavy_echo_weights=weights_tuple,  # type: ignore[arg-type]
        expert_probs=expert_probs,
        eval_every_steps=int(raw.get("eval_every_steps", 500)),
        rollout_eval_every_steps=int(raw.get("rollout_eval_every_steps", 1000)),
        early_stop_patience=int(raw.get("early_stop_patience", 0)),
        log_every_steps=int(raw.get("log_every_steps", 50)),
        block_checkpointing=bool(raw.get("block_checkpointing", False)),
        rollout_curriculum=curriculum,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a UTF-8 YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config at {path} must deserialize to a mapping.")

    profile = str(raw["coord_norm"])
    if profile == "kr_v1":
        coord_norm = dict(KR_COORD_NORM)
    elif profile == "us_shift":
        coord_norm = dict(US_COORD_NORM)
    else:
        raise ValueError(f"Unknown coord_norm profile: {profile!r}")

    data_raw = raw["data"]
    lora_raw = raw["lora"]
    colab_raw = raw["colab"]

    return ExperimentConfig(
        name=str(raw["name"]),
        target_branch=str(raw["target_branch"]),
        coord_norm_profile=profile,
        coord_norm=coord_norm,
        warm_start_from=str(raw["warm_start_from"]) if raw.get("warm_start_from") else None,
        grid=_parse_grid(raw["grid"]),
        data=DataSplitSpec(
            episode_hours=int(data_raw["episode_hours"]),
            cadence_min=int(data_raw["cadence_min"]),
            n_input_frames=int(data_raw["n_input_frames"]),
            n_target_frames=int(data_raw["n_target_frames"]),
            pilot_episodes=int(data_raw["pilot_episodes"]),
            full_episodes=int(data_raw["full_episodes"]),
            allow_hourly_sat_years=bool(data_raw.get("allow_hourly_sat_years", False)),
        ),
        lora=LoRASpec(
            rank=int(lora_raw["rank"]),
            alpha=int(lora_raw["alpha"]),
            dropout=float(lora_raw["dropout"]),
            unfreeze_input_proj=bool(lora_raw["unfreeze_input_proj"]),
            unfreeze_output_heads=bool(lora_raw["unfreeze_output_heads"]),
            unfreeze_adaln=bool(lora_raw["unfreeze_adaln"]),
        ),
        stage_a=_parse_stage(raw["stage_a"]),
        stage_b=_parse_stage(raw["stage_b"]),
        colab=ColabSpec(
            preferred_runtime_stage_a=str(colab_raw["preferred_runtime_stage_a"]),
            preferred_runtime_stage_b=str(colab_raw["preferred_runtime_stage_b"]),
            precision=str(colab_raw["precision"]),
            checkpoint_every_steps=int(colab_raw["checkpoint_every_steps"]),
            drive_root=str(colab_raw["drive_root"]),
            local_stage_dir=str(colab_raw["local_stage_dir"]),
        ),
    )


def build_grid_from_config(cfg: ExperimentConfig) -> TargetGrid:
    """Construct and validate the TargetGrid matching an ExperimentConfig."""
    g = cfg.grid
    if g.mode == "bbox":
        if None in (g.lat_min, g.lat_max, g.lon_min, g.lon_max):
            raise ValueError("bbox grid requires lat_min, lat_max, lon_min, lon_max.")
        grid = make_target_grid(
            lat_min=g.lat_min,  # type: ignore[arg-type]
            lat_max=g.lat_max,  # type: ignore[arg-type]
            lon_min=g.lon_min,  # type: ignore[arg-type]
            lon_max=g.lon_max,  # type: ignore[arg-type]
            dx_m=g.dx_m,
        )
    elif g.mode == "centered":
        if None in (g.center_lat, g.center_lon, g.height, g.width):
            raise ValueError("centered grid requires center_lat, center_lon, height, width.")
        grid = make_centered_grid(
            center_lat=g.center_lat,  # type: ignore[arg-type]
            center_lon=g.center_lon,  # type: ignore[arg-type]
            height=g.height,  # type: ignore[arg-type]
            width=g.width,  # type: ignore[arg-type]
            dx_m=g.dx_m,
        )
    else:
        raise ValueError(f"Unsupported grid mode: {g.mode!r}")

    if grid.shape != g.expected_shape:
        raise ValueError(
            f"Constructed grid shape {grid.shape} != expected_shape {g.expected_shape} for {cfg.name}."
        )
    return grid
