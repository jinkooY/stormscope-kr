"""Atomic 500-step checkpointer with fsync + os.replace and top-K best retention."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn

from stormscope_kr.model.lora import load_trainable_state_dict, trainable_state_dict


@dataclass(frozen=True)
class ResumeState:
    """Metadata restored when resuming from a checkpoint."""

    step: int
    epoch: int
    metrics: dict[str, Any]
    checkpoint_path: Path


def _atomic_torch_save(payload: Mapping[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_json_write(payload: Mapping[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        with tmp_path.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _capture_rng_state() -> dict[str, Any]:
    rng: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    return rng


def _restore_rng_state(rng: Mapping[str, Any] | None) -> None:
    if not rng:
        return
    if "cpu" in rng and isinstance(rng["cpu"], torch.Tensor):
        torch.set_rng_state(rng["cpu"].cpu())
    if "cuda" in rng and torch.cuda.is_available():
        cuda_states = rng["cuda"]
        if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])


class AtomicCheckpointer:
    """Crash-safe atomic checkpointer writing every ``every_steps`` (default 500)."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        every_steps: int = 500,
        keep_top_k: int = 3,
    ) -> None:
        if every_steps <= 0:
            raise ValueError(f"every_steps must be positive, got {every_steps}")
        if keep_top_k < 1:
            raise ValueError(f"keep_top_k must be >= 1, got {keep_top_k}")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.every_steps = int(every_steps)
        self.keep_top_k = int(keep_top_k)

    def should_save(self, step: int) -> bool:
        return step > 0 and (step % self.every_steps == 0)

    def latest_path(self) -> Path:
        return self.checkpoint_dir / "latest.pt"

    def save(
        self,
        *,
        step: int,
        epoch: int,
        experts: Mapping[str, nn.Module],
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        metrics: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
        is_best: bool = False,
    ) -> Path:
        """Atomically save trainable adapter/head states, optimizer, step/epoch, and RNG."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        expert_states = {name: trainable_state_dict(mod) for name, mod in experts.items()}
        payload: dict[str, Any] = {
            "step": int(step),
            "epoch": int(epoch),
            "experts": expert_states,
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "metrics": dict(metrics or {}),
            "extra": dict(extra or {}),
            "rng_state": _capture_rng_state(),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        step_path = self.checkpoint_dir / f"step_{step:07d}.pt"
        _atomic_torch_save(payload, step_path)
        _atomic_torch_save(payload, self.latest_path())

        meta = {
            "step": int(step),
            "epoch": int(epoch),
            "latest_file": step_path.name,
            "metrics": dict(metrics or {}),
            "saved_at_utc": payload["saved_at_utc"],
        }
        _atomic_json_write(meta, self.checkpoint_dir / "latest_meta.json")

        if is_best:
            best_step_path = self.checkpoint_dir / f"best_val_step_{step:07d}.pt"
            _atomic_torch_save(payload, best_step_path)
            _atomic_torch_save(payload, self.checkpoint_dir / "best_val.pt")
            _atomic_json_write(
                {
                    "step": int(step),
                    "epoch": int(epoch),
                    "best_file": best_step_path.name,
                    "metrics": dict(metrics or {}),
                    "saved_at_utc": payload["saved_at_utc"],
                },
                self.checkpoint_dir / "best_meta.json",
            )
            self._prune_best()

        return step_path

    def best_path(self) -> Path:
        """Return canonical best_val.pt, falling back to highest best_val_step_*.pt or latest.pt."""
        canonical = self.checkpoint_dir / "best_val.pt"
        if canonical.is_file():
            return canonical
        best_files = sorted(self.checkpoint_dir.glob("best_val_step_*.pt"))
        if best_files:
            return best_files[-1]
        return self.latest_path()

    def load_experts_only(
        self,
        experts: Mapping[str, nn.Module],
        *,
        path: str | Path | None = None,
        map_location: str | torch.device = "cpu",
        strict: bool = True,
    ) -> ResumeState:
        """Load ONLY trainable expert weights (no optimizer, scheduler, or step state)."""
        ckpt_path = Path(path) if path is not None else self.best_path()
        payload = self.load(ckpt_path, map_location=map_location)
        saved_experts = payload.get("experts", {})
        for name, mod in experts.items():
            if name in saved_experts:
                load_trainable_state_dict(mod, saved_experts[name], strict=strict)
            elif strict:
                raise KeyError(f"Expert '{name}' missing from checkpoint {ckpt_path}")
        return ResumeState(
            step=int(payload["step"]),
            epoch=int(payload.get("epoch", 0)),
            metrics=dict(payload.get("metrics", {})),
            checkpoint_path=ckpt_path,
        )

    def _prune_best(self) -> None:
        best_files = sorted(self.checkpoint_dir.glob("best_val_step_*.pt"))
        excess = len(best_files) - self.keep_top_k
        if excess > 0:
            for old in best_files[:excess]:
                old.unlink(missing_ok=True)

    def load(self, path: str | Path | None = None, *, map_location: str | torch.device = "cpu") -> dict[str, Any]:
        ckpt_path = Path(path) if path is not None else self.latest_path()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        return torch.load(ckpt_path, map_location=map_location, weights_only=False)

    def resume(
        self,
        experts: Mapping[str, nn.Module],
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        *,
        path: str | Path | None = None,
        map_location: str | torch.device = "cpu",
        strict: bool = True,
    ) -> ResumeState | None:
        """Restore experts, optimizer, scheduler, and RNG state from checkpoint if present."""
        ckpt_path = Path(path) if path is not None else self.latest_path()
        if not ckpt_path.is_file():
            return None
        payload = self.load(ckpt_path, map_location=map_location)

        saved_experts = payload.get("experts", {})
        for name, mod in experts.items():
            if name in saved_experts:
                load_trainable_state_dict(mod, saved_experts[name], strict=strict)
            elif strict:
                raise KeyError(f"Expert '{name}' missing from checkpoint {ckpt_path}")

        if optimizer is not None and payload.get("optimizer") is not None:
            optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None and payload.get("scheduler") is not None:
            scheduler.load_state_dict(payload["scheduler"])
        _restore_rng_state(payload.get("rng_state"))

        return ResumeState(
            step=int(payload["step"]),
            epoch=int(payload.get("epoch", 0)),
            metrics=dict(payload.get("metrics", {})),
            checkpoint_path=ckpt_path,
        )
