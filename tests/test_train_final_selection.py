"""scripts/train.py must package the stage with the best val rollout score, not always Stage B."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_train_module():
    spec = importlib.util.spec_from_file_location("_train_script", REPO_ROOT / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _FakeCkpt:
    def __init__(self, path: Path, exists: bool = True) -> None:
        self._path = path
        if exists:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")

    def best_path(self) -> Path:
        return self._path


def test_stage_a_wins_when_its_rollout_score_is_higher(tmp_path: Path) -> None:
    train = _load_train_module()
    a = _FakeCkpt(tmp_path / "stage_a" / "best_val.pt")
    b = _FakeCkpt(tmp_path / "stage_b" / "best_val.pt")
    stages = {"a": {"best_rollout_score": -0.6996}, "b": {"best_rollout_score": -0.7662}}
    assert train._select_final_checkpoint(stages, {"a": a, "b": b}, fallback=b) is a


def test_stage_b_wins_when_better_or_tied(tmp_path: Path) -> None:
    train = _load_train_module()
    a = _FakeCkpt(tmp_path / "stage_a" / "best_val.pt")
    b = _FakeCkpt(tmp_path / "stage_b" / "best_val.pt")
    assert train._select_final_checkpoint(
        {"a": {"best_rollout_score": 1.5}, "b": {"best_rollout_score": 1.82}}, {"a": a, "b": b}, fallback=b
    ) is b
    assert train._select_final_checkpoint(
        {"a": {"best_rollout_score": 1.0}, "b": {"best_rollout_score": 1.0}}, {"a": a, "b": b}, fallback=b
    ) is b


def test_falls_back_to_last_stage_without_scores_or_files(tmp_path: Path) -> None:
    train = _load_train_module()
    a = _FakeCkpt(tmp_path / "stage_a" / "best_val.pt", exists=False)
    b = _FakeCkpt(tmp_path / "stage_b" / "best_val.pt")
    assert train._select_final_checkpoint(
        {"a": {"best_rollout_score": 9.0}, "b": {"best_rollout_score": None}}, {"a": a, "b": b}, fallback=b
    ) is b
    assert train._select_final_checkpoint({"b": {"best_rollout_score": None}}, {"a": a, "b": b}, fallback=b) is b
