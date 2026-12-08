"""Winter echo-retention checks: checkpoint score terms and Gates 5/6."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from stormscope_kr.train.val_eval import (
    _choose_representative_indices,
    compose_rollout_score,
    echo_retention_terms,
    episode_season,
)

NO_ECHO = -10.0


def _field(h: int = 40, w: int = 40, frac: float = 0.1, value: float = 30.0) -> np.ndarray:
    f = np.full((h, w), NO_ECHO, dtype=np.float32)
    n = int(round(frac * h * w))
    f.reshape(-1)[:n] = value
    return f


def test_episode_season_uses_kst_month():
    assert episode_season("ep_202512101500_val") == "cold"
    assert episode_season("ep_202506010500_val") == "warm"
    # 2025-10-31 16:00 UTC = 2025-11-01 01:00 KST -> cold
    assert episode_season("ep_202510311600_val") == "cold"
    assert episode_season("ep_202503311600_val") == "warm"  # 2025-04-01 01:00 KST
    assert episode_season("bad_id") is None


def test_echo_retention_terms_detects_collapse():
    valid = np.ones((40, 40), dtype=bool)
    obs = _field(frac=0.1)
    kept, collapsed = echo_retention_terms(_field(frac=0.1), obs, valid)
    assert kept == pytest.approx(1.0) and not collapsed
    over, _ = echo_retention_terms(_field(frac=0.3), obs, valid)
    assert over == pytest.approx(1.0)  # capped at 1
    half, collapsed = echo_retention_terms(_field(frac=0.05), obs, valid)
    assert half == pytest.approx(0.5) and not collapsed
    gone, collapsed = echo_retention_terms(np.full((40, 40), NO_ECHO), obs, valid)
    assert gone == 0.0 and collapsed
    # Too little observed echo -> skipped
    assert echo_retention_terms(_field(frac=0.0), _field(frac=0.0), valid) is None


def test_collapse_penalty_outweighs_skill():
    base = dict(csi20_60=0.5, csi30_60=0.4, dry_fa=0.0, bias20_120=1.0)
    healthy = compose_rollout_score(
        **base, retention_by_season={"warm": [1.0], "cold": [0.9]}, n_collapse_by_season={"warm": 0, "cold": 0}
    )
    # Higher summer skill but the winter case collapses.
    collapsing = compose_rollout_score(
        csi20_60=0.7, csi30_60=0.6, dry_fa=0.0, bias20_120=1.0,
        retention_by_season={"warm": [1.0], "cold": [0.0]},
        n_collapse_by_season={"warm": 0, "cold": 1},
    )
    assert healthy["rollout_score"] > collapsing["rollout_score"]
    assert collapsing["n_collapse_60m_cold"] == 1.0
    assert healthy["retention20_60m_cold"] == pytest.approx(0.9)
    no_cold = compose_rollout_score(
        **base, retention_by_season={"warm": [1.0]}, n_collapse_by_season={"warm": 0}
    )
    assert no_cold["retention20_60m_cold"] is None


def test_score_uses_worst_season_two_tier_collapse_and_seasonal_bias():
    base = dict(csi20_60=0.5, csi30_60=0.4, dry_fa=0.0, bias20_120=1.0)
    # Many good summer cases must not dilute one weak winter season.
    diluted = compose_rollout_score(
        **base, retention_by_season={"warm": [1.0] * 7, "cold": [0.5]}, n_collapse_by_season={"warm": 0, "cold": 0}
    )
    assert diluted["retention20_60m_worst"] == pytest.approx(0.5)
    assert diluted["rollout_score"] == pytest.approx(0.9 + 0.5 * 0.5)
    # +120 min retention counts: echoes kept at +60 but gone by +120 score lower.
    fading = compose_rollout_score(
        **base, retention_by_season={"warm": [1.0], "cold": [1.0]}, n_collapse_by_season={"warm": 0, "cold": 0},
        retention120_by_season={"warm": [1.0], "cold": [0.2]},
    )
    assert fading["retention20_120m_worst"] == pytest.approx(0.2)
    assert fading["rollout_score"] == pytest.approx(0.9 + 0.5 * 0.6)
    # Two-tier penalty: weak (5-25 %) costs 0.5, collapse (< 5 %) costs 2.0.
    weak = compose_rollout_score(**base, retention_by_season={"cold": [0.1]}, n_collapse_by_season={"cold": 0})
    gone = compose_rollout_score(**base, retention_by_season={"cold": [0.0]}, n_collapse_by_season={"cold": 1})
    assert weak["n_weak_60m"] == 1.0 and gone["n_weak_60m"] == 0.0
    assert weak["rollout_score"] == pytest.approx(0.9 + 0.5 * 0.1 - 0.5)
    assert gone["rollout_score"] == pytest.approx(0.9 - 2.0)
    # Per-season +120 min bias: a winter under-forecast is not cancelled by a summer over-forecast.
    seasonal = compose_rollout_score(
        **base, retention_by_season={"warm": [1.0]}, n_collapse_by_season={"warm": 0},
        bias20_120_by_season={"warm": 1.4, "cold": 0.6},
    )
    assert seasonal["bias20_120m_term"] == pytest.approx(0.4)
    assert seasonal["bias20_120m_cold"] == pytest.approx(0.6)


def test_representatives_cover_both_seasons_cold_first():
    wins = [
        SimpleNamespace(episode_id="ep_202506010500_val", category="convective"),
        SimpleNamespace(episode_id="ep_202506020500_val", category="frontal_stratiform"),
        SimpleNamespace(episode_id="ep_202506030500_val", category="dry_hard_negative"),
        SimpleNamespace(episode_id="ep_202511100500_val", category="winter_snow_yeongdong"),
        SimpleNamespace(episode_id="ep_202511100500_val", category="winter_snow_yeongdong"),  # same episode
        SimpleNamespace(episode_id="ep_202511120500_val", category="dry_hard_negative"),
        SimpleNamespace(episode_id="ep_202511150500_val", category="winter_snow_yeongdong"),
    ]
    chosen = _choose_representative_indices(wins, max_samples=8)
    assert chosen[:2] == [3, 5]  # cold-season representatives first
    assert set(chosen) == {0, 1, 2, 3, 5, 6}
    assert _choose_representative_indices(wins, max_samples=2) == [3, 5]


# ---------------------------------------------------------------- Gates 5 / 6
from stormscope_kr.eval.winter_gates import (  # noqa: E402
    evaluate_gate5_winter_retention,
    evaluate_gate6_live_regression,
)

LEADS = [10 * (k + 1) for k in range(12)]


def _bundle(pred_frac: float, n_cold: int = 3, n_warm: int = 2):
    eids = [f"ep_2025111{k}0300_val" for k in range(n_cold)] + [f"ep_2025060{k + 1}0300_val" for k in range(n_warm)]
    e = len(eids)
    obs = np.stack([np.stack([_field(frac=0.1)] * 12)] * e)
    pred = np.stack([np.stack([_field(frac=pred_frac)] * 12)] * e)
    valid = np.ones((e, 40, 40), dtype=bool)
    lat = np.repeat(np.linspace(36.0, 39.0, 40)[:, None], 40, axis=1)
    return pred, obs, valid, eids, lat


def test_gate5_passes_retained_and_fails_collapse():
    pred, obs, valid, eids, lat = _bundle(pred_frac=0.1)
    ok = evaluate_gate5_winter_retention(pred, obs, valid, eids, lead_minutes=LEADS, lat=lat)
    assert ok.passed, ok.reasons
    assert ok.metrics["n_cold_precip_episodes"] == 3

    pred_bad = pred.copy()
    pred_bad[:3, 5:] = NO_ECHO  # cold episodes erased from +60 min on
    bad = evaluate_gate5_winter_retention(pred_bad, obs, valid, eids, lead_minutes=LEADS, lat=lat)
    assert not bad.passed
    assert not bad.checks["no_collapsed_episodes"]
    assert len(bad.metrics["collapsed_episodes"]) == 3


def test_gate5_fails_without_cold_episodes():
    pred, obs, valid, eids, _ = _bundle(pred_frac=0.1, n_cold=0, n_warm=3)
    res = evaluate_gate5_winter_retention(pred, obs, valid, eids, lead_minutes=LEADS)
    assert not res.passed
    assert not res.checks["enough_cold_episodes"]


def _live_case(t0: str, cand_frac: float, base_frac: float):
    return {
        "t0": t0,
        "candidate": np.stack([_field(frac=cand_frac)] * 12),
        "baseline": np.stack([_field(frac=base_frac)] * 12),
        "obs": np.stack([_field(frac=0.1)] * 12),
        "valid": np.ones((40, 40), dtype=bool),
    }


def test_gate6_live_regression():
    good = [_live_case(f"20261202{h:02d}00", 0.1, 0.08) for h in range(3)]
    assert evaluate_gate6_live_regression(good, lead_minutes=LEADS).passed
    erased = [_live_case(f"20261202{h:02d}00", 0.0, 0.08) for h in range(3)]
    res = evaluate_gate6_live_regression(erased, lead_minutes=LEADS)
    assert not res.passed
    assert not res.checks["no_collapsed_cases"] and not res.checks["csi20_60m_not_below_baseline"]
    # Missing verification frames: such cases are skipped, so too few cases -> fail.
    missing = _live_case("202612020000", 0.1, 0.1)
    missing["obs"][:] = np.nan
    assert not evaluate_gate6_live_regression([missing], lead_minutes=LEADS).checks["enough_live_cases"]


def test_gate6_cli_reads_live_layout(tmp_path):
    import importlib.util
    from datetime import datetime, timedelta
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "evaluate_winter_gates", Path(__file__).resolve().parents[1] / "scripts" / "evaluate_winter_gates.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cases, cand, base = tmp_path / "cases", tmp_path / "cand", tmp_path / "base"
    start = datetime(2026, 12, 2, 7, 0)
    for k in range(16):  # 3 forecast t0s + 13 verifying frames
        t = (start + timedelta(minutes=10 * k)).strftime("%Y%m%d%H%M")
        (cases / t).mkdir(parents=True)
        refc = np.stack([_field(frac=0.1)] * 18)
        np.savez(cases / t / "case.npz", refc=refc, radar_valid=np.ones((40, 40), dtype=bool))
        if k < 3:
            for root, frac in ((cand, 0.0), (base, 0.1)):
                (root / t).mkdir(parents=True)
                np.savez(root / t / "pred.npz", refc=np.stack([_field(frac=frac)] * 12)[None].astype(np.float16))
    code = mod.main(["gate6", "--cases", str(cases), "--candidate-preds", str(cand),
                     "--baseline-preds", str(base), "--out-json", str(tmp_path / "g6.json")])
    assert code == 1
    import json
    out = json.loads((tmp_path / "g6.json").read_text(encoding="utf-8"))
    assert out["metrics"]["n_live_cases"] == 3  # only t0s that have both candidate and baseline preds
    assert out["metrics"]["candidate_csi20_60m"] == 0.0


# ------------------------------------------------- Gemini review fixes (2026-12-02)
def test_stage_b_keeps_best_score_across_phases(monkeypatch):
    """A later curriculum phase must not overwrite best_val.pt with a worse rollout score."""
    import torch

    from stormscope_kr.train import stage_b as sb

    lin = torch.nn.Linear(1, 1)
    monkeypatch.setattr(sb, "stage_b_unrolled_step", lambda experts, batch, **kw: ((lin.weight ** 2).sum(), {"loss": 1.0}))

    class Ckpt:
        def __init__(self):
            self.best_saves = []

        def should_save(self, step):
            return False

        def save(self, *, step, is_best=False, **kw):
            if is_best:
                self.best_saves.append(step)

    ckpt = Ckpt()
    trainer = sb.StageBTrainer({"low": lin}, torch.optim.SGD(lin.parameters(), lr=0.1), checkpointer=ckpt,
                               rollout_eval_every=1, log_every=0, eval_every=0)
    loader = [{"x": torch.zeros(1)}]
    res = trainer.train(loader, max_steps=2, val_rollout_fn=lambda e: {"rollout_score": -0.5},
                        best_rollout_score=0.3)
    assert ckpt.best_saves == [] and res["best_rollout_score"] == pytest.approx(0.3)
    res = trainer.train(loader, max_steps=4, start_step=2, val_rollout_fn=lambda e: {"rollout_score": 0.4},
                        best_rollout_score=0.3)
    assert ckpt.best_saves == [3] and res["best_rollout_score"] == pytest.approx(0.4)


def test_representatives_reserve_half_for_cold_precip():
    wins = [SimpleNamespace(episode_id=f"ep_2025060{d}0500_val", category=c)
            for d, c in zip(range(1, 10), ["convective", "frontal_stratiform", "dry_hard_negative"] * 3)]
    wins += [SimpleNamespace(episode_id=f"ep_202511{d:02d}0500_val", category="winter_snow_yeongdong")
             for d in range(10, 16)]
    wins.append(SimpleNamespace(episode_id="ep_202511200500_val", category="dry_hard_negative"))
    chosen = _choose_representative_indices(wins, max_samples=8)
    assert len(chosen) == 8 and len(set(chosen)) == 8
    cold_precip = [i for i in chosen if wins[i].category == "winter_snow_yeongdong"]
    assert len(cold_precip) == 4


# ------------------------------------------------- Gemini review fixes (2026-12-03)
def test_stage_a_early_stop_follows_rollout_score(monkeypatch):
    """G5: with a rollout score, patience counts rollout evaluations, not the (improving) val_loss."""
    import torch

    from stormscope_kr.train import stage_a as sa

    lin = torch.nn.Linear(1, 1)
    monkeypatch.setattr(sa, "stage_a_flow_matching_step",
                        lambda experts, batch, **kw: ((lin.weight ** 2).sum(), {"loss": 1.0, "expert": "low"}))
    trainer = sa.StageATrainer({"low": lin}, torch.optim.SGD(lin.parameters(), lr=0.1),
                               eval_every=1, rollout_eval_every=1, early_stop_patience=2, log_every=0)
    val_losses = iter([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    monkeypatch.setattr(trainer, "evaluate_val_loss", lambda *_a, **_k: next(val_losses))
    scores = iter([0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    res = trainer.train([{"x": torch.zeros(1)}], max_steps=6, val_dataloader=[{}],
                        val_rollout_fn=lambda e: {"rollout_score": next(scores)})
    assert res["stopped_early"] is True and res["final_step"] == 3
    assert res["best_rollout_score"] == pytest.approx(0.5)


def test_cold_representatives_are_intensity_and_area_stratified():
    """G6: winter picks must include the strongest >=30 dBZ case and span >=20 dBZ area, not file order."""
    wins = [SimpleNamespace(episode_id=f"ep_202411{d:02d}0500_val", category="winter_snow_yeongdong")
            for d in range(1, 9)]
    wins += [SimpleNamespace(episode_id="ep_202506010500_val", category="convective"),
             SimpleNamespace(episode_id="ep_202506020500_val", category="dry_hard_negative")]
    # (A20, A30) per winter window: index 6 is the only strong case, areas grow with the index
    stats = {i: (0.001 * (i + 1), 0.0) for i in range(8)}
    stats[6] = (0.003, 0.002)
    plain = _choose_representative_indices(wins, max_samples=6)
    strat = _choose_representative_indices(wins, max_samples=6, cold_echo_stats=stats)
    cold_plain = [i for i in plain if i < 8]
    cold_strat = [i for i in strat if i < 8]
    assert cold_plain == [0, 1, 2, 3]  # file order: only the four smallest, no strong case
    assert cold_strat[0] == 6  # strongest first
    assert 7 in cold_strat and 0 in cold_strat  # widest and smallest
    assert len(strat) == 6 and {8, 9} <= set(strat)


def _load_go_no_go():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "winter_go_no_go.py"
    spec = importlib.util.spec_from_file_location("winter_go_no_go_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gonogo_bundle(kr_keep, us_keep, n=12, strong_keep=None):
    """Synthetic winter bundle: obs has a 10x10 echo (35 dBZ) at every lead; KR/US keep a fraction."""
    import numpy as np

    T, H, W = 12, 20, 20
    leads = [10 * (k + 1) for k in range(T)]
    obs = np.full((n, T, H, W), -10.0, np.float32)
    obs[:, :, :10, :10] = 35.0
    obs[: n // 2, :, :10, :10] = 25.0  # first half weak (<30 dBZ): not in the strong subset

    def keep(frac_by_row):
        p = np.full_like(obs, -10.0)
        for i, f in enumerate(frac_by_row):
            rows = int(round(10 * f))
            p[i, :, :rows, :10] = 30.0
        return p

    kr = keep(kr_keep if isinstance(kr_keep, list) else [kr_keep] * n)
    us = keep([us_keep] * n)
    eids = [f"ep_2023{11 + (i % 2):02d}0{1 + i % 9}0500_test" for i in range(n)]
    return {"pred": kr, "us": us, "obs": obs, "valid": np.ones((n, H, W), bool), "eids": eids,
            "hn": np.zeros(n, bool), "leads": leads}


def test_winter_go_no_go_branches():
    """Gemini round 3 J4: Branch A on collapse, Branch B when KR holds, strong subset in the grey zone."""
    mod = _load_go_no_go()
    assert mod.decide(_gonogo_bundle(0.0, 0.8))["branch"] == "A"
    assert mod.decide(_gonogo_bundle(0.8, 0.8))["branch"] == "B"
    # grey zone: overall 0.6; the 6 weak (<30 dBZ) episodes keep 0.9, the 6 strong ones 0.3
    grey = mod.decide(_gonogo_bundle([0.9] * 6 + [0.3] * 6, 0.6))
    assert grey["strong_subset"]["n"] == 6
    assert grey["branch"] == "A"
    grey_ok = mod.decide(_gonogo_bundle([0.3] * 6 + [0.9] * 6, 0.6))
    assert grey_ok["branch"] == "grey_go"
