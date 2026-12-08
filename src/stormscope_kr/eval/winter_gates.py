"""Gate 5 (cold-season echo retention) and Gate 6 (live winter regression).

Added after the 2026-12-02 review (docs/REVIEW_RADAR_WINTER_COLLAPSE_AND_TIER_M_PLAN_20261202.md):
the Korean MRMS models passed Gates 1-4 on summer-only splits yet erased every winter echo
within +60 min in production, where the US original kept them.

- Gate 5 scores a cold-season eval bundle (same ``.npz`` layout as ``infer_eval_npz.py``).
- Gate 6 compares a candidate with a baseline (the US original) on archived live cases.

Both FAIL when they have nothing to score, so a summer-only bundle can never pass them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from stormscope_kr.eval.gates import GateCheckResult
from stormscope_kr.train.val_eval import echo_retention_terms, episode_season


@dataclass(frozen=True)
class WinterGateThresholds:
    threshold_dbz: float = 20.0
    north_lat: float = 37.8
    # Gate 5: aggregate predicted / observed >= 20 dBZ area over cold-season precip episodes.
    ratio_60m_min: float = 0.6
    ratio_60m_max: float = 1.5
    ratio_120m_min: float = 0.5
    ratio_120m_max: float = 1.6
    min_cold_episodes: int = 3
    min_north_obs_pixels: int = 200  # skip the north check when it has less observed echo
    max_collapsed_episodes: int = 0
    # Gate 6: pooled CSI20 at +60 min must not fall below the baseline by more than this.
    live_csi_tolerance: float = 0.0
    min_live_cases: int = 3
    max_collapsed_live_cases: int = 0


def _lead_index(lead_minutes: Sequence[int], lead: int) -> int:
    leads = [int(x) for x in lead_minutes]
    if lead not in leads:
        raise ValueError(f"lead {lead} min not in lead_minutes {leads}")
    return leads.index(lead)


def _area_pixels(field: np.ndarray, mask: np.ndarray, thr: float) -> int:
    return int(((np.nan_to_num(field, nan=-99.0) >= thr) & mask).sum())


def evaluate_gate5_winter_retention(
    pred: Any,
    obs: Any,
    valid_mask: Any,
    episode_ids: Sequence[str],
    *,
    lead_minutes: Sequence[int],
    hard_negative_mask: Any | None = None,
    lat: Any | None = None,
    thresholds: WinterGateThresholds | None = None,
) -> GateCheckResult:
    """Gate 5: echoes in cold-season episodes must neither vanish nor explode by +60/+120 min."""
    cfg = thresholds or WinterGateThresholds()
    p = np.asarray(pred, dtype=np.float32)
    o = np.asarray(obs, dtype=np.float32)
    vm = np.asarray(valid_mask, dtype=bool)
    if p.shape != o.shape or p.ndim != 4:
        raise ValueError(f"pred {p.shape} and obs {o.shape} must both be [E, T, H, W]")
    if vm.ndim == 2:
        vm = np.broadcast_to(vm, (p.shape[0], *vm.shape))
    hn = (
        np.asarray(hard_negative_mask, dtype=bool).reshape(-1)
        if hard_negative_mask is not None
        else np.zeros(p.shape[0], dtype=bool)
    )
    i60 = _lead_index(lead_minutes, 60)
    i120 = _lead_index(lead_minutes, 120)
    north = None if lat is None else (np.asarray(lat) >= cfg.north_lat)

    cold = [i for i, e in enumerate(episode_ids) if episode_season(str(e)) == "cold" and not hn[i]]
    sums = {k: 0 for k in ("p60", "o60", "p120", "o120", "np60", "no60", "np120", "no120")}
    collapsed: list[str] = []
    per_episode: list[dict[str, Any]] = []
    for i in cold:
        row: dict[str, Any] = {"episode_id": str(episode_ids[i])}
        for tag, li in (("60", i60), ("120", i120)):
            m = vm[i] & np.isfinite(o[i, li])
            a_p, a_o = _area_pixels(p[i, li], m, cfg.threshold_dbz), _area_pixels(o[i, li], m, cfg.threshold_dbz)
            sums["p" + tag] += a_p
            sums["o" + tag] += a_o
            row[f"pred_px_{tag}m"], row[f"obs_px_{tag}m"] = a_p, a_o
            if north is not None:
                sums["np" + tag] += _area_pixels(p[i, li], m & north, cfg.threshold_dbz)
                sums["no" + tag] += _area_pixels(o[i, li], m & north, cfg.threshold_dbz)
        terms = echo_retention_terms(p[i, i60], o[i, i60], vm[i], threshold_dbz=cfg.threshold_dbz)
        row["collapsed_60m"] = bool(terms[1]) if terms is not None else None
        if terms is not None and terms[1]:
            collapsed.append(str(episode_ids[i]))
        per_episode.append(row)

    def ratio(a: int, b: int) -> float | None:
        return float(a / b) if b > 0 else None

    r60, r120 = ratio(sums["p60"], sums["o60"]), ratio(sums["p120"], sums["o120"])
    checks: dict[str, bool] = {
        "enough_cold_episodes": len(cold) >= cfg.min_cold_episodes,
        "ratio_60m_in_range": r60 is not None and cfg.ratio_60m_min <= r60 <= cfg.ratio_60m_max,
        "ratio_120m_in_range": r120 is not None and cfg.ratio_120m_min <= r120 <= cfg.ratio_120m_max,
        "no_collapsed_episodes": len(collapsed) <= cfg.max_collapsed_episodes,
    }
    metrics: dict[str, Any] = {
        "n_cold_precip_episodes": len(cold),
        "ratio20_60m": r60,
        "ratio20_120m": r120,
        "collapsed_episodes": collapsed,
        "per_episode": per_episode,
    }
    if north is not None:
        rn60, rn120 = ratio(sums["np60"], sums["no60"]), ratio(sums["np120"], sums["no120"])
        metrics.update({"north_ratio20_60m": rn60, "north_ratio20_120m": rn120})
        if sums["no60"] >= cfg.min_north_obs_pixels:
            checks["north_ratio_60m_in_range"] = cfg.ratio_60m_min <= (rn60 or 0.0) <= cfg.ratio_60m_max
        if sums["no120"] >= cfg.min_north_obs_pixels:
            checks["north_ratio_120m_in_range"] = cfg.ratio_120m_min <= (rn120 or 0.0) <= cfg.ratio_120m_max

    reasons = [f"{name} failed" for name, ok in checks.items() if not ok]
    if not checks["enough_cold_episodes"]:
        reasons.append(
            f"only {len(cold)} cold-season (KST Nov-Mar) precipitating episodes; need {cfg.min_cold_episodes}"
        )
    if collapsed:
        reasons.append(f"echo collapse at +60 min in {len(collapsed)} episode(s): {', '.join(collapsed[:5])}")
    return GateCheckResult(
        name="Gate 5: Cold-Season Echo Retention",
        passed=all(checks.values()),
        checks=checks,
        reasons=reasons,
        metrics={**metrics, "thresholds": asdict(cfg)},
    )


def _csi_counts(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray, thr: float) -> tuple[int, int, int]:
    p = (np.nan_to_num(pred, nan=-99.0) >= thr) & mask
    o = (np.nan_to_num(obs, nan=-99.0) >= thr) & mask
    return int((p & o).sum()), int((~p & o).sum()), int((p & ~o).sum())


def evaluate_gate6_live_regression(
    cases: Sequence[Mapping[str, Any]],
    *,
    lead_minutes: Sequence[int],
    thresholds: WinterGateThresholds | None = None,
) -> GateCheckResult:
    """Gate 6: on archived live cases the candidate must match the baseline and never collapse.

    Each case maps ``t0`` (str), ``candidate`` and ``baseline`` ([T, H, W] dBZ), ``obs``
    ([T, H, W], NaN where the verifying frame is missing) and ``valid`` ([H, W] bool).
    """
    cfg = thresholds or WinterGateThresholds()
    i60 = _lead_index(lead_minutes, 60)
    i120 = _lead_index(lead_minutes, 120)
    tot = {"cand": [0, 0, 0], "base": [0, 0, 0]}
    collapsed: list[str] = []
    per_case: list[dict[str, Any]] = []
    n_scored = 0
    for case in cases:
        obs = np.asarray(case["obs"], dtype=np.float32)
        valid = np.asarray(case["valid"], dtype=bool)
        if not np.isfinite(obs[i60]).any():
            continue
        m60 = valid & np.isfinite(obs[i60])
        row: dict[str, Any] = {"t0": str(case["t0"]), "obs_px_60m": _area_pixels(obs[i60], m60, cfg.threshold_dbz)}
        for key, name in (("cand", "candidate"), ("base", "baseline")):
            pr = np.asarray(case[name], dtype=np.float32)
            h, mi, fa = _csi_counts(pr[i60], obs[i60], m60, cfg.threshold_dbz)
            tot[key] = [tot[key][0] + h, tot[key][1] + mi, tot[key][2] + fa]
            row[f"{name}_px_60m"] = _area_pixels(pr[i60], m60, cfg.threshold_dbz)
            row[f"{name}_csi20_60m"] = h / (h + mi + fa) if (h + mi + fa) else None
            if np.isfinite(obs[i120]).any():
                m120 = valid & np.isfinite(obs[i120])
                row[f"{name}_px_120m"] = _area_pixels(pr[i120], m120, cfg.threshold_dbz)
        terms = echo_retention_terms(np.asarray(case["candidate"])[i60], obs[i60], valid, threshold_dbz=cfg.threshold_dbz)
        row["candidate_collapsed_60m"] = bool(terms[1]) if terms is not None else None
        if terms is not None and terms[1]:
            collapsed.append(str(case["t0"]))
        per_case.append(row)
        n_scored += 1

    def csi(c: list[int]) -> float | None:
        d = c[0] + c[1] + c[2]
        return c[0] / d if d else None

    csi_c, csi_b = csi(tot["cand"]), csi(tot["base"])
    checks = {
        "enough_live_cases": n_scored >= cfg.min_live_cases,
        "csi20_60m_not_below_baseline": (
            csi_c is not None and csi_b is not None and csi_c >= csi_b - cfg.live_csi_tolerance
        ),
        "no_collapsed_cases": len(collapsed) <= cfg.max_collapsed_live_cases,
    }
    reasons = [f"{name} failed" for name, ok in checks.items() if not ok]
    if collapsed:
        reasons.append(f"candidate erased the echoes at +60 min in {len(collapsed)} live case(s): {', '.join(collapsed[:5])}")
    return GateCheckResult(
        name="Gate 6: Live Winter Regression",
        passed=all(checks.values()),
        checks=checks,
        reasons=reasons,
        metrics={
            "n_live_cases": n_scored,
            "candidate_csi20_60m": csi_c,
            "baseline_csi20_60m": csi_b,
            "collapsed_cases": collapsed,
            "per_case": per_case,
            "thresholds": asdict(cfg),
        },
    )
