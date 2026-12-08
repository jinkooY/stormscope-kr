"""MI300X Go/No-Go decision on the winter val/test shards (Gemini round 3, J4, 2026-12-03).

Input: one or more ``infer_eval_npz.py`` bundles made with ``--us-baseline-pkg`` (so each holds both
``pred_raw`` = Korean candidate and ``us_zeroshot_raw`` = US original), e.g. the winter val and test
bundles of ``kr_2km_compact_v1``::

    python scripts/winter_go_no_go.py --npz evals/gonogo_val_v1.npz evals/gonogo_test_v1.npz \
        --out-json evals/gonogo_v1.json

Rules (cold-season precipitating episodes, +60 min, >= 20 dBZ area):

* Branch A (Go: generalisation failure confirmed, run MI300X):
  ratio < 0.5, or >= 2 collapsed (< 5 %) episodes, or >= 20 % weak (< 25 %) episodes,
  or ratio(KR) / ratio(US) < 0.75.
* Branch B (No-Go: KR holds on the shards, so diff ``case.npz`` vs shard preprocessing first):
  ratio >= 0.7 and 0 collapsed and < 10 % weak and ratio(KR) >= 0.9 * ratio(US).
* Grey zone otherwise: re-score the 10 episodes with the largest observed >= 30 dBZ area.
  Strong-subset ratio < 0.5 (or < 0.75 x US) -> Branch A; otherwise "grey_go": a 30-minute
  ``case.npz`` vs shard field diff, then MI300X.

Exit code 0 for Branch A / grey_go, 2 for Branch B.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from stormscope_kr.eval.winter_gates import WinterGateThresholds, evaluate_gate5_winter_retention
from stormscope_kr.train.val_eval import COLLAPSE_RATIO, episode_season

WEAK_RATIO = 0.25
STRONG_DBZ = 30.0
N_STRONG = 10


def _load(paths: Sequence[Path]) -> dict[str, Any]:
    parts: dict[str, list[Any]] = {k: [] for k in ("pred", "us", "obs", "valid", "eids", "hn")}
    leads: list[int] | None = None
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            if "us_zeroshot_raw" not in z.files:
                raise SystemExit(f"{p}: no us_zeroshot_raw; re-run infer_eval_npz.py with --us-baseline-pkg")
            n = z["pred_raw"].shape[0]
            parts["pred"].append(z["pred_raw"])
            parts["us"].append(z["us_zeroshot_raw"])
            parts["obs"].append(z["obs"])
            vm = z["valid_mask"]
            parts["valid"].append(np.broadcast_to(vm, (n, *vm.shape[-2:])) if vm.ndim == 2 else vm)
            parts["eids"] += [str(e) for e in z["episode_ids"]]
            parts["hn"].append(z["hard_negative_mask"].reshape(-1) if "hard_negative_mask" in z.files
                               else np.zeros(n, dtype=bool))
            ld = [int(x) for x in z["lead_minutes"]]
            if leads is not None and ld != leads:
                raise SystemExit("lead_minutes differ between bundles")
            leads = ld
    out = {k: (np.concatenate(v) if k not in ("eids",) else v) for k, v in parts.items()}
    out["leads"] = leads
    return out


def _summary(pred: np.ndarray, d: dict[str, Any], rows: Sequence[int] | None = None) -> dict[str, Any]:
    idx = list(range(pred.shape[0])) if rows is None else list(rows)
    res = evaluate_gate5_winter_retention(
        pred[idx], d["obs"][idx], d["valid"][idx], [d["eids"][i] for i in idx],
        lead_minutes=d["leads"], hard_negative_mask=d["hn"][idx], thresholds=WinterGateThresholds(),
    )
    per = [r for r in res.metrics["per_episode"] if r["obs_px_60m"] > 0]
    ep_ratio = [r["pred_px_60m"] / r["obs_px_60m"] for r in per]
    n = len(ep_ratio)
    return {
        "ratio20_60m": res.metrics["ratio20_60m"],
        "ratio20_120m": res.metrics["ratio20_120m"],
        "n_cold_precip_rows": res.metrics["n_cold_precip_episodes"],
        "n_scored_rows": n,
        "collapsed": sum(r < COLLAPSE_RATIO for r in ep_ratio),
        "weak_frac": (sum(r < WEAK_RATIO for r in ep_ratio) / n) if n else None,
        "gate5_passed": res.passed,
        "gate5_reasons": res.reasons,
    }


def _strong_rows(d: dict[str, Any], k: int = N_STRONG) -> list[int]:
    i60 = d["leads"].index(60)
    cand = [i for i, e in enumerate(d["eids"]) if episode_season(e) == "cold" and not d["hn"][i]]
    area = {}
    for i in cand:
        o = np.nan_to_num(d["obs"][i, : i60 + 1], nan=-99.0)
        area[i] = int(((o >= STRONG_DBZ) & d["valid"][i]).sum(axis=(-2, -1)).max())
    return sorted((i for i in cand if area[i] > 0), key=lambda i: -area[i])[:k]


def _rel(kr: dict[str, Any], us: dict[str, Any]) -> float | None:
    a, b = kr["ratio20_60m"], us["ratio20_60m"]
    return (a / b) if (a is not None and b) else None


def decide(d: dict[str, Any]) -> dict[str, Any]:
    kr, us = _summary(d["pred"], d), _summary(d["us"], d)
    rel = _rel(kr, us)
    r = kr["ratio20_60m"]
    out: dict[str, Any] = {"kr": kr, "us": us, "kr_over_us_60m": rel}
    a_reasons = []
    if r is None:
        a_reasons.append("no scored cold precipitation (cannot decide)")
    else:
        if r < 0.5:
            a_reasons.append(f"ratio20_60m {r:.3f} < 0.5")
        if kr["collapsed"] >= 2:
            a_reasons.append(f"{kr['collapsed']} collapsed episodes >= 2")
        if (kr["weak_frac"] or 0.0) >= 0.20:
            a_reasons.append(f"weak fraction {kr['weak_frac']:.2f} >= 0.20")
        if rel is not None and rel < 0.75:
            a_reasons.append(f"KR/US {rel:.3f} < 0.75")
    if r is None:
        out.update(branch="undecided", reasons=a_reasons)
        return out
    if a_reasons:
        out.update(branch="A", reasons=a_reasons)
        return out
    if r >= 0.7 and kr["collapsed"] == 0 and (kr["weak_frac"] or 0.0) < 0.10 and (rel is None or rel >= 0.9):
        out.update(branch="B", reasons=["KR keeps winter echoes on the shards; diff case.npz vs shards first"])
        return out
    rows = _strong_rows(d)
    skr, sus = _summary(d["pred"], d, rows), _summary(d["us"], d, rows)
    srel = _rel(skr, sus)
    out.update(strong_subset={"n": len(rows), "episode_ids": [d["eids"][i] for i in rows],
                              "kr": skr, "us": sus, "kr_over_us_60m": srel})
    sr = skr["ratio20_60m"]
    if (sr is not None and sr < 0.5) or (srel is not None and srel < 0.75):
        out.update(branch="A", reasons=[f"grey zone; strong-echo subset ratio {sr} / KR-US {srel} fails"])
    else:
        out.update(branch="grey_go",
                   reasons=[f"grey zone; strong-echo subset holds ({sr}); 30-min case.npz vs shard diff, then MI300X"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", type=Path, nargs="+", required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)
    res = decide(_load(args.npz))
    text = json.dumps(res, indent=2, ensure_ascii=False, default=float)
    print(text)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
    print(f"\nDECISION: Branch {res['branch']}")
    return 2 if res["branch"] == "B" else 0


if __name__ == "__main__":
    raise SystemExit(main())
