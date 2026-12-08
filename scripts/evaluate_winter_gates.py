"""Gate 5 (cold-season echo retention) and Gate 6 (live winter regression) CLI.

Gate 5 scores an ``infer_eval_npz.py`` bundle::

    python scripts/evaluate_winter_gates.py gate5 --npz evals/eval_val_kr_2km.npz \
        --static shards_tier_m/2km/static_kr_2km_compact.npz --out-json evals/gate5_val_kr_2km.json

Gate 6 scores archived live cases (``<cases>/<t0 YYYYMMDDHHMM>/case.npz``, as written by the
laptop ``mrms_radar_cycle.py``). Forecasts come either from per-case ``pred.npz`` files
(``<dir>/<t0>/pred.npz`` with ``refc`` [members, T, H, W], as written by ``run_probe_radar.py``)
or from running the packages here (coupled GOES + MRMS rollout)::

    python scripts/evaluate_winter_gates.py gate6 --cases eval_live_winter_20261202/cases \
        --candidate-preds cand_preds --baseline-preds us_preds --out-json gate6.json
    python scripts/evaluate_winter_gates.py gate6 --cases .../cases --inv kr_invariants_2km_compact.npz \
        --candidate-pkg repacked/kr_2km_tier_m --goes-pkg hf_goes_mrms --baseline-pkg hf_goes_mrms

Exit code 1 when the gate fails (unless ``--no-fail-exit``).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "src", _ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from stormscope_kr.contracts import MRMS_VARS, NO_ECHO_DBZ  # noqa: E402
from stormscope_kr.eval.gates import GateCheckResult  # noqa: E402
from stormscope_kr.eval.winter_gates import (  # noqa: E402
    WinterGateThresholds,
    evaluate_gate5_winter_retention,
    evaluate_gate6_live_regression,
)

T0_FMT = "%Y%m%d%H%M"
N_INPUT = 6
N_STEPS = 12
LEADS = [10 * (k + 1) for k in range(N_STEPS)]


def _dump(result: GateCheckResult, out: Path | None) -> None:
    text = json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=float)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    status = "PASS" if result.passed else "FAIL"
    print(f"{result.name}: {status}")
    for k, v in result.checks.items():
        print(f"  {'ok ' if v else 'NG '} {k}")
    for r in result.reasons:
        print(f"  - {r}")
    keys = [k for k in result.metrics if k not in ("per_episode", "per_case", "thresholds")]
    print("  " + json.dumps({k: result.metrics[k] for k in keys}, ensure_ascii=False, default=float))


def run_gate5(args: argparse.Namespace) -> GateCheckResult:
    with np.load(args.npz, allow_pickle=False) as z:
        pred = z[args.pred_key]
        obs, valid = z["obs"], z["valid_mask"]
        eids = [str(e) for e in z["episode_ids"]]
        leads = [int(x) for x in z["lead_minutes"]] if "lead_minutes" in z.files else LEADS
        hn = z["hard_negative_mask"] if "hard_negative_mask" in z.files else None
    lat = None
    if args.static is not None:
        with np.load(args.static, allow_pickle=False) as s:
            lat = s["lat"]
    return evaluate_gate5_winter_retention(
        pred, obs, valid, eids, lead_minutes=leads, hard_negative_mask=hn, lat=lat,
        thresholds=WinterGateThresholds(),
    )


def _case_dirs(cases: Path) -> dict[str, Path]:
    return {p.name: p for p in sorted(cases.iterdir()) if (p / "case.npz").is_file() and p.name.isdigit()}


def _obs_series(t0: str, dirs: dict[str, Path], shape: tuple[int, int]) -> np.ndarray:
    """Observed refc at t0+10..t0+120 min, taken from each later case's last input frame."""
    base = datetime.strptime(t0, T0_FMT)
    out = np.full((N_STEPS, *shape), np.nan, dtype=np.float32)
    for k, lead in enumerate(LEADS):
        key = (base + timedelta(minutes=lead)).strftime(T0_FMT)
        if key in dirs:
            with np.load(dirs[key] / "case.npz", allow_pickle=False) as z:
                out[k] = z["refc"][N_INPUT - 1]
    return out


def _load_pred(pred_root: Path, t0: str) -> np.ndarray | None:
    path = pred_root / t0 / "pred.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        refc = np.asarray(z["refc"], dtype=np.float32)
    return refc[0] if refc.ndim == 4 else refc


def _sample_from_case(case_path: Path, inv: dict[str, np.ndarray]) -> dict[str, Any]:
    import torch

    with np.load(case_path, allow_pickle=False) as z:
        state = {"refc": z["refc"], "refc_base": z["refc_base"], "glm_density": z["glm"]}
        mrms = np.stack([state[v][:N_INPUT] for v in MRMS_VARS], axis=1).astype(np.float32)
        sample = {
            "lat": torch.from_numpy(z["lat"].astype(np.float32)),
            "lon": torch.from_numpy(z["lon"].astype(np.float32)),
            "goes": torch.from_numpy(z["goes"][:N_INPUT].astype(np.float32)),
            "mrms_input": torch.from_numpy(mrms),
            "sat_valid": torch.from_numpy(z["sat_valid"].astype(bool)),
            "radar_valid": torch.from_numpy(z["radar_valid"].astype(bool)),
            "times_utc": [str(t) for t in z["time_utc"]],
            "episode_id": case_path.parent.name,
        }
    if "invariants" in inv:
        sample["invariants"] = torch.from_numpy(inv["invariants"].astype(np.float32))
    else:
        sample["invariants"] = torch.from_numpy(
            np.stack([inv["topo"], inv["nexrad_proximity"]]).astype(np.float32)
        )
    return sample


def _infer(
    pkg: Path, goes_pkg: Path, profile: str, goes_profile: str, samples: list[dict[str, Any]], device: str
) -> np.ndarray:
    from infer_eval_npz import run_coupled_rollout_dataset

    preds, _ = run_coupled_rollout_dataset(
        mrms_pkg_dir=pkg,
        goes_pkg_dir=goes_pkg,
        samples=samples,
        mrms_coord_profile=profile,
        goes_coord_profile=goes_profile,
        n_input_frames=N_INPUT,
        n_steps=N_STEPS,
        device=device,
    )
    return preds


def run_gate6(args: argparse.Namespace) -> GateCheckResult:
    dirs = _case_dirs(args.cases)
    if not dirs:
        raise SystemExit(f"no <t0>/case.npz under {args.cases}")
    t0s = list(dirs)
    if args.candidate_pkg is not None:
        if args.inv is None or args.baseline_pkg is None:
            raise SystemExit("--candidate-pkg needs --inv and --baseline-pkg")
        with np.load(args.inv, allow_pickle=False) as z:
            inv = {k: z[k] for k in z.files}
        samples = [_sample_from_case(dirs[t] / "case.npz", inv) for t in t0s]
        # Candidate: its MRMS package coupled with --goes-pkg (default: the baseline's GOES).
        # Baseline: the US original end to end (its own GOES + MRMS, us_shift), as in production.
        goes_pkg = args.goes_pkg or args.baseline_pkg
        goes_norm = args.goes_coord_norm if args.goes_pkg is not None else "us_shift"
        cand = _infer(args.candidate_pkg, goes_pkg, args.candidate_coord_norm, goes_norm, samples, args.device)
        base = _infer(args.baseline_pkg, args.baseline_pkg, "us_shift", "us_shift", samples, args.device)
        cand_by = {t: cand[i] for i, t in enumerate(t0s)}
        base_by = {t: base[i] for i, t in enumerate(t0s)}
    else:
        if args.candidate_preds is None or args.baseline_preds is None:
            raise SystemExit("give --candidate-preds and --baseline-preds, or --candidate-pkg")
        cand_by = {t: p for t in t0s if (p := _load_pred(args.candidate_preds, t)) is not None}
        base_by = {t: p for t in t0s if (p := _load_pred(args.baseline_preds, t)) is not None}

    cases = []
    for t in t0s:
        if t not in cand_by or t not in base_by:
            continue
        with np.load(dirs[t] / "case.npz", allow_pickle=False) as z:
            valid = z["radar_valid"].astype(bool)
        cases.append(
            {
                "t0": t,
                "candidate": np.nan_to_num(cand_by[t], nan=NO_ECHO_DBZ),
                "baseline": np.nan_to_num(base_by[t], nan=NO_ECHO_DBZ),
                "obs": _obs_series(t, dirs, valid.shape),
                "valid": valid,
            }
        )
    return evaluate_gate6_live_regression(cases, lead_minutes=LEADS, thresholds=WinterGateThresholds())


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="gate", required=True)
    g5 = sub.add_parser("gate5", help="cold-season echo retention on an eval .npz")
    g5.add_argument("--npz", type=Path, required=True)
    g5.add_argument("--pred-key", default="pred_raw", help="pred_raw (candidate) or us_zeroshot_raw")
    g5.add_argument("--static", type=Path, default=None, help="static npz with lat (enables the north check)")
    g6 = sub.add_parser("gate6", help="live winter regression on archived live cases")
    g6.add_argument("--cases", type=Path, required=True)
    g6.add_argument("--candidate-preds", type=Path, default=None)
    g6.add_argument("--baseline-preds", type=Path, default=None)
    g6.add_argument("--candidate-pkg", type=Path, default=None)
    g6.add_argument("--candidate-coord-norm", choices=("kr_v1", "us_shift"), default="kr_v1")
    g6.add_argument("--baseline-pkg", type=Path, default=None, help="US original hf_goes_mrms")
    g6.add_argument("--goes-pkg", type=Path, default=None, help="candidate GOES package (default: baseline pkg)")
    g6.add_argument("--goes-coord-norm", choices=("kr_v1", "us_shift"), default="kr_v1",
                    help="coord norm of --goes-pkg (ignored without --goes-pkg)")
    g6.add_argument("--inv", type=Path, default=None, help="invariants npz for the live grid")
    g6.add_argument("--device", default="cuda")
    for p in (g5, g6):
        p.add_argument("--out-json", type=Path, default=None)
        p.add_argument("--no-fail-exit", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_gate5(args) if args.gate == "gate5" else run_gate6(args)
    _dump(result, args.out_json)
    return 0 if (result.passed or args.no_fail_exit) else 1


if __name__ == "__main__":
    sys.exit(main())
