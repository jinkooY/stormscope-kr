"""Check that the inference runtime feeds a Korean StormScope model the same conditioning as training.

Training builds the Flash conditioning with ``stormscope_kr.model.coord_norm.build_*_condition``; every
runtime (``infer_eval_npz.py``, the live ``run_probe_radar.py``, the laptop Gate 4 benchmark) lets
earth2studio ``StormScopeBase.build_condition`` build it from grafted buffers and patched constants.
2026-12-05: the live runtime's kr_v1 patch was a silent no-op, so the lat/lon channels were off by up
to 3.75 (normalized) and the Korean MRMS erased winter echoes. This script captures the runtime
conditioning right before sampling and compares it, channel group by channel group, with the
training-side tensor for one shard episode. Exit 1 on any mismatch.

CPU is enough (it stops before the diffusion sampler). Example:

    CUDA_VISIBLE_DEVICES="" python scripts/check_condition_parity.py \\
        --shards-dir $ROOT/shards_tier_m/2km \\
        --mrms-pkg $ROOT/repacked/kr_2km_compact \\
        --goes-pkg $ROOT/hf_goes_mrms \\
        [--runtime-probe <path to your operational run_probe_radar.py>]
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO / "src", _REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from stormscope_kr.data.dataset import StormScopeShardDataset  # noqa: E402
from stormscope_kr.model.coord_norm import (  # noqa: E402
    build_goes_condition,
    build_mrms_condition,
    patch_stormscope_coord_norm,
)

MRMS_GROUPS = [("goes_obs", 0, 48), ("mrms_obs", 48, 60), ("glm_obs", 60, 66), ("latlon", 66, 68),
               ("cos_zenith", 68, 70), ("nexrad_proximity", 70, 71), ("topo", 71, 72)]
GOES_GROUPS = [("goes_obs", 0, 48), ("latlon", 48, 50), ("cos_zenith", 50, 52), ("topo", 52, 53)]
FLASH_MODEL_NAME = "3km_10min_flash"


class _Captured(Exception):
    pass


def _capture_condition(model) -> dict[str, torch.Tensor]:
    box: dict[str, torch.Tensor] = {}
    original = model.build_condition

    def wrapped(*args, **kwargs):
        box["c"] = original(*args, **kwargs).detach().float().cpu().clone()
        raise _Captured()

    model.build_condition = wrapped
    return box


def compare(runtime: torch.Tensor, train: torch.Tensor, groups, tol: float) -> list[dict]:
    rows = []
    for name, a, b in groups:
        d = (runtime[:, a:b] - train[:, a:b]).abs()
        finite = torch.isfinite(d)
        nonfinite = int((~torch.isfinite(runtime[:, a:b])).sum() + (~torch.isfinite(train[:, a:b])).sum())
        maxabs = float(d[finite].max()) if finite.any() else float("inf")
        rows.append({"group": name, "maxabs": maxabs, "nonfinite": nonfinite, "ok": maxabs <= tol and nonfinite == 0})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--mrms-pkg", type=Path, required=True, help="Korean MRMS package (kr_v1).")
    ap.add_argument("--goes-pkg", type=Path, required=True, help="GOES package (US original, us_shift).")
    ap.add_argument("--split", default="val")
    ap.add_argument("--episode", default=None, help="Episode id (default: first window of the split).")
    ap.add_argument("--runtime-probe", type=Path, default=None,
                    help="Use graft()/patch_kr_v1_coord_norm() from this live run_probe_radar.py for the MRMS model.")
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args(argv)

    os.environ.setdefault("EARTH2STUDIO_VERIFY_CHECKPOINT_HASH", "0")
    from earth2studio.models.auto import Package
    from earth2studio.models.px import StormScopeGOES, StormScopeMRMS
    from infer_eval_npz import LON_SHIFT_TARGET, _coords_for, graft_korean_grid

    ds = StormScopeShardDataset(args.shards_dir, split=args.split, n_input_frames=6, n_target_frames=12, coord_norm="kr_v1")
    idx = 0 if args.episode is None else next(i for i, w in enumerate(ds.windows) if w.episode_id == args.episode)
    s = ds[idx]
    lat = s["lat"].numpy().astype(np.float64)
    lon = s["lon"].numpy().astype(np.float64)
    inv = s["invariants"].numpy()
    topo, prox = inv[0].astype(np.float32), inv[1].astype(np.float32)
    sv = s["sat_valid"].numpy().astype(bool)
    rv = s["radar_valid"].numpy().astype(bool)
    t0 = np.datetime64(str(s["times_utc"][5]).replace("Z", ""))
    goes_in = s["goes"][:6].float()
    mrms_in = s["mrms_input"][:6].float()
    lon_goes = lon - float(np.mean((lon + 180.0) % 360.0 - 180.0)) + LON_SHIFT_TARGET

    goes = StormScopeGOES.load_model(Package("file://" + str(args.goes_pkg.resolve())), model_name=FLASH_MODEL_NAME, amp=False)
    graft_korean_grid(goes, lat=lat, lon_real=lon, lon_feat=lon_goes, valid=sv, cond_valid=sv, topo=topo, prox=prox)
    mrms = StormScopeMRMS.load_model(Package("file://" + str(args.mrms_pkg.resolve())), model_name=FLASH_MODEL_NAME, amp=False)
    if args.runtime_probe is not None:
        spec = importlib.util.spec_from_file_location("live_run_probe_radar", args.runtime_probe)
        live = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(live)
        live.patch_kr_v1_coord_norm(mrms)
        live.graft(mrms, lat, lon, lon, rv, sv, topo, prox, coverage=rv)
        label = f"live runtime {args.runtime_probe.name}"
    else:
        patch_stormscope_coord_norm(mrms, profile="kr_v1")
        graft_korean_grid(mrms, lat=lat, lon_real=lon, lon_feat=lon, valid=rv, cond_valid=sv, topo=topo, prox=prox, coverage=rv)
        label = "infer_eval_npz runtime"

    xm = mrms_in.numpy().copy()
    xm[:, :2] = np.where(np.isnan(xm[:, :2]) & rv[None, None], -10.0, xm[:, :2])
    xm[:, 2] = np.where(np.isnan(xm[:, 2]) & rv[None], 0.0, xm[:, 2])
    xg = goes_in[None, None]
    gbox, mbox = _capture_condition(goes), _capture_condition(mrms)
    try:
        goes(xg, _coords_for(goes, t0))
    except _Captured:
        pass
    try:
        mrms.call_with_conditioning(torch.as_tensor(xm)[None, None], _coords_for(mrms, t0), xg, _coords_for(goes, t0))
    except _Captured:
        pass

    train_m = build_mrms_condition(goes_in[None], mrms_in[None], lat.astype(np.float32), lon.astype(np.float32), [t0], prox, topo,
                                   coord_norm_profile="kr_v1", valid_mask=torch.as_tensor(rv)[None],
                                   conditioning_valid_mask=torch.as_tensor(sv)[None], lat_cpu=lat, lon_cpu=lon)
    train_g = build_goes_condition(goes_in[None], lat.astype(np.float32), lon_goes.astype(np.float32), [t0], topo,
                                   coord_norm_profile="us_shift", conditioning_valid_mask=torch.as_tensor(sv)[None],
                                   lat_cpu=lat, lon_cpu=lon)

    ok = True
    print(f"episode {s.get('episode_id')} ({args.shards_dir.name}), MRMS via {label}")
    for name, rt, tr, groups in (("MRMS", mbox.get("c"), train_m, MRMS_GROUPS), ("GOES", gbox.get("c"), train_g, GOES_GROUPS)):
        if rt is None or rt.shape != tr.shape:
            print(f" {name}: shape mismatch runtime={None if rt is None else tuple(rt.shape)} train={tuple(tr.shape)}  FAIL")
            ok = False
            continue
        for r in compare(rt, tr, groups, args.tol):
            ok &= r["ok"]
            print(f" {name} {r['group']:17s} maxabs={r['maxabs']:.3e} nonfinite={r['nonfinite']}  {'ok' if r['ok'] else 'FAIL'}")
    print("PARITY OK" if ok else "PARITY FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
