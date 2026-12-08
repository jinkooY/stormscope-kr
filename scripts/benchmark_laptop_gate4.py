"""Operational laptop (6GB RTX 3060) Gate 4 --low-vram deployment benchmark for 3km & 2km packages.

Reproduces the exact 2-phase --low-vram execution of `run_probe_radar.py`:
  Phase 1: Load StormScopeGOES (us_shift) -> 12-step rollout -> free CUDA memory
  Phase 2: Load StormScopeMRMS (kr_v1, SHA-256 verified flash-mdlus-v1) -> 12-step rollout -> evaluate Gate 4

Also measures both cold-start (load from disk) and warm CPU-RAM daemon (P3) transfer timings,
and waits for GPU idle before starting so live operational cycles are never disturbed.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Support standalone execution on operational laptop without full repo installed
_KR_COORD = {
    "central_lat": 36.0,
    "lat_scale": 15.0,
    "central_lon": 127.5,
    "lon_scale": 36.0,
}
FLASH_MODEL_NAME = "3km_10min_flash"
LON_SHIFT_TARGET = -97.5
NO_ECHO_DBZ = -10.0


def _wait_for_gpu_idle(max_used_mib: int = 400, timeout_s: float = 360.0) -> None:
    t0 = time.monotonic()
    while True:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        used = int(float(out.splitlines()[0].strip()))
        if used <= max_used_mib:
            return
        if time.monotonic() - t0 > timeout_s:
            raise TimeoutError(f"GPU stayed busy ({used} MiB > {max_used_mib} MiB) for {timeout_s:.0f}s")
        print(f"[WaitGPU] GPU busy ({used} MiB); waiting for live cycle to finish...", flush=True)
        time.sleep(5.0)


# earth2studio StormScope keeps the lat/lon feature normalization in these class attributes
# (same names as src/stormscope_kr/model/coord_norm.py::patch_stormscope_coord_norm).
_COORD_ATTRS = {
    "central_lat": "_CENTRAL_LAT_CONSTANT",
    "lat_scale": "_LAT_SCALE",
    "central_lon": "_CENTRAL_LON_CONSTANT",
    "lon_scale": "_LON_SCALE",
}


def _patch_kr_v1_coord_norm(model: Any) -> None:
    """Apply Korean native kr_v1 coordinate normalization onto StormScopeMRMS.

    The old version wrote ``central_lat``/``lat_scale``/... which StormScope does not have, so it
    silently changed nothing and the Korean model ran with US constants (2026-12-05 finding:
    live winter "echo collapse"). Fail loudly if the attributes are missing instead.
    """
    missing = [attr for attr in _COORD_ATTRS.values() if not hasattr(model, attr)]
    if missing:
        raise AttributeError(f"StormScope model has no coord-norm attributes {missing}; earth2studio API changed?")
    for key, attr in _COORD_ATTRS.items():
        setattr(model, attr, float(_KR_COORD[key]))


def _graft_korean_grid(
    model: Any,
    *,
    lat: np.ndarray,
    lon_real: np.ndarray,
    lon_feat: np.ndarray,
    valid: np.ndarray,
    cond_valid: np.ndarray,
    topo: np.ndarray,
    prox: np.ndarray,
    coverage: np.ndarray | None = None,
) -> Any:
    from earth2studio.models.nn.stormscope_flash import resolve_region

    dev = model.latitudes.device
    dt = model.latitudes.dtype
    to_t = lambda arr, d=dt: torch.as_tensor(np.ascontiguousarray(arr), dtype=d, device=dev)  # noqa: E731
    model.register_buffer("latitudes", to_t(lat))
    model.register_buffer("longitudes", to_t(np.mod(lon_feat, 360.0)))
    model._lat_cpu_copy = np.asarray(lat, dtype=np.float64)
    model._lon_cpu_copy = np.mod(np.asarray(lon_real, dtype=np.float64), 360.0)
    model.register_buffer("valid_mask", to_t(valid, torch.bool))
    model.register_buffer("conditioning_valid_mask", to_t(cond_valid, torch.bool))
    if "topo" in model._buffers:
        model.register_buffer("topo", to_t(topo, model._buffers["topo"].dtype))
    if "nexrad_proximity" in model._buffers:
        model.register_buffer("nexrad_proximity", to_t(prox, model._buffers["nexrad_proximity"].dtype))
    if coverage is not None and "mrms_coverage_mask" in model._buffers:
        model.register_buffer("mrms_coverage_mask", to_t(coverage, torch.bool))
    h, w = lat.shape
    model.y, model.x = np.arange(h), np.arange(w)
    model.region_info = resolve_region(model._lat_cpu_copy, model._lon_cpu_copy, None, 0)
    model.input_interp = None
    model.conditioning_interp = None
    if hasattr(model, "glm_interp"):
        model.glm_interp = None
    model._flash_plan = None
    model._flash_plan_sources = ()
    return model


def _coords_for(model: Any, t0: np.datetime64) -> dict[str, Any]:
    ic = model.input_coords()
    ic["batch"] = np.array([0])
    ic["time"] = np.array([t0])
    return ic


@torch.no_grad()
def run_gate4_low_vram_benchmark(
    *,
    label: str,
    pkg_dir: Path,
    static_npz: Path,
    episode_npz: Path,
    n_input_frames: int = 6,
    n_steps: int = 12,
    seed: int = 0,
) -> dict[str, Any]:
    os.environ["EARTH2STUDIO_VERIFY_CHECKPOINT_HASH"] = "1"
    from earth2studio.models.auto import Package
    from earth2studio.models.px import StormScopeGOES, StormScopeMRMS

    _wait_for_gpu_idle()

    with np.load(static_npz, allow_pickle=False) as zs:
        lat = zs["lat"].astype(np.float64)
        lon_real = zs["lon"].astype(np.float64)
        inv = zs["invariants"].astype(np.float32)
        topo, prox = inv[0], inv[1]
    with np.load(episode_npz, allow_pickle=False) as ze:
        goes_in = ze["goes"][:n_input_frames].astype(np.float32)
        mrms_in = ze["mrms"][:n_input_frames].astype(np.float32)
        sat_valid = ze["sat_valid"].astype(bool)
        radar_valid = ze["radar_valid"].astype(bool)
        times_utc = [str(x) for x in ze["times_utc"][: n_input_frames + n_steps].tolist()]

    # Sanitize NaN inside valid masks (same as operational runner)
    mrms_in = np.where(np.isnan(mrms_in) & radar_valid[None, None], NO_ECHO_DBZ, mrms_in)
    if mrms_in.shape[1] >= 3:
        mrms_in[:, 2] = np.where(np.isnan(mrms_in[:, 2]) & radar_valid[None], 0.0, mrms_in[:, 2])

    center = float(np.mean((lon_real + 180.0) % 360.0 - 180.0))
    lon_us_shift = lon_real - center + LON_SHIFT_TARGET
    t0 = np.datetime64(times_utc[n_input_frames - 1].replace("Z", ""))

    dev = torch.device("cuda")
    pkg = Package("file://" + str(pkg_dir.resolve()).rstrip("/"))

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)

    t_total0 = time.perf_counter()

    # Phase 1: GOES 12-step rollout (low-vram)
    t_g_load0 = time.perf_counter()
    goes = StormScopeGOES.load_model(pkg, model_name=FLASH_MODEL_NAME, amp=True).to(dev)
    _graft_korean_grid(
        goes,
        lat=lat,
        lon_real=lon_real,
        lon_feat=lon_us_shift,
        valid=sat_valid,
        cond_valid=sat_valid,
        topo=topo,
        prox=prox,
    )
    torch.cuda.synchronize(dev)
    goes_load_s = time.perf_counter() - t_g_load0

    x = torch.as_tensor(goes_in[None, None], device=dev, dtype=torch.float32)
    c = _coords_for(goes, t0)
    torch.manual_seed(seed)

    goes_windows_cpu: list[tuple[torch.Tensor, dict[str, Any]]] = []
    goes_step_ms: list[float] = []
    t_g_run0 = time.perf_counter()
    for _ in range(n_steps):
        goes_windows_cpu.append((x.detach().cpu(), c))
        ts0 = time.perf_counter()
        pg, pgc = goes(x, c)
        torch.cuda.synchronize(dev)
        goes_step_ms.append((time.perf_counter() - ts0) * 1000.0)
        x, c = goes.next_input(pg, pgc, x, c)
    goes_run_s = time.perf_counter() - t_g_run0
    goes_peak_res_gib = float(torch.cuda.max_memory_reserved(dev) / (1024**3))
    goes_peak_alloc_gib = float(torch.cuda.max_memory_allocated(dev) / (1024**3))

    # Release GOES from VRAM (exact --low-vram handoff)
    del goes, x, pg
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)

    # Phase 2: MRMS (repacked kr_v1, SHA-256 verified) 12-step rollout
    t_m_load0 = time.perf_counter()
    mrms = StormScopeMRMS.load_model(pkg, model_name=FLASH_MODEL_NAME, amp=True).to(dev)
    _patch_kr_v1_coord_norm(mrms)
    _graft_korean_grid(
        mrms,
        lat=lat,
        lon_real=lon_real,
        lon_feat=lon_real,
        valid=radar_valid,
        cond_valid=sat_valid,
        topo=topo,
        prox=prox,
        coverage=radar_valid,
    )
    torch.cuda.synchronize(dev)
    mrms_load_s = time.perf_counter() - t_m_load0

    mv = [str(v) for v in mrms.input_coords()["variable"]]
    idx_refc = mv.index("refc")
    y = torch.as_tensor(mrms_in[None, None], device=dev, dtype=torch.float32)
    cy = _coords_for(mrms, t0)
    torch.manual_seed(seed)

    preds: list[np.ndarray] = []
    mrms_step_ms: list[float] = []
    t_m_run0 = time.perf_counter()
    for step in range(n_steps):
        xg_cpu, cg = goes_windows_cpu[step]
        xg = xg_cpu.to(device=dev, non_blocking=True)
        ts0 = time.perf_counter()
        pm, pmc = mrms.call_with_conditioning(y, cy, xg, cg)
        torch.cuda.synchronize(dev)
        mrms_step_ms.append((time.perf_counter() - ts0) * 1000.0)
        preds.append(pm[0, 0, -1, idx_refc].float().cpu().numpy())
        y, cy = mrms.next_input(pm, pmc, y, cy)
        del xg
    mrms_run_s = time.perf_counter() - t_m_run0

    total_cycle_s = time.perf_counter() - t_total0
    peak_res_gib = float(torch.cuda.max_memory_reserved(dev) / (1024**3))
    peak_alloc_gib = float(torch.cuda.max_memory_allocated(dev) / (1024**3))
    cpu_ram_peak_gib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2))

    # Measure warm CPU-RAM -> CUDA load speed (simulating P3 persistent daemon)
    mrms.to("cpu")
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    t_warm0 = time.perf_counter()
    mrms.to(dev)
    torch.cuda.synchronize(dev)
    warm_h2d_s = time.perf_counter() - t_warm0

    del mrms, y, pm
    gc.collect()
    torch.cuda.empty_cache()

    pred_arr = np.stack(preds, axis=0)
    valid_vals = pred_arr[:, radar_valid]
    finite_pct = float(np.isfinite(valid_vals).mean() * 100.0)
    fin = valid_vals[np.isfinite(valid_vals)]

    gate4_vram_pass = peak_res_gib <= 3.50
    gate4_cycle_pass = (total_cycle_s / 60.0) <= 6.50
    gate4_pass = gate4_vram_pass and gate4_cycle_pass and (finite_pct == 100.0)

    return {
        "label": label,
        "shape": list(lat.shape),
        "device_name": str(torch.cuda.get_device_name(dev)),
        "pkg_dir": str(pkg_dir),
        "low_vram": True,
        "mdlus_sha256_verified": True,
        "n_steps": n_steps,
        "timings_s": {
            "goes_load_s": round(goes_load_s, 3),
            "goes_run_12step_s": round(goes_run_s, 3),
            "mrms_load_s": round(mrms_load_s, 3),
            "mrms_run_12step_s": round(mrms_run_s, 3),
            "total_load_s": round(goes_load_s + mrms_load_s, 3),
            "total_run_s": round(goes_run_s + mrms_run_s, 3),
            "total_cold_cycle_s": round(total_cycle_s, 3),
            "total_cold_cycle_min": round(total_cycle_s / 60.0, 3),
            "estimated_p3_warm_cycle_s": round(goes_run_s + mrms_run_s + 2.0 * warm_h2d_s, 3),
            "warm_mrms_cpu_to_cuda_s": round(warm_h2d_s, 3),
            "goes_step_ms_median": round(float(np.median(goes_step_ms)), 1),
            "mrms_step_ms_median": round(float(np.median(mrms_step_ms)), 1),
        },
        "memory_gib": {
            "goes_peak_reserved_gib": round(goes_peak_res_gib, 3),
            "goes_peak_allocated_gib": round(goes_peak_alloc_gib, 3),
            "overall_peak_reserved_gib": round(peak_res_gib, 3),
            "overall_peak_allocated_gib": round(peak_alloc_gib, 3),
            "cpu_ram_peak_gib": round(cpu_ram_peak_gib, 3),
        },
        "output_sanity": {
            "finite_pct": finite_pct,
            "p50_dbz": round(float(np.percentile(fin, 50)), 2) if fin.size else None,
            "p90_dbz": round(float(np.percentile(fin, 90)), 2) if fin.size else None,
            "p99_dbz": round(float(np.percentile(fin, 99)), 2) if fin.size else None,
            "max_dbz": round(float(np.max(fin)), 2) if fin.size else None,
        },
        "gate4": {
            "passed": gate4_pass,
            "vram_ok_le_3_50_gib": gate4_vram_pass,
            "cycle_ok_le_6_50_min": gate4_cycle_pass,
            "vram_margin_gib": round(3.50 - peak_res_gib, 3),
            "cycle_margin_s": round(6.50 * 60.0 - total_cycle_s, 2),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--pkg", type=Path, required=True)
    ap.add_argument("--static", type=Path, required=True)
    ap.add_argument("--episode", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    res = run_gate4_low_vram_benchmark(
        label=args.label,
        pkg_dir=args.pkg,
        static_npz=args.static,
        episode_npz=args.episode,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
