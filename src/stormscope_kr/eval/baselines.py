"""Persistence, Lagrangian advection baselines, and comparative skill evaluation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter

from stormscope_kr.contracts import NO_ECHO_DBZ
from stormscope_kr.eval.metrics import (
    DEFAULT_FSS_SCALES_KM,
    DEFAULT_THRESHOLDS_DBZ,
    evaluate_lead_series,
    resolve_dx_m,
    to_numpy,
)
from stormscope_kr.grid import TargetGrid

ZR_A_DEFAULT: float = 200.0
ZR_B_DEFAULT: float = 1.6


def dbz_to_rain_rate(
    dbz: np.ndarray,
    a: float = ZR_A_DEFAULT,
    b: float = ZR_B_DEFAULT,
    no_echo_dbz: float = NO_ECHO_DBZ,
) -> np.ndarray:
    """Convert radar reflectivity (dBZ) to rain rate (mm/h) via Z = a * R^b."""
    arr = np.asarray(dbz, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > no_echo_dbz)
    out = np.zeros_like(arr, dtype=np.float32)
    z_lin = np.power(10.0, np.clip(np.where(valid, arr, no_echo_dbz), -30.0, 80.0) / 10.0)
    rain = np.power(z_lin / a, 1.0 / b)
    out[valid] = rain[valid].astype(np.float32)
    return out


def rain_rate_to_dbz(
    rain_mmh: np.ndarray,
    a: float = ZR_A_DEFAULT,
    b: float = ZR_B_DEFAULT,
    no_echo_dbz: float = NO_ECHO_DBZ,
) -> np.ndarray:
    """Convert rain rate (mm/h) back to reflectivity (dBZ), flooring weak/zero echoes."""
    r = np.asarray(rain_mmh, dtype=np.float32)
    min_rain = ((10.0 ** (no_echo_dbz / 10.0)) / a) ** (1.0 / b)
    pos = np.isfinite(r) & (r > min_rain)
    out = np.full(r.shape, no_echo_dbz, dtype=np.float32)
    if np.any(pos):
        z = a * np.power(r[pos], b)
        dbz = 10.0 * np.log10(np.maximum(z, 1e-12))
        out[pos] = np.maximum(dbz, no_echo_dbz).astype(np.float32)
    return out


def quantile_map_to_reference(
    field: Any,
    reference_field: Any,
    valid_mask: Any | None = None,
) -> np.ndarray:
    """Quantile-map `field` values inside `valid_mask` to `reference_field` distribution."""
    f = to_numpy(field, dtype=np.float32).copy()
    ref = to_numpy(reference_field, dtype=np.float32)
    if valid_mask is None:
        m = np.isfinite(f) & np.isfinite(ref)
    else:
        m = to_numpy(valid_mask, dtype=bool) & np.isfinite(f) & np.isfinite(ref)
    if not np.any(m):
        return f
    ref_sorted = np.sort(ref[m])
    vals = f[m]
    order = np.argsort(vals, kind="stable")
    q = (np.arange(vals.size, dtype=np.float64) + 0.5) / vals.size
    rq = (np.arange(ref_sorted.size, dtype=np.float64) + 0.5) / ref_sorted.size
    mapped = np.empty_like(vals)
    mapped[order] = np.interp(q, rq, ref_sorted).astype(np.float32)
    f[m] = mapped
    return f


def _reduce_spatial_mask(valid_mask: Any | None, batched: bool, b_count: int = 1) -> np.ndarray | None:
    """Reduce a 2D/3D/4D valid_mask to [H, W] or [B, H, W] for history-based baselines."""
    if valid_mask is None:
        return None
    vm = to_numpy(valid_mask, dtype=bool)
    if vm.ndim == 2:
        return vm
    if vm.ndim == 3:
        if batched and vm.shape[0] == b_count:
            return vm
        return np.all(vm, axis=0)
    if vm.ndim == 4:
        return np.all(vm, axis=1)
    raise ValueError(f"Unsupported valid_mask shape {vm.shape}.")


def persistence_forecast(
    obs_history: Any,
    n_steps: int = 12,
    valid_mask: Any | None = None,
) -> np.ndarray:
    """Eulerian Persistence baseline: repeat latest observed frame for `n_steps` leads.

    Accepts `[H, W]`, `[T_in, H, W]`, or `[B, T_in, H, W]`.
    Returns `[n_steps, H, W]` (for 2D/3D input) or `[B, n_steps, H, W]` (for 4D input).
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}.")
    hist = to_numpy(obs_history, dtype=np.float32)
    if hist.ndim == 2:
        t0 = hist
        batched = False
    elif hist.ndim == 3:
        t0 = hist[-1]
        batched = False
    elif hist.ndim == 4:
        t0 = hist[:, -1]
        batched = True
    else:
        raise ValueError(f"Expected 2D/3D/4D obs_history, got shape {hist.shape}.")

    clean = np.where(np.isfinite(t0), t0, NO_ECHO_DBZ).astype(np.float32)
    out = (
        np.repeat(clean[:, None, :, :], n_steps, axis=1)
        if batched
        else np.repeat(clean[None, :, :], n_steps, axis=0)
    )
    if valid_mask is not None:
        vm = to_numpy(valid_mask, dtype=bool)
        if batched and vm.ndim == 3 and vm.shape[0] == clean.shape[0]:
            vm = vm[:, None, :, :]
        if vm.shape != out.shape:
            vm = np.broadcast_to(vm, out.shape)
        out = np.where(vm, out, NO_ECHO_DBZ)
    return out


def _parabolic_subpixel(c_minus: float, c_zero: float, c_plus: float) -> float:
    denom = c_minus - 2.0 * c_zero + c_plus
    if abs(denom) < 1e-12:
        return 0.0
    delta = 0.5 * (c_minus - c_plus) / denom
    return float(np.clip(delta, -0.5, 0.5))


def _estimate_pair_cross_corr(
    f0: np.ndarray,
    f1: np.ndarray,
    max_shift_px: int,
) -> tuple[float, float]:
    e0 = float(np.sum(f0 * f0))
    e1 = float(np.sum(f1 * f1))
    if e0 <= 1e-9 or e1 <= 1e-9:
        return 0.0, 0.0

    h, w = f0.shape
    pad_h = h + 2 * max_shift_px
    pad_w = w + 2 * max_shift_px
    p0 = np.zeros((pad_h, pad_w), dtype=np.float64)
    p1 = np.zeros((pad_h, pad_w), dtype=np.float64)
    p0[:h, :w] = f0
    p1[:h, :w] = f1

    cc = np.fft.ifft2(np.conj(np.fft.fft2(p0)) * np.fft.fft2(p1)).real
    cc_shift = np.fft.fftshift(cc)
    cy, cx = pad_h // 2, pad_w // 2
    sy0 = max(0, cy - max_shift_px)
    sy1 = min(pad_h, cy + max_shift_px + 1)
    sx0 = max(0, cx - max_shift_px)
    sx1 = min(pad_w, cx + max_shift_px + 1)
    window = cc_shift[sy0:sy1, sx0:sx1]
    iy, ix = np.unravel_index(int(np.argmax(window)), window.shape)

    dy = float((sy0 + iy) - cy)
    dx = float((sx0 + ix) - cx)
    if 0 < iy < window.shape[0] - 1:
        dy += _parabolic_subpixel(
            float(window[iy - 1, ix]), float(window[iy, ix]), float(window[iy + 1, ix])
        )
    if 0 < ix < window.shape[1] - 1:
        dx += _parabolic_subpixel(
            float(window[iy, ix - 1]), float(window[iy, ix]), float(window[iy, ix + 1])
        )
    return dy, dx


def _lucas_kanade_dense(
    f0: np.ndarray,
    f1: np.ndarray,
    win_size: int = 15,
    reg_eps: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-scale dense Lucas-Kanade optical flow returning (vy, vx) in px/frame."""
    iy, ix = np.gradient(0.5 * (f0 + f1))
    it = f1 - f0

    ixx = uniform_filter(ix * ix, size=win_size, mode="nearest")
    iyy = uniform_filter(iy * iy, size=win_size, mode="nearest")
    ixy = uniform_filter(ix * iy, size=win_size, mode="nearest")
    ixt = uniform_filter(ix * it, size=win_size, mode="nearest")
    iyt = uniform_filter(iy * it, size=win_size, mode="nearest")

    a11 = ixx + reg_eps
    a22 = iyy + reg_eps
    det = a11 * a22 - ixy * ixy
    safe_det = np.where(np.abs(det) > 1e-12, det, 1.0)
    vx = np.where(np.abs(det) > 1e-12, (-a22 * ixt + ixy * iyt) / safe_det, 0.0)
    vy = np.where(np.abs(det) > 1e-12, (ixy * ixt - a11 * iyt) / safe_det, 0.0)
    return vy.astype(np.float32), vx.astype(np.float32)


def estimate_motion_field(
    obs_history: Any,
    valid_mask: Any | None = None,
    dx_m: float = 3000.0,
    cadence_min: float = 10.0,
    method: str = "cross_corr",
    max_speed_kmh: float = 150.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate per-pixel motion (vy, vx) in pixels per forecast step from `obs_history` [T_in, H, W]."""
    hist = to_numpy(obs_history, dtype=np.float32)
    if hist.ndim != 3:
        raise ValueError(f"Expected 3D [T_in, H, W] obs_history, got shape {hist.shape}.")
    t_in, h, w = hist.shape
    if t_in < 2:
        return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)

    if valid_mask is None:
        vm = np.all(np.isfinite(hist), axis=0)
    else:
        vm = to_numpy(valid_mask, dtype=bool)

    max_shift_m = (max_speed_kmh * 1000.0 / 60.0) * cadence_min
    max_shift_px = max(1, int(np.ceil(max_shift_m / dx_m)))

    # Use up to the most recent 3 frames for smooth velocity estimation.
    recent = hist[-min(t_in, 3) :]
    signals = [
        np.where(np.isfinite(frame) & vm, np.maximum(0.0, frame - NO_ECHO_DBZ), 0.0).astype(
            np.float64
        )
        for frame in recent
    ]

    if method == "cross_corr":
        dys: list[float] = []
        dxs: list[float] = []
        weights: list[float] = []
        for idx in range(len(signals) - 1):
            s0 = gaussian_filter(signals[idx], sigma=1.0)
            s1 = gaussian_filter(signals[idx + 1], sigma=1.0)
            dy, dx = _estimate_pair_cross_corr(s0, s1, max_shift_px=max_shift_px)
            energy = float(min(np.sum(s0 * s0), np.sum(s1 * s1)))
            if energy > 1e-6:
                dys.append(dy)
                dxs.append(dx)
                weights.append(float(idx + 1))
        if not dys:
            return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)
        w_arr = np.asarray(weights, dtype=np.float64)
        mean_dy = float(np.sum(np.asarray(dys) * w_arr) / np.sum(w_arr))
        mean_dx = float(np.sum(np.asarray(dxs) * w_arr) / np.sum(w_arr))
        vy = np.full((h, w), mean_dy, dtype=np.float32)
        vx = np.full((h, w), mean_dx, dtype=np.float32)
        return vy, vx

    if method == "optical_flow":
        s0 = gaussian_filter(signals[-2], sigma=1.5)
        s1 = gaussian_filter(signals[-1], sigma=1.5)
        # Initialize with coarse global cross-correlation so large displacements stay within LK aperture.
        dy0, dx0 = _estimate_pair_cross_corr(s0, s1, max_shift_px=max_shift_px)
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        s0_warped = map_coordinates(s0, [yy - dy0, xx - dx0], order=1, mode="constant", cval=0.0)
        dvy, dvx = _lucas_kanade_dense(s0_warped, s1, win_size=max(9, int(round(27000.0 / dx_m)) | 1))
        active = (s1 > 0.5) | (s0_warped > 0.5)
        vy = np.where(active, dy0 + dvy, dy0).astype(np.float32)
        vx = np.where(active, dx0 + dvx, dx0).astype(np.float32)
        vy = gaussian_filter(vy, sigma=2.0).astype(np.float32)
        vx = gaussian_filter(vx, sigma=2.0).astype(np.float32)
        vy = np.clip(vy, -max_shift_px, max_shift_px)
        vx = np.clip(vx, -max_shift_px, max_shift_px)
        return vy, vx

    raise ValueError(f"Unknown advection motion method {method!r}; expected 'cross_corr' or 'optical_flow'.")


def semi_lagrangian_advect(
    initial_dbz: np.ndarray,
    vy: np.ndarray | float,
    vx: np.ndarray | float,
    n_steps: int = 12,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Semi-Lagrangian backward advection of `initial_dbz` [H, W] across `n_steps`."""
    t0 = np.where(np.isfinite(initial_dbz), initial_dbz, NO_ECHO_DBZ).astype(np.float32)
    h, w = t0.shape
    vy_arr = np.broadcast_to(np.asarray(vy, dtype=np.float32), (h, w))
    vx_arr = np.broadcast_to(np.asarray(vx, dtype=np.float32), (h, w))

    rain0 = dbz_to_rain_rate(t0)
    if valid_mask is not None:
        rain0 = np.where(valid_mask, rain0, 0.0)

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    out = np.empty((n_steps, h, w), dtype=np.float32)

    is_constant = bool(np.all(vy_arr == vy_arr.flat[0]) and np.all(vx_arr == vx_arr.flat[0]))
    if is_constant:
        c_vy = float(vy_arr.flat[0])
        c_vx = float(vx_arr.flat[0])
        for step in range(1, n_steps + 1):
            src_y = yy - step * c_vy
            src_x = xx - step * c_vx
            r_adv = map_coordinates(rain0, [src_y, src_x], order=1, mode="constant", cval=0.0)
            dbz_adv = rain_rate_to_dbz(r_adv)
            if valid_mask is not None:
                dbz_adv = np.where(valid_mask, dbz_adv, NO_ECHO_DBZ)
            out[step - 1] = dbz_adv
        return out

    # Spatially varying velocity: iterative RK2 midpoint backward trajectory.
    cur_y = yy.copy()
    cur_x = xx.copy()
    for step in range(1, n_steps + 1):
        v_y1 = map_coordinates(vy_arr, [cur_y, cur_x], order=1, mode="nearest")
        v_x1 = map_coordinates(vx_arr, [cur_y, cur_x], order=1, mode="nearest")
        mid_y = cur_y - 0.5 * v_y1
        mid_x = cur_x - 0.5 * v_x1
        v_y_mid = map_coordinates(vy_arr, [mid_y, mid_x], order=1, mode="nearest")
        v_x_mid = map_coordinates(vx_arr, [mid_y, mid_x], order=1, mode="nearest")
        cur_y = cur_y - v_y_mid
        cur_x = cur_x - v_x_mid
        r_adv = map_coordinates(rain0, [cur_y, cur_x], order=1, mode="constant", cval=0.0)
        dbz_adv = rain_rate_to_dbz(r_adv)
        if valid_mask is not None:
            dbz_adv = np.where(valid_mask, dbz_adv, NO_ECHO_DBZ)
        out[step - 1] = dbz_adv
    return out


def advection_forecast(
    obs_history: Any,
    n_steps: int = 12,
    valid_mask: Any | None = None,
    dx_m: float | None = None,
    grid: TargetGrid | None = None,
    cadence_min: float = 10.0,
    method: str = "cross_corr",
    max_speed_kmh: float = 150.0,
) -> np.ndarray:
    """Simple Lagrangian Advection baseline from reflectivity history.

    Accepts `[T_in, H, W]` or `[B, T_in, H, W]`.
    Returns `[n_steps, H, W]` or `[B, n_steps, H, W]`.
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}.")
    hist = to_numpy(obs_history, dtype=np.float32)
    resolved_dx = resolve_dx_m(dx_m=dx_m, grid=grid)

    if hist.ndim == 3:
        vm = _reduce_spatial_mask(valid_mask, batched=False)
        vy, vx = estimate_motion_field(
            hist,
            valid_mask=vm,
            dx_m=resolved_dx,
            cadence_min=cadence_min,
            method=method,
            max_speed_kmh=max_speed_kmh,
        )
        return semi_lagrangian_advect(hist[-1], vy, vx, n_steps=n_steps, valid_mask=vm)

    if hist.ndim == 4:
        b = hist.shape[0]
        h, w = hist.shape[-2], hist.shape[-1]
        vm_all = _reduce_spatial_mask(valid_mask, batched=True, b_count=b)
        out = np.empty((b, n_steps, h, w), dtype=np.float32)
        for i in range(b):
            vm_i = (
                None
                if vm_all is None
                else (vm_all[i] if vm_all.ndim == 3 else vm_all)
            )
            vy, vx = estimate_motion_field(
                hist[i],
                valid_mask=vm_i,
                dx_m=resolved_dx,
                cadence_min=cadence_min,
                method=method,
                max_speed_kmh=max_speed_kmh,
            )
            out[i] = semi_lagrangian_advect(hist[i, -1], vy, vx, n_steps=n_steps, valid_mask=vm_i)
        return out

    raise ValueError(f"Expected [T_in, H, W] or [B, T_in, H, W] obs_history, got shape {hist.shape}.")


def compare_baselines(
    pred_raw: Any,
    obs: Any,
    obs_history: Any | None = None,
    baselines: Mapping[str, Any] | None = None,
    valid_mask: Any | None = None,
    dx_m: float | None = None,
    grid: TargetGrid | None = None,
    lead_minutes: Sequence[int] | None = None,
    thresholds_dbz: Sequence[float] = DEFAULT_THRESHOLDS_DBZ,
    fss_scales_km: Sequence[float] = DEFAULT_FSS_SCALES_KM,
    advection_method: str = "cross_corr",
) -> dict[str, Any]:
    """Compare candidate `raw` model forecast against Persistence, Advection, and optional baselines."""
    p_raw = to_numpy(pred_raw, dtype=np.float32)
    o = to_numpy(obs, dtype=np.float32)
    if p_raw.shape != o.shape:
        raise ValueError(f"pred_raw shape {p_raw.shape} != obs shape {o.shape}.")
    if p_raw.ndim not in (3, 4):
        raise ValueError(f"Expected [T, H, W] or [B, T, H, W] arrays, got {p_raw.shape}.")

    resolved_dx = resolve_dx_m(dx_m=dx_m, grid=grid)
    n_steps = p_raw.shape[-3]
    leads = list(lead_minutes) if lead_minutes is not None else [10 * (i + 1) for i in range(n_steps)]

    baseline_preds: dict[str, np.ndarray] = {}
    if baselines:
        for name, arr in baselines.items():
            if arr is not None:
                baseline_preds[str(name)] = to_numpy(arr, dtype=np.float32)

    if obs_history is not None:
        hist = to_numpy(obs_history, dtype=np.float32)
        if "persistence" not in baseline_preds:
            baseline_preds["persistence"] = persistence_forecast(
                hist, n_steps=n_steps, valid_mask=valid_mask
            )
        if "advection" not in baseline_preds:
            cadence_min = float(leads[0]) if len(leads) >= 1 else 10.0
            baseline_preds["advection"] = advection_forecast(
                hist,
                n_steps=n_steps,
                valid_mask=valid_mask,
                dx_m=resolved_dx,
                cadence_min=cadence_min,
                method=advection_method,
            )

    models_series: dict[str, dict[int, dict[str, Any]]] = {
        "candidate_raw": evaluate_lead_series(
            p_raw,
            o,
            valid_mask=valid_mask,
            dx_m=resolved_dx,
            lead_minutes=leads,
            thresholds_dbz=thresholds_dbz,
            fss_scales_km=fss_scales_km,
        )
    }
    for name, b_pred in baseline_preds.items():
        models_series[name] = evaluate_lead_series(
            b_pred,
            o,
            valid_mask=valid_mask,
            dx_m=resolved_dx,
            lead_minutes=leads,
            thresholds_dbz=thresholds_dbz,
            fss_scales_km=fss_scales_km,
        )

    deltas_vs_baselines: dict[str, dict[int, dict[str, float]]] = {}
    cand_series = models_series["candidate_raw"]
    for b_name, b_series in models_series.items():
        if b_name == "candidate_raw":
            continue
        per_lead: dict[int, dict[str, float]] = {}
        for lead_min in leads:
            c_row = cand_series[lead_min]
            b_row = b_series[lead_min]
            d: dict[str, float] = {}
            for thr_key, c_cat in c_row["categorical"].items():
                d[f"delta_csi_{thr_key}"] = float(c_cat["csi"] - b_row["categorical"][thr_key]["csi"])
            for fss_key, c_val in c_row["fss"].items():
                d[f"delta_{fss_key}"] = float(c_val - b_row["fss"][fss_key])
            per_lead[lead_min] = d
        deltas_vs_baselines[b_name] = per_lead

    return {
        "leads": leads,
        "dx_m": resolved_dx,
        "models": models_series,
        "deltas_vs_baselines": deltas_vs_baselines,
    }
