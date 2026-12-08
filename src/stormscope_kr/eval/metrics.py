"""Core spatial and categorical verification metrics for StormScope-KR."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter

from stormscope_kr.contracts import GOES_VARS, NO_ECHO_DBZ
from stormscope_kr.grid import TargetGrid

DEFAULT_THRESHOLDS_DBZ: tuple[float, ...] = (20.0, 30.0, 40.0)
DEFAULT_FSS_SCALES_KM: tuple[float, ...] = (9.0, 33.0)
DEFAULT_SPECKLE_DISTANCE_KM: float = 15.0
DEFAULT_SPECKLE_ECHO_DBZ: float = 0.0
DEFAULT_SOLAR_NIGHT_COS_ZENITH: float = -0.05
DEFAULT_SOLAR_DAY_COS_ZENITH: float = 0.10
SOLAR_REGIMES: tuple[str, ...] = ("day", "twilight", "night")
DEFAULT_IR_QUANTILES: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0)
DEFAULT_IR_COLD_THRESHOLDS_K: tuple[float, ...] = (235.0, 245.0)


def to_numpy(arr: Any, dtype: Any = np.float32) -> np.ndarray:
    """Convert numpy arrays, sequences, or torch.Tensors to a numpy ndarray."""
    if hasattr(arr, "detach") and callable(arr.detach):
        arr = arr.detach()
    if hasattr(arr, "cpu") and callable(arr.cpu):
        arr = arr.cpu()
    if hasattr(arr, "numpy") and callable(arr.numpy):
        arr = arr.numpy()
    return np.asarray(arr, dtype=dtype)


def resolve_dx_m(dx_m: float | None = None, grid: TargetGrid | None = None) -> float:
    """Resolve grid spacing in meters from explicit dx_m or TargetGrid."""
    if grid is not None:
        resolved = float(grid.dx_m)
    elif dx_m is not None:
        resolved = float(dx_m)
    else:
        resolved = 3000.0
    if resolved <= 0.0:
        raise ValueError(f"dx_m must be positive, got {resolved}.")
    return resolved


def fss_window_pixels(scale_km: float, dx_m: float) -> int:
    """Convert a physical FSS neighborhood scale (km) to an odd pixel window size."""
    if scale_km <= 0.0:
        raise ValueError(f"scale_km must be positive, got {scale_km}.")
    if dx_m <= 0.0:
        raise ValueError(f"dx_m must be positive, got {dx_m}.")
    raw = (scale_km * 1000.0) / dx_m
    win = max(1, int(round(raw)))
    if win > 1 and win % 2 == 0:
        # Snap to the nearest odd window size so uniform_filter is symmetric.
        win = win + 1 if raw >= win else win - 1
    return max(1, win)


@dataclass(frozen=True)
class ContingencyCounts:
    hits: int
    misses: int
    false_alarms: int
    correct_negatives: int

    @property
    def pred_count(self) -> int:
        return self.hits + self.false_alarms

    @property
    def obs_count(self) -> int:
        return self.hits + self.misses

    @property
    def total(self) -> int:
        return self.hits + self.misses + self.false_alarms + self.correct_negatives

    def __add__(self, other: ContingencyCounts) -> ContingencyCounts:
        return ContingencyCounts(
            hits=self.hits + other.hits,
            misses=self.misses + other.misses,
            false_alarms=self.false_alarms + other.false_alarms,
            correct_negatives=self.correct_negatives + other.correct_negatives,
        )

    def to_scores(self) -> dict[str, float | int]:
        denom_csi = self.hits + self.misses + self.false_alarms
        denom_pod = self.hits + self.misses
        denom_far = self.hits + self.false_alarms
        csi = float(self.hits / denom_csi) if denom_csi > 0 else float("nan")
        pod = float(self.hits / denom_pod) if denom_pod > 0 else float("nan")
        far = float(self.false_alarms / denom_far) if denom_far > 0 else float("nan")
        bias = float(self.pred_count / self.obs_count) if self.obs_count > 0 else float("nan")
        return {
            "csi": csi,
            "pod": pod,
            "far": far,
            "frequency_bias": bias,
            "hits": self.hits,
            "misses": self.misses,
            "false_alarms": self.false_alarms,
            "correct_negatives": self.correct_negatives,
            "pred_n": self.pred_count,
            "obs_n": self.obs_count,
        }


def _sanitize_fields(
    pred: Any,
    obs: Any,
    valid_mask: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = to_numpy(pred, dtype=np.float32)
    o = to_numpy(obs, dtype=np.float32)
    if p.shape != o.shape:
        raise ValueError(f"pred shape {p.shape} != obs shape {o.shape}.")

    if valid_mask is None:
        m = np.isfinite(o)
    else:
        raw_m = to_numpy(valid_mask, dtype=bool)
        if raw_m.shape != o.shape:
            raw_m = np.broadcast_to(raw_m, o.shape)
        m = raw_m & np.isfinite(o)

    p_clean = np.where(np.isfinite(p), p, NO_ECHO_DBZ)
    return p_clean, o, m


def compute_contingency(
    pred: Any,
    obs: Any,
    threshold_dbz: float,
    valid_mask: Any | None = None,
) -> ContingencyCounts:
    """Compute binary contingency counts at a reflectivity threshold (dBZ)."""
    p, o, m = _sanitize_fields(pred, obs, valid_mask)
    pred_yes = (p >= threshold_dbz) & m
    obs_yes = (o >= threshold_dbz) & m
    hits = int(np.sum(pred_yes & obs_yes))
    misses = int(np.sum((~pred_yes) & obs_yes))
    false_alarms = int(np.sum(pred_yes & (~obs_yes)))
    correct_negatives = int(np.sum((~pred_yes) & (~obs_yes) & m))
    return ContingencyCounts(
        hits=hits,
        misses=misses,
        false_alarms=false_alarms,
        correct_negatives=correct_negatives,
    )


def compute_csi(
    pred: Any,
    obs: Any,
    threshold_dbz: float,
    valid_mask: Any | None = None,
) -> float:
    """Critical Success Index (CSI = hits / (hits + misses + false_alarms))."""
    return float(compute_contingency(pred, obs, threshold_dbz, valid_mask).to_scores()["csi"])


def compute_frequency_bias(
    pred: Any,
    obs: Any,
    threshold_dbz: float,
    valid_mask: Any | None = None,
) -> float:
    """Areal frequency bias (pred_area / obs_area) at threshold_dbz."""
    return float(
        compute_contingency(pred, obs, threshold_dbz, valid_mask).to_scores()["frequency_bias"]
    )


def _compute_fss_2d(
    pred_2d: np.ndarray,
    obs_2d: np.ndarray,
    valid_2d: np.ndarray,
    threshold_dbz: float,
    win_px: int,
) -> tuple[float, float, float]:
    """Return (fss, numerator_mse, denominator_ref) for a single 2D spatial field."""
    m = valid_2d.astype(np.float64)
    den = uniform_filter(m, size=win_px, mode="constant", cval=0.0)
    ok = den > 0.5 if win_px > 1 else valid_2d
    if not np.any(ok):
        return float("nan"), 0.0, 0.0

    p_bin = ((pred_2d >= threshold_dbz) & valid_2d).astype(np.float64)
    o_bin = ((obs_2d >= threshold_dbz) & valid_2d).astype(np.float64)

    pf = uniform_filter(p_bin, size=win_px, mode="constant", cval=0.0)
    of = uniform_filter(o_bin, size=win_px, mode="constant", cval=0.0)

    safe_den = np.where(ok, den, 1.0)
    pf_norm = pf[ok] / safe_den[ok]
    of_norm = of[ok] / safe_den[ok]

    num = float(np.sum((pf_norm - of_norm) ** 2))
    ref = float(np.sum(pf_norm**2 + of_norm**2))
    if ref <= 0.0:
        return float("nan"), num, ref
    return 1.0 - (num / ref), num, ref


def compute_fss(
    pred: Any,
    obs: Any,
    threshold_dbz: float,
    scale_km: float = 9.0,
    dx_m: float | None = None,
    grid: TargetGrid | None = None,
    valid_mask: Any | None = None,
) -> float:
    """Compute Fractions Skill Score (FSS) for 2D or batched (..., H, W) fields.

    For batched fields, returns pooled FSS: 1 - sum(MSE_f) / sum(MSE_ref).
    """
    resolved_dx = resolve_dx_m(dx_m=dx_m, grid=grid)
    win_px = fss_window_pixels(scale_km=scale_km, dx_m=resolved_dx)
    p, o, m = _sanitize_fields(pred, obs, valid_mask)
    if p.ndim < 2:
        raise ValueError(f"FSS requires at least 2D (H, W) arrays, got shape {p.shape}.")

    h, w = p.shape[-2], p.shape[-1]
    p_flat = p.reshape(-1, h, w)
    o_flat = o.reshape(-1, h, w)
    m_flat = m.reshape(-1, h, w)

    total_num = 0.0
    total_ref = 0.0
    for idx in range(p_flat.shape[0]):
        _, num, ref = _compute_fss_2d(p_flat[idx], o_flat[idx], m_flat[idx], threshold_dbz, win_px)
        total_num += num
        total_ref += ref

    if total_ref <= 0.0:
        return float("nan")
    return float(1.0 - total_num / total_ref)


@dataclass(frozen=True)
class SpuriousEchoResult:
    spurious_pixels: int
    pred_echo_pixels: int
    obs_echo_pixels: int
    valid_pixels: int
    distance_km: float
    echo_threshold_dbz: float

    @property
    def spurious_ratio(self) -> float:
        """Fraction of predicted echo pixels located > distance_km from any observed echo."""
        if self.pred_echo_pixels == 0:
            return 0.0
        return float(self.spurious_pixels / self.pred_echo_pixels)

    @property
    def domain_ratio(self) -> float:
        """Fraction of valid domain pixels that are isolated spurious echoes."""
        if self.valid_pixels == 0:
            return 0.0
        return float(self.spurious_pixels / self.valid_pixels)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["spurious_ratio"] = self.spurious_ratio
        d["domain_ratio"] = self.domain_ratio
        return d


def compute_isolated_spurious_echo(
    pred: Any,
    obs: Any,
    dx_m: float | None = None,
    grid: TargetGrid | None = None,
    valid_mask: Any | None = None,
    distance_km: float = DEFAULT_SPECKLE_DISTANCE_KM,
    echo_threshold_dbz: float = DEFAULT_SPECKLE_ECHO_DBZ,
) -> SpuriousEchoResult:
    """Count predicted echo pixels (> echo_threshold_dbz) located > distance_km from any obs echo."""
    if distance_km < 0.0:
        raise ValueError(f"distance_km must be >= 0, got {distance_km}.")
    resolved_dx = resolve_dx_m(dx_m=dx_m, grid=grid)
    p, o, m = _sanitize_fields(pred, obs, valid_mask)
    if p.ndim < 2:
        raise ValueError(f"Expected >= 2D array, got shape {p.shape}.")

    h, w = p.shape[-2], p.shape[-1]
    p_flat = p.reshape(-1, h, w)
    o_flat = o.reshape(-1, h, w)
    m_flat = m.reshape(-1, h, w)

    spurious_total = 0
    pred_echo_total = 0
    obs_echo_total = 0
    valid_total = 0
    threshold_m = distance_km * 1000.0

    for idx in range(p_flat.shape[0]):
        vm = m_flat[idx]
        pred_echo = (p_flat[idx] >= echo_threshold_dbz) & vm
        obs_echo = (o_flat[idx] >= echo_threshold_dbz) & vm
        n_pred = int(np.sum(pred_echo))
        n_obs = int(np.sum(obs_echo))
        pred_echo_total += n_pred
        obs_echo_total += n_obs
        valid_total += int(np.sum(vm))
        if n_pred == 0:
            continue
        if n_obs == 0:
            # No observed echo anywhere in this frame: all predicted echoes are > distance_km away.
            spurious_total += n_pred
            continue
        dist_m = distance_transform_edt(~obs_echo, sampling=(resolved_dx, resolved_dx))
        spurious_total += int(np.sum(pred_echo & (dist_m > threshold_m)))

    return SpuriousEchoResult(
        spurious_pixels=spurious_total,
        pred_echo_pixels=pred_echo_total,
        obs_echo_pixels=obs_echo_total,
        valid_pixels=valid_total,
        distance_km=float(distance_km),
        echo_threshold_dbz=float(echo_threshold_dbz),
    )


@dataclass(frozen=True)
class DryFalseAlarmResult:
    false_alarm_pixels: int
    valid_pixels: int
    threshold_dbz: float
    n_dry_frames: int

    @property
    def false_alarm_area_ratio(self) -> float:
        if self.valid_pixels == 0:
            return 0.0
        return float(self.false_alarm_pixels / self.valid_pixels)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["false_alarm_area_ratio"] = self.false_alarm_area_ratio
        return d


def compute_dry_false_alarm(
    pred: Any,
    obs: Any | None = None,
    valid_mask: Any | None = None,
    threshold_dbz: float = 20.0,
    dry_mask: Any | None = None,
) -> DryFalseAlarmResult:
    """Compute false-alarm area ratio (>= threshold_dbz) on dry / Hard Negative frames.

    If `dry_mask` (boolean mask over leading batch/time dims or per-episode) is omitted and
    `obs` is supplied, frames whose valid max observed reflectivity is < threshold_dbz are
    treated as dry frames. If `obs` is None, all frames are treated as dry.
    """
    p = to_numpy(pred, dtype=np.float32)
    if p.ndim < 2:
        raise ValueError(f"Expected >= 2D array, got shape {p.shape}.")
    h, w = p.shape[-2], p.shape[-1]

    if obs is not None:
        p_clean, o_clean, m = _sanitize_fields(p, obs, valid_mask)
    else:
        p_clean = np.where(np.isfinite(p), p, NO_ECHO_DBZ)
        o_clean = np.full_like(p_clean, NO_ECHO_DBZ)
        if valid_mask is None:
            m = np.ones_like(p_clean, dtype=bool)
        else:
            raw_m = to_numpy(valid_mask, dtype=bool)
            m = np.broadcast_to(raw_m, p_clean.shape) if raw_m.shape != p_clean.shape else raw_m

    lead_shape = p_clean.shape[:-2]
    p_flat = p_clean.reshape(-1, h, w)
    o_flat = o_clean.reshape(-1, h, w)
    m_flat = m.reshape(-1, h, w)
    n_frames = p_flat.shape[0]

    if dry_mask is not None:
        dm = to_numpy(dry_mask, dtype=bool)
        if dm.shape != lead_shape:
            dm = np.broadcast_to(dm, lead_shape)
        selected = dm.reshape(-1)
    elif obs is not None:
        selected = np.array(
            [
                bool(np.any(m_flat[i]) and not np.any((o_flat[i] >= threshold_dbz) & m_flat[i]))
                for i in range(n_frames)
            ],
            dtype=bool,
        )
    else:
        selected = np.ones(n_frames, dtype=bool)

    fa_total = 0
    valid_total = 0
    n_dry = int(np.sum(selected))
    for idx in np.flatnonzero(selected):
        vm = m_flat[idx]
        fa_total += int(np.sum((p_flat[idx] >= threshold_dbz) & vm))
        valid_total += int(np.sum(vm))

    return DryFalseAlarmResult(
        false_alarm_pixels=fa_total,
        valid_pixels=valid_total,
        threshold_dbz=float(threshold_dbz),
        n_dry_frames=n_dry,
    )


def evaluate_lead_series(
    pred: Any,
    obs: Any,
    valid_mask: Any | None = None,
    dx_m: float | None = None,
    grid: TargetGrid | None = None,
    lead_minutes: Sequence[int] | None = None,
    thresholds_dbz: Sequence[float] = DEFAULT_THRESHOLDS_DBZ,
    fss_scales_km: Sequence[float] = DEFAULT_FSS_SCALES_KM,
    speckle_distance_km: float = DEFAULT_SPECKLE_DISTANCE_KM,
    speckle_echo_dbz: float = DEFAULT_SPECKLE_ECHO_DBZ,
) -> dict[int, dict[str, Any]]:
    """Evaluate CSI, POD, FAR, frequency bias, FSS, and speckle per forecast lead time.

    Accepts `[T, H, W]` or `[B, T, H, W]` arrays.
    """
    p, o, m = _sanitize_fields(pred, obs, valid_mask)
    if p.ndim == 3:
        p = p[None, ...]
        o = o[None, ...]
        m = m[None, ...]
    elif p.ndim != 4:
        raise ValueError(f"Expected [T, H, W] or [B, T, H, W] arrays, got shape {p.shape}.")

    resolved_dx = resolve_dx_m(dx_m=dx_m, grid=grid)
    _, n_steps, _, _ = p.shape
    leads = list(lead_minutes) if lead_minutes is not None else [10 * (i + 1) for i in range(n_steps)]
    if len(leads) != n_steps:
        raise ValueError(f"lead_minutes length ({len(leads)}) != time steps ({n_steps}).")

    results: dict[int, dict[str, Any]] = {}
    for step_idx, lead_min in enumerate(leads):
        ps = p[:, step_idx]
        os_ = o[:, step_idx]
        ms = m[:, step_idx]

        cat_by_thr: dict[str, dict[str, float | int]] = {}
        for thr in thresholds_dbz:
            counts = compute_contingency(ps, os_, float(thr), ms)
            cat_by_thr[f"{int(thr)}"] = counts.to_scores()

        fss_by_key: dict[str, float] = {}
        for thr in (20.0, 30.0):
            if thr not in [float(t) for t in thresholds_dbz]:
                continue
            for scale_km in fss_scales_km:
                key = f"fss{int(thr)}_{int(round(scale_km))}km"
                fss_by_key[key] = compute_fss(
                    ps,
                    os_,
                    threshold_dbz=thr,
                    scale_km=float(scale_km),
                    dx_m=resolved_dx,
                    valid_mask=ms,
                )

        speckle = compute_isolated_spurious_echo(
            ps,
            os_,
            dx_m=resolved_dx,
            valid_mask=ms,
            distance_km=speckle_distance_km,
            echo_threshold_dbz=speckle_echo_dbz,
        )

        results[int(lead_min)] = {
            "lead_min": int(lead_min),
            "categorical": cat_by_thr,
            "fss": fss_by_key,
            "speckle": speckle.to_dict(),
        }
    return results


def classify_solar_regime(
    cos_zenith: float,
    *,
    night_max: float = DEFAULT_SOLAR_NIGHT_COS_ZENITH,
    day_min: float = DEFAULT_SOLAR_DAY_COS_ZENITH,
) -> str:
    """Classify a scalar mean ``cos(solar_zenith)`` into ``'day'``, ``'twilight'``, or ``'night'``.

    ``night_max=-0.05`` matches the StormScope-KR nighttime cutoff where visible channels
    (``VI004``/``VI008``) are zeroed out.
    """
    if night_max >= day_min:
        raise ValueError(f"night_max ({night_max}) must be < day_min ({day_min}).")
    val = float(cos_zenith)
    if val <= night_max:
        return "night"
    if val >= day_min:
        return "day"
    return "twilight"


def resolve_solar_regimes(
    t0_utc: Sequence[Any] | Any,
    lat: Any,
    lon: Any,
    *,
    lead_minutes: Sequence[int] | None = None,
    night_max: float = DEFAULT_SOLAR_NIGHT_COS_ZENITH,
    day_min: float = DEFAULT_SOLAR_DAY_COS_ZENITH,
) -> np.ndarray:
    """Compute ``'day'`` / ``'twilight'`` / ``'night'`` labels from UTC timestamps and grid lat/lon.

    Uses the domain mean ``cos(solar_zenith)`` via ``stormscope_kr.model.coord_norm``.
    Returns shape ``(B,)`` when ``lead_minutes`` is omitted, or ``(B, T)`` when supplied.
    """
    from stormscope_kr.model.coord_norm import _to_utc_datetime, compute_cos_zenith_grid

    if isinstance(t0_utc, (list, tuple, np.ndarray)) and not isinstance(t0_utc, np.datetime64):
        ts_list = [_to_utc_datetime(t) for t in t0_utc]
    else:
        ts_list = [_to_utc_datetime(t0_utc)]

    lat_arr = to_numpy(lat, dtype=np.float64)
    lon_arr = to_numpy(lon, dtype=np.float64)
    center_lat = np.asarray([[float(np.nanmean(lat_arr))]], dtype=np.float64)
    center_lon = np.asarray([[float(np.nanmean(lon_arr))]], dtype=np.float64)

    if lead_minutes is None:
        labels = [
            classify_solar_regime(
                float(compute_cos_zenith_grid(dt, center_lon, center_lat).mean()),
                night_max=night_max,
                day_min=day_min,
            )
            for dt in ts_list
        ]
        return np.asarray(labels, dtype=object)

    out = np.empty((len(ts_list), len(lead_minutes)), dtype=object)
    for b_idx, dt in enumerate(ts_list):
        for t_idx, lm in enumerate(lead_minutes):
            dt_lead = dt + timedelta(minutes=int(lm))
            cz = float(compute_cos_zenith_grid(dt_lead, center_lon, center_lat).mean())
            out[b_idx, t_idx] = classify_solar_regime(cz, night_max=night_max, day_min=day_min)
    return out


def compute_ir_cold_tail_stats(
    pred_ir: Any,
    obs_ir: Any,
    valid_mask: Any | None = None,
    *,
    quantiles: Sequence[float] = DEFAULT_IR_QUANTILES,
    cold_thresholds_k: Sequence[float] = DEFAULT_IR_COLD_THRESHOLDS_K,
) -> dict[str, Any]:
    """Compute IR105 cold-tail quantiles (p1/p2/p5/p10) and cold-pixel fractions (<235K/<245K).

    Directly targets daytime autoregressive cold-tail overcooling bias where global MAE looks
    benign while the cold cloud-top tail drifts colder across forecast leads.
    """
    p = to_numpy(pred_ir, dtype=np.float32)
    o = to_numpy(obs_ir, dtype=np.float32)
    if p.shape != o.shape:
        raise ValueError(f"pred_ir shape {p.shape} != obs_ir shape {o.shape}.")

    if valid_mask is None:
        m = np.isfinite(p) & np.isfinite(o)
    else:
        raw_m = to_numpy(valid_mask, dtype=bool)
        if raw_m.shape != o.shape:
            raw_m = np.broadcast_to(raw_m, o.shape)
        m = raw_m & np.isfinite(p) & np.isfinite(o)

    n_valid = int(np.sum(m))
    q_dict: dict[str, dict[str, float]] = {}
    cold_dict: dict[str, dict[str, float]] = {}

    if n_valid == 0:
        for q in quantiles:
            q_key = f"p{int(q) if float(q).is_integer() else q}"
            q_dict[q_key] = {"pred": float("nan"), "obs": float("nan"), "delta": float("nan")}
        for thr in cold_thresholds_k:
            t_key = f"lt_{int(thr) if float(thr).is_integer() else thr}k"
            cold_dict[t_key] = {
                "pred_frac": float("nan"),
                "obs_frac": float("nan"),
                "delta_frac": float("nan"),
                "ratio": float("nan"),
            }
        return {
            "n_valid": 0,
            "mae": float("nan"),
            "bias": float("nan"),
            "rmse": float("nan"),
            "quantiles": q_dict,
            "cold_fractions": cold_dict,
        }

    pv = p[m].astype(np.float64, copy=False)
    ov = o[m].astype(np.float64, copy=False)
    diff = pv - ov

    q_vals = [float(q) for q in quantiles]
    p_qs = np.percentile(pv, q_vals)
    o_qs = np.percentile(ov, q_vals)
    for q, pq, oq in zip(q_vals, p_qs, o_qs):
        q_key = f"p{int(q) if q.is_integer() else q}"
        q_dict[q_key] = {
            "pred": float(pq),
            "obs": float(oq),
            "delta": float(pq - oq),
        }

    for thr in cold_thresholds_k:
        t_val = float(thr)
        t_key = f"lt_{int(t_val) if t_val.is_integer() else t_val}k"
        p_frac = float(np.mean(pv < t_val))
        o_frac = float(np.mean(ov < t_val))
        ratio = float(p_frac / o_frac) if o_frac > 0.0 else float("nan")
        cold_dict[t_key] = {
            "pred_frac": p_frac,
            "obs_frac": o_frac,
            "delta_frac": float(p_frac - o_frac),
            "ratio": ratio,
        }

    return {
        "n_valid": n_valid,
        "mae": float(np.mean(np.abs(diff))),
        "bias": float(np.mean(diff)),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "quantiles": q_dict,
        "cold_fractions": cold_dict,
    }


def _normalize_solar_regime_array(
    solar_regimes: Sequence[Any] | np.ndarray,
    batch_size: int,
    n_steps: int,
) -> np.ndarray:
    arr = np.asarray(solar_regimes, dtype=object)
    if arr.ndim == 1:
        if arr.shape[0] != batch_size:
            raise ValueError(f"solar_regimes length {arr.shape[0]} != batch size {batch_size}.")
        return np.broadcast_to(arr[:, None], (batch_size, n_steps))
    if arr.ndim == 2:
        if arr.shape != (batch_size, n_steps):
            raise ValueError(
                f"solar_regimes shape {arr.shape} != expected ({batch_size}, {n_steps})."
            )
        return arr
    raise ValueError(f"Expected 1D [B] or 2D [B, T] solar_regimes, got shape {arr.shape}.")


def evaluate_lead_series_by_solar_regime(
    pred: Any,
    obs: Any,
    solar_regimes: Sequence[Any] | np.ndarray,
    *,
    valid_mask: Any | None = None,
    dx_m: float | None = None,
    grid: TargetGrid | None = None,
    lead_minutes: Sequence[int] | None = None,
    thresholds_dbz: Sequence[float] = DEFAULT_THRESHOLDS_DBZ,
    fss_scales_km: Sequence[float] = DEFAULT_FSS_SCALES_KM,
    speckle_distance_km: float = DEFAULT_SPECKLE_DISTANCE_KM,
    speckle_echo_dbz: float = DEFAULT_SPECKLE_ECHO_DBZ,
) -> dict[str, Any]:
    """Stratify radar ``evaluate_lead_series`` scores by solar regime (day / twilight / night)."""
    p, o, m = _sanitize_fields(pred, obs, valid_mask)
    if p.ndim == 3:
        p = p[None, ...]
        o = o[None, ...]
        m = m[None, ...]
    elif p.ndim != 4:
        raise ValueError(f"Expected [T, H, W] or [B, T, H, W] arrays, got shape {p.shape}.")

    b_count, n_steps, _, _ = p.shape
    reg_2d = _normalize_solar_regime_array(solar_regimes, b_count, n_steps)
    leads = list(lead_minutes) if lead_minutes is not None else [10 * (i + 1) for i in range(n_steps)]

    out: dict[str, Any] = {}
    for regime in SOLAR_REGIMES:
        regime_leads: dict[int, dict[str, Any]] = {}
        total_frames = 0
        for step_idx, lead_min in enumerate(leads):
            idx = np.flatnonzero(reg_2d[:, step_idx] == regime)
            if idx.size == 0:
                continue
            total_frames += int(idx.size)
            step_res = evaluate_lead_series(
                p[idx, step_idx : step_idx + 1],
                o[idx, step_idx : step_idx + 1],
                valid_mask=m[idx, step_idx : step_idx + 1],
                dx_m=dx_m,
                grid=grid,
                lead_minutes=[int(lead_min)],
                thresholds_dbz=thresholds_dbz,
                fss_scales_km=fss_scales_km,
                speckle_distance_km=speckle_distance_km,
                speckle_echo_dbz=speckle_echo_dbz,
            )
            row = step_res[int(lead_min)]
            row["n_samples"] = int(idx.size)
            regime_leads[int(lead_min)] = row
        out[regime] = {
            "n_frames": total_frames,
            "leads": regime_leads,
        }
    return out


def evaluate_satellite_lead_series(
    pred: Any,
    obs: Any,
    *,
    valid_mask: Any | None = None,
    channel_names: Sequence[str] | None = None,
    ir_channel: str = "abi13c",
    lead_minutes: Sequence[int] | None = None,
    solar_regimes: Sequence[Any] | np.ndarray | None = None,
    quantiles: Sequence[float] = DEFAULT_IR_QUANTILES,
    cold_thresholds_k: Sequence[float] = DEFAULT_IR_COLD_THRESHOLDS_K,
) -> dict[str, Any]:
    """Evaluate satellite predictions per channel and IR105 cold-tail distribution by lead time.

    Accepts:
    - Multi-channel ``[T, C, H, W]`` or ``[B, T, C, H, W]``
    - Single-channel IR105 ``[T, H, W]`` or ``[B, T, H, W]``

    When ``solar_regimes`` (``[B]`` or ``[B, T]`` of ``'day'|'twilight'|'night'``) is provided,
    also returns per-regime stratified metrics under ``by_solar_regime``.
    """
    p = to_numpy(pred, dtype=np.float32)
    o = to_numpy(obs, dtype=np.float32)
    if p.shape != o.shape:
        raise ValueError(f"pred shape {p.shape} != obs shape {o.shape}.")

    if p.ndim == 3:
        # [T, H, W] -> [1, T, 1, H, W]
        p = p[None, :, None, :, :]
        o = o[None, :, None, :, :]
        single_channel = True
    elif p.ndim == 4:
        # Ambiguous between [B, T, H, W] and [T, C, H, W]: resolve using channel_names or shape.
        if channel_names is not None and len(channel_names) == p.shape[1]:
            p = p[None, ...]
            o = o[None, ...]
            single_channel = False
        elif channel_names is None and p.shape[1] == len(GOES_VARS) and (
            lead_minutes is None or len(lead_minutes) == p.shape[0]
        ):
            p = p[None, ...]
            o = o[None, ...]
            single_channel = False
        else:
            p = p[:, :, None, :, :]
            o = o[:, :, None, :, :]
            single_channel = True
    elif p.ndim == 5:
        single_channel = False
    else:
        raise ValueError(
            f"Expected 3D/4D/5D satellite arrays ([T,H,W], [B,T,H,W], [T,C,H,W], or [B,T,C,H,W]), "
            f"got shape {p.shape}."
        )

    b_count, n_steps, n_channels, h, w = p.shape
    if channel_names is not None:
        ch_names = [str(c) for c in channel_names]
        if len(ch_names) != n_channels:
            raise ValueError(f"channel_names length ({len(ch_names)}) != C ({n_channels}).")
    elif n_channels == len(GOES_VARS):
        ch_names = list(GOES_VARS)
    elif single_channel and n_channels == 1:
        ch_names = [ir_channel]
    else:
        ch_names = [f"ch{i}" for i in range(n_channels)]

    if ir_channel in ch_names:
        ir_idx: int | None = ch_names.index(ir_channel)
    elif "IR105" in ch_names:
        ir_idx = ch_names.index("IR105")
    elif "ir105" in ch_names:
        ir_idx = ch_names.index("ir105")
    elif n_channels == 1:
        ir_idx = 0
    else:
        ir_idx = None

    if valid_mask is None:
        vm = np.ones((b_count, n_steps, h, w), dtype=bool)
    else:
        raw_m = to_numpy(valid_mask, dtype=bool)
        if raw_m.ndim == 2:
            vm = np.broadcast_to(raw_m[None, None, :, :], (b_count, n_steps, h, w))
        elif raw_m.ndim == 3:
            if raw_m.shape[0] == b_count and raw_m.shape[1:] == (h, w):
                vm = np.broadcast_to(raw_m[:, None, :, :], (b_count, n_steps, h, w))
            else:
                vm = np.broadcast_to(raw_m[None, :, :, :], (b_count, n_steps, h, w))
        elif raw_m.ndim == 4:
            vm = raw_m
        else:
            raise ValueError(f"Unsupported valid_mask shape {raw_m.shape} for satellite evaluation.")

    leads = list(lead_minutes) if lead_minutes is not None else [10 * (i + 1) for i in range(n_steps)]
    if len(leads) != n_steps:
        raise ValueError(f"lead_minutes length ({len(leads)}) != time steps ({n_steps}).")

    def _score_subset(step_idx: int, batch_indices: np.ndarray) -> dict[str, Any]:
        ps = p[batch_indices, step_idx]  # [N, C, H, W]
        os_ = o[batch_indices, step_idx]
        ms = vm[batch_indices, step_idx]  # [N, H, W]

        ch_scores: dict[str, dict[str, float | int]] = {}
        for c_idx, c_name in enumerate(ch_names):
            pc = ps[:, c_idx]
            oc = os_[:, c_idx]
            valid_c = ms & np.isfinite(pc) & np.isfinite(oc)
            n_val = int(np.sum(valid_c))
            if n_val == 0:
                ch_scores[c_name] = {
                    "mae": float("nan"),
                    "bias": float("nan"),
                    "rmse": float("nan"),
                    "n_valid": 0,
                }
            else:
                diff = pc[valid_c].astype(np.float64) - oc[valid_c].astype(np.float64)
                ch_scores[c_name] = {
                    "mae": float(np.mean(np.abs(diff))),
                    "bias": float(np.mean(diff)),
                    "rmse": float(np.sqrt(np.mean(diff * diff))),
                    "n_valid": n_val,
                }

        row: dict[str, Any] = {
            "lead_min": int(leads[step_idx]),
            "n_samples": int(batch_indices.size),
            "channels": ch_scores,
        }
        if ir_idx is not None:
            row["ir_cold_tail"] = compute_ir_cold_tail_stats(
                ps[:, ir_idx],
                os_[:, ir_idx],
                valid_mask=ms,
                quantiles=quantiles,
                cold_thresholds_k=cold_thresholds_k,
            )
        return row

    all_idx = np.arange(b_count, dtype=np.int64)
    overall_leads = {int(leads[s]): _score_subset(s, all_idx) for s in range(n_steps)}

    result: dict[str, Any] = {
        "channel_names": ch_names,
        "ir_channel": ch_names[ir_idx] if ir_idx is not None else None,
        "leads": overall_leads,
    }

    if solar_regimes is not None:
        reg_2d = _normalize_solar_regime_array(solar_regimes, b_count, n_steps)
        by_regime: dict[str, Any] = {}
        for regime in SOLAR_REGIMES:
            r_leads: dict[int, dict[str, Any]] = {}
            total_frames = 0
            for s, lm in enumerate(leads):
                idx = np.flatnonzero(reg_2d[:, s] == regime)
                if idx.size == 0:
                    continue
                total_frames += int(idx.size)
                r_leads[int(lm)] = _score_subset(s, idx)
            by_regime[regime] = {
                "n_frames": total_frames,
                "leads": r_leads,
            }
        result["by_solar_regime"] = by_regime

    return result
