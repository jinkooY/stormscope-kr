"""Korean native coordinate normalization, solar zenith features, and MRMS conditioning."""

from __future__ import annotations

import math
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_COS_ZENITH_CACHE: "OrderedDict[tuple[str, tuple[int, int], float, float, float, float], np.ndarray]" = OrderedDict()
_COS_ZENITH_CACHE_MAX = 512

from stormscope_kr.contracts import (
    GOES_MEANS,
    GOES_STDS,
    GOES_VARS,
    KR_COORD_NORM,
    MRMS_MEANS,
    MRMS_STDS,
    NO_ECHO_DBZ,
    US_COORD_NORM,
)


def get_coord_norm_params(profile: str) -> dict[str, float]:
    """Return coordinate normalization constants for ``'kr_v1'`` or ``'us_shift'``."""
    if profile == "kr_v1":
        return dict(KR_COORD_NORM)
    if profile == "us_shift":
        return dict(US_COORD_NORM)
    raise ValueError(f"Unknown coord_norm profile: {profile!r}")


def normalize_latlon(
    lat: np.ndarray | torch.Tensor,
    lon: np.ndarray | torch.Tensor,
    profile: str = "kr_v1",
) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]:
    """Normalize latitude and longitude matching ``StormScopeBase.build_condition``.

    Longitudes are wrapped into ``[-180, 180)`` before centering and scaling,
    preserving exact parity with ``earth2studio``'s ``StormScopeBase``.
    """
    params = get_coord_norm_params(profile)
    norm_lat = (lat - params["central_lat"]) / params["lat_scale"]
    lon_signed = (lon + 180.0) % 360.0 - 180.0
    norm_lon = (lon_signed - params["central_lon"]) / params["lon_scale"]
    return norm_lat, norm_lon


def _to_utc_datetime(ts: Any) -> datetime:
    if isinstance(ts, datetime):
        return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
    if isinstance(ts, np.datetime64):
        sec = int(ts.astype("datetime64[s]").astype(np.int64))
        return datetime.fromtimestamp(sec, tz=timezone.utc)
    if isinstance(ts, str):
        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(float(ts), tz=timezone.utc)
    raise TypeError(f"Unsupported timestamp type: {type(ts)!r}")


def _meeus_cos_zenith_np(dt_utc: datetime, lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Compute cosine of solar zenith angle using Meeus astronomical formulas (float64)."""
    epoch = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    days = (dt_utc - epoch).total_seconds() / 86400.0
    jc = days / 36525.0

    # Mean geometric longitude and anomaly of the Sun (degrees -> radians)
    l0 = np.deg2rad((280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0)
    m = np.deg2rad((357.52911 + jc * (35999.05029 - 0.0001537 * jc)) % 360.0)
    c = np.deg2rad(
        (1.914602 - jc * (0.004817 + 0.000014 * jc)) * np.sin(m)
        + (0.019993 - 0.000101 * jc) * np.sin(2.0 * m)
        + 0.000289 * np.sin(3.0 * m)
    )
    sun_true_lon = l0 + c
    omega = np.deg2rad(125.04 - 1934.136 * jc)
    eclon = sun_true_lon - np.deg2rad(0.00569) - np.deg2rad(0.00478) * np.sin(omega)

    # Mean and corrected obliquity of the ecliptic
    eps0 = np.deg2rad(23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0)
    eps = eps0 + np.deg2rad(0.00256) * np.cos(omega)

    x = np.cos(eclon)
    y = np.cos(eps) * np.sin(eclon)
    z = np.sin(eps) * np.sin(eclon)
    r = math.sqrt(max(1.0 - float(z * z), 0.0))
    dec = math.atan2(float(z), r)
    ra = 2.0 * math.atan2(float(y), float(x) + r)

    # Greenwich mean sidereal time (radians)
    gmst_deg = (
        280.46061837
        + 360.98564736629 * days
        + 0.000387933 * jc * jc
        - (jc * jc * jc) / 38710000.0
    ) % 360.0
    lon_rad = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    lat_rad = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    local_hour_angle = np.deg2rad(gmst_deg) + lon_rad - ra
    return np.sin(lat_rad) * math.sin(dec) + np.cos(lat_rad) * math.cos(dec) * np.cos(local_hour_angle)


def compute_cos_zenith_grid(
    dt_utc: Any,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
) -> np.ndarray:
    """Compute ``cos(solar_zenith)`` on ``(lat_deg, lon_deg)`` at UTC timestamp ``dt_utc``."""
    dt = _to_utc_datetime(dt_utc)
    try:
        from physicsnemo.utils.zenith_angle import cos_zenith_angle as pn_cos_zenith

        return np.asarray(
            pn_cos_zenith(dt, np.asarray(lon_deg, dtype=np.float64), np.asarray(lat_deg, dtype=np.float64)),
            dtype=np.float64,
        )
    except ImportError:
        return _meeus_cos_zenith_np(dt, lon_deg, lat_deg)


def broadcast_spatial_mask(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Broadcast a spatial or spatiotemporal validity mask to match ``target``."""
    m = mask.to(device=target.device, dtype=torch.bool)
    if m.ndim == 2:
        while m.ndim < target.ndim:
            m = m.unsqueeze(0)
        return m
    if m.ndim == 3:
        if target.ndim == 3:
            if m.shape == target.shape or m.shape[0] == 1:
                return m
        elif target.ndim >= 4:
            while m.ndim < target.ndim:
                m = m.unsqueeze(1)
            return m
    if m.ndim == 4:
        if target.ndim == 4:
            return m
        if target.ndim == 5:
            return m.unsqueeze(2)
    if m.ndim == target.ndim:
        return m
    raise ValueError(
        f"Cannot broadcast mask of shape {tuple(m.shape)} to tensor of shape {tuple(target.shape)}."
    )


def _expand_spatial_static(
    value: torch.Tensor | np.ndarray,
    batch_size: int,
    height: int,
    width: int,
    name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    t = torch.as_tensor(value, device=device, dtype=dtype)
    if t.ndim == 2:
        if t.shape != (height, width):
            raise ValueError(f"Expected {name} shape ({height}, {width}), got {tuple(t.shape)}")
        return t.view(1, 1, height, width).expand(batch_size, 1, height, width)
    if t.ndim == 3:
        if t.shape[-2:] != (height, width) or t.shape[0] not in (1, batch_size):
            raise ValueError(
                f"Expected {name} shape ({batch_size}, {height}, {width}) or (1, {height}, {width}), "
                f"got {tuple(t.shape)}"
            )
        return t.unsqueeze(1).expand(batch_size, 1, height, width)
    if t.ndim == 4:
        if t.shape[1] != 1 or t.shape[-2:] != (height, width) or t.shape[0] not in (1, batch_size):
            raise ValueError(
                f"Expected {name} shape ({batch_size}, 1, {height}, {width}) or (1, 1, {height}, {width}), "
                f"got {tuple(t.shape)}"
            )
        return t.expand(batch_size, 1, height, width)
    raise ValueError(f"Unsupported {name} ndim={t.ndim} (shape {tuple(t.shape)}).")


def _extract_2d_latlon_for_sample(arr: np.ndarray, idx: int, height: int, width: int, name: str) -> np.ndarray:
    if arr.ndim == 2:
        out = arr
    elif arr.ndim == 3:
        out = arr[idx if arr.shape[0] > 1 else 0]
    elif arr.ndim == 4:
        out = arr[idx if arr.shape[0] > 1 else 0, 0]
    else:
        raise ValueError(f"Unsupported {name} ndim={arr.ndim} (shape {arr.shape}).")
    if out.shape != (height, width):
        raise ValueError(f"Expected {name} spatial shape ({height}, {width}), got {out.shape}")
    return out


def resolve_batch_t0_utc(
    batch: Mapping[str, Any],
    *,
    batch_size: int,
    n_input_frames: int,
    offset_frames: int = 0,
) -> Any:
    """Resolve length-B ``t0_utc`` sequence from ``batch['t0_utc']`` or ``batch['times_utc']``."""
    if "t0_utc" in batch and batch["t0_utc"] is not None:
        t0 = batch["t0_utc"]
        if offset_frames == 0:
            return t0
        from datetime import timedelta

        if isinstance(t0, (list, tuple, np.ndarray)) and not isinstance(t0, np.datetime64):
            ts_list = [_to_utc_datetime(t) for t in t0]
        else:
            ts_list = [_to_utc_datetime(t0)] * batch_size
        delta = timedelta(minutes=10 * offset_frames)
        return [dt + delta for dt in ts_list]

    if "times_utc" not in batch or batch["times_utc"] is None:
        raise KeyError("Batch must provide 't0_utc' or 'times_utc'.")

    times = batch["times_utc"]
    t0_idx = int(n_input_frames) - 1 + int(offset_frames)
    if t0_idx < 0:
        raise ValueError(f"Invalid t0_idx={t0_idx} for n_input_frames={n_input_frames}, offset={offset_frames}")

    if isinstance(times, np.ndarray):
        if times.ndim == 1:
            if t0_idx >= times.shape[0]:
                raise ValueError(f"times_utc length {times.shape[0]} <= t0_idx {t0_idx}")
            return [times[t0_idx].item() if hasattr(times[t0_idx], "item") else times[t0_idx]] * batch_size
        if times.ndim == 2:
            if times.shape[0] != batch_size and times.shape[0] > t0_idx and times.shape[1] == batch_size:
                return [x.item() if hasattr(x, "item") else x for x in times[t0_idx]]
            if times.shape[0] == batch_size and times.shape[1] > t0_idx:
                return [row[t0_idx].item() if hasattr(row[t0_idx], "item") else row[t0_idx] for row in times]
        raise ValueError(f"Unsupported times_utc ndarray shape {times.shape} for batch_size={batch_size}")

    if isinstance(times, (list, tuple)):
        if len(times) == 0:
            raise ValueError("times_utc cannot be empty.")
        first = times[0]
        if not isinstance(first, (list, tuple, np.ndarray)):
            if t0_idx >= len(times):
                raise ValueError(f"times_utc length {len(times)} <= t0_idx {t0_idx}")
            return [times[t0_idx]] * batch_size

        # Collated nested sequence: PyTorch DataLoader produces (T, B) list[tuple[str, ...]],
        # while manual callers may pass (B, T) sequence[sequence[str]].
        if len(times) != batch_size:
            if len(times) <= t0_idx or len(times[t0_idx]) != batch_size:
                raise ValueError(
                    f"times_utc (T={len(times)}, B={len(first)}) incompatible with "
                    f"batch_size={batch_size} and t0_idx={t0_idx}"
                )
            return list(times[t0_idx])

        # len(times) == batch_size
        if len(first) != batch_size:
            if len(first) <= t0_idx:
                raise ValueError(f"times_utc sequence length {len(first)} <= t0_idx {t0_idx}")
            return [seq[t0_idx] for seq in times]

        # Square case (batch_size == T): DataLoader always emits list[tuple] in (T, B) order.
        if isinstance(times, list) and isinstance(first, tuple):
            return list(times[t0_idx])
        if batch_size >= 2:
            try:
                dt0 = _to_utc_datetime(first[0])
                dt1 = _to_utc_datetime(first[1])
                if dt1 > dt0:
                    return [seq[t0_idx] for seq in times]
            except (TypeError, ValueError):
                pass
        return list(times[t0_idx])

    raise TypeError(f"Unsupported times_utc type: {type(times)!r}")


def resolve_batch_invariants(batch: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve ``(nexrad_proximity, topo)`` from explicit keys or ``batch['invariants']``."""
    prox = batch.get("nexrad_proximity")
    topo = batch.get("topo")
    if prox is not None and topo is not None:
        return prox, topo

    inv = batch.get("invariants")
    if inv is not None:
        inv_t = torch.as_tensor(inv)
        if inv_t.ndim == 3 and inv_t.shape[0] >= 2:
            # [2, H, W]: channel 0 = lsm_or_topo -> topo, channel 1 = radar_proximity -> prox
            if topo is None:
                topo = inv_t[0]
            if prox is None:
                prox = inv_t[1]
        elif inv_t.ndim == 4 and inv_t.shape[1] >= 2:
            # [B, 2, H, W]: channel 0 = lsm_or_topo -> topo, channel 1 = radar_proximity -> prox
            if topo is None:
                topo = inv_t[:, 0]
            if prox is None:
                prox = inv_t[:, 1]
        else:
            raise ValueError(
                f"Expected batch['invariants'] shape [2, H, W] or [B, 2, H, W], got {tuple(inv_t.shape)}"
            )

    if prox is None:
        raise KeyError("Batch missing 'nexrad_proximity' (and no usable 'invariants').")
    if topo is None:
        raise KeyError("Batch missing 'topo' (and no usable 'invariants').")
    return prox, topo


def resolve_batch_valid_masks(batch: Mapping[str, Any]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Resolve ``(valid_mask, conditioning_valid_mask)`` with fallback to ``radar_valid``/``sat_valid``."""
    valid_mask = batch.get("valid_mask")
    if valid_mask is None:
        valid_mask = batch.get("radar_valid")

    cond_valid_mask = batch.get("conditioning_valid_mask")
    if cond_valid_mask is None:
        cond_valid_mask = batch.get("sat_valid")
    if cond_valid_mask is None:
        cond_valid_mask = valid_mask
    return valid_mask, cond_valid_mask


def normalize_goes(
    goes: torch.Tensor,
    conditioning_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize GOES 8-channel tensor ``(..., 8, H, W)`` using HF constants."""
    means = torch.tensor(
        [GOES_MEANS[v] for v in GOES_VARS], device=goes.device, dtype=goes.dtype
    )
    stds = torch.tensor(
        [GOES_STDS[v] for v in GOES_VARS], device=goes.device, dtype=goes.dtype
    )
    view_shape = (1,) * (goes.ndim - 3) + (8, 1, 1)
    norm = (goes - means.view(view_shape)) / stds.view(view_shape)
    norm = torch.where(torch.isnan(norm), torch.zeros_like(norm), norm)
    if conditioning_valid_mask is not None:
        mask = broadcast_spatial_mask(conditioning_valid_mask, norm)
        norm = torch.where(mask, norm, torch.zeros_like(norm))
    return norm


def denormalize_goes(norm_goes: torch.Tensor) -> torch.Tensor:
    """Invert ``normalize_goes`` back to physical reflectance (VI*) and brightness temperature (K)."""
    means = torch.tensor(
        [GOES_MEANS[v] for v in GOES_VARS], device=norm_goes.device, dtype=norm_goes.dtype
    )
    stds = torch.tensor(
        [GOES_STDS[v] for v in GOES_VARS], device=norm_goes.device, dtype=norm_goes.dtype
    )
    view_shape = (1,) * (norm_goes.ndim - 3) + (8, 1, 1)
    return norm_goes * stds.view(view_shape) + means.view(view_shape)


def normalize_mrms_state(
    mrms: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize MRMS+GLM 3-channel tensor ``(..., 3, H, W)`` (`refc`, `refc_base`, `glm_density`)."""
    means = torch.tensor(
        [MRMS_MEANS["refc"], MRMS_MEANS["refc_base"], 0.0],
        device=mrms.device,
        dtype=mrms.dtype,
    )
    stds = torch.tensor(
        [MRMS_STDS["refc"], MRMS_STDS["refc_base"], 1.0],
        device=mrms.device,
        dtype=mrms.dtype,
    )
    view_shape = (1,) * (mrms.ndim - 3) + (3, 1, 1)

    # Replace NaNs inside radar coverage with NO_ECHO_DBZ for refc/refc_base and 0.0 for glm
    clean = mrms.clone()
    radar_part = clean[..., :2, :, :]
    radar_part = torch.where(torch.isnan(radar_part), torch.full_like(radar_part, NO_ECHO_DBZ), radar_part)
    glm_part = torch.clamp(torch.nan_to_num(clean[..., 2:3, :, :], nan=0.0), min=0.0)
    clean = torch.cat((radar_part, glm_part), dim=-3)

    affine = (clean - means.view(view_shape)) / stds.view(view_shape)
    glm_log = torch.log1p(clean[..., 2:3, :, :])
    norm = torch.cat((affine[..., :2, :, :], glm_log), dim=-3)

    if valid_mask is not None:
        mask = broadcast_spatial_mask(valid_mask, norm)
        norm = torch.where(mask, norm, torch.zeros_like(norm))
    return norm


def denormalize_mrms_state(norm_mrms: torch.Tensor) -> torch.Tensor:
    """Invert ``normalize_mrms_state`` back to physical dBZ (`refc`, `refc_base`) and GLM counts."""
    means = torch.tensor(
        [MRMS_MEANS["refc"], MRMS_MEANS["refc_base"]],
        device=norm_mrms.device,
        dtype=norm_mrms.dtype,
    )
    stds = torch.tensor(
        [MRMS_STDS["refc"], MRMS_STDS["refc_base"]],
        device=norm_mrms.device,
        dtype=norm_mrms.dtype,
    )
    view_shape = (1,) * (norm_mrms.ndim - 3) + (2, 1, 1)
    radar_phys = norm_mrms[..., :2, :, :] * stds.view(view_shape) + means.view(view_shape)
    glm_phys = torch.clamp(torch.expm1(norm_mrms[..., 2:3, :, :]), min=0.0)
    return torch.cat((radar_phys, glm_phys), dim=-3)


def _compute_cos_zenith_cached(dt_utc: datetime, lon_2d: np.ndarray, lat_2d: np.ndarray) -> np.ndarray:
    key = (
        dt_utc.isoformat(),
        (int(lat_2d.shape[0]), int(lat_2d.shape[1])),
        float(lat_2d[0, 0]),
        float(lat_2d[-1, -1]),
        float(lon_2d[0, 0]),
        float(lon_2d[-1, -1]),
    )
    cached = _COS_ZENITH_CACHE.get(key)
    if cached is not None:
        _COS_ZENITH_CACHE.move_to_end(key)
        return cached
    arr = compute_cos_zenith_grid(dt_utc, lon_2d, lat_2d).astype(np.float32, copy=False)
    _COS_ZENITH_CACHE[key] = arr
    if len(_COS_ZENITH_CACHE) > _COS_ZENITH_CACHE_MAX:
        _COS_ZENITH_CACHE.popitem(last=False)
    return arr


def build_mrms_condition(
    goes_frames: torch.Tensor,
    mrms_frames: torch.Tensor,
    lat: torch.Tensor | np.ndarray,
    lon: torch.Tensor | np.ndarray,
    t0_utc: Sequence[Any] | Any,
    nexrad_proximity: torch.Tensor | np.ndarray,
    topo: torch.Tensor | np.ndarray,
    *,
    coord_norm_profile: str = "kr_v1",
    valid_mask: torch.Tensor | None = None,
    conditioning_valid_mask: torch.Tensor | None = None,
    step_minutes: int = 10,
    already_normalized: bool = False,
    lat_cpu: np.ndarray | None = None,
    lon_cpu: np.ndarray | None = None,
) -> torch.Tensor:
    """Assemble the 72-channel MRMS Flash conditioning tensor ``[B, 72, H, W]``.

    Channel layout matches ``StormScopeBase.build_condition`` for MRMS:
      - ``goes_obs``: ``T_in * 8 = 48`` channels
      - ``mrms_obs`` (`refc`, `refc_base`): ``T_in * 2 = 12`` channels
      - ``glm_obs`` (`glm_density`): ``T_in * 1 = 6`` channels
      - ``latlon``: ``2`` channels (``kr_v1`` or ``us_shift``)
      - ``cos_zenith`` (`t0`, `t0 + step_minutes`): ``2`` channels
      - ``invariants`` (``nexrad_proximity``, ``topo``): ``2`` channels
    Total = ``48 + 12 + 6 + 2 + 2 + 2 = 72`` channels (plus 3 noisy state channels = 75).
    """
    if goes_frames.ndim != 5 or mrms_frames.ndim != 5:
        raise ValueError("Expected goes_frames [B, T, 8, H, W] and mrms_frames [B, T, 3, H, W].")
    batch_size, t_in, c_goes, height, width = goes_frames.shape
    if c_goes != 8 or mrms_frames.shape != (batch_size, t_in, 3, height, width):
        raise ValueError(
            f"Incompatible shapes: goes={tuple(goes_frames.shape)}, mrms={tuple(mrms_frames.shape)}"
        )

    device = mrms_frames.device
    dtype = mrms_frames.dtype

    if already_normalized:
        goes_norm = goes_frames
        mrms_norm = mrms_frames
    else:
        goes_norm = normalize_goes(goes_frames, conditioning_valid_mask=conditioning_valid_mask)
        mrms_norm = normalize_mrms_state(mrms_frames, valid_mask=valid_mask)

    # Time-interleaved stacking matching StormScopeBase._stack_lead_times: [B, T*C, H, W]
    goes_flat = goes_norm.reshape(batch_size, t_in * 8, height, width)
    mrms_main = mrms_norm[:, :, :2, :, :].reshape(batch_size, t_in * 2, height, width)
    mrms_glm = mrms_norm[:, :, 2:3, :, :].reshape(batch_size, t_in * 1, height, width)

    lat_t = torch.as_tensor(lat, device=device, dtype=dtype)
    lon_t = torch.as_tensor(lon, device=device, dtype=dtype)
    norm_lat, norm_lon = normalize_latlon(lat_t, lon_t, profile=coord_norm_profile)
    norm_lat_b = _expand_spatial_static(
        norm_lat, batch_size, height, width, "lat", device=device, dtype=dtype
    )
    norm_lon_b = _expand_spatial_static(
        norm_lon, batch_size, height, width, "lon", device=device, dtype=dtype
    )
    latlon = torch.cat((norm_lat_b, norm_lon_b), dim=1)

    if lat_cpu is not None:
        lat_np = np.asarray(lat_cpu, dtype=np.float64)
    elif isinstance(lat, np.ndarray):
        lat_np = lat.astype(np.float64, copy=False)
    elif isinstance(lat, torch.Tensor) and lat.device.type == "cpu":
        lat_np = lat.detach().numpy().astype(np.float64, copy=False)
    else:
        lat_np = lat_t.detach().cpu().numpy().astype(np.float64)

    if lon_cpu is not None:
        lon_np = np.asarray(lon_cpu, dtype=np.float64)
    elif isinstance(lon, np.ndarray):
        lon_np = lon.astype(np.float64, copy=False)
    elif isinstance(lon, torch.Tensor) and lon.device.type == "cpu":
        lon_np = lon.detach().numpy().astype(np.float64, copy=False)
    else:
        lon_np = lon_t.detach().cpu().numpy().astype(np.float64)

    if isinstance(t0_utc, (list, tuple, np.ndarray)) and not isinstance(t0_utc, np.datetime64):
        ts_list = [_to_utc_datetime(t) for t in t0_utc]
    else:
        ts_list = [_to_utc_datetime(t0_utc)] * batch_size
    if len(ts_list) != batch_size:
        raise ValueError(f"Expected {batch_size} timestamps in t0_utc, got {len(ts_list)}.")

    from datetime import timedelta

    cz0_list = [
        _compute_cos_zenith_cached(
            dt,
            _extract_2d_latlon_for_sample(lon_np, idx, height, width, "lon"),
            _extract_2d_latlon_for_sample(lat_np, idx, height, width, "lat"),
        )
        for idx, dt in enumerate(ts_list)
    ]
    cz1_list = [
        _compute_cos_zenith_cached(
            dt + timedelta(minutes=step_minutes),
            _extract_2d_latlon_for_sample(lon_np, idx, height, width, "lon"),
            _extract_2d_latlon_for_sample(lat_np, idx, height, width, "lat"),
        )
        for idx, dt in enumerate(ts_list)
    ]
    cz0 = torch.from_numpy(np.stack(cz0_list, axis=0)).to(device=device, dtype=dtype).unsqueeze(1)
    cz1 = torch.from_numpy(np.stack(cz1_list, axis=0)).to(device=device, dtype=dtype).unsqueeze(1)

    prox_t = _expand_spatial_static(
        nexrad_proximity, batch_size, height, width, "nexrad_proximity", device=device, dtype=dtype
    )
    topo_t = _expand_spatial_static(
        topo, batch_size, height, width, "topo", device=device, dtype=dtype
    )

    return torch.cat((goes_flat, mrms_main, mrms_glm, latlon, cz0, cz1, prox_t, topo_t), dim=1)


def build_goes_condition(
    goes_frames: torch.Tensor,
    lat: torch.Tensor | np.ndarray,
    lon: torch.Tensor | np.ndarray,
    t0_utc: Sequence[Any] | Any,
    topo: torch.Tensor | np.ndarray,
    *,
    coord_norm_profile: str = "kr_v1",
    conditioning_valid_mask: torch.Tensor | None = None,
    step_minutes: int = 10,
    already_normalized: bool = False,
    lat_cpu: np.ndarray | None = None,
    lon_cpu: np.ndarray | None = None,
) -> torch.Tensor:
    """Assemble the 53-channel GOES Flash conditioning tensor ``[B, 53, H, W]``.

    Channel layout matches ``StormScopeBase.build_condition`` for GOES ``3km_10min_flash``
    (``topo=True``, ``nexrad_proximity=False``, ``conditioning_vars=[]``):
      - ``goes_obs``: ``T_in * 8 = 48`` channels
      - ``latlon``: ``2`` channels (``kr_v1`` or ``us_shift``)
      - ``cos_zenith`` (``t0``, ``t0 + step_minutes``): ``2`` channels
      - ``topo``: ``1`` channel
    Total = ``48 + 2 + 2 + 1 = 53`` channels (plus 8 noisy state channels = 61).
    """
    if goes_frames.ndim != 5:
        raise ValueError(f"Expected goes_frames [B, T, 8, H, W], got {tuple(goes_frames.shape)}.")
    batch_size, t_in, c_goes, height, width = goes_frames.shape
    if c_goes != 8:
        raise ValueError(f"Expected 8 GOES channels, got {c_goes}.")

    device = goes_frames.device
    dtype = goes_frames.dtype

    goes_norm = (
        goes_frames
        if already_normalized
        else normalize_goes(goes_frames, conditioning_valid_mask=conditioning_valid_mask)
    )
    goes_flat = goes_norm.reshape(batch_size, t_in * 8, height, width)

    lat_t = torch.as_tensor(lat, device=device, dtype=dtype)
    lon_t = torch.as_tensor(lon, device=device, dtype=dtype)
    norm_lat, norm_lon = normalize_latlon(lat_t, lon_t, profile=coord_norm_profile)
    norm_lat_b = _expand_spatial_static(
        norm_lat, batch_size, height, width, "lat", device=device, dtype=dtype
    )
    norm_lon_b = _expand_spatial_static(
        norm_lon, batch_size, height, width, "lon", device=device, dtype=dtype
    )
    latlon = torch.cat((norm_lat_b, norm_lon_b), dim=1)

    if lat_cpu is not None:
        lat_np = np.asarray(lat_cpu, dtype=np.float64)
    elif isinstance(lat, np.ndarray):
        lat_np = lat.astype(np.float64, copy=False)
    elif isinstance(lat, torch.Tensor) and lat.device.type == "cpu":
        lat_np = lat.detach().numpy().astype(np.float64, copy=False)
    else:
        lat_np = lat_t.detach().cpu().numpy().astype(np.float64)

    if lon_cpu is not None:
        lon_np = np.asarray(lon_cpu, dtype=np.float64)
    elif isinstance(lon, np.ndarray):
        lon_np = lon.astype(np.float64, copy=False)
    elif isinstance(lon, torch.Tensor) and lon.device.type == "cpu":
        lon_np = lon.detach().numpy().astype(np.float64, copy=False)
    else:
        lon_np = lon_t.detach().cpu().numpy().astype(np.float64)

    if isinstance(t0_utc, (list, tuple, np.ndarray)) and not isinstance(t0_utc, np.datetime64):
        ts_list = [_to_utc_datetime(t) for t in t0_utc]
    else:
        ts_list = [_to_utc_datetime(t0_utc)] * batch_size
    if len(ts_list) != batch_size:
        raise ValueError(f"Expected {batch_size} timestamps in t0_utc, got {len(ts_list)}.")

    from datetime import timedelta

    cz0_list = [
        _compute_cos_zenith_cached(
            dt,
            _extract_2d_latlon_for_sample(lon_np, idx, height, width, "lon"),
            _extract_2d_latlon_for_sample(lat_np, idx, height, width, "lat"),
        )
        for idx, dt in enumerate(ts_list)
    ]
    cz1_list = [
        _compute_cos_zenith_cached(
            dt + timedelta(minutes=step_minutes),
            _extract_2d_latlon_for_sample(lon_np, idx, height, width, "lon"),
            _extract_2d_latlon_for_sample(lat_np, idx, height, width, "lat"),
        )
        for idx, dt in enumerate(ts_list)
    ]
    cz0 = torch.from_numpy(np.stack(cz0_list, axis=0)).to(device=device, dtype=dtype).unsqueeze(1)
    cz1 = torch.from_numpy(np.stack(cz1_list, axis=0)).to(device=device, dtype=dtype).unsqueeze(1)

    topo_t = _expand_spatial_static(
        topo, batch_size, height, width, "topo", device=device, dtype=dtype
    )

    return torch.cat((goes_flat, latlon, cz0, cz1, topo_t), dim=1)


def patch_stormscope_coord_norm(model: Any, profile: str = "kr_v1") -> Any:
    """Patch a ``StormScopeBase``/``StormScopeMRMS`` instance to use ``kr_v1`` or ``us_shift``."""
    params = get_coord_norm_params(profile)
    model._CENTRAL_LAT_CONSTANT = params["central_lat"]
    model._LAT_SCALE = params["lat_scale"]
    model._CENTRAL_LON_CONSTANT = params["central_lon"]
    model._LON_SCALE = params["lon_scale"]
    return model
