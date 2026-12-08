"""Warmup+Cosine LR scheduling and lightweight 4-case 7-NFE rollout validation scorer."""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from stormscope_kr.contracts import NO_ECHO_DBZ
from stormscope_kr.model.coord_norm import (
    build_goes_condition,
    build_mrms_condition,
    denormalize_goes,
    denormalize_mrms_state,
    normalize_goes,
    resolve_batch_invariants,
    resolve_batch_t0_utc,
    resolve_batch_valid_masks,
)
from stormscope_kr.model.flash_unwrapper import UnwrappedFlashExpert
from stormscope_kr.train.stage_b import (
    DEFAULT_GOES_REGION_CALLS,
    _advance_timestamps,
    _sanitize_predicted_goes_for_rollout,
    _sanitize_predicted_mrms_for_rollout,
    build_stage_b_chain_plan,
    unroll_flash_chain_trainable,
)

REPRESENTATIVE_CATEGORIES: tuple[str, ...] = (
    "convective",
    "frontal_stratiform",
    "winter_snow_yeongdong",
    "dry_hard_negative",
)
# Cold season (KST month of the episode start). Gates and checkpoint selection track it apart
# from summer because the Korean MRMS models erased every winter echo within +60 min while
# passing the summer-only val (docs/REVIEW_RADAR_WINTER_COLLAPSE_AND_TIER_M_PLAN_20261202.md).
COLD_SEASON_MONTHS_KST: frozenset[int] = frozenset({11, 12, 1, 2, 3})
SEASONS: tuple[str, ...] = ("warm", "cold")

# Echo-retention terms of the rollout score.
RETENTION_THRESHOLD_DBZ = 20.0
RETENTION_MIN_OBS_FRAC = 0.001  # cases with less observed >=20 dBZ area at +60 min are skipped
COLLAPSE_RATIO = 0.05  # predicted/observed >=20 dBZ area below this at +60 min = collapse
WEAK_RATIO = 0.25  # predicted/observed >=20 dBZ area below this at +60 min = weak retention
RETENTION_WEIGHT = 0.5
COLLAPSE_PENALTY = 2.0  # per collapsed case (ratio < COLLAPSE_RATIO)
WEAK_PENALTY = 0.5  # per weak case (COLLAPSE_RATIO <= ratio < WEAK_RATIO)


def episode_season(episode_id: str) -> str | None:
    """Return 'cold' or 'warm' from an ``ep_YYYYMMDDHHMM_<split>`` id (UTC start), else None."""
    from datetime import datetime, timedelta

    parts = str(episode_id).split("_")
    if len(parts) < 2 or len(parts[1]) < 10 or not parts[1][:10].isdigit():
        return None
    start_utc = datetime.strptime(parts[1][:10], "%Y%m%d%H")
    month_kst = (start_utc + timedelta(hours=9)).month
    return "cold" if month_kst in COLD_SEASON_MONTHS_KST else "warm"


def echo_retention_terms(
    pred_dbz: np.ndarray,
    obs_dbz: np.ndarray,
    valid: np.ndarray,
    *,
    threshold_dbz: float = RETENTION_THRESHOLD_DBZ,
    min_obs_frac: float = RETENTION_MIN_OBS_FRAC,
    collapse_ratio: float = COLLAPSE_RATIO,
) -> tuple[float, bool] | None:
    """Return ``(min(1, A_pred/A_obs), collapsed)`` for one frame, or None if too little echo.

    ``A`` is the >= ``threshold_dbz`` area over finite valid pixels.
    """
    v = valid & np.isfinite(obs_dbz)
    n = int(v.sum())
    if n == 0:
        return None
    a_obs = float(((obs_dbz >= threshold_dbz) & v).sum()) / n
    if a_obs < min_obs_frac:
        return None
    a_pred = float(((np.nan_to_num(pred_dbz, nan=-99.0) >= threshold_dbz) & v).sum()) / n
    ratio = a_pred / a_obs
    return min(1.0, ratio), ratio < collapse_ratio


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float | None = None,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a linear-warmup + cosine-decay LR scheduler stepping once per optimizer step."""
    total = max(1, int(total_steps))
    warmup = max(0, min(int(warmup_steps), total))
    min_ratio = float(min_lr) / float(base_lr) if (min_lr is not None and base_lr > 0.0) else 0.1
    min_ratio = max(0.0, min(1.0, min_ratio))

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = min(1.0, max(0.0, float(step - warmup) / float(total - warmup)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def select_representative_val_samples(
    shards_dir: str | Path,
    *,
    n_input_frames: int = 6,
    n_target_frames: int = 12,
    coord_norm: str = "kr_v1",
    max_samples: int = 8,
) -> list[dict[str, Any]]:
    """Pick up to ``max_samples`` fixed val windows: 1 per (season, category), cold season first.

    Cold-season representatives come first so that a small ``max_samples`` never drops them.
    """
    from stormscope_kr.data.dataset import StormScopeShardDataset

    ds = StormScopeShardDataset(
        shards_dir,
        split="val",
        n_input_frames=n_input_frames,
        n_target_frames=n_target_frames,
        coord_norm=coord_norm,
    )
    if len(ds) == 0:
        return []
    stats = _cold_precip_echo_stats(ds)
    return [ds[i] for i in _choose_representative_indices(ds.windows, max_samples, cold_echo_stats=stats)]


def _is_cold_precip(win: Any) -> bool:
    cat = str(getattr(win, "category", "") or "unknown")
    return episode_season(win.episode_id) == "cold" and cat != "dry_hard_negative"


def _cold_precip_echo_stats(ds: Any) -> dict[int, tuple[float, float]]:
    """``{window_idx: (A20 fraction, A30 fraction)}`` over the target frames, first window per cold-precip episode."""
    stats: dict[int, tuple[float, float]] = {}
    seen: set[str] = set()
    for idx, win in enumerate(ds.windows):
        if win.episode_id in seen or not _is_cold_precip(win):
            continue
        seen.add(win.episode_id)
        sample = ds[idx]
        refc = np.nan_to_num(np.asarray(sample["mrms_target"][:, 0], dtype=np.float32), nan=NO_ECHO_DBZ)
        valid = np.asarray(sample["radar_valid"], dtype=bool)
        n = max(int(valid.sum()), 1)
        a20 = float(((refc >= 20.0) & valid).sum(axis=(-2, -1)).max()) / n
        a30 = float(((refc >= 30.0) & valid).sum(axis=(-2, -1)).max()) / n
        stats[idx] = (a20, a30)
    return stats


def _stratify_cold_precip(cands: Sequence[int], stats: Mapping[int, tuple[float, float]]) -> list[int]:
    """Order winter precipitation candidates so the first picks span intensity and area (Gemini G6).

    The strongest (largest >=30 dBZ area) case comes first, then cases at evenly spaced quantiles of
    >=20 dBZ area (widest, smallest, middle ...). A weak-stratiform-only pick could miss a collapse on
    strong winter echoes such as 2026-12-02 (>=30 dBZ on 16 % of echo pixels).
    """
    known = [i for i in cands if i in stats]
    if not known:
        return list(cands)
    order: list[int] = []
    strongest = max(known, key=lambda i: stats[i][1])
    if stats[strongest][1] > 0.0:
        order.append(strongest)
    by_area = sorted((i for i in known if i not in order), key=lambda i: stats[i][0])
    picks: list[int] = []
    lo, hi = 0, len(by_area) - 1
    take_hi = True
    while lo <= hi:  # alternate widest / smallest, converging on the middle
        if take_hi:
            picks.append(by_area[hi])
            hi -= 1
        else:
            picks.append(by_area[lo])
            lo += 1
        take_hi = not take_hi
    order += picks
    return order + [i for i in cands if i not in stats]


def _choose_representative_indices(
    windows: Sequence[Any],
    max_samples: int,
    *,
    cold_echo_stats: Mapping[int, tuple[float, float]] | None = None,
) -> list[int]:
    seen_episodes: set[str] = set()
    by_key: dict[tuple[str, str], int] = {}
    fallback_indices: list[int] = []
    for idx, win in enumerate(windows):
        if win.episode_id in seen_episodes:
            continue
        seen_episodes.add(win.episode_id)
        cat = str(getattr(win, "category", "") or "unknown")
        key = (episode_season(win.episode_id) or "warm", cat)
        if cat in REPRESENTATIVE_CATEGORIES and key not in by_key:
            by_key[key] = idx
        else:
            fallback_indices.append(idx)

    if cold_echo_stats:
        # Re-assign cold precipitation picks in intensity/area-stratified order.
        cold_all = sorted(
            [i for i in by_key.values() if _is_cold_precip(windows[i])]
            + [i for i in fallback_indices if _is_cold_precip(windows[i])]
        )
        ordered = _stratify_cold_precip(cold_all, cold_echo_stats)
        it = iter(ordered)
        for key in [k for k in by_key if k[0] == "cold" and _is_cold_precip(windows[by_key[k]])]:
            by_key[key] = next(it)
        used = set(by_key.values())
        fallback_indices = [i for i in ordered if i not in used] + [
            i for i in fallback_indices if not _is_cold_precip(windows[i])
        ]

    order = [(s, c) for s in ("cold", "warm") for c in REPRESENTATIVE_CATEGORIES]
    chosen = [by_key[k] for k in order if k in by_key]

    # Cold-season precipitation gets at least half of the slots when the split has it. Winter
    # precipitation has a single regime label (winter_snow_yeongdong), so the per-category pass
    # above alone would pick just one winter rain case next to three summer ones.
    def cold_precip(i: int) -> bool:
        win = windows[i]
        cat = str(getattr(win, "category", "") or "unknown")
        return episode_season(win.episode_id) == "cold" and cat != "dry_hard_negative"

    want_cold = max_samples // 2
    n_cold = sum(cold_precip(i) for i in chosen[:max_samples])
    rest: list[int] = []
    for idx in fallback_indices:
        if n_cold < want_cold and cold_precip(idx):
            chosen.append(idx)
            n_cold += 1
        else:
            rest.append(idx)
    if len(chosen) > max_samples:
        # Keep every cold-precipitation pick and drop the last warm/dry representatives.
        cold = [i for i in chosen if cold_precip(i)][:want_cold]
        other = [i for i in chosen if i not in cold]
        chosen = sorted(cold + other[: max_samples - len(cold)], key=chosen.index)
    for idx in rest:
        if len(chosen) >= max_samples:
            break
        chosen.append(idx)
    return chosen[:max_samples]


def _collate_single_sample(sample: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    lat_val = sample.get("lat")
    lon_val = sample.get("lon")
    if isinstance(lat_val, torch.Tensor):
        out["_lat_cpu"] = lat_val.detach().cpu().numpy()
    elif isinstance(lat_val, np.ndarray):
        out["_lat_cpu"] = lat_val
    if isinstance(lon_val, torch.Tensor):
        out["_lon_cpu"] = lon_val.detach().cpu().numpy()
    elif isinstance(lon_val, np.ndarray):
        out["_lon_cpu"] = lon_val

    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.unsqueeze(0).to(device=device)
        elif k in ("times_utc",):
            out[k] = [v]
        elif isinstance(v, str):
            out[k] = [v]
        else:
            out[k] = v
    return out


def _binary_csi_bias(pred_dbz: np.ndarray, obs_dbz: np.ndarray, valid: np.ndarray, thr: float) -> tuple[int, int, int]:
    p = (pred_dbz >= thr) & valid
    o = (obs_dbz >= thr) & valid
    hits = int(np.logical_and(p, o).sum())
    misses = int(np.logical_and(~p, o).sum())
    fa = int(np.logical_and(p, ~o).sum())
    return hits, misses, fa


@torch.no_grad()
def evaluate_val_rollout_score(
    experts: Mapping[str, UnwrappedFlashExpert],
    samples: Sequence[Mapping[str, Any]],
    *,
    coord_norm_profile: str = "kr_v1",
    n_input_frames: int = 6,
    n_steps: int = 12,
    device: torch.device | str = "cpu",
    precision: str = "bf16",
    seed: int = 2026,
) -> dict[str, float | None]:
    """Run deterministic 7-NFE 12-step rollout on fixed val cases and compute composite score.

    See :func:`compose_rollout_score` for the formula. Retention, collapse and +120 min bias are
    tracked per season (warm / cold) so that a good summer can never hide a winter that collapses.
    """
    if not samples:
        return {"rollout_score": 0.0, "n_cases": 0.0}

    dev = torch.device(device)
    chain_plan = build_stage_b_chain_plan(experts)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ac = (
        torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16)
        if precision == "bf16"
        else (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if precision == "fp16" and dev.type == "cuda"
            else nullcontext()
        )
    )

    h20_60 = m20_60 = f20_60 = 0
    h30_60 = m30_60 = f30_60 = 0
    h20_120 = m20_120 = f20_120 = 0
    hmf120_by_season: dict[str, list[int]] = {s: [0, 0, 0] for s in SEASONS}
    dry_fa_vals: list[float] = []
    retention_by_season: dict[str, list[float]] = {s: [] for s in SEASONS}
    retention120_by_season: dict[str, list[float]] = {s: [] for s in SEASONS}
    n_collapse_by_season: dict[str, int] = {s: 0 for s in SEASONS}

    for sample in samples:
        category = str(sample.get("category", "unknown"))
        season = episode_season(str(sample.get("episode_id", ""))) or "warm"
        batch = _collate_single_sample(sample, dev)
        goes = batch["goes"]
        if "goes_target" in batch and batch["goes_target"] is not None:
            goes_all = torch.cat((goes[:, :n_input_frames], batch["goes_target"]), dim=1)
        else:
            goes_all = goes

        if "mrms_input" in batch and "mrms_target" in batch:
            mrms_win = batch["mrms_input"][:, :n_input_frames].clone()
            obs_fut = batch["mrms_target"]
        else:
            mrms_full = batch["mrms"]
            mrms_win = mrms_full[:, :n_input_frames].clone()
            obs_fut = mrms_full[:, n_input_frames:]

        steps = min(int(n_steps), int(obs_fut.shape[1]))
        if steps <= 0:
            continue

        lat = batch["lat"]
        lon = batch["lon"]
        t0_utc = resolve_batch_t0_utc(batch, batch_size=1, n_input_frames=n_input_frames)
        prox, topo = resolve_batch_invariants(batch)
        valid_mask, cond_valid_mask = resolve_batch_valid_masks(batch)
        h, w = int(mrms_win.shape[-2]), int(mrms_win.shape[-1])
        valid_np = (
            valid_mask[0].detach().cpu().numpy().astype(bool)
            if valid_mask is not None
            else np.ones((h, w), dtype=bool)
        )
        if valid_np.ndim > 2:
            valid_np = valid_np[0]

        preds_refc: list[np.ndarray] = []
        for r_step in range(steps):
            goes_end = r_step + n_input_frames
            if goes_all.shape[1] >= goes_end:
                goes_win = goes_all[:, r_step:goes_end]
            else:
                pad_count = goes_end - goes_all.shape[1]
                tail = goes_all[:, -1:].expand(-1, pad_count, -1, -1, -1)
                goes_win = torch.cat((goes_all[:, r_step:], tail), dim=1)

            ts_step = _advance_timestamps(t0_utc, 1, minutes=r_step * 10)
            with ac:
                cond = build_mrms_condition(
                    goes_win,
                    mrms_win,
                    lat,
                    lon,
                    ts_step,
                    prox,
                    topo,
                    coord_norm_profile=coord_norm_profile,
                    valid_mask=valid_mask,
                    conditioning_valid_mask=cond_valid_mask,
                    lat_cpu=batch.get("_lat_cpu"),
                    lon_cpu=batch.get("_lon_cpu"),
                )
                latents = torch.randn((1, 3, h, w), generator=gen, device="cpu", dtype=mrms_win.dtype).to(dev)
                pred_norm = unroll_flash_chain_trainable(
                    experts,
                    latents,
                    cond,
                    chain_plan=chain_plan,
                    gradient_checkpointing=False,
                )
            pred_phys = _sanitize_predicted_mrms_for_rollout(
                denormalize_mrms_state(pred_norm.float()), valid_mask
            )
            preds_refc.append(pred_phys[0, 0].detach().cpu().numpy())
            mrms_win = torch.cat((mrms_win[:, 1:], pred_phys.unsqueeze(1)), dim=1)

        obs_refc = obs_fut[0, :steps, 0].detach().cpu().numpy()
        if category == "dry_hard_negative":
            denom = max(1, int(valid_np.sum()))
            fa_frac = float(np.mean([float(((p >= 15.0) & valid_np).sum()) / denom for p in preds_refc]))
            dry_fa_vals.append(fa_frac)
        else:
            idx60 = min(5, steps - 1)
            idx120 = min(11, steps - 1)
            v60 = valid_np & np.isfinite(obs_refc[idx60])
            v120 = valid_np & np.isfinite(obs_refc[idx120])
            dh, dm, df = _binary_csi_bias(preds_refc[idx60], obs_refc[idx60], v60, 20.0)
            h20_60 += dh; m20_60 += dm; f20_60 += df
            dh, dm, df = _binary_csi_bias(preds_refc[idx60], obs_refc[idx60], v60, 30.0)
            h30_60 += dh; m30_60 += dm; f30_60 += df
            dh, dm, df = _binary_csi_bias(preds_refc[idx120], obs_refc[idx120], v120, 20.0)
            h20_120 += dh; m20_120 += dm; f20_120 += df
            acc = hmf120_by_season[season]
            acc[0] += dh; acc[1] += dm; acc[2] += df
            terms = echo_retention_terms(preds_refc[idx60], obs_refc[idx60], valid_np)
            if terms is not None:
                retention_by_season[season].append(terms[0])
                n_collapse_by_season[season] += int(terms[1])
            terms120 = echo_retention_terms(preds_refc[idx120], obs_refc[idx120], valid_np)
            if terms120 is not None:
                retention120_by_season[season].append(terms120[0])

    csi20_60 = float(h20_60 / max(1, h20_60 + m20_60 + f20_60))
    csi30_60 = float(h30_60 / max(1, h30_60 + m30_60 + f30_60))
    bias20_120 = float((h20_120 + f20_120) / max(1, h20_120 + m20_120)) if (h20_120 + m20_120) > 0 else 1.0
    dry_fa = float(np.mean(dry_fa_vals)) if dry_fa_vals else 0.0
    bias120_by_season = {
        s: float((h + f) / (h + m)) for s, (h, m, f) in hmf120_by_season.items() if (h + m) > 0
    }
    return {
        **compose_rollout_score(
            csi20_60=csi20_60,
            csi30_60=csi30_60,
            dry_fa=dry_fa,
            bias20_120=bias20_120,
            retention_by_season=retention_by_season,
            n_collapse_by_season=n_collapse_by_season,
            retention120_by_season=retention120_by_season,
            bias20_120_by_season=bias120_by_season,
        ),
        "csi20_60m": round(csi20_60, 5),
        "csi30_60m": round(csi30_60, 5),
        "bias20_120m": round(bias20_120, 5),
        "dry_fa": round(dry_fa, 5),
        "n_cases": float(len(samples)),
    }


def _season_means(by_season: Mapping[str, Sequence[float]] | None) -> dict[str, float]:
    return {s: float(np.mean(v)) for s in SEASONS if (v := list((by_season or {}).get(s, ())))}


def compose_rollout_score(
    *,
    csi20_60: float,
    csi30_60: float,
    dry_fa: float,
    bias20_120: float,
    retention_by_season: Mapping[str, Sequence[float]],
    n_collapse_by_season: Mapping[str, int],
    retention120_by_season: Mapping[str, Sequence[float]] | None = None,
    bias20_120_by_season: Mapping[str, float] | None = None,
) -> dict[str, float | None]:
    """Combine skill, dry false alarm, bias and echo-retention terms into ``rollout_score``.

    ``rollout_score = CSI20(+60m) + CSI30(+60m) - 2.0 * max(0, dry_FA - 0.01)
    - 0.5 * mean_season |Bias20(+120m) - 1|
    + 0.5 * (worst-season retention(+60m) + worst-season retention(+120m)) / 2
    - 2.0 * n_collapse(+60m, ratio < 5 %) - 0.5 * n_weak(+60m, 5 % <= ratio < 25 %)``

    Retention is ``min(1, A20_pred/A20_obs)`` averaged per season; the worse season counts, so a
    summer-heavy val cannot dilute a winter collapse (Gemini B3-B5, 2026-12-02). Without +120 min
    data the +60 min value stands in; without per-season bias the pooled ``bias20_120`` is used.
    A season without retention cases reports ``None`` (strict JSON in the training log).
    """
    ret60 = _season_means(retention_by_season)
    ret120 = _season_means(retention120_by_season)
    ret60_worst = min(ret60.values()) if ret60 else 1.0
    ret120_worst = min(ret120.values()) if ret120 else ret60_worst
    all_ret = [r for s in SEASONS for r in retention_by_season.get(s, ())]
    n_collapse = int(sum(n_collapse_by_season.get(s, 0) for s in SEASONS))
    n_weak = sum(1 for r in all_ret if COLLAPSE_RATIO <= r < WEAK_RATIO)
    bias_seasons = {s: float(b) for s, b in (bias20_120_by_season or {}).items() if s in SEASONS}
    bias_term = (
        float(np.mean([abs(b - 1.0) for b in bias_seasons.values()])) if bias_seasons else abs(bias20_120 - 1.0)
    )
    score = (
        csi20_60
        + csi30_60
        - 2.0 * max(0.0, dry_fa - 0.01)
        - 0.5 * bias_term
        + RETENTION_WEIGHT * 0.5 * (ret60_worst + ret120_worst)
        - COLLAPSE_PENALTY * n_collapse
        - WEAK_PENALTY * n_weak
    )
    out: dict[str, float | None] = {
        "rollout_score": round(score, 5),
        "retention20_60m": round(float(np.mean(all_ret)), 5) if all_ret else 1.0,
        "retention20_60m_worst": round(ret60_worst, 5),
        "retention20_120m_worst": round(ret120_worst, 5),
        "n_collapse_60m": float(n_collapse),
        "n_weak_60m": float(n_weak),
        "bias20_120m_term": round(bias_term, 5),
    }
    for s in SEASONS:
        vals = list(retention_by_season.get(s, ()))
        out[f"retention20_60m_{s}"] = round(ret60[s], 5) if s in ret60 else None
        out[f"retention20_120m_{s}"] = round(ret120[s], 5) if s in ret120 else None
        out[f"n_retention_cases_{s}"] = float(len(vals))
        out[f"n_collapse_60m_{s}"] = float(n_collapse_by_season.get(s, 0))
        out[f"bias20_120m_{s}"] = round(bias_seasons[s], 5) if s in bias_seasons else None
    return out


@torch.no_grad()
def evaluate_goes_val_rollout_score(
    experts: Mapping[str, UnwrappedFlashExpert],
    samples: Sequence[Mapping[str, Any]],
    *,
    coord_norm_profile: str = "kr_v1",
    n_input_frames: int = 6,
    n_steps: int = 12,
    device: torch.device | str = "cpu",
    precision: str = "bf16",
    seed: int = 2026,
) -> dict[str, float]:
    """Run deterministic 5-NFE 12-step GOES rollout on fixed val cases and compute composite score.

    ``rollout_score = -(rmse_norm_60m + rmse_norm_120m)`` (higher is better).
    """
    if not samples:
        return {"rollout_score": 0.0, "n_cases": 0.0}

    dev = torch.device(device)
    chain_plan = build_stage_b_chain_plan(experts, region_calls=DEFAULT_GOES_REGION_CALLS)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ac = (
        torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16)
        if precision == "bf16"
        else (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if precision == "fp16" and dev.type == "cuda"
            else nullcontext()
        )
    )

    rmse_n60_list: list[float] = []
    rmse_n120_list: list[float] = []
    vi_bias60_list: list[float] = []
    vi_bias120_list: list[float] = []
    ir105_rmse60_list: list[float] = []
    ir105_rmse120_list: list[float] = []

    for sample in samples:
        batch = _collate_single_sample(sample, dev)
        goes = batch["goes"]
        if "goes_target" in batch and batch["goes_target"] is not None:
            goes_win = goes[:, :n_input_frames].clone()
            obs_fut = batch["goes_target"]
        else:
            goes_win = goes[:, :n_input_frames].clone()
            obs_fut = goes[:, n_input_frames:]

        steps = min(int(n_steps), int(obs_fut.shape[1]))
        if steps <= 0:
            continue

        lat = batch["lat"]
        lon = batch["lon"]
        t0_utc = resolve_batch_t0_utc(batch, batch_size=1, n_input_frames=n_input_frames)
        _, topo = resolve_batch_invariants(batch)
        _, cond_valid_mask = resolve_batch_valid_masks(batch)
        h, w = int(goes_win.shape[-2]), int(goes_win.shape[-1])
        valid_np = (
            cond_valid_mask[0].detach().cpu().numpy().astype(bool)
            if cond_valid_mask is not None
            else np.ones((h, w), dtype=bool)
        )
        if valid_np.ndim > 2:
            valid_np = valid_np[0]

        preds_phys: list[torch.Tensor] = []
        preds_norm: list[torch.Tensor] = []
        for r_step in range(steps):
            ts_step = _advance_timestamps(t0_utc, 1, minutes=r_step * 10)
            with ac:
                cond = build_goes_condition(
                    goes_win,
                    lat,
                    lon,
                    ts_step,
                    topo,
                    coord_norm_profile=coord_norm_profile,
                    conditioning_valid_mask=cond_valid_mask,
                    lat_cpu=batch.get("_lat_cpu"),
                    lon_cpu=batch.get("_lon_cpu"),
                )
                latents = torch.randn((1, 8, h, w), generator=gen, device="cpu", dtype=goes_win.dtype).to(dev)
                pred_norm = unroll_flash_chain_trainable(
                    experts,
                    latents,
                    cond,
                    chain_plan=chain_plan,
                    gradient_checkpointing=False,
                )
            pred_phys = _sanitize_predicted_goes_for_rollout(denormalize_goes(pred_norm.float()), cond_valid_mask)
            preds_norm.append(pred_norm.float().detach().cpu()[0])
            preds_phys.append(pred_phys.detach().cpu()[0])
            goes_win = torch.cat((goes_win[:, 1:], pred_phys.unsqueeze(1)), dim=1)

        idx60 = min(5, steps - 1)
        idx120 = min(11, steps - 1)
        obs_fut_cpu = obs_fut[0].float().detach().cpu()
        obs_norm_cpu = normalize_goes(obs_fut_cpu)
        for idx, r_list, vi_list, ir_list in (
            (idx60, rmse_n60_list, vi_bias60_list, ir105_rmse60_list),
            (idx120, rmse_n120_list, vi_bias120_list, ir105_rmse120_list),
        ):
            o_phys = obs_fut_cpu[idx].numpy()
            p_phys = preds_phys[idx].numpy()
            o_norm = obs_norm_cpu[idx].numpy()
            p_norm = preds_norm[idx].numpy()
            m_all = valid_np & np.isfinite(o_phys).all(axis=0)
            if m_all.any():
                diff_n = p_norm[:, m_all] - o_norm[:, m_all]
                r_list.append(float(np.sqrt(np.mean(diff_n * diff_n))))
                # abi02c = idx 1 (VI006 albedo), abi13c = idx 7 (IR105 K)
                vi_list.append(float(np.mean(p_phys[1, m_all] - o_phys[1, m_all])))
                ir_diff = p_phys[7, m_all] - o_phys[7, m_all]
                ir_list.append(float(np.sqrt(np.mean(ir_diff * ir_diff))))

    rmse60 = float(np.mean(rmse_n60_list)) if rmse_n60_list else 0.0
    rmse120 = float(np.mean(rmse_n120_list)) if rmse_n120_list else 0.0
    return {
        "rollout_score": round(-(rmse60 + rmse120), 5),
        "rmse_norm_60m": round(rmse60, 5),
        "rmse_norm_120m": round(rmse120, 5),
        "vi006_bias_60m": round(float(np.mean(vi_bias60_list)) if vi_bias60_list else 0.0, 5),
        "vi006_bias_120m": round(float(np.mean(vi_bias120_list)) if vi_bias120_list else 0.0, 5),
        "ir105_rmse_k_60m": round(float(np.mean(ir105_rmse60_list)) if ir105_rmse60_list else 0.0, 4),
        "ir105_rmse_k_120m": round(float(np.mean(ir105_rmse120_list)) if ir105_rmse120_list else 0.0, 4),
        "n_cases": float(len(samples)),
    }
