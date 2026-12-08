# StormScope-KR

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24978185.svg)](https://doi.org/10.5281/zenodo.24978185)

Korean Peninsula adaptation of NVIDIA **StormScope GOES-MRMS** (`3km_10min_flash`, via
[earth2studio](https://github.com/NVIDIA/earth2studio)) for 0–2 h satellite and radar nowcasting with
**GK2A AMI** satellite imagery and **KMA** (Korea Meteorological Administration) radar composites.

> **Research preview.** Not an official forecast. Validated on a limited winter sample only — see
> [Limitations](#limitations). 한국어 요약은 [아래](#한국어-요약)에 있습니다.

## Sample forecast (live run, 2026-12-08 15:30 KST)

| Radar (KMA) | Satellite (GK2A) |
|---|---|
| ![StormScope-KR radar forecast over the Korean Peninsula](docs/stormscope_kr_radar_202612080630.gif) | ![StormScope-KR GK2A satellite forecast over the Korean Peninsula](docs/stormscope_kr_satellite_202612080630.gif) |

0–2 h forecasts in 10-minute steps from a single initial time; forecast only, not compared with observations here.
한반도 레이더 예측 · 한반도 위성영상 예측(GK-2A) 예시입니다.

## What is in this repository

| Area | Path | Notes |
|---|---|---|
| Korean grids (LCC 3 km 300×316, 2 km 368×384) | `src/stormscope_kr/grid.py`, `configs/` | |
| GK2A → GOES-ABI channel mapping, KMA HSR/CMX readers | `src/stormscope_kr/data/` | |
| Static invariants (topography, radar proximity) | `src/stormscope_kr/data/invariants.py`, `scripts/build_invariants.py` | 26 radar sites (KMA API Hub data) |
| Coordinate-feature normalisation (`kr_v1`) | `src/stormscope_kr/model/coord_norm.py` | see below |
| LoRA fine-tuning, Stage A / Stage B (unrolled rollout) | `src/stormscope_kr/train/`, `scripts/train.py` | |
| Repack to an earth2studio `flash-mdlus-v1` package | `scripts/repack_mdlus.py` | drop-in for `StormScopeGOES/MRMS.load_model` |
| **AMD ROCm (MI300X) support without NATTEN** | `src/stormscope_kr/model/rocm_compat.py` | exact 2D neighbourhood attention via PyTorch SDPA |
| Evaluation gates 1–6 (skill, speckle, cold-season retention, live regression) | `src/stormscope_kr/eval/`, `scripts/evaluate_*.py` | |

Training data are **not** included (see [Data](#data)).

## Key lessons (worth reading before you adapt StormScope to another region)

1. **Coordinate normalisation.** StormScope feeds normalised lat/lon as conditioning features. The
   constants live on the model as `_CENTRAL_LAT_CONSTANT`, `_LAT_SCALE`, `_CENTRAL_LON_CONSTANT`,
   `_LON_SCALE` (CONUS: 38.5 / 15 / 262.5 / 36). For Korea we use `kr_v1` = 36.0 / 15 / 127.5 / 36 with
   real longitudes. Patching attributes with *other* names silently does nothing — we lost a week to
   that. Fine-tuned models must run with the same constants at inference, **for both the GOES and the
   MRMS model**.
2. **The US model does not transfer as-is.** Zero-shot on GK2A, the US satellite model's IR 10.5 µm
   RMSE is ~20 K from +30 min on our test split; fine-tuning brings it to 4–9 K.
3. **Keep the best stage, not the last one.** Stage B (unrolled rollout) scored worse on validation
   than Stage A for both satellite models; `scripts/train.py` now packages the stage with the best
   validation rollout score.
4. **ROCm.** NATTEN has no ROCm kernels. `rocm_compat.configure_natten_backend("sdpa")` swaps
   `physicsnemo`'s `_na2d_func` for an exact masked-SDPA implementation (same clamped-border semantics;
   unit-tested against a brute-force reference) and stubs `import natten`, so trained weights stay
   100 % compatible with NVIDIA packages.

## Results (Tier M: 538 episodes from 2021–2025, trained on 1× AMD MI300X)

Satellite model (GK2A), live winter cases of 2026-12-02 (22 cases), brightness-temperature RMSE:

| Channel | Lead | StormScope-KR | US original | Persistence |
|---|---|---|---|---|
| IR 10.5 µm | +60 min | **5.82 K** | 6.61 K | 7.36 K |
| IR 10.5 µm | +120 min | **7.63 K** | 9.61 K | 8.82 K |
| SW 3.8 µm | +120 min | **6.79 K** | 8.66 K | 8.95 K |
| WV 6.9 µm | +120 min | **1.87 K** | 2.05 K | 2.48 K |

Radar model (2 km), same 16 scorable live cases, CSI at 20 dBZ, +60 min:

| Radar model | Satellite model | CSI20 +60 min |
|---|---|---|
| StormScope-KR Tier M | StormScope-KR GK2A | **0.337** |
| StormScope-KR Tier M | US original | 0.333 |
| US original | US original | 0.262 |

The radar proximity map in this repository uses the 26 radar sites in KMA API Hub data; the checkpoints
were trained with four more sites. With the 26-site map, CSI20 at +60 min on the same live cases is
0.338 (training map: 0.3375).

Held-out test split (76 cases), satellite IR 10.5 µm RMSE (2 km): 4.21 / 6.35 / 9.09 K at
+30 / +60 / +120 min (US zero-shot: 20.3 / 21.5 / ~21.5 K).

## Limitations

- Live (real-time) validation covers **one winter day** (2026-12-02). The held-out test split includes
  summer convective episodes, but summer convection, Changma and typhoons have no live validation yet.
- The 2 km radar model **over-forecasts echo area at +120 min** (test frequency bias 1.34).
- The satellite model runs **warm at long leads** (+1.9 K IR bias at +120 min): clouds may dissipate
  too early.
- The better Stage A satellite checkpoints of this run were not kept; released weights are Stage B.
- Ensemble size 1 in all numbers above.

## Data

Not redistributed. To reproduce you need:
- GK2A AMI L1B (VI006, SW038, WV063/069/073, IR105 …) from the National Meteorological Satellite
  Center (NMSC) / KMA API Hub.
- KMA radar composites (HSR, CMX) and lightning from the KMA API Hub (an API key is required).

`scripts/scan_episodes.py`, `scripts/run_backfill.py` and `scripts/build_shards.py` build the
training shards from those sources.

## Quick start

```bash
pip install -e .[dev,data,train]      # plus earth2studio==0.20.0 and its StormScope extras
python -m pytest -q
python scripts/train.py --config configs/kr_2km_compact_tier_m_mi300x.yaml --help
```

On AMD ROCm: `STORMSCOPE_NATTEN_BACKEND=sdpa` (or call
`stormscope_kr.model.rocm_compat.configure_natten_backend("sdpa")` before loading the model).

## License

- Code in this repository: Apache License 2.0 (see `LICENSE`).
- Model weights derived from NVIDIA StormScope are distributed separately under the
  **NVIDIA Open Model License** — see `NOTICE`. 2 km package: [spaceforgalaxy/stormscope-kr-2km](https://huggingface.co/spaceforgalaxy/stormscope-kr-2km).

## Acknowledgements

NVIDIA Earth-2 team for StormScope and earth2studio; Korea Meteorological Administration and the
National Meteorological Satellite Center for GK2A and radar data.

---

## 한국어 요약

NVIDIA StormScope(미국 GOES 위성 + MRMS 레이더 초단기 예측 모델)를 **천리안 2A(GK2A) 위성과 기상청
레이더**에 맞게 미세조정한 코드입니다. 0–2시간 위성 영상·레이더 예측을 만듭니다.

**한반도 위성영상 예측(GK-2A, 천리안위성 2A호)**과 **한반도 레이더 예측(기상청 레이더 합성)**을 하는 AI 초단기 예측(나우캐스팅) 모델입니다.

- **위성 예측**: 2026-12-02 겨울 실시간 22건에서 IR 10.5 µm 오차가 미국 원본보다 +60분 12%, +120분 21%
  낮습니다(5.82 K vs 6.61 K, 7.63 K vs 9.61 K). 비교한 모든 사례에서 더 좋았습니다.
- **레이더 예측**: CSI20(+60분) 0.337로 미국 원본 0.262보다 높습니다.
- **한계**: 실시간 검증은 겨울 하루치뿐입니다(시험 분할에는 여름 대류 사례 포함). +120분 레이더 과대예측(bias 1.34), 위성 온난 편향(+1.9 K)이
  있습니다. **공식 예보가 아닌 연구용**입니다.
- **배울 점**: 좌표 정규화 상수를 실제 속성(`_CENTRAL_LAT_CONSTANT` 등)에 넣어야 하고, 위성·레이더 모델
  모두 같은 상수로 추론해야 합니다. AMD GPU는 `rocm_compat.py`로 NATTEN 없이 학습·추론할 수 있습니다.
- 학습 데이터(기상청·국가기상위성센터)는 포함하지 않습니다.
