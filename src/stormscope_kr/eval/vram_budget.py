"""Gate 4 evaluator: operational laptop 6GB (--low-vram) VRAM and cycle latency budget."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping

MAX_CUDA_RESERVED_GIB: float = 3.5
TARGET_CYCLE_TIME_MIN: float = 6.5
OPERATIONAL_CADENCE_MIN: float = 10.0
REQUIRED_ROLLOUT_STEPS: int = 12


@dataclass(frozen=True)
class RuntimeBudgetTelemetry:
    """Operational inference telemetry for Gate 4 verification."""

    peak_cuda_reserved_gib: float
    cycle_time_s: float
    low_vram: bool = True
    n_steps: int = REQUIRED_ROLLOUT_STEPS
    mdlus_load_ok: bool = True
    peak_cuda_allocated_gib: float | None = None
    load_s: float | None = None
    run_s: float | None = None
    cpu_ram_peak_gib: float | None = None
    device_name: str | None = None

    @property
    def cycle_time_min(self) -> float:
        return float(self.cycle_time_s / 60.0)

    def validate(self) -> None:
        if not math.isfinite(self.peak_cuda_reserved_gib) or self.peak_cuda_reserved_gib < 0.0:
            raise ValueError(
                f"peak_cuda_reserved_gib must be finite and >= 0, got {self.peak_cuda_reserved_gib!r}"
            )
        if not math.isfinite(self.cycle_time_s) or self.cycle_time_s < 0.0:
            raise ValueError(f"cycle_time_s must be finite and >= 0, got {self.cycle_time_s!r}")
        if self.n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {self.n_steps!r}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cycle_time_min"] = self.cycle_time_min
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuntimeBudgetTelemetry:
        if "profile" in data and "peak_cuda_reserved_gib" not in data:
            return telemetry_from_probe_metrics(data)
        cycle_s = data.get("cycle_time_s")
        if cycle_s is None and "cycle_time_min" in data:
            cycle_s = float(data["cycle_time_min"]) * 60.0
        if cycle_s is None:
            load_val = float(data.get("load_s") or 0.0)
            run_raw = data.get("run_s")
            if isinstance(run_raw, (list, tuple)):
                run_val = float(sum(float(x) for x in run_raw))
            elif run_raw is not None:
                run_val = float(run_raw)
            else:
                raise KeyError("Telemetry must specify 'cycle_time_s', 'cycle_time_min', or 'run_s'.")
            cycle_s = load_val + run_val

        return cls(
            peak_cuda_reserved_gib=float(data["peak_cuda_reserved_gib"]),
            cycle_time_s=float(cycle_s),
            low_vram=bool(data.get("low_vram", True)),
            n_steps=int(data.get("n_steps", REQUIRED_ROLLOUT_STEPS)),
            mdlus_load_ok=bool(data.get("mdlus_load_ok", True)),
            peak_cuda_allocated_gib=(
                float(data["peak_cuda_allocated_gib"])
                if data.get("peak_cuda_allocated_gib") is not None
                else None
            ),
            load_s=float(data["load_s"]) if data.get("load_s") is not None else None,
            run_s=float(data["run_s"]) if isinstance(data.get("run_s"), (int, float)) else None,
            cpu_ram_peak_gib=(
                float(data["cpu_ram_peak_gib"])
                if data.get("cpu_ram_peak_gib") is not None
                else None
            ),
            device_name=str(data["device_name"]) if data.get("device_name") is not None else None,
        )


def telemetry_from_probe_metrics(
    metrics: Mapping[str, Any],
    *,
    cycle_time_s: float | None = None,
    mdlus_load_ok: bool = True,
    include_load_in_cycle: bool = True,
) -> RuntimeBudgetTelemetry:
    """Parse `run_probe_radar.py` / `mrms_radar_cycle.py` `metrics.json` into RuntimeBudgetTelemetry."""
    profile = metrics.get("profile")
    if not isinstance(profile, Mapping):
        raise KeyError("Probe metrics dictionary missing 'profile' mapping.")
    if "vram_peak_reserved_gib" not in profile:
        raise KeyError("Probe profile missing 'vram_peak_reserved_gib'.")

    load_s = float(metrics.get("load_s", 0.0))
    run_raw = metrics.get("run_s", 0.0)
    if isinstance(run_raw, (list, tuple)):
        run_s = float(sum(float(x) for x in run_raw))
    else:
        run_s = float(run_raw)

    total_cycle_s = (
        float(cycle_time_s)
        if cycle_time_s is not None
        else ((load_s + run_s) if include_load_in_cycle else run_s)
    )
    leads = metrics.get("leads")
    n_steps = len(leads) if isinstance(leads, (list, tuple)) and len(leads) > 0 else int(
        metrics.get("n_steps", REQUIRED_ROLLOUT_STEPS)
    )

    return RuntimeBudgetTelemetry(
        peak_cuda_reserved_gib=float(profile["vram_peak_reserved_gib"]),
        peak_cuda_allocated_gib=(
            float(profile["vram_peak_alloc_gib"])
            if profile.get("vram_peak_alloc_gib") is not None
            else None
        ),
        cycle_time_s=total_cycle_s,
        load_s=load_s,
        run_s=run_s,
        low_vram=bool(metrics.get("low_vram", False)),
        n_steps=n_steps,
        mdlus_load_ok=bool(metrics.get("mdlus_load_ok", mdlus_load_ok)),
        cpu_ram_peak_gib=(
            float(profile["cpu_ram_peak_gib"])
            if profile.get("cpu_ram_peak_gib") is not None
            else None
        ),
        device_name=str(profile["device_name"]) if profile.get("device_name") is not None else None,
    )


@dataclass(frozen=True)
class Gate4BudgetResult:
    passed: bool
    checks: dict[str, bool]
    reasons: list[str]
    telemetry: RuntimeBudgetTelemetry
    max_cuda_reserved_gib: float
    max_cycle_time_min: float
    operational_cadence_min: float
    vram_margin_gib: float
    latency_margin_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": dict(self.checks),
            "reasons": list(self.reasons),
            "telemetry": self.telemetry.to_dict(),
            "thresholds": {
                "max_cuda_reserved_gib": self.max_cuda_reserved_gib,
                "max_cycle_time_min": self.max_cycle_time_min,
                "operational_cadence_min": self.operational_cadence_min,
            },
            "margins": {
                "vram_margin_gib": self.vram_margin_gib,
                "latency_margin_s": self.latency_margin_s,
            },
        }


def evaluate_vram_budget(
    telemetry: RuntimeBudgetTelemetry | Mapping[str, Any],
    *,
    max_cuda_reserved_gib: float = MAX_CUDA_RESERVED_GIB,
    max_cycle_time_min: float = TARGET_CYCLE_TIME_MIN,
    operational_cadence_min: float = OPERATIONAL_CADENCE_MIN,
    min_steps: int = REQUIRED_ROLLOUT_STEPS,
    require_low_vram: bool = True,
    require_mdlus_load: bool = True,
) -> Gate4BudgetResult:
    """Evaluate Gate 4 (6GB laptop --low-vram CUDA memory & 10-min cadence latency)."""
    tel = (
        telemetry
        if isinstance(telemetry, RuntimeBudgetTelemetry)
        else RuntimeBudgetTelemetry.from_dict(telemetry)
    )
    tel.validate()

    vram_ok = tel.peak_cuda_reserved_gib <= max_cuda_reserved_gib
    publish_ok = tel.cycle_time_min <= max_cycle_time_min
    cadence_ok = tel.cycle_time_min < operational_cadence_min
    steps_ok = tel.n_steps >= min_steps
    low_vram_ok = (not require_low_vram) or tel.low_vram
    mdlus_ok = (not require_mdlus_load) or tel.mdlus_load_ok

    checks = {
        "cuda_reserved_within_budget": vram_ok,
        "cycle_within_target_publish": publish_ok,
        "cycle_within_cadence": cadence_ok,
        "full_12step_rollout": steps_ok,
        "low_vram_mode_enabled": low_vram_ok,
        "mdlus_clean_load": mdlus_ok,
    }
    reasons: list[str] = []
    if not vram_ok:
        reasons.append(
            f"Peak CUDA reserved {tel.peak_cuda_reserved_gib:.3f} GiB > {max_cuda_reserved_gib:.3f} GiB limit."
        )
    if not publish_ok:
        reasons.append(
            f"Cycle time {tel.cycle_time_min:.2f} min > target publish {max_cycle_time_min:.2f} min."
        )
    if not cadence_ok:
        reasons.append(
            f"Cycle time {tel.cycle_time_min:.2f} min >= operational cadence {operational_cadence_min:.2f} min."
        )
    if not steps_ok:
        reasons.append(f"Rollout steps {tel.n_steps} < required {min_steps} (+120 min).")
    if not low_vram_ok:
        reasons.append("--low-vram mode was not active during operational budget run.")
    if not mdlus_ok:
        reasons.append("Repackaged .mdlus + registry.json failed clean load verification.")

    passed = all(checks.values())
    return Gate4BudgetResult(
        passed=passed,
        checks=checks,
        reasons=reasons,
        telemetry=tel,
        max_cuda_reserved_gib=float(max_cuda_reserved_gib),
        max_cycle_time_min=float(max_cycle_time_min),
        operational_cadence_min=float(operational_cadence_min),
        vram_margin_gib=float(max_cuda_reserved_gib - tel.peak_cuda_reserved_gib),
        latency_margin_s=float(max_cycle_time_min * 60.0 - tel.cycle_time_s),
    )


def measure_cuda_budget(
    fn: Callable[[], Any],
    *,
    low_vram: bool = True,
    n_steps: int = REQUIRED_ROLLOUT_STEPS,
    mdlus_load_ok: bool = True,
) -> RuntimeBudgetTelemetry:
    """Execute `fn()` on CUDA and capture peak reserved/allocated VRAM and wall time."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for live VRAM budget measurement.")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    return RuntimeBudgetTelemetry(
        peak_cuda_reserved_gib=float(torch.cuda.max_memory_reserved() / (1024**3)),
        peak_cuda_allocated_gib=float(torch.cuda.max_memory_allocated() / (1024**3)),
        cycle_time_s=float(elapsed_s),
        low_vram=low_vram,
        n_steps=n_steps,
        mdlus_load_ok=mdlus_load_ok,
        device_name=str(torch.cuda.get_device_name(0)),
    )
