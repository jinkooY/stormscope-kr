"""Tests for scripts/run_amd_mi300x.py budget split, per-stage sync, and GOES init tracking."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_amd_mi300x.py"


@pytest.fixture()
def orch():
    spec = importlib.util.spec_from_file_location("run_amd_mi300x_under_test", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_training_deadline_reserves_eval_hours(orch):
    start, deadline = 1000.0, 1000.0 + 28 * 3600.0
    assert orch._training_deadline(deadline, start, 1.5) == pytest.approx(deadline - 1.5 * 3600.0)


def test_training_deadline_reserve_capped_at_half_budget(orch):
    start, deadline = 0.0, 2 * 3600.0
    assert orch._training_deadline(deadline, start, 5.0) == pytest.approx(3600.0)
    assert orch._training_deadline(deadline, start, -1.0) == pytest.approx(deadline)


def test_sync_noop_without_command(orch, tmp_path):
    assert orch._maybe_sync_results(None, cwd=tmp_path, env={}) is None


def test_sync_failure_and_timeout_do_not_raise(orch, tmp_path):
    env = dict(__import__("os").environ)
    py = sys.executable
    assert orch._maybe_sync_results(f'"{py}" -c "raise SystemExit(3)"', cwd=tmp_path, env=env) == 3
    rc = orch._maybe_sync_results(
        f'"{py}" -c "import time; time.sleep(5)"', cwd=tmp_path, env=env, reason="t", timeout_s=0.5
    )
    assert rc == -1


def _fake_pkg(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "registry.json").write_text("{}", encoding="utf-8")
    return path


def test_session2_stage_order_deadlines_and_syncs(orch, tmp_path, monkeypatch):
    work_root = tmp_path / "work"
    base_pkg = _fake_pkg(work_root / "hf_goes_mrms")
    events: list[tuple] = []

    def fake_train(*, cfg_path, init_pkg, work_root, deadline_monotonic, **_kw):
        tag = Path(cfg_path).stem
        events.append(("train", tag, Path(init_pkg).name, deadline_monotonic))
        return _fake_pkg(work_root / "repacked" / tag)

    def fake_eval(*, tag, goes_coord_profile, deadline_monotonic, **_kw):
        events.append(("eval", tag, goes_coord_profile, deadline_monotonic))

    def fake_sync(sync_cmd, *, reason="final", **_kw):
        events.append(("sync", reason))
        return 0

    monkeypatch.setattr(orch, "_run_train_and_repack", fake_train)
    monkeypatch.setattr(orch, "_run_mrms_gate_eval", fake_eval)
    monkeypatch.setattr(orch, "_maybe_sync_results", fake_sync)

    rc = orch.main(
        [
            "--mode",
            "session2",
            "--work-root",
            str(work_root),
            "--max-hours",
            "10",
            "--eval-reserve-hours",
            "2",
            "--sync-cmd",
            "true",
        ]
    )
    assert rc == 0

    kinds = [e[0] for e in events]
    assert kinds == [
        "train", "sync",  # MRMS 3km
        "train", "sync",  # MRMS 2km
        "train", "sync",  # GOES 3km
        "train", "sync",  # GOES 2km
        "eval", "sync",   # coupled 3km
        "eval", "sync",   # coupled 2km + final
    ]
    trains = [e for e in events if e[0] == "train"]
    evals = [e for e in events if e[0] == "eval"]
    assert [t[1] for t in trains] == [
        "kr_3km_tier_m_usbase_mi300x",  # US original warm start is the default 3km arm
        "kr_2km_compact_tier_m_mi300x",
        "kr_goes_3km_tier_m_mi300x",
        "kr_goes_2km_compact_tier_m_mi300x",
    ]
    # Training stops 2h before the hard deadline that evaluations get.
    assert all(e[3] - t[3] == pytest.approx(2 * 3600.0, abs=5.0) for t in trains for e in evals)
    assert all(e[2] == "kr_v1" for e in evals)

    # Session 1 package absent -> GOES 3km starts from the US base, and the status json says so.
    assert trains[0][2] == base_pkg.name
    assert Path(trains[1][2]).name == "kr_3km_tier_m_usbase_mi300x"
    assert trains[2][2] == base_pkg.name
    status = json.loads((work_root / "amd_mi300x_session2_status.json").read_text(encoding="utf-8"))
    assert status["goes_3km_init"]["source"] == "us_zero_shot_base"
    assert status["eval_reserve_hours_effective"] == pytest.approx(2.0)
    assert [s["reason"] for s in status["syncs"]][-1] == "session2_final"


def test_session2_uses_explicit_goes_init_pkg(orch, tmp_path, monkeypatch):
    work_root = tmp_path / "work"
    _fake_pkg(work_root / "hf_goes_mrms")
    goes_init = _fake_pkg(tmp_path / "kr_goes_3km_custom")
    inits: dict[str, str] = {}

    def fake_train(*, cfg_path, init_pkg, work_root, **_kw):
        inits[Path(cfg_path).stem] = str(init_pkg)
        return _fake_pkg(work_root / "repacked" / Path(cfg_path).stem)

    monkeypatch.setattr(orch, "_run_train_and_repack", fake_train)
    monkeypatch.setattr(orch, "_run_mrms_gate_eval", lambda **_kw: None)

    assert orch.main(["--mode", "session2", "--work-root", str(work_root), "--goes-3km-pkg", str(goes_init)]) == 0
    assert inits["kr_goes_3km_tier_m_mi300x"] == str(goes_init)
    status = json.loads((work_root / "amd_mi300x_session2_status.json").read_text(encoding="utf-8"))
    assert status["goes_3km_init"]["source"] == "korean_goes_pkg"


def test_session2_usbase_ab_and_live_gate6(orch, tmp_path, monkeypatch):
    work_root = tmp_path / "work"
    base_pkg = _fake_pkg(work_root / "hf_goes_mrms")
    inits: dict[str, str] = {}
    evals: list[str] = []
    gate6: list[dict] = []

    def fake_train(*, cfg_path, init_pkg, work_root, **_kw):
        inits[Path(cfg_path).stem] = str(init_pkg)
        return _fake_pkg(work_root / "repacked" / Path(cfg_path).stem)

    monkeypatch.setattr(orch, "_run_train_and_repack", fake_train)
    monkeypatch.setattr(orch, "_run_mrms_gate_eval", lambda *, tag, **_kw: evals.append(tag))
    monkeypatch.setattr(orch, "_run_live_gate6", lambda **kw: gate6.append(kw))

    live = tmp_path / "live_cases"
    live.mkdir()
    inv = tmp_path / "inv.npz"
    inv.write_bytes(b"")
    rc = orch.main(
        ["--mode", "session2", "--work-root", str(work_root), "--mrms-3km-ab", "--mrms-2km-from", "usbase",
         "--live-cases", str(live), "--live-inv", str(inv)]
    )
    assert rc == 0
    assert inits["kr_3km_tier_m_usbase_mi300x"] == str(base_pkg)
    assert Path(inits["kr_2km_compact_tier_m_mi300x"]).name == "kr_3km_tier_m_usbase_mi300x"
    assert "kr_3km_tier_m_usbase_coupled" in evals
    assert len(gate6) == 1 and gate6[0]["live_cases"] == live
    assert Path(gate6[0]["mrms_pkg"]).name == "kr_2km_compact_tier_m_mi300x"


def test_session2_skip_goes_and_2km_only_reuses_3km_pkg(orch, tmp_path, monkeypatch):
    work_root = tmp_path / "work"
    _fake_pkg(work_root / "hf_goes_mrms")
    prev_3km = _fake_pkg(work_root / "repacked" / "kr_3km_tier_m_usbase_mi300x")
    inits: dict[str, str] = {}
    evals: list[tuple[str, str]] = []

    def fake_train(*, cfg_path, init_pkg, work_root, **_kw):
        inits[Path(cfg_path).stem] = str(init_pkg)
        return _fake_pkg(work_root / "repacked" / Path(cfg_path).stem)

    monkeypatch.setattr(orch, "_run_train_and_repack", fake_train)
    monkeypatch.setattr(orch, "_run_mrms_gate_eval", lambda *, tag, goes_coord_profile, **_kw: evals.append((tag, goes_coord_profile)))

    assert orch.main(["--mode", "session2", "--work-root", str(work_root), "--skip-goes", "--mrms-res", "2km"]) == 0
    assert list(inits) == ["kr_2km_compact_tier_m_mi300x"]  # no 3km, no GOES
    assert inits["kr_2km_compact_tier_m_mi300x"] == str(prev_3km)
    assert evals == [("kr_2km_compact_tier_m_coupled", "us_shift")]
    status = json.loads((work_root / "amd_mi300x_session2_status.json").read_text(encoding="utf-8"))
    assert status["mrms_2km_init"]["from"] == "usbase"
    assert status["goes_3km_init"]["skipped"] is True


def test_session2_mrms_none_trains_goes_only_and_reuses_mrms(orch, tmp_path, monkeypatch):
    work_root = tmp_path / "work"
    base_pkg = _fake_pkg(work_root / "hf_goes_mrms")
    prev_3km = _fake_pkg(work_root / "repacked" / "kr_3km_tier_m_usbase_mi300x")
    prev_2km = _fake_pkg(work_root / "repacked" / "kr_2km_compact_tier_m_mi300x")
    inits: dict[str, str] = {}
    evals: list[tuple[str, str, str, str]] = []

    def fake_train(*, cfg_path, init_pkg, work_root, **_kw):
        inits[Path(cfg_path).stem] = str(init_pkg)
        return _fake_pkg(work_root / "repacked" / Path(cfg_path).stem)

    monkeypatch.setattr(orch, "_run_train_and_repack", fake_train)
    monkeypatch.setattr(
        orch, "_run_mrms_gate_eval",
        lambda *, tag, mrms_pkg, goes_pkg, goes_coord_profile, **_kw: evals.append(
            (tag, Path(mrms_pkg).name, Path(goes_pkg).name, goes_coord_profile)),
    )
    assert orch.main(["--mode", "session2", "--work-root", str(work_root), "--mrms-res", "none"]) == 0
    assert list(inits) == ["kr_goes_3km_tier_m_mi300x", "kr_goes_2km_compact_tier_m_mi300x"]  # GOES only
    assert inits["kr_goes_3km_tier_m_mi300x"] == str(base_pkg)
    assert evals == [
        ("kr_3km_tier_m_usbase_coupled", prev_3km.name, "kr_goes_3km_tier_m_mi300x", "kr_v1"),
        ("kr_2km_compact_tier_m_coupled", prev_2km.name, "kr_goes_2km_compact_tier_m_mi300x", "kr_v1"),
    ]


def test_session2_both_arms_train_usbase_first(orch, tmp_path, monkeypatch):
    work_root = tmp_path / "work"
    _fake_pkg(work_root / "hf_goes_mrms")
    order: list[str] = []

    def fake_train(*, cfg_path, work_root, **_kw):
        order.append(Path(cfg_path).stem)
        return _fake_pkg(work_root / "repacked" / Path(cfg_path).stem)

    monkeypatch.setattr(orch, "_run_train_and_repack", fake_train)
    monkeypatch.setattr(orch, "_run_mrms_gate_eval", lambda **_kw: None)
    assert orch.main(["--mode", "session2", "--work-root", str(work_root), "--skip-goes",
                      "--mrms-3km-arms", "both", "--mrms-res", "3km"]) == 0
    assert order == ["kr_3km_tier_m_usbase_mi300x", "kr_3km_tier_m_mi300x"]


def test_probe_log_parse_and_speed_verdict(orch):
    log = "\n".join([
        '[Train] NATTEN backend configured: {"backend": "natten_flex", "is_rocm": true}',
        "[StageB r=6] step 1/4 ep=0 loss=0.5 lr=1e-06 s/step=40.00 vram=10GiB",
        "[StageB r=6] step 2/4 ep=0 loss=0.5 lr=1e-06 s/step=16.00 vram=10GiB",
        "[StageB r=6] step 3/4 ep=0 loss=0.5 lr=1e-06 s/step=17.00 vram=10GiB",
        "[StageB r=6] step 4/4 ep=0 loss=0.5 lr=1e-06 s/step=15.00 vram=10GiB",
    ])
    parsed = orch._parse_probe_log(log)
    assert parsed["s_per_step"] == pytest.approx(16.0) and parsed["natten_backend"] == "natten_flex"
    assert orch._speed_verdict({"3km": 3.1, "2km": 3.0}, ["native"])["plan"] == "plan1"
    assert orch._speed_verdict({"3km": 3.1, "2km": 2.4}, ["native"])["plan"] == "plan2"
    assert orch._speed_verdict({"3km": 1.8, "2km": 1.7}, ["native"])["plan"] == "plan2_cut_stage_a"
    assert orch._speed_verdict({"3km": 1.8, "2km": 1.7}, ["sdpa_na2d"])["stop_loss"]
    assert orch._speed_verdict({"3km": 1.4, "2km": 3.0}, ["native"])["stop_loss"]
    assert orch._speed_verdict({"3km": None, "2km": 3.0}, ["native"])["stop_loss"]


def test_phase0_stop_loss_exit_code(orch, tmp_path, monkeypatch):
    work_root = tmp_path / "work"
    _fake_pkg(work_root / "hf_goes_mrms")
    monkeypatch.setattr(orch, "_run_pg_with_deadline", lambda *a, **k: (0, False))
    slow = {"3km": 40.0, "2km": 60.0}  # A6000 48.4 / 71.7 s -> ratio ~1.2
    monkeypatch.setattr(
        orch,
        "_run_stageb_speed_probe",
        lambda *, label, **_kw: {"speed_ratio": round(orch.A6000_STAGEB_R6_S_PER_STEP[label] / slow[label], 3),
                                 "natten_backend": "native"},
    )
    assert orch.main(["--mode", "phase0", "--work-root", str(work_root)]) == orch.EXIT_STOP_LOSS
    status = json.loads((work_root / "amd_mi300x_phase0_status.json").read_text(encoding="utf-8"))
    assert status["current_step"] == "stop_loss" and status["speed_verdict"]["stop_loss"]


def test_probe_config_is_rollout6_batch1(orch, tmp_path):
    import yaml

    out = tmp_path / "probe.yaml"
    orch._write_probe_config(orch._REPO / orch.PROBE_CONFIGS["2km"], out, "2km", 4)
    b = yaml.safe_load(out.read_text(encoding="utf-8"))["stage_b"]
    assert (b["rollout_steps"], b["batch_size"], b["grad_accum"], b["max_steps"]) == (6, 1, 1, 4)
    assert b["rollout_curriculum"] == [{"steps": 4, "rollout_steps": 6, "batch_size": 1, "grad_accum": 1}]


def test_phase0_probe_only_skips_kernel_checks_and_passes(orch, tmp_path, monkeypatch):
    work_root = tmp_path / "work"
    _fake_pkg(work_root / "hf_goes_mrms")
    kernel_calls: list = []
    monkeypatch.setattr(orch, "_run_pg_with_deadline", lambda *a, **k: kernel_calls.append(a) or (0, False))
    monkeypatch.setattr(
        orch, "_run_stageb_speed_probe", lambda *, label, **_kw: {"speed_ratio": 3.2, "natten_backend": "natten_flex"}
    )
    assert orch.main(["--mode", "phase0", "--probe-only", "--work-root", str(work_root)]) == 0
    assert kernel_calls == []
    status = json.loads((work_root / "amd_mi300x_phase0_status.json").read_text(encoding="utf-8"))
    assert status["speed_verdict"]["plan"] == "plan1"


def test_plan_configs_shorten_stage_b_and_cut_3km_stage_a(orch, tmp_path):
    """I10: plan2 / plan2_cut_stage_a YAMLs are derived at run time (no manual edits while billing)."""
    import yaml

    repo = Path(__file__).resolve().parents[1]
    base = repo / "configs" / "kr_3km_tier_m_usbase_mi300x.yaml"
    assert orch._plan_config(base, "plan1", tmp_path) == base
    p2 = yaml.safe_load(orch._plan_config(base, "plan2", tmp_path).read_text(encoding="utf-8"))
    orig = yaml.safe_load(base.read_text(encoding="utf-8"))
    o_ph, n_ph = orig["stage_b"]["rollout_curriculum"], p2["stage_b"]["rollout_curriculum"]
    assert n_ph[0]["steps"] == o_ph[0]["steps"] // 2 and n_ph[0]["grad_accum"] == o_ph[0]["grad_accum"]
    assert [p["grad_accum"] for p in n_ph[1:]] == [max(1, p["grad_accum"] // 2) for p in o_ph[1:]]
    assert p2["stage_b"]["max_steps"] == sum(p["steps"] for p in n_ph)
    assert p2["name"] == orig["name"] and p2["stage_a"]["max_steps"] == orig["stage_a"]["max_steps"]
    cut = orch._plan_config(base, "plan2_cut_stage_a", tmp_path)
    assert cut.name == base.name
    assert yaml.safe_load(cut.read_text(encoding="utf-8"))["stage_a"]["max_steps"] == 10_000
    two = repo / "configs" / "kr_2km_compact_tier_m_mi300x.yaml"
    cut2 = yaml.safe_load(orch._plan_config(two, "plan2_cut_stage_a", tmp_path).read_text(encoding="utf-8"))
    assert cut2["stage_a"]["max_steps"] == yaml.safe_load(two.read_text(encoding="utf-8"))["stage_a"]["max_steps"]


def test_session2_auto_plan_uses_phase0_verdict_and_refuses_stop_loss(orch, tmp_path, monkeypatch):
    work_root = tmp_path / "work"
    _fake_pkg(work_root / "hf_goes_mrms")
    cfgs: list[str] = []

    def fake_train(*, cfg_path, work_root, **_kw):
        cfgs.append(str(cfg_path))
        return _fake_pkg(work_root / "repacked" / Path(cfg_path).stem)

    monkeypatch.setattr(orch, "_run_train_and_repack", fake_train)
    monkeypatch.setattr(orch, "_run_mrms_gate_eval", lambda **_kw: None)
    phase0 = work_root / "amd_mi300x_phase0_status.json"
    phase0.write_text(json.dumps({"speed_verdict": {"plan": "plan2", "reason": "ratio 2.4"}}), encoding="utf-8")
    assert orch.main(["--mode", "session2", "--work-root", str(work_root), "--skip-goes", "--mrms-res", "3km"]) == 0
    assert cfgs and all("plan_configs" in c and "plan2" in c for c in cfgs)
    status = json.loads((work_root / "amd_mi300x_session2_status.json").read_text(encoding="utf-8"))
    assert status["train_plan"]["plan"] == "plan2"

    phase0.write_text(json.dumps({"speed_verdict": {"plan": "stop_loss"}}), encoding="utf-8")
    cfgs.clear()
    assert orch.main(["--mode", "session2", "--work-root", str(work_root), "--skip-goes"]) == orch.EXIT_STOP_LOSS
    assert cfgs == []


def test_gate_eval_command_parses_with_evaluate_gate_cli(orch, tmp_path, monkeypatch):
    """The 4-Gate step must use flags evaluate_gate.py accepts (it once passed --eval-npz)."""
    import argparse

    cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmds.append([str(c) for c in cmd])
        if "infer_eval_npz.py" in cmds[-1][1]:
            out = Path(cmds[-1][cmds[-1].index("--out-npz") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"")
        return 0, False

    monkeypatch.setattr(orch, "_run_pg_with_deadline", fake_run)
    orch._run_mrms_gate_eval(
        tag="t", cfg_path=tmp_path / "c.yaml", mrms_pkg=tmp_path / "m", goes_pkg=tmp_path / "g",
        goes_coord_profile="us_shift", base_pkg=tmp_path / "b", shards_dir=tmp_path / "s",
        split="test", work_root=tmp_path, repo_dir=Path(_SCRIPT).parents[1], env={},
        deadline_monotonic=1e18, status={"steps": {}}, update_fn=lambda *a: None,
    )
    gate_cmd = next(c for c in cmds if c[1].endswith("evaluate_gate.py"))

    spec = importlib.util.spec_from_file_location("evaluate_gate_under_test", gate_cmd[1])
    gate_mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(gate_mod)

    parsed: dict = {}
    real_parse = argparse.ArgumentParser.parse_args

    class _Parsed(Exception):
        pass

    def capture(self, args=None, namespace=None):
        parsed["ns"] = real_parse(self, args, namespace)
        raise _Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(_Parsed):
        gate_mod.run_cli(gate_cmd[2:])
    ns = parsed["ns"]
    assert ns.npz is not None and ns.npz.name == "eval_test_t.npz"
    assert ns.telemetry is not None and ns.declared_split == "test" and ns.no_fail_exit
