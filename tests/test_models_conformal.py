import numpy as np

from aas.conformal import ACI
from aas.data.synthetic import make_stream
from aas.engine import run_stream
from aas.llm import ACTION_SCHEMA, LLMController, MockAdapter, rule_like_policy
from aas.metrics import summarize
from aas.models import DriftRefit, FrozenLinear, HedgeEnsemble, OnlineRLS, RollingLinear, build_library


def test_adaptive_models_beat_frozen_after_drift():
    s = make_stream("S1", d=10, T=3000, seed=2)
    res = {}
    for name, m in {"frozen": FrozenLinear(500), "rolling": RollingLinear(), "rls": OnlineRLS(10), "drift": DriftRefit()}.items():
        res[name] = summarize(run_stream(s, m), 500, s.change_points)["mse_regime1"]
    assert all(res[k] < res["frozen"] for k in ("rolling", "rls", "drift"))
    assert res["drift"] < res["rolling"]


def test_hedge_weights_track_better_member():
    s = make_stream("S0", d=5, T=800, seed=0)
    members = {"good": OnlineRLS(5), "bad": FrozenLinear(10)}  # frozen on 10 samples is terrible
    h = HedgeEnsemble(members, eta=0.5, share=0.0)
    run_stream(s, h)
    assert h.w[0] > 0.95


def test_rls_handles_high_dim_small_window():
    s = make_stream("S5", d=120, T=700, seed=0)
    log = run_stream(s, OnlineRLS(120, lam=0.99, delta=1.0))
    assert np.isfinite(log.yhat).all()


def test_aci_coverage_near_target_and_alpha_bounded():
    s = make_stream("S1", d=8, T=4000, seed=0)
    aci = ACI(alpha=0.1, gamma=0.02)
    log = run_stream(s, RollingLinear(), aci)
    m = summarize(log, 500, s.change_points)
    assert 0.85 <= m["coverage"] <= 0.95
    assert all(0.0 <= a <= 1.0 for a in aci.alpha_history)


def test_aci_radius_infinite_before_min_scores():
    aci = ACI(min_scores=5)
    assert aci.radius() == float("inf")
    for i in range(5):
        aci.update(0.0, -np.inf, np.inf, 1.0 * i)
    assert np.isfinite(aci.radius())


def test_llm_controller_mock_path_and_trace(tmp_path):
    s = make_stream("S1", d=6, T=1500, seed=0)
    from aas.control import ActionValidator, ControlledModel, ValidatorConfig

    ctrl = LLMController(MockAdapter(rule_like_policy), trace_path=tmp_path / "trace.jsonl")
    cm = ControlledModel(build_library(6, 200), ctrl, ActionValidator(ValidatorConfig()), decision_interval=100)
    log = run_stream(s, cm)
    assert ctrl.n_calls == log.extra["decisions"] > 0
    lines = (tmp_path / "trace.jsonl").read_text().strip().splitlines()
    assert len(lines) == ctrl.n_calls
    assert log.extra["actions"] > 0


def test_llm_bad_json_counts_as_invalid_not_crash():
    s = make_stream("S0", d=4, T=400, seed=0)
    from aas.control import ActionValidator, ControlledModel, ValidatorConfig

    ctrl = LLMController(MockAdapter(lambda st: {"action": "switch", "target_model": 42}))
    cm = ControlledModel(build_library(4, 100), ctrl, ActionValidator(ValidatorConfig()), decision_interval=100)
    log = run_stream(s, cm)
    assert log.extra["invalid_actions"] == log.extra["decisions"] and log.extra["actions"] == 0


def test_action_schema_is_closed():
    assert ACTION_SCHEMA["additionalProperties"] is False and set(ACTION_SCHEMA["properties"]["action"]["enum"]) == {"keep", "update", "retune", "switch", "ensemble"}


def test_interval_score_and_rolling_coverage_reported():
    s = make_stream("S0", d=5, T=2000, seed=0)
    m = summarize(run_stream(s, RollingLinear(), ACI()), 500, [], alpha=0.1)
    assert m["interval_score"] >= m["interval_width"] and 0 <= m["rolling_coverage_min"] <= m["coverage"] <= m["rolling_coverage_max"] <= 1


def test_rls_stays_positive_definite_on_long_streams():
    """Regression: forgetting-factor RLS lost positive definiteness late in the stream (seed 105, d=20)."""
    s = make_stream("S0", d=20, T=6000, seed=105)
    m = OnlineRLS(20)
    log = run_stream(s, m)
    sq = (log.y - log.yhat) ** 2
    assert sq[-50:].max() < 50 and np.linalg.eigvalsh(m.P)[0] > 0
    assert summarize(log, 500, [])["preq_mse"] < 1.3
