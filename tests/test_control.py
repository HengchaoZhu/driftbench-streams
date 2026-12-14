import numpy as np
import pytest
from pydantic import ValidationError

from aas.control import (Action, ActionValidator, ControlledModel, ControllerState, GreedyController,
                         RandomController, RuleController, ValidatorConfig)
from aas.data.synthetic import make_stream
from aas.engine import run_stream
from aas.models import build_library


def _state(**kw):
    base = dict(t=1000, n_labeled=1000, recent_rmse=2.0, baseline_rmse=1.0, drift_score=4.0, drift_alarm=True,
                coverage_90=0.9, active_model="rolling_lasso", candidate_models=["rolling_lasso", "online_rls"],
                candidate_recent_rmse={"rolling_lasso": 2.0, "online_rls": 1.2}, remaining_update_budget=5,
                steps_since_last_switch=500, history=[])
    base.update(kw)
    return ControllerState(**base)


class _Dummy:
    def active_supports_retune(self):
        return True


def test_action_schema_rejects_unknown_action():
    with pytest.raises(ValidationError):
        Action(action="create_new_model")
    with pytest.raises(ValidationError):  # an absurd window must never reach retune (deque(maxlen=2**63) raises)
        Action(action="retune", requested_window=2**63)


@pytest.mark.parametrize("action,state_kw,expect", [
    (Action(action="keep"), {}, None),
    (Action(action="switch", target_model="online_rls"), {}, None),
    (Action(action="switch", target_model="nope"), {}, "fatal: unknown"),
    (Action(action="switch", target_model="online_rls"), {"remaining_update_budget": 0}, "budget"),
    (Action(action="switch", target_model="online_rls"), {"steps_since_last_switch": 10}, "cooldown"),
    (Action(action="switch", target_model="rolling_lasso"), {}, "already active"),
    (Action(action="retune", requested_window=5000), {}, "outside"),
    (Action(action="retune", requested_window=1500), {"n_labeled": 1000}, "future data"),
    (Action(action="retune"), {}, "fatal: retune needs"),
    (Action(action="ensemble"), {"active_model": "ensemble"}, "already in ensemble"),
])
def test_validator_rules(action, state_kw, expect):
    v = ActionValidator(ValidatorConfig(cooldown=100, min_window=50, max_window=2000))
    out, why = v.validate(action, _state(**state_kw), _Dummy())
    if expect is None:
        assert why is None and out.action == action.action
    else:
        assert why is not None and expect in why and out.action == "keep"


def test_validator_disabled_still_blocks_fatal():
    v = ActionValidator(ValidatorConfig(enabled=False))
    out, why = v.validate(Action(action="switch", target_model="online_rls"), _state(remaining_update_budget=0), _Dummy())
    assert out.action == "switch" and "budget" in why  # logged but executed
    out, why = v.validate(Action(action="switch", target_model="nope"), _state(), _Dummy())
    assert out.action == "keep"
    # a budget/cooldown rejection must not mask a fatal one (the proposal would crash the run if executed)
    for bad in (Action(action="switch", target_model="nope"), Action(action="retune")):
        for state in (_state(remaining_update_budget=0), _state(steps_since_last_switch=10)):
            out, why = v.validate(bad, state, _Dummy())
            assert out.action == "keep" and why.startswith("fatal")


def test_rule_controller_decisions():
    r = RuleController()
    assert r.propose(_state(drift_alarm=False, drift_score=1.0)).action == "keep"
    assert r.propose(_state()).action == "switch"
    assert r.propose(_state(candidate_recent_rmse={"rolling_lasso": 2.0, "online_rls": 1.95})).action == "update"


def test_greedy_and_random_only_emit_valid_schema():
    s = _state()
    rnd = RandomController(seed=1, p_act=1.0)
    proposals = [rnd.propose(s) for _ in range(50)]
    for p in proposals:
        Action.model_validate(p.model_dump())
    assert {p.action for p in proposals} == {"update", "retune", "switch", "ensemble"}
    assert GreedyController().propose(s).target_model == "online_rls"


def test_budget_and_cooldown_enforced_end_to_end():
    st = make_stream("S1", d=6, T=1500, seed=0)
    cm = ControlledModel(build_library(6, 200), GreedyController(),
                         ActionValidator(ValidatorConfig(update_budget=3, cooldown=100)), decision_interval=50)
    log = run_stream(st, cm)
    assert log.extra["actions"] <= 3 and cm.budget >= 0
    switch_ts = [h["t"] for h in cm.history if h["executed"] in ("switch", "ensemble")]
    assert all(b - a >= 100 for a, b in zip(switch_ts, switch_ts[1:]))
    assert any(h["rejected"] for h in cm.history)  # greedy wants to act more than allowed


def test_controller_exceptions_become_keep():
    class Bad:
        def propose(self, s):
            return {"action": "fly"}

    st = make_stream("S0", d=4, T=400, seed=0)
    cm = ControlledModel(build_library(4, 100), Bad(), ActionValidator(ValidatorConfig()), decision_interval=100)
    log = run_stream(st, cm)
    assert log.extra["actions"] == 0 and log.extra["invalid_actions"] > 0

    class Buggy:  # a programming error is not a malformed proposal: it must not pass for a controller that keeps
        def propose(self, s):
            return None + 1

    with pytest.raises(TypeError):
        run_stream(st, ControlledModel(build_library(4, 100), Buggy(), ActionValidator(ValidatorConfig()), decision_interval=100))
    with pytest.raises(ValidationError):
        ValidatorConfig(cooldwon=5)


def test_controller_state_exposes_no_ground_truth():
    """No hidden oracle: the state schema must not carry regime ids, change points or true coefficients."""
    fields = set(ControllerState.model_fields)
    forbidden = {"regime", "change_points", "beta", "true_beta", "y_future", "future"}
    assert not (fields & forbidden)
    assert all(not any(k in f for k in ("regime", "change", "beta", "future")) for f in fields)
