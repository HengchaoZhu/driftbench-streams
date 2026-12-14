"""The engine must never reveal y_s to a model, controller or conformal object before time s + delay."""
import numpy as np

from aas.conformal import ACI
from aas.control import ActionValidator, ControlledModel, RuleController, ValidatorConfig
from aas.data.synthetic import make_stream
from aas.engine import run_stream
from aas.models import AdaptiveModel, HedgeEnsemble, OnlineRLS, RollingLinear, build_library


class Spy(AdaptiveModel):
    """Records the time at which each label index is revealed."""

    def __init__(self, stream):
        super().__init__()
        self.stream = stream
        self.t_now = -1
        self.revealed_at = {}

    def predict(self, x):
        self.t_now += 1
        return 0.0

    def _observe(self, x, y):
        # identify the sample by matching the row exactly
        idx = int(np.where((self.stream.X == x).all(axis=1))[0][0])
        assert abs(self.stream.y[idx] - y) < 1e-12
        self.revealed_at[idx] = self.t_now


def test_labels_revealed_exactly_delay_steps_later():
    for delay in (0, 7):
        s = make_stream("S1", d=4, T=200, seed=0, delay=delay)
        spy = Spy(s)
        run_stream(s, spy)
        assert len(spy.revealed_at) == 200 - delay
        assert all(t_rev == idx + delay for idx, t_rev in spy.revealed_at.items())


def test_prediction_made_before_label_arrives():
    """With delay=5 the prediction at t must equal the prediction of a model that has only seen labels < t-5+1."""
    s = make_stream("S1", d=4, T=300, seed=0, delay=5)
    from aas.models import OnlineRLS

    log = run_stream(s, OnlineRLS(d=4))
    # replay manually
    m = OnlineRLS(d=4)
    for t in range(300):
        assert abs(m.predict(s.X[t]) - log.yhat[t]) < 1e-9
        if t - 5 >= 0:
            m.observe(s.X[t - 5], s.y[t - 5])


def test_aci_interval_uses_only_revealed_scores():
    """Interval at t must not depend on y_t (no look-ahead): perturbing y_t changes nothing at t."""
    s = make_stream("S0", d=4, T=400, seed=0, delay=3)
    from aas.models import OnlineRLS

    log_a = run_stream(s, OnlineRLS(d=4), ACI(gamma=0.05, min_scores=10))
    s2 = make_stream("S0", d=4, T=400, seed=0, delay=3)
    s2.y[250] += 1000.0
    log_b = run_stream(s2, OnlineRLS(d=4), ACI(gamma=0.05, min_scores=10))
    # y_250 arrives at t = 253 and is used *after* the interval for t = 253 was emitted, so the first interval
    # that may depend on it is t = 254
    assert np.allclose(log_a.lo[:254], log_b.lo[:254]) and np.allclose(log_a.hi[:254], log_b.hi[:254])
    assert not np.isclose(log_a.hi[254], log_b.hi[254])
    assert not np.allclose(log_a.hi[254:300], log_b.hi[254:300])


def test_hedge_scores_the_prediction_it_emitted_under_delay():
    """Hedge weights must be updated with the loss of the member predictions made at time s (prequential),
    not with re-predictions by members that have since absorbed the labels revealed between s and s + delay."""
    s = make_stream("S1", d=4, T=300, seed=0, delay=5)
    lib = lambda: {"rls": OnlineRLS(d=4), "rolling": RollingLinear(window=50, refit_every=10)}
    h = HedgeEnsemble(lib(), eta=0.5, share=0.0)
    run_stream(s, h)
    ref, emitted = HedgeEnsemble(lib(), eta=0.5, share=0.0), {}
    for t in range(300):
        emitted[t] = ref.member_predictions(s.X[t])
        if t - 5 >= 0:
            ref.update_weights((emitted[t - 5] - s.y[t - 5]) ** 2)
            for m in ref.members.values():
                m.observe(s.X[t - 5], s.y[t - 5])
    assert np.allclose(np.array(h.weight_history), np.array(ref.weight_history))


def test_controller_state_only_counts_revealed_labels():
    s = make_stream("S1", d=4, T=400, seed=0, delay=20)
    cm = ControlledModel(build_library(4, 100), RuleController(), ActionValidator(ValidatorConfig(min_window=20)),
                         decision_interval=50)
    run_stream(s, cm)
    assert cm.n_seen == 400 - 20
    assert all(h["t"] <= 380 for h in cm.history)


def test_controlled_model_sees_a_label_only_after_its_delay():
    """Perturbing y_s must leave forecasts, intervals and controller decisions untouched up to t = s + delay."""
    def run(bump):
        s = make_stream("S1", d=4, T=700, seed=0, delay=7)
        s.y[450] += bump
        cm = ControlledModel(build_library(4, 100), RuleController(), ActionValidator(ValidatorConfig(min_window=20)), decision_interval=50)
        return run_stream(s, cm, ACI(gamma=0.05, min_scores=10)), cm

    (a, cma), (b, cmb) = run(0.0), run(1000.0)
    assert np.array_equal(a.yhat[:458], b.yhat[:458]) and np.array_equal(a.hi[:458], b.hi[:458])
    assert not np.allclose(a.yhat[458:], b.yhat[458:])
    assert [h for h in cma.history if h["t"] <= 450] == [h for h in cmb.history if h["t"] <= 450]


def test_ensemble_action_equals_the_hedge_baseline():
    """The controller's `ensemble` mode and B4 must be the same predictor, also under label delay."""
    class EnsembleAtOnce:
        def propose(self, s):
            from aas.control import Action
            return Action(action="ensemble" if s.active_model != "ensemble" else "keep")

    for delay in (0, 5):
        s = make_stream("S1", d=4, T=600, seed=0, delay=delay)
        cm = ControlledModel(build_library(4, 100), EnsembleAtOnce(), ActionValidator(ValidatorConfig(cooldown=0)), decision_interval=1)
        hedge = HedgeEnsemble(build_library(4, 100), eta=0.1, share=0.01)
        a, b = run_stream(s, cm), run_stream(make_stream("S1", d=4, T=600, seed=0, delay=delay), hedge)
        first = delay + 1  # the mixture is active from the first decision, taken when the first label arrives
        assert np.allclose(a.yhat[first:], b.yhat[first:])
