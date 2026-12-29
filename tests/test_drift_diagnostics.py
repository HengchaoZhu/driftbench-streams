"""Compare predictions at issue and at label arrival on matched observations."""
import numpy as np
import pytest

from aas.control import ActionValidator, ControlledModel, KeepController, ValidatorConfig
from aas.data.synthetic import make_stream
from aas.engine import run_stream
from aas.experiments import BASELINE_POOL, build_method, run_one
from aas.metrics import summarize
from aas.models import DriftRefit, HedgeEnsemble, OnlineRLS


def _drift():
    return DriftRefit(kind="ridge", window=80, refit_every=10)


@pytest.mark.parametrize("wrapper", ["standalone", "hedge", "shadow"])
def test_delayed_b3_uses_its_own_forecast_and_pre_update_refit(wrapper):
    stream = make_stream("S1", d=4, T=180, delay=7, warmup=35, seed=8)
    pool = {"online_rls": OnlineRLS(4), "drift_refit": _drift()}
    if wrapper == "hedge":
        model = HedgeEnsemble(pool)
    elif wrapper == "shadow":
        model = ControlledModel(pool, KeepController(), ActionValidator(ValidatorConfig()), initial="online_rls")
    else:
        model = pool["drift_refit"]
    log = run_stream(stream, model)

    # Independently replay the candidate, including regular refits while labels are in flight.
    reference = _drift()
    issued, pairs = [], []
    for t, x in enumerate(stream.X):
        issued.append(reference.predict(x))
        s = t - stream.delay
        if s >= 0:
            pairs.append((issued[s], reference.predict(stream.X[s])))
            reference.observe(stream.X[s], stream.y[s])
    np.testing.assert_allclose(log.b3_predictions, pairs)
    if wrapper != "standalone":
        assert not np.allclose(log.yhat, issued)
    assert pool["drift_refit"].n_seen == len(pairs)

    start = 56  # later than warm-up, as in a held-out test period
    scores = summarize(log, start, stream.change_points)
    assert scores["b3_n_alarms"] == len(pool["drift_refit"].alarms)
    sent, recomputed = np.array(pairs[start:]).T
    targets = stream.y[start:len(pairs)]
    assert scores["b3_n_revealed"] == len(targets)
    assert scores["b3_n_changed"] == np.count_nonzero(abs(sent - recomputed) > 1e-8) > 0
    assert scores["b3_emitted_mse"] == pytest.approx(np.mean((sent - targets) ** 2))
    assert scores["b3_recomputed_mse"] == pytest.approx(np.mean((recomputed - targets) ** 2))
    assert scores["preq_mse"] == pytest.approx(np.mean((log.yhat[start:] - stream.y[start:]) ** 2))


@pytest.mark.parametrize("delay", [0, 7])
@pytest.mark.parametrize("method,retained", [("B3_drift_refit", 50), ("B3_keep500", 500)])
def test_alarm_refits_only_on_retained_revealed_labels(monkeypatch, delay, method, retained):
    # At label 525, exactly 25 targets in either buffer are one. An intercept-only
    # fit makes the next forecast reveal exactly how many labels were retained.
    stream = make_stream("S0", d=4, T=526 + delay, delay=delay, warmup=300)
    stream.X.fill(0)
    stream.y[:500] = 0
    stream.y[500:526] = 1
    stream.y[526:] = 1000  # unrevealed
    model = build_method(method, stream, {"linear_kind": "ridge"}, seed=0)
    assert model.base.kind == "ridge"
    assert "B3_keep500" not in BASELINE_POOL
    monkeypatch.setattr(model.detector, "update", lambda loss: model.n_seen == 525)
    log = run_stream(stream, model)
    assert log.extra["alarms"] == [525]
    assert log.n_refits == 11  # ten periodic fits and one alarm
    assert log.yhat[-2] == 0
    assert log.yhat[-1] == pytest.approx(25 / retained)
    assert summarize(log, stream.warmup, [])["b3_n_alarms"] == 1
    second = run_stream(stream, model)
    counts = summarize(second, stream.warmup, [])
    assert second.extra["alarms"] == []
    assert counts["b3_n_alarms"] == counts["false_alarms"] == 0
    assert counts["n_refits"] == 10  # only periodic fits in the second run
    assert model.n_refits == log.n_refits + second.n_refits == 21
    assert model.alarms == [525]  # the model still has its full history


@pytest.mark.parametrize("wrapper", ["hedge", "shadow"])
def test_reused_ensemble_reports_no_refits_without_feedback(wrapper):
    pool = {"online_rls": OnlineRLS(4), "drift_refit": _drift()}
    if wrapper == "hedge":
        model = HedgeEnsemble(pool)
    else:
        model = ControlledModel(pool, KeepController(), ActionValidator(ValidatorConfig()), initial="online_rls")
    first = run_stream(make_stream("S0", d=4, T=50, warmup=30), model)
    assert first.n_refits == model.n_refits > 0
    second = run_stream(make_stream("S0", d=4, T=50, delay=50, warmup=30), model)
    assert second.n_refits == 0
    assert model.n_refits == first.n_refits


def test_full_retention_follows_a_retuned_window_and_restarts_the_alarm_clock(monkeypatch):
    model = DriftRefit(kind="ridge", keep_after_alarm=None)
    monkeypatch.setattr(model.detector, "update", lambda loss: model.n_seen == 725)
    run_stream(make_stream("S0", d=4, T=100, warmup=30), model)
    assert model.retune(600)
    stream = make_stream("S0", d=4, T=626, warmup=300)
    stream.X.fill(0)
    stream.y[:600] = 0
    stream.y[600:] = 1
    log = run_stream(stream, model)
    assert model.alarms == [725]
    assert log.extra["alarms"] == [625]
    assert log.yhat[-1] == pytest.approx(25 / 600)


@pytest.mark.parametrize("next_delay", [0, 3])
def test_reused_hedge_pairs_only_predictions_from_the_current_stream(next_delay):
    def ensemble():
        return HedgeEnsemble({"online_rls": OnlineRLS(4), "drift_refit": _drift()})

    model, reference = ensemble(), ensemble()
    first = make_stream("S1", d=4, T=100, delay=7, warmup=30, seed=8)
    second = make_stream("S0", d=4, T=90, delay=next_delay, warmup=30, seed=9)
    for stream in (first, second):
        log = run_stream(stream, model)
        # Preserve the fitted members and weights, but pair forecasts by index within each run.
        issued = []
        for t, x in enumerate(stream.X):
            issued.append(reference.member_predictions(x))
            s = t - stream.delay
            if s >= 0:
                reference.update_weights((issued[s] - stream.y[s]) ** 2)
                for member in reference.members.values():
                    member.observe(stream.X[s], stream.y[s])
        n = stream.T - stream.delay
        np.testing.assert_allclose(log.b3_predictions[:, 0], np.array(issued)[:n, 1])
        np.testing.assert_allclose(model.weight_history, reference.weight_history)
    if next_delay == 0:
        assert summarize(log, second.warmup, [])["b3_n_changed"] == 0


@pytest.mark.parametrize("interrupt", [False, True])
def test_run_preserves_pending_hedge_predictions_from_direct_calls(monkeypatch, interrupt):
    stream = make_stream("S0", d=4, T=90, delay=3, warmup=30, seed=9)
    model = HedgeEnsemble({"online_rls": OnlineRLS(4)})
    model.predict(np.ones(4))
    pending = model.pending
    original = pending[0]
    if interrupt:
        def fail(losses):
            raise RuntimeError("interrupted update")

        monkeypatch.setattr(model, "update_weights", fail)
        with pytest.raises(RuntimeError, match="interrupted update"):
            run_stream(stream, model)
    else:
        run_stream(stream, model)
    assert model.pending is pending
    assert len(pending) == 1 and pending[0] is original


def test_instant_feedback_and_models_without_b3():
    stream = make_stream("S0", d=4, T=140, delay=0, warmup=40)
    scores, _ = run_one("B3_drift_refit", stream, {"test_start": 60}, seed=0)
    assert scores["b3_n_revealed"] == 80
    assert scores["b3_n_changed"] == 0
    assert scores["b3_emitted_mse"] == scores["b3_recomputed_mse"] == scores["preq_mse"]
    other, log = run_one("B2_rls", stream, {}, seed=0)
    assert log.b3_predictions is None
    assert not any(k.startswith("b3_") for k in other)


def test_unrevealed_tail_does_not_enter_the_paired_comparison():
    stream = make_stream("S0", d=4, T=100, delay=8, warmup=30)
    before = run_stream(stream, _drift())
    stream.y[-8:] += 1000
    after = run_stream(stream, _drift())
    np.testing.assert_array_equal(before.b3_predictions, after.b3_predictions)
    for log in (before, after):
        scores = summarize(log, 92, [])
        assert scores["b3_n_revealed"] == scores["b3_n_changed"] == 0
        assert "b3_emitted_mse" not in scores and "b3_recomputed_mse" not in scores
    assert summarize(before, 92, [])["preq_mse"] != summarize(after, 92, [])["preq_mse"]
