"""Calibration and compact Hedge tests use only generated data."""
import numpy as np
import pytest

from aas.data.synthetic import make_stream
from aas.engine import run_stream
from aas.experiments import BASELINE_POOL, build_method, run_one
from aas.models import HedgeEnsemble
from aas.replay import aligned_stream, evaluate, score
from aas.scaling import HistoryScale


@pytest.mark.parametrize("delay", [0, 6])
def test_light_hedge_matches_standalone_members_with_delayed_feedback(delay):
    s = make_stream("S1", d=5, T=190, warmup=60, delay=delay, seed=7)
    cfg = {"linear_kind": "ridge"}
    light = build_method("B4_light", s, cfg, seed=0)
    assert isinstance(light, HedgeEnsemble)
    assert light.names == ["rolling_lasso", "online_rls"]
    assert light.members["rolling_lasso"].kind == "ridge"
    assert "B4_light" not in BASELINE_POOL
    full = build_method("B4_hedge", s, cfg, seed=0)
    assert len(full.members) == 4
    assert (light.eta, light.share) == (full.eta, full.share)
    # Reconstruct the mixture from separate runs. At step t only forecasts
    # through t - delay - 1 have a revealed loss.
    members = [build_method(m, s, cfg, seed=0) for m in ("B1_rolling", "B2_rls")]
    predictions = np.column_stack([run_stream(s, m).yhat for m in members])
    reference = HedgeEnsemble(dict(zip(light.names, members)))
    expected = []
    for t, p in enumerate(predictions):
        expected.append(reference.w @ p)
        j = t - delay
        if j >= 0:
            reference.update_weights((predictions[j] - s.y[j]) ** 2)
    actual = run_stream(s, light)
    np.testing.assert_allclose(actual.yhat, expected)
    np.testing.assert_allclose(light.weight_history, reference.weight_history)
    assert actual.n_refits == members[0].n_refits
    assert actual.b3_predictions is None
    metrics, _ = run_one("B4_light", s, cfg, seed=0)
    assert not any(k.startswith("b3_") for k in metrics)


def test_history_scale_freezes_constant_features_and_rejects_invalid_history():
    x = np.array([[1., 2.], [3., 2.]])
    y = np.array([4., 10.])
    scale = HistoryScale.fit(x, y)
    assert scale.target_scale == 3
    np.testing.assert_allclose(scale.transform_features([[4., 100.]]), [[2., 0.]])
    for bad_x, bad_y in [(x, y[:1]), (x[:1], y[:1]), (x, [0.1, 0.1]), (x, [1., np.nan]),
                         (x * np.inf, y)]:
        with pytest.raises(ValueError):
            HistoryScale.fit(bad_x, bad_y)
    with pytest.raises(ValueError):
        scale.transform_features([[1., 2., 3.]])


@pytest.mark.parametrize("delay", [0, 6])
def test_calibration_ends_before_first_warmup_prediction(delay):
    x = np.arange(180.)[:, None]
    y = (x[:, 0] + 2) ** 2
    start, stop, first = 12, 36, 42  # two periods of lags, 24 calibration rows, one period for feedback
    stream = aligned_stream("energy", x, y, delay, 50, calibration_rows=stop - start)
    np.testing.assert_array_equal(stream.y, y[first:])
    assert stream.meta["target_scale"] == pytest.approx(np.std(y[start:stop]))
    assert stream.X[0, 0] == pytest.approx((first - x[start:stop].mean()) / x[start:stop].std())
    future = y.copy()
    future[first - delay:] += 10000
    alt = aligned_stream("energy", x, future, delay, 50, calibration_rows=stop - start)
    assert alt.meta["target_scale"] == stream.meta["target_scale"]
    np.testing.assert_array_equal(stream.X[0], alt.X[0])
    assert stream.X[1, -2] != alt.X[1, -2]


@pytest.mark.parametrize("method", ["B3_drift_refit", "B4_light", "B4_hedge"])
def test_calibrated_scores_restore_original_units(method):
    rng = np.random.default_rng(98)
    x = rng.normal(size=(300, 4))
    y = 0.01 * (x[:, 0] + rng.normal(size=len(x)))
    a, b = [aligned_stream("energy", x, y * factor, 6, 90, calibration_rows=60)
            for factor in (1., 100.)]
    original = a.y.copy()
    log = evaluate(a, method)
    other = evaluate(b, method)
    np.testing.assert_array_equal(a.y, original)
    np.testing.assert_array_equal(log.y, original)
    for key in ("yhat", "lo", "hi"):
        np.testing.assert_allclose(getattr(log, key) * 100, getattr(other, key), atol=1e-10)
    assert np.isfinite(log.lo[a.warmup:]).all()
    stats = score(a, method, log)
    scaled = score(b, method, other)
    for key in ("mae", "rmse", "interval_width", "interval_score", "mae_block_8"):
        assert scaled[key] == pytest.approx(stats[key] * 100)
    assert scaled["preq_mse"] == pytest.approx(stats["preq_mse"] * 100**2)
    if method == "B4_light":
        assert stats["b3_n_revealed"] is None
    else:
        assert stats["b3_n_alarms"] == scaled["b3_n_alarms"]
        assert stats["b3_n_revealed"] == a.T - a.warmup - a.delay
        for key in ("b3_emitted_mse", "b3_recomputed_mse"):
            assert scaled[key] == pytest.approx(stats[key] * 100**2)
        np.testing.assert_allclose(log.b3_predictions * 100, other.b3_predictions, atol=1e-10)
        if method == "B3_drift_refit":
            np.testing.assert_allclose(log.b3_predictions[:, 0], log.yhat[:-a.delay])
