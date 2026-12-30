"""Feature-free rolling baseline under immediate and delayed feedback."""
from dataclasses import replace

import numpy as np
import pytest

from aas.data.synthetic import make_stream
from aas.engine import run_stream
from aas.experiments import BASELINE_POOL, build_method, run_one
from aas.models import RollingMean
from aas.replay import METHODS as DEFAULT_REPLAY


@pytest.mark.parametrize("delay", [0, 5, 55])
def test_mean50_uses_only_revealed_labels(delay):
    stream = make_stream("S1", d=5, T=160, warmup=70, delay=delay, seed=13)
    metrics, log = run_one("mean50", stream, {}, seed=0)
    expected = np.zeros(stream.T)
    for t in range(delay + 1, stream.T):
        stop = t - delay
        expected[t] = stream.y[max(0, stop - 50):stop].mean()
    np.testing.assert_allclose(log.yhat, expected, atol=1e-14)
    assert metrics["preq_mse"] == pytest.approx(np.mean((expected[70:] - stream.y[70:]) ** 2))
    assert log.n_refits == 0

    # The label revealed at the cutoff may first affect the next prediction.
    y = stream.y.copy()
    y[100 - delay:] += 500
    changed = replace(stream, X=-stream.X, y=y)
    model = build_method("mean50", changed, {}, seed=0)
    alt = run_stream(changed, model)
    np.testing.assert_array_equal(alt.yhat[:101], log.yhat[:101])
    assert alt.yhat[101] != log.yhat[101]
    assert model.n_seen == stream.T - delay and len(model.labels) == 50


def test_evicted_label_has_no_lingering_effect():
    model = RollingMean(window=3)
    assert model.predict(None) == 0.0
    for value in [1e18, 1.0, 2.0, 3.0]:
        model.observe(None, value)
    assert model.predict(None) == 2.0
    with pytest.raises(ValueError, match="positive"):
        RollingMean(window=0)


def test_mean50_is_opt_in():
    assert "mean50" not in BASELINE_POOL
    assert "mean50" not in DEFAULT_REPLAY
