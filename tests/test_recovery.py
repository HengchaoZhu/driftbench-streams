"""Recovery windows for synthetic streams with known shifts."""
import numpy as np

from aas.engine import RunLog
from aas.metrics import recovery_time, summarize


def test_first_full_window_can_end_at_stream_boundary():
    assert recovery_time(np.ones(6), cp=3, window=3) == 3
    assert np.isnan(recovery_time(np.ones(5), cp=3, window=3))


def test_recovery_counts_observations_through_the_horizon():
    # The spike leaves the three-sample window on the fourth observation.
    sq = np.array([1, 1, 1, 9, 1, 1, 1, 1], dtype=float)
    assert np.isnan(recovery_time(sq, cp=3, window=3, horizon=3))
    assert recovery_time(sq, cp=3, window=3, horizon=4) == 4


def test_return_to_previous_regime_cannot_rescue_earlier_change():
    # A -> B -> A. Error stays high throughout B. Only the return to A recovers.
    y = np.repeat([1.0, 3.0, 1.0], 200)
    log = RunLog(t=np.arange(y.size), y=y, yhat=np.zeros_like(y),
                 lo=np.full_like(y, -np.inf), hi=np.full_like(y, np.inf),
                 regime=np.repeat([0, 1, 0], 200), wall_time=0.0, n_refits=0, extra={})
    metrics = summarize(log, t0=100, change_points=[200, 400])
    assert metrics["recovery_time"] == 100
