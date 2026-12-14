import numpy as np
import pytest

from aas.data.synthetic import SCENARIOS, make_stream


@pytest.mark.parametrize("scen", SCENARIOS)
def test_shapes_and_determinism(scen):
    a = make_stream(scen, d=12, T=900, seed=3, delay=4)
    b = make_stream(scen, d=12, T=900, seed=3, delay=4)
    assert a.X.shape == (900, 12) and a.y.shape == (900,)
    assert np.array_equal(a.X, b.X) and np.array_equal(a.y, b.y)
    assert a.delay == 4
    assert np.isfinite(a.y).all()


def test_s0_has_no_change_points_and_single_regime():
    s = make_stream("S0", d=5, T=600, seed=0)
    assert s.change_points == [] and set(s.regime) == {0}


def test_change_points_scale_with_T():
    s = make_stream("S1", d=5, T=900, seed=0)
    assert s.change_points == [300, 600]
    assert s.regime[299] == 0 and s.regime[300] == 1 and s.regime[600] == 2


def test_s1_is_actually_a_drift():
    """A model fit before the change must get worse after it (sanity of the generator)."""
    s = make_stream("S1", d=10, T=3000, seed=1)
    cp = s.change_points[0]
    beta = np.linalg.lstsq(s.X[:cp], s.y[:cp], rcond=None)[0]
    pre = np.mean((s.y[cp - 500:cp] - s.X[cp - 500:cp] @ beta) ** 2)
    post = np.mean((s.y[cp:cp + 500] - s.X[cp:cp + 500] @ beta) ** 2)
    assert post > 2 * pre


def test_s3_recurs():
    s = make_stream("S3", d=5, T=900, seed=0)
    assert s.regime[0] == s.regime[-1] == 0 and s.regime[450] == 1
