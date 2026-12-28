import numpy as np

from pradolab.xs.sampled import PER_SIDE
from research import bars


def test_a_twin_differs_only_in_the_named_parameters():
    t = [dict(family=f, params=dict(bars=b, model=m)) for f, b, m in
         (("direction", "dollar", "xgb"), ("direction", "time", "line"), ("direction", "time", "xgb"), ("rank", "dollar", "xgb"))]
    assert bars.twins(t, {"bars": "time"}) == [(0, 2)]  # not the line, not another family, not itself
    sizes = [dict(family="bars", params=dict(bars="dollar", per_day=n, horizon=h)) for n, h in ((25, 25), (100, 25), (100, 100))]
    assert bars.twins(sizes, {"per_day": 25, "horizon": 25}) == [(1, 0), (2, 0)]


def test_another_cost_scales_only_the_fees():
    before, fees = np.array([0.01, -0.02, 0.0]), np.array([0.001, 0.0, 0.002])
    net = before - fees
    np.testing.assert_allclose(bars.at_cost(net, before, PER_SIDE * 1e4), net)
    np.testing.assert_allclose(bars.at_cost(net, before, 0), before)
    np.testing.assert_allclose(bars.at_cost(net, before, 14), before - 2 * fees)
