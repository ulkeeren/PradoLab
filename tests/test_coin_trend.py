"""research/coin_trend.py: the indicators, the regressions and the net, and that no forecast knows tomorrow."""
from types import SimpleNamespace

import numpy as np
import pytest

from research import coin_trend as C


def candles(T=300, N=3, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (T, N)), axis=0))
    wide = np.exp(np.abs(rng.normal(0, 0.02, (2, T, N))))
    return {"close": close, "high": close * wide[0], "low": close / wide[1], "volume": 1e8 * np.exp(rng.normal(0, 0.5, (T, N)))}


def test_indicators_by_hand():
    o = candles()
    x = C.indicators(o)
    assert list(x) == list(C.PAPER) and len(x) == 28
    t, j = 250, 1
    p, hi, lo, v = (o[k][:t + 1, j] for k in ("close", "high", "low", "volume"))
    move = np.diff(p)[-14:]
    assert x["rsi"][t, j] == pytest.approx(100 - 100 / (1 + move[move > 0].sum() / -move[move < 0].sum()))
    assert x["stochK"][t, j] == pytest.approx((p[-1] - lo[-14:].min()) / (hi[-14:].max() - lo[-14:].min()))
    typical = (p + hi + lo) / 3
    assert x["cci"][t, j] == pytest.approx((typical[-1] - typical[-20:].mean()) / (0.015 * np.abs(typical[-20:] - typical[-20:].mean()).mean()))
    assert x["sma_200"][t, j] == pytest.approx(p[-200:].mean() / p[-1]) and np.isnan(x["sma_200"][150, j])
    assert x["volsma_5"][t, j] == pytest.approx(v[-5:].mean() / v[-1])
    flow = ((p - lo) - (hi - p)) / (hi - lo) * v
    assert x["chaikin"][t, j] == pytest.approx(flow[-21:].sum() / v[-21:].sum())
    assert x["boll_low"][t, j] == pytest.approx((p[-20:].mean() - 2 * p[-20:].std()) / p[-1])
    assert x["boll_width"][t, j] == pytest.approx(4 * p[-20:].std() / p[-20:].mean())


def test_ema_has_the_weight_of_the_paper_and_stands_still_over_a_gap():
    np.testing.assert_allclose(C.ema(np.array([[1.0], [4.0], [np.nan], [4.0]]), 2)[:, 0], [1, 2, 2, 2 + 2 / 3])


def test_slopes_are_weighted_least_squares():
    rng = np.random.default_rng(1)
    Z, y, w = rng.normal(size=(40, 2)), rng.normal(size=40), rng.uniform(1, 5, 40)
    Z[:35, 1] = np.nan  # five coins are too few
    got = C.slopes(Z, y, w)
    assert got[0] == pytest.approx(np.polyfit(Z[:, 0], y, 1, w=np.sqrt(w))[0]) and np.isnan(got[1])


def test_the_net_names_what_helps():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3000, 6))
    y = X[:, 0] + 0.5 * X[:, 1] - X[:, 2] + rng.normal(0, 2, 3000)
    got = C.named(X, y, np.ones(3000))
    assert got[:2].all() and not got[2]  # a forecast with the wrong sign is left out
    assert not C.named(np.zeros((50, 3)), rng.normal(size=50), np.ones(50)).any()


def panel(o):
    T, N = o["close"].shape
    return SimpleNamespace(day=np.arange(T) * 86_400_000, close=o["close"], universe=np.ones((T, N), bool))


def test_forecasts_find_a_trend_and_know_nothing_of_tomorrow():
    T, N = 700, 30
    rng, drift, r = np.random.default_rng(3), np.zeros(N), np.empty((T, N))
    for t in range(T):  # each coin's drift lasts for weeks: what rose goes on rising
        drift = 0.97 * drift + rng.normal(0, 0.003, N)
        r[t] = drift + rng.normal(0, 0.02, N)
    o = candles(T, N)
    scale = np.exp(np.cumsum(r, axis=0)) / o["close"]
    o |= {k: o[k] * scale for k in ("close", "high", "low")}
    s = C.Weeks(panel(o), o, C.indicators(o))
    best, every, chosen = s.forecasts()
    some = np.flatnonzero(np.isfinite(best).any(axis=1))
    assert some[0] >= C.LEAST and chosen[some].any(axis=1).mean() > 0.9
    for f in (best, every):
        gain = s.best_less_worst(f, some[:-2])
        assert gain.mean() > 3 * gain.std() / np.sqrt(len(gain))
    w = s.book(best, True)
    row = s.rows[some[3]]
    assert np.isclose(w[row][w[row] > 0].sum(), 0.5) and np.isclose(w[row].sum(), 0) and np.isnan(w[row + 1]).all()
    assert np.isclose(s.book(best, True, 1)[row + 1], w[row]).all()
    cut = s.rows[some[20]] + 1
    early = {k: v.copy() for k, v in o.items()}
    for v in early.values():
        v[cut:] = 1 + np.arange(N)
    again = C.Weeks(panel(early), early, C.indicators(early)).forecasts()[0]
    np.testing.assert_allclose(again[:some[20] + 1], best[:some[20] + 1])
