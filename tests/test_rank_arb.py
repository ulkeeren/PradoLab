"""research/rank_arb.py: chances out of past returns, learnt from days that were over, and a book of the best against the worst."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
from pradolab.backtest.data import DAY_MS
from pradolab.xs import lab
from research import rank_arb as K
from test_sampled import COINS, D0, world


def panel(days=700, n=20, seed=0, back=0.0):
    """Coins that give back the share `back` of each day's move on the next; filled an hour after the close."""
    r = np.random.default_rng(seed)
    move, e = np.zeros((days, n)), r.normal(0, 0.03, (days, n))
    for t in range(1, days):
        move[t] = e[t] - back * move[t - 1]
    close = 100 * np.exp(np.cumsum(move, axis=0))
    return SimpleNamespace(day=D0 + np.arange(days) * DAY_MS, symbols=[f"S{i}" for i in range(n)], close=close, fill=close * np.exp(r.normal(0, 1e-3, (days, n))),
                           funding=np.zeros((days, n)), universe=np.ones((days, n), bool), hole=np.zeros(days, bool))


def test_inputs_and_target():
    p = panel(300, 5)
    X, y = K.table(p)
    assert X.shape == (300, 5, 31) and K.LAGS[-1] == 240
    assert X[250, 2, 0] == pytest.approx(p.close[250, 2] / p.close[249, 2] - 1, rel=1e-5) and X[250, 2, -1] == pytest.approx(p.close[250, 2] / p.close[10, 2] - 1, rel=1e-5)
    assert np.isnan(X[239, :, -1]).all() and np.isnan(y[-1]).all()
    r = p.fill[101] / p.fill[100] - 1
    assert (y[100] == (r > np.median(r))).all()


def test_learns_from_days_that_are_over(monkeypatch):
    """Everything from the refit on changes: what the models learn from stays."""
    seen = []
    fit = lambda X, y: seen.append((X.copy(), y.copy())) or (lambda Q: np.full(len(Q), 0.5))  # noqa: E731
    for later in (False, True):
        p, t = panel(400), 300
        if later:
            p.close[t + 1:], p.fill[t:] = p.close[t + 1:] * 2, p.fill[t:] * np.linspace(1, 3, 20)
        out = K.walk(p, fit, t)
        assert np.isnan(out[:t]).all() and np.isfinite(out[t:]).all()
    first, again = seen[0], seen[2]
    assert np.array_equal(first[0], again[0], equal_nan=True) and np.array_equal(first[1], again[1])
    assert len(first[1]) == 20 * (t - 1 - 1)  # day t - 1 ends at the fill of day t, the first day has no return yet


@pytest.mark.parametrize("fit", [K.boosted(K.TREES, 100, "cpu"), K.boosted({**K.FOREST, "num_parallel_tree": 50}, 1, "cpu"), K.net])
def test_finds_a_reversal(fit):
    p = panel(back=0.4)
    score = K.walk(p, fit, 400)
    assert K.right(p, score, 400) > 0.55
    r = K.earned(p, score, 400)
    assert r["before_costs"].mean() > 5e-3 and r["steps"] == 299
    assert np.allclose(r["before_costs"] - r["fees"], r["net"])


def test_dollar_days(tmp_path, monkeypatch):
    w, x = world(tmp_path, monkeypatch)
    p = K.dollar_days(w)
    assert p.symbols == [s for s in w.names if s in COINS] and p.universe.any()
    t, j = 60, 4
    b = x[p.symbols[j]]
    k = np.searchsorted(b["t_close"], p.day[t], "right")
    assert p.close[t, j] == b["close"][k - 1] and p.fill[t, j] == b["close"][k]
    assert np.diff(p.day).mean() == pytest.approx(DAY_MS, rel=0.1)
    assert np.isfinite(lab.hold_returns(p)[p.universe][:-20]).all()
    r = K.earned(p, np.random.default_rng(0).random(p.close.shape), int(np.searchsorted(p.day, K.sampled.FIRST)))
    assert (np.diff(r["day"]) == DAY_MS).all()


def test_other_markets_are_filled_at_the_next_close(monkeypatch):
    r = np.random.default_rng(0)
    n, k = 800, 12
    x = r.normal(0, np.linspace(0.002, 0.02, k), (n, k))
    m = SimpleNamespace(name=np.array([f"M{i}" for i in range(k)]), kind=np.array(["stocks", "bonds"] * 6), day=D0 + np.arange(n) * DAY_MS, r=x)
    monkeypatch.setattr(K.markets, "load", lambda root: m)
    p, cost, _ = K.other_markets("")
    unit = np.diff(np.log(p.close[300:]), axis=0).std(0)
    assert np.allclose(unit, 0.01, rtol=0.15)  # every market moves 1% a day
    assert (p.fill[:-1] == p.close[1:]).all() and not p.universe[:260].any() and p.universe[300].all()
    b = K.market_book(p, cost, r.random(p.close.shape), 300)
    assert len(b["day"]) == n - 301 and (b["fees"] > 0).all()
    one = np.zeros(p.close.shape)
    one[400] = np.arange(k)  # a book on day 400 earns the move from the close of 401 to that of 402
    w = lab.long_short(one, p.universe)
    b = K.market_book(p, cost, one, 300)
    assert b["before_costs"][100] == pytest.approx(w[400] @ (p.close[402] / p.close[401] - 1))


def test_the_verdict():
    r, n = np.random.default_rng(0), 1500
    book = lambda mean: ({"day": D0 + np.arange(n) * DAY_MS, "net": r.normal(mean, 0.01, n), "fees": np.full(n, 1e-4)}, 0.5)  # noqa: E731
    days = ("day", "dollar day")
    good = {(d, m): book(0.002) for d in days for m in K.TRIALS} | {(d, "reversal"): book(0.0) for d in days}
    bad = {(d, m): book(0.0) for d in days for m in (*K.TRIALS, "reversal")}
    assert K.judge(good)["passes"] and K.judge(good)["over reversal"]["p"] < 0.05 and not K.judge(bad)["passes"]
