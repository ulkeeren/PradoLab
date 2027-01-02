"""research/currency_mix.py: the learned mix is the best of the past, knows nothing of the future, and finds the trait that pays."""
from types import SimpleNamespace

import numpy as np

from research import currency_mix as C


def world(months: int = 420, currencies: int = 9, pays=(0.004, 0.0, 0.002), seed: int = 0):
    """(traits [K x M x J], the month's return of each currency): trait j pays `pays[j]` per unit."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(months, currencies, len(pays)))
    for k in range(1, months):
        x[k] = 0.95 * x[k - 1] + 0.3 * x[k]
    return x / currencies, x @ np.array(pays) + rng.normal(0, 0.025, (months, currencies))


def test_the_slope_is_right_and_no_other_mix_was_worth_more():
    x, gain = world()
    cash, cost = np.full(len(x), 0.003), np.full(9, 2e-4)
    theta = np.array([2.0, -1.0, 0.7])
    value, slope = C.worth(theta, x, gain, cash, cost)
    e = 1e-6 * np.eye(3)
    assert np.allclose(slope, [(C.worth(theta + d, x, gain, cash, cost)[0] - C.worth(theta - d, x, gain, cash, cost)[0]) / 2e-6 for d in e], rtol=1e-4)
    w = x @ theta
    r = 1.003 + (w * gain).sum(axis=1) - np.abs(np.diff(w, axis=0, prepend=0)) @ cost
    assert np.isclose(value, (r ** -3.0).mean() / 3)
    best = C.fit(x, gain, cash, cost, np.zeros(3))
    at = C.worth(best, x, gain, cash, cost)[0]
    rng = np.random.default_rng(1)
    assert all(C.worth(best + d, x, gain, cash, cost)[0] >= at - 1e-9 for d in rng.normal(0, 0.05, (200, 3)))
    assert best[0] > best[2] > 0 and np.allclose(C.fit(x, gain, cash, cost, best + 1), best, atol=0.02)


def test_it_learns_only_from_months_that_are_over():
    x, gain = world()
    cash, cost = np.zeros(len(x)), np.full(9, 1e-4)
    theta = C.learn(x, gain, cash, cost, 10, 240)
    assert not theta[:251].any() and theta[251:].any(axis=1).all()
    late = gain.copy()
    late[300:] = 0.5
    other = C.learn(x, late, cash, cost, 10, 240)
    assert np.allclose(other[:302], theta[:302]) and not np.allclose(other[303], theta[303], atol=1e-2)
    k = 260
    assert np.allclose(theta[k], C.fit(x[10:k - 1], gain[10:k - 1], cash[10:k - 1], cost, np.zeros(3)), atol=0.02)


def test_dear_trading_is_avoided():
    x, gain = world(pays=(0.002, 0.002, 0.0))
    x[:, :, 1] = np.random.default_rng(3).normal(size=x.shape[:2]) * x[:, :, 0].std()  # as good on paper, but it turns over every month
    gain = 0.02 * 9 * (x[:, :, 0] + x[:, :, 1]) + np.random.default_rng(4).normal(0, 0.02, x.shape[:2])
    cash = np.zeros(len(x))
    free, dear = (C.fit(x, gain, cash, np.full(9, c), np.zeros(3)) for c in (0.0, 0.004))
    assert dear[1] < 0.8 * free[1] and dear[1] / dear[0] < 0.9 * free[1] / free[0]


def test_traits_are_measured_across_the_currencies_there_are():
    s = np.array([[1, 2, 3, 4, np.nan], [1, 2, 3, np.nan, np.nan], [5, 5, 5, 5, 5]], float)
    z = C.standard(s)
    assert np.allclose(z[0], [-1.3416, -0.4472, 0.4472, 1.3416, 0], atol=1e-3) and not z[1:].any()


def test_the_papers_four_traits():
    names, days, months = ["AAA", "BBB", "CCC", "DDD", "US stocks"], 3000, 142
    rows = np.arange(1, months + 1) * 21
    spot = np.exp(np.arange(days)[:, None] * np.array([1, 0, -1, -2, 0]) * 1e-4)
    day = np.arange(days) * C.v.DAY_MS
    rate = {c: (day[:1], np.array([x])) for c, x in zip(["USD", *names], (3.0, 6.0, 3.06, 1.0, 0.0))}
    month = np.arange(-5, months)
    cpi = {c: (month, np.exp(0.001 * k * month)) for c, k in zip(["USD", *names], (0, 0, 0, 0, 4))}  # DDD: as much inflation as its currency falls
    fx = np.array([True] * 4 + [False])
    alive = np.ones((months, 5), bool)
    w = SimpleNamespace(rows=rows, now=day[rows], month=np.arange(months), alive=alive, fx=fx, f=SimpleNamespace(rate=rate), more=SimpleNamespace(cpi=cpi),
                        each=lambda on, fn: np.column_stack([fn(c) if k else np.full(months, np.nan) for c, k in zip(names, on)]))
    x, cost = C.paper_traits(w, spot, np.full(5, 1e-4), False), np.full(5, 1e-4)
    first = int(np.flatnonzero(np.abs(x).sum(axis=(1, 2)))[0])
    assert rows[first] >= 42 + 5 * C.pf.YEAR > rows[first - 1] and not x[:, 4].any()  # five years and two months of prices first
    sign, carry, mom, rev = 4 * x[-1, :4].T
    assert sign.tolist() == [1, 1, -1, -1] and np.argsort(-carry).tolist() == [0, 1, 2, 3] and np.isclose(carry.std(), 1) and np.argsort(-mom).tolist() == [0, 1, 2, 3]
    assert rev[2] > rev[1] > rev[0] and abs(rev[3] - rev[1]) < abs(rev[2] - rev[1])  # a fall that prices made good is no bargain
    d = C.interest(w)[-1, :4]
    assert np.allclose(d, np.array([3.0, 0.06, -2, -3]) / 1200)
    z = C.paper_traits(w, spot, cost, True)[-1, :4, 1] * 4
    want = np.sign(d) * (np.abs(d) - 1e-4)
    assert np.allclose(z, (want - want.mean()) / want.std())
