"""Kaufman's choice of markets and his exits (pradolab/xs/classics/noise.py) on prices known by hand (TG-71)."""
import numpy as np
import pytest
from test_classics import context, cut, market
from test_classics_indicators import panel

from pradolab.xs import lab
from pradolab.xs.classics import noise as g


def path(*returns):
    return 100 * np.cumprod(1 + np.concatenate(returns))


def zigzag(n, mean, size):
    return mean + size * (-1.0) ** np.arange(n)


def weights(fn, *coins, **params):
    p = panel(*coins)
    return fn(p, lab.context(p), **params)


def test_noise_is_not_volatility_and_each_half_gets_its_rule():
    straight = 100 * 1.05 ** np.arange(405)  # 5% a day, always up: volatile, and an efficiency ratio of 1
    choppy = 100 * np.exp(0.01 * np.arange(400) + 0.02 * (-1.0) ** np.arange(400))
    choppy = np.r_[choppy, choppy[-1] * np.array([0.9, 0.8, 0.7, 0.71, 1.02])]  # above its 80-day average throughout
    trend = weights(g.noise, straight, choppy, pick="trend")
    assert not trend[:374].any() and (trend[374:, 0] > 0).all()  # 10 days, then a year of ratios
    assert not trend[:, 1].any()
    switch = weights(g.noise, straight, choppy, pick="switch")
    assert np.sign(switch[400:, 1]).tolist() == [0, 1, 1, 1, 0] and not switch[:400, 1].any()  # Connors' dip
    assert np.allclose(switch[374:, 0], trend[374:, 0] / 2)  # now the book is shared by two coins


def test_a_coin_that_turns_noisy_leaves_the_trend_half():
    a = path(np.full(400, 0.01), zigzag(400, 0.002, 0.03))
    b = path(zigzag(400, 0.002, 0.03), np.full(400, 0.01))
    held = weights(g.noise, a, b, pick="trend") != 0
    assert held[399].tolist() == [True, False] and held[799].tolist() == [False, True]


def test_volatility_exit_is_out_only_while_the_burst_is_in_the_window():
    calmer = 0.002 + 0.02 * 0.999 ** np.arange(420) * (-1.0) ** np.arange(420)  # every day a new low in volatility
    after = 0.002 + 0.01 * 0.999 ** np.arange(40) * (-1.0) ** np.arange(40)
    c = path(calmer, [0.08, -0.06, 0.08, -0.06, 0.08], after)
    s = np.sign(weights(g.volatility_exit, c)[:, 0])
    assert (s[79:420] == 1).all()  # also before a year of volatilities is there
    assert not s[420:444].any() and (s[444:] == 1).all()  # the last wild day, row 424, leaves the 20 days on row 444


@pytest.mark.parametrize("mean,size,scale", [(-0.005, 0.04, 0.5),  # wild and losing
                                             (0.01, 0.04, 1.0),  # wild, but winning
                                             (-0.005, 0.01, 1.0)])  # losing, but calm
def test_losing_exit_halves_a_book_that_is_both_wild_and_losing(mean, size, scale):
    c = path(zigzag(200, 0.01, 0.04), zigzag(24, mean, size))  # sized to 40%, so 4% swings are above the 30% limit
    w, plain = (weights(g.losing_exit, c, limit=x)[:, 0] for x in (0.30, np.inf))
    assert (plain[199:] > 0).all() and np.allclose(w[:200], plain[:200])
    assert np.allclose(w[220:], scale * plain[220:])


def test_losing_exit_decides_the_cut_without_tomorrow():
    p, x = market()  # its book stays under 30%, so the shared look-ahead test never sees a cut: lower the limit
    w = g.losing_exit(p, context(p, x), limit=0.05)
    halved = np.abs(w).sum(axis=1) < np.abs(g.losing_exit(p, context(p, x), limit=np.inf)).sum(axis=1)
    ends = np.flatnonzero(halved[1:] != halved[:-1])[-4:] + 1  # the last days on which the cut starts or ends
    assert halved[ends].any() and not halved[ends].all()
    for k in ends:
        q, y = cut(p, x, k + 1)
        q.funding[-1], q.fill[-1] = 9.0, np.nan
        assert np.allclose(g.losing_exit(q, context(q, y), limit=0.05), w[:k + 1], equal_nan=True)
