"""The stops of research/stop_loss.py (TG-95)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from pradolab.ml.labels import triple_barrier
from pradolab.xs import sampled
from research import stop_loss as stop


def ar1(rho, mu, n=400_000, seed=0):
    e, r = np.random.default_rng(seed).normal(0, 1, n), np.empty(n)
    r[0] = mu + e[0]
    for t in range(1, n):
        r[t] = mu + rho * (r[t - 1] - mu) + e[t]
    return r


def test_inside_by_hand():
    past = np.array([np.nan, 0.1, -1.0, -0.5, 0.1, 0.2, -0.9, -2.0, 0.3])
    np.testing.assert_array_equal(stop.inside(past, -1.0, 0.2), [1, 1, 0, 0, 0, 1, 1, 0, 1])
    np.testing.assert_array_equal(stop.inside(np.zeros(3), 0.0, 0.0), [0, 0, 0])  # at the stop is out


@pytest.mark.parametrize(("rho", "mu", "a", "b"), [(0.1, 0.05, 0.0, 0.0), (0.1, 0.05, -0.75, 0.0), (-0.15, 0.02, -0.75, 0.3)])
def test_formula_against_the_process_it_is_made_for(rho, mu, a, b):
    r = ar1(rho, mu)
    held, trades = stop.formula(mu, 1 / math.sqrt(1 - rho ** 2), rho, a, b)
    s = stop.inside(r, a, b)
    assert held == pytest.approx(np.mean(s[:-1] * r[1:]), abs=0.005)
    assert trades == pytest.approx(np.mean(s[1:] != s[:-1]), abs=0.005)
    late = stop.formula(mu, 1 / math.sqrt(1 - rho ** 2), rho, a, b, rho ** 2)[0]  # one day later only the second autocorrelation is left
    assert late == pytest.approx(np.mean(s[:-2] * r[2:]), abs=0.005)


def test_a_tight_stop_needs_the_autocorrelation_of_the_paper():
    mu, cost = 0.05, 0.05
    gain = lambda rho: (lambda held, trades: held - mu - cost * trades)(*stop.formula(mu, 1.0, rho, 0.0, 0.0))  # noqa: E731
    need = 1.25 * (mu + cost)
    assert gain(need - 0.02) < 0 < gain(need + 0.02)


def test_the_stop_of_a_short_looks_at_its_own_loss_and_knows_nothing_of_the_future():
    r = np.random.default_rng(1).normal(-0.002, 0.01, 900)
    c = np.cumprod(1 + r)
    short = lambda c, r: -np.ones(len(c))  # noqa: E731
    x = stop.stopped("day", short)(c, r)
    u = stop.past(r, 1)
    known = np.isfinite(u)
    assert (x[known & (u >= 0.75)] == 0).all() and (x[known & (u <= 0)] == -1).all()
    for rule in stop.RULES:
        np.testing.assert_array_equal(stop.stopped(rule)(c[:600], r[:600]), stop.stopped(rule)(c, r)[:600])
    gain = stop.stopped("day", short, take=True)(c, r)
    assert (gain[known & (u <= -0.75)] == 0).all()


def world(close, horizon, side):
    n = len(close)
    day = sampled.FIRST + np.arange(-1, n // 25 + 3) * 86_400_000
    at = sampled.FIRST + np.arange(n) * 86_400_000 // 25
    sigma = sampled.std_of(np.diff(np.log(close), prepend=np.nan), 4 * horizon)
    y, t1, _, _ = triple_barrier(close, sigma, max_bars=horizon)
    return SimpleNamespace(world=SimpleNamespace(day=day, share=np.ones((len(day), 1))), of={0: slice(0, n)}, j=np.zeros(n, int), at=at, t1=t1,
                           ok=t1 >= 0, price=close, filled=at + 1)


def test_exits_are_those_of_the_labels_at_one_unit_and_move_with_the_stop():
    h = 10
    close = np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.01, 3000)))
    side = np.where(np.arange(3000) // 50 % 2, 1.0, -1.0)
    rows, logc = world(close, h, side), np.log(close)
    unit = stop.volatility(rows, logc, h)
    t1 = stop.exits(rows, side, logc, unit, h)
    went = t1 >= 0
    assert went.sum() > 200
    np.testing.assert_array_equal(t1[went], rows.t1[went])
    none = stop.exits(rows, side, logc, unit, h, math.inf)
    a = np.flatnonzero(none >= 0)
    move = side[a] * (logc[none[a]] - logc[a])
    early = none[a] - a < h
    assert early.any() and (move[early] >= unit[a][early]).all() and (move < -unit[a]).any()  # only a gain ends a bet early
    half = stop.exits(rows, side, logc, unit, h, 0.5)
    both = (half >= 0) & went
    assert (half[both] <= t1[both]).all() and (half[both] < t1[both]).any()


def test_after_the_barrier_counts_from_the_next_price():
    logc = np.array([0.0, -0.6, -1.2, 0.4, 1.1, 1.1])
    price = np.array([100.0, 50.0, 40.0, 90.0, 100.0, 100.0])
    rows = SimpleNamespace(of={0: slice(0, 6)}, j=np.zeros(6, int), price=price, at=np.arange(6) * 86_400_000)
    assert stop.touch(logc[:5], 1.0, 1.0, 0.5, 1.0) == (1, -1) and stop.touch(logc[:5], 1.0, 1.0, math.inf, 1.0) == (4, 1)
    assert stop.touch(logc[:5], 1.0, -1.0, 9, 9) == (4, 0)
    with np.errstate(divide="ignore", invalid="ignore"):  # one bet has no error
        got = stop.after(rows, {"side": np.ones(1), "w": np.ones(1)}, np.array([0]), np.array([2]), logc, np.ones(6), 4)
    assert got["half a unit"]["bets"] == 1 and got["half a unit"]["mean_bps"] == pytest.approx(-2000)  # from 50 to today's exit at 40
    assert got["one unit"]["mean_bps"] == pytest.approx(15000)  # from 40 to 100, where a bet without a losing barrier ends
    with np.errstate(divide="ignore", invalid="ignore"):
        got = stop.after(rows, {"side": np.array([1.0, -1.0]), "w": np.ones(2)}, np.array([0, 2]), np.array([2, 3]), logc, np.ones(6), 4)
    assert got["instead"]["mean_bps"] == pytest.approx(-6250)  # short from 40 to 90 in the meantime; the short, stopped itself, is followed by nothing


def test_gains_see_a_better_twin():
    rng = np.random.default_rng(3)
    a = rng.normal(0.0, 1, (1500, 2))
    gain, draws = stop.gains(a, a + [0.1, 0.0], 20, 365)
    assert gain[0] == pytest.approx(0.1 * math.sqrt(365) / a[:, 0].std(), rel=0.01) and gain[1] == 0
    assert (draws[:, 0] > 0).all() and np.abs(draws[:, 1]).max() == 0
