"""Limit orders on the models of the bar studies (TG-108)."""
import numpy as np
import pytest

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
from pradolab.xs import limits as L
from pradolab.xs import sampled as B


def path(close, low=None, high=None) -> dict:
    c = np.array(close, float)
    return {"t_close": np.arange(1, len(c) + 1) * 1000, "close": c, "low": c if low is None else np.array(low, float),
            "high": c if high is None else np.array(high, float)}


def test_an_order_is_filled_only_when_the_price_goes_beyond_it():
    x = path([100, 100, 100, 100, 100], low=[100, 100, 99.995, 99.98, 99])
    assert L.fill(x, 0, True, 4) == 3  # 99.995 is a touch: half a basis point beyond
    assert L.fill(x, 0, True, 2) == -1 and L.fill(x, 0, True, 4, end=3) == -1
    assert L.fill(x, 0, False, 4) == -1
    assert L.fill(x, 3, True, 9) == 4 and L.fill(x, 4, True, 9) == -1  # its own bar does not fill it, nor what comes after the data


def one(x, side, t1, wait=2, go=None):
    """Rows at the fine bars 0, 2, 4, ...: each complete at that bar's close, so its order is there a fine bar later."""
    at = x["t_close"][::2]
    return L.quotes(x, at, np.array(t1), np.array(side, float), np.flatnonzero(side) if go is None else go, wait)


def test_a_bet_by_hand():
    # signal at bar 0, the order rests at 100 from bar 1; bar 2 trades at 99.9: filled at 100. Over at row 2 (bar 4): sell at 101 from
    # bar 5; bar 6 trades at 101.5: filled at 101
    x = path([100, 100, 99.9, 100.5, 101, 101, 101.5, 101, 101])
    (bet,), (order,) = one(x, [1, 0, 0, 0, 0], [2, -1, -1, -1, -1])
    assert bet == (0, 3000, 7000, 100, 101, 2 * L.MAKER)
    assert order[:2] == (0, True) and order[2] == pytest.approx(0.01)


def test_a_price_that_runs_away_is_missed_and_an_exit_that_waits_in_vain_pays_the_market():
    away = path([100, 100, 101, 102, 103, 104, 105, 106, 107])
    bets, orders = one(away, [1, 0, 0, 0, 0], [2, -1, -1, -1, -1])
    assert bets == [] and orders[0][1] is False and orders[0][2] == pytest.approx(0.04)
    wrong = path([100, 100, 99, 98, 97, 96, 95, 94, 93])  # filled at once, and nobody buys it back at 96
    (bet,), _ = one(wrong, [1, 0, 0, 0, 0], [2, -1, -1, -1, -1])
    assert bet == (0, 3000, 8000, 100, 94, L.MAKER + B.PER_SIDE)


def test_the_same_side_again_goes_on_without_an_order():
    x = path([100, 100, 99, 100, 101, 102, 101, 103, 103, 103, 104])
    bets, orders = one(x, [1, 0, 1, 0, 0, 0], [2, -1, 4, -1, -1, -1])
    assert len(orders) == 1 and len(bets) == 2
    assert bets[0] == (0, 3000, 6000, 100, 102, L.MAKER) and bets[1][:4] == (2, 6000, 11000, 102) and bets[1][5] == L.MAKER


def walk(seed, n=60_000, step=3e-4):
    r = np.random.default_rng(seed)
    inside = 100 * np.exp(np.cumsum(r.normal(0, step / 3, (n, 9)).ravel())).reshape(n, 9)
    return {"t_close": np.arange(1, n + 1) * 1000, "close": inside[:, -1], "low": inside.min(axis=1), "high": inside.max(axis=1)}


def test_chance_earns_nothing_and_what_is_missed_was_better():
    x = walk(0)
    at, n = x["t_close"][::10], len(x["t_close"]) // 10
    t1 = np.minimum(np.arange(n) + 25, n - 1)
    side = np.random.default_rng(1).choice([-1.0, 1.0], n)
    bets, orders = L.quotes(x, at, t1, side, np.arange(n - 30), 10)
    gain = np.array([side[a] * (z / p - 1) for a, _, _, p, z, _ in bets])
    assert len(gain) > 150 and gain.mean() < 2 * gain.std() / len(gain) ** 0.5
    made, filled = np.array([o[2] for o in orders]), np.array([o[1] for o in orders])
    assert 0.5 < filled.mean() < 1 and made[~filled].mean() > made[filled].mean()


def test_no_bet_knows_what_comes_later():
    x, later = walk(2, 6000), walk(2, 6000)
    for k in ("close", "low", "high"):
        later[k][4000:] *= 1.5
    at, n = x["t_close"][::10], 600
    t1, side = np.minimum(np.arange(n) + 25, n - 1), np.random.default_rng(3).choice([-1.0, 1.0], n)
    a, b = (L.quotes(y, at, t1, side, np.arange(570), 10)[0] for y in (x, later))
    assert [q for q in a if q[2] < 4_000_000] == [q for q in b if q[2] < 4_000_000] != []
