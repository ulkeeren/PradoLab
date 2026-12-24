"""The indicator rules of pradolab/xs/classics/indicators.py on prices whose answer is known by hand (TG-59)."""
import numpy as np
import pytest

from pradolab.xs import lab
from pradolab.xs.classics import indicators as ind
from pradolab.xs.panel import DailyPanel

DAY = 86_400_000


def panel(*coins):
    """Coins that trade every day at the given closes, from 1970-01-01 on."""
    c = np.column_stack([np.asarray(x, dtype=float) for x in coins])
    t, n = c.shape
    return DailyPanel(np.arange(t, dtype=np.int64) * DAY, ["BTCUSDT"] + [f"S{j}USDT" for j in range(1, n)], ["A"] * n,
                      c, c.copy(), np.ones((t, n), bool), np.zeros((t, n)), np.ones((t, n), bool), np.zeros(t, bool))


def side(p, fn):
    """The sign of the first coin's weight on every day."""
    ctx = {**lab.context(p), "ohlcv": {"high": p.close * 1.001, "low": p.close * 0.999, "close": p.close}}
    return np.sign(np.nan_to_num(fn(p, ctx)[:, 0]))


def test_wilder_average_and_directional_movement_by_hand():
    assert ind.wilder_average(np.array([1.0, 2, 3, 4]), 2).tolist() == [1.5, 2.25, 3.125]
    high, low, close = np.array([[10.0, 12, 13, 12], [8, 9, 11, 10], [9, 11, 12, 11]])
    # +DM 2 1 0, -DM 0 0 1, true range 3 2 2; averages over 2 days: +DM 1.5 0.75, -DM 0 0.5, range 2.5 2.25
    plus, minus, adx = ind.directional(high, low, close, 2)
    assert np.allclose(plus, [np.nan, np.nan, 60, 100 / 3], equal_nan=True)
    assert np.allclose(minus, [np.nan, np.nan, 0, 200 / 9], equal_nan=True)
    assert np.allclose(adx, [np.nan, np.nan, np.nan, 60], equal_nan=True)  # the mean of DX 100 and 20


def test_kama_is_fast_in_a_trend_and_almost_still_in_noise():
    k = ind.kama(np.array([10.0, 11, 12, 11]), n=2)
    assert k[1] == 10.5 and k[2] == pytest.approx(10.5 + (2 / 3) ** 2 * 1.5)  # a straight line: ER = 1
    assert k[3] == pytest.approx(k[2] + (2 / 31) ** 2 * (11 - k[2]))  # up 1, down 1: ER = 0


def test_efficiency_ratio_of_kaufmans_own_example():
    # table 1.1 of "Trading Systems and Methods": about the same path, 595 and 554, but a net move of 35 against 310
    noisy, clean = np.array([[440.0, 510, 390, 470, 410, 530, 430, 475], [440, 549, 627, 587, 566, 725, 664, 750]])
    assert ind.efficiency_ratio(noisy, 7)[-1] == 35 / 595 and ind.efficiency_ratio(clean, 7)[-1] == 310 / 554
    assert np.isnan(ind.efficiency_ratio(noisy, 7)[:-1]).all() and np.isnan(ind.efficiency_ratio(noisy, 8)).all()


def test_kama_filter_adds_up_the_moves_since_the_turn(monkeypatch):
    monkeypatch.setattr(ind, "kama", lambda c, *speeds: c)  # the prices below are the path of KAMA itself
    c = 1000 + np.r_[10 * (-1.0) ** np.arange(40), -10 + 0.9 * np.arange(1, 11)]
    # the zigzag ends with a fall of 20; its changes of +-20 make the filter about 0.1 x 19. The low is 990, and
    # +0.9 and +1.8 are inside the filter, +2.7 is not. One day's change, 0.9, never is in these ten days
    assert side(panel(c), ind.kaufman_kama)[39:].tolist() == [-1, -1, -1] + [1] * 8
    assert side(panel(2000 - c), ind.kaufman_kama)[39:].tolist() == [1, 1, 1] + [-1] * 8


def test_connors_buys_the_dip_of_an_uptrend_and_sells_the_bounce():
    up = 100 * np.exp(0.01 * np.arange(260) + 0.02 * (-1.0) ** np.arange(260))
    c = np.r_[up, up[-1] * np.array([0.9, 0.8, 0.7, 0.71, 1.02])]
    s = side(panel(c), ind.connors_rsi2)
    assert not s[:260].any() and s[261:].tolist() == [1, 1, 1, 0]  # day 263 is still under its 5-day average
    down = c * np.exp(-0.02 * np.arange(len(c)))  # the same dip in a falling coin
    assert not (side(panel(down), ind.connors_rsi2) > 0).any()


def test_reversion_buys_a_crash_until_the_average_and_trend_rules_follow_it():
    calm = 100 + (-1.0) ** np.arange(80)
    c = np.r_[calm, 95, 90, 85, 80, np.linspace(81, 120, 40)]
    for fn in (ind.wilder_rsi, ind.bollinger_revert):
        s = side(panel(c), fn)
        assert not s[40:80].any() and s[83] == 1 and 0 in s[84:], fn.__name__
    for fn in (ind.appel_macd, ind.kaufman_kama):
        s = side(panel(c), fn)
        assert s[83] == -1 and s[-1] == 1, fn.__name__


def test_adx_waits_for_a_trend_and_takes_its_side():
    calm = 100 + (-1.0) ** np.arange(80)
    s = side(panel(np.r_[calm, np.linspace(99, 60, 40)]), ind.wilder_adx)
    assert not s[:82].any() and s[-1] == -1
    assert side(panel(np.r_[calm, np.linspace(101, 140, 40)]), ind.wilder_adx)[-1] == 1


def test_squeeze_goes_with_the_break_only_out_of_a_quiet_market():
    t = np.arange(200)
    quieter = 100 + 10 * 0.98 ** t * (-1.0) ** t  # the band width falls every day: always a new low
    s = side(panel(np.r_[quieter, 101, 102, 103]), ind.bollinger_squeeze)
    assert not s[:200].any() and s[200:].tolist() == [1, 1, 1]
    louder = 100 + 0.2 * 1.02 ** t * (-1.0) ** t  # a break, but the bands were never narrow
    assert not side(panel(np.r_[louder, 130, 131, 132]), ind.bollinger_squeeze).any()


def test_faber_holds_equal_slots_above_the_ten_month_average_and_trades_monthly():
    n = 500
    p = panel(np.linspace(100, 200, n), np.linspace(200, 100, n), np.r_[np.linspace(100, 200, 400), np.full(100, 50.0)])
    w = ind.faber_sma10(p, lab.context(p))
    rows = np.flatnonzero(~np.isnan(w).all(axis=1))
    assert rows[:4].tolist() == [0, 31, 59, 90] and not w[rows[:9]].any()  # 9 month-ends are not enough
    assert w[rows[9]].tolist() == [1 / 3, 0, 1 / 3] and w[rows[-1]].tolist() == [1 / 3, 0, 0]


def test_a_coin_out_of_the_universe_is_flat_and_needs_a_new_signal():
    calm = 100 + (-1.0) ** np.arange(80)
    p = panel(np.r_[calm, 95, 90, 85, 80, np.full(6, 90.0)])  # 90: inside the bands, below the average
    assert side(p, ind.bollinger_revert)[82:].all()
    p.universe[84] = False
    s = side(p, ind.bollinger_revert)
    assert s[83] == 1 and not s[84:].any()


def test_positions_are_volatility_sized_shares_of_the_coins_with_an_indicator():
    rng = np.random.default_rng(0)
    p = panel(*(100 * np.exp(np.cumsum(rng.normal(0, sd, 300))) for sd in (0.02, 0.04)))
    ctx = lab.context(p)
    w = ind.appel_macd(p, ctx)[-1]
    assert np.allclose(np.abs(w), 0.4 / ctx[("vol", 60.0)][-1] / 2)
