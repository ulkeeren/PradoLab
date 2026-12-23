"""The chart-site indicators of pradolab/xs/classics/popular.py on prices whose answer is known by hand (TG-61)."""
import numpy as np
import pytest

from pradolab.xs import lab
from pradolab.xs.classics import popular as pop
from pradolab.xs.panel import DailyPanel

nan = np.nan


def cols(*rows):
    return np.array(rows, dtype=float).T


def side(c, fn, wick=0.001):
    """The sign of a coin's weight on every day, for candles `wick` around the closes `c`."""
    c = np.asarray(c, dtype=float)[:, None]
    ones = np.ones(c.shape, bool)
    p = DailyPanel(np.arange(len(c), dtype=np.int64) * 86_400_000, ["BTCUSDT"], ["A"], c, c.copy(), ones, c * 0, ones,
                   np.zeros(len(c), bool))
    ctx = {**lab.context(p), "ohlcv": {"high": c * (1 + wick), "low": c * (1 - wick), "close": c}}
    return np.sign(np.nan_to_num(fn(p, ctx)[:, 0]))


def test_supertrend_bands_only_tighten_until_a_close_breaks_one():
    # the true range is 2 every day but the last (3), so with n = 2, k = 1 the bands are (high + low) / 2 +- 2
    h, l, c = cols((11, 9, 10), (12, 10, 11), (13, 11, 13), (15, 13, 15), (16, 14, 15), (15, 13, 14), (14, 12, 12),
                   (13, 11, 12), (14, 12, 13), (16, 14, 16))
    s, line = pop.supertrend_lines(h, l, c, 2, 1)
    assert np.array_equal(s, [nan, nan, nan, 1, 1, 1, -1, -1, -1, 1], equal_nan=True)
    # day 5: the raw lower band falls to 12, the final one stays 13 and is broken on day 6; day 8: 15 raw, 14 final
    assert np.array_equal(line, [nan, nan, nan, 12, 13, 13, 15, 14, 14, 12.5], equal_nan=True)


def test_supertrend_obeys_the_band_of_its_own_trend_when_a_spike_makes_them_cross():
    h, l, c = cols((11, 9, 10), (12, 10, 11), (13, 11, 13), (15, 13, 15), (15, 13, 14), (55, 14, 20))
    # k = 0.5: long since day 3; the spike lifts the lower band to 34.5 - 10.75 = 23.75, above the upper one (15)
    assert pop.supertrend_lines(h, l, c, 2, 0.5)[0][3:].tolist() == [1, 1, -1]


def test_sar_speeds_up_with_every_new_high_and_reverses_to_the_old_extreme():
    h, l, c = cols((10, 9, 9.5), (11, 10, 10.5), (12, 11, 11.5), (13, 12, 12.5), (12, 8.5, 9), (9, 8, 8.5))
    s, sar = pop.sar_lines(h, l, c)
    assert np.array_equal(s, [nan, 1, 1, 1, -1, -1], equal_nan=True)
    # 9.04 is held at the low of 9; then 4% of (12 - 9), 6% of (13 - 9.12); the short starts at the old high of 13
    assert np.allclose(sar, [nan, 9, 9, 9.12, 9.3528, 13], equal_nan=True)


def test_sar_acceleration_stops_at_the_maximum_and_a_new_trade_starts_slow():
    c = np.arange(100.0, 140)
    s, sar = pop.sar_lines(c + 0.5, c - 0.5, c)
    speed = np.diff(sar[1:]) / (c[1:-1] + 0.5 - sar[1:-1])  # the part of the way to the high that the stop went
    assert (s[1:] == 1).all() and np.allclose(speed[1:9], np.arange(2, 10) * 0.02) and np.allclose(speed[9:], 0.2)


def test_the_ichimoku_cloud_of_today_was_computed_26_days_ago():
    h, l = np.full(200, 101.0), np.full(200, 99.0)
    h[100] = 200  # one spike: in the 52-day range on days 100-151, so in the cloud on days 126-177
    conv, base, top, bottom = pop.ichimoku_lines(h, l)
    assert np.flatnonzero(top == 149.5).tolist() == list(range(126, 178)) and top[125] == top[178] == 100
    assert np.flatnonzero(conv == 149.5).tolist() == list(range(100, 109))
    assert np.isnan(top[:77]).all() and np.isfinite(top[77:]).all()


def test_ichimoku_goes_with_the_trend_and_leaves_in_the_cloud():
    c = np.r_[np.linspace(100, 200, 120), np.linspace(199, 100, 60)]
    s = side(c, pop.ichimoku)
    assert (s[77:120] == 1).all() and s[-1] == -1 and 0 in s[120:]
    assert (np.diff(s[120:]) <= 0).all()  # long, then out, then short


def test_golden_cross_needs_200_days_and_follows_the_averages():
    s = side(np.r_[np.linspace(100, 200, 260), np.linspace(199, 50, 150)], pop.golden_cross)
    assert not s[:199].any() and (s[199:290] == 1).all() and s[-1] == -1


def test_stochastic_buys_the_turn_under_20_and_sells_the_turn_over_80():
    fall = np.arange(140.0, 100, -1)
    s = side(np.r_[fall, 102, np.arange(103, 130), 128, 127], pop.stochastic, wick=0)
    assert not s[:40].any() and (s[40:68] == 1).all() and (s[68:] == -1).all()
    assert not side(np.r_[fall, 120, 121], pop.stochastic).any()  # crosses %D, but far above 20


def test_cci_by_hand_and_out_between_the_levels():
    x = np.array([1.0, 2, 3, 2])
    # 3 against an average of 2, mean deviation 2/3: 1 / (0.015 x 2/3) = 100; then 2 against 7/3, deviation 4/9
    assert np.allclose(pop.cci_line(x, x, x, 3), [nan, nan, 100, -50], equal_nan=True)
    s = side(np.r_[np.linspace(100, 160, 40), np.full(8, 160.0), np.linspace(158, 100, 30)], pop.cci)
    assert (s[30:40] == 1).all() and 0 in s[40:48] and s[-1] == -1


def test_aroon_counts_the_days_since_the_extremes():
    h, l = cols((5, 4), (9, 3), (8, 2), (7, 3), (9, 4), (6, 5))
    up, down = pop.aroon_lines(h, l, 4)
    assert np.array_equal(up, [nan] * 4 + [100, 75], equal_nan=True)  # the high of 9 came back on day 4
    assert np.array_equal(down, [nan] * 4 + [50, 25], equal_nan=True)
    s = side(np.r_[np.linspace(100, 200, 60), np.linspace(198, 120, 40)], pop.aroon)
    assert (s[30:60] == 1).all() and s[-1] == -1


@pytest.mark.parametrize("fn", [pop.supertrend, pop.parabolic_sar])
def test_the_always_in_the_market_rules_turn_with_a_reversal(fn):
    s = side(np.r_[np.linspace(100, 200, 80), np.linspace(196, 100, 40)], fn, wick=0.01)
    assert (s[40:80] == 1).all() and s[-1] == -1 and (np.diff(s[79:]) != 0).sum() == 1
