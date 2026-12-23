"""The smart-money rules of pradolab/xs/classics/smc.py on candles whose answer is known by hand (TG-62)."""
import numpy as np
import pytest

from pradolab.xs import lab
from pradolab.xs.classics import smc
from pradolab.xs.panel import DailyPanel

nan = np.nan


def candles(*rows):
    """Columns open, high, low, close."""
    return np.array(rows, dtype=float).T


def side(rows, fn, uni=None, **params):
    """The sign of a coin's weight on every day, after 40 quiet days that only serve to know its volatility."""
    o, h, l, c = (np.r_[np.tile([v, v + 0.01], 20), x][:, None] for v, x in zip((20, 21, 19, 20), candles(*rows)))
    uni = np.ones(c.shape, bool) if uni is None else np.r_[np.ones(40, bool), uni][:, None]
    p = DailyPanel(np.arange(len(c), dtype=np.int64) * 86_400_000, ["BTCUSDT"], ["A"], c, c.copy(), uni | True, c * 0, uni,
                   np.zeros(len(c), bool))
    ctx = {**lab.context(p), "ohlcv": {"open": o, "high": h, "low": l, "close": c}}
    return np.sign(np.nan_to_num(fn(p, ctx, **params)[40:, 0])).tolist()


def test_a_swing_high_is_known_only_n_days_later():
    high = np.array([1.0, 2, 5, 3, 2, 4, 9, 8, 7, 6])
    # n = 2: the 5 of day 2 beats days 0, 1, 3 and 4, so it is known on day 4; the 9 of day 6 on day 8, not before
    assert np.array_equal(smc.swing_level(high, 2), [nan] * 4 + [5] * 4 + [9] * 2, equal_nan=True)
    for k in range(1, len(high)):  # what was said on day k never changes when later days arrive: no repainting
        assert np.array_equal(smc.swing_level(high[:k], 2), smc.swing_level(high, 2)[:k], equal_nan=True)


def test_of_two_equal_highs_the_last_one_is_the_swing():
    assert np.array_equal(smc.swing_level(np.array([1.0, 5, 5, 2, 1]), 1), [nan, nan, nan, 5, 5], equal_nan=True)


def test_structure_breaks_on_a_close_and_a_wick_is_a_sweep():
    #                 the high of 14 on day 2 is known on day 4, the low of 8 on day 6 on day 8
    h = np.array([11.0, 12, 14, 13, 12, 11, 10, 11, 12, 15, 16, 12, 10.0])
    l = np.array([9.0, 10, 12, 11, 10, 9, 8, 9, 10, 11, 13, 10, 7.0])
    c = np.array([10.0, 11, 13, 12, 11, 10, 9, 10, 11, 13, 15, 11, 7.5])
    broken, swept, defined = smc.level_events(h, l, c, 2)
    assert np.flatnonzero(np.isfinite(defined))[0] == 8
    assert swept.tolist() == [0] * 9 + [1, 0, 0, 0]  # day 9: 15 traded, 13 closed; the level is 14
    assert broken.tolist() == [0] * 10 + [1, 0, -1]  # day 10 closes at 15, day 12 at 7.5 under the low of 8


def test_a_break_waits_for_the_day_that_confirms_the_swing():
    # day 4 closes at 12, above the high of 11 on day 2; that high is confirmed on day 3 (n = 1), so day 4 is a break ...
    c = np.array([8.0, 9, 10, 9, 12])
    assert smc.level_events(c + 1, c - 1, c, 1)[0].tolist() == [0, 0, 0, 0, 1]
    # ... but with n = 2 the swing needs day 4 too, whose high is above it: there is no swing and no break
    assert not smc.level_events(c + 1, c - 1, c, 2)[0].any()


@pytest.mark.parametrize("n", [2, 5])
def test_no_event_of_a_day_changes_when_later_days_arrive(n):
    # test_classics cuts the history at two days only, which misses a swing used on its own day; here at every day
    rng = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, 250)))
    h, l = c * np.exp(rng.uniform(0, 0.03, 250)), c / np.exp(rng.uniform(0, 0.03, 250))
    full = smc.level_events(h, l, c, n)
    assert (full[0] != 0).sum() > 5 and (full[1] != 0).sum() > 5
    for k in range(1, 250):
        for now, later in zip(smc.level_events(h[:k], l[:k], c[:k], n), full):
            assert np.array_equal(now, later[:k], equal_nan=True), k


def test_structure_is_long_after_a_bullish_break_and_short_after_a_bearish_one():
    path = [20, 21, 22, 21, 20, 19, 20, 21, 23, 24, 23, 21, 18, 17]  # closes; the wicks are 0.5
    s = side([(x, x + .5, x - .5, x) for x in path], smc.structure, n=2)
    # high of 22.5 known on day 4, broken by the close of 23; low of 18.5 known on day 7, broken by the close of 18
    assert s[8:] == [1, 1, 1, 1, -1, -1] and 1 not in s[:8]


def test_the_order_block_is_the_last_opposite_candle_before_the_break():
    o, h, l, c = candles((10, 12, 9, 11), (11, 12, 8, 9), (9, 11, 7, 8), (8, 11, 8, 10), (10, 15, 10, 14), (14, 15, 9, 10))
    s, near, far = smc.last_opposite(o, h, l, c, np.array([0, 0, 0, 0, 1, -1]))
    assert s.tolist() == [0, 0, 0, 0, 1, -1]
    assert (near[4], far[4]) == (11, 7) and (near[5], far[5]) == (10, 15)  # day 2's candle, then day 4's
    assert smc.last_opposite(o, h, l, c, np.array([-1, 0, 0, 0, 0, 0]))[0].tolist() == [0] * 6  # nothing before it


def test_a_gap_is_the_space_between_the_first_and_the_third_candle():
    h, l = np.array([10.0, 14, 16, 15, 9]), np.array([8.0, 9, 12, 11, 7])
    s, near, far = smc.gaps(h, l)
    assert s.tolist() == [0, 0, 1, 0, -1]
    assert (near[2], far[2]) == (12, 10) and (near[4], far[4]) == (9, 12)  # 10 to 12; then 9 (its high) to 12 (day 2's low)


ZONE = dict(side=np.array([1, 0, 0, 0, 0, 0]), near=np.array([12.0] * 6), far=np.array([10.0] * 6))


@pytest.mark.parametrize("low,close,expected", [
    ([12, 13, 11, 12, 9, 9], [15, 15, 14, 13, 9.5, 11], [0, 0, 1, 1, 0, 0]),  # touched on day 2, closed through on day 4
    ([12, 13, 9, 11, 11, 11], [15, 15, 9.5, 12, 12, 12], [0] * 6),            # the touch itself closes through: void
    ([12, 13, 9, 9, 13, 13], [15, 15, 11, 10, 14, 15], [0, 0, 1, 1, 1, 1]),   # a wick through the zone is no exit
    ([13, 13, 13, 13, 13, 13], [15, 15, 16, 17, 18, 19], [0] * 6)])           # price never came back
def test_a_zone_is_entered_on_the_return_and_left_through_its_far_edge(low, close, expected):
    low, close = np.array(low, float), np.array(close, float)
    ones = np.ones(6, bool)
    assert smc._zone_trades(ones, low + 9, low, close, **ZONE).tolist() == expected
    short = smc._zone_trades(ones, -low, -low - 9, -close, -ZONE["side"], -ZONE["near"], -ZONE["far"])
    assert (-short).tolist() == expected  # the mirror image


def test_the_gap_rule_buys_the_return_into_the_gap():
    rows = [(20, 21, 19, 20), (20, 25, 20, 25), (25, 27, 23, 26), (26, 28, 25, 27), (27, 27, 22, 24), (24, 26, 22, 25),
            (25, 25, 19, 20)]  # gap 21-23, touched on day 4 (low 22), closed through on day 6 (20 < 21)
    assert side(rows, smc.fair_value_gap) == [0, 0, 0, 0, 1, 1, 0]


def test_a_sweep_goes_the_other_way_at_once_until_a_close_beyond_the_wick():
    path = [20, 21, 22, 21, 20.5, 19.7, 20.5, 21]  # wicks 0.5: swing high 22.5, swing low 19.2
    rows = [(x, x + .5, x - .5, x) for x in path] + [(21, 24, 21, 22), (22, 23.9, 22, 23.8), (23.8, 25, 23, 24.5)]
    # day 8 trades at 24 and closes at 22: short; day 9 closes above the level but under the wick; day 10 above the wick
    assert side(rows, smc.liquidity_sweep, n=2)[7:] == [0, -1, -1, 0]


def test_a_coin_that_left_the_universe_needs_a_new_zone():
    rows = [(20, 21, 19, 20), (20, 25, 20, 25), (25, 27, 23, 26), (27, 27, 22, 24), (24, 26, 22, 25), (25, 26, 22, 25)]
    assert side(rows, smc.fair_value_gap) == [0, 0, 0, 1, 1, 1]
    assert side(rows, smc.fair_value_gap, np.array([1, 1, 1, 1, 0, 1], bool)) == [0, 0, 0, 1, 0, 0]
