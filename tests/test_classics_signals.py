"""Filters and price patterns (pradolab/xs/classics/signals.py) on series whose answer is known (TG-66)."""
import numpy as np
import pytest

from pradolab.xs.classics import signals as sig
from test_classics import context, cut, market
from test_classics_popular import side

nan = np.nan


def test_the_ehlers_trendline_has_no_lag_on_a_straight_line():
    x = 100 + 2.0 * np.arange(300)
    line = sig.trendline(x)
    assert np.allclose(line[2:6], (x[2:6] + 2 * x[1:5] + x[:4]) / 4) and np.allclose(line[-1], x[-1])
    a, price = 0.07, np.r_[x[:6], 130.0]  # the 7th day by hand, from the book's formula
    by_hand = (a - a * a / 4) * 130 + a * a / 2 * price[5] - (a - 0.75 * a * a) * price[4] \
        + 2 * (1 - a) * line[5] - (1 - a) ** 2 * line[4]
    assert sig.trendline(price)[6] == pytest.approx(by_hand)


def test_dfa_measures_whether_moves_persist():
    e = np.random.default_rng(0).normal(size=(2000, 257))
    assert abs(sig.dfa(e[:, 1:]).mean() - 0.5) < 0.02
    assert sig.dfa(e[:, 1:] + e[:, :-1]).mean() > 0.55 and sig.dfa(e[:, 1:] - 0.9 * e[:, :-1]).mean() < 0.3
    r, logs = e[0, 1:], []  # one row the slow way, a fitted line per box
    path = np.cumsum(r - r.mean())
    for s in (8, 16, 32, 64):
        rest = [b - np.polyval(np.polyfit(np.arange(s), b, 1), np.arange(s)) for b in path.reshape(-1, s)]
        logs.append(np.log(np.sqrt(np.mean(np.square(rest)))))
    assert sig.dfa(r[None])[0] == pytest.approx(np.polyfit(np.log([8, 16, 32, 64]), logs, 1)[0])


def test_ssa_step_is_that_of_the_rebuilt_series_and_exact_on_a_line():
    assert sig.ssa_step(5 + 0.3 * np.arange(60.0)[None])[0] == pytest.approx(0.3)
    x = np.cumsum(np.random.default_rng(1).normal(size=60))
    x -= x.mean()
    m = np.array([x[i:i + 30] for i in range(31)]).T
    u, s, v = np.linalg.svd(m, full_matrices=False)
    m = u[:, :2] * s[:2] @ v[:2]
    series = [m[::-1].diagonal(k).mean() for k in range(-29, 31)]  # the mean of each antidiagonal
    assert sig.ssa_step(x[None])[0] == pytest.approx(series[-1] - series[-2])


def test_hp_trend_follows_a_line_and_halves_a_cycle_of_its_period():
    assert sig.hp_step(256, 60) @ (7 + 0.2 * np.arange(256)) == pytest.approx(0.2)
    assert (40 / (2 * np.pi)) ** 4 == pytest.approx(1600, rel=0.03)  # quarters: the usual setting is a 10-year cycle
    n, wave = 601, np.cos(2 * np.pi * (np.arange(601) - 300) / 60)
    bend = np.diff(np.eye(n), n=2, axis=0)
    trend = np.linalg.solve(np.eye(n) + (60 / (2 * np.pi)) ** 4 * bend.T @ bend, wave)
    assert trend[300] == pytest.approx(0.5, abs=0.01)
    assert sig.hp_step(n, 60) @ wave == pytest.approx(trend[-1] - trend[-2])


def test_analogs_average_what_came_after_the_most_similar_paths():
    rng = np.random.default_rng(2)
    close, vol = np.exp(np.cumsum(rng.normal(0, 0.03, (120, 6)), axis=0)), rng.uniform(0.5, 1, (120, 6))
    uni = np.ones(close.shape, dtype=bool)
    uni[:40, 2] = False
    rows, score = sig.analog_scores(close, uni, vol, path=10, ahead=5, k=3, wait=20)
    x, t = np.log(close), rows[-1]
    past = []
    for s in rows[:-1]:
        out = np.where(uni[s], (x[s + 5] - x[s]) / vol[s], nan)
        past += [(np.corrcoef(x[s - 9:s + 1, j], x[t - 9:t + 1, 4])[0, 1], out[j] - np.nanmean(out)) for j in range(6)
                 if uni[s, j]]
    assert score[-1, 4] == pytest.approx(np.mean([o for _, o in sorted(past)[-3:]]))
    assert np.isnan(score[:3]).all() and np.isfinite(score[5:, 0]).all()  # 5 or 6 paths a time, 20 needed


def test_a_ride_ends_after_its_days_at_its_stop_with_a_new_signal_or_with_the_universe():
    signal = np.array([1, 0, 0, 0, 1, 0, 0, -1, 1, 0])
    close = np.array([10, 9, 11, 12, 10, 7, 10, 10, 10, 10.0])
    uni = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0], dtype=bool)
    # 3 days, then out; stopped below 8 on day 5; reversed on days 7 and 8; out of the universe on day 9
    assert sig.ride(signal, close, np.full(10, 8.0), uni, 3).tolist() == [1, 1, 1, 0, 1, 0, 0, -1, 1, 0]


def candle_market(last, falling=True):
    """Ten steady days, then the given (open, high, low, close) candles."""
    c = np.arange(120.0, 109, -1) if falling else np.arange(100.0, 111)  # the last close is 110 either way
    before = np.column_stack([c[:-1], np.maximum(c[1:], c[:-1]) + 0.1, np.minimum(c[1:], c[:-1]) - 0.1, c[1:]])
    return np.vstack([before, last]).T


@pytest.mark.parametrize("last,falling,expected", [
    ((110, 111.6, 109.9, 111.5), True, 1),  # opens at the close of the 111 -> 110 day and closes above 111
    ((110, 111.6, 109.9, 110.9), True, 0),  # not above yesterday's open
    ((110, 110.1, 108.4, 108.5), False, -1),
    ((110, 110.1, 108.4, 108.5), True, 0),  # the same candle in a downtrend is no reversal
    ((110, 110.5, 107, 110.4), True, 1),  # a hammer: shadows 3 and 0.1, body 0.4
    ((110, 111.5, 107, 110.4), True, 0),  # upper shadow too long
    ((110, 113, 109.5, 109.6), False, -1),  # a shooting star
])
def test_candle_reversals_need_the_pattern_and_the_trend_before_it(last, falling, expected):
    assert sig.candle_signal(*candle_market([last], falling))[-1] == expected


def test_the_hammer_does_not_see_the_future_either():
    p, x = market()  # its wicks are symmetric, so the shared test never meets a hammer; stretch some lower ones
    long_tail = np.random.default_rng(1).random(x["low"].shape) < 0.2
    body_low, body_high = np.fmin(x["open"], x["close"]), np.fmax(x["open"], x["close"])
    x["low"] = np.where(long_tail, body_low - 3 * (body_high - body_low), x["low"])
    x["high"] = np.where(long_tail, body_high, x["high"])
    assert np.nansum(sig.hammer(*(x[f] for f in ("open", "high", "low", "close")))[0]) > 500
    w = sig.candles(p, context(p, x))
    q, y = cut(p, x, 641)
    assert np.allclose(sig.candles(q, context(q, y)), w[:641], rtol=1e-9, atol=1e-12, equal_nan=True)


def test_a_narrow_day_counts_only_if_the_next_day_leaves_its_range():
    high = np.array([12, 12, 12, 12, 12, 12, 11, 13, 13, 11.5, 14.0])
    low = np.array([8, 8, 8, 8, 8, 8, 9.5, 9, 9, 9.5, 9.0])
    close = np.array([10, 10, 10, 10, 10, 10, 10, 11.2, 9, 10, 9.2])
    # day 6 is the narrowest of 7 and inside day 5; day 9 is inside day 8, but day 6 was narrower
    assert sig.break_signal(high, low, close, "nr7").tolist() == [0] * 7 + [1, 0, 0, 0]
    assert sig.break_signal(high, low, close, "inside").tolist() == [0] * 7 + [1, 0, 0, -1]


def test_heikin_ashi_candles_by_hand():
    o, h, l, c = np.array([10, 12, 11.0]), np.array([13, 14, 12.0]), np.array([9, 11, 7.0]), np.array([12, 11, 8.0])
    first, last = sig.heikin_ashi_body(o, h, l, c)
    assert np.allclose(last, [11, 12, 9.5]) and np.allclose(first, [11, 11, 11.5])


def test_keltner_turns_at_the_bands_and_not_in_between():
    c = np.r_[np.full(50, 100.0), 103, 100, 100, 97, 100]  # the average stays near 100, the 10-day range is 2
    assert side(c, sig.keltner, wick=0.01)[48:].tolist() == [0, 0, 1, 1, 1, -1, -1]
    assert side(np.r_[c[:50], 101.5], sig.keltner, wick=0.01)[-1] == 0
