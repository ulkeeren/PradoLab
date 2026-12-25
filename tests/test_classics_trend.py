"""The trend followers' rules on data where the answer is known by hand (TG-59)."""
import numpy as np
import pytest

from pradolab.xs import lab
from pradolab.xs.classics import trend
from pradolab.xs.panel import DailyPanel

DAY = 86_400_000


def panel(close, sector=None):
    close = np.asarray(close, dtype=float)
    t, n = close.shape
    return DailyPanel(np.arange(t, dtype=np.int64) * DAY, ["BTCUSDT"] + [f"S{j}USDT" for j in range(1, n)],
                      sector or ["A"] * n, close, close, np.ones((t, n), bool), np.zeros((t, n)),
                      np.ones((t, n), bool), np.zeros(t, bool), {})


def candles(close, half=0.0):
    close = np.asarray(close, dtype=float)
    return {"close": close, "high": close + half, "low": close - half}


def col(*x):
    return np.array(x, dtype=float)[:, None]


def test_ema_weights_what_it_has_seen_and_skips_gaps():
    e = trend._ema(col(1, 2, np.nan, 4), 0.5)[:, 0]
    assert e[1] == pytest.approx((2 * 1 + 1 * 0.5) / 1.5)
    assert e[2] == e[1] and e[3] == pytest.approx((4 * 1 + 2 * 0.5 + 1 * 0.25) / 1.75)


def test_a_new_coin_has_a_weighted_average_volatility_from_its_tenth_return_on():
    r = np.r_[np.nan, 0.5, np.tile([0.01, -0.01], 30)]  # a wild first day
    age = np.arange(61)[::-1]  # of the 61 returns
    weight = (1 - 2 / 33) ** age
    fast = [np.sqrt(365 * (weight[-n:] @ r[1:n + 1] ** 2) / weight[-n:].sum()) for n in range(10, 62)]
    vol = trend._vol({"r": r[:, None]})[:, 0]
    assert np.isnan(vol[9]) and vol[10] == pytest.approx(fast[0])
    assert vol[-1] == pytest.approx(0.7 * fast[-1] + 0.3 * np.mean(fast))


def test_a_new_coin_breaks_out_once_it_has_half_the_range_and_half_the_smoothing():
    f = trend._in_range(col(*np.r_[[np.nan] * 5, np.arange(100, 130)]), 20)[:, 0]
    assert np.isnan(f[:16]).all()  # 5 days before the listing, 10 of the 20 prices, 3 of the 5 smoothed values
    assert f[16:] == pytest.approx(20)  # the close is the top of the range
    p = panel(col(*range(100, 130)))
    assert np.flatnonzero(trend.breakout(p, lab.context(p))[:, 0])[0] == 11  # the first book, on the twelfth close


def test_forecasts_are_averaged_by_weight_and_a_missing_one_leaves_the_multiplier_alone():
    f = [col(4), col(50), col(np.nan)]  # 50 counts as 20
    assert trend._combine(f)[0, 0] == 12 and trend._combine(f, 1.5)[0, 0] == 18 and trend._combine(f, 2)[0, 0] == 20
    assert trend._combine(f, 1.0, (0.3, 0.1, 0.6))[0, 0] == pytest.approx((0.3 * 4 + 0.1 * 20) / 0.4)
    assert np.isnan(trend._combine(f[2:])[0, 0])


def test_ewmac_follows_the_trend_and_never_exceeds_the_capped_size():
    rng = np.random.default_rng(1)
    up = np.exp(np.cumsum(rng.normal(0.01, 0.02, 400)))
    p = panel(np.column_stack([up, 1 / up]))
    ctx = lab.context(p)
    w = trend.ewmac(p, ctx, fastest=2)
    assert w[-1, 0] > 0 > w[-1, 1]
    most = 0.20 / trend._vol(ctx)[-1] / 2 * trend.CAP / 10  # forecast 20 is twice the average position
    assert (np.abs(w[-1]) <= most * 1.1 + 1e-12).all() and np.abs(w[-1]).max() > most.min() / 2


def test_breakout_of_a_straight_rise_is_at_the_top_of_every_range():
    p = panel(col(*np.linspace(100, 500, 700)))
    ctx = lab.context(p)
    k = np.mean(list(trend.BREAKOUT_SCALAR.values()))
    want = min(20 * k * trend.FDM[5], 20) / 10 * 0.20 / trend._vol(ctx)[-1, 0]  # (close - middle) / range = 1/2
    assert trend.breakout(p, ctx, buffer=0.0)[-1, 0] == pytest.approx(want)


def test_buffering_stays_in_the_band_and_trades_less():
    rng = np.random.default_rng(2)
    p = panel(np.exp(np.cumsum(rng.normal(0, 0.03, (400, 4)), axis=0)))
    ctx = lab.context(p)
    exact, lazy = (trend.ewmac(p, ctx, fastest=2, buffer=b) for b in (0.0, 0.10))
    average = 0.20 / trend._vol(ctx)[100:] / 4
    assert (np.abs(lazy - exact)[100:] <= 0.10 * average + 1e-12).all()
    turnover = [lab.evaluate(p, w, start=100)["metrics"]["turnover_per_year"] for w in (exact, lazy)]
    assert turnover[1] < 0.8 * turnover[0]


def test_account_sizes_by_atr_adds_every_half_n_and_stops_two_n_from_the_last_fill():
    close = col(100, 100.5, 101, 98, 96.9, 90)
    enter = col(1, 0, 0, 0, 0, 0)
    w = trend.account(panel(close), close, np.full(close.shape, 2.0), enter, 0 * enter, 0.01, stop=2, units=2)[:, 0]
    assert w[0] == pytest.approx(0.5)  # 1% of equity / N of 2 = 0.005 coins at 100
    assert np.isnan(w[1])  # a quarter of N in favour: no order
    equity = 1 + 0.005 * 1
    assert w[2] == pytest.approx((0.005 + 0.01 * equity / 2) * 101 / equity)
    assert np.isnan(w[3])  # 98 is above the stop, 101 - 2 x 2 = 97
    assert w[4] == 0 and np.isnan(w[5])


def test_account_trailing_stop_follows_the_best_close():
    close = col(100, 95, 90, 91.9, 93.1, 90)
    w = trend.account(panel(close), close, np.ones(close.shape), col(-1, 0, 0, 0, 0, 0), 0 * close, 0.002, stop=3,
                      trail=True)[:, 0]
    assert w[0] == pytest.approx(-0.2) and np.isnan(w[1:4]).all() and w[4] == 0  # 93.1 > 90 + 3


def test_turtle_limits_per_sector_and_side():
    close = np.full((1, 16), 100.0)
    sector = ["A"] * 8 + ["B"] * 4 + ["C"] * 4
    enter = np.linspace(2, 1, 16)[None]  # the first coins are the strongest
    w = trend.account(panel(close, sector), close, np.full(close.shape, 5.0), enter, 0 * enter, 0.01, per_sector=6,
                      per_side=12)[0]
    assert (w[:6] == pytest.approx(0.2)) and not w[6:8].any() and np.count_nonzero(w[8:]) == 6 and w[8:14].all()


def test_turtle_enters_on_the_20_day_break_and_leaves_on_the_10_day_one():
    close = np.r_[np.full(30, 100.0), 103, np.full(12, 104.0), 102.4, 100.0]  # day 43 is under the 10-day low, 103
    p = panel(close[:, None])
    w = trend.turtle(p, {"ohlcv": candles(close[:, None], half=1.0)}, 20, 10, units=1)[:, 0]
    traded = np.flatnonzero(~np.isnan(w))
    assert traded.tolist() == [30, 43] and w[30] > 0 and w[43] == 0  # the 2 N stop would be near 98.7


def test_clenow_core_needs_the_moving_averages_on_its_side():
    fall, jump = np.linspace(300, 100, 200), np.linspace(101, 200, 40)
    close = np.r_[fall, np.full(60, 100.0), jump][:, None]
    w = trend.clenow_core(panel(close), {"ohlcv": candles(close, half=1.0)})[:, 0]
    assert np.nanmin(w[:200]) < 0  # short on the way down
    first = np.flatnonzero(np.nan_to_num(w) > 0)[0]
    ema = [trend._span(close, n, 100)[first, 0] for n in (50, 100)]
    assert first > 260 and ema[0] > ema[1]  # 101 is a new 50-day high, but EMA 50 is still under EMA 100


def test_clenow_rank_prefers_the_smooth_rise_and_buys_nothing_when_the_index_is_down():
    t = np.arange(300)
    zigzag = 0.25 * np.where(t // 5 % 2, 1, -1)
    log = np.column_stack([0.001 * t, 0.004 * t, 0.0042 * t + zigzag, 0.0005 * t, 0.0005 * t])
    p = panel(np.exp(log))
    w = trend.clenow_rank(p, {"ohlcv": candles(p.close, half=0.01)})
    last = w[~np.isnan(w).all(axis=1)][-1]
    assert np.flatnonzero(last).tolist() == [1]  # top fifth of 5 coins: one; coin 2 rises faster but its R2 is low
    p.close[:, 0] = np.exp(-0.001 * t)
    assert not np.nan_to_num(trend.clenow_rank(p, {"ohlcv": candles(p.close, half=0.01)})).any()


def test_a_missing_candle_closes_the_position():
    close = np.r_[np.full(30, 100.0), 103, 104, np.nan, 104][:, None]
    w = trend.turtle(panel(np.nan_to_num(close, nan=104)), {"ohlcv": candles(close, half=1.0)}, 20, 10)[:, 0]
    assert w[30] > 0 and w[32] == 0


def test_a_reset_changes_the_size_and_not_the_trailing_stop():
    close, atr = col(100, 110, 108, 103.9), col(1, 1, 2, 2)
    w = trend.account(panel(close), close, atr, col(1, 0, 0, 0), 0 * close, 0.002, stop=3, trail=True, resize=2)[:, 0]
    assert w[0] == pytest.approx(0.2) and np.isnan(w[1])
    assert w[2] == pytest.approx(0.002 / 2 * 108)  # as if opened today: 0.2% of equity / an ATR of 2
    assert w[3] == 0  # under 110 - 3 x 2; counted from the reset, the stop would be 108 - 6


def test_clenow_core_resets_every_30_days_and_keeps_its_trades():
    close = np.r_[np.full(120, 100.0), np.linspace(101, 200, 100), np.full(5, 150.0)][:, None]
    x = {"ohlcv": candles(close, half=1.0)}
    book, monthly = (np.flatnonzero(~np.isnan(trend.clenow_core(panel(close), x, **k)[:, 0])).tolist()
                     for k in ({}, {"resize": 30}))
    assert book == [120, 220] and monthly == [120, 150, 180, 210, 220]


def test_clenow_plunger_enters_with_the_trend_on_the_day_the_pullback_passes_three_atr():
    def run(*after, sign=1):
        close = 500 + sign * (np.r_[np.arange(100.0, 250), after] - 100)[:, None]  # one step a day, the ATR is 2
        return trend.clenow_plunger(panel(close), {"ohlcv": candles(close, half=1.0)})[:, 0], close[:, 0]

    assert not np.nan_to_num(run(*[245] * 40)[0]).any()  # 5 from the extreme (250): under 3 ATR
    for sign in (1, -1):  # 8 from the extreme at an ATR of 2.2
        w, close = run(*[242] * 40, sign=sign)
        assert np.flatnonzero(~np.isnan(w)).tolist() == [150] and np.sign(w[150]) == sign
        assert abs(w[150]) == pytest.approx(0.002 / 2.1 * close[150], rel=0.03)
    w = run(242, 241, 240, 239, 238, 237, 236, 235, 234, 233, 232, *[231] * 20)[0]
    out = np.flatnonzero(~np.isnan(w))
    assert out[0] == 150 and len(out) == 2 and w[out[1]] == 0  # stopped 3 ATR lower, and no new trade while it stays down
