"""The rules of classics/meanrev.py on data where the right answer is known by hand (TG-59)."""
import math

import numpy as np
import pytest

from pradolab.xs.classics import meanrev as mr
from pradolab.xs.panel import DailyPanel

DAY = 86_400_000


def panel(price, universe=None):
    price = np.asarray(price, dtype=float)
    t, n = price.shape
    uni = np.ones((t, n), dtype=bool) if universe is None else universe
    return DailyPanel(np.arange(t, dtype=np.int64) * DAY, [f"S{j}USDT" for j in range(n)], ["A"] * n, price, price,
                      np.ones((t, n), dtype=bool), np.zeros((t, n)), uni, np.zeros(t, dtype=bool), {})


def test_contrarian_buys_the_losers_by_how_much_they_lost():
    p = panel(np.ones((1, 4)), np.array([[True, True, True, False]]))
    w = mr.contrarian(p, {"r": np.array([[0.06, 0.0, -0.03, 0.5]])})  # mean of the universe +1%: +5, -1, -4 against it
    assert w[0] == pytest.approx([-1.0, 0.2, 0.8, 0.0])  # $1 short, $1 long


def test_half_life_of_a_known_process_and_of_a_random_walk():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.04, (366, 1500))
    ar = np.zeros_like(noise)
    for t in range(1, len(ar)):
        ar[t] = 0.9 * ar[t - 1] + noise[t]  # a tenth of the gap closes every day: ln 2 / 0.1 = 6.9 days
    half, tstat = mr.reversion(ar, 365)
    assert np.median(half[-1]) == pytest.approx(np.log(2) / 0.1, rel=0.1) and (tstat[-1] < mr.DF5).mean() > 0.99
    half, tstat = mr.reversion(np.cumsum(noise, axis=0), 365)
    assert 45 < np.nanmedian(half[-1]) < 65  # looks mean-reverting although it is not...
    assert 0.03 < (tstat[-1] < mr.DF5).mean() < 0.07  # ...which the test sees, at its 5%
    assert np.isnan(half[:365]).all()  # no fit before a full window


def test_zscore_uses_each_cell_s_own_lookback():
    y = np.array([[9.0, 1.0], [1.0, 1.0], [2.0, 4.0], [3.0, 5.0]])
    z = mr.zscore(y, np.array([3, 2]))
    assert z[3] == pytest.approx([1.0, np.sqrt(0.5)])  # (3 - 2) / 1 and (5 - 4.5) / 0.707
    assert np.isnan(z[1, 0]) and np.isnan(mr.zscore(np.where(y == 2, np.nan, y), 3)[3, 0])


def year_then(*later):
    """Two coins: 1, and one that wobbles by 0.1 around it for a year (2 sd = 0.2), then steps to each (row, value)."""
    b = 1 + 0.1 * np.where(np.arange(560) % 2, 1, -1.0)
    b[[0, 31]] = 1.0  # row 31 is the first formation day of 1 February 1971: the index base
    for row, value in ((396, 1.05), *later):
        b[row:] = value
    return np.column_stack([np.ones(560), b])


def february(p):
    """The trades of the formation of row 396, 1 February 1971: traded until row 577, past the end of the panel."""
    return [x for x in mr.distance_items(p, {}, 1) if x[0] == 396]


def test_distance_opens_at_two_sigma_and_closes_at_the_crossing():
    p = panel(year_then((406, 1.3), (411, 1.1), (416, 0.99), (426, 1.05)))
    (_, cols, s, _, share), = february(p)
    assert cols == [0, 1] and share == pytest.approx(1 / 6)
    assert np.flatnonzero(s).tolist() == list(range(10, 20)) and (s[10:20] == 1).all()  # long the cheap one, coin 0
    n, days, profit = mr.outcomes(p, february(p))["back"]
    assert (n, days) == (1, 10) and profit == pytest.approx((1 - 1.1 / 1.3) + (1 - 0.99 / 1.1))
    w = mr.distance(p, {}, n_pairs=1)
    assert np.isnan(w[407]).all() and np.isfinite(w[[406, 416]]).all()  # drifts between open and close


def test_a_trade_that_never_comes_back_is_closed_by_the_window_or_a_leaving_coin():
    p = panel(year_then((406, 1.3), (430, 2.0)))
    assert mr.outcomes(p, february(p))["open"][:2] == (1, 154)
    p.universe[500:, 1] = False
    n, days, profit = mr.outcomes(p, february(p))["left"]
    assert (n, days) == (1, 94) and profit == pytest.approx(1 - 2.0 / 1.3)
    longer = panel(np.vstack([p.close, np.repeat(p.close[-1:], 40, axis=0)]))
    assert mr.outcomes(longer, february(longer))["end"][:2] == (1, 577 - 406)


def test_pairs_are_the_closest_indices_of_the_past_year():
    rng = np.random.default_rng(2)
    r = rng.normal(0, 0.03, (420, 4))
    r[:, 2] = r[:, 0] + rng.normal(0, 0.002, 420)  # 0 and 2 move together until the formation ends
    r[396:, 2] = 0.2  # what happens later must not matter
    p = panel(np.exp(np.cumsum(r, axis=0)))
    assert mr.pairs(p, {})[-1][0] == 396 and mr.pairs(p, {})[-1][2][0] == (0, 2)


def test_kalman_follows_a_hedge_ratio_that_changes():
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.normal(0, 0.05, (1200, 1)), axis=0)
    y = np.where(np.arange(1200)[:, None] < 600, 0.5 * x, 1.5 * x - x[600]) + rng.normal(0, 0.01, (1200, 1))
    e, q, b = mr.kalman_filter(y, x)
    assert e[0] == y[0] and q[0] == pytest.approx(1e-3 + 1e-4 / (1 - 1e-4) * (x[0] ** 2 + 1))  # nothing known yet
    assert b[599, 0] == pytest.approx(0.5, abs=0.2) and b[-1, 0] == pytest.approx(1.5, abs=0.2)
    y[700] = np.nan
    e, _, b = mr.kalman_filter(y, x)
    assert e[700, 0] == 0 and b[700, 0] == b[699, 0] and np.isfinite(b).all()


def test_johansen_finds_the_hidden_combination():
    rng = np.random.default_rng(4)
    walks = np.cumsum(rng.normal(0, 0.03, (365, 2)), axis=0)
    spread = np.zeros(365)
    for t in range(1, 365):
        spread[t] = 0.8 * spread[t - 1] + rng.normal(0, 0.02)
    trace, v = mr.johansen(np.column_stack([walks, 0.6 * walks[:, 0] + 0.4 * walks[:, 1] + spread]))
    assert trace > mr.TRACE5 and v / v[2] == pytest.approx([-0.6, -0.4, 1.0], abs=0.1)
    passed = [mr.johansen(np.cumsum(rng.normal(0, 0.03, (365, 3)), axis=0))[0] > mr.TRACE5 for _ in range(500)]
    assert 0.05 < np.mean(passed) < 0.14  # unrelated walks without a drift: 9%, more than the 5% on the label


def test_a_careful_trade_ends_after_three_half_lives_or_an_unheard_of_loss():
    z = np.array([np.nan, 1, 2, 1, np.nan, 1, 1, 1, -1, -1, 1, 1, 1, 1.0])[:, None]
    y, half = np.zeros((14, 1)), np.full((14, 1), 2.0)
    y[0] = 0.5  # the range of the days before the first trades
    kept = mr.careful_z(z, y, half, 20)[:, 0]
    # out on day 1 + 3 x 2 = 7 although z stays above 0; the crossing on day 8 starts a new trade, and so does day 10
    assert np.nan_to_num(kept).tolist() == [0, 1, 2, 1, 0, 1, 1, 0, -1, -1, 1, 1, 1, 1]
    y[11:] = [[0.5], [0.51], [0.0]]  # short from day 10 at 0: a loss of 0.5 is known from day 0, 0.51 is not
    assert mr.careful_z(z, y, half, 20)[10:, 0].tolist() == [1, 1, 0, 0]
    assert mr.careful_z(-z, y, half, 20)[10:, 0].tolist() == [-1, -1, -1, -1]  # the same move is a gain for a long
    assert mr.careful_z(z, y, half, 9)[10:, 0].tolist() == [1, 0, 0, 0]  # a window without day 0: 0.5 is new as well


def test_careful_halflife_asks_for_ten_times_the_half_life_in_data():
    rng = np.random.default_rng(6)
    noise, y = rng.normal(0, 0.03, (800, 40)), np.zeros((800, 40))
    for t in range(1, 800):
        y[t] = 0.95 * y[t - 1] + noise[t]
    p, half = panel(np.exp(y)), mr.reversion(y, 100)[0]
    plain, careful = (mr.halflife(p, {"r": mr.lab.signal_returns(p)}, 100, False, c) != 0 for c in (False, True))
    long, short = (half > 10) & (half < 50), half <= 10
    assert plain[long].mean() > 0.9 and not careful[long].any()  # 10 days is a tenth of the window
    assert short.mean() > 0.2 and careful[short].mean() > 0.8


def test_careful_johansen_gives_up_a_basket_that_does_not_come_back():
    rng = np.random.default_rng(7)
    walks, spread = np.cumsum(rng.normal(0, 0.03, (577, 2)), axis=0), np.zeros(577)
    for t in range(1, 577):
        spread[t] = 0.8 * spread[t - 1] + rng.normal(0, 0.02)
    spread[396:] = spread[395] + 0.01 * np.arange(1, 182)  # from the first trading day on it only runs away
    p = panel(np.exp(np.column_stack([walks, 0.6 * walks[:, 0] + 0.4 * walks[:, 1] + spread])))
    ctx = {"ohlcv": {"volume": np.ones(p.close.shape)}}
    (_, _, plain, v, _), (_, _, careful, _, _) = ([x for x in mr.johansen_items(p, ctx, c) if x[0] == 396][0]
                                                  for c in (False, True))
    assert v[2] != 0 and (np.sign(plain[20:]) == -np.sign(v[2])).all()  # against the drift for six months
    start = np.flatnonzero(np.diff(np.sign(plain), prepend=0))[-1]
    days = np.flatnonzero(careful[start:] == 0)[0]
    half = mr.reversion((np.log(p.close[31:396]) @ v)[:, None], 364)[0][-1, 0]
    assert days == math.ceil(3 * half) and not careful[start + days:].any()


def test_a_fitted_filter_trades_calm_and_wild_pairs_alike():
    rng = np.random.default_rng(8)
    x = np.vstack([np.zeros(3), np.cumsum(rng.normal(0, 0.04, (546, 3)), axis=0)])
    a, b = np.cumsum(rng.normal(0, 0.005, (2, 547, 3)), axis=1)
    y = a + (1 + b) * x + rng.normal(0, 1, (547, 3)) * [0.005, 0.03, 0.12]
    delta, ve = mr.fit_filter(y[:365], x[:365])
    assert np.sqrt(ve) == pytest.approx([0.005, 0.03, 0.12], rel=0.2)
    assert np.sqrt(delta[:2]) == pytest.approx([0.005, 0.005], rel=0.5)  # the grid's steps are a factor 1.8 apart
    traded = lambda *how: [(np.abs(e) > np.sqrt(q))[365:].mean(axis=0)  # noqa: E731
                           for e, q, _ in [mr.kalman_filter(y, x, *how)]][0]
    assert traded()[0] == 0 and traded()[2] > 0.6  # Chan's numbers: never and nearly always
    fitted = traded(delta, ve, mr.UNKNOWN)
    assert (fitted > 0.2).all() and (fitted < 0.45).all()  # a normal miss is beyond one sd 32% of the time


def test_a_filter_that_knows_nothing_believes_the_first_days():
    x = np.array([[0.0], [1.0], [2.0]])
    e, _, b = mr.kalman_filter(3 * x + 1, x, start=mr.UNKNOWN)
    assert e[0] == 1 and e[1] == pytest.approx(3) and b[1] == pytest.approx(3, abs=1e-3)
    assert e[2] == pytest.approx(0, abs=1e-2)


def test_garch_finds_the_calm_and_the_stormy_days():
    rng = np.random.default_rng(9)
    u, h = np.zeros((3000, 60)), np.ones(60)
    for t in range(3000):
        u[t] = np.sqrt(h) * rng.normal(size=60)
        h = 0.1 + 0.1 * u[t] ** 2 + 0.8 * h
    alpha, beta, ahead = mr.garch(u)
    assert alpha.mean() == pytest.approx(0.1, abs=0.02) and beta.mean() == pytest.approx(0.8, abs=0.05)
    assert np.corrcoef(ahead, h)[0, 1] > 0.95  # the forecast for the day after


def test_simulated_profit_against_the_formula_for_a_spread_without_memory():
    x = np.random.default_rng(10).normal(0, 0.05, (20000, 1))
    sd, gain = x.std(ddof=1), []
    for k in mr.LEVELS:
        beyond = math.erfc(k / math.sqrt(2))  # the chance of a day beyond the level: 1 / beyond days until one comes...
        opened = 2 * math.exp(-k * k / 2) / math.sqrt(2 * math.pi) / beyond  # ...the mean distance then, in sd...
        closed = math.sqrt(2 / math.pi)  # ...and 2 days until one lies on the other side, this far from the mean
        gain.append((sd * (opened + closed) - 4 * mr.LEG_COST) * mr.HORIZON / (1 / beyond + 2))
    assert mr.simulated_profit(x, np.zeros(1))[0] == pytest.approx(gain, rel=0.02, abs=0.01)


def test_simulated_waits_longer_the_dearer_the_trade_and_leaves_a_spread_that_never_pays():
    rng = np.random.default_rng(11)
    noise, x = rng.normal(0, 1, (365, 1)), np.zeros((365, 1))
    for t in range(1, 365):
        x[t] = 0.8 * x[t - 1] + noise[t]
    profit = mr.simulated_profit((x - x.mean()) * [[0.03, 0.0015, 0.0003]], np.full(3, 0.8))
    best = mr.LEVELS[profit.argmax(axis=1)]
    assert best[0] < best[1]  # an sd of 5% against one of 0.25%, where a trade costs 0.28%
    assert profit[2].max() <= 1e-4 and profit[0].max() > 0.5


def test_simulated_trades_the_spread_that_reverts_from_its_level_to_the_mean():
    rng = np.random.default_rng(12)
    common, gap = np.cumsum(rng.normal(0, 0.03, 577)), np.zeros(577)
    for t in range(1, 577):
        gap[t] = 0.8 * gap[t - 1] + rng.normal(0, 0.02)
    y = np.column_stack([common + gap, common])
    (_, cols, s, h, share), = [x for x in mr.simulated_items(panel(np.exp(y)), {}, 1) if x[0] == 396]
    spread = (y[:, 0] - y[:, 1]) - (y[31:396, 0] - y[31:396, 1]).mean()
    assert cols == [0, 1] and h.tolist() == [1, -1] and share == pytest.approx(1 / 6)
    assert (s * spread[396:] <= 0).all() and (s != 0).mean() > 0.5  # always against the gap
    y[:, 0] = common + 0.01 * 1.01 ** np.arange(577)  # a gap that grows ever faster: nothing to simulate
    assert mr.simulated_items(panel(np.exp(y)), {}, 1) == []
