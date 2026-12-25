"""Rules of pradolab/xs/classics/phased.py on small cases worked out by hand (TG-74)."""
import numpy as np
import pytest

from pradolab.xs import lab, phases
from pradolab.xs.classics import phased as g
from pradolab.xs.panel import DAY_MS, DailyPanel

START = int(np.datetime64("2021-01-01", "ms").astype(np.int64))


def panel(close, funding=None, hole=(), universe=None):
    close = np.asarray(close, dtype=float)
    t, n = close.shape
    gone = np.isin(np.arange(t), hole)
    p = DailyPanel(START + np.arange(t, dtype=np.int64) * DAY_MS, ["BTCUSDT"] + [f"S{j}USDT" for j in range(1, n)],
                   ["A"] * n, close, close, np.isfinite(close), np.zeros((t, n)) if funding is None else funding,
                   np.ones((t, n), bool) if universe is None else universe, gone, {})
    return p, lab.context(p)


def states(ctx, name, s):
    ctx["phase", name] = np.asarray(s, dtype=float)


def noisy(drift, t, seed=0):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(np.asarray(drift) + rng.normal(0, 0.01, (t, len(drift))), axis=0))


def test_the_grid_is_the_fixed_list():
    assert len(g.GRID) == 27 and len({(f, tuple(p.items())) for f, p, _ in g.GRID}) == 27


def test_two_speed_trades_only_where_both_trends_agree_and_once_a_month():
    path = np.ones((430, 4)) * np.r_[np.zeros(1), np.arange(1, 430)][:, None] * 0.002
    path[:, 1] *= -1  # always down
    path[380:, 2] = path[380, 2] - 0.01 * np.arange(50)  # up over the year, down over the last two months
    path[380:, 3], path[:380, 3] = -path[380, 3] + 0.01 * np.arange(50), -path[:380, 3]  # the reverse
    noise = np.random.default_rng(0).normal(0, 1e-3, path.shape)
    p, ctx = panel(100 * np.exp(path + noise))
    w = g.two_speed(p, ctx)
    first = [t for t in range(430) if str(p.day[t].astype("datetime64[ms]"))[8:10] == "01"]
    assert np.flatnonzero(~np.isnan(w).all(axis=1)).tolist() == first
    row = w[first[-1]]  # 1 March 2022, row 424
    assert row[0] > 0 > row[1] and row[2] == 0 == row[3]
    assert row[0] == pytest.approx(0.40 / ctx["vol", 60.0][first[-1], 0] / 4)  # the flat coins count in the average


def test_a_channel_by_hand():
    c = np.array([1, 2, 3, 6, 5, 4.6, 4.4, 4, 5, 7.0])[:, None]
    # n = 3. Row 2: 3 is the highest of 1, 2, 3: in, stop 2. Row 3: middle of 2..6 = 4. Row 4: middle of 3..6 = 4.5.
    # Row 5: 4.6 is above that, middle of 4.6..6 = 5.3. Row 6: 4.4 is below 5.3: out. Row 8: 5 tops 4.4, 4: in again.
    assert g.channel(c, 3)[:, 0].tolist() == [0, 0, 1, 1, 1, 1, 0, 0, 1, 1]
    assert g.channel(np.array([3, 3, 3, 6, 4, 4, 3.4, 9])[:, None], 3)[:, 0].tolist() == [0, 0, 1, 1, 0, 0, 0, 1]


def test_a_size_stays_until_it_is_a_fifth_off():
    size = np.array([np.nan, 1.0, 1.19, 0.81, 1.21, 1.0, 0.96, np.nan, 2.0])[:, None]
    assert g.steady(size)[1:, 0].tolist() == [1, 1, 1, 1.21, 1.21, 0.96, 0.96, 2]


def test_the_ensemble_is_long_the_rising_coin_at_its_volatility():
    p, ctx = panel(noisy([0.01, -0.01], 500))
    w = g.donchian_ensemble(p, ctx)
    vol = ctx["r"][410:500, 0].std() * np.sqrt(365)
    assert (w >= 0).all() and w[-1, 1] < 0.1 * w[-1, 0]
    assert w[-1, 0] == pytest.approx(min(0.25 / vol, 2) / 2, rel=0.2)  # all nine in; half of the money per coin
    assert (w[:4] == 0).all()


def test_funding_spread_is_long_the_coins_that_paid_least():
    funding = np.tile(np.arange(12) * 1e-4, (30, 1))
    p, _ = panel(noisy(np.zeros(12), 30), funding)
    w = g.funding_spread(p)
    assert np.flatnonzero(~np.isnan(w).all(axis=1)).tolist() == [0, 7, 14, 21, 28]
    assert np.allclose(w[14], [0.125] * 4 + [0] * 4 + [-0.125] * 4) and (w[0] == 0).all()


def test_the_book_follows_the_state_and_a_change_enters_a_book_that_would_only_hold():
    p, _ = panel(noisy(np.zeros(2), 8), hole=[5])
    weekly = np.full((8, 2), np.nan)
    weekly[1] = [0.5, -0.5]
    daily = np.arange(16.0).reshape(8, 2)
    w = g._by_state(p, np.array([np.nan, 1, 1, 0, 0, 0, 1, 1.0]), {1: daily, 0: weekly})
    assert (w[0] == 0).all() and np.array_equal(w[[1, 2, 6, 7]], daily[[1, 2, 6, 7]])
    assert w[3].tolist() == [0.5, -0.5] and np.isnan(w[4:6]).all()
    late = g._by_state(p, np.array([1, 1, 1, 1, 1, 0, 0, 0.0]), {1: daily, 0: weekly})
    assert late[6].tolist() == [0.5, -0.5] and np.isnan(late[7]).all()  # the change on the hole day is not lost


def test_each_phase_rule_holds_the_right_thing_in_each_state():
    p, ctx = panel(noisy(np.r_[np.full(6, 0.004), np.full(6, -0.004)], 460), np.tile(np.arange(12) * 1e-4, (460, 1)))
    s = np.full(460, 1.0)
    s[:100], s[430:440], s[440:] = np.nan, 0, -1
    states(ctx, "stage", s)
    trend = g.tsmom(p, ctx, lookback=30)
    assert (trend[425] > 0).any() and (trend[425] < 0).any()

    w = g.phase_sides(p, ctx, "stage")
    assert np.array_equal(w[425], np.maximum(trend[425], 0)) and np.array_equal(w[435], trend[435])
    assert np.array_equal(w[450], np.minimum(trend[450], 0)) and (w[:100] == 0).all()

    w = g.phase_switch(p, ctx, "stage")
    assert np.array_equal(w[425], trend[425]) and np.array_equal(w[450], trend[450])
    assert np.array_equal(w[435], g.reversal(p, ctx, lookback=7)[435])

    w, short = g.phase_book(p, ctx, "stage"), g.held(p, g.two_speed(p, ctx))
    assert np.array_equal(w[425], g.donchian_ensemble(p, ctx)[425])
    assert w[430, :4].tolist() == [0.125] * 4 and (w[430, -4:] == -0.125).all() and np.isnan(w[431]).all()
    assert np.array_equal(w[440], np.minimum(short[440], 0)) and (w[440] < 0).any() and np.isnan(w[441]).all()

    states(ctx, "calm", np.where(s == 0, -1, s))
    w = g.phase_size(p, ctx, "calm")
    assert np.array_equal(w[425], trend[425]) and np.array_equal(w[435], trend[435] / 2) and (w[:100] == 0).all()


def test_each_coin_by_its_own_stage():
    p, ctx = panel(noisy([0.01, -0.01, 0.0], 300))
    states(ctx, "coin", np.tile([1, -1, 0], (300, 1)))
    w = g.phase_coin(p, ctx)[-1]
    assert np.allclose(w, np.array([1, -1, 0]) * 0.40 / ctx["vol", 60.0][-1] / 3)


def test_the_guard_leaves_momentum_when_a_wild_bear_market_has_hurt_it():
    """Calm: BTC rises and every coin has a trend. Wild (days 700-899 and from 1100 on): BTC falls and each coin goes
    against its own last 28 days, so that momentum loses."""
    rng, t = np.random.default_rng(4), 1300
    wild = (np.arange(t) >= 700) & (np.arange(t) < 900) | (np.arange(t) >= 1100)
    btc = np.where(wild, rng.normal(-0.02, 0.06, t), rng.normal(0.003, 0.01, t))
    tilt = np.linspace(-1, 1, 11)
    coins = tilt * 0.004 + rng.normal(0, 0.01, (t, 11))
    for k in np.flatnonzero(wild):
        coins[k] += -tilt * 0.004 - 0.01 * np.sign(coins[k - 28:k].sum(axis=0))
    only = np.arange(12) > 0  # BTC is the market, not a coin of the book: a short in it would pay for the rest
    p, ctx = panel(100 * np.exp(np.cumsum(np.column_stack([btc, coins]), axis=0)), universe=np.tile(only, (t, 1)))
    w, (plain, earned, _) = g.crash_guard(p, ctx), g._momentum(p, ctx, 28)
    assert np.nanmean(earned[~wild]) > 0 > np.nanmean(earned[wild])  # the story above is what the data says
    rows = np.flatnonzero(~np.isnan(plain).all(axis=1))
    size = np.abs(w[rows]).sum(axis=1) / np.abs(plain[rows]).sum(axis=1).clip(1e-9)
    assert np.array_equal(np.isnan(w), np.isnan(plain)) and size.max() <= 1.5 + 1e-9
    assert (size[rows < 455] == 0).all()  # a year for the bear market, 90 days for the fit
    assert size[(rows > 520) & (rows < 700)].mean() > 0.5 and size[(rows > 1160) & (rows < 1300)].mean() < 0.1
