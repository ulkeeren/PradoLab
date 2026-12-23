"""The anomaly rules on small windows and markets where the right answer is known by hand."""
import numpy as np
import pytest
from test_classics import context, cut, market
from test_classics_factors import N, last, noise, panel

from pradolab.xs.classics import anomalies as a


@pytest.fixture(scope="module")
def full():
    p, x = market()
    return p, x, context(p, x)


@pytest.mark.parametrize("family,params,fn", [pytest.param(*t, id=t[0]) for t in a.GRID])
def test_a_trading_day_does_not_know_what_comes_after_it(full, family, params, fn):
    """`test_classics` cuts between two trading days; here the last row left is one (637 = 91 weeks)."""
    p, x, ctx = full
    w = fn(p, ctx, **params)
    assert np.isfinite(w[637]).all() and not w[637][~p.universe[637]].any()
    q, y = cut(p, x, 638)
    q.funding[-1], q.fill[-1] = 9.0, np.nan
    assert np.allclose(fn(q, context(q, y), **params), w[:638], rtol=1e-9, atol=1e-12, equal_nan=True)


def col(*x):
    return np.array(x, dtype=float)[:, None]


def test_residual_score_is_the_mean_over_the_sd_of_what_the_market_leaves():
    m = np.array([0.01, -0.01, 0.01, -0.01, 0.5])  # the last day is skipped
    own = np.array([0.03, 0.03, 0.01, 0.01, -0.9])  # mean 0.02, sd 0.01, uncorrelated with the market
    r = np.column_stack([2 * m + own, m])
    score = a.residual_score(r, m, skip=1)
    assert score[0] == pytest.approx(2) and np.isnan(score[1])  # the market has no residual on itself


def test_frog_in_pan_prefers_the_winner_that_rose_in_small_steps():
    r = np.column_stack([[0.01] * 4 + [9.0], [-0.02, -0.02, -0.02, 0.5, 9.0], [0.01, 0.0, np.nan, -0.01, 9.0]])
    assert a.down_minus_up(r, skip=1) == pytest.approx([-1, 0.5, 0])
    pret = np.arange(12.0) - 5.5  # thirds of 4, halves of 2
    discrete = np.array([-0.9, 0.9, 0.8, -0.8] + [0] * 4 + [0.5, -0.5, 0.4, -0.4])
    w = a.continuous_book(pret, discrete)  # losers with many DOWN days are the continuous ones
    assert w == pytest.approx([0, -0.25, -0.25, 0, 0, 0, 0, 0, 0, 0.25, 0, 0.25])
    assert not a.continuous_book(pret[:9], discrete[:9]).any()  # too few coins


def test_realized_skew_by_hand():
    r = col(0.01, -0.01, 0.02, np.nan)
    assert a.realized_skew(r) == pytest.approx(3 ** 0.5 * 8e-6 / 6e-4 ** 1.5)
    assert a.realized_skew(-r) == pytest.approx(-a.realized_skew(r))


def test_relative_downside_beta_of_a_coin_that_follows_only_the_falls():
    m = np.array([-0.03, -0.01, 0.01, 0.03])
    r = np.column_stack([m, 2 * np.minimum(m, 0), 0.5 * m])
    plain = (0.03 * 0.06 + 0.01 * 0.02) / 0.002  # sum m r / sum m^2 = 1
    assert a.relative_downside_beta(r, m) == pytest.approx([0, 2 - plain, 0])


def test_coskewness_by_hand():
    m = np.array([-0.02, 0.02, -0.01, 0.01])
    e = np.array([1, 1, -1, -1]) * 0.01  # good on wild days, bad on calm ones; uncorrelated with m
    r = np.column_stack([0.003 + 1.5 * m + e, 0.003 + 1.5 * m - e, m])
    want = (4e-4 - 1e-4) / 2 * 0.01 / (0.01 * 2.5e-4)
    got = a.coskew(r, m)
    assert got[:2] == pytest.approx([want, -want]) and np.isnan(got[2])


def test_salience_by_hand():
    r, m = col(0.10, 0.0, -0.05), np.array([0.0, 0.0, -0.05])
    # the first day stands out by 0.1 / 0.2, the others by 0 and keep their order: weights 1, 0.7, 0.49
    assert a.salience_value(r, m) == pytest.approx((0.10 - 0.49 * 0.05) / 2.19 - 0.05 / 3)
    late = np.vstack([[np.nan], r])  # a day before the listing changes nothing
    assert a.salience_value(late, np.append(0.3, m)) == pytest.approx(a.salience_value(r, m))


def test_volume_premium_needs_both_sides_and_holds_four_weeks():
    p, ctx = panel(noise(141))
    v = np.full((141, N), 100.0)
    v[64:71, 1], v[64:71, 2] = 200, 50  # the week that ends on row 70
    v[92:99, 3] = 200  # row 98: a high volume but no low one
    v[:, 5] = np.linspace(100, 101, 141)  # each week a little above the one before: always the highest
    ctx["ohlcv"] = {"volume": v}
    w = a.volume_premium(p, ctx, hold_weeks=4)
    assert w[70, [1, 2, 5]] == pytest.approx([1 / 16, -1 / 8, 1 / 16])  # a quarter of the book, two coins up
    assert w[91] == pytest.approx(w[70]) and not w[98].any() and np.isnan(w[71]).all()


def test_high52_buys_the_coin_at_its_high():
    r = np.zeros((372, N))
    r[100] = 0.5
    r[200] = -np.linspace(0.05, 0.55, N)  # the further right, the further below the high
    p, ctx = panel(r)
    w = last(a.high52(p, ctx, days=365))
    assert w[:2] == pytest.approx([0.25, 0.25]) and w[-2:] == pytest.approx([-0.25, -0.25])


def test_acceleration_is_the_new_month_minus_the_one_that_dropped_out():
    r = np.zeros((218, N))
    r[200, 1] = r[10, 2] = 0.3  # row 217: S1 rose in the last 30 days, S2 in the 30 that left the half year
    p, ctx = panel(r)
    w = a.acceleration(p, ctx, lookback=182, change=30)[217]
    assert w[1] == pytest.approx(0.25) and w[2] == pytest.approx(-0.25)


def test_a_steady_book_is_scaled_to_the_target_volatility(monkeypatch):
    p, ctx = panel(noise(400))
    base = a.lab.every(np.tile(np.eye(N)[1] - np.eye(N)[2], (400, 1)) / 2, 7)
    monkeypatch.setattr(a, "xsmom", lambda p, ctx, lookback: base)
    w = a.momentum_vol_target(p, ctx, lookback=28, target=0.12)
    past = (ctx["r"][211:393, 1] - ctx["r"][211:393, 2]) / 2  # the 182 days known on trading row 392
    assert w[392, 1] == pytest.approx(0.5 * 0.12 / np.sqrt(365 * (past ** 2).mean()))
    assert not w[7].any() and np.isnan(w[393]).all()


def test_dynamic_scale_cuts_the_book_in_a_panic_and_ignores_the_running_week():
    rng = np.random.default_rng(0)
    panic = np.tile([0, 0, 0, 1.0], 30)
    r = np.where(panic > 0, -0.02, 0.01) + rng.normal(0, 1e-3, 120)
    var = np.full(120, 1e-4)
    s = a.dynamic_scale(r, var, panic, target=0.12)
    assert not s[:26].any() and s[118] > 0 > s[119]
    assert s[119] / s[118] == pytest.approx(-2, abs=0.1)  # means of -2% and +1%, same variance
    shocked = np.append(r[:-1], 5.0)
    assert a.dynamic_scale(shocked, var, panic, target=0.12)[119] == s[119]
    calm = a.dynamic_scale(r, var, np.zeros(120), target=0.12)  # no panic so far: mean / variance alone
    mean, sd = r[:119].mean(), r[:119].std()
    assert calm[119] == pytest.approx(0.12 / (sd * np.sqrt(365 / 7)) * np.sign(mean), rel=1e-6)


def test_trend_forecast_recovers_the_slopes_of_last_year():
    p, _ = panel(noise(400, seed=5))
    lags = (3, 10)
    slope = np.array([0.4, -0.2])
    for t in range(7, 400, 7):  # rewrite each week's last close so that the averages explain the week exactly
        ma = np.stack([p.close[t - 7 - n + 1:t - 6].mean(axis=0) for n in lags], axis=-1) if t >= 17 else None
        if ma is not None:
            p.close[t] = p.close[t - 7] * (1 + (ma / p.close[t - 7][:, None]) @ slope - slope.sum())
    out = a.trend_forecast(p, lags=lags)
    t = 392
    ma = np.stack([p.close[t - n + 1:t + 1].mean(axis=0) for n in lags], axis=-1) / p.close[t][:, None]
    assert out[t] == pytest.approx(ma @ slope) and np.isnan(out[7 * 26]).all()


def test_sector_books():
    p, _ = panel(noise(8))
    p.sector = ["A"] * 4 + ["B"] * 4 + ["C"] * 3
    score = np.tile([5, 1, 1, 1, 0, 0, 0, 0, 3, 3, -6.0], (8, 1))  # means: A 2, B 0, C 0
    score[:, 4:8] = -1
    w = a.sector_book(p, score)[7]
    assert w == pytest.approx([1 / 8] * 4 + [-1 / 8] * 4 + [0] * 3)
    size = np.tile([9, 1, 1, 1, 9, 1, 1, 1, 1, 1, 9.0], (8, 1))  # leaders: 5 in A, -1 in B, -6 in C
    w = a.sector_book(p, score, size)[7]
    assert w == pytest.approx([0] + [1 / 6] * 3 + [0] * 4 + [-1 / 4] * 2 + [0])


def test_factor_momentum_follows_the_winner_and_reverses_the_loser(monkeypatch):
    r = np.zeros((400, N))
    r[:, 1], r[:, 2] = 0.001, -0.001
    p, ctx = panel(r)
    book = lambda p, ctx, j: a.lab.every(np.tile(np.eye(N)[j], (400, 1)), 30)  # noqa: E731
    monkeypatch.setattr(a, "FACTORS", ((book, {"j": 1}), (book, {"j": 2})))
    w = a.factor_momentum(p, ctx, days=365)
    assert w[399 // 7 * 7, 1:3] == pytest.approx([0.5, -0.5]) and not w[7].any()


def test_lagged_beta_separates_yesterday_from_today():
    rng = np.random.default_rng(2)
    m = rng.normal(0, 0.03, 400)
    m[1:] += 0.5 * m[:-1]  # a plain slope on yesterday would pick up today's
    r = np.column_stack([m, m]) * [1.0, 0.8]
    r[1:, 1] += 0.3 * m[:-1]
    assert a.lagged_beta(r, m, 365)[-1] == pytest.approx([0, 0.3], abs=1e-9)


def test_turnover_and_order_flow_signs():
    p, ctx = panel(noise(371))
    v = np.full((371, N), 100.0)
    v[-40:] *= np.linspace(1, 3, N)  # the last month grows with the column
    ctx["ohlcv"] = {"volume": v * p.close, "close": p.close, "taker_buy": v * p.close * np.linspace(0.4, 0.6, N)}
    w = last(a.abnormal_turnover(p, ctx, short=30, long=365))
    assert w[0] == pytest.approx(0.25) and w[-1] == pytest.approx(-0.25)
    w = last(a.order_flow(p, ctx, days=7))
    assert w[0] == pytest.approx(-0.25) and w[-1] == pytest.approx(0.25)
