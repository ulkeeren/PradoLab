"""The formulaic alphas (Kakushadze 2016) and their combination (Grinold & Kahn 1999) on numbers checked by hand."""
import numpy as np
import pytest

from pradolab.xs import lab
from pradolab.xs.classics import alphas as al
from test_classics import context, market

NAN = np.nan


def col(*v):
    return np.array(v, dtype=float)[:, None]


@pytest.fixture(scope="module")
def full():
    p, x = market()
    return p, x, context(p, x)


def test_the_operators_on_a_few_days():
    x = col(1, 2, 3, 2)
    assert np.allclose(al.decay_linear(x, 3)[:, 0], [NAN, NAN, 14 / 6, (3 * 2 + 2 * 3 + 2) / 6], equal_nan=True)
    assert np.allclose(al.ts_rank(x, 3)[:, 0], [NAN, NAN, 2.5 / 3, 1 / 3], equal_nan=True)  # 2 ties with 2 in 2, 3, 2
    assert np.allclose(al.change(x, 2)[:, 0], [NAN, NAN, 2, 0], equal_nan=True)
    assert np.allclose(al.covariance(x, 10 * x, 3)[2:, 0], [20 / 3, 20 / 9])
    y = col(5, 4, 3, 4)
    assert np.allclose(al.correlation(x, y, 3)[:, 0], [NAN, NAN, -1, -1], equal_nan=True)
    assert np.isnan(al.correlation(x, col(0.1, 0.1, 0.1, 0.1), 3)).all()  # a constant has no correlation
    mask = np.array([[True, True, True, True, False]])
    assert np.allclose(al.rank(np.array([[7.0, 1, 7, 9, 0]]), mask), [[0.5, 0.125, 0.5, 0.875, NAN]], equal_nan=True)


def test_alpha12_fades_a_move_on_rising_volume_and_follows_it_on_falling_volume():
    x = {"volume": np.array([[10.0, 10, 10], [20, 5, 10]]), "ret": np.array([[0.0, 0, 0], [0.03, 0.03, 0.03]]),
         "vol": np.full((2, 3), 0.6)}
    assert np.allclose(al.alpha12(x)[1], [-0.05, 0.05, 0])


def test_alpha12_is_unit_free_so_a_wild_coin_gets_no_extra_weight():
    # the same move for its volatility: half the dollars in the coin that is twice as wild (it was the same dollars)
    x = {"volume": np.array([[10.0] * 4, [20, 20, 5, 5]]), "vol": np.array([[0.3, 0.6, 0.3, 0.6]] * 2)}
    x["ret"] = 0.1 * x["vol"]
    ok = np.ones((1, 4), bool)
    w = al.book(lab.xs_zscore(al.alpha12(x)[1:], ok), x["vol"][1:], ok)
    assert np.allclose(w, [[-1 / 3, -1 / 6, 1 / 3, 1 / 6]])


def test_alphas_6_and_101_by_hand():
    up, down = np.arange(1.0, 11), np.arange(10.0, 0, -1)
    x = {"open": np.column_stack([up, up]), "volume": np.column_stack([down, up])}
    assert np.allclose(al.alpha6(x)[-1], [1, -1])  # bought when volume dries up on the way up
    y = {"open": col(100), "close": col(103), "high": col(105), "low": col(99)}
    assert np.allclose(al.alpha101(y), 0.5)


def test_alpha35_is_highest_for_a_low_price_on_record_volume():
    n = 40
    ret = np.column_stack([np.linspace(0, -0.05, n), np.linspace(0, 0.05, n)])
    close = np.cumprod(1 + ret, axis=0)
    x = {"volume": np.arange(1.0, n + 1)[:, None] * [1, 1], "close": close, "high": close, "low": close, "ret": ret}
    top, bottom = lambda d: 1 - 0.5 / d, lambda d: 0.5 / d
    assert np.allclose(al.alpha35(x)[-1], [top(32) * top(16) * top(32), top(32) * bottom(16) * bottom(32)])


def test_the_slow_reversals_buy_losers_and_alpha19_prefers_the_past_winner():
    t = np.arange(300)[:, None]
    drift = np.array([[-0.004, -0.002, 0.002, 0.004]])
    close = 100 * np.exp(drift * t)
    x = {"open": np.vstack([close[:1], close[:-1]]), "close": close, "low": close, "ret": al.change(close, 1),
         "volume": 1e6 * (1 + 0.2 * np.sin(t + np.arange(4))), "mask": np.ones(close.shape, bool),
         "sector": list("AABB")}
    s = al.alpha31(x)[-1] - np.sign(al.correlation(al.mean(x["volume"], 20), close, 12))[-1]
    assert np.allclose(s, [1.75, 1.25, 0.75, 0.25])  # both ranks: 0.875, 0.625, 0.375, 0.125 from loser to winner
    a82 = al.alpha82(x)[-30:]
    assert np.isfinite(a82).all() and (a82[:, 3] >= -0.875).all() and (a82[:, 0] >= -0.125).all()  # -min(rank, ...)
    x["close"][-7:] = x["close"][-8] * (1 - 0.01 * np.arange(1, 8))[:, None]  # all fall for a week
    assert np.allclose(al.alpha19(x)[-1], [1.125, 1.375, 1.625, 1.875])  # bought, the year's winner most


def test_the_book_is_grinold_kahns_inverse_volatility_sizing_with_longs_equal_to_shorts():
    # a = score / vol = 2, 0, -1; 1 / vol^2 = 4, 1, 1; c = 1 / 6: 8/6, -1/6, -7/6, then divided by 16/6
    w = al.book(np.array([[1.0, 0, -1, 5]]), np.array([[0.5, 1, 1, 1]]), np.array([[True, True, True, False]]))
    assert np.allclose(w, [[0.5, -0.0625, -0.4375, 0]])
    assert not al.book(np.array([[1.0, NAN]]), np.ones((1, 2)), np.ones((1, 2), bool)).any()  # one coin has no hedge


def test_past_ic_finds_the_sign_of_a_predictor_with_one_day_of_delay():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.03, (200, 30))
    vol = np.full(r.shape, 0.5)
    perfect = np.vstack([r[1:], r[:1]])  # the score of day t is the return to t + 1
    got = al.past_ic(perfect, r, vol)
    assert not got[:al.MIN_IC_DAYS].any() and np.allclose(got[al.MIN_IC_DAYS:], 1)
    assert np.allclose(al.past_ic(-perfect, r, vol)[al.MIN_IC_DAYS:], -1)
    r2 = r.copy()
    r2[150:] *= -1
    assert np.allclose(al.past_ic(perfect, r2, vol)[:150], got[:150])  # row t knows the return that ended at t, no more


def test_past_ic_over_three_days_waits_until_they_are_over():
    r = np.random.default_rng(1).normal(0, 0.03, (120, 30))
    vol = np.full(r.shape, 0.5)
    perfect = np.full(r.shape, NAN)
    perfect[:-3] = r[1:-2] + r[2:-1] + r[3:]
    got = al.past_ic(perfect, r, vol, days=3)
    first = al.MIN_IC_DAYS + 2  # the 60th score is that of row 59, its three days end at row 62
    assert not got[:first].any() and np.allclose(got[first:], 1)
    r[100:] *= -1
    assert np.allclose(al.past_ic(perfect, r, vol, days=3)[:100], got[:100])


def test_persistence_is_the_slope_of_a_score_on_yesterdays():
    s = np.array([[2.0, -2, NAN], [1, -1, 4], [1, -1, 2]])
    # day 1: (2 + 2) / (4 + 4); day 2 adds 1 + 1 + 8 over 1 + 1 + 16
    assert np.allclose(al.persistence(s), [NAN, 0.5, 14 / 26], equal_nan=True)


def test_books_are_dollar_neutral_gross_one_and_skip_hole_days(full):
    p, x, ctx = full
    hole = int(np.flatnonzero(p.hole)[0])
    for _, params, fn in al.GRID:
        w = fn(p, ctx, **params)[300:]
        w = np.delete(w, hole - 300, axis=0)
        assert np.allclose(np.abs(w).sum(axis=1), 1) and np.allclose(w.sum(axis=1), 0), params  # the day after it too
    q = {f: v.copy() for f, v in x.items()}
    for f in q:
        q[f][hole] = 1e9
    assert np.allclose(al.trade(p, context(p, q), "equal"), al.trade(p, ctx, "equal"))  # its candles are not read


def test_table_break_even_leaves_no_profit_and_netting_saves_trades(full):
    p, _, ctx = full
    tab = al.table(p, ctx, start=300)
    k, w = tab["rows"][12], al.trade(p, ctx, 12)
    net = lab.evaluate(p, w, start=300, R=ctx["R"], fee_bps=k["break_even_bps"], slippage_bps=0)["net"]
    assert abs(net.sum()) < 1e-3 < abs(k["break_even_bps"] / 1e4 * k["turnover_per_day"] * len(net))
    n = len(net)
    assert np.isclose(k["ic_sharpe"], k["t"] * np.sqrt(lab.YEAR / n), rtol=0.01)  # mean / sd, over a year of days
    assert np.isclose(0.5 ** (1 / tab["rows"][31]["half_life_days"]), tab["rows"][31]["persistence"])
    assert tab["rows"][31]["persistence"] > 0.5 > abs(k["persistence"])  # a 10-day average lasts, a day's move does not
    apart, netted = tab["separate"], tab["netted"]  # the same profit from fewer dollars traded
    assert netted["turnover_per_day"] < 0.9 * apart["turnover_per_day"]
    profit = [d["turnover_per_day"] * d["break_even_bps"] for d in (apart, netted)]
    assert np.isclose(*profit, rtol=0.05)
