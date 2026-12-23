"""Rules of pradolab/xs/learned/risk.py on data where the right answer is known (TG-65)."""
import importlib.util

import numpy as np
import pytest
from test_classics import context, cut, market

from pradolab.xs import lab
from pradolab.xs.learned import core, risk
from pradolab.xs.strategies import tsmom

boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")


@pytest.fixture(scope="module")
def full():
    p, x = market()
    return p, x, context(p, x)


def test_parkinson_is_the_variance_of_a_random_walk():
    rng = np.random.default_rng(0)
    path = np.cumsum(rng.normal(0, 0.04 / np.sqrt(2000), (3000, 2000)), axis=1)  # 3,000 days of 4% volatility
    x = {"high": np.exp(np.maximum(path.max(axis=1), 0))[:, None], "low": np.exp(np.minimum(path.min(axis=1), 0))[:, None]}
    assert np.sqrt(risk.parkinson(x).mean()) == pytest.approx(0.04, rel=0.04)
    one = {"high": np.array([[np.exp(0.1)]]), "low": np.array([[1.0]])}
    assert risk.parkinson(one)[0, 0] == pytest.approx(0.01 / (4 * np.log(2)))


def test_the_volatility_target_is_the_next_five_candles(full):
    p, _, ctx = full
    var, y = risk.parkinson(ctx["ohlcv"]), risk.next_vol(p, ctx)
    assert y[300, 1] == pytest.approx(0.5 * np.log(var[301:306, 1].mean()))
    assert np.isnan(y[-risk.H_VOL:]).all() and np.isfinite(y[-risk.H_VOL - 1]).any()
    assert risk.log_vol(var, 30)[300, 1] == pytest.approx(0.5 * np.log(var[271:301, 1].mean()))


def test_the_level_of_a_forecast_comes_from_past_days_only():
    lr = np.random.default_rng(0).normal(0, 0.03, (4000, 3))
    v = np.full(lr.shape, 0.01)  # three times too low
    out = risk._annual(v, lr)
    assert out[-1, 0] == pytest.approx(0.03 * np.sqrt(365), rel=0.03)
    lr[-1] = 9.0
    assert np.array_equal(risk._annual(v, lr)[:-1], out[:-1])


def test_har_learns_that_volatility_persists():
    p, x = market()
    rng = np.random.default_rng(5)
    logv = np.zeros(p.close.shape)
    for t in range(1, len(logv)):
        logv[t] = 0.97 * logv[t - 1] + rng.normal(0, 0.15, logv.shape[1])
    half = 0.02 * np.exp(logv) * np.abs(rng.normal(1, 0.2, logv.shape))
    x = {**x, "high": x["close"] * np.exp(half), "low": x["close"] * np.exp(-half)}
    ctx = context(p, x)
    f, y = risk.log_forecast(p, ctx, "har"), risk.next_vol(p, ctx)
    ok = np.isfinite(f) & np.isfinite(y)
    assert ok[365:].any() and not ok[:365].any()
    assert 1 - ((y - f)[ok] ** 2).sum() / ((y - y[ok].mean())[ok] ** 2).sum() > 0.6


def test_the_volatility_of_a_book_counts_what_its_coins_do_together():
    a, b = np.random.default_rng(0).normal(0, 0.03, (2, 400))
    lr, w = np.column_stack([a, a, b]), np.zeros((400, 3))
    w[-1], vol = [0.5, 0.0, 0.0], np.array([[0.8, 0.8, 0.6]] * 400)
    assert risk.book_vol(w, vol, lr)[-1] == pytest.approx(0.4) and risk.book_vol(w, vol, lr)[0] == 0
    w[-1] = [0.5, -0.5, 0.0]  # the same coin twice: hedged
    assert risk.book_vol(w, vol, lr)[-1] == pytest.approx(0, abs=1e-12)
    w[-1] = [0.5, 0.0, 0.5]
    rho = (a[-90:] * b[-90:]).mean() / np.sqrt((a[-90:] ** 2).mean() * (b[-90:] ** 2).mean())
    assert risk.book_vol(w, vol, lr)[-1] == pytest.approx(np.sqrt(0.16 + 0.09 + 2 * rho * 0.4 * 0.3))


def test_the_trend_book_is_scaled_to_the_target_and_not_beyond_the_cap(full):
    p, _, ctx = full
    plain, w = tsmom(p, ctx, 30), risk.trend_vol(p, ctx, "ewma")
    vol = risk.book_vol(plain, risk.forecast(p, ctx, "ewma"), np.log1p(ctx["r"]))
    on = vol > 0
    assert np.allclose(w[on], plain[on] * np.minimum(0.20 / vol[on], 2.0)[:, None])
    assert np.allclose(risk.trend_vol(p, ctx, "ewma", target=99.0)[on], 2 * plain[on])


def test_the_book_between_two_trades_drifts_as_in_the_lab():
    w = np.array([[0.5, -0.5], [np.nan, np.nan], [0.2, 0.0], [1.0, 1.0]])
    r = np.array([[9.0, 9.0], [0.1, 0.2], [0.0, 0.0], [0.5, 0.0]])
    out, trades = risk.drifted(w, r, np.array([False, False, False, True]))
    assert np.allclose(out[1], [0.55 / 0.95, -0.6 / 0.95])  # the pair lost 5% of the equity
    assert np.allclose(out[3], [0.3 / 1.1, 0]) and trades.tolist() == [True, False, True, False]  # no trade in a hole


def test_the_guard_drops_only_the_side_that_is_in_danger(full):
    p, x, _ = full
    ctx = context(p, x)
    w = np.full(p.close.shape, np.nan)
    w[600] = 0.0
    w[600, :4] = [0.25, -0.25, 0.25, -0.25]
    ctx["guard", "trend"] = risk.drifted(w, ctx["r"], p.hole)
    quiet = np.where(p.universe, 0.01, np.nan)
    up, down = quiet.copy(), quiet.copy()
    up[600:603, 1] = 0.5  # coin 1, short, may jump for three days
    down[602, 1] = 0.5  # that it may also fall is no danger to a short
    down[610, 2] = 0.5  # coin 2, long, may fall for a day
    ctx["tail", "up", "xgb", 0.30], ctx["tail", "down", "xgb", 0.30] = up, down
    out, held = risk.guard(p, ctx, "trend", "xgb"), ctx["guard", "trend"][0]
    assert np.flatnonzero(~np.isnan(out).all(axis=1)).tolist() == [600, 603, 610, 611]  # trades when a warning starts or ends
    assert out[600, :4].tolist() == [0.25, 0.0, 0.25, -0.25]
    assert np.allclose(out[603], held[603]) and out[610, 2] == 0 and out[611, 2] == held[611, 2] > 0


def test_the_guard_without_a_model_drops_the_wildest_coin_on_both_sides(full):
    p, _, ctx = full
    out, plain = risk.guard(p, ctx, "trend", "vol"), tsmom(p, ctx, 30)
    vol = np.where(p.universe, core.coin_features(p, ctx)["vol_30"], -1)
    t = 620
    j = int(vol[t].argmax())
    assert out[t, j] == 0 != plain[t, j] and np.array_equal(np.delete(out[t], j), np.delete(plain[t], j))


@boosted
@pytest.mark.parametrize("by", ["logistic", "xgb"])
def test_the_tail_models_have_events_here_and_still_see_no_future(full, by):
    """The shared test's market has next to no 30% weeks, so its models may be constants: 10% makes them real."""
    p, x, ctx = full
    prob = risk.tail(p, ctx, "up", by, 0.10)
    assert np.unique(prob[640][np.isfinite(prob[640])]).size > 5 and 0 <= np.nanmin(prob) and np.nanmax(prob) <= 1
    q, y = cut(p, x, 641)
    q.funding[-1], q.fill[-1] = 9.0, np.nan
    assert np.allclose(risk.tail(q, context(q, y), "up", by, 0.10), prob[:641], rtol=1e-5, equal_nan=True)


@boosted
def test_logistic_finds_the_odds_and_survives_an_event_that_never_happened():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 2)).astype(np.float32)
    y = (rng.random(20000) < 1 / (1 + np.exp(2 - X[:, 0]))).astype(float)
    m = risk.logistic(0.01)(X, y, None)
    assert np.allclose(m(np.array([[0, 0], [2, 0]], np.float32)), [1 / (1 + np.e ** 2), 0.5], atol=0.03)
    assert risk.logistic()(X, np.zeros(20000), None)(X[:3]).tolist() == [0, 0, 0]


@pytest.mark.parametrize("tau", [0.05, 0.5, 0.95])
def test_the_quantile_line_leaves_the_right_share_below_it(tau):
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 3, (20000, 1)).astype(np.float32)
    y = X[:, 0] * rng.standard_normal(20000) * 0.05  # the spread grows with x: quantiles fan out, the mean does not move
    f = risk.quantile_line(tau, 0.001)(X, y, None)
    z = {0.05: -1.645, 0.5: 0.0, 0.95: 1.645}[tau]
    assert np.allclose(f(np.array([[1], [3]], np.float32)), [0.05 * z, 0.15 * z], atol=0.01)
    assert (y < f(X)).mean() == pytest.approx(tau, abs=0.005)


def test_quantile_positions_by_hand(full):
    p, x, _ = full
    ctx = context(p, x)
    for a, v in zip(risk.TAUS, (-0.1, 0.02, 0.3)):
        ctx["quantile", a, "xgb"] = np.full(p.close.shape, np.nan)
        ctx["quantile", a, "xgb"][602, :2] = v, v / 2 if a != 0.5 else -0.03  # ratios 0.02 / 0.4 and -0.03 / 0.2
    w = risk.quantile(p, ctx, "xgb")
    assert np.allclose(w[602, :3], [0.25, -0.75, 0]) and np.isnan(w[603:609]).all() and (w[609] == 0).all()


def test_t_value_counts_overlapping_outcomes_once():
    x = np.random.default_rng(0).normal(0.1, 1, 700)
    assert risk.t_value(x, 7) == pytest.approx(x.mean() / x.std(ddof=1) * 10)


@boosted
def test_the_skill_report_is_complete(full):
    p, _, ctx = full
    s = risk.skill(p, ctx, start=366, move=0.10)
    assert s["vol", "xgb"].keys() == {"r2_mean", "r2_ewma", "t_ewma", "ic", "ic_t"} and abs(s["vol", "ewma"]["r2_ewma"]) < 1e-9
    assert s["up", "vol"]["auc"] > 0 and "log_loss" not in s["up", "vol"] and 0 < s["down", "xgb"]["precision"] < 1
    assert np.allclose(s["quantile", "line"]["below"], [0.05, 0.5, 0.95], atol=0.1)
    assert len(s["vol", "features"]) == 5 and lab.YEAR == 365
