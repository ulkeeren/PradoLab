"""Rules of pradolab/xs/learned/regime.py on data where the right answer is known (TG-65)."""
import importlib.util

import numpy as np
import pytest
from test_classics import context, market

from pradolab.xs.learned import regime

boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")


@pytest.fixture(scope="module")
def full():
    p, x = market()
    return p, x, context(p, x)


def test_what_a_book_earned_and_what_is_complete_by_the_decision(full):
    p, _, ctx = full
    w, c = regime.books(p, ctx)["trend"]
    net = np.diff(c)  # net[t]: from fill t to fill t + 1
    r = p.fill[401] / p.fill[400] - 1
    traded = np.abs(w[400] - w[399] * p.fill[400] / p.fill[399] / (1 + net[399])).sum()
    assert net[400] == pytest.approx(w[400] @ r - w[400] @ p.funding[400] - traded * 7e-4)
    assert regime.earns(w, c)[400] == (net[400:410].sum() > 0) and np.isnan(regime.earns(w, c)[-10:]).all()
    assert np.isfinite(regime.earns(w, c)[-11])
    # at day[500] the row 498 ended at fill 499, 23 hours ago; row 499 ends an hour later
    assert regime.trailing(c)[500] == pytest.approx(net[439:499].sum())
    late = np.concatenate([[0], np.cumsum(np.where(np.arange(len(net)) >= 499, 9.0, net))])
    assert regime.trailing(late)[500] == regime.trailing(c)[500] and regime.trailing(late)[501] > 5


def test_the_money_follows_the_forecast_over_ten_days(full):
    p, x, _ = full
    ctx = context(p, x)
    n = len(p.day)
    trend, rev = np.full(n, 0.4), np.full(n, 0.3)
    trend[600:620], rev[605:640] = 0.6, 0.7  # trend first, then reversal, whose probability is higher, then cash
    ctx["regime", "trend", "xgb"], ctx["regime", "reversal", "xgb"] = trend, rev
    w, share = regime.switch(p, ctx, "xgb"), ctx["regime_share", "xgb"]
    assert np.allclose(share[[599, 600, 604, 609, 614, 639, 644, 649]],
                       [[0, 0], [0.1, 0], [0.5, 0], [0.5, 0.5], [0, 1], [0, 1], [0, 0.5], [0, 0]])
    held = regime.books(p, ctx)
    assert np.allclose(w[609], 0.5 * held["trend"][0][609] + 0.5 * held["reversal"][0][609])
    assert (w[599] == 0).all() and (w[649] == 0).all()


@boosted
@pytest.mark.parametrize("by", ["xgb", "logistic"])
def test_a_regime_the_market_shows_is_found(full, by):
    p, x, _ = full
    ctx = context(p, x)
    calm = np.arange(len(p.day)) // 40 % 2 == 0  # 40 days on, 40 off
    f = regime.core.market_features(p, ctx)
    ctx["coin_features"]["ret_30"][:, 0] = calm + np.random.default_rng(0).normal(0, 0.1, len(calm))  # Bitcoin shows it
    assert np.array_equal(regime.core.market_features(p, ctx)["btc_ret_30"], ctx["coin_features"]["ret_30"][:, 0]) and f
    w = regime.books(p, ctx)["trend"][0]
    ctx["regime_books"]["trend"] = w, np.concatenate([[0], np.cumsum(np.where(calm[:-1], 0.01, -0.01))])
    q = regime.probability(p, ctx, "trend", by)
    y = regime.earns(*ctx["regime_books"]["trend"])
    ok = np.isfinite(q) & np.isfinite(y)
    assert ok.sum() > 300 and not np.isfinite(q[:365]).any()
    assert ((q > 0.5) == (y > 0.5))[ok].mean() > 0.7


@boosted
def test_the_skill_report_is_complete(full):
    p, _, ctx = full
    s = regime.skill(p, ctx, start=366)
    assert s["independent"] == 33 and set(s["share", "xgb"]) == set(regime.BOOKS)
    assert all(0 <= s[b, by]["auc"] <= 1 for b in regime.BOOKS for by in ("xgb", "logistic", "trailing"))
