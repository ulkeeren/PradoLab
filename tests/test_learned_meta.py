"""Meta-labels on the daily panel (TG-65): the bets, their features and their sizes, against hand-made numbers."""
import importlib.util

import numpy as np
import pytest
from test_classics import context, market

from pradolab.ml.meta import bet_size
from pradolab.xs.learned import core, meta

boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")


@pytest.fixture
def lab_(monkeypatch):
    """The random market with one coin traded by hand: long on rows 100-104, short on 105-139, out after that."""
    p, x = market()
    w = np.zeros(p.close.shape)
    w[100:105, 1], w[105:140, 1] = 0.5, -0.5
    monkeypatch.setitem(meta.PRIMARY, "hand", (lambda p, ctx: w, 7))
    return p, context(p, x)


def test_held_drifts_a_book_without_orders_and_closes_what_leaves_the_universe():
    p, x = market()
    ctx, w = context(p, x), np.full(p.close.shape, np.nan)
    w[498] = 0.0
    w[498, :2] = 0.5, -0.5
    p.universe[502:, 1] = False
    h, r = meta.held(p, ctx, w), ctx["r"][499, :2]
    want = np.array([0.5, -0.5]) * (1 + r) / (1 + 0.5 * r[0] - 0.5 * r[1])
    assert (h[:498] == 0).all() and h[498, :2].tolist() == [0.5, -0.5] and np.allclose(h[499, :2], want)
    assert p.hole[500] and h[500, 1] < 0 and h[501, 1] < 0 and h[502, 1] == 0 and h[600, 0] > 0


def test_a_bet_ends_with_the_rule_or_after_h_days_and_its_label_is_the_profit_after_costs(lab_):
    p, ctx = lab_
    b, vol = meta.bets(p, ctx, "hand"), meta.ewma_vol(ctx["r"]) * np.sqrt(7 / 365)
    assert b["on"].sum() == 40 and b["age"][[100, 104, 105, 139], 1].tolist() == [0, 4, 0, 34]
    assert b["rows"][[100, 102, 104, 105, 132, 133, 139], 1].tolist() == [5, 3, 1, 7, 7, 7, 1]
    long = p.fill[105, 1] / p.fill[102, 1] - 1 - p.funding[102:105, 1].sum() - 0.0014  # out where the rule turned
    short = -(p.fill[127, 1] / p.fill[120, 1] - 1) + p.funding[120:127, 1].sum() - 0.0014  # out after a week
    assert b["y"][102, 1] == pytest.approx(long / vol[102, 1]) and b["y"][120, 1] == pytest.approx(short / vol[120, 1])


def test_features_are_seen_from_the_side_of_the_bet(lab_):
    p, ctx = lab_
    raw, names = core.matrix(p, ctx, ranks=False, market=True)
    X, signed = meta.features(p, ctx, meta.bets(p, ctx, "hand"))
    f = lambda a, t, k: a[t, 1, signed.index(k)]  # noqa: E731
    assert signed == [*names, "side", "held_for"]
    for k, s in (("ret_7", -1), ("btc_ret_30", -1), ("funding_7", -1), ("vol_30", 1), ("btc_vol_30", 1)):
        assert f(X, 101, k) == f(raw, 101, k) and f(X, 120, k) == s * f(raw, 120, k)
    assert f(X, 120, "from_high_90") == -f(raw, 120, "from_low_90") <= 0  # a short's room to run is the way down
    assert f(X, 120, "max_30") == -f(raw, 120, "min_30") and f(X, 101, "max_30") == f(raw, 101, "max_30")
    assert f(X, 120, "breadth") == pytest.approx(0.5 - f(raw, 120, "breadth"))
    assert f(X, 120, "side") == -1 and f(X, 120, "held_for") == 15


def test_the_position_is_the_rules_times_the_average_size_of_the_open_bets(lab_):
    p, ctx = lab_
    q = np.full(p.close.shape, np.nan)
    q[100:103, 1], q[103:140, 1] = [0.9, 0.4, 0.6], 0.8
    ctx["chance", "hand", "boosted"] = q
    book = meta.bets(p, ctx, "hand")["book"]
    share = lambda use: (meta.meta(p, ctx, "hand", "xgb", use) / np.where(book != 0, book, 1))[:, 1]  # noqa: E731
    veto, size = share("veto"), share("size")
    assert np.allclose(veto[99:107], [0, 1, 1 / 2, 2 / 3, 3 / 4, 4 / 5, 1, 1])  # row 105 turned: the old bets are gone
    assert size[101] == pytest.approx(bet_size(0.9) / 2)  # p = 0.4 is a bet of size 0, not one on the other side
    assert size[102] == pytest.approx((bet_size(0.9) + bet_size(0.6)) / 3) and size[139] == pytest.approx(bet_size(0.8))
    assert np.isnan(meta.meta(p, ctx, "hand", "xgb", "veto")[500]).all()  # a data hole: no trade


def wins_seldom_but_big(n=4000):
    """Feature 0 says how often a bet of +3 against -1 wins: 40% of the time (it earns 0.6), or 10% (it loses 0.6)."""
    rng = np.random.default_rng(0)
    X = np.column_stack([np.arange(n) % 2, rng.normal(size=n)]).astype(np.float32)
    return X, np.where(rng.random(n) < np.where(X[:, 0] == 1, 0.4, 0.1), 3.0, -1.0)


def test_the_chance_is_a_share_of_the_money_not_of_the_bets():
    X, y = wins_seldom_but_big()
    k = X[:, 0] == 1
    assert meta.base_rate(X[k], y[k], None)(X[:2]) == pytest.approx([1.2 / 1.8] * 2, abs=0.03)


@boosted
@pytest.mark.parametrize("model", [meta.boosted, meta.logistic])
def test_both_models_take_a_bet_that_usually_loses_if_it_pays(model):
    X, y = wins_seldom_but_big()
    noise, says = np.random.default_rng(1).normal(size=500), model(X, y, None)
    # the mean over the noise: at one point of it the trees are .05 off, and by how much depends on the seed and the number of threads
    good, bad = (says(np.column_stack([np.full(500, k), noise]).astype(np.float32)).mean() for k in (1, 0))
    assert good == pytest.approx(1.2 / 1.8, abs=0.06) and bad == pytest.approx(0.3 / 1.2, abs=0.06)


@boosted
def test_the_table_compares_at_the_same_gross():
    p, x = market()
    ctx = context(p, x)
    for m in meta.table(p, ctx, 366):
        assert m["same_gross"]["gross"] == pytest.approx(m["meta"]["gross"], rel=0.001)
        assert m["meta"]["gross"] < m["rule"]["gross"]
        assert 0.3 < m["auc"] < 0.7 and 0.6 < m["log_loss"] < 0.9 and m["bets"] > 500  # the market is random
