"""The ranking models (TG-65): their labels, their books and their direction. test_learned.py tests the look-ahead."""
import importlib.util

import numpy as np
import pytest
from test_classics import context, market

from pradolab.xs import lab
from pradolab.xs.learned import core, rank

boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")


@pytest.fixture(scope="module")
def planted():
    """A market whose first feature gives the outcome away (with noise): every model must find it, the right way up."""
    p, x = market()
    ctx = context(p, x)
    rng = np.random.default_rng(5)
    r = np.nan_to_num(rank.target(p, ctx))
    X = np.stack([r + rng.normal(0, 0.3, r.shape), rng.uniform(-0.5, 0.5, r.shape)], axis=2).astype(np.float32)
    X[5::7, 2, 1] = np.nan  # a missing feature
    ctx[("matrix", True, False, ())] = X, ["ret_30", "vol_30"]
    return p, ctx


def test_labels_of_a_day():
    r = (np.arange(10) + 0.5) / 10 - 0.5  # ten coins, worst to best
    assert rank.fifth(r).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert np.array_equal(rank.tails(r), [0, 0] + [np.nan] * 6 + [1, 1], equal_nan=True)


def test_target_is_the_rank_of_the_outcome_and_inside_sectors_of_its_residual():
    p, x = market()
    ctx, t = context(p, x), 450
    y, u = core.outcome(p, 5)[t], p.universe[t]
    assert not u[6] and np.isnan(rank.target(p, ctx)[t, 6])
    order = np.flatnonzero(u)[np.argsort(y[u])]
    assert np.allclose(rank.target(p, ctx)[t, order], (np.arange(11) + 0.5) / 11 - 0.5)
    e = lab.neutralize(core.outcome(p, 5), p.universe, p.sector, ctx["beta"])[t]
    assert (np.argsort(rank.target(p, ctx, sector=True)[t, u]) == np.argsort(e[u])).all()
    assert (np.argsort(e[u]) != np.argsort(y[u])).any()


def test_the_buffer_keeps_a_coin_until_it_leaves_the_outer_two_fifths():
    score = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],   # long 8, 9; short 0, 1
                      [0, 2, 1, 3, 4, 5, 9, 6, 7, 8],   # 6 comes in, 8 is third: stays; 2 comes in, 1 stays
                      [0, 9, 1, 3, 2, 8, 7, 4, 5, 6],   # 8 fifth: out, 9 fourth: stays; 1 turns from short to long
                      [0, 9, 1, 3, 2, 8, 7, 4, 5, 6]], float)
    mask = np.ones((4, 10), bool)
    mask[3, 1] = False  # coin 1 leaves the universe
    w = rank.buffered(score, mask)
    held = [(np.flatnonzero(x > 0).tolist(), np.flatnonzero(x < 0).tolist()) for x in w]
    assert held == [([8, 9], [0, 1]), ([6, 8, 9], [0, 1, 2]), ([1, 5, 6, 9], [0, 2]), ([5, 6, 9], [0, 2])]
    assert np.allclose(np.abs(w).sum(axis=1), 1) and np.allclose(w.sum(axis=1), 0)
    assert w[1, 6] == pytest.approx(0.5 / 3)


@boosted
def test_every_model_finds_the_planted_signal_in_the_right_direction(planted):
    p, ctx = planted
    rows = rank.skill(p, ctx, 365)
    assert len(rows) == 17 and all(m["ic"] > 0.25 and m["t"] > 5 for m in rows if m.get("h", 5) == 5), rows
    assert all(m["auc"] > 0.8 and m["logloss"] < 0.6 for m in rows if m["model"] in ("classifier", "logistic"))
    assert all(m["r2"] > 0.05 for m in rows if m["model"] in rank.MEMBERS and m.get("h", 5) == 5 and "sector" not in m)
    t = 400  # one day by hand
    s, r = rank.predict(p, ctx, "boost")[t], rank.target(p, ctx)[t]
    u = np.isfinite(s) & np.isfinite(r)
    pos = lambda v: np.argsort(np.argsort(v))  # noqa: E731
    one = rank.ic(rank.xs_rank(s[None], u[None]), rank.xs_rank(r[None], u[None]))[0]
    assert one == pytest.approx(np.corrcoef(pos(s[u]), pos(r[u]))[0, 1])


@boosted
def test_the_ensemble_is_the_plain_average_and_its_buffer_trades_less(planted):
    p, ctx = planted
    parts = [rank.predict(p, ctx, m) for m in rank.MEMBERS]
    assert np.allclose(rank.predict(p, ctx, "ensemble"), np.mean(parts, axis=0), equal_nan=True)
    plain, calm = (lab.evaluate(p, rank.trade(p, ctx, "ensemble", buffer=b), start=365)["turnover"].sum()
                   for b in (False, True))
    assert calm < plain


@boosted
def test_the_sector_book_holds_nothing_net_in_a_sector_and_no_beta(planted):
    p, ctx = planted
    w = rank.trade(p, ctx, "ridge", sector=True)[400]
    assert np.abs(w).sum() == pytest.approx(1)
    assert all(abs(w[np.array(p.sector) == s].sum()) < 1e-12 for s in "ABC")
    assert abs(np.nansum(w * ctx["beta"][400])) < 1e-12


@boosted
def test_the_monotone_model_bends_a_feature_only_the_way_the_prior_says():
    rng = np.random.default_rng(0)
    names = ["ret_30", "vol_30", "taker_1"]
    X = rng.uniform(-0.5, 0.5, (6000, 3)).astype(np.float32)
    y = np.abs(X[:, 0]) + np.abs(X[:, 1]) + np.abs(X[:, 2])  # goes down and up in each
    model = rank.models(names)["monotone"][1](X, y, np.arange(6000) // 20)
    for i, sign in enumerate((1, -1, 0)):
        q = np.zeros((101, 3), np.float32)
        q[:, i] = np.linspace(-0.5, 0.5, 101)
        step = np.diff(model(q))
        assert (step * sign >= -1e-6).all() if sign else (step.min() < -1e-3 and step.max() > 1e-3)


def test_every_prior_names_a_feature_that_exists():
    p, x = market()
    assert set(rank.PRIOR) <= set(core.coin_features(p, context(p, x)))
    assert len(rank.GRID) == 18
