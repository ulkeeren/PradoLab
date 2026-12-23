"""Checks every learned strategy must pass, and the walk-forward training behind them (TG-65). New modules are picked up by
themselves; the ones that need xgboost are skipped where it is not installed."""
import importlib.util

import numpy as np
import pytest
from test_classics import context, cut, market

from pradolab.xs import learned
from pradolab.xs.learned import core

boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")


@pytest.fixture(scope="module")
def full():
    p, x = market()
    return p, x, context(p, x)


@boosted
@pytest.mark.parametrize("family,params,fn", [pytest.param(*t, id=f"{t[0]}-{i}") for i, t in enumerate(learned.grid())])
def test_a_learned_strategy_uses_only_the_past_and_returns_a_tradable_book(full, family, params, fn):
    p, x, ctx = full
    w = fn(p, ctx, **params)
    w = w if not isinstance(w, dict) else pytest.skip("returns its own daily results: its module tests the look-ahead")
    assert w.shape == p.close.shape and not np.isinf(w).any()
    book = np.nan_to_num(w[~np.isnan(w).all(axis=1)])
    assert 0 < np.abs(book).sum(axis=1).max() <= 5, "never trades, or more than 5x gross"
    for k in (640, 641):
        q, y = cut(p, x, k)
        q.funding[-1], q.fill[-1] = 9.0, np.nan  # row t's funding and fill happen after the decision at day[t]
        assert np.allclose(fn(q, context(q, y), **params), w[:k], rtol=1e-6, atol=1e-9, equal_nan=True), k


def test_the_grid_has_no_duplicates():
    names = [(f, tuple(sorted((k, str(v)) for k, v in p.items()))) for f, p, _ in learned.grid()]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("ranks", [True, False])
def test_no_feature_knows_the_future(full, ranks):
    p, x, ctx = full
    X, names = core.matrix(p, ctx, ranks=ranks, market=True)
    assert X.shape == (*p.close.shape, len(names)) and len(set(names)) == len(names)
    assert all(np.isfinite(X[600, :, i]).any() for i in range(len(names))), "a feature that is never there"
    q, y = cut(p, x, 640)
    q.funding[-1], q.fill[-1] = 9.0, np.nan
    assert np.allclose(core.matrix(q, context(q, y), ranks=ranks, market=True)[0], X[:640], rtol=1e-4, atol=1e-5, equal_nan=True)


@pytest.mark.parametrize("h", [1, 5])
def test_a_model_never_sees_an_outcome_that_is_not_complete(h):
    """The target is its own row number: the largest one a model was trained on is the last it may know."""
    t, n = 40, 3
    y, X = np.repeat(np.arange(t, dtype=float)[:, None], n, axis=1), np.zeros((t, n, 1))
    y[-h:] = np.nan
    seen = core.walk_forward(X, y, np.ones((t, n), bool), h, lambda X, y, day: lambda q: np.full(len(q), y.max()),
                             first=20, every=7, min_rows=1)
    assert np.isnan(seen[:20]).all()
    for row in range(20, t):
        refit = 20 + (row - 20) // 7 * 7
        assert (seen[row] == refit - h - 1).all()  # fill s + h happens an hour after day[s + h]: s + h = refit is too late


def test_walk_forward_window_and_training_mask():
    t = 30
    y, mask = np.arange(t, dtype=float)[:, None], np.ones((t, 1), bool)
    lows = core.walk_forward(np.zeros((t, 1, 1)), y, mask, 1, lambda X, y, day: lambda q: np.full(len(q), y.min()),
                             first=20, every=5, window=10, min_rows=1, y_mask=y % 2 == 0)
    assert lows[20, 0] == 10 and lows[29, 0] == 14  # rows 9 to 18 and 14 to 23, the even ones


def test_outcome_is_the_fill_to_fill_return_after_funding(full):
    p, _, _ = full
    y = core.outcome(p, 3)
    assert y[300, 1] == pytest.approx(p.fill[303, 1] / p.fill[300, 1] - 1 - p.funding[300:303, 1].sum())
    assert np.isnan(y[-3:]).all() and np.isfinite(y[-4]).any()


def test_extreme_is_the_best_of_the_window():
    x = np.random.default_rng(1).normal(size=(50, 2))
    for d in (1, 3, 7, 30):
        assert np.allclose(core.extreme(x, d)[40], x[41 - d:41].max(axis=0))
        assert np.allclose(core.extreme(x, d, np.fmin)[40], x[41 - d:41].min(axis=0))


def test_ridge_finds_a_linear_rule_and_ignores_a_missing_value():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 3)).astype(np.float32)
    y = 2 * X[:, 0] - X[:, 1] + 1
    model = core.ridge(0.01)(X, y, None)
    assert np.allclose(model(np.array([[1, 0, 0], [0, 1, 9], [np.nan, 0, 0]], np.float32)), [3, 0, 1], atol=0.05)


@boosted
def test_the_booster_learns_an_interaction_a_line_cannot_and_repeats_itself():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6000, 4)).astype(np.float32)
    y, day = np.sign(X[:, 0] * X[:, 1]), np.arange(6000) // 20
    fit = core.booster()
    a, b = (fit(X[:5000], y[:5000], day[:5000])(X[5000:]) for _ in range(2))
    assert np.corrcoef(a, y[5000:])[0, 1] > 0.8 and np.array_equal(a, b)
    assert abs(np.corrcoef(core.ridge()(X[:5000], y[:5000], day[:5000])(X[5000:]), y[5000:])[0, 1]) < 0.1
    order = core.booster({"objective": "rank:pairwise"}, by_day=True)(X[:5000], y[:5000] > 0, day[:5000])(X[5000:])
    assert np.corrcoef(order, y[5000:])[0, 1] > 0.6
