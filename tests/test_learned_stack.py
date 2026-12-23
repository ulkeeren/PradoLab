"""Stacking the existing rules (TG-65): the votes and the books made of them, against numbers worked out by hand."""
import importlib.util

import numpy as np
import pytest
from test_classics import context, market

from pradolab.xs.learned import core, stack
from pradolab.xs.strategies import ewma_vol, xsmom

boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")


@pytest.fixture
def lab_():
    p, x = market()
    return p, context(p, x)


def test_votes_are_the_signs_of_the_rules_and_last_until_the_next_rebalance(lab_):
    p, ctx = lab_
    v = stack.votes(p, ctx)
    assert 15 <= len(set(stack.RULES)) == len(stack.RULES) <= 25 and v.shape == (*p.close.shape, len(stack.RULES))
    assert set(np.unique(v)) == {-1, 0, 1} and (np.abs(v).sum(axis=(0, 1)) > 0).all(), "a rule that never votes"
    weekly, book = v[:, :, stack.RULES.index("xsmom")], xsmom(p, ctx, 7)
    assert np.isnan(book[302]).all() and np.array_equal(weekly[301], np.sign(book[301]))
    assert (weekly[301:308] == weekly[301]).all()


def test_the_cross_book_is_neutral_and_gives_equal_votes_equal_weights(lab_):
    p, ctx = lab_
    p.universe[:, 4:] = False
    v = np.zeros((*p.close.shape, 2))
    v[:, :4] = [[1, 1], [1, 0], [0, 1], [-1, 0]]
    ctx["votes"] = v
    w = stack.stack(p, ctx, "average", "cross")
    assert np.allclose(w[300, :5], [0.375, 0, 0, -0.375, 0] / np.array(0.75))  # ranks 0.875, 0.5, 0.5, 0.125
    assert np.isnan(w[500]).all() and np.allclose(w[501], w[300])  # a data hole leaves no mark


def test_the_direction_book_turns_over_a_week(lab_):
    p, ctx = lab_
    v = np.zeros((*p.close.shape, 1))
    v[:300, 1], v[300:, 1] = 1, -1
    ctx["votes"] = v
    w, vol, n = stack.stack(p, ctx, "average", "direction"), ewma_vol(ctx["r"]), p.universe.sum(axis=1)
    whole = 0.4 / vol[:, 1] / np.maximum(n, 1)
    assert w[299, 1] == pytest.approx(whole[293:300].mean())
    assert w[302, 1] == pytest.approx((whole[296:300].sum() - whole[300:303].sum()) / 7)
    assert w[306, 1] == pytest.approx(-whole[300:307].mean()) and (w[299, 2:] == 0).all()


def test_targets_are_a_rank_and_a_capped_return_in_units_of_volatility(lab_):
    p, ctx = lab_
    rank, move = stack.target(p, ctx, "cross"), stack.target(p, ctx, "direction")
    y = core.outcome(p, 7)
    j = np.nanargmax(np.where(p.universe[300], y[300], np.nan))
    n = p.universe[300].sum()
    assert rank[300, j] == pytest.approx(0.5 - 0.5 / n) and np.isnan(rank[-7:]).all() and np.isnan(move[-7:]).all()
    assert np.nanmax(np.abs(move)) == 3
    assert move[300, 1] == pytest.approx(np.clip(y[300, 1] / (ewma_vol(ctx["r"])[300, 1] * np.sqrt(7 / 365)), -3, 3))


@boosted
def test_the_table_of_a_random_market_shows_no_skill(lab_):
    p, ctx = lab_
    rows = stack.table(p, ctx, 366)
    assert len(rows) == 6 and all(abs(m["ic"]) < 0.15 and abs(m["t"]) < 4 for m in rows)
    assert all(m["r2"] < 0.05 for m in rows if m["model"] != "average")
