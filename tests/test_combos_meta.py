"""Meta-labels for all 24 rules (TG-70): the bets and their columns against numbers worked out by hand, no look-ahead.
A small table takes the place of the one of daily.py: two features of each coin per block."""
import importlib.util
import pickle
from collections import ChainMap
from functools import partial

import numpy as np
import pytest
from test_classics import context, cut, market
from test_learned_context import world

from pradolab.xs.classics.trend import turtle
from pradolab.xs.learned import core, meta, stack
from pradolab.xs.learned.combos import daily
from pradolab.xs.learned.combos import meta as cm
from pradolab.xs.learned.context import slots

boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")
K = 641  # rows 0 to 640 are the past


def natural(p, ctx):
    f = list(core.coin_features(p, ctx).values())[:2 * len(daily.BLOCKS)]
    X = np.stack([np.take_along_axis(v, slots(p)[0], axis=1) for v in f], axis=2)
    return X, {name: [2 * i, 2 * i + 1] for i, name in enumerate(daily.BLOCKS)}


def prepared(p, x):
    ctx = context(p, x)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(daily, "natural", natural)
        cm.prepare(p, ctx)
    return p, ctx


@pytest.fixture(scope="module")
def full():
    return prepared(*market())


def ended():
    """The panel as it was at day[K - 1]: that row's funding and fill come after its decision."""
    q, y = cut(*market(), K)
    q.funding[-1], q.fill[-1] = 9.0, np.nan
    return prepared(q, y)


def changed():
    """The same past, another future."""
    (p, x), rng = market(), np.random.default_rng(8)
    noise = np.exp(rng.normal(0, 0.2, p.close.shape))
    for a in (p.close, *x.values()):
        a[K:] *= noise[K:]
    p.fill[K - 1:] *= noise[K - 1:]
    p.funding[K - 1:] = rng.normal(0, 0.01, p.funding[K - 1:].shape)
    p.universe[K:, [2, 5]] = False
    return prepared(p, x)


@pytest.fixture(scope="module")
def others():
    return ended(), changed()


def test_the_grid_is_one_job_per_rule_and_inputs_with_both_uses():
    trials = [t for job in cm.GRID for t in job]
    assert len(cm.GRID) == 240 and len({tuple(params.values()) for _, params, _ in trials}) == len(trials) == 480
    assert {family for family, _, _ in trials} == {"combo_meta"}
    for a, b in cm.GRID:
        assert a[1] | {"use": "veto"} == b[1] and a[1]["use"] == "size"


def test_every_day_a_rule_holds_a_coin_is_one_bet(full):
    p, ctx = full
    votes = stack.votes(p, ctx)
    for i, rule in enumerate(stack.RULES):
        b, want = ctx["combo_meta", rule], np.where(p.hole[:, None], 0, votes[:, :, i])
        assert np.array_equal(np.where(p.hole[:, None], 0, cm.wide(p, b["side"])), want), rule  # the first trial
        assert np.array_equal(cm.wide(p, b["on"]), want != 0), rule
        assert b["on"].sum() == (want != 0).sum() > 100, "an empty slot is no bet"


def test_the_label_of_a_bet_by_hand(full):
    p, ctx = full
    b, side = ctx["combo_meta", "turtle"], np.sign(meta.held(p, ctx, turtle(p, ctx, 20, 10)))
    y, vol, seen = cm.wide(p, b["y"], np.nan), meta.ewma_vol(ctx["r"]) * np.sqrt(7 / 365), set()
    for t, j in zip(*np.nonzero(side[300:480])):
        t, end = t + 300, t + 300
        while end < t + 7 and side[end, j] == side[t, j]:
            end += 1
        gain = p.fill[end, j] / p.fill[t, j] - 1 - p.funding[t:end, j].sum()
        assert y[t, j] == pytest.approx((side[t, j] * gain - 0.0014) / vol[t, j])
        seen.add((side[t, j], end - t))
    assert {(1, 7), (-1, 7), (1, 2), (-1, 2)} <= seen


def test_the_columns_are_x_and_x_seen_from_the_side_of_the_bet(full):
    p, ctx = full
    (x, _), b = ctx["combo_meta", "inputs"], ctx["combo_meta", "supertrend"]
    X, side = cm.features(ctx, "supertrend", "risk"), b["side"]
    assert X.shape == (*side.shape, 6) and X.dtype == np.float32
    for s in (1, -1):
        t, k = (v[-1] for v in np.nonzero(b["on"] & (side == s) & (b["age"] == 3)))
        a, c = x[t, k, 2:4]
        assert X[t, k].tolist() == [a, c, s * a, s * c, s, 3] and a != 0
    assert cm.features(ctx, "supertrend", "all").shape[2] == 2 * x.shape[2] + 2


def test_the_table_of_daily_fits():
    p, x = market()
    p.symbols[1] = "ETHUSDT"
    ctx = context(p, x) | world(len(p.day))
    cm.prepare(p, ctx)
    count = {name: cm.features(ctx, "carry", name).shape[2] for name in (*daily.BLOCKS, "all")}
    assert count.pop("positioning") == 2  # no files here: the side and the age alone
    assert count.pop("all") - 2 == sum(n - 2 for n in count.values()) == 2 * daily.natural(p, ctx)[0].shape[2]
    assert min(count.values()) > 2


@pytest.mark.parametrize("use", ["size", "veto"])
def test_a_position_is_a_share_of_the_rules_own(full, use):
    p, ctx = full
    rng = np.random.default_rng(1)
    for rule in stack.RULES:
        b = ctx["combo_meta", rule]
        mine = ChainMap({("combo_meta", rule, "price"): np.where(b["on"], rng.random(b["on"].shape), np.nan)}, ctx)
        w, own = cm.book(p, mine, rule, "price", use), cm.wide(p, b["book"])
        assert np.isnan(w[p.hole]).all() and np.isfinite(w[~p.hole]).all()
        w, own = w[~p.hole], own[~p.hole]
        assert (w * own >= 0).all() and (np.abs(w) <= np.abs(own)).all(), rule
        assert 0 < np.abs(w).sum() < 0.9 * np.abs(own).sum()


def test_a_job_trains_once_and_leaves_what_it_shares_alone(full, monkeypatch):
    p, ctx = full
    before, fits = pickle.dumps((p, ctx)), []
    monkeypatch.setattr(meta, "boosted", lambda *a: fits.append(1) or meta.base_rate(*a))
    job, = (job for job in cm.GRID if job[0][1] == {"rule": "supertrend", "inputs": "all", "use": "size"})
    mine = ChainMap({}, ctx)
    for _, params, fn in job:
        fn(p, mine, **params)
    assert len(fits) == len(range(core.FIRST, len(p.day), core.EVERY))
    assert pickle.dumps((p, ctx)) == before and list(mine.maps[0]) == [("combo_meta", "supertrend", "all")]


@boosted
@pytest.mark.parametrize("i", range(24))
def test_no_job_knows_the_future(full, others, i, monkeypatch):
    """Each rule with one of the ten inputs. The market is small: models may use few bets and small leaves."""
    monkeypatch.setattr(core, "walk_forward", partial(core.walk_forward, min_rows=50))
    monkeypatch.setitem(core.XGB, "min_child_weight", 2)
    p, ctx = full
    job, mine = cm.GRID[10 * i + i % 10], ChainMap({}, ctx)
    books = [fn(p, mine, **params) for _, params, fn in job]
    assert np.nansum(np.abs(books[0])) > 0, "never trades"
    for q, later in others:
        later = ChainMap({}, later)
        for w, (_, params, fn) in zip(books, job):
            assert np.allclose(fn(q, later, **params)[:K], w[:K], rtol=1e-6, atol=1e-9, equal_nan=True), params
