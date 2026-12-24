"""The pooled 4-hourly model on every combination of inputs and horizons (TG-70): the grid, what each model is shown and
asked, no look-ahead at any horizon, and jobs that leave the shared context alone."""
import importlib.util
from collections import ChainMap

import numpy as np
import pytest
from test_classics import context, market
from test_learned_hourly import CUT, EVERY, FIRST
from test_learned_pooled import worlds  # noqa: F401  (a fixture)

from pradolab.xs.learned import core, pooled
from pradolab.xs.learned.combos import hourly as combos

boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")
STEP = pooled.STEP


@pytest.fixture
def short(monkeypatch):
    monkeypatch.setattr(core, "FIRST", FIRST)
    monkeypatch.setattr(core, "EVERY", EVERY)


@pytest.fixture
def trained(short, monkeypatch):
    """[(X, y, row of each cell)] of every model trained; it learns nothing and says 90%, 10%, 90%, ... up."""
    seen = []

    def fit(X, y, day):
        seen.append((X, y, day))
        return lambda q: np.where(np.arange(len(q)) % 2, 0.1, 0.9)
    monkeypatch.setattr(core, "booster", lambda params: fit)
    return seen


def job(inputs, hours):
    return next(j for j in combos.GRID if (j[0][1]["inputs"], j[0][1]["hours"]) == (inputs, hours))


def test_the_grid_is_every_subset_and_horizon_once():
    params = [q for j in combos.GRID for _, q, _ in j]
    assert len(combos.GRID) == 252 and len({tuple(q.items()) for q in params}) == len(params) == 504
    assert {f for j in combos.GRID for f, *_ in j} == {"combo_hourly"}
    for (_, a, _), (_, b, _) in combos.GRID:  # one model, two books
        assert (a["book"], b["book"]) == ("direction", "rank") and {**a, "book": "rank"} == b
        assert a["inputs"].split("+") == [k for k in combos.BLOCKS if k in a["inputs"]]
    assert len({q["inputs"] for q in params}) == 63 and {q["hours"] for q in params} == {4, 12, 24, 72}


def test_every_input_is_in_exactly_one_block(worlds):  # noqa: F811
    (p, ctx), _ = worlds
    names = pooled.market(p, ctx, ctx["root"])[4]
    blocks = {b: [names[i] for i in combos.columns(b, names)] for b in combos.BLOCKS}
    assert len(names) == 38 and sorted(sum(blocks.values(), [])) == sorted(names)
    assert blocks["risk"] == ["vol", "vol_4", "vol_24", "vol_168", "range_24", "range_168"]
    assert blocks["trend"] == [f"ret_{h}" for h in (4, 12, 24, 72, 168, 720)] + ["place_24", "place_168"] + \
        [f"ma_{h}" for h in (24, 168, 720)]
    assert [len(v) for v in blocks.values()] == [11, 6, 2, 2, 4, 13]


@pytest.mark.parametrize("inputs,hours,names", [
    ("funding+bitcoin", 4, ["funding_24", "funding_168", "btc_4", "btc_24"]),
    ("bitcoin+clock", 72, ["btc_4", "btc_24", "day_sin", "day_cos", "week_sin", "week_cos"])])
def test_a_model_is_shown_its_blocks_and_asked_about_its_horizon(worlds, trained, inputs, hours, names):  # noqa: F811
    (p, ctx), _ = worlds
    P, _, slots, X, every = pooled.market(p, ctx, ctx["root"])
    move = pooled.expected_move(p, ChainMap({}, ctx), ctx["root"], "xgb", hours=hours,
                                columns=combos.columns(inputs, every))
    ahead, refits = hours // STEP, range(FIRST * 24 // STEP, len(P.day), EVERY * 24 // STEP)
    for (x, y, t), refit in zip(trained, refits, strict=True):
        k = np.concatenate([np.arange(n) for n in np.unique(t, return_counts=True)[1]])  # members come first in `slots`
        assert np.array_equal(x, X[True][t, k][:, [every.index(c) for c in names]], equal_nan=True)
        assert np.array_equal(y, P.fill[t + ahead, slots[t, k]] > P.fill[t, slots[t, k]])
        assert t.max() < refit - ahead
    assert t.max() == refit - ahead - 1  # and not less than it may know (before that there is a hole in the data)
    logc, now = np.log(P.close), len(P.day) - 1
    size = np.abs(logc[now - 179:] - logc[now - 179 - ahead: now + 1 - ahead]).mean(axis=0)
    assert np.abs(move[-1])[P.universe[-1]] == pytest.approx(0.8 * size[P.universe[-1]])


@boosted
@pytest.mark.parametrize("inputs,hours", [("trend+funding+positioning", 72), ("risk+bitcoin+clock", 4)])
def test_forecasts_and_weights_do_not_change_when_the_future_is_cut_off(worlds, short, inputs, hours):  # noqa: F811
    (p, ctx), (q, known) = ((p, ChainMap({}, ctx)) for p, ctx in worlds)
    for _, params, fn in job(inputs, hours):
        (_, a), (_, b) = (combos.trade(p, c, c["root"], **params) for p, c in ((p, ctx), (q, known)))
        assert np.allclose(a[:len(b)], b, rtol=1e-6, atol=1e-9) and np.abs(b).sum(axis=1).max() > 0
        full, cut = fn(p, ctx, **params), fn(q, known, **params)
        assert np.allclose(full["net"][:len(cut["net"]) - 1], cut["net"][:-1], rtol=1e-9, atol=1e-12)
    (key, (b, _)), = ((k, v) for k, v in known.maps[0].items() if k[0] == "hourly")
    a = ctx[key][0]
    assert len(b) - 1 == (CUT - 1) * 24 // STEP and np.isfinite(b[-1]).sum() == 12 and np.nanstd(b) > 0  # a refit row
    assert np.allclose(a[:len(b)], b, rtol=1e-6, atol=1e-9, equal_nan=True)


@boosted
def test_all_blocks_a_day_ahead_are_the_pooled_trials(worlds, short):  # noqa: F811
    (p, ctx), _ = worlds
    old = {(f, q["positioning"]): fn(p, ChainMap({}, ctx), **q)["net"]
           for f, q, fn in pooled.GRID if q["model"] == "xgb"}
    for x, inputs in ((True, "+".join(combos.BLOCKS)), (False, "trend+risk+funding+bitcoin+clock")):
        for _, q, fn in job(inputs, 24):
            assert np.array_equal(fn(p, ChainMap({}, ctx), **q)["net"], old[f"pooled_{q['book']}", x])


def test_a_job_trains_once_and_leaves_the_shared_context_alone(worlds, trained):  # noqa: F811
    (p, x), _ = worlds
    shared = {k: x[k] for k in ("root", "start", "cost")}
    combos.prepare(p, shared)
    P, sigma, slots, X, names = shared["pooled", "market"]
    arrays = [sigma, slots, *X.values(), *(v for v in vars(P).values() if isinstance(v, np.ndarray))]
    keys, before = list(shared), [a.copy() for a in arrays]
    own = ChainMap({}, shared)
    books = [fn(p, own, **q) for _, q, fn in job("trend+positioning", 12)]
    assert list(shared) == keys and all(np.array_equal(a, b, equal_nan=True) for a, b in zip(arrays, before))
    assert len(own.maps[0]) == 1 and len(trained) == -(-(len(P.day) - FIRST * 6) // (EVERY * 6))
    for _, q, fn in (job("trend", 12)[0], job("trend+positioning", 4)[0]):  # another model, even in one context
        fn(p, own, **q)
    assert len(own.maps[0]) == 3
    assert all(r["gross"].max() > 0 for r in books) and not np.array_equal(books[0]["net"], books[1]["net"])


def test_a_market_without_minutes_stays_flat():
    p, x = market()
    ctx = {**context(p, x), "start": 400, "cost": {}}
    combos.prepare(p, ctx)
    assert not any(fn(p, ctx, **q)["net"].any() for _, q, fn in combos.GRID[0])
