"""One model for all markets or one for each (combos/world.py, TG-81)."""
import importlib.util
import json

import numpy as np
import pytest
from test_turning import DAY, upto
from test_turning import world as made

from pradolab.xs import turns
from pradolab.xs.learned import core
from pradolab.xs.learned.combos import world

boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")


@pytest.fixture(scope="module")
def m():
    return made()


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(core, "ROUNDS", 20)
    monkeypatch.setattr(core, "XGB", {**core.XGB, "min_child_weight": 20})
    monkeypatch.setattr(world, "LEAST", {"kind": 200, "market": 150})


def test_the_grids_are_fixed():
    names = [world.name_of(q) for q in world.GRID + world.CONTROLS]
    assert len(names) == len(set(names)) and len(world.GRID) == 5 * 3 * 5 * 2 == 150 and len(world.CONTROLS) == 60
    assert all("seed" in q for q in world.CONTROLS) and not any("seed" in q for q in world.GRID)


def test_the_outcome_begins_at_the_close_that_is_traded(m):
    y, limit = world.outcome(m, 5)
    rows, c = turns.closes_of(m, 0)  # weekdays only
    k = 700
    assert y[rows[k], 0] == float(c[k + 1 + 6] > c[k + 1 + 1])  # c starts one close before rows
    assert limit == 20 and rows[k + 6] - rows[k] <= limit
    assert np.isnan(y[rows[-6:], 0]).all() and np.isfinite(y[rows[-7], 0]) and np.isnan(y[~np.isfinite(m.r)]).all()


def test_the_calendar():
    day = (np.array(["2024-01-31", "2024-02-01", "2024-07-15"], dtype="datetime64[D]").astype(int) + 1) * DAY
    x = world.calendar(day)
    assert x[:, 2].tolist() == [1, 0, 14] and x[:, 3].tolist() == [2, 3, 0]  # Wednesday, Thursday, Monday
    assert x[2, 1] < -0.9


@boosted
@pytest.mark.parametrize("inputs,days,scope,model", [("own", 5, "all", "xgb"), ("all", 21, "kind", "line"),
                                                     ("own+curve", 21, "market", "xgb"), ("own+others", 5, "all+market", "line"),
                                                     ("own+calendar", 63, "all+kind", "xgb")])
def test_a_trial_answers_in_range_and_never_from_the_future(m, inputs, days, scope, model):
    full = world.exposures(m, world.tables(m), inputs, days, scope, model)
    seen = np.isfinite(full)
    assert seen[world.FIRST + 5:, 4].all() and not seen[:world.FIRST].any() and np.abs(full[seen]).max() <= 1
    if scope != "all":
        assert np.nanmax(np.abs(full - world.exposures(m, world.tables(m), inputs, days, "all", model))) > 1e-4
    k = world.FIRST + world.EVERY + 1  # one row after the second model
    short = upto(m, k)
    assert np.allclose(world.exposures(short, world.tables(short), inputs, days, scope, model), full[:k], equal_nan=True, atol=1e-5)


@boosted
def test_a_stopped_run_goes_on_and_the_bench_reads_it(m, tmp_path, monkeypatch):
    grid = [{"inputs": "own", "days": 5, "model": "line", "scope": s} for s in ("all", "market")]
    world.train(m, grid[:1], str(tmp_path), 1)
    monkeypatch.setattr(world, "tables", lambda m, real=world.tables: real(m))
    before = (tmp_path / "own_5_line_all.npz").stat().st_mtime_ns
    world.train(m, grid, str(tmp_path), 1)
    assert (tmp_path / "own_5_line_all.npz").stat().st_mtime_ns == before and len(list(tmp_path.iterdir())) == 2
    x = world.wanted(m, grid, str(tmp_path))
    assert list(x) == ["own 5 line all", "own 5 line market"] and [len(v) for v in x["own 5 line all"]] == np.isfinite(m.r).sum(axis=0).tolist()
    net, twice, free = (world.earned(m, x, k) for k in (1.0, 2.0, 0.0))
    assert np.allclose(free - net, net - twice, atol=1e-12) and (free.sum(axis=0) > net.sum(axis=0)).all()
    rows, book = turns.run(m, {k: turns.Method(None) for k in x}, lambda m: (np.full(5, 0.2), np.full(5, 0.15)), x)
    assert np.allclose(book[:, 2:], net) and rows[2]["method"] == "own 5 line all"
    assert "1990s" not in world.periods(m, net[:, 0]) and json.dumps(world.periods(m, net[:, 0]))
