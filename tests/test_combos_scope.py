"""Who shares a model (combos/scope.py, TG-81), and its controls."""
import importlib.util
import json
from collections import ChainMap
from pathlib import Path

import numpy as np
import pytest
from test_classics import cut, market
from test_combos import boosted, ready, small  # noqa: F401  (small: the shared small settings)
from test_learned_hourly import CUT, DAYS, EVERY, FIRST, world
from test_learned_pooled import store_inventory

from pradolab.xs.learned import combos, core
from pradolab.xs.learned.combos import daily, regimes, scope, scope_controls

learned = pytest.mark.skipif(importlib.util.find_spec("sklearn") is None, reason="needs requirements-ml.txt")


@pytest.fixture(scope="module")
def full():
    p, x = market()
    p.symbols[1] = "ETHUSDT"
    return p, x, ready(p, x)


def test_the_grids_are_fixed_and_the_controls_are_no_trials():
    labels = [json.dumps([f, sorted(q.items())]) for job in scope.GRID + scope_controls.GRID for f, q, _ in job]
    assert len(labels) == len(set(labels)) and len(scope.GRID) == 2 * 12 * 7 + 2 * 3 * 2 * 3 == 204
    assert len(scope_controls.GRID) == 10 * 2 * 6 == 120 and all(j[0][0] == "control_scope" for j in scope_controls.GRID)
    assert not any("seed" in q for job in scope.GRID for _, q, _ in job) and "scope_controls" not in combos.MODULES


def test_the_line_is_the_labs_ridge_and_a_logistic_regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 4)).astype(np.float32)
    X[rng.random(X.shape) < 0.1] = np.nan
    X[:, 3] = np.nan  # an input that is never there
    y = np.nan_to_num(X[:, 0]) * 0.3 + rng.normal(size=3000) + 0.2
    with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning):
        want = core.ridge()(X, y, None)(X)
    assert np.allclose(scope._line(X, y, False, 1.0)(X), want, atol=1e-6)
    up = (y > 0).astype(float)
    s = scope._line(X, up, True, 1.0)(X)
    assert abs(scope.sigmoid(s).mean() - up.mean()) < 1e-6 and np.corrcoef(s, np.nan_to_num(X[:, 0]))[0, 1] > 0.99
    twice = scope._line(np.vstack([X, X[up == 1]]), np.r_[up, up[up == 1]], True, 1.0)(X)
    assert np.allclose(scope._line(X, up, True, 1.0, weight=1 + up)(X), twice, atol=0.05)  # scaled a little differently
    fix = scope.teach(X, y + 1.0, "line", base=lambda q: scope._line(X, y, False, 1.0)(q))
    assert np.allclose((fix(X) - want).mean(), 0.5, atol=0.01)  # a correction takes half of what is left over


def spy(monkeypatch):
    """Models replaced by a constant: the weighted mean of what they were taught, on top of the base."""
    def teach(X, y, model, odds=False, weight=None, base=None):
        mean = np.average(y - (base(X) if base else 0), weights=weight)
        return lambda q: np.full(len(q), mean) + (base(q) if base else 0)
    monkeypatch.setattr(scope, "teach", teach)


def test_every_scope_teaches_and_asks_the_right_rows(monkeypatch):
    spy(monkeypatch)
    unit, y = np.array([0, 0, 1, 1, 2, 2, 3]), np.array([10.0, 14, -6, -10, 5, 7, 100])
    X, ask = np.column_stack([np.zeros(7), unit]), np.column_stack([np.zeros(5), np.arange(5)])
    asked = []

    def groups(row):
        asked.append(row)
        return np.array([0, 1, 1, 2, -1])
    say = lambda **k: scope.fit("xgb", **k)(X, y, np.arange(7))(ask)  # noqa: E731
    pooled = y.mean()
    assert say() == pytest.approx([pooled] * 5)
    assert say(groups=groups, least=2) == pytest.approx([12, -1, -1, pooled, pooled]) and asked == [6]
    assert say(groups=groups, least=3) == pytest.approx([pooled, -1, -1, pooled, pooled])
    assert say(groups=groups, least=2, correct=True) == pytest.approx([12, -1, -1, pooled, pooled])
    swapped = say(groups=groups, least=2, shuffle=("swap", 0))
    assert swapped[:3] == pytest.approx([-1, 12, 12])
    dealt = {tuple(np.round(say(groups=groups, least=1, shuffle=("deal", s)), 6)) for s in range(20)}
    assert len(dealt) > 3 and all(d[4] == pytest.approx(pooled) for d in dealt)
    assert say(alike=np.array([0, 0, 0, 1, 1])) == pytest.approx([(y[:6].mean() + 100) / 2] * 5)


@learned
def test_kin_are_the_coins_that_move_together_and_only_the_past_says_so(monkeypatch):
    monkeypatch.setattr(scope, "GROUPS", 2)
    p, x = market()
    rng = np.random.default_rng(1)
    r = 0.02 * rng.normal(size=(700, 2))[:, np.arange(12) % 2] + 0.005 * rng.normal(size=(700, 12))
    ctx = {"r": r, "beta": np.zeros(r.shape), "market": np.zeros(700)}
    got = scope.kin(p, ctx, 500)
    assert got is scope.kin(p, ctx, 455 + scope.REDRAW - 1) and len(set(got[::2])) == len(set(got[1::2])) == 1 != got[0] - got[1]
    later = {**ctx, "r": np.where(np.arange(700)[:, None] > 455, 9.0, r)}
    assert np.array_equal(scope.kin(p, {k: v for k, v in later.items() if k in ("r", "beta", "market")}, 500), got)
    assert (scope.kin(p, {**{k: ctx[k] for k in ("beta", "market")}, "r": np.where(np.arange(12) == 3, np.nan, r)}, 500)[3]) == -1


@boosted
def test_one_model_for_all_is_the_one_of_the_regimes(full):
    p, _, ctx = full
    for ask in ("which", "direction"):
        a = scope.forecast(p, ChainMap({}, ctx), "coin", ask, 7, "xgb", "all")
        assert np.allclose(a, regimes.forecast(p, ChainMap({}, ctx), "coin", ask, 7, "one"), equal_nan=True, atol=1e-6)


@boosted
@learned
@pytest.mark.parametrize("model", scope.MODELS)
@pytest.mark.parametrize("way,ask", [("sector", "which"), ("kin", "direction"), ("coin", "which"), ("all+sector", "direction"),
                                     ("all+kin", "which"), ("all+coin", "direction")])
def test_a_trial_uses_only_the_past(full, way, ask, model, monkeypatch):
    monkeypatch.setattr(core, "ROUNDS", 20)
    monkeypatch.setattr(scope, "GROUPS", 3)
    monkeypatch.setattr(scope, "MIN_ROWS", {"sector": 300, "kin": 300, "coin": 150})
    p, x, ctx = full
    s = scope.forecast(p, ChainMap({}, ctx), "coin", ask, 7, model, way)
    one = scope.forecast(p, ChainMap({}, ctx), "coin", ask, 7, model, "all")
    assert np.isfinite(s[core.FIRST:]).any() and np.isnan(s[:core.FIRST]).all() and np.nanmax(np.abs(s - one)) > 1e-4
    k = core.FIRST + daily.EVERY + 1  # one row after the second model
    q, y = cut(p, x, k)
    q.funding[-1], q.fill[-1] = 9.0, np.nan
    again = scope.forecast(q, ready(q, y, known=k - 1, days=len(p.day)), "coin", ask, 7, model, way)
    assert np.allclose(again, s[:k], rtol=1e-3, atol=1e-4, equal_nan=True)


@boosted
def test_coins_of_their_own_help_when_the_coins_differ(full, monkeypatch):
    """What the one input says turns with the coin: one model sees nothing, one per coin sees it all."""
    monkeypatch.setattr(core, "ROUNDS", 60)
    monkeypatch.setattr(scope, "MIN_ROWS", {"sector": 300, "coin": 150})
    p, _, ctx = full
    own, rng = ChainMap({}, ctx), np.random.default_rng(0)
    col, mask = regimes.context.slots(p)
    side = np.where(col % 2 == 0, 1.0, -1.0)
    X, at = daily.table(p, ctx, False, skip=("world",))
    X = np.array(X)
    X[:, :, at["price"][0]] = signal = rng.normal(size=mask.shape).astype(np.float32)
    own["combos", "table", False, "world"] = X, at
    own["combos", "target", "direction", 1] = np.where(mask, side * signal + rng.normal(0, 0.5, mask.shape), np.nan)
    y = np.full(p.close.shape, np.nan)
    np.put_along_axis(y, col, side * signal, 1)
    skill = {(s, m): np.nanmean(np.sign(scope.forecast(p, own, "coin", "direction", 1, m, s) * y))
             for s in ("all", "coin", "all+coin") for m in scope.MODELS}
    for m in scope.MODELS:
        assert skill["all", m] < 0.25 < 0.35 < min(skill["coin", m], skill["all+coin", m])
    lost = np.nanmean(np.sign(scope.forecast(p, own, "coin", "direction", 1, "xgb", "coin", seed=1) * y))
    assert lost < skill["coin", "xgb"] - 0.2  # another coin's model


# --- hourly ----------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    out = []
    for name, days in (("full", None), ("cut", CUT)):
        p, ctx = world(tmp_path_factory.mktemp(name), days)
        p.meta |= {"trailing": 1, "excluded": ()}
        first = np.datetime64(int(p.day[0]), "ms").astype("datetime64[M]")
        months = [str(first + np.timedelta64(i, "M")) for i in range(-2, 12)]
        store_inventory(Path(ctx["root"]), {s: {m: 100 - j for m in months} for j, s in enumerate(p.symbols)})
        out.append((p, ctx))
    return out


@boosted
@pytest.mark.parametrize("model", scope.MODELS)
@pytest.mark.parametrize("coins", ["pair", "big"])
def test_an_hourly_trial_does_not_change_when_the_future_is_cut_off(worlds, monkeypatch, coins, model):
    for m, k, v in ((core, "FIRST", FIRST), (core, "EVERY", EVERY), (core, "ROUNDS", 10), (scope, "SEASONED", 20),
                    (scope.pooled, "TOP", 4), (scope, "YEAR_H", 400)):
        monkeypatch.setattr(m, k, v)
    fn = scope.GRID[-1][0][2]
    said = {}
    for way in ("all", "all+coin"):
        (p, ctx), (q, known) = ((p, ChainMap({}, c)) for p, c in worlds)
        a, b = (fn(p, c, coins=coins, hours=4, model=model, scope=way) for p, c in ((p, ctx), (q, known)))
        key = "hourly", "scope", coins, 4, model, way
        x, y = ctx[key][0], known[key][0]
        assert np.isfinite(y[-1]).any() and np.allclose(x[:len(y)], y, rtol=1e-6, atol=1e-9, equal_nan=True)
        said[way], n = x, len(b["net"]) - 1  # the last day ends at a fill 5 minutes after the cut
        for k in ("net", "turnover", "gross"):
            assert np.allclose(a[k][:n], b[k][:n], rtol=1e-6, atol=1e-9), k
        assert len(a["net"]) == DAYS - 1 - ctx["start"]
    assert np.nanmax(np.abs(said["all"] - said["all+coin"])) > 1e-6
    P, _, slots, X = scope.market(*worlds[0], worlds[0][1]["root"], coins)
    member = np.take_along_axis(P.universe, slots, 1)
    assert np.array_equal(X[:, :, -1], slots) and member.sum(axis=1).max() == (2 if coins == "pair" else 4)


# --- the result ------------------------------------------------------------------------------------------------------

def test_against_finds_the_scope_that_helps():
    rng = np.random.default_rng(0)
    trials, net = [], []
    for days in (1, 7, 28):
        common = rng.normal(0.0004, 0.01, 1500)
        for s, gain in (("all", 0), ("coin", -0.001), ("sector", 0.001), ("kin", 0)):
            trials.append({"family": "f", "params": {"days": days, "scope": s}})
            net.append(common + rng.normal(gain, 0.002, 1500))
    pairs = scope.rivals(trials, "scope", "all")
    assert pairs["sector",] == [(2, 0), (6, 4), (10, 8)] and set(scope.rivals(trials, "scope", "all", ("days",))) == {
        (s, d) for s in ("coin", "sector", "kin") for d in (1, 7, 28)}
    got = scope.against(np.column_stack(net), pairs, n_boot=300)
    assert got["sector",]["gain"] > 1 and got["coin",]["gain"] < -1 and got["sector",]["p"] < 0.02 < got["kin",]["p"]
    assert scope.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert scope.doubled(np.array([1.0]), np.array([1.5])) == pytest.approx([0.5])
