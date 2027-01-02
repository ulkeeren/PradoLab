"""research/cost_taught.py: a model that knows the costs asks only for what pays them."""
import json

import numpy as np
import pytest

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
from pradolab.backtest.data import DAY_MS
from research import cost_taught as C
from test_sampled import world


def loss(f, z, cost, w, before=None) -> float:
    """What the objective should be the slope of, written out row by row."""
    size = lambda x: np.sqrt(x * x + C.KINK ** 2)  # noqa: E731
    out = sum(w * (f * f / 2 - f * z))
    if before is None:
        return out + sum(w * cost * size(f))
    for i, k in enumerate(before):
        out += w[i] * cost[i] / 2 * size(f[i] - (f[k] if k >= 0 else 0))
        if i not in before:
            out += w[i] * cost[i] / 2 * size(f[i])
    return out


@pytest.mark.parametrize("before", [None, np.array([-1, -1, 0, 1, -1, 3, 4, -1])])
def test_slope_and_curvature(before):
    r = np.random.default_rng(1)
    f, z, cost, w = r.normal(0, 0.005, 8), r.normal(0, 1, 8), r.uniform(0.02, 0.5, 8), r.uniform(0.1, 1, 8)
    at = lambda x: C.utility(z, cost, w, before)(x, None)  # noqa: E731
    step = 1e-5 * np.eye(8)
    slope = [(loss(f + e, z, cost, w, before) - loss(f - e, z, cost, w, before)) / 2e-5 for e in step]
    curve = [(at(f + e)[0][i] - at(f - e)[0][i]) / 2e-5 for i, e in enumerate(step)]
    assert min(curve) > 0 and max(curve / w) > 1 / (2 * C.core.XGB["eta"])
    assert np.allclose(at(f)[0], slope, rtol=1e-4)
    assert np.allclose(at(f)[1], np.maximum(w, 2 * C.core.XGB["eta"] * np.array(curve)), rtol=1e-4)


def learn(x, z, cost, before=None):
    """Positions asked for each row, after learning from the very same rows."""
    X = C.sampled.Part(x.astype(np.float32), np.arange(len(z)), np.arange(x.shape[1]))
    return C.taught("cpu", np.full(len(z), cost, np.float32), before)(X, z.astype(np.float32), np.ones(len(z), np.float32))(X)


def test_an_edge_below_the_cost_is_not_traded():
    r, n = np.random.default_rng(0), 40_000
    side, small = r.choice([-1, 1], n), r.random(n) < 0.5
    x = np.column_stack([side * small, side * ~small])  # a column each: a tree sees only half of the columns
    f = learn(x, np.where(small, 0.05, 0.3) * side + r.normal(0, 0.5, n), 0.1)
    assert (np.abs(f[small]) < C.LEAST).all()
    assert np.allclose(f[~small], 0.2 * side[~small], atol=0.03)  # what is left of the edge after the cost


def test_without_costs_it_is_least_squares():
    r, n = np.random.default_rng(0), 5_000
    x = r.normal(size=(n, 3))
    z = x[:, 0] * 0.3 + r.normal(size=n)
    X = C.sampled.Part(x.astype(np.float32), np.arange(n), np.arange(3))
    plain = C.sampled.booster("cpu", "reg:squarederror", base_score=0.0)(X, z.astype(np.float32), np.ones(n, np.float32))(X)
    assert np.allclose(learn(x, z, 0.0), plain, atol=1e-3)


def test_only_a_signal_that_lasts_pays_when_changes_cost():
    """Two instruments with the same edge, below the cost of a bet: one signal stays, the other turns with every bet."""
    n = 20_000
    turn = np.r_[np.repeat(np.repeat([1, -1], 50), n // 100), np.tile([1, -1], n // 2)]
    x = np.column_stack([turn * (np.arange(2 * n) < n), turn * (np.arange(2 * n) >= n)])
    z = 0.05 * turn + np.random.default_rng(0).normal(0, 0.5, 2 * n)
    before = np.r_[-1, np.arange(n - 1), -1, np.arange(n, 2 * n - 1)]
    f = learn(x, z, 0.08, before)
    assert np.allclose(f[:n], 0.05 * turn[:n], atol=0.01) and (np.abs(f[n:]) < C.LEAST).all()
    assert (np.abs(learn(x, z, 0.08)) < C.LEAST).all()  # each bet on its own does not pay


def test_a_new_size_is_paid_for():
    b = {"j": np.array([0, 0, 0, 1]), "in": np.array([0, 5, 9, 9]), "out": np.array([5, 8, 12, 12]), "side": np.array([1.0, 1, 1, 1]),
         "w": np.array([0.1, 0.3, 0.1, 0.4]), "fees": np.array([1, 1, 2, 2]) * C.sampled.PER_SIDE}
    paid = C.resized(b)["fees"] * b["w"] / C.sampled.PER_SIDE
    assert np.allclose(paid, [0.1, 0.3 + 0.2, 0.2, 0.8])  # the second goes on three times as large; the third is a new bet


def test_the_study(tmp_path, monkeypatch):
    world(tmp_path, monkeypatch, signal=1.0)
    monkeypatch.setattr(C.sampled, "EVERY", 60 * DAY_MS)
    monkeypatch.setitem(C.core.XGB, "min_child_weight", 5)
    go = lambda out: C.run(str(tmp_path), str(tmp_path / out), str(tmp_path / "cache"), "cpu", horizons=(25,))  # noqa: E731
    got = go("one")
    assert set(got["coins"]) == {"all", "passes", *C.TRIALS, *C.OTHERS}
    coins = {t["rule"]: t for t in json.loads((tmp_path / "one" / "trials.json").read_text()) if t["book"] == "coins"}
    assert set(coins) == {"today", *C.TRIALS, *C.OTHERS} and sum("holm" in t for t in coins.values()) == 3
    assert all(t["sharpe"] > 1 and t["auc"] > 0.55 for t in coins.values())  # a signal that is there is found by every way
    with np.load(tmp_path / "one" / "nets.npz") as z:
        assert np.allclose(z["coins|25|changes|net"], z["coins|25|changes|before_costs"] - z["coins|25|changes|fees"])
    monkeypatch.setattr(C.sampled, "walk", None)  # the second time the forecasts come from the folder
    assert go("two") == got


def test_what_a_long_earns_and_when_it_is_known():
    """Two instruments of five bars, filled one unit of time after each bar; the last label ends where there is no later fill."""
    at = np.tile(np.arange(5) * 10, 2)
    filled, ok, t1 = at + 1, np.tile([True, True, True, False, False], 2), np.tile([1, 3, 4, -1, -1], 2)
    filled[[4, 9]] = 40
    rows = type("R", (), {"at": at, "filled": filled, "ok": ok, "t1": t1, "price": np.r_[100.0, 101, 90, 102, 103, 10, 11, 12, 13, 14],
                          "sigma": np.full(10, 0.01), "end": np.where(t1 >= 0, at + 10, 10 ** 9), "of": {0: slice(0, 5), 1: slice(5, 10)}})()
    C.earned(rows, 4)
    assert np.allclose(rows.z[:3], [0.5, (102 / 101 - 1) / 0.02, C.MOST]) and np.allclose(rows.cost, 2 * C.sampled.PER_SIDE / 0.02)
    assert rows.known[:2].tolist() == [11, 31] and rows.learn[:5].tolist() == [True, True, False, False, False]
    assert rows.before.tolist() == [-1, -1, -1, -1, 0, -1, -1, -1, -1, 5]
