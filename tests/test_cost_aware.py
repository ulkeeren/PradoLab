"""research/cost_aware.py: the solver against the best of a fine grid, and the rules against the bench's own."""
import itertools

import numpy as np
import pytest
from test_portfolio import world

from pradolab.xs import portfolio as pf
from research import cost_aware as C

KINDS, BENCH = ("stocks", "bonds", "currencies"), pf.bench


def problem(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, (30, n)) + rng.normal(0, 1, (30, 1))
    return a.T @ a / 30, rng.normal(0.4, 0.8, n), rng.uniform(0, 1, n), rng.uniform(-0.2, 0.8, n)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("n", [2, 3])
def test_nothing_on_a_fine_grid_is_better(n, full):
    still = 0
    for seed in range(12):
        q, b, cost, held = problem(n, seed)
        loss = lambda w: ((w @ q) * w).sum(axis=-1) / 2 - w @ b + np.abs(w - held) @ cost  # noqa: B023, E731
        w = C.solve(q, b, cost, held, 1.0, full)
        assert (w >= 0).all() and w.sum() <= 1 + 1e-9 and (not full or w.sum() == pytest.approx(1))
        axis = np.linspace(0, 1, 401 if n == 2 or full else 81)
        grid = np.array(list(itertools.product(axis, repeat=n - 1 if full else n)))
        if full:
            grid = np.column_stack([grid, 1 - grid.sum(axis=1)])
        grid = grid[(grid >= -1e-12).all(axis=1) & (grid.sum(axis=1) <= 1 + 1e-12)]
        best = grid[loss(grid).argmin()]
        assert loss(w) <= loss(best) + 1e-9 and np.abs(w - best).max() < 0.06
        still += int((np.abs(w - held) < 1e-12).sum())
    assert still > 1  # some of the answers lie in the zone in which nothing is traded


def test_a_quadratic_charge_is_a_shrunken_covariance_and_a_moved_mean():
    q, b, _, held = problem(3, 5)
    held = np.abs(held)
    x = C.solve(q + 2 * np.eye(3), b + 2 * held, np.zeros(3), held, 9.0, False)
    loss = lambda w: w @ q @ w / 2 - w @ b + ((w - held) ** 2).sum()  # noqa: E731
    near = np.maximum(x + np.random.default_rng(0).normal(0, 0.02, (2000, 3)), 0)
    assert loss(x) <= min(map(loss, near)) + 1e-12


@pytest.mark.parametrize("book", ["hold", "trend"])
def test_without_costs_ours_are_the_rules_of_the_bench_and_with_them_they_trade_less(book, monkeypatch):
    m = world(900, 3)
    g = pf.grid(m)
    dear = C.bench(m, g, book, KINDS, 252, names=("markowitz", "minvar"))
    for name in C.TRIALS:
        assert dear[name]["turnover"] < dear[name.split()[0]]["turnover"]
    monkeypatch.setattr(pf, "COST", dict.fromkeys(pf.COST, 0.0))
    free = C.bench(m, g, book, KINDS, 252, names=("markowitz", "minvar"))
    for name in C.TRIALS:
        base = free[name.split()[0]]
        want = np.array([C.drift(w, np.nan_to_num(g.x[t + 1:t + 2])) for w, t in zip(base["weights"], base["rows"])])
        share = lambda w: w / np.maximum(np.abs(w).sum(axis=1, keepdims=True), 1e-9)  # the size moves with the capital on the day of the fill  # noqa: E731
        assert np.abs(share(free[name]["weights"]) - share(want)).max() < 2e-3, name


def test_what_is_not_traded_costs_nothing_and_nobody_sees_tomorrow(monkeypatch):
    monkeypatch.setattr(pf, "COST", dict.fromkeys(pf.COST, 50.0))
    m = world(900, 3)
    g = pf.grid(m)
    side, rows = pf.sides(m, g, "hold", KINDS), g.ends[g.ends >= 252]
    _, base = pf.decide(m, g, side, pf.markowitz, 252)
    w = C.follow(m, g, side, rows, base, "markowitz proportional", 252)
    assert C.alone(g, rows, C.follow(m, g, side, rows, base, "markowitz none", 252)) == 0 and 0.2 < C.alone(g, rows, w) < 1
    run = pf.trade(m, g, rows, w)
    x, t = np.nan_to_num(g.x), rows[5] + 1  # by hand, one trade: what the bench charges is the charge in the optimisation
    held = C.drift(w[4], x[rows[4] + 2:t + 1])
    assert run["paid"][t] == pytest.approx(np.abs(w[5] - held) @ np.full(6, 50e-4))
    cut = rows[9]
    g.x[cut + 2:] *= 3
    assert np.allclose(C.follow(m, g, side, rows, base, "markowitz proportional", 252)[:10], w[:10])


def test_the_table_is_the_one_of_the_bench_with_four_trials_more(monkeypatch):
    few = {n: pf.RULES[n] for n in ("markowitz", "minvar")}
    monkeypatch.setattr(pf, "RULES", few)
    monkeypatch.setattr(pf, "TRIALS", tuple(few))
    monkeypatch.setattr(C, "BENCH", lambda *a: BENCH(*a[:6], names=(*pf.PLAIN, *few)))
    m = world(1100, 3)
    g = pf.grid(m)
    table, runs = C.judge(m, g, "trend", KINDS, 252)
    assert pf.bench is BENCH and {v["rule"] for v in table if "p" in v} == {*few, *C.TRIALS}
    lines = C.report(m, g, table, runs)
    assert [v["rule"] for v in lines][1:] == [*few, *C.SAME, *C.TRIALS]
    row = {v["rule"]: v for v in lines}
    assert 2 * row["markowitz none"]["far"] < row["markowitz quadratic"]["far"]
    assert row["minvar proportional"]["before"] > row["minvar proportional"]["sharpe"] > row["minvar proportional"]["twice"]
