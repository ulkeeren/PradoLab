"""research/learned_shrinkage.py: the formula against its loops, the learners on made states, and the rules against the ones we had."""
import numpy as np
import pytest
from test_portfolio import world

from pradolab.xs import portfolio as pf
from research import covariances as cv
from research import learned_shrinkage as L

KINDS = ("stocks", "bonds", "currencies")


def test_the_formula_is_the_papers_sums_and_goes_where_it_should():
    rng = np.random.default_rng(0)
    x = rng.standard_t(6, (80, 6)) @ rng.normal(0, 1, (6, 6))
    z = L.units(x)
    c, n, t = cv.corr(z), 6, 80
    mean = c[~np.eye(n, dtype=bool)].mean()
    d = z[:, :, None] * z[:, None] - c
    pi = (d ** 2).mean(axis=0)
    theta = np.einsum("ti,tij->ij", z ** 2 - 1, d) / t  # [i, j]: variance of i with the covariance of i and j
    rho = np.trace(pi) + sum(mean / 2 * (theta[i, j] + theta[j, i]) for i in range(n) for j in range(n) if i != j)
    gamma = ((c - pf._toward_mean(c, 1.0)) ** 2).sum()
    assert L.honey(z) == pytest.approx(np.clip((pi.sum() - rho) / gamma / t, 0, 1)) and 0 < L.honey(z) < 1
    alike = rng.normal(0, 1, (100, 30)) + rng.normal(0, 1, (100, 1))
    assert L.honey(L.units(alike)) > 0.8  # the target is the truth
    pairs = np.repeat(rng.normal(0, 1, (5000, 3)), 2, axis=1) + 0.3 * rng.normal(0, 1, (5000, 6))
    assert L.honey(L.units(pairs)) < 0.02


def made(seed=0, k=240):
    """States in which the best share is 0.9 or 0.1, by the sign of the first number."""
    rng, s = np.random.default_rng(seed), np.array(pf.SHARES)
    x = rng.normal(0, 1, (k, 6))
    best = np.where(x[:, :1] > 0, 0.9, 0.1)
    return x, 2 * (s - best) ** 2 + rng.normal(0, 0.1, (k, len(s))) + rng.normal(0, 1, (k, 1)), np.arange(k) * 21 + 300, best[:, 0]


@pytest.mark.parametrize("how", L.LEARNERS)
def test_a_learner_finds_the_state_that_matters_and_knows_no_future(how):
    x, loss, rows, best = made()
    a = L.choose(x, loss, rows, how)
    first = int(np.argmax(a >= 0))
    assert rows[first] - 1 - L.AFTER >= rows[L.FIRST - 1] > rows[first - 1] - 1 - L.AFTER and (a[:first] == -1).all() and (a[first:] >= 0).all()
    got = loss[np.arange(first, 240), a[first:]].mean()
    past = L.choose(x, loss, rows, "past")
    assert got < loss[np.arange(first, 240), past[first:]].mean() - 0.1
    assert np.abs(np.array(pf.SHARES)[a[150:]] - best[150:]).mean() < 0.25
    other = loss.copy()
    other[149:] = other[149:, ::-1]  # the outcome of 148 is over one day after the decision of 149, that of 149 after the one of 150
    assert (L.choose(x, other, rows, how)[:151] == a[:151]).all() and (L.choose(x, other, rows, "past")[:151] == past[:151]).all()


def test_what_a_window_says():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.01, (120, 8)) + rng.normal(0, 0.01, (120, 1))
    x[-21:] *= 3
    s = L.state(x)
    assert 0.3 < s[0] < 0.7 and s[3] > 0.3 and s[5] == pytest.approx(8 / 120) and np.allclose(L.state(x * np.arange(1, 9))[[0, 1, 2, 4]], s[[0, 1, 2, 4]])
    assert L.state(x[:, :1]).tolist() == [0] * 6


def test_the_rules_we_had_come_out_as_they_were(monkeypatch):
    m = world(900, 3)
    g = pf.grid(m)
    x, rows = np.nan_to_num(g.x), g.ends[g.ends >= 252]
    cost = np.full(6, 1e-4)
    monkeypatch.setattr(L, "FIRST", 6)
    monkeypatch.setattr(cv, "data", lambda root, case: (x, np.zeros(x.shape), cost, 252, g.day, rows, lambda t: np.arange(6)))
    found, series = L.calm(None, "markets 252")
    plan = {}
    for t in rows[-found["decisions"]:]:
        plan[t] = cv.rules(x[t - 251:t + 1])
    for kind in L.KINDS:
        for n in L.FIXED:
            want = cv.follow(x, np.zeros(x.shape), {t: v[f"{kind} {n}"] for t, v in plan.items()}, cost)
            assert np.allclose(series[f"{kind}|{n}"][1], want["net"])
        assert np.allclose(series[f"{kind}|s = 0.5"], series[f"{kind}|half"])
        vol = {n: found[f"{kind}|{n}"]["volatility"] for n in ("oracle", "half", "s = 0.0", "s = 1.0")}
        assert vol["oracle"] == min(vol.values())
    tests, passed = L.verdict({"markets 252": found}, {"markets 252": series})
    assert len(tests) == 20 and sum("calmer" in t for t in tests) == 12 and not any(passed.values())  # one case is not three


def test_on_the_bench_an_untaught_learner_is_the_old_rule(monkeypatch):
    m = world(900, 3)
    g = pf.grid(m)
    monkeypatch.setattr(L, "FIRST", 8)
    runs = L.bench(m, g, "trend", KINDS, 252, names=("markowitz", "minvar"))
    old, new = runs["minvar"], runs["minvar line"]
    k = int(np.argmax(new["share"] != 0.5))
    assert 8 <= k < len(new["share"]) and np.allclose(new["weights"][:k], old["weights"][:k]) and not np.allclose(new["weights"][k], old["weights"][k])
    assert set(new["share"]) <= set(pf.SHARES) and np.isfinite(pf.net(new)).all()
