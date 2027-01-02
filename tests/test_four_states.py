"""The four hidden states: the filter is exact, the fit finds known states within the paper's restrictions, and nothing sees the future."""
import itertools
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm

from research import four_states as f

MEAN, SD = np.array([-0.94, 0.23, -0.13, 0.30]), np.array([6.01, 2.63, 2.18, 1.30])  # the paper's Table 4
GO = np.array([[0.921, 0.076, 0, 0.003], [0.015, 0.966, 0, 0.019], [0.010, 0, 0.939, 0.051], [0.001, 0, 0.039, 0.960]])


def market(weeks: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng, s = np.random.default_rng(seed), [3]
    for _ in range(weeks - 1):
        s.append(rng.choice(4, p=GO[s[-1]]))
    return np.array(s), MEAN[s] + SD[s] * rng.normal(size=weeks)


def panel(days: int, start: str = "2000-01-01", seed: int = 1, kinds=("stocks", "coins")):
    day = (np.datetime64(start, "ms").astype(np.int64) + 86_400_000 * np.arange(days))
    r = np.random.default_rng(seed).normal(0.0003, 0.01, (days, len(kinds)))
    weekday = (day // 86_400_000 + 3) % 7  # 0: Monday
    r[np.ix_(weekday >= 5, [i for i, k in enumerate(kinds) if k != "coins"])] = np.nan
    return SimpleNamespace(day=day, r=r, name=np.array([f"{k} {i}" for i, k in enumerate(kinds)]), kind=list(kinds))


def test_the_filter_and_the_moves_are_those_of_every_path_counted_by_hand():
    x = np.array([0.5, -3.0, 1.0, 0.2])
    go = GO / GO.sum(axis=1, keepdims=True)
    start, last, moves, all_ = f.long_run(go[None])[0], np.zeros(4), np.zeros((4, 4)), 0.0
    assert start @ go == pytest.approx(start)
    for path in itertools.product(range(4), repeat=4):
        p = start[path[0]] * np.prod([go[a, b] for a, b in itertools.pairwise(path)]) * np.prod(norm.pdf(x, MEAN[list(path)], SD[list(path)]))
        last[path[-1]] += p
        all_ += p
        for a, b in itertools.pairwise(path):
            moves[a, b] += p
    two = np.column_stack([x, np.r_[x[:3], 99]])  # the second market is a week shorter: what stands there does not count
    like, a, g, moved = f.walk(two, np.array([4, 3]), np.tile(MEAN, (2, 1)), np.tile(SD**2, (2, 1)), np.tile(go, (2, 1, 1)), back=True)
    assert like[0] == pytest.approx(np.log(all_)) and a[3, 0] == pytest.approx(last / all_)
    assert g[3, 0] == pytest.approx(a[3, 0]) and moved[0] == pytest.approx(moves / all_)
    assert a[:3, 1] == pytest.approx(a[:3, 0]) and moved[1].sum() == pytest.approx(2)


def test_the_fit_finds_the_states_of_a_simulated_market():
    s, x = market(6000)
    got = f.look([x / 100], f.FOUR, whole=True)[0]
    assert 100 * got["sd"][0] == pytest.approx(SD, rel=0.25)
    assert 100 * got["mean"][0] == pytest.approx(MEAN, abs=0.5)
    assert np.diag(got["go"]) == pytest.approx(np.diag(GO), abs=0.05)
    assert np.mean((f.bull(got["smooth"]) > 0.5) == (s >= 2)) > 0.85


def test_the_restrictions_hold_whatever_the_market():
    rng = np.random.default_rng(3)
    x = np.column_stack([rng.normal(1.5, 2.4, 300), rng.normal(-1.5, 2.4, 300), rng.standard_t(3, 300), np.zeros(300)])
    n = np.full(4, 300)
    mean, var, go = f.best([f.climb(x, n, t, f.FOUR, 300) for t in f.begin(f.FOUR, 4)])
    share = f.long_run(go)
    assert (np.sign(mean) * np.sign(f.FOUR.mean) >= 0).all() and (var > 0).all()
    assert ((share * mean)[:, :2].sum(axis=1) <= 1e-3).all() and ((share * mean)[:, 2:].sum(axis=1) >= -1e-3).all()
    assert (go[:, [0, 1, 2, 3], [2, 2, 1, 1]] == 0).all() and go.sum(axis=2) == pytest.approx(1)


def test_weeks_end_on_the_last_open_day_up_to_wednesday():
    m = panel(21)  # from Saturday 1 January 2000 to Friday the 21st
    m.r[11, 0] = np.nan  # Wednesday the 12th is a holiday
    x, last = f.weeks_of(m, 0)
    rows = np.flatnonzero(np.isfinite(m.r[:, 0]))
    assert m.day[rows[last]].astype("datetime64[ms]").astype("datetime64[D]").astype(str).tolist() == ["2000-01-05", "2000-01-11", "2000-01-19"]
    assert x.sum() == pytest.approx(np.log1p(m.r[rows[:last[-1] + 1], 0]).sum())
    assert f.held(len(rows), last, np.array([1.0, 2.0, 3.0]))[[2, 5, 6, 10, 11, 13]].tolist() == [1, 1, 2, 2, 3, 3]


def test_what_comes_later_changes_nothing():
    a, b = panel(7 * 230), panel(7 * 230)
    cut = 7 * 215
    b.r[cut:] *= -5
    got = [f.exposures(m, *zip(*[f.weeks_of(m, i) for i in range(2)]))[:2] for m in (a, b)]
    for i in range(2):
        known = np.isfinite(a.r[:cut, i]).sum()
        for x, y in ((got[0][0], got[1][0]), ({k: got[0][1][k] for k in ("two states", "calm")}, got[1][1])):
            for k in x:
                assert np.isfinite(x[k][i]).any()
                np.testing.assert_array_equal(x[k][i][:known], y[k][i][:known])


def test_the_value_at_risk_is_hit_as_often_as_it_says():
    _, x = market(3000, seed=5)
    s = f.look([x], f.FOUR, whole=True)[0]
    assert np.mean(x[1:] < f.quantile(s, 0.05)[:-1]) == pytest.approx(0.05, abs=0.015)
    one = {"next": np.ones((1, 1)), "mean": np.array([[0.1]]), "sd": np.array([[2.0]])}
    assert f.quantile(one, 0.05)[0] == pytest.approx(0.1 - 1.645 * 2, abs=1e-3)


def test_the_week_after_is_that_of_the_week_after():
    m = SimpleNamespace(kind=["stocks"])
    x = np.array([0.0, 2.0, -1.0, 4.0, -1.0, 0.5])
    p = np.array([0.9, 0.1, 0.8, 0.2, 0.3, 0.9])  # said at the end of each week: the next ones are 2, -1, 4, -1 and 0.5
    got = f.after(m, [x], {"four": [{"next": np.column_stack([1 - p, 0 * p, 0 * p, p])}]})["four"]["stocks"]
    assert (got["bull"], got["bear"]) == pytest.approx((3 / x.std(), -0.5 / x.std())) and got["share bull"] == 0.4
