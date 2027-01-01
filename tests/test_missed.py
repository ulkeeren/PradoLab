"""research/missed.py: the same answers as the test it imitates, the paper's numbers, and no look into the future."""
import numpy as np
import pytest

from pradolab.backtest.reality import drawn_days, mean_se, reality_check, redrawn
from research.missed import GRID, fdr_plus, hurdle, missed, stepwise, two_sided, walk


def test_stepwise_keeps_what_reality_check_keeps():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 40)) + 0.5 * rng.normal(size=(600, 1)) + np.r_[np.full(20, 0.3), np.linspace(0.16, 0.1, 15), np.zeros(5)]
    x -= np.minimum(x.mean(axis=0), 0)  # no hopeless trials
    boot, se = redrawn(x, drawn_days(600, 5, 499, np.random.default_rng(3)), 5)
    t = x.mean(axis=0) / mean_se(x.T, 5)
    kept = reality_check(x, n_boot=499, block=5, seed=3)["p_adj"] <= 0.05
    assert 20 < kept.sum() < 35 and (stepwise(t, (boot - x.mean(axis=0)) / se) == kept).all()
    assert (t > np.sort(((boot - x.mean(axis=0)) / se).max(axis=1))[-25]).sum() < kept.sum()  # the later steps found more


def test_fdr_plus_by_hand():
    p = np.array([0.001, 0.01, 0.02, 0.03, 0.2, 0.5, 0.7, 0.8, 0.9, 0.95])
    won = np.array([1, 1, -1, 1, 1, -1, 1, 1, 1, 1])
    # 4 of 10 p-values lie above 0.6, as many as if no trial had an edge: of the winners up to p, 10 p / 2 are luck: 0.005, 0.05, 0.15, 1
    assert np.flatnonzero(fdr_plus(p, won, 0.05)).tolist() == [0, 1, 3]  # 0.15 of 3
    assert np.flatnonzero(fdr_plus(p, won, 0.04)).tolist() == [0, 1]
    assert fdr_plus(p, won, 0.25).sum() == 4 and not fdr_plus(p, -np.ones(10), 0.9).any()


def test_false_discoveries_are_as_many_as_harvey_and_liu_print():
    # independent trials: Benjamini-Hochberg at 10% is wrong in 10% x the share without an edge. Table II: 8.7% and 7.9% at 10% and 20% good
    x = np.random.default_rng(1).normal(size=(360, 400)) + np.r_[np.full(80, 0.3), np.zeros(320)]
    rows = missed(x, shares=(0, 0.1, 0.2), outer=10, inner=60, n_boot=199, block=1)
    assert [r["good"] for r in rows] == [0, 40, 80]
    assert rows[1]["FDR 10%"][0] == pytest.approx(0.087, abs=0.015) and rows[2]["FDR 10%"][0] == pytest.approx(0.079, abs=0.015)
    assert rows[0]["SPA 5%"][0] == pytest.approx(0.05, abs=0.06) and rows[0]["SPA 5%"][2] == 0
    assert rows[2]["SPA 5%"][2] > rows[2]["FDR 10%"][2] > 0  # the stricter rule misses more
    assert hurdle(rows[1]) > hurdle(rows[2]) and hurdle(rows[1], 5) > hurdle(rows[1], 1)  # more good ones: a lower hurdle; dear mistakes: a higher one
    f = rows[1]["fixed"]
    assert f.shape == (len(GRID), 6) and (np.diff(f[:, 2]) >= 0).all() and (np.diff(f[:, 4]) <= 0).all()


def test_a_larger_edge_is_missed_less_often():
    x = np.random.default_rng(2).normal(size=(500, 50))
    small, large = (missed(x, shares=(0.1,), outer=5, inner=40, n_boot=199, block=1, edge=e)[0] for e in (0.05, 0.25))
    assert small["SPA 5%"][2] > 0.8 and large["SPA 5%"][2] < 0.05 and large["sharpe"] == pytest.approx(0.25)


def test_two_sided_p_values_are_uniform_without_an_edge():
    x = np.random.default_rng(4).normal(size=(365, 2000))
    for ratio in (True, False):
        seen, p = two_sided(x, ratio, block=1, n_boot=500)
        assert (p < 0.1).mean() == pytest.approx(0.1, abs=0.025) and (p > 0.6).mean() == pytest.approx(0.4, abs=0.04)
        assert np.corrcoef(seen, x.mean(axis=0))[0, 1] > 0.99


def test_walk_sees_only_the_past_and_pays_for_moves():
    x = np.random.default_rng(5).normal(size=(100, 3))
    best = lambda past: np.arange(3) == past.mean(axis=0).argmax()  # noqa: E731
    out, held = walk(x, best, 20, 10)
    assert (out[:21] == 0).all() and len(held) == 8 and held[0] == x[:20].mean(axis=0).argmax()
    later = x.copy()
    later[50:] += 9 * np.arange(3)  # the decision at row 51 sees rows 30 to 49
    assert (walk(later, best, 20, 10)[0][:50] == out[:50]).all() and held[3] == walk(later, best, 20, 10)[1][3]
    first = walk(x, lambda past: np.array([1, 1, 0]) * (len(past) == 20), 20, 40, switch=0.01)[0]
    assert first[21] == pytest.approx(x[21, :2].mean() - 0.005) and first[61] == pytest.approx(x[61, :2].mean())  # from cash: half a switch
    assert (walk(x, lambda past: np.zeros(3, bool), 20, 10, switch=0.01)[0] == 0).all()
