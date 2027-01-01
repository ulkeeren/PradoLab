"""The best-of-many tests of backtest/reality.py: known answers first, then simulations where the truth is known."""
import json
import math
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import pytest

from pradolab.backtest.reality import block_length, day_counts, drawn_days, mean_se, reality_check, sharpe_se
from pradolab.xs import lab
from pradolab.xs.__main__ import print_report, save
from pradolab.xs.panel import DailyPanel


def ar1(rng, t, n, rho, burn=100):
    e = rng.normal(size=(t + burn, n))
    for i in range(1, len(e)):
        e[i] += rho * e[i - 1]
    return e[burn:]


def test_day_counts_are_whole_runs_of_consecutive_days():
    rng = np.random.default_rng(0)
    assert (day_counts(50, 1e12, 5, rng) == 1).all()  # one endless run visits every day once, wherever it starts
    for block in (1, 10):
        c = day_counts(400, block, 300, rng)
        assert c.shape == (300, 400) and (c.sum(axis=1) == 400).all() and c.mean(axis=0).std() < 0.12
    # runs of about 10 days: neighbours are drawn together, days far apart are not
    c = c - c.mean(axis=0)
    corr = lambda k: (c[:, k:] * c[:, :-k]).mean() / (c * c).mean()  # noqa: E731
    assert corr(1) == pytest.approx(0.9, abs=0.05) and abs(corr(100)) < 0.1


def test_sharpe_se_by_hand_and_against_table_1_of_lo():
    # +0.9 and -0.7 in turn: every z is +1 or -1, so the variance is known exactly and only the mean is in doubt
    assert sharpe_se(np.tile([0.9, -0.7], 50), lag=0) == pytest.approx(1 / math.sqrt(100))
    # normal returns with a Sharpe of 1.5 over 60 periods: 0.188; of 1 over 500: 0.055
    for t, sr, want in ((60, 1.5, 0.188), (500, 1.0, 0.055)):
        z = np.array([NormalDist().inv_cdf((i + 0.5) / t) for i in range(t)])
        assert sharpe_se(z / z.std(ddof=1) + sr, lag=0) == pytest.approx(want, rel=0.03)
    assert math.isnan(sharpe_se(np.zeros(100)))


def test_sharpe_se_is_the_spread_of_the_estimate_when_returns_are_autocorrelated():
    x = ar1(np.random.default_rng(1), 1500, 300, 0.3) + 0.05
    spread = (x.mean(axis=0) / x.std(axis=0)).std()
    assert np.mean([sharpe_se(c) for c in x.T]) == pytest.approx(spread, rel=0.12)
    assert np.mean([sharpe_se(c, lag=0) for c in x.T]) < 0.8 * spread  # assuming independence is overconfident


def test_block_length_grows_with_the_autocorrelation():
    # the theoretical lengths of Table 1 in Patton, Politis & White (2009) for AR(1) series of 800 observations
    rng = np.random.default_rng(2)
    for rho, want in ((0.7, 18.2), (0.1, 3.2), (-0.4, 8.99)):
        assert np.mean([block_length(c) for c in ar1(rng, 800, 100, rho).T]) == pytest.approx(want, rel=0.2)
    assert np.mean([block_length(c) for c in rng.normal(size=(100, 800))]) < 2
    assert block_length(np.ones(100)) == 1


def slow_se(x, block):
    """Standard error of the columns' means under the stationary bootstrap, straight from the definition."""
    t, z = len(x), x - x.mean(axis=0)
    around = [(z * np.roll(z, k, axis=0)).mean(axis=0) for k in range(t)]
    return np.sqrt((around[0] + 2 * sum((1 - k / t) * (1 - 1 / block) ** k * around[k] for k in range(1, t))) / t)


def test_mean_se_is_the_spread_of_the_redrawn_means():
    rng = np.random.default_rng(10)
    for t, block in ((300, 1), (301, 4), (300, 25)):
        x = ar1(rng, t, 3, 0.4)
        assert np.allclose(mean_se(x.T, block), slow_se(x, block), rtol=1e-9)
        assert np.allclose(mean_se(x.T, block), (day_counts(t, block, 8000, rng) @ x / t).std(axis=0), rtol=0.05)


def test_long_blocks_and_rare_losses_do_not_make_luck_an_edge():
    """Small wins every day and a rare loss that pays for them: no edge. With one error for all histories (Hansen) the
    5% test said "edge" in 74 of these 100."""
    rng = np.random.default_rng(11)
    p = []
    for s in range(100):
        r = np.where(rng.random((500, 30)) < 0.02, -4.9, 0.1) + rng.normal(0, 0.2, (500, 30))
        p.append(reality_check(r, n_boot=200, block=40, seed=s)["spa_p"])
    assert np.mean(np.array(p) <= 0.05) <= 0.12


def test_luck_alone_gives_uniform_p_values():
    rng = np.random.default_rng(3)
    p = np.array([[r["reality_check_p"], r["spa_p"]] for r in (
        reality_check(rng.normal(size=(500, 60)), n_boot=300, block=1, seed=s) for s in range(300))])
    for col in p.T:  # 300 draws: a 5% rate has a standard error of 1.3%
        assert 0.02 <= np.mean(col <= 0.05) <= 0.09
        assert np.allclose(np.quantile(col, [0.25, 0.5, 0.75]), [0.25, 0.5, 0.75], atol=0.09)


def test_autocorrelated_luck_needs_the_blocks():
    rng = np.random.default_rng(4)
    x = [ar1(rng, 500, 20, 0.5) for _ in range(100)]
    rate = lambda **kw: np.mean([reality_check(r, n_boot=200, seed=s, **kw)["spa_p"] <= 0.05  # noqa: E731
                                 for s, r in enumerate(x)])
    assert rate(block=1) > 0.4 and rate() < 0.15  # redrawing single days calls luck an edge


def test_one_real_strategy_is_found_among_60():
    rng = np.random.default_rng(5)
    found = false = 0
    for s in range(60):
        r = rng.normal(size=(500, 60))
        r[:, 17] += 0.25  # t-value about 5.6
        out = reality_check(r, n_boot=300, seed=s)
        assert out["p_adj"].min() == out["spa_p"]
        kept = np.flatnonzero(out["p_adj"] <= 0.05)
        found += 17 in kept
        false += len(set(kept) - {17}) > 0
    assert found >= 57 and false <= 8


def test_bad_strategies_blunt_the_reality_check_but_not_the_spa():
    rng = np.random.default_rng(6)
    hits = {True: [], False: []}
    for s in range(100):
        r = rng.normal(size=(500, 60))
        r[:, 0] += 0.14  # t-value about 3
        r[:, 1:] -= 0.4
        for crowd in hits:
            out = reality_check(r if crowd else r[:, :1], n_boot=300, block=1, seed=s)
            hits[crowd].append([out[k] <= 0.05 for k in ("reality_check_p", "spa_upper_p", "spa_p", "spa_lower_p")])
    (rc, upper, spa, lower), (rc_1, _, spa_1, _) = np.mean(hits[True], axis=0), np.mean(hits[False], axis=0)
    assert rc_1 > 0.8 and spa_1 > 0.8  # alone, both find it
    assert rc < rc_1 - 0.25 and upper < spa_1 - 0.25
    assert spa > spa_1 - 0.05 and lower >= spa


def test_adjusted_p_values_are_the_stepwise_procedure():
    rng = np.random.default_rng(7)
    r = rng.normal(size=(500, 12)) @ (np.eye(12) + 0.3) + np.linspace(-0.1, 0.35, 12)
    r[:, 5] *= 4
    days = drawn_days(500, 3, 400, np.random.default_rng(0))
    t = r.mean(axis=0) / slow_se(r, 3)
    center = np.where(t < -math.sqrt(2 * math.log(math.log(500))), 0, r.mean(axis=0))
    luck = np.array([(r[d].mean(axis=0) - center) / slow_se(r[d], 3) for d in days])
    out = reality_check(r, n_boot=400, block=3)
    steps = {}
    for alpha in (0.02, 0.05, 0.2, 0.5):
        left, n = set(range(12)), 13
        steps[alpha] = 0
        while len(left) < n and left:  # test everybody against the best of those left, drop the winners, repeat
            n = len(left)
            best = luck[:, sorted(left)].max(axis=1)
            left -= {k for k in left if (np.sum(best >= t[k]) + 1) / 401 <= alpha}
            steps[alpha] += 1
        assert set(np.flatnonzero(out["p_adj"] <= alpha)) == set(range(12)) - left, alpha
    assert max(steps.values()) > 2  # it really took steps


def test_benchmark_and_a_trial_that_never_traded():
    rng = np.random.default_rng(8)
    r, market = rng.normal(0.02, 1, (400, 4)), rng.normal(0.02, 1, 400)
    r[:, 2] = 0
    a, b = reality_check(r, market, n_boot=200), reality_check(r - market[:, None], n_boot=200)
    assert np.array_equal(a.pop("p_adj"), b.pop("p_adj")) and a == b
    assert reality_check(r, n_boot=200)["p_adj"][2] == 1 and reality_check(-np.abs(r), n_boot=200)["spa_p"] == 1
    with pytest.raises(ValueError):
        reality_check(np.full((400, 2), np.nan))


def test_the_lab_reports_it(tmp_path, capsys):
    rng = np.random.default_rng(9)
    t, n = 400, 6
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (t, n)), axis=0))
    p = DailyPanel(np.arange(t, dtype=np.int64) * 86_400_000, ["BTCUSDT"] + [f"S{j}" for j in range(1, n)],
                   list("AAABBB"), price, price, np.ones((t, n), bool), np.zeros((t, n)), np.ones((t, n), bool),
                   np.zeros(t, bool), {})
    ahead = np.nan_to_num(np.sign(lab.hold_returns(p))) / n  # cheats: it knows the next day
    specs = [("cheat", {}, lambda p, ctx: ahead), ("lose", {}, lambda p, ctx: -ahead), ("flat", {}, lambda p, ctx: 0 * ahead)]
    rep = lab.run_trials(p, specs, start=0)
    cheat, lose, flat = rep["trials"]
    assert cheat["p_adj"] < 0.01 < 0.99 < lose["p_adj"] and flat["p_adj"] == 1 and math.isnan(flat["sharpe_se"])
    assert cheat["sharpe_se"] == pytest.approx(sharpe_se(rep["net"][:, 0]) * math.sqrt(365))
    print_report(rep, {})
    assert "after counting all of them: cheat" in capsys.readouterr().out
    save(rep, {}, {}, str(tmp_path), SimpleNamespace(since="x"))
    doc = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert doc["reality"] == rep["reality"] and doc["trials"][2]["sharpe_se"] is None


def test_one_slow_trial_does_not_set_the_block_for_a_crowd():
    rng = np.random.default_rng(0)
    r = np.column_stack([np.cumsum(rng.normal(size=600)) * 0.1, rng.normal(size=(600, 59))])
    assert reality_check(r, n_boot=100)["block"] < 5 < 20 < reality_check(r[:, :20], n_boot=100)["block"]
