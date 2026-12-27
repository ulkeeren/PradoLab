import numpy as np
import pytest

from pradolab.activity import moves
from pradolab.backtest import compare


def test_losses_by_hand():
    assert compare.oos_r2([1, -1, 2], [0.5, -0.5, 1], 0) == pytest.approx(0.75) and compare.oos_r2([1, -1], [-1, 1], 0) == -3
    assert compare.oos_r2([1, np.nan], [1, 5]) == 1
    assert compare.pinball([-3, 1], -2, 0.05) == pytest.approx([0.95, 0.15])
    x = np.random.default_rng(0).standard_normal(20_000)
    assert min((-3, -2, -1.645, -1.2, 0), key=lambda q: compare.pinball(x, q, 0.05).mean()) == -1.645  # the true quantile loses least
    assert min((0.3, 0.7, 1, 1.4, 3), key=lambda v: compare.qlike(x ** 2, v).mean()) == 1  # and so does the true variance, seen only through x^2


def test_paired_sees_what_separate_errors_hide():
    rng = np.random.default_rng(1)
    market = rng.normal(0, 1, 1500)
    a, b = market + rng.normal(0.02, 0.1, 1500), market + rng.normal(0, 0.1, 1500)
    d, t, p = compare.paired(a, b)
    assert d == pytest.approx(0.02, abs=0.01) and t > 3 and p < 0.01
    assert abs(a.mean() - b.mean()) < 2 * a.std() / 1500 ** 0.5  # apart, the two error bars overlap


def test_sharpe_diff_keeps_its_level_and_finds_a_difference():
    rng = np.random.default_rng(2)
    wrong = 0
    for k in range(120):  # equal Sharpe ratios, one of them with twice the volatility, fat tails, half of the days shared
        m = rng.standard_t(5, 400)
        a, b = 0.1 + m + rng.standard_t(5, 400), 2 * (0.1 + m + rng.standard_t(5, 400))
        wrong += compare.sharpe_diff(a, b, 200, k)[1] <= 0.05
    assert wrong <= 14  # 6 expected; 14 or more would come up in one run of 500
    m = rng.normal(0, 1, 2000)
    d, p = compare.sharpe_diff(m + 0.1, m + rng.normal(0, 0.3, 2000), 500)
    assert d > 0.05 and p < 0.02


def test_discoveries_between_each_alone_and_none_wrong():
    p = [0.001, 0.012, 0.025, 0.04, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
    assert compare.discoveries(p, 0.10).sum() == 4  # 0.04 <= 0.10 x 4 / 10
    assert compare.discoveries(p[::-1], 0.10)[-4:].all() and not compare.discoveries([0.2, 0.9]).any()
    rng = np.random.default_rng(3)
    share = [found[80:].sum() / max(found.sum(), 1) for found in  # 80 with an edge, 320 without
             (compare.discoveries(np.r_[rng.beta(0.05, 5, 80), rng.random(320)], 0.10) for _ in range(200))]
    assert np.mean(share) < 0.10


def test_leverage_has_the_sign_of_the_world_it_was_made_in():
    rng = np.random.default_rng(4)
    for extra, seen in ((0.15, -1), (0.0, 0)):
        v, r = 1.0, np.empty(8000)
        for t in range(len(r)):
            r[t] = np.sqrt(v) * rng.standard_normal()
            v = 0.05 + (0.05 + extra * (r[t] < 0)) * r[t] ** 2 + (0.90 - extra / 2) * v
        slope, tv = moves.leverage(r)
        assert (slope < 0 and tv < -4) if seen else abs(tv) < 3


def test_jumps_are_in_the_variance_but_not_in_the_bipower():
    rng = np.random.default_rng(5)
    r, day = rng.normal(0, 0.01, 40_000), np.repeat(np.arange(200), 200)
    days, rv, smooth = moves.jumps(r, day)
    assert len(days) == 200 and rv.sum() == pytest.approx(4, rel=0.03) and smooth.sum() == pytest.approx(4, rel=0.03)
    r[100::200] += 0.1  # a leap a day, 0.01 on top of 0.02
    _, rv, smooth = moves.jumps(r, day)
    assert 1 - smooth.sum() / rv.sum() == pytest.approx(0.28, abs=0.04)


def test_spillover_goes_from_the_leader_to_the_follower():
    rng = np.random.default_rng(6)
    e, y = rng.standard_normal((5000, 3)), np.zeros((5000, 3))
    for t in range(1, 5000):
        y[t] = [0.5 * y[t - 1, 0] + e[t, 0], 0.3 * y[t - 1, 1] + 0.8 * y[t - 1, 0] + e[t, 1], 0.5 * y[t - 1, 2] + e[t, 2]]
    s = moves.spillover(y)
    assert s.sum(1) == pytest.approx([1, 1, 1]) and s[1, 0] > 0.3 and s[0, 1] < 0.02 and s[2, 2] > 0.98
    assert moves.spillover(y[:, [2, 1, 0]])[1, 2] == pytest.approx(s[1, 0])


def test_spreads_and_flow_by_hand():
    book_ts, mid = np.array([0, 1000, 11_000, 30_000]), np.array([100.0, 100.0, 100.05, 100.0])
    e, i, k = moves.spreads(np.array([1500, 25_000]), np.array([100.02, 1.0]), np.array([1.0, 1.0]), np.array([False, True]), book_ts, mid)
    assert (e, i, k) == pytest.approx((2, 5, -3))  # the taker paid 2 bps, the price then rose 5: the maker lost 3
    # 5 joined the bid; then the bid went up a step with 2; then the ask was eaten and stands higher with 7
    f = moves.flow_imbalance(np.array([10.0, 10, 11, 11]), np.array([3.0, 8, 2, 2]), np.array([12.0, 12, 12, 13]), np.array([4.0, 4, 4, 7]))
    assert f.tolist() == [0, 5, 2, 4]
