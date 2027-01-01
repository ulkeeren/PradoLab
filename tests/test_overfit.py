import math

import numpy as np
import pytest

from pradolab.backtest.overfit import deflate_all, deflated_sharpe, expected_max_sharpe, psr, purged_kfold, pbo


def test_dsr_matches_the_paper_example():
    # Bailey & López de Prado (2014): annual SR 2.5 over 5 years of daily returns, skew -3, kurtosis 10,
    # 100 trials whose annual Sharpe ratios have variance 0.5
    sr0 = expected_max_sharpe(100, 0.5 / 250)
    assert sr0 == pytest.approx(0.1132, abs=1e-4)
    assert psr(2.5 / math.sqrt(250), 1250, -3, 10, sr0) == pytest.approx(0.9004, abs=1e-3)


def test_dsr_falls_as_trials_grow_and_one_trial_is_the_psr():
    z = np.random.default_rng(0).normal(0, 1, 1000)
    r = (z - z.mean()) / z.std(ddof=1) + 0.08  # per-period Sharpe exactly 0.08
    d = [deflated_sharpe(r, n) for n in (1, 10, 100, 1000)]
    assert all(a > b for a, b in zip(d, d[1:]))
    assert d[0] > 0.9 and d[-1] < 0.5
    sr = r.mean() / r.std(ddof=1)
    assert d[0] == pytest.approx(psr(sr, 1000, *[float(np.mean(((r - r.mean()) / r.std()) ** p)) for p in (3, 4)]))
    assert psr(0.1, 500, skew=-2, kurt=10) < psr(0.1, 500)  # fat left tail: less sure
    assert math.isnan(deflated_sharpe(np.zeros(100)))


def test_deflate_all_uses_every_column_as_a_trial():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 1, (500, 20))
    r[:, 0] += 0.3
    d = deflate_all(r)
    assert d.shape == (20,) and d[0] == d.max()
    assert deflate_all(r, n_trials=2)[0] > d[0]  # fewer effective trials, less deflation


def test_pbo_is_about_half_for_noise():
    vals = [pbo(np.random.default_rng(seed).normal(0, 1, (1600, 20))) for seed in range(5)]
    assert 0.35 < np.mean(vals) < 0.65


def test_pbo_is_near_zero_for_a_real_edge():
    r = np.random.default_rng(2).normal(0, 1, (1600, 20))
    r[:, 7] += 0.15
    assert pbo(r) < 0.05


def test_pbo_needs_two_trials_and_enough_rows():
    rng = np.random.default_rng(3)
    assert math.isnan(pbo(rng.normal(size=(1000, 1))))
    assert math.isnan(pbo(rng.normal(size=(20, 5))))
    assert 0 <= pbo(rng.normal(size=(40, 5)), blocks=4) <= 1


def test_purged_kfold_by_hand():
    t0 = np.arange(10)
    folds = purged_kfold(t0, t0 + 2, k=5, embargo=1)
    assert [list(test) for _, test in folds] == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    # fold 0 labels span [0, 3]: anything starting by 3 + 1 (embargo) is out
    assert list(folds[0][0]) == [5, 6, 7, 8, 9]
    # fold 2 labels span [4, 7]: before it only labels ending before 4, after it only starts after 8
    assert list(folds[2][0]) == [0, 1, 9]
    assert list(folds[4][0]) == [0, 1, 2, 3, 4, 5]


def test_purged_kfold_never_leaks():
    rng = np.random.default_rng(4)
    t0 = np.sort(rng.integers(0, 10_000, 500))
    t1 = t0 + rng.integers(0, 200, 500)
    embargo = 50
    folds = purged_kfold(t0, t1, k=6, embargo=embargo)
    assert np.array_equal(np.concatenate([test for _, test in folds]), np.arange(500))
    for train, test in folds:
        assert len(train) and not np.intersect1d(train, test).size
        end = t1[test].max()
        for i in train:  # no train label window overlaps a test one, none starts inside the embargo
            assert not np.any((t0[i] <= t1[test]) & (t1[i] >= t0[test]))
            assert not end < t0[i] <= end + embargo


def test_purged_kfold_rejects_unsorted_or_reversed_windows():
    with pytest.raises(ValueError):
        purged_kfold([0, 2, 1], [1, 3, 2], k=2)
    with pytest.raises(ValueError):
        purged_kfold([0, 1, 2], [1, 0, 3], k=2)
    with pytest.raises(ValueError):
        purged_kfold([0, 1, 2], [1, 2, 3], k=4)


def test_rules_that_surely_lose_do_not_raise_the_hurdle_of_luck_alone():
    rng = np.random.default_rng(3)
    r = rng.normal(0, 0.01, (1500, 12))
    r[:, 0] += 0.0011  # one that works
    before = deflate_all(r, noise=True)[0]
    r[:, 6:] -= 0.004  # six that only pay costs
    assert before > 0.95 and deflate_all(r, noise=True)[0] == before and deflate_all(r)[0] < 0.5
