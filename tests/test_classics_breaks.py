"""Structural breaks and entropy (pradolab/xs/classics/breaks.py) against slow versions and strings made by hand (TG-66)."""
import numpy as np
import pytest

from pradolab.xs.classics import breaks
from test_classics import market

nan = np.nan


def walk(n, seed=0, cols=1, sd=0.03):
    return np.exp(np.cumsum(np.random.default_rng(seed).normal(0, sd, (n, cols)), axis=0))


def t_value(target, *regressors):
    """The t-value of the first regressor in an ordinary regression."""
    a = np.column_stack(regressors)
    coef, rss = np.linalg.lstsq(a, target, rcond=None)[:2]
    return coef[0] / np.sqrt(np.linalg.inv(a.T @ a)[0, 0] * rss[0] / (len(a) - a.shape[1]))


def test_sadf_is_the_best_t_value_of_the_plain_regressions_on_every_window():
    close, n = walk(80), 60
    y, stat = np.log(close[:, 0]), breaks.sadf(close, n)[:, 0]
    d = np.diff(y)
    slow = [max(t_value(d[t - m:t], y[t - m:t], np.ones(m), d[t - m - 1:t - 1])
                for m in range(breaks.min_window(n), n + 1)) for t in range(61, 80)]
    assert np.isnan(stat[:61]).all() and np.allclose(stat[61:], slow, rtol=1e-6)


def test_chow_df_is_the_best_t_value_of_a_root_that_only_exists_after_some_day():
    close, n = walk(80, 1), 60
    y, stat, short = np.log(close[:, 0]), breaks.chow_df(close, n)[:, 0], breaks.min_window(n)
    slow = []
    for t in range(60, 80):
        x, d = y[t - n:t] - y[t - n], np.diff(y[t - n:t + 1])
        after = [np.arange(n) >= n - m for m in range(short, n - short + 1)]
        fits = [(d[k] @ x[k] / (x[k] @ x[k]), k) for k in after]
        slow.append(max(b * np.sqrt(x[k] @ x[k] / (((d - b * x * k) ** 2).sum() / (n - 2))) for b, k in fits))
    assert np.isnan(stat[:60]).all() and np.allclose(stat[60:], slow, rtol=1e-6)


def test_cusum_of_a_steady_climb_is_known():
    close = np.exp(0.01 * np.arange(20.0))[:, None]
    # every m: move 0.01 m over volatility 0.01 x sqrt(m), so S(m) = sqrt(m), and 16 days are the furthest out
    excess = breaks.cusum(close, 16)
    assert np.isnan(excess[:16]).all() and np.allclose(excess[16:], 4 - np.sqrt(4.6 + np.log(16)))
    assert (breaks._cusum(close, 16)[1][16:] == 1).all() and (breaks._cusum(1 / close, 16)[1][16:] == -1).all()


@pytest.mark.parametrize("test", ["sadf", "chow_df"])
def test_a_break_test_fires_on_one_random_walk_in_twenty_and_on_a_bubble_either_way(test):
    crit = breaks.critical_value(test, 128)
    stat = breaks.TESTS[test](walk(130, 5, 3000), 128)[0][-1]
    assert abs((stat > crit).mean() - 0.05) < 0.015
    up = np.cumsum(np.random.default_rng(2).normal(0, 0.01, 130)) + 0.02 * 1.06 ** np.maximum(np.arange(130) - 70, 0)
    stat, side = breaks.TESTS[test](np.exp(np.column_stack([up, -up])), 128)
    assert (stat[-1] > crit).all() and side[-1].tolist() == [1, -1]


def test_a_gap_or_a_constant_price_has_no_statistic_and_the_mask_only_skips_cells():
    close = walk(300, 3, 3)
    close[100, 1], close[:, 2] = nan, 5.0
    mask = np.zeros(close.shape, dtype=bool)
    mask[250:, :2] = True
    for fn in (breaks.sadf, breaks.chow_df, breaks.cusum):
        full, part = fn(close, 64), fn(close, 64, mask)
        assert np.isfinite(full[70:, 0]).all() and np.isnan(full[100:164, 1]).all() and np.isfinite(full[167:, 1]).all()
        assert not np.isfinite(full[:, 2]).any()
        assert np.array_equal(part, np.where(mask, full, nan), equal_nan=True)


def test_a_regime_lasts_a_few_days_at_least_and_is_faded_once_it_ended():
    stat = np.array([0, 3, 0, 0, 0, 3, 3, 3, 3, 0, 3, 0, nan, 0.0])[:, None]
    side = np.array([1, 1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, 1.0])[:, None]
    s = breaks.spells(stat, side, 2.0, min_days=3)
    #  day 1 starts one that must last until day 3; days 5-8 short; day 10 turns long; day 12 has no statistic
    assert s[:, 0].tolist() == [0, 1, 1, 1, 0, -1, -1, -1, -1, 0, 1, 1, 0, 0]
    assert breaks.after(s, 1)[:, 0].tolist() == [0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, -1, 0]


def string(bits):
    return np.array([0.01 if b == "1" else -0.01 for b in bits])[:, None]


def test_plug_in_entropy_of_strings_we_can_count():
    assert breaks.plug_in(string("1" * 20), 20)[-1, 0] == 0
    # 01010...: 17 words of length 4, 0101 and 1010 in turn, 9 and 8 times
    h = -(9 / 17 * np.log2(9 / 17) + 8 / 17 * np.log2(8 / 17)) / 4
    assert breaks.plug_in(string("01" * 10), 20)[-1, 0] == pytest.approx(h)


def test_lempel_ziv_phrases():
    assert breaks.phrases("1011010100010") == 7  # 1, 0, 11, 01, 010, 00, 10 (Cover & Thomas)
    assert breaks.phrases("1111111") == 3  # 1, 11, 111, and 1 again
    assert breaks.lempel_ziv(string("1011010100010"), 13)[-1, 0] == pytest.approx(7 * np.log2(7) / 13)


def test_kontoyiannis_matches_a_search_by_hand():
    s = "".join(np.random.default_rng(4).choice(["0", "1"], 60, p=[0.3, 0.7]))
    n, t = 8, 55

    def length(i):  # 1 + the longest suffix of s[:i + 1] that also ends 1 to n days earlier
        return 1 + max(sum(1 for m in range(1, n + 1) if s[i - m + 1:i + 1] == s[i - d - m + 1:i - d + 1])
                       for d in range(1, n + 1))

    slow = np.mean([np.log2(n) / length(i) for i in range(t - n + 1, t + 1)])
    assert breaks.kontoyiannis(string(s), 2 * n)[t, 0] == pytest.approx(slow)


@pytest.mark.parametrize("name", breaks.ENTROPIES)
def test_entropy_ranks_a_coin_toss_above_a_habit_above_a_constant_and_skips_gaps(name):
    rng = np.random.default_rng(6)
    toss, habit = rng.normal(size=600), np.empty(600)
    habit[0] = 1
    for i in range(1, 600):
        habit[i] = habit[i - 1] * (1 if rng.random() < 0.9 else -1)  # nine days in ten like the day before
    r = np.column_stack([toss, habit, np.ones(600), toss])
    r[400, 3] = nan
    h = breaks.ENTROPIES[name](r, 256)
    assert np.isnan(h[:255]).all() and (h[255:, 0] > h[255:, 1]).all() and (h[255:, 1] > h[255:, 2]).all()
    on_a_coin = {"plug_in": 0.98, "lempel_ziv": 1.33, "kontoyiannis": 0.87}  # 1 bit, plus what 256 days do to each
    assert abs(h[255:, 0].mean() - on_a_coin[name]) < 0.05
    assert np.isnan(h[400:, 3]).all() and np.isfinite(h[255:400, 3]).all()


def test_the_low_entropy_coins_are_picked_at_the_month_start_only():
    p, _ = market()
    low = breaks.low_entropy(p, "plug_in")
    month = p.day.astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    changed = np.flatnonzero((np.diff(low.astype(int), axis=0) != 0).any(axis=1)) + 1
    assert len(changed) and (month[changed] != month[changed - 1]).all()
    picked = low.sum(axis=1)[300:]
    assert (picked >= 5).all() and (picked <= 8).all()  # half of 10 to 12 coins, ties included
