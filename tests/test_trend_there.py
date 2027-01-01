"""The rules and the regressions of research/trend_there.py (TG-95)."""
import numpy as np
import pytest

from pradolab.xs import turns
from pradolab.xs.markets import Markets
from research import trend_there as there


def closes(r):
    return np.cumprod(1 + r)


def test_history_and_own_by_hand():
    r = np.r_[np.full(600, 0.002), np.full(300, 0.001), np.full(300, -0.001)] + np.tile([1e-4, -1e-4], 600)
    h, o = there.history(closes(r), r), there.own(closes(r), r)
    assert np.isnan(h[:252]).all() and (h[252:] == 1).all()  # the mean of everything stays above zero
    assert np.isnan(o[:503]).all() and np.isfinite(o[503:]).all()
    assert (o[860:] == -1).all()  # a slower rise is no trend of its own
    assert turns.trend12(closes(r), r)[899] == 1
    t = 700
    assert o[t] == np.sign(r[t - 251:t + 1].mean() - r[:t + 1].mean())


def test_rules_know_nothing_of_the_future():
    r = np.random.default_rng(0).normal(0, 0.01, 1500)
    for fn in there.TRIALS.values():
        whole = fn(closes(r), r)
        np.testing.assert_array_equal(fn(closes(r)[:1000], r[:1000]), whole[:1000])


def test_band_goes_in_and_out_at_its_thresholds(monkeypatch):
    s = np.array([np.nan, 0.1, 0.3, 0.1, -0.1, -0.3, -0.1, 0.1, 0.3])
    monkeypatch.setattr(there, "score", lambda c, r: s)
    np.testing.assert_array_equal(there.band(0.2, -0.2)(s, s), [np.nan, 0, 1, 1, 1, -1, -1, -1, 1])
    np.testing.assert_array_equal(there.band(0.2, 0.0)(s, s), [np.nan, 0, 1, 1, 0, -1, -1, 0, 1])


def test_width_earns_most_on_the_process_it_is_made_for():
    cost, strength, days = 0.1, 0.35, 252
    best, v, a = there.width(cost, strength, days), 2 / days, strength / days ** 0.5
    s = np.zeros(400_000)
    step = np.random.default_rng(1).normal(0, v ** 0.5, len(s))
    for t in range(1, len(s)):
        s[t] = 0.999 * s[t - 1] + step[t]

    def earned(edge):
        side, x = 1.0, np.empty(len(s))
        for t, now in enumerate(s):
            side = 1.0 if now > edge else -1.0 if now < -edge else side
            x[t] = side
        return (a * x * s).mean() - cost * np.abs(np.diff(x)).mean()

    assert earned(best) > max(earned(best / 3), earned(best * 2.5))
    assert there.width(8 * cost) == pytest.approx(2 * there.width(cost))


def test_pooled_regression_against_least_squares():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 3)) + [0, 1, 2]
    y = 0.1 * x + rng.normal(size=x.shape) + [0, 3, 0]
    y[:50, 2] = np.nan
    ok = np.isfinite(y)
    dummies = np.broadcast_to(np.eye(3), (200, 3, 3))[ok]
    for own_mean, constant in ((False, np.ones((ok.sum(), 1))), (True, dummies)):
        a = np.column_stack([x[ok], constant])
        beta, rest = np.linalg.lstsq(a, y[ok], rcond=None)[:2]
        t = beta[0] / np.sqrt(rest[0] / (len(a) - a.shape[1]) * np.linalg.inv(a.T @ a)[0, 0])
        assert there.pooled(y, x, own_mean)[:2] == pytest.approx((beta[0], t))


def test_pairs_line_up():
    before, u = np.full((30, 1), 2.0), np.arange(30.0)[:, None]
    u[0] = np.nan
    y, x = there.pairs(u, before, False)
    assert np.isnan(x[:12]).all() and x[12, 0] == sum(range(1, 13)) and y[12, 0] == 13  # months 1 to 12 forecast month 13


def test_the_printed_critical_value_follows_the_t_value():
    """Redrawn with the slope left in, the critical value stands above the t-value even where the trend is beyond doubt."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(300, 5))
    y = 0.4 * x + rng.normal(size=x.shape)
    t = there.pooled(y, x, True)[1]
    printed = np.quantile([there.pooled(*there.again(y, x, rng), True)[1] for _ in range(200)], 0.975)
    assert t > 10 and printed > t


def test_cut_keeps_the_years_and_the_markets_in_them():
    day = np.arange(6000) * 86_400_000  # since 1970
    r = np.zeros((6000, 2))
    r[:4900, 1] = np.nan  # from June 1983 on
    m = Markets(np.array(["a", "b"]), np.array(["gold", "gold"]), day, r, r, r)
    part = there.cut(m, 1975, 1984)
    assert part.name.tolist() == ["a", "b"] and len(part.day) == len(part.r) == 3653
    assert there.cut(m, 1975, 1983).name.tolist() == ["a"]
