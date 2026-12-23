"""The rules of classics/meanrev.py on data where the right answer is known by hand (TG-59)."""
import numpy as np
import pytest

from pradolab.xs.classics import meanrev as mr
from pradolab.xs.panel import DailyPanel

DAY = 86_400_000


def panel(price, universe=None):
    price = np.asarray(price, dtype=float)
    t, n = price.shape
    uni = np.ones((t, n), dtype=bool) if universe is None else universe
    return DailyPanel(np.arange(t, dtype=np.int64) * DAY, [f"S{j}USDT" for j in range(n)], ["A"] * n, price, price,
                      np.ones((t, n), dtype=bool), np.zeros((t, n)), uni, np.zeros(t, dtype=bool), {})


def test_contrarian_buys_the_losers_by_how_much_they_lost():
    p = panel(np.ones((1, 4)), np.array([[True, True, True, False]]))
    w = mr.contrarian(p, {"r": np.array([[0.06, 0.0, -0.03, 0.5]])})  # mean of the universe +1%: +5, -1, -4 against it
    assert w[0] == pytest.approx([-1.0, 0.2, 0.8, 0.0])  # $1 short, $1 long


def test_half_life_of_a_known_process_and_of_a_random_walk():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.04, (366, 1500))
    ar = np.zeros_like(noise)
    for t in range(1, len(ar)):
        ar[t] = 0.9 * ar[t - 1] + noise[t]  # a tenth of the gap closes every day: ln 2 / 0.1 = 6.9 days
    half, tstat = mr.reversion(ar, 365)
    assert np.median(half[-1]) == pytest.approx(np.log(2) / 0.1, rel=0.1) and (tstat[-1] < mr.DF5).mean() > 0.99
    half, tstat = mr.reversion(np.cumsum(noise, axis=0), 365)
    assert 45 < np.nanmedian(half[-1]) < 65  # looks mean-reverting although it is not...
    assert 0.03 < (tstat[-1] < mr.DF5).mean() < 0.07  # ...which the test sees, at its 5%
    assert np.isnan(half[:365]).all()  # no fit before a full window


def test_zscore_uses_each_cell_s_own_lookback():
    y = np.array([[9.0, 1.0], [1.0, 1.0], [2.0, 4.0], [3.0, 5.0]])
    z = mr.zscore(y, np.array([3, 2]))
    assert z[3] == pytest.approx([1.0, np.sqrt(0.5)])  # (3 - 2) / 1 and (5 - 4.5) / 0.707
    assert np.isnan(z[1, 0]) and np.isnan(mr.zscore(np.where(y == 2, np.nan, y), 3)[3, 0])


def year_then(*later):
    """Two coins: 1, and one that wobbles by 0.1 around it for a year (2 sd = 0.2), then steps to each (row, value)."""
    b = 1 + 0.1 * np.where(np.arange(560) % 2, 1, -1.0)
    b[[0, 31]] = 1.0  # row 31 is the first formation day of 1 February 1971: the index base
    for row, value in ((396, 1.05), *later):
        b[row:] = value
    return np.column_stack([np.ones(560), b])


def february(p):
    """The trades of the formation of row 396, 1 February 1971: traded until row 577, past the end of the panel."""
    return [x for x in mr.distance_items(p, {}, 1) if x[0] == 396]


def test_distance_opens_at_two_sigma_and_closes_at_the_crossing():
    p = panel(year_then((406, 1.3), (411, 1.1), (416, 0.99), (426, 1.05)))
    (_, cols, s, _, share), = february(p)
    assert cols == [0, 1] and share == pytest.approx(1 / 6)
    assert np.flatnonzero(s).tolist() == list(range(10, 20)) and (s[10:20] == 1).all()  # long the cheap one, coin 0
    n, days, profit = mr.outcomes(p, february(p))["back"]
    assert (n, days) == (1, 10) and profit == pytest.approx((1 - 1.1 / 1.3) + (1 - 0.99 / 1.1))
    w = mr.distance(p, {}, n_pairs=1)
    assert np.isnan(w[407]).all() and np.isfinite(w[[406, 416]]).all()  # drifts between open and close


def test_a_trade_that_never_comes_back_is_closed_by_the_window_or_a_leaving_coin():
    p = panel(year_then((406, 1.3), (430, 2.0)))
    assert mr.outcomes(p, february(p))["open"][:2] == (1, 154)
    p.universe[500:, 1] = False
    n, days, profit = mr.outcomes(p, february(p))["left"]
    assert (n, days) == (1, 94) and profit == pytest.approx(1 - 2.0 / 1.3)
    longer = panel(np.vstack([p.close, np.repeat(p.close[-1:], 40, axis=0)]))
    assert mr.outcomes(longer, february(longer))["end"][:2] == (1, 577 - 406)


def test_pairs_are_the_closest_indices_of_the_past_year():
    rng = np.random.default_rng(2)
    r = rng.normal(0, 0.03, (420, 4))
    r[:, 2] = r[:, 0] + rng.normal(0, 0.002, 420)  # 0 and 2 move together until the formation ends
    r[396:, 2] = 0.2  # what happens later must not matter
    p = panel(np.exp(np.cumsum(r, axis=0)))
    assert mr.pairs(p, {})[-1][0] == 396 and mr.pairs(p, {})[-1][2][0] == (0, 2)


def test_kalman_follows_a_hedge_ratio_that_changes():
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.normal(0, 0.05, (1200, 1)), axis=0)
    y = np.where(np.arange(1200)[:, None] < 600, 0.5 * x, 1.5 * x - x[600]) + rng.normal(0, 0.01, (1200, 1))
    e, q, b = mr.kalman_filter(y, x)
    assert e[0] == y[0] and q[0] == pytest.approx(1e-3 + 1e-4 / (1 - 1e-4) * (x[0] ** 2 + 1))  # nothing known yet
    assert b[599, 0] == pytest.approx(0.5, abs=0.2) and b[-1, 0] == pytest.approx(1.5, abs=0.2)
    y[700] = np.nan
    e, _, b = mr.kalman_filter(y, x)
    assert e[700, 0] == 0 and b[700, 0] == b[699, 0] and np.isfinite(b).all()


def test_johansen_finds_the_hidden_combination():
    rng = np.random.default_rng(4)
    walks = np.cumsum(rng.normal(0, 0.03, (365, 2)), axis=0)
    spread = np.zeros(365)
    for t in range(1, 365):
        spread[t] = 0.8 * spread[t - 1] + rng.normal(0, 0.02)
    trace, v = mr.johansen(np.column_stack([walks, 0.6 * walks[:, 0] + 0.4 * walks[:, 1] + spread]))
    assert trace > mr.TRACE5 and v / v[2] == pytest.approx([-0.6, -0.4, 1.0], abs=0.1)
    passed = [mr.johansen(np.cumsum(rng.normal(0, 0.03, (365, 3)), axis=0))[0] > mr.TRACE5 for _ in range(500)]
    assert 0.05 < np.mean(passed) < 0.14  # unrelated walks without a drift: 9%, more than the 5% on the label
