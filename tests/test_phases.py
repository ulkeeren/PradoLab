"""Regimes (pradolab/xs/phases.py, TG-74): nothing knows the future, dates settle when they say, the maths is right."""
import itertools

import numpy as np
import pytest

from pradolab.xs import lab, phases
from pradolab.xs.panel import DailyPanel

DAY = 86_400_000


def world(t=1300, n=8, seed=0, cut=None):
    """(panel, ctx) of coins that share a market with slow ups and downs; `cut` keeps the first rows only."""
    rng = np.random.default_rng(seed)
    drift = 0.012 * np.sign(np.sin(np.arange(t) / 60))
    r = (drift + rng.normal(0, 0.02, t))[:, None] + rng.normal(0, 0.02, (t, n))
    price = 100 * np.exp(np.cumsum(r, axis=0))
    volume = np.exp(rng.normal(18, 0.4, (t, n)))
    taker = volume * np.clip(0.5 + 3 * r + rng.normal(0, 0.05, (t, n)), 0.05, 0.95)
    hole = np.zeros(t, bool)
    hole[700] = True
    price[700] = np.nan
    k = slice(0, cut)
    p = DailyPanel(np.arange(t, dtype=np.int64)[k] * DAY, ["BTCUSDT"] + [f"S{j}USDT" for j in range(1, n)],
                   list("AABBCCDD")[:n], price[k], price[k], np.isfinite(price)[k], np.zeros((t, n))[k],
                   np.ones((t, n), bool)[k], hole[k], {})
    ctx = lab.context(p)
    ctx["ohlcv"] = {"open": price[k], "high": price[k] * 1.01, "low": price[k] * 0.99, "close": price[k], "volume": volume[k],
                    "taker_buy": taker[k], "trades": np.full((t, n), 1e4)[k]}
    return p, ctx


@pytest.fixture(scope="module")
def full():
    return world()


@pytest.mark.parametrize("name", phases.DETECTORS)
def test_no_detector_knows_the_future(full, name):
    cut = 1000
    a, b = phases.detect(*full, name)[:cut], phases.detect(*world(cut=cut), name)
    assert np.array_equal(a, b, equal_nan=True)
    seen = set(a[np.isfinite(a)])
    assert len(seen) >= 2 and seen <= {-1, -0.5, 0, 0.5, 1}


def test_a_swing_by_hand():
    c = np.array([100, 90, 100, 126, 150, 140, 110, 105, 120, 100, 141, 150.0])
    live, dated, final = phases.swings(c, 0.40, 0.30)
    # 126 = 90 x 1.4: a bull market is known at row 3 and began after the low of 90 at row 1; 105 = 150 x 0.7 ends it at row 7,
    # the bear began after the top at row 4; its low is 100 at row 9, and 141 is more than 40% above that
    assert live.tolist()[3:] == [1, 1, 1, 1, -1, -1, -1, 1, 1] and np.isnan(live[:3]).all()
    assert dated.tolist()[2:] == [1, 1, 1, -1, -1, -1, -1, -1, 1, 1] and np.isnan(dated[:2]).all()
    assert final.tolist()[2:] == [3, 3, 4, 7, 7, 7, 9, 9, 10, 11]


def test_a_date_is_open_until_the_close_that_settles_it_and_never_changes():
    c = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.05, 260)))
    live, dated, final = phases.swing_states(c)
    assert (final < len(c)).sum() > 100 and set(dated[np.isfinite(dated)]) == {-1, 0, 1}
    for t in range(60, len(c), 7):
        a, b, _ = phases.swing_states(c[:t + 1])
        assert np.array_equal(a, live[:t + 1], equal_nan=True)
        assert np.array_equal(b, np.where(final[:t + 1] <= t, dated[:t + 1], np.nan), equal_nan=True)


def test_a_new_state_counts_from_its_fifth_day():
    raw = [np.nan, 1, 1, 0, 1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0]
    assert phases.confirmed(raw).tolist()[1:] == [1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, 0]
    both = phases.confirmed(np.column_stack([raw, np.ones(15)]))
    assert np.array_equal(both[:, 0], phases.confirmed(raw), equal_nan=True) and (both[:, 1] == 1).all()


def test_neutral_after_a_fall_is_a_base_and_after_a_rise_a_top():
    assert phases.four_stages([np.nan, 0, 1, 0, 0, -1, 0, 1]).tolist()[1:] == [0, 1, 0.5, 0.5, -1, -0.5, 1]


def test_the_jump_model_finds_the_cheapest_path_and_its_live_state_uses_the_past_only():
    rng = np.random.default_rng(1)
    loss = phases._loss(rng.normal(size=(7, 2)), rng.normal(size=(3, 2)))
    for penalty in (0, 0.3, 1, 5):
        v = phases._forward(loss, penalty)
        cost = lambda s: sum(loss[t, k] for t, k in enumerate(s)) + penalty * np.count_nonzero(np.diff(s))  # noqa: E731
        best = min(cost(s) for s in itertools.product(range(3), repeat=7))
        assert min(v[-1]) == pytest.approx(best) and cost(phases._best_path(v, penalty)) == pytest.approx(best)
        for t in range(1, 7):
            assert v[t - 1] == phases._forward(loss[:t], penalty)[-1]


def test_the_jump_model_tells_a_rise_a_pause_and_a_fall_apart():
    rng = np.random.default_rng(5)
    truth = np.tile(np.repeat([1, 0, -1, 0], 150), 4)
    state = phases.jumps(100 * np.exp(np.cumsum(truth * 0.012 + rng.normal(0, 0.015, len(truth)))), 15.0)
    known = np.isfinite(state)
    assert known.sum() == len(truth) - phases.FIRST - 1
    assert np.mean(state[known] == truth[known]) > 2 / 3  # a month or more late at every turn...
    assert (state * truth)[known].min() == 0  # ...but it never takes a rise for a fall


def test_price_impact_is_the_slope_of_returns_on_net_buying():
    rng = np.random.default_rng(0)
    volume, flow = np.full(80, 1e9), rng.normal(0, 1e8, 80)
    got = phases.price_impact(3e-10 * flow + 0.001, volume, (volume + flow) / 2)
    assert got[-1] == pytest.approx(3e-10) and np.isnan(got[:20]).all()


def test_split_counts_phases_and_gives_each_state_its_own_sharpe():
    state = np.array([np.nan, 1, 1, 1, 0, 0, 1, 1, -1, -1.0])
    net = np.array([9, 0.01, 0.02, 0.03, 0, 0.01, 0.02, 0, -0.01, -0.03])
    got = phases.split(net, state)
    assert [(got[k]["days"], got[k]["phases"]) for k in (-1, 0, 1)] == [(2, 1), (2, 1), (5, 2)]
    x = net[state == 1]
    assert got[1]["sharpe"] == pytest.approx(x.mean() / x.std() * np.sqrt(365)) and got[1]["se"] > 0
    assert np.isnan(got[0]["se"])  # one phase says nothing about its error
    assert phases.episodes(state).tolist() == [-1, 0, 0, 0, 1, 1, 2, 2, 3, 3]


def test_delay_counts_the_days_until_the_live_state_agrees():
    dated = np.repeat([1.0, -1.0, 1.0], 10)
    live = np.r_[np.ones(14), -np.ones(16)]
    got = phases.delay(live, dated)
    assert (got["agree"], got["phases"], got["missed"]) == (16 / 30, 2, 1) and np.isnan(got["median_delay"])
    assert phases.delay(np.r_[live[:14], -np.ones(8), np.ones(8)], dated)["median_delay"] == 3  # 4 and 2 days


def test_a_random_chain_stays_as_long_and_as_often_in_each_state_but_not_at_the_same_time():
    state = np.r_[np.full(50, np.nan), np.tile(np.repeat([1.0, 0.0, -1.0], [60, 20, 40]), 200)]
    fake = phases.chain(state, np.random.default_rng(0))
    assert np.isnan(fake[:50]).all() and np.isfinite(fake[50:]).all()
    for s in (-1, 0, 1):
        assert np.mean(fake[50:] == s) == pytest.approx(np.mean(state[50:] == s), abs=0.05)
    assert phases.episodes(fake).max() == pytest.approx(600, rel=0.15)
    assert abs(np.corrcoef(fake[50:], state[50:])[0, 1]) < 0.1
