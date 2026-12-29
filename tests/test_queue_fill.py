"""research.queue_fill: when a resting order's turn comes, on books small enough to count by hand."""
import numpy as np

from research.queue_fill import RULES, costs, orders, queue

BOOK = np.array([10, 20, 30, 40]), np.array([[100.0, 99.0]] * 4)


def fill(trades, size, ask=(101.0,) * 4, p=100.0, start=5, own=BOOK[1], way=1):
    t, x, q, hits = (np.array(v) for v in zip(*trades))
    return queue(t, way * x, q.astype(float), hits.astype(bool), BOOK[0], way * np.asarray(own), np.array([[s, 5.0] for s in size]), way * np.array(ask), way * p, start, 45)


def test_those_before_us_are_served_first():
    fifty = [50.0] * 4  # nobody leaves, whoever trades is replaced behind us
    assert fill([(12, 100.0, 30, 1)], fifty) == (np.inf, 100.0)  # 50 before us, 30 traded
    assert fill([(12, 100.0, 30, 1), (25, 100.0, 20, 1)], fifty)[0] == np.inf  # the last one before us, not us
    assert fill([(12, 100.0, 30, 1), (25, 100.0, 20, 1), (33, 100.0, 1, 1)], fifty)[0] == 33
    assert fill([(12, 100.0, 30, 1), (33, 99.0, 1, 1)], fifty)[0] == 33  # the price went through us


def test_a_shorter_level_shortens_the_line():
    assert fill([(25, 100.0, 11, 1)], [50.0, 10.0, 60.0, 60.0])[0] == 25  # at 20 only ten were left; those after stand behind us
    assert fill([(25, 100.0, 9, 1)], [50.0, 10.0, 60.0, 60.0])[0] == np.inf
    assert fill([(35, 100.0, 1, 1)], [50.0] * 4, own=[[100.0, 99.0]] * 2 + [[99.0, 98.0]] * 2)[0] == 35  # all of them left
    assert fill([(12, 101.0, 1, 0)], [50.0] * 4, own=[[103.0, 102.0]] * 4, ask=(104.0,) * 4)[0] == np.inf  # out of sight: not known, not filled


def test_the_other_side_is_already_there_or_comes():
    assert fill([(12, 101.0, 1, 0)], [50.0] * 4, ask=(99.5, 101, 101, 101)) == (10, 99.5)  # at once, at the better price
    assert fill([(12, 101.0, 1, 0)], [50.0] * 4, ask=(101, 101, 100.0, 101)) == (30, 100.0)
    assert fill([(12, 100.0, 1, 0)], [50.0] * 4)[0] == 12  # a buyer paid our price: a seller stood there


def test_a_sell_order_is_the_mirror():
    asks = [[100.0, 101.0]] * 4
    assert fill([(12, 100.0, 30, 1), (25, 100.0, 21, 1)], [50.0] * 4, own=asks, ask=(99.0,) * 4, way=-1)[0] == 25
    assert fill([(12, 100.0, 30, 1)], [50.0] * 4, own=asks, ask=(99.0,) * 4, way=-1)[0] == np.inf


def test_costs_of_a_walk():
    rng = np.random.default_rng(0)
    n = 40_000
    mid = 10_000 + np.cumsum(rng.choice([-1, 1], n) * (rng.random(n) < 0.05))
    sell = rng.random(n) < 0.5
    t, x, q = np.arange(n) * 10, np.where(sell, mid - 1.0, mid + 1.0), np.ones(n)
    at, m = t[::50], mid[::50]
    levels = np.arange(20)
    o = orders(t, x, q, sell, at, m[:, None] - 1.0 - levels, np.full((len(m), 20), 5.0), m[:, None] + 1.0 + levels, np.full((len(m), 20), 5.0))
    r = costs(o, 0)
    shares = [r[f"{k:g} bps"][0] for k in RULES]
    assert shares == sorted(shares, reverse=True) and shares[-1] < 1  # the harder the rule, the fewer
    assert 0 < o[:, 1].mean() < 1 and r["queue"][0] > r["5 bps"][0]
    assert abs(o[:, -1].mean()) < 1e-6  # a buy and a sell at every moment
