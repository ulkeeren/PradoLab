import numpy as np
import pytest

from pradolab.backtest.engine import Market
from pradolab.backtest.etf import etf
from pradolab.backtest.multileg import backtest_legs

DT = 60_000


def grid(n):
    return np.arange(n, dtype=np.int64) * DT + DT - 1


def walk(n, seed, sd=0.01, p0=100.0):
    return p0 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, sd, n)))


def test_one_leg_at_weight_one_is_the_price_return():
    p = walk(200, 1)
    b = etf(grid(200), p[:, None], np.ones((200, 1)))
    assert b.value[0] == 1  # cash until the first fill, on the next row
    np.testing.assert_allclose(b.value[1:], p[1:] / p[1], rtol=1e-12)
    assert b.costs.sum() == 0 and b.rebalanced.sum() == 1


def test_rebalancing_costs_exactly_the_fee_on_the_traded_notional():
    n, fee, slip = 8, 5.0, 1.0
    p = np.tile([100.0, 50.0], (n, 1))  # flat prices: only costs move the value
    w = np.tile([0.5, 0.5], (n, 1))
    w[3:] = [0.2, -0.3]
    b = etf(grid(n), p, w, fee_bps=fee, slippage_bps=slip)
    c = (fee + slip) / 1e4
    assert b.value[1] == pytest.approx(1 - c * 1.0)  # bought $1 of notional
    v = b.value[3]
    traded = abs(0.2 * v - 0.5) + abs(-0.3 * v - 0.5)  # sized on the value before this row's costs
    assert b.costs[4] == pytest.approx(c * traded)
    assert b.value[4] == pytest.approx(v - c * traded)
    assert b.turnover == pytest.approx(1.0 + traded)
    np.testing.assert_allclose(b.value[4:], b.value[4])  # nothing else happens: holdings stay put
    np.testing.assert_allclose(b.weights[4], np.array([0.2, -0.3]) * v / b.value[4])  # sized before costs


@pytest.mark.parametrize("side,rate", [(1, 1e-3), (-1, 1e-3), (1, -1e-3)])
def test_funding_is_paid_by_longs_when_the_rate_is_positive(side, rate):
    t = grid(6)
    m = Market(funding_ts=np.array([t[3] - 1]), funding_rate=np.array([rate]), funding_mark=np.array([np.nan]),
               funding_known=True)
    p = np.full((6, 1), 100.0)
    b = etf(t, p, np.full((6, 1), float(side)), symbols=["A"], markets={"A": m})
    assert b.funding[3] == pytest.approx(side * rate)  # > 0 = paid; marked at the last price (mark unknown)
    assert b.value[3] == pytest.approx(1 - side * rate)
    assert b.value[2] == 1 and b.funding.sum() == b.funding[3]


def test_constant_weight_basket_rebalanced_every_row_earns_the_weighted_return():
    n = 300
    p = np.column_stack([walk(n, 2), walk(n, 3, 0.02, 30.0)])
    w = np.tile([0.6, 0.4], (n, 1))
    every = etf(grid(n), p, w, rebalance=np.ones(n, bool))
    r = p[1:] / p[:-1] - 1
    np.testing.assert_allclose(every.value[2:] / every.value[1:-1] - 1, r[1:] @ [0.6, 0.4], rtol=1e-10)
    once = etf(grid(n), p, w)  # default: re-set only when the target row changes, i.e. once
    np.testing.assert_allclose(once.value[1:], 0.6 * p[1:, 0] / p[1, 0] + 0.4 * p[1:, 1] / p[1, 1], rtol=1e-12)


def test_nan_prices_keep_the_holding_and_never_trade():
    p = np.array([[100.0, np.nan], [100, np.nan], [110, 20], [110, np.nan], [121, np.nan], [121, 30]])
    w = np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.25, 0.25], [0.25, 0.25], [0.25, 0.25]])
    b = etf(grid(6), p, w)
    assert b.holdings[1, 1] == 0 and b.holdings[2, 1] > 0  # B is listed on row 2: its target fills there
    np.testing.assert_allclose(b.holdings[4, 1], b.holdings[2, 1])  # NaN on the rebalance row: B is held
    assert b.holdings[4, 0] < b.holdings[2, 0]  # A was re-set on row 4
    assert b.holdings[5, 1] < b.holdings[4, 1]  # B trades at its next price
    assert np.isfinite(b.value).all()  # B is marked at its last price meanwhile


def test_matches_the_multi_leg_engine_up_to_its_cost_model():
    n = 400
    p = np.column_stack([walk(n, 4), walk(n, 5, 0.015, 20.0), walk(n, 6, 0.008, 3.0)])
    w = np.zeros((n, 3))
    for a, row in ((10, [0.4, -0.3, 0.1]), (120, [-0.2, 0.5, 0.0]), (250, [0.3, 0.3, -0.2]), (390, [0, 0, 0])):
        w[a:] = row
    t = grid(n)
    m = {s: Market(funding_ts=t[[50, 200]] + 1, funding_rate=np.array([3e-4, -2e-4]),
                   funding_mark=np.array([np.nan, np.nan]), funding_known=True) for s in "ABC"}
    for fee, slip in ((0.0, 0.0), (5.0, 1.0)):
        legs = backtest_legs(t, list("ABC"), p, w, fee_bps=fee, slippage_bps=slip, capital=1.0, markets=m)
        b = etf(t, p, w, fee_bps=fee, slippage_bps=slip, symbols=list("ABC"), markets=m)
        if not fee:
            np.testing.assert_allclose(b.value, legs.equity, rtol=1e-12)
        else:
            # multileg sizes new positions on the equity left after the row's closing fees (~6e-4 here), the ETF
            # trick on the value before costs: positions differ by that share, values by it times the later moves
            np.testing.assert_allclose(b.value, legs.equity, rtol=1e-4)
            assert b.costs.sum() == pytest.approx(sum(x["fees"] + x["slippage"] for x in legs.legs), rel=1e-3)
        # each settlement is ~1e-4 of the value and the positions differ by ~6e-4 of themselves with costs
        assert b.funding.sum() == pytest.approx(sum(x["funding"] for x in legs.legs), rel=1e-9, abs=1e-7 if fee else 1e-15)


def test_bad_shapes_are_refused():
    with pytest.raises(ValueError):
        etf(grid(3), np.ones((3, 2)), np.ones((3, 1)))
    with pytest.raises(ValueError):
        etf(grid(3)[::-1], np.ones((3, 1)), np.ones((3, 1)))


def test_a_pair_becomes_one_spread_series_inside_its_fold():
    from pradolab.backtest.etf import pair_baskets
    n = 30
    p = np.column_stack([walk(n, 7), walk(n, 8, 0.01, 40.0)])
    folds, cands = [(0, 10, 20)], [[(0, 1, 0.0, 0.5, 1.0, -5.0)]]  # i=0, j=1, beta 0.5
    value, wts, pairs = pair_baskets(grid(n), p, folds, cands, n_pairs=3)
    hi, hj = (1 / 1.5) / p[1, 0], -(0.5 / 1.5) / p[1, 1]  # bought on row 1 (the first row's target)
    np.testing.assert_allclose(value[1:20, 0], 1 + hi * (p[1:20, 0] - p[1, 0]) + hj * (p[1:20, 1] - p[1, 1]))
    assert value[0, 0] == 1 and np.isnan(value[20:, 0]).all() and pairs == [(0, 0, 1, 0.0, 0.5, 1.0)]
    np.testing.assert_allclose(wts[0, 0], [1 / 1.5, -0.5 / 1.5])  # the target where it is set ...
    np.testing.assert_allclose(wts[0, 5], [hi * p[5, 0], hj * p[5, 1]] / value[5, 0])  # ... drifted after
    assert not wts[0, 20:].any()


def test_a_residual_portfolio_is_re_hedged_only_where_asked():
    from pradolab.backtest.etf import residual_baskets
    n = 12
    p = np.column_stack([walk(n, 9), walk(n, 10), walk(n, 11)])
    hedge = np.zeros((n, 3, 3))
    hedge[2:] = np.random.default_rng(0).normal(0, 0.3, (n - 2, 3, 3))  # a new hedge every row from row 2
    rehedge = np.zeros((n, 3), bool)
    rehedge[6, 0] = True
    value, wts = residual_baskets(grid(n), p, hedge, rehedge)
    assert np.isnan(value[:2, 0]).all() and value[2, 0] == 1
    e0 = np.array([1.0, 0, 0])
    np.testing.assert_allclose(wts[0, 2], e0 - hedge[2][:, 0])
    np.testing.assert_allclose(wts[0, 6], e0 - hedge[6][:, 0])
    b = etf(grid(n)[2:], p[2:], np.vstack([np.tile(e0 - hedge[2][:, 0], (4, 1)), np.tile(e0 - hedge[6][:, 0], (6, 1))]))
    np.testing.assert_allclose(value[2:, 0], b.value)  # held between rows 2 and 6, whatever the hedge did


def test_with_fill_prices_the_basket_is_sized_on_prices_known_at_the_fill():
    n = 300
    p = np.column_stack([walk(n, 12), walk(n, 13, 0.015, 20.0)])
    fill = p * np.exp(np.random.default_rng(14).normal(0, 0.002, p.shape))  # first trade after each close
    w = np.zeros((n, 2))
    for a, row in ((10, [0.5, -0.3]), (100, [-0.4, 0.4]), (200, [0.2, 0.2])):
        w[a:] = row
    b = etf(grid(n), p, w, fill_price=fill)
    later = p.copy()
    later[101] *= 1.05  # the close after the fill of row 100's target: not known when it was sized
    c = etf(grid(n), later, w, fill_price=fill)
    np.testing.assert_array_equal(c.holdings[101], b.holdings[101])
    np.testing.assert_allclose(b.holdings[101] * fill[100], np.array([-0.4, 0.4]) * (
        b.holdings[100] @ fill[100] + (b.value[100] - b.holdings[100] @ p[100])), rtol=1e-12)  # cash + legs at the fill
    # multileg sizes on the next close instead (a small look-ahead): the two differ by the moves between fill and close
    legs = backtest_legs(grid(n), ["A", "B"], p, w, fee_bps=0, slippage_bps=0, capital=1.0, fill_price=fill)
    np.testing.assert_allclose(b.value, legs.equity, rtol=2e-3)


def test_pair_baskets_reset_at_each_entry_and_pay_funding():
    from pradolab.backtest.etf import pair_baskets
    n = 40
    t = grid(n)
    p = np.column_stack([walk(n, 15), walk(n, 16, 0.02, 40.0)])
    folds, cands = [(0, 10, 40)], [[(0, 1, 0.0, 0.8, 1.0, -5.0)]]
    resets = np.zeros((n, 1), bool)
    resets[[15, 30], 0] = True
    value, wts, _ = pair_baskets(t, p, folds, cands, 1, resets=resets)
    target = [1 / 1.8, -0.8 / 1.8]
    for r in (0, 15, 30):
        np.testing.assert_allclose(wts[0, r], target)  # what a position decided there buys
    assert not np.allclose(wts[0, 29], target)  # drifted in between
    m = Market(funding_ts=np.array([t[20] + 1]), funding_rate=np.array([1e-3]), funding_mark=np.array([np.nan]),
               funding_known=True)
    funded, _, _ = pair_baskets(t, p, folds, cands, 1, resets=resets, symbols=["A", "B"], markets={"A": m})
    paid = (1 / 1.8) * value[16, 0] / p[16, 0] * p[20, 0] * 1e-3  # long units (reset filled on row 16) x mark x rate
    assert funded[21, 0] == pytest.approx(value[21, 0] - paid, rel=1e-9)
