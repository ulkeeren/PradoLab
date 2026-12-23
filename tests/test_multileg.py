import math

import numpy as np
import pytest
from test_backtest import EX, T0, make_bars, random_walk, trade

from pradolab.backtest.engine import Market, backtest
from pradolab.backtest.multileg import backtest_legs, grid_prices
from pradolab.backtest.strategies import STRATEGIES
from pradolab.record.wal import WalWriter

DT = 60_000


def grid(n):
    return np.arange(n, dtype=np.int64) * DT + DT - 1  # last ms of each minute


def run(prices, weights, **kw):
    p = np.column_stack(prices).astype(float)
    w = np.broadcast_to(np.asarray(weights, dtype=float), p.shape)
    kw = {"fee_bps": 0.0, "slippage_bps": 0.0, "capital": 10_000.0, **kw}
    return backtest_legs(grid(len(p)), ["A", "B"][:p.shape[1]], p, w, **kw)


# --- single-leg regression: the engine the multi-leg one sits next to keeps its results ----------------------------

GOLDEN = {  # (final_equity, trades, fees, liquidations) for: defaults; 10x isolated size 0.5; 10x cross fill at close
    "bollinger": [(9144.130071, 19, 193.366921, 0), (3636.325347, 20, 885.350179, 3), (0.0, 7, 906.888175, 1)],
    "donchian": [(8733.422169, 24, 223.077733, 0), (3393.924918, 24, 677.721207, 0), (464.453639, 24, 674.086089, 0)],
    "ema_cross": [(10930.13391, 18, 192.254496, 0), (9770.784008, 18, 960.120596, 0), (3558.444113, 18, 1542.45564, 0)],
    "macd": [(7481.373378, 51, 410.076881, 0), (1461.624673, 51, 846.49316, 0), (69.333209, 51, 731.591306, 0)],
    "rsi": [(8055.742318, 4, 42.405539, 0), (2302.702843, 4, 125.032083, 2), (0.0, 2, 153.432137, 1)],
    "sma_cross": [(12989.321979, 22, 236.929302, 0), (21226.326392, 22, 1294.256034, 0),
                  (17181.973147, 22, 2399.159748, 0)],
    "zscore": [(8718.455302, 11, 105.227404, 0), (3487.269998, 11, 344.215279, 2), (0.0, 4, 387.11042, 1)],
}
CONFIGS = [{}, {"leverage": 10, "size": 0.5, "margin": "isolated"}, {"leverage": 10, "margin": "cross", "execution": "close"}]


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_single_leg_results_are_unchanged(name):
    bars = random_walk()
    pos = STRATEGIES[name].run(bars).position
    for cfg, (equity, trades, fees, liqs) in zip(CONFIGS, GOLDEN[name]):
        m = backtest(bars, pos, **cfg).metrics
        assert m["final_equity"] == pytest.approx(equity, abs=1e-5)
        assert (m["trades"], m["liquidations"]) == (trades, liqs) and m["fees"] == pytest.approx(fees, abs=1e-5)


@pytest.mark.parametrize("cfg", [{}, {"leverage": 10, "size": 0.5, "margin": "isolated"}, {"leverage": 10}])
@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_one_leg_equals_the_single_leg_engine(name, cfg):
    """Bars whose open is the close: the single-leg engine's next-open fill is then the panel's next price."""
    close = random_walk().close
    bars = make_bars(close)
    size = cfg.get("size", 1.0)
    pos = STRATEGIES[name].run(bars).position
    one = backtest(bars, pos, **cfg)
    legs = backtest_legs(bars.t_close, ["X"], close[:, None], (pos * size)[:, None],
                         leverage=cfg.get("leverage", 1.0), margin=cfg.get("margin", "cross"))
    np.testing.assert_allclose(legs.equity, one.equity, rtol=1e-9, atol=1e-6)
    np.testing.assert_array_equal(legs.position[:, 0], one.position)
    for key in ("fees", "slippage", "turnover", "liquidations"):
        assert legs.metrics[key] == pytest.approx(one.metrics[key], rel=1e-9, abs=1e-6), key


# --- multi-leg -----------------------------------------------------------------------------------------------------

def test_hedged_pair_moves_offset():
    path = [100, 100, 110, 120, 90, 100]
    res = run([path, path], [0.5, -0.5], leverage=3)
    np.testing.assert_allclose(res.equity, 10_000)
    m = res.metrics
    assert m["net_exposure"] == pytest.approx(0, abs=1e-12) and m["max_gross_exposure"] == pytest.approx(3 * 1.2)
    a, b = res.legs
    assert a["pnl"] == pytest.approx(0) and b["pnl"] == pytest.approx(0)  # 150 units each, back to 100
    np.testing.assert_allclose(res.pnl[:, 0], 150 * (np.array(path) - 100) * [0, 1, 1, 1, 1, 1])
    np.testing.assert_allclose(res.pnl.sum(axis=1), 0, atol=1e-9)


def test_fees_and_slippage_on_both_legs():
    flat = [100.0] * 5
    res = run([flat, flat], [[0.5, -0.5], [0.5, -0.5], [0, 0], [0, 0], [0, 0]], fee_bps=10, slippage_bps=10,
              capital=1000)
    a, b = res.legs  # 5 units each way: fees 5 * (100.1 + 99.9) * 0.001, slippage 5 * 100 * 0.001 * 2
    for leg in (a, b):
        assert leg["fees"] == pytest.approx(1.0) and leg["slippage"] == pytest.approx(1.0)
        assert leg["pnl"] == pytest.approx(-2.0) and leg["turnover"] == pytest.approx(1.0)
    assert res.equity[-1] == pytest.approx(996) and res.metrics["costs"] == pytest.approx(4)
    assert res.position[:, 0].tolist() == [0, 0.5, 0.5, 0, 0] and res.position[:, 1].tolist() == [0, -0.5, -0.5, 0, 0]


def test_funding_is_paid_per_leg():
    flat = [100.0] * 4
    a, b = Market(funding_known=True), Market(funding_known=True)
    a.funding_ts, a.funding_rate, a.funding_mark = np.array([0, DT, 2 * DT]), np.array([0.1, 0.1, 1e-4]), np.array(
        [100.0, 100, 100])  # the first two settle while flat: before the first bar, and before the first fill
    b.funding_ts, b.funding_rate, b.funding_mark = np.array([2 * DT]), np.array([2e-4]), np.array([math.nan])
    res = run([flat, flat], [0.5, -0.5], capital=1000, markets={"A": a, "B": b})
    la, lb = res.legs  # 5 units each; B's settlement has no mark price, so its last price is used
    assert la["funding"] == pytest.approx(5 * 100 * 1e-4) and lb["funding"] == pytest.approx(-5 * 100 * 2e-4)
    assert res.equity.tolist() == pytest.approx([1000, 1000, 1000.05, 1000.05])
    assert res.metrics["funding"] == pytest.approx(-0.05) and res.pnl[-1].tolist() == pytest.approx([-0.05, 0.1])


def test_untradable_legs_wait_and_are_marked_at_their_last_price():
    nan = math.nan
    a = [100, 100, 100, nan, 120]  # untradable at bar 3: the exit decided at bar 2 waits for bar 4
    b = [nan, nan, 50, 50, 55]  # listed at bar 2: its entry waits until then and is sized on the equity there
    res = run([a, b], [[0.5, -0.5], [0.5, -0.5], [0, -0.5], [0, -0.5], [0, -0.5]], capital=1000)
    assert res.position[:, 0].tolist() == [0, 0.5, 0.5, 0.5, 0] and res.position[:, 1].tolist() == [0, 0, -0.5, -0.5, -0.5]
    assert res.equity.tolist() == pytest.approx([1000, 1000, 1000, 1000, 1050])
    assert [leg["pnl"] for leg in res.legs] == pytest.approx([100, -50])


def test_weights_beyond_the_account_are_refused():
    with pytest.raises(ValueError, match="at most 1"):
        run([[100.0] * 3, [100.0] * 3], [0.7, -0.7])


# --- liquidation: the control question -----------------------------------------------------------------------------

def test_isolated_liquidates_one_leg_and_leaves_the_other_naked():
    """Both legs rise 30%: the short loses what the long makes. Cross margin nets the two; isolated margin lets the
    short's own margin (1/5 of its notional) run out, closes it, and the long stays open unhedged."""
    path = [100, 100, 130, 100]
    cross = run([path, path], [0.5, -0.5], leverage=5)
    iso = run([path, path], [0.5, -0.5], leverage=5, margin="isolated")
    np.testing.assert_allclose(cross.equity, 10_000)
    assert cross.metrics["liquidations"] == 0
    assert [leg["liquidations"] for leg in iso.legs] == [0, 1]
    assert iso.position[-1].tolist() == [2.5, 0.0]  # the long is still held
    assert iso.legs[1]["pnl"] == pytest.approx(-5000)  # its 5,000 margin is gone
    assert iso.equity.tolist() == pytest.approx([10_000, 10_000, 12_500, 5_000])  # then the naked long gives back


def test_cross_puts_the_whole_account_behind_every_leg():
    """Both legs go wrong. Isolated loses each leg's margin and keeps the cash not put up; cross survives the first
    move on that cash, then the whole account goes when equity reaches the total maintenance margin."""
    a, b = [100, 100, 80, 60], [100, 100, 120, 140]
    cross = run([a, b], [0.25, -0.25], leverage=5)
    iso = run([a, b], [0.25, -0.25], leverage=5, margin="isolated")
    assert iso.equity.tolist() == pytest.approx([10_000, 10_000, 5_000, 5_000])
    assert [leg["liquidations"] for leg in iso.legs] == [1, 1] and not iso.metrics["ruined"]
    assert cross.equity.tolist() == pytest.approx([10_000, 10_000, 5_000, 0])
    assert [leg["liquidations"] for leg in cross.legs] == [1, 1] and cross.metrics["ruined"]
    assert cross.pnl[-1].sum() == pytest.approx(-10_000)


def test_metrics_include_psr_and_exposure():
    rng = np.random.default_rng(3)
    p = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, 2)), axis=0))
    res = run([p[:, 0], p[:, 1]], [0.5, -0.5], fee_bps=5, slippage_bps=1)
    m = res.metrics
    assert 0 <= m["psr"] <= 1 and "dsr" not in m and math.isfinite(m["sharpe"])  # one trial: deflate in the caller
    assert m["total_return"] == pytest.approx(res.equity[-1] / 10_000 - 1)
    assert m["fees"] == pytest.approx(sum(leg["fees"] for leg in res.legs))
    assert res.pnl[-1].sum() == pytest.approx(res.equity[-1] - 10_000)
    assert 0.5 < m["gross_exposure"] < 1.5 and m["bars"] == 300


def test_grid_prices_puts_each_symbol_on_one_minute_grid(tmp_path):
    m = 60_000  # a time bar closes when the next interval's first trade arrives, so the last minute has no bar
    rows = [trade("A", i, T0 + k * m + 5, price=100.0 + k) for i, k in enumerate([0, 1, 3, 4])]
    rows += [trade("B", i, T0 + k * m + 7, price=50.0 + k) for i, k in enumerate([1, 2, 4])]
    WalWriter(tmp_path, EX, fsync=False).write(rows)
    t, price = grid_prices(tmp_path, EX, ["A", "B"], None, None, 60)
    assert t.tolist() == [T0 + k * m + m - 1 for k in range(4)]
    np.testing.assert_array_equal(price, [[100, np.nan], [101, 51], [np.nan, 52], [103, np.nan]])


# --- margin at the fill, stale prices, row-wise resizing (TG-6 review) --------------------------------------------

BRACKETS = [{"cap": 5_000, "mmr": 0.01, "cum": 0.0, "max_leverage": 50},
            {"cap": 20_000, "mmr": 0.025, "cum": 75.0, "max_leverage": 20},
            {"cap": 100_000, "mmr": 0.05, "cum": 575.0, "max_leverage": 10}]


def test_isolated_legs_cannot_borrow_another_legs_unrealised_profit():
    """A opens at 5x isolated and rises 40%, then B is added. B and A's top-up may only use the free wallet (5,000),
    not A's profit, which stays locked in A until realised: both are cut to it, and when both legs are liquidated the
    account ends at 0 with the per-leg PnL adding up."""
    a, b = [100, 100, 140, 140, 80], [100, 100, 100, 100, 125]
    res = run([a, b], [[0.5, 0], [0.5, 0], [0.5, -0.5], [0.5, -0.5], [0.5, -0.5]], leverage=5, margin="isolated")
    f = 5000 / 13000  # free wallet / margin wanted (A +3,000 to reach 50,000 notional, B 10,000)
    assert [leg["orders_capped"] for leg in res.legs] == [1, 1]
    assert [leg["liquidations"] for leg in res.legs] == [1, 1]
    assert res.legs[1]["pnl"] == pytest.approx(-10_000 * f)  # B loses its margin and no more
    assert res.legs[0]["pnl"] == pytest.approx(-(5000 + 3000 * f))  # A its margin, and its locked profit with it
    assert res.equity[-1] == pytest.approx(0, abs=1e-6) and res.metrics["ruined"]
    np.testing.assert_allclose(res.pnl.sum(axis=1), res.equity - 10_000, atol=1e-6)


def test_cross_check_waits_while_a_held_leg_has_no_price():
    """B has no price at bar 2. Marking it at its old price while A is marked fresh shows an 18% loss on 10x that is
    not there (both fell). The check waits for a bar where every held leg is priced; the stale bar is flagged."""
    res = run([[100, 100, 82, 82], [100, 100, math.nan, 82]], [0.5, -0.5], leverage=10)
    assert res.metrics["liquidations"] == 0 and res.metrics["stale_bars"] == 1
    assert res.equity[-1] == pytest.approx(10_000)


def test_a_target_change_resizes_every_priced_leg_on_the_same_equity():
    a, b = [100, 100, 200, 200], [100, 100, 100, 100]
    res = run([a, b], [[0.5, -0.5], [0.5, -0.5], [0.5, -0.49], [0.5, -0.49]])
    assert res.notional[-1].tolist() == pytest.approx([7_500, -7_350])  # A re-sized too, not left at 10,000


def test_rebalance_threshold_brings_drifted_legs_back_to_their_weights():
    a, b = [100, 100, 150, 150], [100.0] * 4
    drift = run([a, b], [0.4, -0.4], leverage=2)
    held = run([a, b], [0.4, -0.4], leverage=2, rebalance=0.05)
    assert drift.notional[-1].sum() / drift.equity[-1] == pytest.approx(4_000 / 14_000)  # long-biased by the drift
    assert held.notional[-1].tolist() == pytest.approx([11_200, -11_200])  # 0.8 x 14,000 each again


def test_margin_is_checked_at_the_fill():
    """A's exit waits for a price while B's entry fills: at 1x B gets only the margin A does not hold, the rest once A
    is closed."""
    res = run([[100, 100, math.nan, 100, 100], [100.0] * 5], [[0.9, 0], [0, 0.9], [0, 0.9], [0, 0.9], [0, 0.9]])
    assert res.notional[2].tolist() == pytest.approx([9_000, 1_000]) and res.legs[1]["orders_capped"] == 1
    assert res.notional[3].tolist() == pytest.approx([0, 9_000])


def test_brackets_cap_and_refuse_per_leg():
    first_5x = Market(brackets=[{"cap": 50_000, "mmr": 0.02, "cum": 0.0, "max_leverage": 5}])
    res = run([[100.0] * 3, [100.0] * 3], [0.5, -0.5], leverage=20,
              markets={"A": Market(brackets=BRACKETS), "B": first_5x})
    a, b = res.legs
    assert (a["orders_capped"], a["orders_rejected"], b["orders_capped"], b["orders_rejected"]) == (1, 0, 0, 1)
    assert res.notional[-1].tolist() == pytest.approx([20_000, 0])  # A cut to the last tier allowing 20x


@pytest.mark.parametrize("price, liquidated", [(94.2, False), (94.1, True)])
def test_cross_maintenance_margin_uses_the_tier_amount(price, liquidated):
    """10x, 100,000 notional in tier 3 (5%, amount 575): equity 1000p - 90,000 meets 50p - 575 at p = 94.13; without
    the amount it would be 94.74."""
    res = backtest_legs(grid(3), ["A"], np.array([[100.0], [100.0], [price]]), np.ones((3, 1)), fee_bps=0,
                        slippage_bps=0, leverage=10, markets={"A": Market(brackets=BRACKETS)})
    assert res.metrics["liquidations"] == int(liquidated)


@pytest.mark.parametrize("rate, liquidated", [(0.0, False), (0.04, True)])
def test_isolated_funding_moves_the_liquidation_price(rate, liquidated):
    """5x isolated long of 25,000: liquidation at 82.05. Paying 1,000 of funding out of its 5,000 margin moves it to
    86.15, so a drop to 85 liquidates; the leg then has lost exactly its margin."""
    m = Market(funding_known=True)
    m.funding_ts, m.funding_rate, m.funding_mark = np.array([2 * DT]), np.array([rate]), np.array([100.0])
    res = backtest_legs(grid(4), ["A"], np.array([[100.0], [100], [100], [85]]), np.full((4, 1), 0.5), fee_bps=0,
                        slippage_bps=0, leverage=5, margin="isolated", markets={"A": m})
    assert res.metrics["liquidations"] == int(liquidated)
    assert res.legs[0]["pnl"] == pytest.approx(-5_000 if liquidated else -15 * 250)


def test_partial_reduction_and_flip_keep_per_leg_pnl():
    a = [100, 100, 110, 110, 120, 100]
    w = [[0.5, -0.5], [0.25, -0.5], [-0.5, -0.5], [-0.5, -0.5], [-0.5, -0.5], [-0.5, -0.5]]
    res = run([a, [100.0] * 6], w)
    q = 5_250 / 110  # the short opened at bar 3 on equity 10,500
    assert res.pnl[:, 0].tolist() == pytest.approx([0, 0, 500, 500, 500 - 10 * q, 500 + 10 * q])
    np.testing.assert_allclose(res.pnl[:, 1], 0, atol=1e-9)
    np.testing.assert_allclose(res.pnl.sum(axis=1), res.equity - 10_000, atol=1e-9)


def test_rebalancing_with_no_free_margin_only_reduces():
    """10x cross: A falls 5% while B has no price (marked at 100). Equity 7,500 against 9,750 of initial margin, so
    the free margin is negative; the rebalance can only cut A to 0.5 x 10 x 7,500 and must not need any margin."""
    res = run([[100, 100, 95], [100, 100, math.nan]], [0.5, -0.5], leverage=10, rebalance=0.0)
    assert res.notional[-1].tolist() == pytest.approx([37_500, -50_000]) and res.metrics["orders_capped"] == 0


def test_fill_price_is_used_for_fills_and_nan_waits():
    """A thin symbol's panel price at the next close can be the very trade the decision saw. With `fill_price` (e.g.
    the first trade after each close) a fill pays that price instead; NaN there (no trade soon enough) waits."""
    price = np.array([[100.0], [100.0], [100.0], [110.0]])
    fill = np.array([[101.0], [math.nan], [104.0], [math.nan]])
    res = backtest_legs(grid(4), ["A"], price, np.array([[1.0], [0], [0], [0]]), fill_price=fill, fee_bps=0,
                        slippage_bps=0, capital=1000)
    q = 1000 / 101  # sized on equity 1,000, bought at the first trade after the decision
    assert res.equity.tolist() == pytest.approx([1000, 100 * q, 100 * q, 104 * q])  # exit waits from bar 2 to 3
    assert res.position[:, 0].tolist() == [0, 1, 1, 0]
    with pytest.raises(ValueError, match="fill_price"):
        backtest_legs(grid(4), ["A"], price, np.zeros((4, 1)), fill_price=fill[:3])
