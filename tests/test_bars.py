import pytest

from pradolab.bars import (
    BUILDERS, DollarBarBuilder, DollarImbalanceBarBuilder, DollarRunBarBuilder, TickBarBuilder,
    TickImbalanceBarBuilder, TickRunBarBuilder, VolumeBarBuilder, VolumeImbalanceBarBuilder, VolumeRunBarBuilder,
)
from pradolab.symbols import Thresholds


def feed(b, sides, price=100.0, qty=1.0, n_trades=1, t0=0):
    out = []
    for i, is_sell in enumerate(sides):
        out += b.update(t0 + i, price, qty, n_trades, is_sell)
    return out


def test_run_bar_warmup_closes_at_initial_expected_length():
    b = TickRunBarBuilder("X", 20)
    bars = feed(b, [False, True] * 10)  # balanced flow, 20 trades
    assert len(bars) == 1 and bars[0].n_trades == 20 and bars[0].threshold == 20


def test_run_bar_one_sided_flow_closes_early():
    b = TickRunBarBuilder("X", 20)
    feed(b, [False, True] * 10)  # warm-up learns E[T]=20, buy/sell share 0.5 each
    bars = feed(b, [False] * 10, t0=100)  # pure buy run: theta hits E[T]*0.5 = 10
    assert len(bars) == 1 and bars[0].n_trades == 10 and bars[0].threshold == pytest.approx(10)


def test_run_bar_balanced_flow_closes_near_expected_length():
    b = TickRunBarBuilder("X", 20)
    bars = feed(b, [False, True] * 50)  # 100 balanced trades
    assert len(bars) >= 4 and all(abs(x.n_trades - 20) <= 2 for x in bars)  # theta=max(buys,sells) ~ half the trades


def test_run_bar_counts_actual_trades_and_weights():
    b = VolumeRunBarBuilder("X", 10)
    feed(b, [False, True] * 5, qty=2.0)  # warm-up bar, 10 trades, 10 units each side
    assert b.state()["eb"] == pytest.approx(1.0)  # buy volume per trade
    d = DollarRunBarBuilder("X", 10)
    feed(d, [False, True] * 5, price=50.0, qty=2.0)
    assert d.state()["eb"] == pytest.approx(50.0)  # buy dollars per tick: 5 buys x $100 over 10 trades


def test_run_bar_expected_length_is_clamped():
    b = TickRunBarBuilder("X", 10, n_prev_bars=1, bounds=(0.5, 2.0))  # alpha=1: E[T] = last bar length
    bars = feed(b, [False] * 3)  # one-sided; warm-up closes at 10 trades (not 3)
    assert bars == []
    feed(b, [False] * 7, t0=10)
    state = b.state()
    assert 5.0 <= state["exp_t"] <= 20.0


def test_run_bar_reset_keeps_learned_state_but_drops_partial_bar():
    b = TickRunBarBuilder("X", 20)
    feed(b, [False, True] * 10)
    learned = b.state()
    feed(b, [False] * 4, t0=100)
    b.reset()
    assert b.state() == learned
    bars = feed(b, [False] * 10, t0=200)  # needs a full 10-buy run again, not 6
    assert len(bars) == 1 and bars[0].n_trades == 10 and bars[0].t_open == 200


def test_run_bar_registry_and_validation():
    assert {"tick_run", "volume_run", "dollar_run"} <= set(BUILDERS)
    with pytest.raises(ValueError):
        TickRunBarBuilder("X", 0)


def test_imbalance_bar_warmup_learns_signed_flow_per_trade():
    b = TickImbalanceBarBuilder("X", 20)
    bars = feed(b, [False] * 15 + [True] * 5)  # warm-up: 20 trades, 15 buys - 5 sells
    assert len(bars) == 1 and bars[0].n_trades == 20 and bars[0].threshold == 20
    assert b.state() == {"exp_t": 20.0, "ei": pytest.approx(0.5)}


def test_imbalance_bar_closes_on_signed_flow_in_either_direction():
    b = TickImbalanceBarBuilder("X", 20)
    feed(b, [False] * 15 + [True] * 5)  # target = E[T] * |E[b]| = 20 * 0.5 = 10
    (bar,) = feed(b, [False] * 10, t0=100)
    assert bar.n_trades == 10 and bar.threshold == pytest.approx(10) and bar.sell_qty == 0
    sells = feed(b, [True] * 30, t0=200)  # |theta| counts: a sell run closes bars too
    assert sells and sells[0].buy_qty == 0


def test_imbalance_bar_balanced_flow_does_not_close():
    b = TickImbalanceBarBuilder("X", 20)
    feed(b, [False] * 15 + [True] * 5)
    assert feed(b, [False, True] * 100, t0=100) == []  # |theta| never exceeds 1


def test_imbalance_bar_weights_and_reset():
    v = VolumeImbalanceBarBuilder("X", 10)
    feed(v, [False] * 6 + [True] * 4, qty=2.0)
    assert v.state()["ei"] == pytest.approx(0.4)  # (12 - 8) units over 10 trades
    d = DollarImbalanceBarBuilder("X", 10)
    feed(d, [False] * 6 + [True] * 4, price=50.0, qty=2.0)
    assert d.state()["ei"] == pytest.approx(20.0)
    learned = d.state()
    assert feed(d, [False], t0=100, price=50.0, qty=2.0) == []  # $100 of buying, target is 10 * $20 = $200
    d.reset()
    assert d.state() == learned and d._theta == 0 and d._ticks == 0


def test_imbalance_bar_registry_and_thresholds():
    assert {"tick_imbalance", "volume_imbalance", "dollar_imbalance"} <= set(BUILDERS)
    assert Thresholds(tick=500, volume=1, dollar=2).for_kind("dollar_imbalance") == 500
    with pytest.raises(ValueError):
        TickImbalanceBarBuilder("X", 0)


def test_tick_bar_closes_on_actual_trades_and_carries_overflow():
    b = TickBarBuilder("X", 10)
    assert b.update(1, 100, 1, 6, False) == []
    (bar,) = b.update(2, 101, 1, 7, True)  # 13 trades -> closes, 3 carried
    assert bar.n_trades == 13 and bar.n_agg == 2
    assert (bar.open, bar.high, bar.low, bar.close) == (100, 101, 100, 101)
    assert (bar.t_open, bar.t_close) == (1, 2)
    (bar2,) = b.update(3, 102, 1, 7, False)  # 3 + 7 = 10 -> closes exactly
    assert bar2.n_trades == 7


def test_volume_bar_splits_oversized_trade_across_bars():
    b = VolumeBarBuilder("X", 10)
    bars = b.update(1, 100, 25, 3, False)  # 25 units -> 2 full bars, 5 left over
    assert [x.buy_qty for x in bars] == [10, 10]
    assert bars[0].n_trades == 3 and bars[1].n_trades == 0  # counted once
    (bar,) = b.update(2, 100, 5, 1, True)  # 5 + 5 closes the third bar
    assert bar.buy_qty == 5 and bar.sell_qty == 5


def test_volume_bar_exact_fill_leaves_no_residue():
    b = VolumeBarBuilder("X", 10)
    assert len(b.update(1, 100, 10, 1, False)) == 1
    assert b.update(2, 100, 4, 1, False) == []
    (bar,) = b.update(3, 100, 6, 1, False)
    assert bar.buy_qty == pytest.approx(10) and bar.t_open == 2


def test_dollar_bar_threshold_in_quote_units():
    b = DollarBarBuilder("X", 1000)
    assert b.update(1, 100, 4, 1, False) == []  # $400
    (bar,) = b.update(2, 200, 4, 1, True)  # $800 more: closes with $600 of it
    assert bar.buy_usd + bar.sell_usd == pytest.approx(1000)
    assert bar.sell_usd == pytest.approx(600)
    assert b._acc == pytest.approx(200)  # $200 carried into the next bar


def test_buy_sell_side_and_ohlc():
    b = VolumeBarBuilder("X", 3)
    b.update(1, 10, 1, 1, False)
    b.update(2, 12, 1, 1, True)
    (bar,) = b.update(3, 9, 1, 1, False)
    assert (bar.open, bar.high, bar.low, bar.close) == (10, 12, 9, 9)
    assert bar.buy_qty == 2 and bar.sell_qty == 1
    assert bar.buy_usd == 19 and bar.sell_usd == 12


def test_reset_discards_partial_bar():
    b = VolumeBarBuilder("X", 10)
    b.update(1, 100, 7, 1, False)
    b.reset()
    assert b.update(2, 100, 5, 1, False) == []
    (bar,) = b.update(3, 100, 5, 1, False)
    assert bar.buy_qty == 10 and bar.t_open == 2


def test_invalid_threshold():
    with pytest.raises(ValueError):
        VolumeBarBuilder("X", 0)
