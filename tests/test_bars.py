import pytest

from tgbot.bars import DollarBarBuilder, TickBarBuilder, VolumeBarBuilder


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
