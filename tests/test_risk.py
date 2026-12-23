"""Risk layer and paper loop (TG-38): volatility sizing, every limit and every halt path. No network: a fake
execution backend and a fake bar feed."""
import json
import math
import os

import numpy as np
import pytest

from pradolab.exec import binance as bn
from pradolab.risk.core import Halt, Limits, check_loss, check_positions, clip_targets, vol_target_qty
from pradolab.risk.loop import KILL, Loop, bars_from_klines

DAY = 86_400_000
T0 = 1_780_000_000_000 // DAY * DAY + 3_600_000  # 01:00 UTC on some day


def closes(n=80, drift=0.001, seed=1):
    r = np.random.default_rng(seed).normal(drift, 0.002, n)
    return 100 * np.exp(np.cumsum(r))


def kline_rows(c, t0=T0):
    return [{"t": t0 + i * 60_000, "T": t0 + i * 60_000 + 59_999, "o": x, "h": x * 1.001, "l": x * 0.999, "c": x,
             "n": 10, "v": 2.0, "V": 1.0, "q": 2 * x, "Q": x} for i, x in enumerate(c)]


class FakeFeed:
    def __init__(self, series: dict, clock):
        self.rows = {s: kline_rows(c) for s, c in series.items()}
        self.recv = {s: clock() * 1000 for s in series}
        self.clock = clock

    def bars(self, sym):
        return bars_from_klines(sym, "1m", self.rows[sym])

    def last_recv(self, sym):
        return self.recv.get(sym)

    def price(self, sym):
        return self.rows[sym][-1]["c"]


class FakeEx:
    name, offset_ms = "fake", 0

    def __init__(self, equity=10_000.0):
        self.pos, self.equity, self.sent, self.fail, self.fail_account = {}, equity, [], None, None
        self.cancelled, self.lookups, self.landing = 0, 0, None

    def place(self, symbol, side, quantity, reduce_only=False, **kw):
        self.sent.append((symbol, side, float(quantity), reduce_only, kw.get("newClientOrderId")))
        if self.fail:
            raise self.fail
        q = float(quantity) * (1 if side == "BUY" else -1)
        if reduce_only:  # like Binance: only toward zero, cut at the position
            held = self.pos.get(symbol, 0.0)
            if held * q >= 0:
                raise bn.OrderRejected(400, -2022, "ReduceOnly Order is rejected.")
            q = max(q, -held) if held > 0 else min(q, -held)
        self.pos[symbol] = self.pos.get(symbol, 0.0) + q
        return {"orderId": len(self.sent), "status": "FILLED", "origQty": quantity}

    def positions(self):
        return [{"symbol": s, "positionAmt": q, "entryPrice": 100.0, "markPrice": 100.0, "unRealizedProfit": 0.0}
                for s, q in self.pos.items() if q]

    def account(self):
        if self.fail_account:
            raise self.fail_account
        return {"totalMarginBalance": self.equity, "totalWalletBalance": self.equity, "totalUnrealizedProfit": 0.0,
                "realizedPnl": 0.0, "fees": 0.0}

    def order(self, symbol, order_id=None, client_id=None):
        self.lookups += 1
        if self.lookups < 3:  # the unknown order is still in flight: the exchange does not know it yet
            raise bn.UnknownOrder(400, -2013, "Order does not exist.")
        if self.landing:  # then it lands: an unknown outcome that did fill
            sym, q = self.landing
            self.pos[sym] = self.pos.get(sym, 0.0) + q
            self.landing = None
        return {"status": "FILLED", "clientOrderId": client_id}

    def open_orders(self, symbol=None):
        return [{"symbol": "BTCUSDT", "orderId": 99}]

    def cancel(self, symbol, order_id):
        self.cancelled += 1


class Clock:
    def __init__(self, t=T0 / 1000 + 61 * 80):
        self.t = t

    def __call__(self):
        return self.t


LIM = Limits(symbol_notional=5_000, total_notional=8_000, daily_loss=300, stale_s=10)


def make(tmp_path, series=None, ex=None, limits=LIM, **kw):
    clock = Clock()
    feed = FakeFeed(series or {"BTCUSDT": closes()}, clock)
    ex = ex or FakeEx()
    loop = Loop(ex, feed, "sma_cross", {"fast": 3, "slow": 10}, list(feed.rows), limits, target_vol=0.5,
                out_dir=str(tmp_path), clock=clock, **kw)
    return loop, ex, feed, clock


def status(tmp_path):
    with open(tmp_path / "status.json", encoding="utf-8") as f:
        return json.load(f)


# --- sizing and limits (pure) ----------------------------------------------------------------------------------

def test_vol_target_qty_scales_with_equity_and_inverse_vol():
    c = closes(200)
    r = np.diff(np.log(c))
    sigma = r.std(ddof=1) * math.sqrt(525_600)
    q = vol_target_qty(1.0, c, equity=10_000, target_vol=0.2, bars_per_year=525_600, lookback=len(r))
    assert q == pytest.approx(10_000 * 0.2 / sigma / c[-1])
    assert vol_target_qty(-1.0, c, 10_000, 0.2, 525_600, len(r)) == pytest.approx(-q)
    assert vol_target_qty(1.0, c, 20_000, 0.2, 525_600, len(r)) == pytest.approx(2 * q)
    assert vol_target_qty(0.0, c, 10_000, 0.2, 525_600) == 0.0


def test_vol_target_needs_enough_history_and_nonzero_vol():
    assert vol_target_qty(1.0, closes(5), 10_000, 0.2, 525_600, lookback=60) == 0.0  # not warm: no position
    assert vol_target_qty(1.0, np.full(100, 50.0), 10_000, 0.2, 525_600) == 0.0  # flat price: no vol estimate


def test_clip_per_symbol():
    out = clip_targets({"BTCUSDT": 1.0, "ETHUSDT": -10.0}, {"BTCUSDT": 10_000, "ETHUSDT": 100}, LIM)
    assert out["BTCUSDT"] == pytest.approx(0.5)  # 10k notional cut to the 5k symbol cap
    assert out["ETHUSDT"] == pytest.approx(-10.0)  # 1k: under the cap


def test_clip_total_scales_every_symbol():
    out = clip_targets({"A": 50.0, "B": -50.0}, {"A": 100, "B": 100}, LIM)  # 5k + 5k = 10k > 8k total cap
    assert out["A"] == pytest.approx(40.0) and out["B"] == pytest.approx(-40.0)


def test_check_positions_symbol_breach():
    check_positions({"A": 50.0}, {"A": 105}, LIM)  # 5.25k: inside the 10 % drift slack
    with pytest.raises(Halt, match="A position .* over the 5,000 USDT symbol limit"):
        check_positions({"A": 60.0}, {"A": 100}, LIM)


def test_check_positions_total_breach():
    with pytest.raises(Halt, match="total position .* over the 8,000 USDT limit"):
        check_positions({"A": 45.0, "B": -45.0}, {"A": 100, "B": 100}, LIM)  # 9k


def test_check_loss():
    check_loss(9_701, 10_000, LIM)
    with pytest.raises(Halt, match="daily loss"):
        check_loss(9_700, 10_000, LIM)


# --- the loop ----------------------------------------------------------------------------------------------------

def test_happy_path_buys_once_per_bar_sized_and_clipped(tmp_path):
    loop, ex, feed, clock = make(tmp_path)
    loop.step()
    assert len(ex.sent) == 1
    sym, side, qty, reduce_only, cid = ex.sent[0]
    assert (sym, side, reduce_only) == ("BTCUSDT", "BUY", False) and cid
    c = feed.bars("BTCUSDT").close[-61:]  # vol target: equity x 0.5 / annualised sigma of the last 60 returns
    sigma = np.diff(np.log(c)).std(ddof=1) * math.sqrt(525_600)
    want = min(10_000 * 0.5 / sigma, LIM.symbol_notional) / c[-1]
    assert qty == pytest.approx(want, rel=1e-6)
    loop.step()  # same bar: no new decision
    assert len(ex.sent) == 1
    s = status(tmp_path)
    assert s["state"] == "running" and s["positions"][0]["symbol"] == "BTCUSDT"
    assert s["latency"]["order_ack_ms"] is not None and s["latency"]["data_age_ms"]["BTCUSDT"] is not None
    assert "pnl_day" in s and s["equity"]


def test_signal_flip_sells_through_zero(tmp_path):
    loop, ex, feed, clock = make(tmp_path)
    loop.step()
    falling = closes(drift=-0.003, seed=2)
    feed.rows["BTCUSDT"] = kline_rows(falling, T0 + 60_000)  # a new last bar: the signal turns short
    loop.step()
    assert ex.sent[-1][1] == "SELL" and ex.pos["BTCUSDT"] < 0


def test_kill_file_halts_and_flattens(tmp_path):
    loop, ex, feed, clock = make(tmp_path)
    loop.step()
    (tmp_path / KILL).write_text("button", encoding="utf-8")
    with pytest.raises(Halt, match="kill switch"):
        loop.step()
    ex.equity -= 4.0  # the flatten pays fees
    loop.halt(Halt("kill switch: button"))
    assert ex.pos["BTCUSDT"] == pytest.approx(0) and ex.cancelled == 1
    assert ex.sent[-1][3] is True  # the flatten is reduce-only
    s = status(tmp_path)
    assert s["state"] == "halted" and "kill switch" in s["reason"]
    assert s["equity"] == ex.equity and s["pnl_day"] == pytest.approx(-4.0)  # after the flatten, not the last tick


def test_run_returns_the_halt_reason(tmp_path):
    loop, ex, feed, clock = make(tmp_path)
    (tmp_path / KILL).write_text("", encoding="utf-8")
    assert "kill switch" in loop.run(tick_s=0)
    assert status(tmp_path)["state"] == "halted"


def test_no_data_halts(tmp_path):
    loop, ex, feed, clock = make(tmp_path)
    clock.t += 11  # last message 11 s ago, limit 10 s
    with pytest.raises(Halt, match="no market data for BTCUSDT"):
        loop.step()


def test_never_any_data_halts(tmp_path):
    loop, ex, feed, clock = make(tmp_path)
    feed.recv.clear()
    loop.step()  # just started: give the stream stale_s to connect
    clock.t += 11
    with pytest.raises(Halt, match="no market data for BTCUSDT"):
        loop.step()


def test_order_outcome_unknown_halts_with_client_id(tmp_path):
    ex = FakeEx()
    ex.fail = bn.ExecutionUnknown(0, -1007, "timeout")
    loop, ex, feed, clock = make(tmp_path, ex=ex)
    with pytest.raises(Halt, match="order outcome unknown") as e:
        loop.step()
    assert ex.sent[0][4] in str(e.value)


def test_unknown_order_is_resolved_before_the_flatten(tmp_path):
    ex = FakeEx()
    ex.fail = bn.ExecutionUnknown(0, -1007, "timeout")
    loop, ex, feed, clock = make(tmp_path, ex=ex, sleep=lambda s: None)
    with pytest.raises(Halt) as e:
        loop.step()
    ex.landing = ("BTCUSDT", ex.sent[0][2])  # the timed-out BUY filled after all
    ex.fail = None
    reason = loop.halt(e.value)
    assert ex.lookups == 3 and ex.pos["BTCUSDT"] == pytest.approx(0), reason
    assert "resolved: FILLED" in reason


def test_flatten_retries_and_covers_every_symbol(tmp_path):
    ex = FakeEx()
    ex.pos = {"BTCUSDT": 0.01, "ETHUSDT": 0.5}
    real, thin = ex.place, {"BTCUSDT": 2}  # BTC's book is too thin twice, then refills

    def place(symbol, side, quantity, reduce_only=False, **kw):
        if thin.get(symbol):
            thin[symbol] -= 1
            raise bn.OrderRejected(400, -2020, "Book too thin")
        return real(symbol, side, quantity, reduce_only, **kw)
    ex.place = place
    loop, ex, feed, clock = make(tmp_path, series={"BTCUSDT": closes(), "ETHUSDT": closes(seed=3)}, ex=ex,
                                 sleep=lambda s: None)
    reason = loop.halt(Halt("test"))
    assert ex.pos == {"BTCUSDT": pytest.approx(0), "ETHUSDT": pytest.approx(0)}, reason
    assert "still open" not in reason


def test_halt_reports_what_is_still_open(tmp_path):
    ex = FakeEx()
    loop, ex, feed, clock = make(tmp_path, ex=ex, flatten=False)
    loop.step()
    reason = loop.halt(Halt("test"))
    assert "still open: BTCUSDT" in reason and status(tmp_path)["positions"][0]["symbol"] == "BTCUSDT"


def test_rejected_order_halts(tmp_path):
    ex = FakeEx()
    ex.fail = bn.InsufficientMargin(400, -2019, "Margin is insufficient.")
    loop, ex, feed, clock = make(tmp_path, ex=ex)
    with pytest.raises(Halt, match="order rejected"):
        loop.step()


def test_account_unreadable_halts(tmp_path):
    ex = FakeEx()
    ex.fail_account = bn.ExecutionUnknown(0, -1007, "timeout")
    loop, ex, feed, clock = make(tmp_path, ex=ex)
    with pytest.raises(Halt, match="account"):
        loop.step()


def test_daily_loss_halts(tmp_path):
    loop, ex, feed, clock = make(tmp_path)
    loop.step()
    ex.equity -= 300
    with pytest.raises(Halt, match="daily loss"):
        loop.step()


def test_daily_loss_resets_on_a_new_utc_day(tmp_path):
    loop, ex, feed, clock = make(tmp_path)
    loop.step()
    ex.equity -= 250
    loop.step()
    clock.t += 86_400
    feed.recv["BTCUSDT"] = clock() * 1000
    loop.step()  # new day: start = 9,750
    ex.equity -= 250
    loop.step()  # down 250 today, not 500


def test_day_start_survives_a_restart(tmp_path):
    loop, ex, feed, clock = make(tmp_path)
    loop.step()
    ex.equity -= 250
    loop2, _, _, _ = make(tmp_path, ex=ex)
    ex.equity -= 60
    with pytest.raises(Halt, match="daily loss"):
        loop2.step()


def test_position_over_limit_halts(tmp_path):
    ex = FakeEx()
    ex.pos["BTCUSDT"] = 1_000.0  # a position the loop did not size (by hand, or a late fill)
    loop, ex, feed, clock = make(tmp_path, ex=ex)
    with pytest.raises(Halt, match="symbol limit"):
        loop.step()


def test_halt_reports_a_failed_flatten(tmp_path):
    loop, ex, feed, clock = make(tmp_path, sleep=lambda s: None)
    loop.step()
    ex.fail = bn.ExecutionUnknown(0, -1007, "timeout")
    loop.halt(Halt("test"))
    s = status(tmp_path)
    assert s["state"] == "halted" and "flatten failed" in s["reason"]


def test_bars_from_klines():
    b = bars_from_klines("X", "1m", kline_rows([1.0, 2.0]))
    assert len(b) == 2 and b.close.tolist() == [1.0, 2.0] and b.t_open[1] - b.t_open[0] == 60_000


def test_kill_cli_and_ui_write_the_file(tmp_path):
    from pradolab.risk.__main__ import main
    main(["kill", "--dir", str(tmp_path), "--reason", "manual"])
    assert (tmp_path / KILL).read_text(encoding="utf-8") == "manual"
    os.remove(tmp_path / KILL)
    from pradolab.ui.server import Api
    api = Api(str(tmp_path))
    api.loop_dir = str(tmp_path)
    assert api.loop_status() == {"state": "not started"}
    api.loop_kill({})
    assert (tmp_path / KILL).exists()


# --- review fixes ----------------------------------------------------------------------------------------------

def test_daily_loss_survives_two_restarts(tmp_path):
    loop, ex, feed, clock = make(tmp_path)
    loop.step()
    ex.equity -= 300
    with pytest.raises(Halt) as e:
        loop.step()
    loop.halt(e.value)
    for _ in range(2):  # each restart halts on its first tick and must not re-base the day on the reduced equity
        again, _, _, _ = make(tmp_path, ex=ex)
        with pytest.raises(Halt, match="daily loss"):
            again.step()
        again.halt(Halt("daily loss again"))
        assert status(tmp_path)["day_start"] == 10_000


def two_symbols(tmp_path, **kw):
    return make(tmp_path, series={"A": closes(), "B": closes(seed=3)},
                limits=Limits(symbol_notional=5_000, total_notional=8_000, daily_loss=1e9, stale_s=10), **kw)


def test_band_never_leaves_the_book_over_the_total_cap(tmp_path):
    loop, ex, feed, clock = two_symbols(tmp_path)
    ex.pos = {"B": 50.0}  # 5,000 held; both targets clip to 4,000: B's 1,000 cut is inside the 25 % band
    loop._rebalance(["A", "B"], {"B": 50.0}, {"A": 40.0, "B": 40.0}, {"A": 100.0, "B": 100.0})
    assert ex.pos == {"A": pytest.approx(40), "B": pytest.approx(40)}
    assert [x[0] for x in ex.sent] == ["B", "A"]  # the reduction goes first
    check_positions(ex.pos, {"A": 100.0, "B": 100.0}, loop.lim)


def test_only_some_symbols_with_a_new_bar_still_fit_the_total_cap(tmp_path):
    loop, ex, feed, clock = two_symbols(tmp_path)
    ex.pos = {"B": 50.0}  # B has no new bar, so it stays at 5,000: A may only add 3,000
    loop._rebalance(["A"], {"B": 50.0}, {"A": 40.0, "B": 40.0}, {"A": 100.0, "B": 100.0})
    assert ex.pos["A"] == pytest.approx(30.0)
    assert 100 * (abs(ex.pos["A"]) + abs(ex.pos["B"])) <= 8_000 + 1e-6


def test_quantity_rounds_to_the_lot_step(tmp_path):
    from decimal import Decimal
    ex = FakeEx()
    ex.filters = {"BTCUSDT": (Decimal("0.01"), Decimal("0.1"))}
    loop, ex, feed, clock = make(tmp_path, ex=ex)
    loop.step()
    qty = ex.sent[0][2]
    assert round(qty / 0.01, 6).is_integer()


def test_below_the_minimum_notional_is_skipped_not_halted(tmp_path):
    loop, ex, feed, clock = make(tmp_path, min_notional=1e9)
    loop.step()
    assert ex.sent == [] and status(tmp_path)["state"] == "running"


def test_lot_step_rounding_to_zero_is_skipped(tmp_path):
    from decimal import Decimal
    ex = FakeEx()
    ex.filters = {"BTCUSDT": (Decimal("1000"), Decimal("0.1"))}
    loop, ex, feed, clock = make(tmp_path, ex=ex)
    loop.step()
    assert ex.sent == [] and status(tmp_path)["state"] == "running"


def test_exchange_min_notional_rejection_is_skipped(tmp_path):
    ex = FakeEx()
    ex.fail = bn.OrderRejected(400, -4164, "Order's notional must be no smaller than 100")
    loop, ex, feed, clock = make(tmp_path, ex=ex)
    loop.step()  # no halt
    assert len(ex.sent) == 1 and status(tmp_path)["state"] == "running"


def test_unresolved_unknown_order_is_marked_unreconciled(tmp_path):
    ex = FakeEx()
    ex.fail = bn.ExecutionUnknown(0, -1007, "timeout")
    ex.lookups = -10**6  # the exchange never learns of it
    loop, ex, feed, clock = make(tmp_path, ex=ex, resolve_s=30)
    loop.sleep = lambda s: setattr(clock, "t", clock.t + s)
    with pytest.raises(Halt) as e:
        loop.step()
    cid = ex.sent[0][4]
    ex.fail = None
    reason = loop.halt(e.value)
    s = status(tmp_path)
    assert s["state"] == "halted-unreconciled" and cid in reason and s["unreconciled"]["clientOrderId"] == cid
    assert ex.lookups - (-10**6) <= 31  # bounded by wall time (the loop's clock), about one try a second


def test_kill_mid_tick_stops_the_orders_of_that_tick(tmp_path):
    loop, ex, feed, clock = make(tmp_path)
    bars = feed.bars

    def killed_while_deciding(sym):
        (tmp_path / KILL).write_text("mid-tick", encoding="utf-8")
        return bars(sym)
    feed.bars = killed_while_deciding
    with pytest.raises(Halt, match="kill switch: mid-tick"):
        loop.step()
    assert ex.sent == []
