import io
import math
import re

import numpy as np
import pytest

from pradolab.backtest.data import Bars
from pradolab.backtest.engine import Market, backtest
from pradolab.backtest.market import load_markets
from pradolab.record import futures

FLAT = [{"cap": math.inf, "mmr": 0.01, "cum": 0.0, "max_leverage": 125}]


def bars_at(t_open, t_close, close, open_=None, low=None, high=None) -> Bars:
    c = np.asarray(close, dtype=float)
    o = c.copy() if open_ is None else np.asarray(open_, dtype=float)
    lo = np.minimum(o, c) if low is None else np.asarray(low, dtype=float)
    hi = np.maximum(o, c) if high is None else np.asarray(high, dtype=float)
    z = np.zeros(len(c))
    return Bars("X", "time", 60, np.asarray(t_open, dtype=np.int64), np.asarray(t_close, dtype=np.int64), o, hi, lo, c,
                np.ones(len(c), dtype=np.int64), z, z, z, z)


def minute_bars(close, **kw) -> Bars:
    t = np.arange(len(close), dtype=np.int64) * 60_000
    return bars_at(t, t + 59_999, close, **kw)


def funding(ts, rate=0.001, mark=100.0) -> Market:
    ts = np.asarray(ts, dtype=np.int64)
    return Market(funding_ts=ts, funding_rate=np.full(len(ts), rate), funding_mark=np.full(len(ts), mark),
                  brackets=FLAT, funding_known=True)


# --- funding -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("side", [1, -1])
def test_funding_is_paid_on_the_position_held_at_each_settlement(side):
    bars = bars_at([0, 100, 200, 300], [50, 150, 250, 350], [100.0] * 4)
    # 75: between bars 0 and 1, before the entry fill at 100 -> nothing; 120: during bar 1 -> paid;
    # 275: between bars 2 and 3, still held (the exit fills at 300) -> paid; 320: after the exit -> nothing
    res = backtest(bars, [side, side, 0, 0], fee_bps=0, slippage_bps=0, capital=1000,
                   market=funding([75, 120, 275, 320]))
    paid = side * 2 * (10 * 100 * 0.001)  # qty 10 at 100, two settlements
    assert res.metrics["funding"] == pytest.approx(paid) and res.trades[0].funding == pytest.approx(paid)
    assert res.equity[-1] == pytest.approx(1000 - paid)
    assert res.metrics["funding_data"] and res.metrics["return_before_costs"] == pytest.approx(0)


def test_funding_without_mark_uses_the_bar_close_and_negative_rates_pay_longs():
    bars = bars_at([0, 100, 200], [50, 150, 250], [100.0, 200.0, 200.0])
    m = funding([120], rate=-0.01, mark=math.nan)
    res = backtest(bars, [1, 1, 1], fee_bps=0, slippage_bps=0, capital=1000, market=m)
    assert res.metrics["funding"] == pytest.approx(-(5 * 200 * 0.01))  # 5 bought at 200; received at bar 1's close


# --- liquidation ---------------------------------------------------------------------------------------------------

def test_cross_short_at_1x_is_liquidated_when_price_nearly_doubles():
    bars = minute_bars([100, 100, 150, 205, 220], high=[100, 100, 150, 210, 220])
    res = backtest(bars, [-1] * 5, fee_bps=0, slippage_bps=0, capital=1000, market=Market(brackets=FLAT))
    (t,) = res.trades
    liq = 2000 / (10 * 1.01)  # cash 2000 after shorting 10 at 100; equity hits 1% of notional
    assert t.liquidated and t.exit_bar == 3 and t.exit_price == pytest.approx(liq)
    assert res.equity[-1] == pytest.approx(0, abs=1e-6) and res.metrics["ruined"] and res.metrics["liquidations"] == 1
    assert res.metrics["liquidation_losses"] == pytest.approx(0.01 * 10 * liq)


def test_isolated_liquidation_loses_only_the_margin_and_waits_for_a_new_signal():
    bars = minute_bars([100, 100, 85, 90, 90, 90, 90, 95], low=[100, 100, 79, 90, 90, 90, 90, 95])
    res = backtest(bars, [1, 1, 1, 1, 0, 1, 1, 1], fee_bps=0, slippage_bps=0, capital=1000, leverage=5, size=0.5,
                   margin="isolated", market=Market(brackets=FLAT))
    first, second = res.trades
    liq = (2500 - 500) / (25 * 0.99)  # qty 25 (500 margin x 5), the isolated wallet backs it with 500
    assert first.liquidated and first.exit_bar == 2 and first.exit_price == pytest.approx(liq)
    assert res.equity[2] == pytest.approx(500)  # the other half of the account survives
    assert res.position[2:6].tolist() == [0, 0, 0, 0]  # target still long: no re-entry until it changes
    assert second.entry_bar == 6 and not second.liquidated


def test_liquidation_on_a_gap_is_capped_at_the_liquidation_price():
    bars = minute_bars([100, 100, 50, 50], open_=[100, 100, 50, 50])
    res = backtest(bars, [1, 1, 1, 1], fee_bps=0, slippage_bps=0, capital=1000, leverage=5,
                   market=Market(brackets=FLAT))
    liq = 4000 / (50 * 0.99)  # cross: cash -4000 after buying 5000 notional
    assert res.trades[0].exit_price == pytest.approx(liq) and res.equity[-1] == pytest.approx(0, abs=1e-6)


def test_mark_price_decides_whether_a_wick_liquidates():
    bars = minute_bars([100, 100, 95, 95], low=[100, 100, 79, 95])
    minutes = np.arange(4, dtype=np.int64) * 60_000

    def run(mark_low):
        m = Market(mark_ts=minutes, mark_high=np.full(4, 100.0), mark_low=np.array([100, 100, mark_low, 95.0]),
                   brackets=FLAT)
        return backtest(bars, [1] * 4, fee_bps=0, slippage_bps=0, capital=1000, leverage=5, size=0.5,
                        margin="isolated", market=m)

    assert run(90.0).metrics["liquidations"] == 0  # trades wicked to 79, the mark only to 90
    assert run(80.0).metrics["liquidations"] == 1 and run(80.0).metrics["mark_data"]


def test_bracket_tier_and_maintenance_amount_set_the_liquidation_price():
    tiers = [{"cap": 5000, "mmr": 0.01, "cum": 0, "max_leverage": 50},
             {"cap": 25000, "mmr": 0.02, "cum": 50, "max_leverage": 20}]
    assert Market(brackets=tiers).bracket(10_000)["mmr"] == 0.02 and Market().bracket(1)["mmr"] == 0.025
    liq = (9000 - 50) / (100 * 0.98)  # 10x cross long: 100 units at 100, cash -9000, tier 2
    for low, liquidated in ((liq + 0.01, 0), (liq - 0.01, 1)):
        bars = minute_bars([100, 100, 95, 95], low=[100, 100, low, 95])
        res = backtest(bars, [1] * 4, fee_bps=0, slippage_bps=0, capital=1000, leverage=10, market=Market(brackets=tiers))
        assert res.metrics["liquidations"] == liquidated and res.metrics["orders_capped"] == 0


def test_positions_above_the_tier_limit_are_cut_or_refused():
    tiers = [{"cap": 5000, "mmr": 0.01, "cum": 0, "max_leverage": 50},
             {"cap": 25000, "mmr": 0.02, "cum": 50, "max_leverage": 20}]
    bars = minute_bars([100.0] * 4)
    res = backtest(bars, [1] * 4, fee_bps=0, slippage_bps=0, capital=1000, leverage=30, market=Market(brackets=tiers))
    assert res.metrics["orders_capped"] == 1 and res.metrics["max_leverage_allowed"] == 20
    assert res.position[1] == 30 and res.trades[0].entry_price == 100 and res.equity[-1] == pytest.approx(1000)
    qty_notional = 5000  # 30x would be 30,000; only the 50x tier (cap 5,000) allows 30x
    assert res.metrics["turnover"] == pytest.approx(qty_notional / 1000)
    refused = backtest(bars, [1] * 4, capital=1000, leverage=60, market=Market(brackets=tiers))
    assert refused.metrics["orders_rejected"] == 1 and refused.trades == [] and refused.equity[-1] == 1000


# --- storage -------------------------------------------------------------------------------------------------------

def fake_funding_api(records):
    """GET /fapi/v1/fundingRate without a symbol: records with fundingTime >= startTime, sorted, 1000 per page."""
    def get(url, body=None):
        q = dict(re.findall(r"(\w+)=([^&]+)", url.split("?", 1)[1]))
        rows = sorted((r for r in records if int(q["startTime"]) <= r[1] <= int(q["endTime"])), key=lambda r: r[1])
        return [{"symbol": s, "fundingTime": t, "fundingRate": str(rate), "markPrice": str(m)}
                for s, t, rate, m in rows[:int(q["limit"])]]
    return get


def test_funding_fetch_pages_merges_and_loads(tmp_path):
    records = [(f"S{k:03d}", 1_000 * (k // 400) + 7, 0.0001 * k, 10.0 + k) for k in range(2300)]  # 400 share each ms
    rows = futures.fetch_funding(0, 10_000, get=fake_funding_api(records), pause=0)
    assert sorted(set(rows)) == sorted(records)
    futures.store_funding(tmp_path, "binance_futures_hist", rows)
    futures.store_funding(tmp_path, "binance_futures", [("S001", 7, 0.5, 11.0)])  # same venue: replaces that row
    got = futures.load_funding(tmp_path, "binance_futures", ["S001", "S401"])
    assert got["S001"]["rate"].tolist() == [0.5] and got["S401"]["ts"].tolist() == [1007]
    assert futures.funding_coverage(tmp_path, "binance_futures") == (7, 5007)


def test_mark_fetch_and_missing_ranges(tmp_path):
    def get(url, body=None):
        q = dict(re.findall(r"(\w+)=([^&]+)", url.split("?", 1)[1]))
        t, end, limit = int(q["startTime"]), int(q["endTime"]), int(q["limit"])
        return [[m, "1", "2", "0.5", "1.5"] for m in range(t, end + 1, 60_000)][:limit]

    rows = futures.fetch_mark("X", 0, 2000 * 60_000, get=get, pause=0)
    assert len(rows) == 2000 and rows[-1][0] == 1999 * 60_000
    futures.store_mark(tmp_path, "binance_futures", "X", rows[:1000])
    assert futures.missing_mark_ranges(tmp_path, "binance_futures", "X", 0, 2000 * 60_000) == [(60_000_000, 120_000_000)]
    futures.store_mark(tmp_path, "binance_futures", "X", rows[900:])
    assert futures.missing_mark_ranges(tmp_path, "binance_futures", "X", 0, 2000 * 60_000) == []
    m = futures.load_mark(tmp_path, "binance_futures", "X", 90_000, 200_000)
    assert m["ts"].tolist() == [60_000, 120_000, 180_000] and m["low"].tolist() == [0.5] * 3


def test_brackets_snapshot_and_markets(tmp_path):
    raw = {"data": {"brackets": [{"symbol": "X", "riskBrackets": [
        {"bracketNotionalCap": 5000, "bracketMaintenanceMarginRate": 0.02, "cumFastMaintenanceAmount": 0,
         "maxOpenPosLeverage": 25}]}]}}
    br = futures.fetch_brackets(get=lambda url, body=None: raw)
    assert futures.store_brackets(tmp_path, "binance_futures", br) is not None
    assert futures.store_brackets(tmp_path, "binance_futures", br) is None  # unchanged: no new snapshot
    futures.store_funding(tmp_path, "binance_futures", [("X", h * 8 * 3_600_000, 0.0001, 1.0) for h in range(4)])
    hours = 3_600_000
    m = load_markets(tmp_path, "binance_futures_hist", ["X", "Y"], 2 * hours, 20 * hours)
    assert m["X"].funding_known and m["X"].funding_ts.tolist() == [8 * hours, 16 * hours]
    assert m["X"].brackets[0]["mmr"] == 0.02 and m["Y"].brackets == [] and not len(m["X"].mark_ts)
    assert not load_markets(tmp_path, "binance_futures", ["X"], 2 * hours, 60 * hours)["X"].funding_known


def test_a_cut_connection_is_tried_again_soon_and_given_up_after_a_quarter_minute(monkeypatch):
    waits, cuts = [], iter([True] * 6 + [False] + [True] * 7)

    def urlopen(request, timeout):
        if next(cuts):
            raise ConnectionResetError(10054, "cut")
        answer = io.BytesIO(b"[1]")
        answer.headers = {}
        return answer
    monkeypatch.setattr(futures.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(futures.time, "sleep", waits.append)
    assert futures.request_json("https://x") == [1] and waits[0] == 0.25 and sum(waits) < 16
    with pytest.raises(ConnectionResetError):
        futures.request_json("https://x")
