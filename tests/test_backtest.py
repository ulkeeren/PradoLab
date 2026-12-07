import io
import json
import threading
import urllib.request
import zipfile
from datetime import date

import numpy as np
import pytest

from pradolab.backtest.data import (
    Bars, LoadStats, TimeBarBuilder, activity, load_bars, load_bars_all, suggest_threshold,
)
from pradolab.backtest.engine import backtest
from pradolab.backtest.indicators import ema, rolling_max, rsi, shift, sma
from pradolab.backtest.scan import scan
from pradolab.backtest.strategies import STRATEGIES, hold
from pradolab.bars import TickBarBuilder
from pradolab.record.store import compact_hour
from pradolab.record.vision import import_days, load_manifest, parse_day
from pradolab.record.wal import HOUR_MS, WalWriter
from pradolab.replay.source import trade_stream
from pradolab.ui.server import Api, make_server

EX = "testex"
T0 = 1_700_000_000_000 // HOUR_MS * HOUR_MS


def make_bars(close, open_=None, t0=0, dt=60_000) -> Bars:
    c = np.asarray(close, dtype=float)
    o = c.copy() if open_ is None else np.asarray(open_, dtype=float)
    t = t0 + np.arange(len(c), dtype=np.int64) * dt
    z = np.zeros(len(c))
    return Bars("X", "time", 60, t, t + dt - 1, o, np.maximum(o, c), np.minimum(o, c), c,
                np.ones(len(c), dtype=np.int64), z, z, z, z)


def random_walk(n=600, seed=1) -> Bars:
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.001, n))
    return make_bars(c, o)


def trade(sym, agg, ts, price=100.0, qty=1.0, n=1, sell=False):
    return (sym, agg, price, qty, agg * 10, agg * 10 + n - 1, ts, sell)


# --- indicators ----------------------------------------------------------------------------------------------------

def test_indicators_match_hand_computed_values():
    x = np.array([1.0, 2, 3, 4, 5])
    assert np.isnan(sma(x, 3)[:2]).all() and sma(x, 3)[2:].tolist() == [2, 3, 4]
    e = ema(x, 3)  # seed SMA(1,2,3) = 2, then +0.5 * (x - prev)
    assert np.isnan(e[:2]).all() and e[2:].tolist() == [2.0, 3.0, 4.0]
    assert shift(x, 2)[2:].tolist() == [1, 2, 3] and rolling_max(x, 2)[1:].tolist() == [2, 3, 4, 5]
    assert rsi(x, 2)[2:].tolist() == [100.0, 100.0, 100.0]
    assert rsi([1.0, 2, 1, 2, 1], 2)[2] == pytest.approx(50.0)


def test_ema_skips_leading_nans():
    x = np.r_[np.nan, np.nan, 1.0, 2.0, 3.0]
    assert np.isnan(ema(x, 2)[:3]).all() and ema(x, 2)[3] == 1.5


# --- strategies ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_strategies_use_no_future_bars(name):
    bars = random_walk()
    full = STRATEGIES[name].run(bars)
    assert set(np.unique(full.position)) <= {-1.0, 0.0, 1.0} and np.abs(full.position).sum() > 0
    for k in (80, 233, 470):
        part = STRATEGIES[name].run(bars[:k])
        np.testing.assert_array_equal(part.position, full.position[:k])
        for name_, series in {**part.overlays, **part.panel}.items():
            ref = {**full.overlays, **full.panel}[name_][:k]
            np.testing.assert_allclose(series, ref, equal_nan=True, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_long_only_keeps_the_long_trades(name):
    bars = random_walk(seed=7)
    both = STRATEGIES[name].run(bars).position
    long_only = STRATEGIES[name].run(bars, side="long_only").position
    np.testing.assert_array_equal(long_only, np.where(both > 0, both, 0))
    assert (STRATEGIES[name].run(bars, side="short_only").position <= 0).all()


def test_sma_cross_follows_the_trend():
    bars = make_bars(np.r_[np.linspace(100, 200, 50), np.linspace(200, 100, 50)])
    pos = STRATEGIES["sma_cross"].run(bars, {"fast": 3, "slow": 10}).position
    assert (pos[:9] == 0).all() and (pos[9:50] == 1).all() and (pos[-30:] == -1).all()


def test_params_are_validated():
    s = STRATEGIES["sma_cross"]
    assert s.resolve({"fast": "5"}) == {"fast": 5, "slow": 30}
    with pytest.raises(ValueError):
        s.resolve({"fast": 2.5})
    with pytest.raises(ValueError):
        s.resolve({"nope": 1})
    with pytest.raises(ValueError):
        s.run(random_walk(), {"fast": 40, "slow": 30})


def test_hold_entries_win_and_exits_only_flatten_their_side():
    t, f = True, False
    le = np.array([t, f, f, f, f, f])
    se = np.array([f, f, t, f, f, f])
    lx = np.array([f, t, f, f, t, f])  # first long exit -> flat; the later one must not touch the short
    sx = np.array([f, f, f, f, f, t])
    assert hold(le, se, lx, sx).tolist() == [1, 0, -1, -1, -1, 0]


# --- engine --------------------------------------------------------------------------------------------------------

def test_engine_fills_at_next_open_with_costs():
    bars = make_bars([100.5, 101.5, 102.5, 103.5], open_=[100, 101, 102, 103])
    res = backtest(bars, [1, 1, 0, 0], fee_bps=10, slippage_bps=0, capital=1000)
    qty = 1000 / 101
    cash = -1000 * 0.001  # bought 1000 notional at 101 with a 10 bps fee
    assert res.position.tolist() == [0, 1, 1, 0]
    assert res.equity[0] == 1000 and res.equity[1] == pytest.approx(cash + qty * 101.5)
    final = cash + qty * 103 * (1 - 0.001)
    assert res.equity[-1] == pytest.approx(final)
    (t,) = res.trades
    assert (t.side, t.entry_bar, t.exit_bar, t.entry_price, t.exit_price) == (1, 1, 3, 101, 103)
    assert t.pnl == pytest.approx(final - 1000) and t.fees == pytest.approx(1 + qty * 103 * 0.001)
    assert res.metrics["trades"] == 1 and res.metrics["total_return"] == pytest.approx(final / 1000 - 1)


def test_engine_flip_is_two_trades_and_slippage_hurts_both_sides():
    bars = make_bars([100.0] * 5)
    res = backtest(bars, [1, -1, -1, 0, 0], fee_bps=0, slippage_bps=10, capital=1000)
    long, short = res.trades
    assert (long.side, long.entry_bar, long.exit_bar) == (1, 1, 2)
    assert (short.side, short.entry_bar, short.exit_bar) == (-1, 2, 4)  # target 0 after bar 3 fills at bar 4
    assert long.entry_price == pytest.approx(100.1) and long.exit_price == pytest.approx(99.9)
    assert short.entry_price == pytest.approx(99.9) and short.exit_price == pytest.approx(100.1)
    assert long.pnl < 0 and short.pnl < 0 and res.equity[-1] < 1000


def test_engine_close_execution_and_open_trade():
    bars = make_bars([100.0, 110.0, 121.0])
    res = backtest(bars, [1, 1, 1], fee_bps=0, slippage_bps=0, execution="close", capital=100)
    assert res.equity.tolist() == pytest.approx([100, 110, 121])
    assert res.trades[0].exit_bar is None and res.trades[0].pnl == pytest.approx(21)
    assert res.metrics["trades"] == 0 and res.metrics["open_trade"]


def test_engine_short_profits_when_price_falls():
    bars = make_bars([100.0, 90.0, 80.0], open_=[100.0, 90.0, 80.0])
    res = backtest(bars, [-1, -1, -1], fee_bps=0, slippage_bps=0, capital=100)
    assert res.equity[-1] == pytest.approx(100 + 100 / 90 * 10)


# --- data ----------------------------------------------------------------------------------------------------------

def test_load_bars_matches_the_live_builder_and_reads_segments_and_wal(tmp_path):
    rows = [trade("BTCUSDT", i, T0 + i * 1000, price=100 + i, n=1 + i % 3, sell=i % 2 == 0) for i in range(40)]
    rows += [trade("ETHUSDT", i, T0 + i * 1000 + 1) for i in range(40)]
    rows += [trade("BTCUSDT", 40 + i, T0 + HOUR_MS + i * 1000, price=50.0) for i in range(30)]  # next hour: WAL only
    WalWriter(tmp_path, EX, fsync=False).write(rows)
    compact_hour(tmp_path, EX, T0)
    stats = LoadStats()
    bars = load_bars(tmp_path, EX, "btcusdt", kind="tick", threshold=7, stats=stats)
    ref, b = [], TickBarBuilder("BTCUSDT", 7)
    for r in rows:
        if r[0] == "BTCUSDT":
            ref += b.update(r[6], r[2], r[3], r[5] - r[4] + 1, r[7])
    assert len(bars) == len(ref) > 5
    assert bars.close.tolist() == [x.close for x in ref] and bars.t_open.tolist() == [x.t_open for x in ref]
    assert bars.n_trades.tolist() == [x.n_trades for x in ref]
    assert (stats.segments, stats.wal_hours, stats.trades, stats.gaps) == (1, 1, 70, 0)


def test_gap_drops_the_partial_bar(tmp_path):
    rows = [trade("A", i, T0 + i) for i in range(5)] + [trade("A", i, T0 + i) for i in range(8, 12)]
    WalWriter(tmp_path, EX, fsync=False).write(rows)
    stats = LoadStats()
    bars = load_bars(tmp_path, EX, "A", kind="tick", threshold=3, stats=stats)
    assert stats.gaps == 1 and bars.n_trades.tolist() == [3, 3]  # trades 3,4 were dropped with the gap


def test_time_bars_and_bars_per_day(tmp_path):
    b = TimeBarBuilder("A", 60)
    out = []
    for ts, p in [(1_000, 1.0), (59_999, 2.0), (60_000, 3.0), (185_000, 4.0)]:
        out += b.update(ts, p, 1.0, 1, False)
    assert [(x.open, x.close, x.n_trades) for x in out] == [(1.0, 2.0, 2), (3.0, 3.0, 1)]
    rows = [trade("A", i, T0 + i * 36_000, qty=2.0, price=10.0) for i in range(100)]  # 100 trades in one hour
    WalWriter(tmp_path, EX, fsync=False).write(rows)
    act = activity(tmp_path, EX, "A")
    assert act["trades"] == 100 and act["volume"] == 200 and act["dollar"] == 2000 and act["days"] == pytest.approx(1 / 24)
    assert suggest_threshold("tick", act, 24 * 10) == pytest.approx(10)
    assert suggest_threshold("time", act, 1440) == 60
    assert len(load_bars(tmp_path, EX, "A", kind="dollar", bars_per_day=24 * 4)) in (3, 4)


def test_load_bars_all_equals_one_symbol_at_a_time(tmp_path):
    rng = np.random.default_rng(5)
    rows = []
    for k, sym in enumerate(["AAA", "BBB", "CCC"]):
        n = 300 * (k + 1)  # different activity -> different per-symbol thresholds
        ts = np.sort(rng.integers(T0, T0 + 2 * HOUR_MS, n))
        rows += [trade(sym, i, int(t), price=float(10 * (k + 1) + rng.normal()), qty=float(rng.uniform(0.1, 3)),
                       sell=bool(rng.integers(2))) for i, t in enumerate(ts)]
    WalWriter(tmp_path, EX, fsync=False).write(rows)
    compact_hour(tmp_path, EX, T0)  # first hour from a segment, second from the WAL
    for kind in ("dollar", "tick_imbalance", "time"):
        stats = LoadStats()
        every = load_bars_all(tmp_path, EX, kind=kind, bars_per_day=24 * 20, stats=stats)
        assert sorted(every) == ["AAA", "BBB", "CCC"] and stats.trades == 1800 and stats.hours == 2
        for sym, bars in every.items():
            one = load_bars(tmp_path, EX, sym, kind=kind, bars_per_day=24 * 20)
            assert bars.threshold == one.threshold and len(bars) == len(one) > 5
            np.testing.assert_array_equal(bars.close, one.close)
            np.testing.assert_array_equal(bars.t_close, one.t_close)
    assert sorted(load_bars_all(tmp_path, EX, ["bbb", "ccc"], kind="tick", threshold=50)) == ["BBB", "CCC"]


def test_scan_runs_every_symbol_and_summarizes():
    bars = {"UP": make_bars(np.linspace(100, 200, 200)), "DOWN": make_bars(np.linspace(200, 100, 200)),
            "SHORT": make_bars(np.linspace(100, 110, 20))}
    out = scan(bars, STRATEGIES["sma_cross"], {"fast": 5, "slow": 20}, "long_only", min_bars=50, fee_bps=0,
               slippage_bps=0)
    assert [s["symbol"] for s in out["skipped"]] == ["SHORT"]
    rows = {r["symbol"]: r for r in out["rows"]}
    assert rows["UP"]["total_return"] > 0.5 and rows["DOWN"]["total_return"] == 0 and rows["DOWN"]["trades"] == 0
    sm = out["summary"]
    assert sm["symbols"] == 2 and sm["profitable"] == 0.5
    assert sm["equal_weight_return"] == pytest.approx((rows["UP"]["total_return"] + 0) / 2)
    # UP wins in and out of sample on every split; DOWN never trades, so it has no Sharpe to deflate
    assert sm["pbo"] == 0 and 0.5 < rows["UP"]["dsr"] <= 1 and np.isnan(rows["DOWN"]["dsr"])


# --- vision import -------------------------------------------------------------------------------------------------

def vision_zip(rows, header=True, micros=False) -> bytes:
    lines = ["agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker"] if header else []
    for agg, ts, price, sell in rows:
        lines.append(f"{agg},{price},0.5,{agg * 10},{agg * 10 + 1},{ts * 1000 if micros else ts},{str(sell).lower()}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("X-aggTrades-2023-11-14.csv", "\n".join(lines) + "\n")
    return buf.getvalue()


def test_parse_day_handles_header_and_microseconds():
    rows = [(1, T0 + 5, 100.0, True), (2, T0 + 6, 101.0, False), (2, T0 + 6, 101.0, False)]
    for header, micros in ((True, False), (False, True)):
        t = parse_day(vision_zip(rows, header, micros))
        assert t["agg_id"].to_pylist() == [1, 2] and t["ts"].to_pylist() == [T0 + 5, T0 + 6]
        assert t["is_sell"].to_pylist() == [True, False] and t["last_id"].to_pylist() == [11, 21]


def test_import_days_merges_symbols_and_is_idempotent(tmp_path):
    days = {"AAA": [(1, T0 + 10, 1.0, False), (2, T0 + HOUR_MS + 10, 2.0, True)], "BBB": [(7, T0 + 20, 5.0, False)]}
    fake = lambda symbol, day: vision_zip(days[symbol]) if day == date(2023, 11, 14) else None  # noqa: E731
    out = import_days(tmp_path, ["aaa", "BBB"], date(2023, 11, 14), date(2023, 11, 16), "hist", download=fake)
    assert out == {"AAA": 2, "BBB": 1}
    assert load_manifest(tmp_path, "hist") == {"AAA": ["2023-11-14"], "BBB": ["2023-11-14"]}
    got = [(r[0], r[1], r[7]) for r in trade_stream(tmp_path, "hist")]
    assert got == [("AAA", 1, False), ("BBB", 7, False), ("AAA", 2, True)]
    assert import_days(tmp_path, ["AAA"], date(2023, 11, 14), date(2023, 11, 15), "hist", download=fake) == {"AAA": 0}
    import_days(tmp_path, ["AAA"], date(2023, 11, 14), date(2023, 11, 15), "hist", force=True, download=fake)
    assert len(list(trade_stream(tmp_path, "hist"))) == 3


# --- UI server -----------------------------------------------------------------------------------------------------

def test_api_and_http_server(tmp_path):
    rng = np.random.default_rng(3)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 3000)))
    WalWriter(tmp_path, EX, fsync=False).write(
        [trade("BTCUSDT", i, T0 + i * 1000, price=float(p), sell=bool(i % 3)) for i, p in enumerate(prices)])
    compact_hour(tmp_path, EX, T0)
    api = Api(tmp_path)
    meta = api.meta()
    assert meta["exchanges"][EX]["symbols"] == ["BTCUSDT"] and len(meta["strategies"]) == len(STRATEGIES)
    req = {"exchange": EX, "symbol": "btcusdt", "kind": "tick", "size_mode": "threshold", "size": 20,
           "strategy": "bollinger", "params": {"n": "10"}, "side": "long_only", "fee_bps": 2}
    out = api.run(req)
    json.dumps(out, allow_nan=False)
    assert out["info"]["bars"] == 150 and len(out["result"]["equity"]) == 150
    assert out["signal"]["params"] == {"n": 10, "k": 2.0} and min(out["result"]["position"]) >= 0
    assert api.run(req)["info"]["cached"]
    with pytest.raises(ValueError):
        api.run({**req, "strategy": "nope"})
    scanned = api.scan({k: v for k, v in req.items() if k != "symbol"})
    json.dumps(scanned, allow_nan=False)
    assert [r["symbol"] for r in scanned["rows"]] == ["BTCUSDT"] and scanned["rows"][0]["agg_trades"] == 3000
    assert scanned["rows"][0]["total_return"] == pytest.approx(out["result"]["metrics"]["total_return"])

    server = make_server(tmp_path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"lightweight-charts" in urllib.request.urlopen(base + "/").read()
        assert EX in json.load(urllib.request.urlopen(base + "/api/meta"))["exchanges"]
        post = urllib.request.Request(base + "/api/run", json.dumps({**req, "size": -1}).encode(), method="POST",
                                      headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(post)
        assert e.value.code == 400 and "positive" in json.load(e.value)["error"]
    finally:
        server.shutdown()
        server.server_close()
