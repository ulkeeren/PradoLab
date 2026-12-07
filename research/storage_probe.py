"""Measure how many bytes a real aggTrade stream costs in different storage layouts.

Captures Binance USDT-perp aggTrades (optionally incl. TradFi perps) for N seconds, then encodes
the same trades as: CSV, fixed-width rows, delta+zstd columns, Parquet (zstd). Also measures the
cost of replay-order reads. Daily volume is extrapolated from the exchange's own 24h trade counts,
not from the short capture window.

    python -m research.storage_probe --seconds 600 --tradfi --out research/storage_probe.json
"""
import argparse
import asyncio
import io
import json
import struct
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd

from pradolab.bars import BUILDERS
from pradolab.feed import FeedShard, FeedStats
from pradolab.symbols import _get, clock_offset_ms, load_universe


class Collector:
    def __init__(self):
        self.items = []

    def put(self, x):
        self.items.append(x)


async def capture(symbols, seconds):
    col = Collector()
    routes = dict.fromkeys(symbols, col)
    stats = FeedStats(0.0)
    shards = [FeedShard(i, symbols[o:o + 200], routes, stats) for i, o in enumerate(range(0, len(symbols), 200))]
    tasks = [asyncio.create_task(s.run()) for s in shards]
    await asyncio.sleep(seconds)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    return col.items


def z(data: bytes, level: int) -> int:
    return len(zstd.ZstdCompressor(level=level).compress(data))


def decimals(values, cap=10):
    """Smallest d such that every value is an exact multiple of 10^-d (float round-trip safe)."""
    for d in range(cap + 1):
        s = 10.0 ** d
        scaled = np.round(values * s)
        if np.all(np.abs(scaled / s - values) <= 1e-12 * np.maximum(1.0, np.abs(values))):
            return d
    return None


def encode_columns(items):
    """Per-symbol blocks: delta-coded integer columns, scaled prices/qty; returns raw bytes."""
    by_sym = {}
    for it in items:
        by_sym.setdefault(it[0], []).append(it)
    cols = {k: [] for k in ("agg", "n", "ts", "px", "qty", "side")}
    unscaled = 0
    for sym, rows in by_sym.items():
        rows.sort(key=lambda r: r[1])
        a = np.array([r[1] for r in rows], dtype=np.int64)
        ts = np.array([r[6] for r in rows], dtype=np.int64)
        n = np.array([r[5] - r[4] + 1 for r in rows], dtype=np.int32)
        px = np.array([r[2] for r in rows])
        qty = np.array([r[3] for r in rows])
        dp, dq = decimals(px), decimals(qty)
        if dp is None or dq is None:
            unscaled += 1
            dp, dq = 10, 10
        pxi = np.round(px * 10 ** dp).astype(np.int64)
        qi = np.round(qty * 10 ** dq).astype(np.int64)
        cols["agg"].append(np.diff(a, prepend=a[0]).astype(np.int32))
        cols["ts"].append(np.diff(ts, prepend=ts[0]).astype(np.int32))
        cols["n"].append(n)
        cols["px"].append(np.diff(pxi, prepend=pxi[0]))
        cols["qty"].append(qi)
        cols["side"].append(np.array([r[7] for r in rows], dtype=np.uint8))
    blobs = {k: np.concatenate(v).tobytes() for k, v in cols.items()}
    return blobs, len(by_sym), unscaled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--tradfi", action="store_true")
    ap.add_argument("--out", default="research/storage_probe.json")
    args = ap.parse_args()

    universe = load_universe(include_tradfi=args.tradfi)
    symbols = list(universe)
    tick = _get("/fapi/v1/ticker/24hr")
    daily_trades = sum(float(t["count"]) for t in tick if t["symbol"] in universe)
    print(f"{len(symbols)} symbols; exchange-reported trades/24h: {daily_trades:,.0f}", flush=True)

    items = asyncio.run(capture(symbols, args.seconds))
    n = len(items)
    n_actual = sum(i[5] - i[4] + 1 for i in items)
    print(f"captured {n:,} aggTrades ({n_actual:,} actual trades) in {args.seconds}s over {len({i[0] for i in items})} symbols", flush=True)
    items_time = sorted(items, key=lambda r: (r[6], r[1]))  # replay order

    res = {"symbols": len(symbols), "seconds": args.seconds, "agg_trades": n, "actual_trades": n_actual,
           "reported_trades_24h": daily_trades, "formats": {}}

    # 1. CSV
    csv = "\n".join(f"{s},{a},{p!r},{q!r},{f},{l},{t},{int(m)}" for s, a, p, q, f, l, t, m in items_time).encode()
    res["formats"]["csv"] = {"raw": len(csv), "zstd3": z(csv, 3), "zstd19": z(csv, 19)}

    # 2. fixed-width rows (symbol as u16): row-oriented, time ordered, what an append-only log would hold
    sid = {s: i for i, s in enumerate(symbols)}
    rowfmt = struct.Struct("<HqddqqqB")
    rows = b"".join(rowfmt.pack(sid[s], a, p, q, f, l, t, int(m)) for s, a, p, q, f, l, t, m in items_time)
    res["formats"]["row_struct"] = {"raw": len(rows), "zstd3": z(rows, 3), "zstd19": z(rows, 19)}

    # 3. columnar, delta + scaled ints, zstd per column
    t0 = time.perf_counter()
    blobs, nsym, unscaled = encode_columns(items)
    enc_s = time.perf_counter() - t0
    raw = sum(len(b) for b in blobs.values())
    c3 = sum(z(b, 3) for b in blobs.values())
    c19 = sum(z(b, 19) for b in blobs.values())
    res["formats"]["col_delta"] = {"raw": raw, "zstd3": c3, "zstd19": c19, "encode_s": round(enc_s, 3),
                                   "symbols_not_exactly_scalable": unscaled,
                                   "per_column_zstd3": {k: z(b, 3) for k, b in blobs.items()}}
    dec = zstd.ZstdDecompressor()
    packed = {k: zstd.ZstdCompressor(level=3).compress(b) for k, b in blobs.items()}
    t0 = time.perf_counter()
    for k, b in packed.items():
        np.frombuffer(dec.decompress(b), dtype=np.uint8)
    res["formats"]["col_delta"]["decode_s"] = round(time.perf_counter() - t0, 4)

    # 4. Parquet (zstd), sorted by symbol, agg_id (plain floats) and with delta-encoded ints
    srt = sorted(items, key=lambda r: (r[0], r[1]))
    table = pa.table({
        "symbol": [r[0] for r in srt], "agg_id": pa.array([r[1] for r in srt], pa.int64()),
        "price": pa.array([r[2] for r in srt], pa.float64()), "qty": pa.array([r[3] for r in srt], pa.float64()),
        "first_id": pa.array([r[4] for r in srt], pa.int64()), "last_id": pa.array([r[5] for r in srt], pa.int64()),
        "ts": pa.array([r[6] for r in srt], pa.int64()), "is_sell": pa.array([r[7] for r in srt], pa.bool_()),
    })
    for name, kw in {
        "parquet_zstd3": dict(compression="zstd", compression_level=3),
        "parquet_zstd19": dict(compression="zstd", compression_level=19),
        "parquet_delta_zstd3": dict(compression="zstd", compression_level=3, use_dictionary=["symbol"],
                                    column_encoding={"agg_id": "DELTA_BINARY_PACKED", "first_id": "DELTA_BINARY_PACKED",
                                                     "last_id": "DELTA_BINARY_PACKED", "ts": "DELTA_BINARY_PACKED",
                                                     "price": "BYTE_STREAM_SPLIT", "qty": "BYTE_STREAM_SPLIT"}),
    }.items():
        try:
            buf = io.BytesIO()
            pq.write_table(table, buf, **kw)
            res["formats"][name] = {"size": buf.tell()}
            if name == "parquet_zstd3":
                pq_bytes = buf.getvalue()
        except Exception as e:
            res["formats"][name] = {"error": repr(e)[:120]}

    # 5. replay-order read speed from Parquet through DuckDB (ORDER BY ts, agg_id)
    try:
        import duckdb
        open("research/_probe.parquet", "wb").write(pq_bytes)
        con = duckdb.connect()
        t0 = time.perf_counter()
        cnt = con.execute("SELECT count(*) FROM (SELECT * FROM 'research/_probe.parquet' ORDER BY ts, agg_id)").fetchone()[0]
        res["duckdb_replay_order_read_s"] = round(time.perf_counter() - t0, 3)
        res["duckdb_rows"] = cnt
    except Exception as e:
        res["duckdb_error"] = repr(e)[:120]

    # 6. bars: bytes per row (generate plenty of bars by using tiny thresholds)
    bars = []
    for sym, th in list(universe.items()):
        builders = [BUILDERS[k](sym, th.for_kind(k) / 100 if not k.endswith(("_run", "_imbalance")) else max(5.0, th.tick / 100)) for k in BUILDERS]
        for it in (i for i in items_time if i[0] == sym):
            for b in builders:
                bars += b.update(it[6], it[2], it[3], it[5] - it[4] + 1, it[7])
    res["bars_generated"] = len(bars)
    if bars:
        t = pa.table({k: [getattr(b, k) for b in bars] for k in ("symbol", "kind", "threshold", "t_open", "t_close", "open", "high", "low", "close", "n_agg", "n_trades", "buy_qty", "sell_qty", "buy_usd", "sell_usd")})
        buf = io.BytesIO()
        pq.write_table(t, buf, compression="zstd", compression_level=3)
        res["bar_parquet_bytes_per_row"] = buf.tell() / len(bars)
        res["bar_raw_bytes_per_row"] = 15 * 8

    # extrapolation from the exchange's own 24h trade count and the measured actual-trades/aggTrade ratio
    ratio = n_actual / n if n else 1.0
    daily_agg = daily_trades / ratio
    res["actual_trades_per_aggtrade"] = round(ratio, 3)
    res["daily_agg_trades_est"] = daily_agg
    res["per_day_gb"] = {}
    for name, f in res["formats"].items():
        size = f.get("zstd3") or f.get("size")
        if size:
            res["per_day_gb"][name] = round(size / n * daily_agg / 1e9, 3)
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "formats"}, indent=1))
    for k, v in res["formats"].items():
        print(k, v if "per_column_zstd3" not in v else {a: b for a, b in v.items() if a != "per_column_zstd3"})


if __name__ == "__main__":
    main()
