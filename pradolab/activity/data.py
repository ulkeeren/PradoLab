"""Per-minute activity from the recorded trades, cached by day.

For every minute: the number of aggTrades and their USD volume for the whole market (symbol "ALL") and for a few
chosen symbols, plus each chosen symbol's last price (for returns and realized volatility). One aggTrade is one
taker order's fills at one price, so a count is closer to "orders that hit the book" than to raw fills.

Cache: ROOT/ml/activity/minutes/<exchange>/<date>.parquet, columns minute (epoch ms), symbol, trades, usd, last.
A day is rebuilt when its source has more hour files, or a newer one, than when it was cached; today's
unfinished hours are read but the day is rebuilt next time.
"""
import glob
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT")
MIN = 60_000


def _hours(root, exchange, date):
    return sorted(glob.glob(os.path.join(root, "trades", f"exchange={exchange}", f"date={date}", "hour=*", "*.parquet")))


def dates(root, exchange) -> list[str]:
    return sorted(os.path.basename(p)[5:] for p in glob.glob(os.path.join(root, "trades", f"exchange={exchange}", "date=*")))


def hour_minutes(path, symbols=SYMBOLS) -> dict[str, np.ndarray]:
    """One hour file -> {minute, symbol, trades, usd, last} rows for ALL and each symbol present."""
    t = pq.read_table(path, columns=["symbol", "ts", "price", "qty"])
    if t.num_rows == 0:
        return {}
    ts = t["ts"].to_numpy()
    px = t["price"].to_numpy()
    usd = px * t["qty"].to_numpy()
    h0 = int(ts.min()) // 3_600_000 * 3_600_000
    m = ((ts - h0) // MIN).clip(0, 59)
    out = {"minute": [], "symbol": [], "trades": [], "usd": [], "last": []}

    def add(name, mm, uu, tt, pp):
        n = np.bincount(mm, minlength=60)
        v = np.bincount(mm, weights=uu, minlength=60)
        last = np.full(60, np.nan)
        if pp is not None:
            o = np.lexsort((tt, mm))  # by minute, then time: the last row of each minute is its last trade
            ends = np.flatnonzero(np.diff(mm[o], append=60) != 0)
            last[mm[o][ends]] = pp[o][ends]
        keep = n > 0
        out["minute"].append(h0 + np.flatnonzero(keep) * MIN)
        out["symbol"] += [name] * int(keep.sum())
        out["trades"].append(n[keep])
        out["usd"].append(v[keep])
        out["last"].append(last[keep])

    add("ALL", m, usd, ts, None)
    sym = t["symbol"].to_numpy(zero_copy_only=False)
    for s in symbols:
        k = sym == s
        if k.any():
            add(s, m[k], usd[k], ts[k], px[k])
    return {"minute": np.concatenate(out["minute"]), "symbol": np.array(out["symbol"]),
            "trades": np.concatenate(out["trades"]).astype(np.int64), "usd": np.concatenate(out["usd"]),
            "last": np.concatenate(out["last"])}


def day_minutes(root, exchange, date, symbols=SYMBOLS, log=print) -> pa.Table | None:
    """The cached minute table of one day, (re)built from its hour files when they changed."""
    hours = _hours(root, exchange, date)
    if not hours:
        return None
    cache = os.path.join(root, "ml", "activity", "minutes", exchange, f"{date}.parquet")
    stamp = {"hours": len(hours), "mtime": max(os.path.getmtime(h) for h in hours), "symbols": list(symbols)}
    if os.path.exists(cache):
        t = pq.read_table(cache)
        if json.loads((t.schema.metadata or {}).get(b"stamp", b"{}")) == stamp:
            return t
    parts = [hour_minutes(h, symbols) for h in hours]
    parts = [p for p in parts if p]
    cols = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    t = pa.table(cols).replace_schema_metadata({"stamp": json.dumps(stamp)})
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = cache + ".tmp"
    pq.write_table(t, tmp)
    os.replace(tmp, cache)
    log(f"activity: cached {date} ({len(hours)} hours)")
    return t


def minutes(root, exchange="binance_futures", start=None, end=None, symbols=SYMBOLS, log=print) -> dict:
    """{symbol: (minute_ms, trades, usd, last)} over [start, end] dates (inclusive, 'YYYY-MM-DD'), sorted by minute."""
    tabs = [day_minutes(root, exchange, d, symbols, log) for d in dates(root, exchange)
            if (start is None or d >= start) and (end is None or d <= end)]
    tabs = [t for t in tabs if t is not None]
    if not tabs:
        return {}
    t = pa.concat_tables(tabs)
    sym = t["symbol"].to_numpy(zero_copy_only=False)
    out = {}
    for s in np.unique(sym):
        k = sym == s
        mi = t["minute"].to_numpy()[k]
        o = np.argsort(mi, kind="stable")
        out[str(s)] = tuple(t[c].to_numpy()[k][o] for c in ("minute", "trades", "usd", "last"))
    return out


def dense(minute, values, t0, t1, fill=0.0) -> np.ndarray:
    """values on the full minute grid [t0, t1) (epoch ms), `fill` where a minute had no row."""
    g = np.full((t1 - t0) // MIN, fill, dtype=float)
    i = (minute - t0) // MIN
    k = (i >= 0) & (i < len(g))
    g[i[k]] = values[k]
    return g
