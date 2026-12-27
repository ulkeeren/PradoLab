"""Binance USDT-M data a realistic backtest needs besides trades: funding, mark prices, margin brackets.

    python -m pradolab.record futures --root E:\\tgdata [--exchange binance_futures] [--symbols all] [--no-mark]

- Funding settlements (rate and the mark price used for them) from GET /fapi/v1/fundingRate without a symbol, which
  returns every symbol's settlements; paged by time. One file per venue: funding.parquet (symbol, ts, rate, mark).
- 1-minute mark price candles from GET /fapi/v1/markPriceKlines, one file per symbol: mark_1m/<SYMBOL>.parquet.
  Binance liquidates on the mark price, which wicks less than the last trade.
- Maintenance-margin brackets (rate and maintenance amount per notional tier, max leverage) from the public endpoint
  behind binance.com's leverage table; the official one needs an API key. Saved as dated snapshots, only when they
  changed.

Layout: <root>/futures/exchange=<venue>/... The imported history (binance_futures_hist) is the same market, so it
uses the binance_futures venue. Defaults cover the recording's own range and symbols; reruns only fetch what is
missing at the ends of each symbol's mark price file.
"""
import glob
import gzip
import json
import logging
import math
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .store import atomic_write

log = logging.getLogger("pradolab.record")

REST = "https://fapi.binance.com"
BRACKETS_URL = "https://www.binance.com/bapi/futures/v1/friendly/future/common/brackets"
MINUTE_MS = 60_000
FUNDING_SCHEMA = pa.schema([("symbol", pa.string()), ("ts", pa.int64()), ("rate", pa.float64()),
                            ("mark", pa.float64())])
MARK_SCHEMA = pa.schema([("ts", pa.int64()), ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()),
                         ("close", pa.float64())])


def venue(exchange: str) -> str:
    return exchange.split("+")[0].removesuffix("_hist")  # "binance_futures+binance_futures_hist" reads both


def futures_dir(root, exchange: str) -> str:
    return os.path.join(root, "futures", f"exchange={venue(exchange)}")


def request_json(url: str, body: bytes | None = None, retries: int = 7):
    """GET (or POST `body`) and parse JSON. Waits as told on 429/418, backs off on network and 5xx errors, and
    sleeps out the minute when the IP's request weight gets close to Binance's 2400/min."""
    headers = {"User-Agent": "rest-client/1.0", "Accept-Encoding": "gzip"}  # 2-3x less on the line the recorder shares
    if body is not None:
        headers["Content-Type"] = "application/json"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=30) as r:
                used = int(r.headers.get("x-mbx-used-weight-1m") or 0)
                raw = r.read()
            data = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
            if used > 1800:
                time.sleep(61 - time.time() % 60)
            return data
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                wait = float(e.headers.get("Retry-After") or 60)
                log.warning("rate limited (%d), waiting %.0f s", e.code, wait)
                time.sleep(wait)
                continue
            if e.code < 500 or attempt == retries - 1:
                raise
        except OSError:  # URLError, resets, timeouts
            if attempt == retries - 1:
                raise
        time.sleep(2**attempt / 4)  # 16 s in all; Binance's hosts cut one new connection in six (Dec 2026), at once
    raise RuntimeError(f"giving up on {url}")


def _merge(path: str, new: pa.Table, keys: list[str], schema: pa.Schema) -> int:
    """Upsert `new` into the Parquet file at `path` on `keys` (new rows win); returns the row count."""
    t = new.cast(schema)
    if os.path.exists(path):
        t = pa.concat_tables([t, pq.read_table(path).cast(schema)])  # new rows first, so they win below
    if len(t):
        cols = [t[k].to_numpy(zero_copy_only=False) for k in keys]
        cols = [np.unique(c, return_inverse=True)[1] if c.dtype == object else c for c in cols]  # strings -> codes
        order = np.lexsort([np.arange(len(t)), *cols[::-1]])  # by keys, then new before old
        first = np.ones(len(t), dtype=bool)
        first[1:] = np.any([c[order][1:] != c[order][:-1] for c in cols], axis=0)
        t = t.take(pa.array(order[first]))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # delta ints + byte-stream-split floats: 1m mark candles take ~40% less space than plain zstd
    enc = {f.name: "DELTA_BINARY_PACKED" if pa.types.is_integer(f.type) else "BYTE_STREAM_SPLIT"
           for f in schema if pa.types.is_integer(f.type) or pa.types.is_floating(f.type)}
    atomic_write(path, lambda fh: pq.write_table(t, fh, compression="zstd", column_encoding=enc,
                                                  use_dictionary=[f.name for f in schema if f.name not in enc]))
    return len(t)


# --- funding -------------------------------------------------------------------------------------------------------

def fetch_funding(start_ms: int, end_ms: int, get=request_json, pause: float = 0.65) -> list[tuple]:
    """Every symbol's funding settlements in [start_ms, end_ms) as (symbol, ts, rate, mark price or NaN).

    The endpoint allows 500 calls per 5 minutes per IP, hence `pause`.
    """
    out, t = [], start_ms
    while t < end_ms:
        page = get(f"{REST}/fapi/v1/fundingRate?startTime={t}&endTime={end_ms - 1}&limit=1000")
        out += [(r["symbol"], int(r["fundingTime"]), float(r["fundingRate"]),
                 float(r["markPrice"]) if r.get("markPrice") else math.nan) for r in page]
        if len(page) < 1000:
            break
        last = max(int(r["fundingTime"]) for r in page)
        t = last if last > t else last + 1  # re-read the last millisecond: a page may end inside it
        time.sleep(pause)
    return out


def store_funding(root, exchange: str, rows: list[tuple]) -> int:
    cols = list(zip(*rows)) if rows else [[]] * 4
    new = pa.table({n: pa.array(list(c), type=FUNDING_SCHEMA.field(n).type) for n, c in zip(FUNDING_SCHEMA.names, cols)})
    return _merge(os.path.join(futures_dir(root, exchange), "funding.parquet"), new, ["symbol", "ts"], FUNDING_SCHEMA)


def load_funding(root, exchange: str, symbols=None, start_ms=None, end_ms=None) -> dict[str, dict]:
    """{SYMBOL: {"ts", "rate", "mark"} numpy arrays sorted by ts} for settlements in [start_ms, end_ms)."""
    path = os.path.join(futures_dir(root, exchange), "funding.parquet")
    if not os.path.exists(path):
        return {}
    filters = []
    if symbols:
        filters.append(("symbol", "in", sorted({n for s in symbols for n in (s, s.upper())})))  # Hyperliquid: kPEPE
    if start_ms is not None:
        filters.append(("ts", ">=", start_ms))
    if end_ms is not None:
        filters.append(("ts", "<", end_ms))
    t = pq.read_table(path, filters=filters or None).sort_by([("symbol", "ascending"), ("ts", "ascending")])
    sym = t["symbol"].to_numpy(zero_copy_only=False)
    cols = {c: t[c].to_numpy() for c in ("ts", "rate", "mark")}
    cuts = np.flatnonzero(sym[1:] != sym[:-1]) + 1
    return {sym[a]: {c: v[a:b] for c, v in cols.items()} for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(sym)]) if b > a}


def funding_coverage(root, exchange: str) -> tuple[int, int] | None:
    """(first, last) settlement time stored for the venue."""
    path = os.path.join(futures_dir(root, exchange), "funding.parquet")
    if not os.path.exists(path):
        return None
    ts = pq.read_table(path, columns=["ts"])["ts"]
    return (pc.min(ts).as_py(), pc.max(ts).as_py()) if len(ts) else None


# --- mark price ----------------------------------------------------------------------------------------------------

def fetch_mark(symbol: str, start_ms: int, end_ms: int, get=request_json, pause: float = 0.1) -> list[tuple]:
    """1-minute mark price candles (open time, o, h, l, c) that open in [start_ms, end_ms)."""
    out, t = [], start_ms // MINUTE_MS * MINUTE_MS
    while t < end_ms:
        limit = min(1500, math.ceil((end_ms - t) / MINUTE_MS))
        page = get(f"{REST}/fapi/v1/markPriceKlines?symbol={quote(symbol)}&interval=1m&startTime={t}"
                   f"&endTime={end_ms - 1}&limit={limit}")  # quote: some symbol names are not ASCII
        out += [(int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4])) for k in page]
        if not page:
            break
        t = int(page[-1][0]) + MINUTE_MS
        time.sleep(pause)
    return out


def mark_path(root, exchange: str, symbol: str) -> str:
    return os.path.join(futures_dir(root, exchange), "mark_1m", f"{symbol}.parquet")


def store_mark(root, exchange: str, symbol: str, rows: list[tuple]) -> int:
    cols = list(zip(*rows)) if rows else [[]] * 5
    new = pa.table({n: pa.array(list(c), type=MARK_SCHEMA.field(n).type) for n, c in zip(MARK_SCHEMA.names, cols)})
    return _merge(mark_path(root, exchange, symbol), new, ["ts"], MARK_SCHEMA)


def load_mark(root, exchange: str, symbol: str, start_ms=None, end_ms=None) -> dict | None:
    """{"ts", "high", "low"} of the minutes that overlap [start_ms, end_ms); None when nothing is stored."""
    path = mark_path(root, exchange, symbol)
    if not os.path.exists(path):
        return None
    filters = []
    if start_ms is not None:
        filters.append(("ts", ">", start_ms - MINUTE_MS))
    if end_ms is not None:
        filters.append(("ts", "<", end_ms))
    t = pq.read_table(path, columns=["ts", "high", "low"], filters=filters or None).sort_by("ts")
    return {c: t[c].to_numpy() for c in ("ts", "high", "low")}


def missing_mark_ranges(root, exchange: str, symbol: str, start_ms: int, end_ms: int) -> list[tuple[int, int]]:
    """The parts of [start_ms, end_ms) before the first or after the last stored minute (holes are not tracked)."""
    path = mark_path(root, exchange, symbol)
    if not os.path.exists(path):
        return [(start_ms, end_ms)]
    ts = pq.read_table(path, columns=["ts"])["ts"]
    if not len(ts):
        return [(start_ms, end_ms)]
    first, last = pc.min(ts).as_py(), pc.max(ts).as_py() + MINUTE_MS
    out = []
    if start_ms < first:
        out.append((start_ms, min(first, end_ms)))
    if end_ms > last:
        out.append((max(last, start_ms), end_ms))
    return [(a, b) for a, b in out if b - a >= MINUTE_MS]


def update(root, exchange: str, symbols: list[str], start_ms: int, end_ms: int, mark: bool = True,
           get=request_json, workers: int = 4) -> dict:
    """Fetch and store funding (every symbol, the range plus 8 h on both sides so its ends are covered), the
    current brackets, and the missing 1-minute mark candles of `symbols` (`workers` symbols at a time; each has its
    own file, and `request_json` backs off when the shared weight limit gets close)."""
    pad = 8 * 3_600_000
    rows = fetch_funding(start_ms - pad, min(end_ms + pad, int(time.time() * 1000)), get)
    store_funding(root, exchange, rows)
    log.info("funding: %d settlements of %d symbols", len(rows), len({r[0] for r in rows}))
    snapshot = store_brackets(root, exchange, fetch_brackets(get))
    log.info("brackets: %s", snapshot or "unchanged")

    def one(symbol: str) -> int:
        n = 0
        for a, b in missing_mark_ranges(root, exchange, symbol, start_ms, end_ms):
            got = fetch_mark(symbol, a, b, get)
            if got:
                store_mark(root, exchange, symbol, got)
                n += len(got)
        return n

    candles = 0
    if mark:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for k, n in enumerate(pool.map(one, symbols), 1):
                candles += n
                if k % 100 == 0 or k == len(symbols):
                    log.info("mark price: %d/%d symbols, %d new candles", k, len(symbols), candles)
    return {"settlements": len(rows), "brackets": snapshot, "mark_candles": candles}


# --- brackets ------------------------------------------------------------------------------------------------------

def fetch_brackets(get=request_json) -> list[dict]:
    data = get(BRACKETS_URL, b"{}")
    return [{"symbol": b["symbol"], "brackets": [
        {"cap": r["bracketNotionalCap"], "mmr": r["bracketMaintenanceMarginRate"],
         "cum": r["cumFastMaintenanceAmount"], "max_leverage": r["maxOpenPosLeverage"]} for r in b["riskBrackets"]]}
        for b in data["data"]["brackets"]]


def store_brackets(root, exchange: str, brackets: list[dict]) -> str | None:
    """Save a dated snapshot unless it equals the newest one; returns the new file's path."""
    d = futures_dir(root, exchange)
    current = {b["symbol"]: b["brackets"] for b in brackets}
    if load_brackets(root, exchange) == current:
        return None
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"brackets-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json")
    atomic_write(path, lambda fh: fh.write(json.dumps(current, ensure_ascii=False).encode("utf-8")))
    return path


def load_brackets(root, exchange: str) -> dict[str, list[dict]]:
    """{SYMBOL: [{"cap", "mmr", "cum", "max_leverage"}, ...]} from the newest snapshot, tiers in ascending order."""
    saved = sorted(glob.glob(os.path.join(futures_dir(root, exchange), "brackets-*.json")))
    if not saved:
        return {}
    with open(saved[-1], encoding="utf-8") as f:
        return json.load(f)
