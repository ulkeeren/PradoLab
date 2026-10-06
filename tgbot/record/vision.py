"""Import Binance's public aggTrade history (data.binance.vision) into the recording layout.

    python -m tgbot.record vision --root E:\\tgdata --symbols BTCUSDT,ETHUSDT --start 2026-09-01 --end 2026-10-01

The daily USDT-M files hold the same rows as the live aggTrade stream (agg_id, price, qty, first_id, last_id, time,
is_buyer_maker). They become hourly Parquet segments under exchange=binance_futures_hist, so replay and backtests
read them like recorded data. The separate exchange id keeps them out of the recorder's hours (compaction skips an
hour that already has a segment). Every file is checked against its published SHA-256; re-importing a day replaces
that symbol's rows. Imported days are listed in meta/exchange=<id>/imported.json.
"""
import hashlib
import io
import json
import logging
import os
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .store import SCHEMA, WRITE_OPTS, segment_path
from .wal import HOUR_MS

log = logging.getLogger("tgbot.record")

BASE = "https://data.binance.vision/data/futures/um/daily/aggTrades"
EXCHANGE = "binance_futures_hist"
CSV_COLS = ["agg_id", "price", "qty", "first_id", "last_id", "ts", "is_sell"]  # is_buyer_maker == aggressor sold


def day_url(symbol: str, day: date) -> str:
    return f"{BASE}/{symbol}/{symbol}-aggTrades-{day:%Y-%m-%d}.zip"


def _get(url: str, retries: int = 4) -> bytes | None:
    """Body of `url`; None on 404 (no file for that symbol/day)."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tgbot"}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == retries - 1:
                raise
        except OSError:  # URLError, resets, timeouts
            if attempt == retries - 1:
                raise
        time.sleep(2**attempt)


def download_day(symbol: str, day: date) -> bytes | None:
    """The day's zip, verified against its .CHECKSUM file; None if Binance has no file for it."""
    url = day_url(symbol, day)
    data = _get(url)
    if data is None:
        return None
    checksum = _get(url + ".CHECKSUM")
    if checksum is None:
        log.warning("%s has no published checksum, importing unverified", url)
    elif checksum.split()[0].decode() != hashlib.sha256(data).hexdigest():
        raise ValueError(f"SHA-256 mismatch for {url}")
    return data


def parse_day(zip_bytes: bytes) -> pa.Table:
    """Daily zip -> table of SCHEMA's columns minus symbol, ts in ms, sorted by agg_id without duplicates."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        raw = z.read(z.namelist()[0])
    types = {"agg_id": pa.int64(), "price": pa.float64(), "qty": pa.float64(), "first_id": pa.int64(),
             "last_id": pa.int64(), "ts": pa.int64(), "is_sell": pa.bool_()}
    t = pacsv.read_csv(
        io.BytesIO(raw),
        read_options=pacsv.ReadOptions(column_names=CSV_COLS, skip_rows=0 if raw[:1].isdigit() else 1),  # header?
        convert_options=pacsv.ConvertOptions(column_types=types),
    )
    if len(t) and pc.max(t["ts"]).as_py() > 10**14:  # microsecond timestamps
        t = t.set_column(CSV_COLS.index("ts"), "ts", pc.divide(t["ts"], 1000))
    _, first = np.unique(t["agg_id"].to_numpy(), return_index=True)
    return t.take(pa.array(first))


def write_day(root, symbol: str, day: pa.Table, exchange: str = EXCHANGE) -> int:
    """Merge one symbol's trades into the hourly segments they fall in, replacing that symbol's previous rows."""
    t = day.add_column(0, "symbol", pa.array([symbol] * len(day), pa.string())).select(SCHEMA.names).cast(SCHEMA)
    hours = t["ts"].to_numpy() // HOUR_MS * HOUR_MS
    for h in np.unique(hours):
        part = t.filter(pa.array(hours == h))
        path = segment_path(root, exchange, int(h))
        if os.path.exists(path):
            old = pq.read_table(path).cast(SCHEMA)
            part = pa.concat_tables([old.filter(pc.not_equal(old["symbol"], symbol)), part])
        part = part.sort_by([("symbol", "ascending"), ("agg_id", "ascending")])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        pq.write_table(part, tmp, **WRITE_OPTS)
        os.replace(tmp, path)
    return len(t)


def manifest_path(root, exchange: str = EXCHANGE) -> str:
    return os.path.join(root, "meta", f"exchange={exchange}", "imported.json")


def load_manifest(root, exchange: str = EXCHANGE) -> dict[str, list[str]]:
    path = manifest_path(root, exchange)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_manifest(root, exchange: str, manifest: dict):
    path = manifest_path(root, exchange)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=0, sort_keys=True)
    os.replace(path + ".tmp", path)


def import_days(root, symbols: list[str], start: date, end: date, exchange: str = EXCHANGE, force: bool = False,
                download=download_day) -> dict[str, int]:
    """Import the UTC days [start, end) for each symbol; returns rows imported per symbol.

    Days already in the manifest are skipped unless `force`. Days without a published file (before the listing,
    or not published yet: today's file appears the next day) are logged and skipped.
    """
    manifest = load_manifest(root, exchange)
    out = {}
    for symbol in (s.upper() for s in symbols):
        done = set(manifest.get(symbol, []))
        out[symbol] = 0
        day = start
        while day < end:
            if day.isoformat() in done and not force:
                log.info("%s %s already imported", symbol, day)
            else:
                t0 = time.perf_counter()
                data = download(symbol, day)
                if data is None:
                    log.warning("%s %s: no file on data.binance.vision", symbol, day)
                else:
                    n = write_day(root, symbol, parse_day(data), exchange)
                    out[symbol] += n
                    done.add(day.isoformat())
                    manifest[symbol] = sorted(done)
                    _save_manifest(root, exchange, manifest)
                    log.info("%s %s: %d aggTrades (%.1f MB) in %.1f s", symbol, day, n, len(data) / 1e6,
                             time.perf_counter() - t0)
            day += timedelta(days=1)
    return out
