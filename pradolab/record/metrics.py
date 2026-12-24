"""Open interest and long/short ratios of Binance USDT-M perpetuals, one row every 5 minutes (TG-62).

    python -m pradolab.record metrics --root E:\\tgdata [--symbols BTCUSDT,ETHUSDT]

From the daily "metrics" files of data.binance.vision (BTCUSDT since 2020-09-01, ETHUSDT since 2021-12-01; a day is
published on the next one) into <root>/futures/exchange=binance_futures/metrics/<SYMBOL>.parquet. A rerun fetches only
the days that are missing. The files are small (12 KB), so round trips and not bandwidth set the pace; every request
passes the backfill's gate, which waits while the live recorder struggles.

- `oi`, `oi_usd`: open interest in coins and in USDT.
- `top_accounts`, `top_positions`: long/short ratio of Binance's "top traders", by number of accounts and by position
  size; `all_accounts`: the same count over every account. 2.0 means twice as much long as short. Every contract has a
  long and a short side, so these say who is on which side, not how much is long in total.
- `taker_ratio`: taker buy volume / taker sell volume.

Look-ahead: at 08:57:36 the REST twins of these files had the ratios and the open interest of 08:55, but the taker
ratio only of 08:50. So `ts` is the moment of a snapshot, while `taker_ratio` covers the 5 minutes AFTER `ts`: use it
one row late. A decision should leave a few minutes for publication anyway.
"""
import csv
import io
import logging
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..control import background
from . import backfill, futures

log = logging.getLogger("pradolab.record")

COLUMNS = {"sum_open_interest": "oi", "sum_open_interest_value": "oi_usd",
           "count_toptrader_long_short_ratio": "top_accounts", "sum_toptrader_long_short_ratio": "top_positions",
           "count_long_short_ratio": "all_accounts", "sum_taker_long_short_vol_ratio": "taker_ratio"}
SCHEMA = pa.schema([("ts", pa.int64()), *((c, pa.float64()) for c in COLUMNS.values())])


def path(root, symbol: str) -> str:
    return os.path.join(futures.futures_dir(root, backfill.VENUE), "metrics", f"{symbol}.parquet")


def table(zip_path) -> pa.Table:
    """One daily file; an empty field is NaN. Some days list every row twice: the merge keeps one."""
    with zipfile.ZipFile(zip_path) as z:
        rows = list(csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode())))
    ts = np.array([r["create_time"] for r in rows], dtype="datetime64[ms]").astype(np.int64)
    return pa.table([ts, *(np.array([float(r[c] or "nan") for r in rows]) for c in COLUMNS)], schema=SCHEMA)


def update(root, symbols: list[str], gate, fetch=backfill.fetch, list_keys=backfill.list_keys, workers: int = 4) -> dict:
    """Fetch the missing days of `symbols`; returns {symbol: rows stored}. Interrupted downloads are kept and reused."""
    tmp, out = backfill.meta_path(root, "metrics-tmp"), {}
    os.makedirs(tmp, exist_ok=True)
    for s in symbols:
        dest = path(root, s)
        have = set((pq.read_table(dest, columns=["ts"])["ts"].to_numpy() // futures.MINUTE_MS // 1440).tolist()
                   if os.path.exists(dest) else [])
        keys = {m[0]: m[1] for k, _ in list_keys(f"data/futures/um/daily/metrics/{s}/", gate)  # there is a "-1993.zip"
                if (m := re.fullmatch(r".*-(\d{4}-\d\d-\d\d)\.zip", k))}
        todo = [k for k, d in keys.items() if int(np.datetime64(d).astype(int)) not in have]
        log.info("metrics %s: %d of %d days to fetch", s, len(todo), len(keys))

        def get(key):
            p = os.path.join(tmp, key.rsplit("/", 1)[1])
            return p if fetch(backfill.vision_url(key), p, gate) else None

        with ThreadPoolExecutor(workers) as pool:
            files = [p for p in pool.map(get, todo) if p]
        if files:
            out[s] = futures._merge(dest, pa.concat_tables([table(p) for p in files]), ["ts"], SCHEMA)
            for p in files:
                os.remove(p)
        log.info("metrics %s: %d days added, %d could not be fetched", s, len(files), len(todo) - len(files))
    return out


def run(root, symbols: list[str], workers: int = 4) -> dict:
    background()
    gate = backfill.Gate(root, backfill.Throttle(5 * 125_000), backfill.PauseRule(),
                         backfill.meta_path(root, "backfill.stop"), min_free=50e9)
    return update(root, symbols, gate, workers=workers)
