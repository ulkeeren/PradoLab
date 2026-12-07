"""Read recorded trades back as the exact tuple the live feed produces, in deterministic order.

Order is (ts, agg_id, symbol). Hours are processed one at a time, so memory is bounded by one hour of
the selected symbols. A missing hour is logged and skipped (replay continues); a WAL hour that was
never compacted is used when no segment exists.
"""
import logging
import os
import re
from datetime import datetime, timezone
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

from ..record.store import order_rows, segment_path
from ..record.wal import HOUR_MS, ReadStats, hour_start, read_wal_hour, wal_files

log = logging.getLogger("pradolab.replay")


@dataclass
class SourceStats:
    segments: int = 0
    wal_hours: int = 0
    missing_hours: list = None
    rows: int = 0

    def __post_init__(self):
        self.missing_hours = []


def iter_segment(path, symbols=None, start_ms=None, end_ms=None):
    filters = []
    if start_ms is not None:
        filters.append(("ts", ">=", start_ms))
    if end_ms is not None:
        filters.append(("ts", "<", end_ms))
    if symbols:
        filters.append(("symbol", "in", sorted(symbols)))
    t = pq.read_table(path, filters=filters or None)
    if t.num_rows == 0:
        return
    sym = t["symbol"].to_numpy(zero_copy_only=False)
    codes = np.unique(sym, return_inverse=True)[1]  # np.unique sorts, so codes follow alphabetical order
    agg, ts = t["agg_id"].to_numpy(), t["ts"].to_numpy()
    order = np.lexsort((codes, agg, ts))  # last key is primary: ts, then agg_id, then symbol
    cols = [sym[order].tolist(), agg[order].tolist(), t["price"].to_numpy()[order].tolist(),
            t["qty"].to_numpy()[order].tolist(), t["first_id"].to_numpy()[order].tolist(),
            t["last_id"].to_numpy()[order].tolist(), ts[order].tolist(), t["is_sell"].to_numpy(zero_copy_only=False)[order].tolist()]
    yield from zip(*cols)


def _wal_rows(root, exchange, hour, symbols, start_ms, end_ms, rstats):
    rows = [r for r in read_wal_hour(root, exchange, hour, rstats)
            if (not symbols or r[0] in symbols) and (start_ms is None or r[6] >= start_ms) and (end_ms is None or r[6] < end_ms)]
    return order_rows(rows)


def trade_stream(root, exchange, symbols=None, start_ms=None, end_ms=None, stats: SourceStats | None = None):
    """Yield (symbol, agg_id, price, qty, first_id, last_id, ts, is_sell) in replay order.

    start_ms/end_ms are a half-open ms interval; None means the oldest/newest recorded hour.
    """
    if "+" in exchange:
        raise ValueError(f"{exchange}: replay reads one exchange; live and history as one are read by "
                         "pradolab.backtest.data")
    stats = stats if stats is not None else SourceStats()
    symbols = {s.upper() for s in symbols} if symbols else None
    first, last = _recorded_bounds(root, exchange)
    start_ms = first if start_ms is None else start_ms
    end_ms = last if end_ms is None else end_ms
    hour = hour_start(start_ms)
    while hour < end_ms:
        seg = segment_path(root, exchange, hour)
        wals = wal_files(root, exchange, hour)
        if os.path.exists(seg):
            stats.segments += 1
            it = iter_segment(seg, symbols, start_ms, end_ms)
        elif wals:
            stats.wal_hours += 1
            it = iter(_wal_rows(root, exchange, hour, symbols, start_ms, end_ms, ReadStats()))
        else:
            stats.missing_hours.append(hour)
            (log.warning if len(stats.missing_hours) <= 10 else log.debug)("no data for hour starting %d (ms); skipping", hour)
            it = iter(())
        for row in it:
            stats.rows += 1
            yield row
        hour += HOUR_MS


def _recorded_bounds(root, exchange) -> tuple[int, int]:
    """(start of the oldest, end of the newest) recorded hour, segment or WAL; (0, 0) if nothing is recorded."""
    if "+" in exchange:  # several sources read as one (pradolab.backtest.data)
        b = [x for x in (_recorded_bounds(root, e) for e in exchange.split("+")) if x[1]]
        return (min(x[0] for x in b), max(x[1] for x in b)) if b else (0, 0)
    pat = re.compile(r"date=(\d{4}-\d\d-\d\d)[\\/]hour=(\d\d)")
    first, last = None, 0
    for kind in ("trades", "wal"):
        base = os.path.join(root, kind, f"exchange={exchange}")
        days = sorted(d for d in os.listdir(base) if d.startswith("date=")) if os.path.isdir(base) else []
        for ordered in (days, days[::-1]):  # only the oldest and newest day with files: years of history stay fast
            for day in ordered:
                hours = []
                for dirpath, _, files in os.walk(os.path.join(base, day)):
                    for fn in files:
                        m = pat.search(os.path.join(dirpath, fn))
                        if m:
                            dt = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H")
                            hours.append(int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000))
                if hours:
                    first = min(hours) if first is None else min(first, min(hours))
                    last = max(last, max(hours) + HOUR_MS)
                    break
    return first or 0, last
