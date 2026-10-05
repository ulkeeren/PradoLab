"""Parquet segments: one closed UTC hour per file, rows sorted by (symbol, agg_id).

Layout: <root>/trades/exchange=<id>/date=YYYY-MM-DD/hour=HH/part-0.parquet
Compaction turns a WAL hour into a segment (written to a temp file, then renamed, so readers never see a
partial segment). Rows are de-duplicated on (symbol, agg_id).
"""
import logging
import os
import re
import time
from datetime import datetime, timezone

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .wal import HOUR_MS, ReadStats, hour_start, read_wal, wal_path

log = logging.getLogger("tgbot.record")

SCHEMA = pa.schema([
    ("symbol", pa.string()), ("agg_id", pa.int64()), ("price", pa.float64()), ("qty", pa.float64()),
    ("first_id", pa.int64()), ("last_id", pa.int64()), ("ts", pa.int64()), ("is_sell", pa.bool_()),
])
# measured best layout (research/storage_probe.py): delta ints + byte-stream-split floats + zstd
WRITE_OPTS = dict(
    compression="zstd", compression_level=3, use_dictionary=["symbol"],
    column_encoding={"agg_id": "DELTA_BINARY_PACKED", "first_id": "DELTA_BINARY_PACKED",
                     "last_id": "DELTA_BINARY_PACKED", "ts": "DELTA_BINARY_PACKED",
                     "price": "BYTE_STREAM_SPLIT", "qty": "BYTE_STREAM_SPLIT"},
)


def segment_path(root, exchange: str, hour_ms: int) -> str:
    dt = datetime.fromtimestamp(hour_ms / 1000, tz=timezone.utc)
    return os.path.join(root, "trades", f"exchange={exchange}", f"date={dt:%Y-%m-%d}", f"hour={dt:%H}", "part-0.parquet")


def order_rows(rows: list) -> list:
    """Replay order: (ts, agg_id, symbol), duplicates on (symbol, agg_id) removed."""
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: (r[6], r[1], r[0])):
        k = (r[0], r[1])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def write_segment(rows: list, path: str) -> int:
    rows = sorted({(r[0], r[1]): r for r in rows}.values(), key=lambda r: (r[0], r[1]))
    cols = list(zip(*rows)) if rows else [[]] * 8
    table = pa.table({name: pa.array(list(col), type=SCHEMA.field(name).type) for name, col in zip(SCHEMA.names, cols)})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    pq.write_table(table, tmp, **WRITE_OPTS)
    os.replace(tmp, path)
    return len(rows)


def compact_hour(root, exchange: str, hour_ms: int, delete_wal: bool = False) -> int:
    """WAL hour -> Parquet segment. Returns rows written (0 if there is no WAL). Never deletes the WAL unless asked."""
    wal = wal_path(root, exchange, hour_ms)
    if not os.path.exists(wal):
        return 0
    stats = ReadStats()
    rows = list(read_wal(wal, stats))
    n = write_segment(rows, segment_path(root, exchange, hour_ms))
    log.info("compacted %s: %d rows (%d corrupt frames, %d torn tails)", wal, n, stats.corrupt_frames, stats.truncated_tails)
    if delete_wal and n:
        os.remove(wal)
    return n


def compact_closed(root, exchange: str, now_ms: int | None = None, delete_wal: bool = False) -> dict:
    """Compact every WAL hour strictly before the current UTC hour that has no segment yet."""
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    current = hour_start(now_ms)
    out = {}
    base = os.path.join(root, "wal", f"exchange={exchange}")
    for dirpath, _, files in os.walk(base):
        for fn in files:
            m = re.search(r"date=(\d{4}-\d\d-\d\d)", dirpath)
            h = re.fullmatch(r"hour=(\d\d)\.wal", fn)
            if not (m and h):
                continue
            dt = datetime.strptime(f"{m.group(1)} {h.group(1)}", "%Y-%m-%d %H").replace(tzinfo=timezone.utc)
            hour_ms = int(dt.timestamp() * 1000)
            if hour_ms >= current or os.path.exists(segment_path(root, exchange, hour_ms)):
                continue
            out[hour_ms] = compact_hour(root, exchange, hour_ms, delete_wal)
    return out
