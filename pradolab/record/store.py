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

from .wal import HOUR_MS, ReadStats, hour_start, read_wal_hour, wal_files

log = logging.getLogger("pradolab.record")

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


def replace_file(src, dst, tries: int = 10):
    """os.replace that waits out a short Windows sharing violation (a reader or a virus scanner has `dst` open)."""
    for i in range(tries):
        try:
            return os.replace(src, dst)
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.2 * (i + 1))


def atomic_write(path, write):
    """write(fh) into `path`.tmp, fsync it, then rename it over `path`: after a power cut the old or the new file is
    there, never a renamed file full of zero bytes (TG-1)."""
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    replace_file(tmp, path)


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
    wals = wal_files(root, exchange, hour_ms)
    if not wals:
        return 0
    stats = ReadStats()
    rows = list(read_wal_hour(root, exchange, hour_ms, stats))
    path = segment_path(root, exchange, hour_ms)
    n = write_segment(rows, path)
    on_disk = segment_rows(path)
    if on_disk != n:  # never trust a segment we could not read back
        log.error("segment %s has %s rows on disk, expected %d: keeping WAL, removing segment", path, on_disk, n)
        if os.path.exists(path):
            os.remove(path)
        return 0
    log.info("compacted %d WAL file(s) of hour %d: %d unique rows from %d (%d corrupt frames, %d torn tails)",
             len(wals), hour_ms, n, stats.rows, stats.corrupt_frames, stats.truncated_tails)
    if delete_wal and n:
        for w in wals:
            os.remove(w)
    return n


def segment_rows(path: str):
    try:
        return pq.ParquetFile(path).metadata.num_rows
    except Exception:
        return None


def wal_hours(root, exchange: str) -> list[int]:
    """Every UTC hour (ms) that has at least one WAL file."""
    hours = set()
    for dirpath, _, files in os.walk(os.path.join(root, "wal", f"exchange={exchange}")):
        m = re.search(r"date=(\d{4}-\d\d-\d\d)", dirpath)
        for fn in files:
            h = re.fullmatch(r"hour=(\d\d)(?:\.[A-Za-z0-9_-]+)?\.wal", fn)
            if m and h:
                dt = datetime.strptime(f"{m.group(1)} {h.group(1)}", "%Y-%m-%d %H").replace(tzinfo=timezone.utc)
                hours.add(int(dt.timestamp() * 1000))
    return sorted(hours)


def compact_closed(root, exchange: str, now_ms: int | None = None, delete_wal: bool = False,
                   grace_ms: int = 300_000) -> dict:
    """Compact every WAL hour that ended at least `grace_ms` ago and has no segment yet.

    The grace period lets an overlapping recorder (reload handover) finish writing the hour's last frames.
    """
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    out = {}
    for hour_ms in wal_hours(root, exchange):
        if hour_ms + HOUR_MS + grace_ms > now_ms or os.path.exists(segment_path(root, exchange, hour_ms)):
            continue
        out[hour_ms] = compact_hour(root, exchange, hour_ms, delete_wal)
    return out


def cleanup_wal(root, exchange: str, keep_hours: float, now_ms: int | None = None) -> list[int]:
    """Delete WAL files of hours that ended more than `keep_hours` ago, but only when a segment exists whose
    row count equals the number of unique rows in the WAL (a stale or partial segment keeps its WAL)."""
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    deleted = []
    for hour_ms in wal_hours(root, exchange):
        if hour_ms + HOUR_MS + int(keep_hours * HOUR_MS) > now_ms:
            continue
        seg = segment_path(root, exchange, hour_ms)
        if not os.path.exists(seg):
            continue
        unique = len({(r[0], r[1]) for r in read_wal_hour(root, exchange, hour_ms)})
        if segment_rows(seg) != unique:
            log.warning("hour %d: segment rows %s != WAL unique rows %d, keeping WAL", hour_ms, segment_rows(seg), unique)
            continue
        for f in wal_files(root, exchange, hour_ms):
            os.remove(f)
        deleted.append(hour_ms)
    return deleted
