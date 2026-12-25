"""Versioned storage under ROOT/macro/: every update that changes a table writes a new snapshot, nothing is rewritten.

    ROOT/macro/events/events-<UTC yyyymmddTHHMMSSZ>.parquet      one row per event (columns below)
    ROOT/macro/fed_probs/fed_probs-<stamp>.parquet               Atlanta Fed tracker, one row per day and period

The newest file is the current table; older files show what was known when (a forecast before its release, a
first print before its revision). An update whose table equals the newest snapshot writes nothing.
"""
import glob
import hashlib
import json
import os
from datetime import datetime, timezone

import pyarrow as pa
import pyarrow.parquet as pq

from pradolab.record.store import atomic_write

from .sources import ist_text, utc_text

EVENTS = pa.schema([
    ("id", pa.string()), ("kind", pa.string()), ("country", pa.string()), ("title", pa.string()),
    ("ts", pa.int64()),            # announcement, UTC epoch ms
    ("utc", pa.string()), ("istanbul", pa.string()),
    ("exact", pa.bool_()),         # False: the time is typical, not published (BoJ)
    ("press_ts", pa.int64()),      # press conference, UTC epoch ms
    ("previous", pa.float64()), ("expected", pa.float64()), ("actual", pa.float64()),
    ("surprise", pa.float64()),    # actual - expected
    ("revised", pa.float64()),     # CPI, payrolls, unemployment: the same period's value today (actual: first release)
    ("unit", pa.string()), ("expected_src", pa.string()), ("url", pa.string()), ("source", pa.string()),
])
FED_PROBS = pa.schema([("date", pa.string()), ("period_start", pa.string()), ("p_cut", pa.float64()),
                       ("p_hike", pa.float64()), ("current_range", pa.string())])


def _dir(root, name):
    return os.path.join(root, "macro", name)


def latest_path(root, name) -> str | None:
    files = sorted(glob.glob(os.path.join(_dir(root, name), f"{name}-*.parquet")))
    return files[-1] if files else None


def load(root, name="events") -> list[dict]:
    p = latest_path(root, name)
    return pq.read_table(p).to_pylist() if p else []


def finish(rows: list[dict]) -> list[dict]:
    """Derived columns: UTC and Istanbul text, surprise; sorted by time then id."""
    for r in rows:
        r["utc"], r["istanbul"] = utc_text(r["ts"]), ist_text(r["ts"])
        e, a = r.get("expected"), r.get("actual")
        r["surprise"] = round(a - e, 4) if a is not None and e is not None else None
    return sorted(rows, key=lambda r: (r["ts"], r["id"]))


def _digest(rows) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()


def save(root, name, rows: list[dict], schema: pa.Schema, now=None) -> str | None:
    """Write a new snapshot if `rows` differ from the newest one; returns its path, or None when unchanged."""
    rows = [{f.name: r.get(f.name) for f in schema} for r in rows]
    if _digest(rows) == _digest(load(root, name)):
        return None
    now = now or datetime.now(timezone.utc)
    d = _dir(root, name)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{name}-{now:%Y%m%dT%H%M%SZ}.parquet")
    atomic_write(path, lambda fh: pq.write_table(pa.Table.from_pylist(rows, schema=schema), fh))
    return path
