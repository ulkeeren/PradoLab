"""The recorder's log lines as metric values, shared by the history import and the live log tail (TG-48).

A status line (every 10 s, Python recorder until 2026-11-29, Go recorder since) gives msg/s, lag p50/p99, the writer
queue and the process's cumulative gaps, reconnects and recorded trades; the Go recorder adds msg/s and p99 lag per
connection (from 2026-12-08). "shard N dropped" lines are that connection's disconnects.
"""
import re
from datetime import datetime

# research/feed_health.py's patterns, but lag may be negative: the Python recorder's clock correction was off for
# weeks (354k of its status lines). Excess lag (p99 minus the trailing median p50) cancels a steady clock error.
PY = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ INFO\s+tgbot: (\d+) msg/s \| feed lag p50=(-?\d+)ms p99=(-?\d+)ms")
GO = re.compile(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)\.\d+ (\d+) msg/s \| feed lag p50=(-?\d+)ms p99=(-?\d+)ms")
SHARDS = re.compile(r"per shard: (.*)$")
COUNTS = re.compile(r"\bqueue=(\d+)|\bbacklog=\[([\d, ]*)\]|\b(recorded|written|gaps|reconnects)=(\d+)")
DROP = re.compile(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d\.\d+) shard (\d+) dropped")


def _ts(s: str) -> float:
    """Local log time -> epoch seconds."""
    return datetime.strptime(s.replace("/", "-"), "%Y-%m-%d %H:%M:%S.%f" if "." in s else "%Y-%m-%d %H:%M:%S").timestamp()


def status(line: str) -> dict | None:
    m = GO.match(line) or PY.match(line)
    if not m:
        return None
    t = line[:26] if GO.match(line) else m[1]  # the Go line has microseconds
    out = {"t": _ts(t.strip()), "rate": float(m[2]), "p50": float(m[3]), "p99": float(m[4]), "queue": 0.0}
    for q, backlog, name, v in COUNTS.findall(line):
        if q:
            out["queue"] = float(q)
        elif backlog:
            out["queue"] = float(sum(int(x) for x in backlog.split(",") if x.strip()))
        elif name:
            out["recorded" if name == "written" else name] = float(v)
    if sh := SHARDS.search(line):
        out["per"] = [tuple(map(float, p.split("/"))) for p in sh[1].split()]
    return out


def drop(line: str) -> tuple[float, str] | None:
    m = DROP.match(line)
    return (_ts(m[1]), m[2]) if m else None
