"""Feed health from the recorder's 10-second status lines (TG-47).

    python -m research.feed_health --logs E:/tgdata/logs [--wu wu_events.csv]

Two questions:
1. At what message rate does the feed lag start to rise (the knee)? Total msg/s, and per connection where the
   Go recorder logs per-shard figures (from 2026-12-08).
2. Episodes where the feed fell behind: did a rate jump start them (a burst) or did the data stop coming at a
   normal rate (a stall)? How many connections did each hit, and did they overlap the history backfill or a
   Windows update?

"Excess lag" = p99 lag minus that day's median p50 (the calm baseline: network one-way time + clock error).
The logs carry message counts, not bytes, so the knee is in msg/s. All times are the PC's local time.
The Python recorder (to 2026-11-29) was often behind because of its own CPU load, so episodes are counted
for the Go recorder only.
"""
import argparse
import csv
import glob
import os
import re
from collections import Counter
from datetime import datetime, timedelta

import numpy as np

PY = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ INFO\s+tgbot: (\d+) msg/s \| feed lag p50=(\d+)ms p99=(\d+)ms")
GO = re.compile(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)\.\d+ (\d+) msg/s \| feed lag p50=(\d+)ms p99=(\d+)ms")
SHARDS = re.compile(r"per shard: (.*)$")
DROP = re.compile(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)\.\d+ shard \d+ dropped")
BF = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ \w+\s+\S+backfill: (.*)$")

SLOW_MS = 500     # excess p99 above this = behind
BURST = 1.5       # an episode whose first line runs at 1.5x the trailing hour's median rate started with a burst
GAP = timedelta(seconds=60)  # status lines behind closer than this belong to one episode


def ts(s):
    return datetime.strptime(s.replace("/", "-"), "%Y-%m-%d %H:%M:%S")


def read_logs(log_dir):
    """Status rows (time, msg/s, p50, p99, era, [(msg/s, p99) per shard] or None) and Go disconnect times."""
    rows, drops = {}, []
    for path in sorted(glob.glob(os.path.join(log_dir, "tgbot*.log"))):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                m, era = GO.match(line), "go"
                if not m:
                    m, era = PY.match(line), "python"
                if m:
                    t = ts(m[1])
                    sh = SHARDS.search(line)
                    per = [tuple(map(float, p.split("/"))) for p in sh[1].split()] if sh else None
                    rows.setdefault(t, (t, float(m[2]), float(m[3]), float(m[4]), era, per))  # overlapping recorders
                elif d := DROP.match(line):
                    drops.append(ts(d[1]))
    return [rows[k] for k in sorted(rows)], sorted(set(drops))


def backfill_intervals(path, quiet=timedelta(minutes=15)):
    """When the backfill was downloading: runs of its log lines, cut at pauses, stops and silences."""
    spans, start, last, paused = [], None, None, False
    if not os.path.exists(path):
        return spans
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = BF.match(line)
            if not m:
                continue
            t, msg = ts(m[1]), m[2]
            if start and (t - last > quiet or msg.startswith(("stopped", "pausing"))):
                spans.append((start, last if t - last > quiet else t))
                start = None
            paused = msg.startswith("pausing") or (paused and not msg.startswith("resuming"))
            if start is None and not paused and not msg.startswith("stopped"):
                start = t
            last = t
    if start:
        spans.append((start, last))
    return spans


def windows_updates(path):
    """Non-Defender installs (big downloads precede them); Defender signature updates are small and constant."""
    out = []
    if path and os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["Id"] in ("19", "43") and "Defender" not in r["msg"]:
                    out.append(ts(r["time"]))
    return out


def episodes(rows):
    """Arrays of the status rows (time, msg/s, p50, p99, Go?, daily baseline, its per-row value, excess p99,
    rate over the trailing hour's median) and the episodes behind: lists of row indices, Go recorder only."""
    t = np.array([r[0] for r in rows])
    rate = np.array([r[1] for r in rows])
    p50 = np.array([r[2] for r in rows])
    p99 = np.array([r[3] for r in rows])
    go = np.array([r[4] == "go" for r in rows])
    day = np.array([x.date() for x in t])
    base = {d: float(np.median(p50[day == d])) for d in set(day)}
    b = np.array([base[d] for d in day])
    excess = p99 - b
    med = np.array([np.median(rate[max(0, i - 360):i + 1]) for i in range(len(rate))])  # trailing hour
    ratio = rate / np.maximum(med, 1)
    idx = [i for i in np.flatnonzero(go) if excess[i] > SLOW_MS]
    eps, cur = [], []
    for i in idx:
        if cur and t[i] - t[cur[-1]] > GAP:
            eps.append(cur)
            cur = []
        cur.append(i)
    if cur:
        eps.append(cur)
    return t, rate, p50, p99, go, base, b, excess, ratio, eps


def knee(rate, excess, edges):
    """Per rate bin: count, median excess, share of lines behind."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (rate >= lo) & (rate < hi)
        if sel.sum() >= 20:
            out.append((lo, hi, int(sel.sum()), float(np.median(excess[sel])), float((excess[sel] > SLOW_MS).mean())))
    return out


def print_knee(title, rows):
    print(title)
    for lo, hi, n, mx, sb in rows:
        top = f"{hi:<6.0f}" if hi < 1e8 else "up    "
        print(f"   {lo:>6.0f}-{top} n={n:>7,}  median excess {mx:>6.0f} ms  behind {sb:6.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="E:/tgdata/logs")
    ap.add_argument("--wu", help="CSV of Windows Update events (time, Id, msg)")
    a = ap.parse_args()

    rows, drops = read_logs(a.logs)
    t, rate, p50, p99, go, base, b, excess, ratio, eps = episodes(rows)

    print(f"{len(rows):,} status lines, {t[0]:%Y-%m-%d} .. {t[-1]:%Y-%m-%d}")
    for name, sel in (("Python recorder", ~go), ("Go recorder", go)):
        print(f"{name:16} {t[sel][0]:%m-%d}..{t[sel][-1]:%m-%d}: baseline {np.median(b[sel]):.0f} ms, "
              f"healthy (excess < 100 ms) {(excess[sel] < 100).mean():.1%}, behind (> {SLOW_MS} ms) "
              f"{(excess[sel] > SLOW_MS).mean():.2%}")

    edges = [0, 250, 500, 750, 1000, 1500, 2000, 3000, 5000, 8000, 1e9]
    print_knee("\n1) Go recorder, total msg/s -> excess p99", knee(rate[go], excess[go], edges))
    sh = [(r[0], s) for r in rows if r[5] for s in r[5]]
    sday = np.array([base[x[0].date()] for x in sh])
    srate = np.array([x[1][0] for x in sh])
    sex = np.array([x[1][1] for x in sh]) - sday
    print_knee(f"\n   per connection ({sh[0][0]:%m-%d} on), msg/s -> excess p99",
               knee(srate, sex, [0, 50, 100, 200, 400, 700, 1000, 1500, 1e9]))

    bf = backfill_intervals(os.path.join(a.logs, "backfill.log"))
    wu = windows_updates(a.wu)

    out = []
    for e in eps:
        t0, t1 = t[e[0]], t[e[-1]]
        kind = "burst" if ratio[e[0]] >= BURST else "stall"
        per = [rows[i][5] for i in e if rows[i][5]]
        hit = max(sum(p - b[e[0]] > SLOW_MS for _, p in s) for s in per) if per else None
        n = len(per[0]) if per else None
        bfo = any(x <= t1 and t0 <= y for x, y in bf)
        wuo = any(t0 - timedelta(hours=6) <= w <= t1 + timedelta(hours=1) for w in wu)
        dr = sum(t0 - timedelta(seconds=30) <= d <= t1 + timedelta(seconds=30) for d in drops)
        out.append((t0, t1, max(excess[i] for i in e), max(rate[i] for i in e), kind, hit, n, bfo, wuo, dr))

    kinds = Counter(o[4] for o in out)
    print(f"\n2) Go recorder: {len(out)} episodes behind (> {SLOW_MS} ms): {kinds['burst']} started with a burst "
          f"(rate >= {BURST}x the trailing hour), {kinds['stall']} at a normal rate (stall)")
    for k in ("burst", "stall"):
        sub = [o for o in out if o[4] == k]
        if sub:
            dur = np.median([(o[1] - o[0]).total_seconds() + 10 for o in sub])
            print(f"   {k}: median {dur:.0f} s, backfill downloading in {sum(o[7] for o in sub)}, "
                  f"Windows update within 6 h in {sum(o[8] for o in sub)}, disconnects in {sum(o[9] > 0 for o in sub)}")
    pers = [o for o in out if o[5] is not None]
    if pers:
        c = Counter("1" if o[5] == 1 else ("all" if o[5] == o[6] else "some") for o in pers)
        print(f"   connections hit ({pers[0][0]:%m-%d} on, {len(pers)} episodes): one {c['1']}, "
              f"some {c['some']}, all {c['all']}")
    if bf:
        on = sum(((y - x) for x, y in bf), timedelta())
        span = t[-1] - bf[0][0]
        print(f"   backfill was downloading {on / span:.0%} of the time since {bf[0][0]:%m-%d}; "
              f"episodes per day with it on: {sum(o[7] for o in out) / (on.total_seconds() / 86400):.1f}, "
              f"off: {sum(not o[7] for o in out if o[0] >= bf[0][0]) / ((span - on).total_seconds() / 86400):.1f}")
    print(f"   disconnects inside episodes: {sum(o[9] for o in out)} of {len(drops)}")

    print("\n   largest episodes:")
    for o in sorted(out, key=lambda o: -o[2])[:12]:
        hit = f"{o[5]}/{o[6]}" if o[5] is not None else "  - "
        print(f"   {o[0]:%Y-%m-%d %H:%M:%S} {int((o[1] - o[0]).total_seconds()) + 10:>5}s  excess {o[2]:>6.0f} ms  "
              f"peak {o[3]:>5.0f} msg/s  {o[4]:5}  conns {hit:>4}  backfill={'y' if o[7] else '-'} "
              f"wu={'y' if o[8] else '-'} drops={o[9]}")


if __name__ == "__main__":
    main()
