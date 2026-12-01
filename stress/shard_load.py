"""Per-connection aggTrade load from recorded trades (read-only): gofeed's old contiguous slices vs its balanced
spread (TG-14). Use the thresholds file the recorder started with, so the symbol order and weights match.

    python -m stress.shard_load E:/tgdata thresholds-20261121T093412Z.json 2026-11-23 13 16

Prints each connection's share of the trades, mean msg/s and its 1-second p99 and max, per layout.
"""
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

root, th_name, date, h0, h1 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
BASE = os.path.join(root, "trades", "exchange=binance_futures")
th = json.load(open(os.path.join(root, "meta", "exchange=binance_futures", th_name), encoding="utf-8"))
order = sorted(th, key=lambda s: -th[s]["dollar"])  # loadUniverse order: 24h quote volume, descending


def contiguous(per):
    return [order[i:i + per] for i in range(0, len(order), per)]


def spread(per, w):  # mirrors spread() in gofeed/shard.go: heaviest first to the lightest shard with room
    n = -(-len(order) // per)
    load, groups = [0.0] * n, [[] for _ in range(n)]
    for s in sorted(order, key=lambda s: -w(s)):  # Python's sort is stable, like SortStableFunc
        i = min((i for i in range(n) if len(groups[i]) < per), key=lambda i: load[i])
        groups[i].append(s)
        load[i] += w(s)
    return groups


tick = lambda s: th[s]["tick"]
dollar = lambda s: th[s]["dollar"]
configs = {
    "old 200/conn (contiguous)": contiguous(200),
    "new 200/conn (trade count)": spread(200, tick),
    "new 200/conn (USD volume)": spread(200, dollar),
    "new 100/conn (trade count)": spread(100, tick),
    "new 50/conn (trade count)": spread(50, tick),
}
sym_ix = {s: i for i, s in enumerate(order)}
maps = {}
for name, groups in configs.items():
    m = np.full(len(order) + 1, len(groups), dtype=np.int64)  # last slot: symbols added after the thresholds file
    for g, syms in enumerate(groups):
        for s in syms:
            m[sym_ix[s]] = g
    maps[name] = (m, len(groups) + 1)

secs = {name: [] for name in configs}
total = 0
for h in range(h0, h1 + 1):
    p = os.path.join(BASE, f"date={date}", f"hour={h:02d}", "part-0.parquet")
    if not os.path.exists(p):
        continue
    t = pq.read_table(p, columns=["symbol", "ts"])
    sym = t.column("symbol").to_numpy(zero_copy_only=False)
    ts = t.column("ts").to_numpy()
    total += len(ts)
    uniq, inv = np.unique(sym, return_inverse=True)
    ix = np.array([sym_ix.get(u, len(order)) for u in uniq])[inv]
    sec = (ts // 1000) - (ts.min() // 1000 // 3600 * 3600)
    sec = np.clip(sec, 0, 3599)
    for name, (m, n) in maps.items():
        sh = m[ix]
        secs[name].append(np.bincount(sh * 3600 + sec, minlength=n * 3600).reshape(n, 3600))

print(f"{date} hours {h0:02d}-{h1:02d} UTC: {total:,} trades, {total / ((h1 - h0 + 1) * 3600):.0f} msg/s mean")
for name, parts in secs.items():
    a = np.concatenate(parts, axis=1)  # shards x seconds
    n = a.shape[0] - (0 if a[-1].sum() else 1)
    print(f"\n{name}: {n} connection(s)")
    print("  shard  symbols  share  mean msg/s  p99 1s  max 1s")
    groups = configs[name]
    for g in range(n):
        k = len(groups[g]) if g < len(groups) else "added"
        print(f"  {g:5}  {k:>7}  {a[g].sum() / a.sum():5.1%}  {a[g].mean():10.0f}  {np.percentile(a[g], 99):6.0f}  {a[g].max():6.0f}")
    busiest = a[:n].max(axis=0)
    print(f"  busiest connection each second: p99 {np.percentile(busiest, 99):.0f}, max {busiest.max():.0f} msg/s;"
          f" whole feed max {a.sum(axis=0).max():.0f} msg/s")
