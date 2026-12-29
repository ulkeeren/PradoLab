"""Which fill rule of pradolab.xs.limits is right? Limit orders placed on paper into our own order book record (TG-111).

    python -m research.queue_fill E:\\tgdata 2026-12-26,2026-12-27,2026-12-28 E:\\tgdata\\xs\\runs\\queue-tg111

At the closes of dollar bars, 500 a day, a buy and a sell order rest at the last trade's price, as in limits.py, in each recorded instrument.
- `queue`: what would have become of a small one. It arrives with the next snapshot. If the other side already stands there, it is filled at
  once and pays the taker's fee. Otherwise everybody at that price stands before it; trades there take from them, and a snapshot that shows
  fewer than that shortens the line (the most careful model of hftbacktest, MIT; written anew). A trade beyond the price fills it, too.
- `x bps`: the backtest's rule, filled once a trade is more than x beyond the price.
Both sides at every moment: what the missed orders would have made is the price of missing them, without any forecast in it.
Not known: how long our order travels (here 0 to 0.5 s), what happens between two snapshots, instruments outside the 20 largest.
"""
import collections
import glob
import os
import sys

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pradolab.record.backfill import background

GRID, STEP = 1000, 2  # moments: every second close of 1,000 dollar bars a day
WAITS = {25: 40, 100: 10, 500: 2}  # bars a day: how many of the 1,000 its order waits
RULES = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)  # bps beyond
MAKER, TAKER, MARKET = 2.0, 5.0, 7.0  # bps


def queue(t, x, q, hits, at, own, size, other, p, start, end) -> tuple[float, float]:
    """(when the buy order at `p`, sent at `start`, is filled, what it pays), (inf, p) if not until `end`. For a sell order: minus all prices.
    Trades: times, prices, quantities, `hits`: a seller hit the bids. Book: snapshot times, own prices and sizes best first, the best ask."""
    k0, k1 = np.searchsorted(at, start), np.searchsorted(at, end, "right")
    if k0 >= k1:
        return np.inf, p
    if other[k0] <= p:
        return at[k0], other[k0]
    a, b = np.searchsorted(t, at[k0], "right"), np.searchsorted(t, end, "right")
    w, here = x[a:b], own[k0:k1] == p
    done = np.r_[0.0, np.cumsum(q[a:b] * ((w == p) & hits[a:b]))]  # traded at our price before trade i
    waiting = np.where(here.any(1), (here * size[k0:k1]).sum(1), np.where(own[k0:k1, -1] > p, np.inf, 0.0))  # inf: below the visible levels
    line = np.minimum.accumulate(waiting + done[np.searchsorted(t[a:b], at[k0:k1], "right")])
    line = line[np.searchsorted(at[k0:k1], t[a:b], "right") - 1]
    filled = (w < p) | ((w == p) & ~hits[a:b]) | (done[1:] > line)
    came = other[k0:k1] <= p  # the ask came down to us
    first = min(t[a:b][filled.argmax()] if filled.any() else np.inf, at[k0:k1][came.argmax()] if came.any() else np.inf)
    return first, p


def orders(t, x, q, sell, at, bid, bid_q, ask, ask_q) -> np.ndarray:
    """One instrument's day, a row an order: side, taker, slippage of a market order, then for each wait the time to the fill in the
    queue, by each rule, and what the order would have made by the end of the wait (bps)."""
    dollars = np.cumsum(x * q)
    close = np.unique(np.searchsorted(dollars, np.arange(1, GRID) * dollars[-1] / GRID))
    rows, longest = [], max(WAITS.values())
    for i in range(0, len(close) - longest, STEP):
        c, ends = close[i], [close[i + n] for n in WAITS.values()]
        if not at[0] <= t[c] <= at[-1]:
            continue
        for way, book in ((1, (bid, bid_q, ask[:, 0])), (-1, (-ask, ask_q, -bid[:, 0]))):
            p, w = way * x[c], way * x[c + 1:ends[0] + 1]
            hit, paid = queue(t, way * x, q, sell == (way > 0), at, *book, p, t[c], t[ends[0]])
            k = min(np.searchsorted(at, t[c]), len(at) - 1)
            when = [t[c + 1 + y.argmax()] if (y := w < p - abs(p) * r / 1e4).any() else np.inf for r in RULES]
            rows.append([way, paid != p or hit == at[k], (book[2][k] - p) / abs(p) * 1e4, (paid - p) / abs(p) * 1e4,
                         *(v for e in ends for v in (hit <= t[e], *(y <= t[e] for y in when), (way * x[e] - p) / abs(p) * 1e4))])
    return np.array(rows, float)


def day(root, date) -> dict:
    """{symbol: orders} of one day of the record; both sides of the book are read file by file, all instruments at once."""
    parts, where = collections.defaultdict(list), os.path.join(root, "{}", "exchange=binance_futures", f"date={date}", "hour=*", "*.parquet")
    for f in sorted(glob.glob(where.format("book"))):
        b = pq.read_table(f)
        name = np.asarray(b["symbol"].to_numpy(zero_copy_only=False), str)
        for s in np.unique(name):
            on = name == s
            ts, k = np.unique(b["ts"].to_numpy()[on], return_inverse=True)
            book = np.full((2, 2, len(ts), 20), np.nan)
            side, level = b["bid"].to_numpy(zero_copy_only=False)[on].astype(int), b["level"].to_numpy()[on]
            for n, col in enumerate(("price", "qty")):
                book[n, side, k, level] = b[col].to_numpy()[on]
            full = ~np.isnan(book[0, :, :, 0]).any(0)
            parts[s].append((ts[full], book[:, :, full]))
    files, out = sorted(glob.glob(where.format("trades"))), {}
    names = pq.read_table(files, columns=["symbol", "ts", "price", "qty", "is_sell", "agg_id"], filters=pc.field("symbol").isin(sorted(parts)))
    symbol = np.asarray(names["symbol"].to_numpy(zero_copy_only=False), str)
    for s in sorted(parts):
        on = np.flatnonzero(symbol == s)
        on = on[np.argsort(names["agg_id"].to_numpy()[on], kind="stable")]
        t, x, q, sell = (names[c].to_numpy(zero_copy_only=False)[on] for c in ("ts", "price", "qty", "is_sell"))
        at, book = np.concatenate([v[0] for v in parts[s]]), np.concatenate([v[1] for v in parts.pop(s)], 2)
        out[s] = orders(np.maximum.accumulate(t), x, q, sell, at, book[0, 1], book[1, 1], book[0, 0], book[1, 0])
        print(date, s, len(out[s]), flush=True)
    return out


def costs(o, n: int) -> dict:
    """{rule: (filled, missed would have made, an entry in bps, entry and exit in bps)} of the n-th wait, against the last price."""
    v = o[:, 4 + n * (len(RULES) + 2):][:, :len(RULES) + 2]
    made, res = v[:, -1], {}
    for name, yes in (("queue", v[:, 0] > 0), *((f"{r:g} bps", v[:, 1 + k] > 0) for k, r in enumerate(RULES))):
        fee = np.where(o[:, 1] > 0, TAKER + o[:, 3], MAKER) if name == "queue" else MAKER
        into, out = np.where(yes, fee, made), np.where(yes, fee, made + MARKET)  # an exit in vain goes to the market
        res[name] = yes.mean(), made[~yes].mean() if (~yes).any() else 0.0, into.mean(), (into + out).mean()
    return res


def report(found: dict):
    everything = np.concatenate([o for v in found.values() for o in v.values()])
    print(f"{len(everything)} orders. At once at the taker's fee: {everything[:, 1].mean():.1%}. A market order's slippage: {everything[:, 2].mean():.2f} bps")
    for n, per_day in enumerate(WAITS):
        print(f"\n== {per_day} bars a day, waits one bar | filled | missed would have made | entry | entry and exit, bps (market order {2 * MARKET:g})")
        for name, x in costs(everything, n).items():
            days = [costs(np.concatenate(list(v.values())), n)[name][3] for v in found.values()]
            print(f"{name:>8} | {x[0]:.1%} | {x[1]:6.1f} | {x[2]:5.2f} | {x[3]:5.2f} | by day " + " ".join(f"{d:.2f}" for d in days))
    print("\n== by instrument: taker at once, slippage of a market order, entry and exit by queue / 1 bps / 5 bps at 25 and at 100 bars a day")
    for s in sorted({s for v in found.values() for s in v}):
        o = np.concatenate([v[s] for v in found.values() if s in v])
        print(f"{s:>12} {o[:, 1].mean():6.1%} {o[:, 2].mean():6.2f} | " + " | ".join(" ".join(f"{costs(o, n)[k][3]:6.2f}" for k in ("queue", "1 bps", "5 bps")) for n in (0, 1)))


def main():
    root, dates, out = sys.argv[1:]
    os.makedirs(out, exist_ok=True)
    background()
    found = {}
    for d in dates.split(","):
        kept = os.path.join(out, f"{d}.npz")
        if not os.path.exists(kept):
            np.savez_compressed(kept, **day(root, d))
        with np.load(kept) as z:
            found[d] = dict(z)
    report(found)


if __name__ == "__main__":
    main()
