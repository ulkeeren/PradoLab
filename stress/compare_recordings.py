"""Compare two recordings of the same feed hour by hour, e.g. the Python and the Go listener run side by side.

    python -m stress.compare_recordings --a E:\\tgdata --b E:\\tgdata-go --start 2026-11-22T15:00 --end 2026-11-23T15:00

Per hour and side: rows, trades only this side has (inside the agg-id range both sides cover for that symbol), trades
present on both sides whose fields differ, and holes (agg ids missing inside a symbol's own range = trades this side
never received). Segments and WAL are both read, so run it before the WAL is cleaned up or after compaction.
"""
import argparse

import numpy as np

from pradolab.record.wal import HOUR_MS
from pradolab.replay.__main__ import parse_ts
from pradolab.replay.source import trade_stream

AGG_BITS = 40  # key = symbol code << 40 | agg_id; agg ids are far below 2**40


def load_hour(root, exchange, hour, codes):
    rows = list(trade_stream(root, exchange, start_ms=hour, end_ms=hour + HOUR_MS))
    if not rows:
        return None
    sym, agg, price, qty, first, last, ts, sell = zip(*rows)
    code = np.array([codes.setdefault(s, len(codes)) for s in sym], dtype=np.int64)
    agg = np.array(agg, dtype=np.int64)
    key = code << AGG_BITS | agg
    order = np.argsort(key)
    fields = np.column_stack([np.array(c, dtype=np.float64) for c in (price, qty, first, last, ts, sell)])  # ints < 2**53: exact
    return key[order], fields[order]


def ranges(key, n_codes):
    """Per symbol code: (min agg, max agg, count); key must be sorted and unique."""
    code, agg = key >> AGG_BITS, key & ((1 << AGG_BITS) - 1)
    lo, hi, cnt = np.full(n_codes, -1), np.full(n_codes, -2), np.zeros(n_codes, dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(code)) + 1]
    ends = np.r_[starts[1:], len(key)] - 1
    lo[code[starts]], hi[code[starts]], cnt[code[starts]] = agg[starts], agg[ends], ends - starts + 1
    return lo, hi, cnt


def compare_hour(a, b, n_codes):
    (ka, fa), (kb, fb) = a, b
    lo_a, hi_a, cnt_a = ranges(ka, n_codes)
    lo_b, hi_b, cnt_b = ranges(kb, n_codes)
    both = (cnt_a > 0) & (cnt_b > 0)
    lo, hi = np.where(both, np.maximum(lo_a, lo_b), 0), np.where(both, np.minimum(hi_a, hi_b), -1)

    def only(x, y):
        k = np.setdiff1d(x, y, assume_unique=True)
        c, g = k >> AGG_BITS, k & ((1 << AGG_BITS) - 1)
        return int(np.count_nonzero((g >= lo[c]) & (g <= hi[c])))

    _, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
    differ = int(np.count_nonzero(~np.all(fa[ia] == fb[ib], axis=1)))
    holes = lambda lo_, hi_, cnt: int(np.sum(np.where(cnt > 0, hi_ - lo_ + 1 - cnt, 0)))
    return {"rows_a": len(ka), "rows_b": len(kb), "only_a": only(ka, kb), "only_b": only(kb, ka), "differ": differ,
            "holes_a": holes(lo_a, hi_a, cnt_a), "holes_b": holes(lo_b, hi_b, cnt_b)}


def main():
    p = argparse.ArgumentParser(prog="stress.compare_recordings")
    p.add_argument("--a", required=True, help="root of recording A")
    p.add_argument("--b", required=True, help="root of recording B")
    p.add_argument("--exchange-a", default="binance_futures")
    p.add_argument("--exchange-b", default="binance_futures")
    p.add_argument("--start", required=True, help="UTC ISO time, rounded down to the hour")
    p.add_argument("--end", required=True, help="UTC ISO time (exclusive)")
    args = p.parse_args()

    cols = ("rows_a", "rows_b", "only_a", "only_b", "differ", "holes_a", "holes_b")
    print("hour (UTC)        " + " ".join(f"{c:>10}" for c in cols))
    total = dict.fromkeys(cols, 0)
    hour, end = parse_ts(args.start) // HOUR_MS * HOUR_MS, parse_ts(args.end)
    while hour < end:
        codes = {}
        a, b = load_hour(args.a, args.exchange_a, hour, codes), load_hour(args.b, args.exchange_b, hour, codes)
        label = np.datetime64(hour, "ms").astype("datetime64[m]").astype(str).replace("T", " ")
        if a is None or b is None:
            print(f"{label}  missing in {'A' if a is None else ''}{'B' if b is None else ''}")
        else:
            r = compare_hour(a, b, len(codes))
            for c in cols:
                total[c] += r[c]
            print(f"{label}  " + " ".join(f"{r[c]:>10,}" for c in cols))
        hour += HOUR_MS
    print("total             " + " ".join(f"{total[c]:>10,}" for c in cols))


if __name__ == "__main__":
    main()
