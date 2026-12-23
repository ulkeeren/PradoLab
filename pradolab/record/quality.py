"""What the imported history covers, and how the live recording compares with it.

    python -m pradolab.record qc --root E:\\tgdata [--start 2026-10-06 --end 2026-12-01]
    python -m pradolab.record coverage --root E:\\tgdata [--symbols BTCUSDT,ETHUSDT]

qc: for every hour both the live recording (binance_futures) and Binance's history (binance_futures_hist) have,
per imported symbol: rows on each side, trades Binance has that the recorder never got ("missing": Vision is
complete, so these are the recorder's gaps), trades only the recorder has ("extra"), and trades on both sides whose
price, qty, first/last trade id, time or side differ.
coverage: per symbol, the first and last day with trades / funding settlements / mark candles and the days missing
in between, plus the disk used.
"""
import glob
import os
from datetime import datetime, timezone

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..backtest.data import hour_trades
from ..replay.source import _recorded_bounds
from . import futures
from .vision import EXCHANGE as HIST
from .vision import load_manifest
from .wal import HOUR_MS, hour_start

DAY_MS = 86_400_000
FIELDS = ("price", "qty", "first_id", "last_id", "ts", "is_sell")


def compare(live: dict | None, hist: dict) -> dict:
    """One symbol-hour: live and history rows, trades missing live, trades only live has, and fields that differ."""
    ids = live["agg_id"] if live is not None else np.empty(0, np.int64)
    common, il, ih = np.intersect1d(ids, hist["agg_id"], assume_unique=True, return_indices=True)
    differ = int(np.count_nonzero(np.any([live[f][il] != hist[f][ih] for f in FIELDS], axis=0))) if len(common) else 0
    return {"live": len(ids), "hist": len(hist["agg_id"]), "missing": len(hist["agg_id"]) - len(common),
            "extra": len(ids) - len(common), "differ": differ}


def _label(ms: int, fmt: str = "%Y-%m-%d %H:%M") -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime(fmt)


def overlap_qc(root, live_ex: str = "binance_futures", hist_ex: str = HIST, start_ms=None, end_ms=None) -> dict:
    """Compare every live hour inside [start_ms, end_ms) with the imported history of the symbols imported that day."""
    by_day = {}
    for s, days in load_manifest(root, hist_ex).items():
        for d in days:
            by_day.setdefault(d, set()).add(s)
    first, last = _recorded_bounds(root, live_ex)
    start = first if start_ms is None else max(start_ms, first)
    end = last if end_ms is None else min(end_ms, last)
    keys = ("live", "hist", "missing", "extra", "differ")
    totals = {"hours": 0, **dict.fromkeys(keys, 0)}
    symbols, gap_hours, differ, no_live = {}, [], [], []
    hour = hour_start(start)
    while hour < end:
        syms = by_day.get(_label(hour, "%Y-%m-%d"))
        hist = hour_trades(root, hist_ex, hour, syms) if syms else None
        if hist:
            live = hour_trades(root, live_ex, hour, syms)
            if live is None:
                no_live.append(_label(hour))
            else:
                totals["hours"] += 1
                miss = {}
                for s, h in sorted(hist.items()):
                    r = compare(live.get(s), h)
                    acc = symbols.setdefault(s, {"hours": 0, "absent_hours": 0, **dict.fromkeys(keys, 0)})
                    acc["hours"] += 1
                    acc["absent_hours"] += r["live"] == 0
                    for k in keys:
                        acc[k] += r[k]
                        totals[k] += r[k]
                    if r["missing"]:
                        miss[s] = r["missing"]
                    if r["differ"]:
                        differ.append({"hour": _label(hour), "symbol": s, "count": r["differ"]})
                if miss:
                    gap_hours.append({"hour": _label(hour), "missing": sum(miss.values()), "symbols": miss})
        hour += HOUR_MS
    return {"range": [_label(start), _label(end)], "totals": totals, "symbols": symbols, "gap_hours": gap_hours,
            "differ": differ, "hours_without_live": no_live}


def qc_text(rep: dict) -> str:
    t = rep["totals"]
    out = [f"{rep['range'][0]} .. {rep['range'][1]} UTC: {t['hours']} hours compared, {len(rep['symbols'])} symbols",
           f"rows live {t['live']:,} / history {t['hist']:,}; missing live {t['missing']:,}; only live {t['extra']:,}; "
           f"fields differ {t['differ']:,}",
           f"hours without any live data: {len(rep['hours_without_live'])}"]
    days = {}
    for g in rep["gap_hours"]:
        d = days.setdefault(g["hour"][:10], [0, []])
        d[0] += g["missing"]
        d[1].append(f"{g['hour'][11:13]}h {g['missing']:,}")
    out.append(f"days with recorder gaps: {len(days)}")
    out += [f"  {d}: {n:,} trades missing in {len(h)} hour(s): {', '.join(h)}" for d, (n, h) in sorted(days.items())]
    if rep["differ"]:
        out.append("hours with differing fields: " + ", ".join(f"{x['hour']} {x['symbol']} {x['count']}"
                                                                for x in rep["differ"][:20]))
    return "\n".join(out)


def _span(days) -> dict:
    """{"first", "last", "missing"} of a set of epoch days."""
    if not len(days):
        return {"first": "", "last": "", "missing": 0}
    days = np.unique(np.asarray(days, dtype=np.int64))
    iso = lambda d: _label(int(d) * DAY_MS, "%Y-%m-%d")  # noqa: E731
    return {"first": iso(days[0]), "last": iso(days[-1]), "missing": int(days[-1] - days[0] + 1 - len(days))}


def _size(path) -> int:
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)


def coverage(root, venue: str = "binance_futures", hist_ex: str = HIST, symbols=None) -> dict:
    """{"symbols": {SYMBOL: {"trades", "funding", "mark": spans, "mark_bytes"}}, "bytes": {...}}."""
    want = {s.upper() for s in symbols} if symbols else None
    epoch = lambda iso: int(datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp() // 86400)  # noqa: E731
    trades = {s: [epoch(d) for d in days] for s, days in load_manifest(root, hist_ex).items()}
    funding = {}
    fpath = os.path.join(futures.futures_dir(root, venue), "funding.parquet")
    if os.path.exists(fpath):
        t = pq.read_table(fpath, columns=["symbol", "ts"])
        sym, day = t["symbol"].to_numpy(zero_copy_only=False), t["ts"].to_numpy() // DAY_MS
        for s in np.unique(sym):
            funding[s] = day[sym == s]
    marks = {os.path.basename(p)[: -len(".parquet")]: p
             for p in glob.glob(os.path.join(futures.futures_dir(root, venue), "mark_1m", "*.parquet"))}
    out = {}
    for s in sorted(set(trades) | set(funding) | set(marks)):
        if want and s not in want:
            continue
        mark = pc.unique(pc.divide(pq.read_table(marks[s], columns=["ts"])["ts"], DAY_MS)).to_numpy() if s in marks else []
        out[s] = {"trades": _span(trades.get(s, [])), "funding": _span(funding.get(s, [])), "mark": _span(mark),
                  "mark_bytes": os.path.getsize(marks[s]) if s in marks else 0}
    sizes = {"history trades": _size(os.path.join(root, "trades", f"exchange={hist_ex}")),
             "live trades": _size(os.path.join(root, "trades", f"exchange={venue}")),
             "mark 1m": _size(os.path.join(futures.futures_dir(root, venue), "mark_1m")),
             "funding": os.path.getsize(fpath) if os.path.exists(fpath) else 0}
    return {"symbols": out, "bytes": sizes}


def coverage_text(cov: dict) -> str:
    cell = lambda c: f"{c['first']}..{c['last']} ({c['missing']})" if c["first"] else "-"  # noqa: E731
    out = [f"{'symbol':<18} {'trades: first..last (missing days)':<36} {'funding':<36} {'mark 1m':<36} mark MB"]
    for s, c in cov["symbols"].items():
        out.append(f"{s:<18} {cell(c['trades']):<36} {cell(c['funding']):<36} {cell(c['mark']):<36} "
                   f"{c['mark_bytes'] / 1e6:7.1f}")
    out.append("disk: " + ", ".join(f"{k} {v / 1e9:.2f} GB" for k, v in cov["bytes"].items()))
    return "\n".join(out)
