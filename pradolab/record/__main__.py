"""python -m pradolab.record compact --root E:\\tgdata [--keep-wal-hours 48] [--log-file E:\\tgdata\\logs\\compact.log]
python -m pradolab.record vision --root E:\\tgdata --symbols BTCUSDT,ETHUSDT --start 2026-09-01 [--end 2026-10-01]
python -m pradolab.record futures --root E:\\tgdata [--exchange binance_futures_hist] [--symbols all] [--no-mark]
python -m pradolab.record futures --root E:\\tgdata --exchange bybit_futures [--symbols BTCUSDT,ETHUSDT] [--start 2021-01-01]
pythonw -m pradolab.record backfill --root E:\\tgdata --log-file E:\\tgdata\\logs\\backfill.log [--rate-mbit 20]
python -m pradolab.record metrics --root E:\\tgdata [--symbols BTCUSDT,ETHUSDT]
python -m pradolab.record qc --root E:\\tgdata
python -m pradolab.record coverage --root E:\\tgdata [--symbols BTCUSDT,ETHUSDT]

compact: turns finished hours (plus a 5 minute grace period) into Parquet segments. With --keep-wal-hours N, the WAL
of an hour is deleted N hours after it ended, and only when its segment reads back with exactly the same number of
rows.
vision: imports Binance's daily aggTrade history into exchange=binance_futures_hist (see pradolab/record/vision.py).
futures: fetches funding settlements, 1-minute mark prices and margin brackets for the recording's range and symbols,
so backtests can charge funding and liquidate like Binance (see pradolab/record/futures.py).
backfill: years of funding, 1m mark prices and aggTrades from data.binance.vision, throttled and paused whenever the
live recorder struggles; stop with <root>/meta/backfill.stop, run it again to resume (see pradolab/record/backfill.py).
metrics: open interest and long/short ratios every 5 minutes, from data.binance.vision (see pradolab/record/metrics.py).
qc / coverage: the live recording against the imported history, and what is covered (see pradolab/record/quality.py).
"""
import argparse
import json
import logging
import os
import sys
import time
from datetime import date, datetime, timezone

from ..replay.__main__ import parse_ts
from ..replay.source import _recorded_bounds
from .. import venues
from . import futures
from .store import cleanup_wal, compact_closed
from .vision import EXCHANGE as VISION_EXCHANGE
from .vision import import_days


def main():
    p = argparse.ArgumentParser(prog="pradolab.record")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compact", help="turn closed WAL hours into Parquet segments")
    c.add_argument("--root", required=True)
    c.add_argument("--exchange", default="binance_futures")
    c.add_argument("--delete-wal", action="store_true", help="remove each WAL right after its segment is written")
    c.add_argument("--keep-wal-hours", type=float, help="delete verified WALs older than this many hours")
    c.add_argument("--log-file", help="append logs here (needed when run without a console)")
    v = sub.add_parser("vision", help="import daily aggTrade files from data.binance.vision")
    v.add_argument("--root", required=True)
    v.add_argument("--symbols", required=True, help="comma separated, e.g. BTCUSDT,ETHUSDT")
    v.add_argument("--start", required=True, type=date.fromisoformat, help="first UTC day, YYYY-MM-DD")
    v.add_argument("--end", type=date.fromisoformat, help="exclusive end day (default: today, i.e. up to yesterday)")
    v.add_argument("--exchange", default=VISION_EXCHANGE)
    v.add_argument("--force", action="store_true", help="re-import days that were imported before")
    f = sub.add_parser("futures", help="fetch funding, 1m mark prices and margin brackets (Binance USDT-M)")
    f.add_argument("--root", required=True)
    f.add_argument("--exchange", default="binance_futures", help="recording whose range and symbols to cover, or "
                   + ", ".join(venues.SOURCES) + ": that venue's margin tiers and funding (pradolab/venues.py)")
    f.add_argument("--symbols", default="all", help="mark prices for these (comma separated) or all recorded symbols")
    f.add_argument("--start", help="UTC ISO time (default: start of the recording)")
    f.add_argument("--end", help="UTC ISO time (default: end of the recording)")
    f.add_argument("--no-mark", action="store_true", help="only funding and brackets")
    b = sub.add_parser("backfill", help="years of funding, mark prices and aggTrades from data.binance.vision")
    b.add_argument("--root", required=True)
    b.add_argument("--rate-mbit", type=float, default=20, help="download speed limit (default 20 Mbit/s)")
    b.add_argument("--budget-gb", type=float, default=300, help="disk this backfill may use in total")
    b.add_argument("--min-free-gb", type=float, default=200, help="stop before free space falls under this")
    b.add_argument("--top", type=int, default=20, help="wave 1: this many top symbols over their whole history")
    b.add_argument("--widen", type=int, default=100, help="wave 2: then symbols up to this rank, newest first")
    b.add_argument("--max-p99-ms", type=float, default=2000, help="pause while the recorder's feed lag p99 is above")
    b.add_argument("--quiet-s", type=float, default=180, help="resume after the recorder was fine this long")
    b.add_argument("--max-queue", type=int, default=5000, help="pause while the recorder's write queue is above")
    b.add_argument("--log-file", help="append logs here (needed under pythonw)")
    m = sub.add_parser("metrics", help="open interest and top-trader long/short ratios, every 5 minutes")
    m.add_argument("--root", required=True)
    m.add_argument("--symbols", default="BTCUSDT,ETHUSDT", help="comma separated")
    q = sub.add_parser("qc", help="compare the live recording with the imported history where both exist")
    q.add_argument("--root", required=True)
    q.add_argument("--start", help="UTC ISO time (default: start of the recording)")
    q.add_argument("--end", help="UTC ISO time (default: end of the recording)")
    q.add_argument("--out", help="JSON report (default <root>/meta/backfill-qc.json)")
    cv = sub.add_parser("coverage", help="per symbol: first/last/missing days of trades, funding and mark prices")
    cv.add_argument("--root", required=True)
    cv.add_argument("--symbols", help="comma separated (default: all)")
    args = p.parse_args()

    log_file = getattr(args, "log_file", None)
    handlers = [logging.FileHandler(log_file, encoding="utf-8")] if log_file else []
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", handlers=handlers)

    if args.cmd == "backfill":
        from .backfill import run

        run(args.root, args.rate_mbit, args.budget_gb, args.min_free_gb, args.top, args.widen,
            max_p99_ms=args.max_p99_ms, quiet_s=args.quiet_s, max_queue=args.max_queue)
        return
    if args.cmd == "metrics":
        from .metrics import run

        rows = run(args.root, [s.strip().upper() for s in args.symbols.split(",") if s.strip()])
        print(", ".join(f"{s}: {n:,} rows" for s, n in rows.items()) or "nothing new")
        return
    if args.cmd == "qc":
        from .quality import overlap_qc, qc_text

        rep = overlap_qc(args.root, start_ms=parse_ts(args.start), end_ms=parse_ts(args.end))
        out = args.out or os.path.join(args.root, "meta", "backfill-qc.json")
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1)
        print(f"{qc_text(rep)}\nfull report: {out}")
        return
    if args.cmd == "coverage":
        from .quality import coverage, coverage_text

        print(coverage_text(coverage(args.root, symbols=args.symbols.split(",") if args.symbols else None)))
        return
    if args.cmd == "vision":
        end = args.end or datetime.now(timezone.utc).date()
        rows = import_days(args.root, args.symbols.split(","), args.start, end, args.exchange, args.force)
        print(", ".join(f"{s}: {n:,} aggTrades" for s, n in rows.items()))
        return
    if args.cmd == "futures":
        from ..backtest.data import recorded_symbols

        if args.exchange in venues.SOURCES:
            start = parse_ts(args.start) or _recorded_bounds(args.root, "binance_futures")[0]
            if not start:
                raise SystemExit(f"nothing recorded under {args.root}; give --start")
            symbols = None if args.symbols.lower() == "all" else [s.strip() for s in args.symbols.split(",") if s.strip()]
            out = venues.update(args.root, args.exchange, symbols, start,
                                parse_ts(args.end) or int(time.time() * 1000), log=logging.getLogger("pradolab.record").info)
            print(f"{out['settlements']:,} new funding settlements; margin tiers of {out['contracts']} contracts "
                  f"{'saved' if out['brackets'] else 'unchanged'}")
            return
        first, last = _recorded_bounds(args.root, args.exchange)
        start, end = parse_ts(args.start) or first, parse_ts(args.end) or last
        if not end:
            raise SystemExit(f"nothing recorded for {args.exchange} under {args.root}; give --start and --end")
        symbols = (recorded_symbols(args.root, args.exchange) if args.symbols.lower() == "all"
                   else [s.strip().upper() for s in args.symbols.split(",") if s.strip()])
        out = futures.update(args.root, args.exchange, symbols, start, end, mark=not args.no_mark)
        print(f"{out['settlements']:,} funding settlements, {out['mark_candles']:,} new mark candles for "
              f"{len(symbols)} symbols, brackets {'saved' if out['brackets'] else 'unchanged'}")
        return

    done = compact_closed(args.root, args.exchange, delete_wal=args.delete_wal)
    msg = f"compacted {len(done)} hour(s), {sum(done.values()):,} rows"
    if args.keep_wal_hours is not None:
        removed = cleanup_wal(args.root, args.exchange, args.keep_wal_hours)
        msg += f"; removed WAL of {len(removed)} verified hour(s) older than {args.keep_wal_hours:g} h"
    logging.getLogger("pradolab.record").info(msg)
    if sys.stdout is not None:
        print(msg)


if __name__ == "__main__":
    main()
