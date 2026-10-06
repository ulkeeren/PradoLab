"""python -m tgbot.record compact --root E:\\tgdata [--keep-wal-hours 48] [--log-file E:\\tgdata\\logs\\compact.log]
python -m tgbot.record vision --root E:\\tgdata --symbols BTCUSDT,ETHUSDT --start 2026-09-01 [--end 2026-10-01]

compact: turns finished hours (plus a 5 minute grace period) into Parquet segments. With --keep-wal-hours N, the WAL
of an hour is deleted N hours after it ended, and only when its segment reads back with exactly the same number of
rows.
vision: imports Binance's daily aggTrade history into exchange=binance_futures_hist (see tgbot/record/vision.py).
"""
import argparse
import logging
import sys
from datetime import date, datetime, timezone

from .store import cleanup_wal, compact_closed
from .vision import EXCHANGE as VISION_EXCHANGE
from .vision import import_days


def main():
    p = argparse.ArgumentParser(prog="tgbot.record")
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
    args = p.parse_args()

    log_file = getattr(args, "log_file", None)
    handlers = [logging.FileHandler(log_file, encoding="utf-8")] if log_file else []
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", handlers=handlers)

    if args.cmd == "vision":
        end = args.end or datetime.now(timezone.utc).date()
        rows = import_days(args.root, args.symbols.split(","), args.start, end, args.exchange, args.force)
        print(", ".join(f"{s}: {n:,} aggTrades" for s, n in rows.items()))
        return

    done = compact_closed(args.root, args.exchange, delete_wal=args.delete_wal)
    msg = f"compacted {len(done)} hour(s), {sum(done.values()):,} rows"
    if args.keep_wal_hours is not None:
        removed = cleanup_wal(args.root, args.exchange, args.keep_wal_hours)
        msg += f"; removed WAL of {len(removed)} verified hour(s) older than {args.keep_wal_hours:g} h"
    logging.getLogger("tgbot.record").info(msg)
    if sys.stdout is not None:
        print(msg)


if __name__ == "__main__":
    main()
