"""python -m tgbot.record compact --root E:\\tgdata [--keep-wal-hours 48] [--log-file E:\\tgdata\\logs\\compact.log]

Turns finished hours (plus a 5 minute grace period) into Parquet segments. With --keep-wal-hours N, the WAL of an
hour is deleted N hours after it ended, and only when its segment reads back with exactly the same number of rows.
"""
import argparse
import logging
import sys

from .store import cleanup_wal, compact_closed


def main():
    p = argparse.ArgumentParser(prog="tgbot.record")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compact", help="turn closed WAL hours into Parquet segments")
    c.add_argument("--root", required=True)
    c.add_argument("--exchange", default="binance_futures")
    c.add_argument("--delete-wal", action="store_true", help="remove each WAL right after its segment is written")
    c.add_argument("--keep-wal-hours", type=float, help="delete verified WALs older than this many hours")
    c.add_argument("--log-file", help="append logs here (needed when run without a console)")
    args = p.parse_args()

    handlers = [logging.FileHandler(args.log_file, encoding="utf-8")] if args.log_file else []
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", handlers=handlers)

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
