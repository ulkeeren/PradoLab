"""python -m tgbot.record compact --root C:\\tgdata --exchange binance_futures [--delete-wal]"""
import argparse
import logging

from .store import compact_closed


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="tgbot.record")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compact", help="turn closed WAL hours into Parquet segments")
    c.add_argument("--root", required=True)
    c.add_argument("--exchange", default="binance_futures")
    c.add_argument("--delete-wal", action="store_true", help="remove each WAL after its segment is written")
    args = p.parse_args()
    done = compact_closed(args.root, args.exchange, delete_wal=args.delete_wal)
    print(f"compacted {len(done)} hour(s), {sum(done.values()):,} rows")


if __name__ == "__main__":
    main()
