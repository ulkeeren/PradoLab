"""python -m pradolab.replay --root C:\\tgdata --exchange binance_futures --symbols BTCUSDT,ETHUSDT \\
       --start 2026-10-05T19:00 --end 2026-10-05T21:00 --speed 0 --bars tick,volume,tick_run --thresholds t.json

Thresholds come from --thresholds (JSON {SYMBOL: {"tick":..,"volume":..,"dollar":..}}). `pradolab --record` saves
the live run's thresholds under <root>/meta/, use that file so replayed bars match the live ones. Without it they
are derived from today's 24h stats (network needed) and will differ from the recorded day.
"""
import argparse
import json
import logging
import queue
import zlib
from collections import Counter
from datetime import datetime, timezone

from ..symbols import Thresholds, load_universe
from ..workers import Worker
from .engine import replay
from .source import SourceStats, trade_stream

log = logging.getLogger("pradolab.replay")


def parse_ts(s: str | None):
    if s is None:
        return None
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)


def run_replay(root, exchange, symbols, start_ms, end_ms, thresholds, kinds, speed=0.0, n_workers=2):
    """Replay into fresh Workers; returns (bars, ReplayStats, SourceStats, workers)."""
    out = queue.SimpleQueue()
    workers = [Worker(i, thresholds, out, tuple(kinds)) for i in range(n_workers)]
    routes = {s: workers[zlib.crc32(s.encode()) % n_workers].q for s in thresholds}
    for w in workers:
        w.start()
    sstats = SourceStats()
    rstats = replay(trade_stream(root, exchange, symbols, start_ms, end_ms, sstats), routes, speed)
    for w in workers:
        w.q.put(None)
    for w in workers:
        w.join()
    bars = []
    while not out.empty():
        bars.append(out.get())
    return bars, rstats, sstats, workers


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="pradolab.replay")
    p.add_argument("--root", required=True)
    p.add_argument("--exchange", default="binance_futures")
    p.add_argument("--symbols", help="comma separated (default: all recorded)")
    p.add_argument("--start", help="UTC ISO time, e.g. 2026-10-05T19:00")
    p.add_argument("--end", help="UTC ISO time (exclusive)")
    p.add_argument("--speed", type=float, default=0.0, help="0 = as fast as possible, 1 = real time, N = Nx")
    p.add_argument("--bars", default="tick,volume,dollar")
    p.add_argument("--thresholds", help="JSON file with per-symbol thresholds")
    p.add_argument("--bars-per-day", type=int, default=50)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    symbols = [s.upper() for s in args.symbols.split(",")] if args.symbols else None
    if args.thresholds:
        raw = json.load(open(args.thresholds, encoding="utf-8"))
        thresholds = {s.upper(): Thresholds(**v) for s, v in raw.items()}
    else:
        thresholds = load_universe(args.bars_per_day, only=symbols, include_tradfi=True)
    if symbols:
        thresholds = {s: thresholds[s] for s in symbols}

    bars, rstats, sstats, workers = run_replay(
        args.root, args.exchange, symbols, parse_ts(args.start), parse_ts(args.end), thresholds,
        args.bars.split(","), args.speed, args.workers)
    kinds = Counter(b.kind for b in bars)
    log.info("replayed %d trades (%d segments, %d WAL hours, %d missing hours); bars: %s; gaps=%d",
             rstats.pushed, sstats.segments, sstats.wal_hours, len(sstats.missing_hours), dict(kinds),
             sum(w.gaps for w in workers))


if __name__ == "__main__":
    main()
