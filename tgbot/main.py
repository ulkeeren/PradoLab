import argparse
import asyncio
import logging
import time
import zlib

from .record.recorder import TradeRecorder
from .feed import FeedShard, FeedStats
from .sink import PrintSink, SinkThread, TimescaleSink
from .record.meta import save_thresholds
from .symbols import clock_offset_ms, load_universe
from .workers import Worker

log = logging.getLogger("tgbot")


def parse_args():
    p = argparse.ArgumentParser(prog="tgbot")
    p.add_argument("--symbols", help="comma separated, e.g. btcusdt,ethusdt (default: whole universe)")
    p.add_argument("--top", type=int, default=0, help="only the N most liquid symbols (0 = all)")
    p.add_argument("--tradfi", action="store_true", help="also include Binance TradFi perps (gold, oil, equities, ETFs)")
    p.add_argument("--bars", default="tick,volume,dollar",
                   help="bar kinds: tick,volume,dollar,tick_run,volume_run,dollar_run")
    p.add_argument("--bars-per-day", type=int, default=50, help="target bars/day/symbol used to derive thresholds")
    p.add_argument("--workers", type=int, default=4, help="worker threads (each owns a fixed set of symbols)")
    p.add_argument("--streams-per-conn", type=int, default=200, help="symbols per websocket connection (max 1024)")
    p.add_argument("--db", action="store_true", help="write bars to TimescaleDB (env: DB_*) instead of logging them")
    p.add_argument("--record", metavar="DIR", help="append raw trades to a WAL under DIR (keep it outside OneDrive)")
    p.add_argument("--exchange-id", default="binance_futures", help="exchange name used in the recording layout")
    p.add_argument("--quiet-bars", action="store_true", help="don't log individual bars")
    return p.parse_args()


async def monitor(stats: FeedStats, workers: list[Worker], sink: SinkThread, every: float = 10.0):
    last_msgs, last_t = 0, time.monotonic()
    while True:
        await asyncio.sleep(every)
        now = time.monotonic()
        rate = (stats.msgs - last_msgs) / (now - last_t)
        last_msgs, last_t = stats.msgs, now
        lag = sorted(stats.drain_lag())
        p50, p99 = (lag[len(lag) // 2], lag[int(len(lag) * 0.99)]) if lag else (0.0, 0.0)
        log.info(
            "%.0f msg/s | feed lag p50=%.0fms p99=%.0fms | backlog=%s | bars=%d gaps=%d reconnects=%d | sink written=%d dropped=%d",
            rate, p50, p99, [w.q.qsize() for w in workers],
            sum(w.bars for w in workers), sum(w.gaps for w in workers), stats.reconnects,
            sink.written, sink.dropped,
        )


async def amain(args):
    only = args.symbols.split(",") if args.symbols else None
    thresholds = load_universe(args.bars_per_day, args.top, only, args.tradfi)
    symbols = list(thresholds)
    log.info("universe: %d symbols", len(symbols))

    sink = SinkThread(TimescaleSink() if args.db else PrintSink() if not args.quiet_bars else _NullSink())
    n_workers = max(1, min(args.workers, len(symbols)))
    recorder = TradeRecorder(args.record, args.exchange_id) if args.record else None
    if recorder:
        save_thresholds(args.record, args.exchange_id, thresholds)
    workers = [Worker(i, thresholds, sink.q, tuple(args.bars.split(',')), recorder.q if recorder else None) for i in range(n_workers)]
    # crc32 (not hash()) so the symbol -> worker mapping is stable across runs
    routes = {s: workers[zlib.crc32(s.encode()) % n_workers].q for s in symbols}

    offset = clock_offset_ms()
    log.info("local clock is %.0fms behind Binance (lag figures are corrected for this)", offset)
    stats = FeedStats(offset)
    per = args.streams_per_conn
    shards = [FeedShard(i, symbols[o : o + per], routes, stats) for i, o in enumerate(range(0, len(symbols), per))]
    log.info("%d websocket connection(s), %d worker thread(s)", len(shards), n_workers)

    sink.start()
    if recorder:
        recorder.start()
    for w in workers:
        w.start()
    tasks = [asyncio.create_task(s.run()) for s in shards] + [asyncio.create_task(monitor(stats, workers, sink))]
    try:
        await asyncio.gather(*tasks)
    finally:
        for t in tasks:
            t.cancel()
        for w in workers:
            w.q.put(None)
        for w in workers:
            w.join()
        sink.q.put(None)  # after workers drained, so their last bars are flushed
        sink.join()
        if recorder:
            recorder.q.put(None)
            recorder.join()
            log.info("recorded %d trades (%d lost)", recorder.written, recorder.failed)


class _NullSink:
    def write(self, bars):
        pass

    def close(self):
        pass


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        asyncio.run(amain(parse_args()))
    except KeyboardInterrupt:
        log.info("stopped")


if __name__ == "__main__":
    main()
