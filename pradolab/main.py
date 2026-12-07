import argparse
import asyncio
import logging
import sys
import time
import zlib

from .control import Control
from .feed import FeedShard, FeedStats
from .record.meta import log_universe_change, save_thresholds
from .record.recorder import TradeRecorder
from .refresh import plan_refresh
from .sink import PrintSink, SinkThread, TimescaleSink
from .symbols import clock_offset_ms, load_universe
from .workers import Worker

log = logging.getLogger("pradolab")


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="pradolab")
    p.add_argument("--symbols", help="comma separated, e.g. btcusdt,ethusdt (default: whole universe)")
    p.add_argument("--top", type=int, default=0, help="only the N most liquid symbols (0 = all)")
    p.add_argument("--tradfi", action="store_true", help="also include Binance TradFi perps (gold, oil, equities, ETFs)")
    p.add_argument("--bars", default="tick,volume,dollar",
                   help="bar kinds: tick,volume,dollar, tick_run,volume_run,dollar_run, "
                        "tick_imbalance,volume_imbalance,dollar_imbalance")
    p.add_argument("--bars-per-day", type=int, default=50, help="target bars/day/symbol used to derive thresholds")
    p.add_argument("--workers", type=int, default=4, help="worker threads (each owns a fixed set of symbols)")
    p.add_argument("--streams-per-conn", type=int, default=200, help="symbols per websocket connection (max 1024)")
    p.add_argument("--db", action="store_true", help="write bars to TimescaleDB (env: DB_*) instead of logging them")
    p.add_argument("--record", metavar="DIR", help="append raw trades to a WAL under DIR (keep it outside OneDrive)")
    p.add_argument("--exchange-id", default="binance_futures", help="exchange name used in the recording layout")
    p.add_argument("--writer-tag", default="", help="WAL file tag, unique per concurrently running recorder")
    p.add_argument("--refresh-min", type=float, default=None,
                   help="re-read the symbol universe every N minutes and subscribe to new listings "
                        "(default 30 with --record and no --symbols, otherwise off; 0 = off)")
    p.add_argument("--quiet-bars", action="store_true", help="don't log individual bars")
    return p.parse_args(argv)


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


async def watch_control(control: Control, stop: asyncio.Event, every: float = 1.0):
    while True:
        await asyncio.sleep(every)
        if control.stop_requested():
            log.info("stop requested through the control directory")
            stop.set()
            return


async def write_status(control, stats, workers, recorder, shards, tracked, tag, every: float = 5.0):
    while True:
        control.write_status({
            "tag": tag, "symbols": len(tracked), "shards_total": len(shards),
            "shards_connected": sum(s.connected for s in shards), "msgs": stats.msgs,
            "recorded": recorder.written if recorder else 0, "reconnects": stats.reconnects,
            "bad_msgs": stats.bad_msgs, "gaps": sum(w.gaps for w in workers),
        })
        await asyncio.sleep(every)


async def amain(args) -> int:
    only = args.symbols.split(",") if args.symbols else None
    thresholds = load_universe(args.bars_per_day, args.top, only, args.tradfi)
    symbols = list(thresholds)
    log.info("universe: %d symbols", len(symbols))

    sink = SinkThread(TimescaleSink() if args.db else PrintSink() if not args.quiet_bars else _NullSink())
    n_workers = max(1, min(args.workers, len(symbols)))
    recorder = TradeRecorder(args.record, args.exchange_id, tag=args.writer_tag) if args.record else None
    control = Control(args.record) if args.record else None
    if recorder:
        save_thresholds(args.record, args.exchange_id, thresholds)
    workers = [Worker(i, thresholds, sink.q, tuple(args.bars.split(',')), recorder.q if recorder else None) for i in range(n_workers)]

    def route_for(symbol):  # crc32 (not hash()) so the symbol -> worker mapping is stable across runs
        return workers[zlib.crc32(symbol.encode()) % n_workers].q

    routes = {s: route_for(s) for s in symbols}
    offset = clock_offset_ms()
    log.info("local clock is %.0fms behind Binance (lag figures are corrected for this)", offset)
    stats = FeedStats(offset)

    tracked = set(symbols)
    shards: list[FeedShard] = []
    tasks: list[asyncio.Task] = []
    stop = asyncio.Event()
    failures: list = []

    def on_done(t: asyncio.Task):
        if not t.cancelled() and t.exception() is not None:
            log.error("task %s failed: %r", t.get_name(), t.exception())
            failures.append(t)
            stop.set()

    def spawn(coro, name):
        t = asyncio.create_task(coro, name=name)
        t.add_done_callback(on_done)
        tasks.append(t)

    def add_shards(syms):
        per = args.streams_per_conn
        for o in range(0, len(syms), per):
            sh = FeedShard(len(shards), syms[o:o + per], routes, stats)
            shards.append(sh)
            spawn(sh.run(), f"shard-{sh.shard_id}")

    async def refresh_loop(interval_s):
        absent: dict = {}
        while True:
            await asyncio.sleep(interval_s)
            try:
                fresh = await asyncio.to_thread(load_universe, args.bars_per_day, args.top, only, args.tradfi)
            except Exception as e:
                log.warning("universe refresh failed: %r", e)
                continue
            added, removed, absent = plan_refresh(tracked, set(fresh), absent)
            if not (added or removed):
                log.info("universe refresh: no change (%d symbols)", len(tracked))
                continue
            for s in added:  # thresholds and routes first, so no message can arrive for an unknown symbol
                thresholds.setdefault(s, fresh[s])
                routes.setdefault(s, route_for(s))
            if added:
                tracked.update(added)
                add_shards(added)
            if removed:
                for sh in shards:
                    sh.drop_symbols(removed)
                tracked.difference_update(removed)
            log.info("universe refresh: +%d %s, -%d %s", len(added), added[:10], len(removed), removed[:10])
            if args.record:
                save_thresholds(args.record, args.exchange_id, thresholds)
                log_universe_change(args.record, args.exchange_id, added, removed)

    refresh_min = args.refresh_min
    if refresh_min is None:
        refresh_min = 30.0 if (args.record and not args.symbols) else 0.0

    sink.start()
    if recorder:
        recorder.start()
    for w in workers:
        w.start()
    add_shards(symbols)
    log.info("%d websocket connection(s), %d worker thread(s), universe refresh %s", len(shards), n_workers,
             f"every {refresh_min:g} min" if refresh_min else "off")
    spawn(monitor(stats, workers, sink), "monitor")
    if control:
        spawn(watch_control(control, stop), "control")
        spawn(write_status(control, stats, workers, recorder, shards, tracked, args.writer_tag), "status")
    if refresh_min and not args.symbols:
        spawn(refresh_loop(refresh_min * 60), "refresh")

    try:
        await stop.wait()
    finally:
        log.info("shutting down: closing connections, draining queues, flushing the WAL")
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)  # no more messages after this point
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
        if control:
            control.clear_status()
    return 1 if failures else 0


class _NullSink:
    def write(self, bars):
        pass

    def close(self):
        pass


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    code = 0
    try:
        code = asyncio.run(amain(parse_args()))
    except KeyboardInterrupt:
        log.info("stopped")
    sys.exit(code)


if __name__ == "__main__":
    main()
