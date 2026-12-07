"""Live demo: Binance futures aggTrade -> shared-memory ring -> consumer process with per-symbol stats.

    python -m shmfeed.demo                          # btcusdt ethusdt solusdt for 20 s
    python -m shmfeed.demo xrpusdt dogeusdt --seconds 30

One public websocket connection, no API key. The producer (this process) owns the ring;
the consumer is a separate process that attaches to it by name.
"""
import argparse
import asyncio
import json
import multiprocessing as mp
import os
import time

import numpy as np
from websockets.asyncio.client import connect

from shmfeed.ring import FLAG_BUYER_MAKER, Reader, Ring
from pradolab.feed import WS_BASE
from pradolab.symbols import clock_offset_ms


def stream_url(symbols: list[str]) -> str:
    """Combined /stream endpoint even for one symbol, so every message has the same shape."""
    return WS_BASE + "/".join(f"{s.lower()}@aggTrade" for s in symbols)


def unwrap(msg: dict) -> dict | None:
    """/stream wraps the event as {"stream", "data"}; /ws/<stream> sends it bare. Accept both."""
    d = msg.get("data", msg)
    return d if isinstance(d, dict) and d.get("e") == "aggTrade" else None


async def produce(ring: Ring, symbols: list[str], seconds: float) -> int:
    ids = {s.upper(): i for i, s in enumerate(symbols)}
    n = 0
    try:
        async with asyncio.timeout(seconds):
            async with connect(stream_url(symbols), max_size=None, close_timeout=1) as ws:
                async for raw in ws:
                    t = time.time_ns()
                    d = unwrap(json.loads(raw))
                    if d is not None:
                        ring.write(ids[d["s"]], float(d["p"]), float(d["q"]), d["T"], t, FLAG_BUYER_MAKER if d["m"] else 0)
                        n += 1
    except TimeoutError:
        pass
    return n


def report(symbols, recs, delivery_us, lost, elapsed, offset_ms):
    sid = recs["symbol_id"]
    k = len(symbols)
    count = np.bincount(sid, minlength=k)
    qty = recs["qty"]
    sell = (recs["flags"] & FLAG_BUYER_MAKER) != 0
    vwap = np.bincount(sid, qty * recs["price"], k) / np.maximum(np.bincount(sid, qty, k), 1e-12)
    buy_q, sell_q = np.bincount(sid, qty * ~sell, k), np.bincount(sid, qty * sell, k)
    lag = recs["recv_ts"] / 1e6 + offset_ms - recs["exch_ts"]  # ms, exchange trade time -> producer got it
    p50, p99 = np.percentile(delivery_us, [50, 99]) if len(delivery_us) else (np.nan, np.nan)
    print(f"--- {elapsed:5.1f} s  {len(recs)} trades  lost {lost}  ring->consumer p50 {p50:.0f} us  p99 {p99:.0f} us")
    print(f"    {'symbol':<10} {'trades':>7} {'vwap':>12} {'buy qty':>12} {'sell qty':>12} {'lag p50 ms':>11}")
    for i, s in enumerate(symbols):
        lag_i = np.median(lag[sid == i]) if count[i] else np.nan
        print(f"    {s.upper():<10} {count[i]:>7} {vwap[i]:>12.4f} {buy_q[i]:>12.3f} {sell_q[i]:>12.3f} {lag_i:>11.1f}", flush=True)


def consume(name: str, symbols: list[str], stop, every: float, offset_ms: float):
    ring = Ring.attach(name)
    rd = Reader(ring, from_oldest=True)
    # shortcut: keeps every record of the run in memory; fine for a short demo, aggregate incrementally for long runs.
    seen, delivery = [], []
    t0 = time.monotonic()
    next_print = t0 + every
    while True:
        done = stop.is_set()  # checked before the read, so the last read drains the ring
        recs, _ = rd.read()
        if recs.size:
            delivery.append((time.time_ns() - recs["recv_ts"]) / 1e3)
            seen.append(recs)
        if done or time.monotonic() >= next_print:
            all_recs = np.concatenate(seen) if seen else recs
            report(symbols, all_recs, np.concatenate(delivery) if delivery else [], rd.lost, time.monotonic() - t0, offset_ms)
            next_print += every
            if done:
                break
        if not recs.size:
            time.sleep(0.001)  # polling, not blocking: delivery latency includes up to ~1 ms of this sleep
    ring.close()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("symbols", nargs="*", default=["btcusdt", "ethusdt", "solusdt"])
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--every", type=float, default=5.0, help="print stats every N seconds")
    args = p.parse_args()

    offset = clock_offset_ms(samples=3)  # Binance clock - local clock, for the lag column
    with Ring.create(f"tgshm_demo_{os.getpid()}", capacity=1 << 14) as ring:
        stop = mp.Event()
        consumer = mp.Process(target=consume, args=(ring.name, args.symbols, stop, args.every, offset))
        consumer.start()
        try:
            print(f"producer: {stream_url(args.symbols)} -> {ring.name} for {args.seconds:.0f} s", flush=True)
            n = asyncio.run(produce(ring, args.symbols, args.seconds))
            print(f"producer: wrote {n} trades", flush=True)
        finally:
            stop.set()
            consumer.join(10)


if __name__ == "__main__":
    main()
