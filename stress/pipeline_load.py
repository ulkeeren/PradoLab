"""CPU capacity of the worker/bar-builder stage, no network involved.

Synthetic aggTrades (Zipf-skewed over N symbols, like a real market where a few
symbols dominate) are pushed through the real `Worker` code.

  threads:   K worker threads draining pre-filled queues (what pradolab runs today)
  processes: K processes each running the same code on their own symbol slice
             (CPU ceiling if the GIL is removed from the picture; no IPC cost counted)

    python -m stress.pipeline_load --symbols 500 --trades 300000 --counts 1,2,4,8
"""
import argparse
import multiprocessing as mp
import queue
import random
import time
import zlib

import psutil

from pradolab.symbols import Thresholds
from pradolab.workers import Worker


def gen(n_symbols: int, n_trades: int, seed: int = 1):
    rng = random.Random(seed)
    syms = [f"SYM{i:05d}USDT" for i in range(n_symbols)]
    prices = {s: rng.uniform(0.05, 60000) for s in syms}
    thresholds = {s: Thresholds(tick=30, volume=15.0, dollar=prices[s] * 15.0) for s in syms}
    cum = []
    acc = 0.0
    for i in range(n_symbols):  # Zipf weights
        acc += 1.0 / (i + 1)
        cum.append(acc)
    picks = rng.choices(syms, cum_weights=cum, k=n_trades)
    agg = dict.fromkeys(syms, 0)
    tid = dict.fromkeys(syms, 0)
    ts = 1_700_000_000_000
    trades = []
    for s in picks:
        agg[s] += 1
        n = 1 + int(rng.expovariate(1.0))
        first, last = tid[s] + 1, tid[s] + n
        tid[s] = last
        prices[s] *= 1 + rng.gauss(0, 0.0003)
        ts += 1
        trades.append((s, agg[s], prices[s], rng.expovariate(1.0), first, last, ts, rng.random() < 0.5))
    return thresholds, trades


def bench_threads(thresholds, trades, k):
    out = queue.SimpleQueue()
    workers = [Worker(i, thresholds, out) for i in range(k)]
    for t in trades:  # route + preload outside the timed region
        workers[zlib.crc32(t[0].encode()) % k].q.put(t)
    for w in workers:
        w.q.put(None)
    t0 = time.perf_counter()
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    dt = time.perf_counter() - t0
    return len(trades) / dt, sum(w.bars for w in workers)


def _proc(i, k, n_symbols, n_trades, barrier, res):
    thresholds, trades = gen(max(1, n_symbols // k), n_trades // k, seed=i + 1)
    w = Worker(i, thresholds, queue.SimpleQueue())  # never started; _process is called inline
    barrier.wait()
    t0 = time.perf_counter()
    for t in trades:
        w._process(t)
    res.put((len(trades), time.perf_counter() - t0, w.bars))


def bench_procs(n_symbols, n_trades, k):
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(k)
    res = ctx.Queue()
    ps = [ctx.Process(target=_proc, args=(i, k, n_symbols, n_trades, barrier, res)) for i in range(k)]
    for p in ps:
        p.start()
    rows = [res.get() for _ in ps]
    for p in ps:
        p.join()
    wall = max(r[1] for r in rows)
    return sum(r[0] for r in rows) / wall, sum(r[2] for r in rows)


def state_memory(n_symbols=20000):
    """RAM held by builder state alone (3 bar builders per symbol)."""
    proc = psutil.Process()
    thresholds = {f"S{i}": Thresholds(30, 15.0, 1000.0) for i in range(n_symbols)}
    before = proc.memory_info().rss
    w = Worker(0, thresholds, queue.SimpleQueue())
    for s in thresholds:
        w._builders_for(s)
    return (proc.memory_info().rss - before) / n_symbols


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbols", type=int, default=500)
    p.add_argument("--trades", type=int, default=300_000)
    p.add_argument("--counts", default="1,2,4,8", help="worker thread/process counts to try")
    args = p.parse_args()

    ks = [int(x) for x in args.counts.split(",")]
    print(f"{psutil.cpu_count(logical=False)} physical / {psutil.cpu_count()} logical cores")
    print(f"builder state: ~{state_memory():.0f} bytes per symbol (tick+volume+dollar)\n")

    thresholds, trades = gen(args.symbols, args.trades)
    print(f"{args.trades:,} synthetic trades over {args.symbols} symbols (Zipf)\n")
    print(f"{'workers':>8} | {'threads trades/s':>17} {'bars':>8} | {'procs trades/s':>15} {'bars':>8}")
    for k in ks:
        tr, tb = bench_threads(thresholds, trades, k)
        pr, pb = bench_procs(args.symbols, args.trades, k)
        print(f"{k:>8} | {tr:>17,.0f} {tb:>8,} | {pr:>15,.0f} {pb:>8,}")
    print("\nReal Binance USDT-perp load seen so far: ~400 trades/s average (bursts are several x higher).")


if __name__ == "__main__":
    main()
