"""Shared-memory ring vs multiprocessing.Queue vs Pipe: delivered throughput and latency.

    python -m shmfeed.bench                     # 1k / 10k / 100k msg/s and flat out
    python -m shmfeed.bench --seconds 3 --max-n 300000

The producer is this process; the consumer is a fresh child process per run. Every message is
the same six trade fields. Latency = producer timestamp -> consumer holds the record, both from
time.perf_counter_ns(), one system-wide clock (QueryPerformanceCounter on Windows).
The shm consumer busy-polls (one core at 100%); Queue and Pipe consumers block in the kernel.
"""
import argparse
import multiprocessing as mp
from time import perf_counter_ns, sleep

import numpy as np

from shmfeed.ring import Reader, Ring

RATES = [1_000, 10_000, 100_000, 0]  # msg/s; 0 = as fast as the producer can go
TIMEOUT_S = 120


def summary(lat_ns, lost, t_last):
    p50, p99 = np.percentile(lat_ns, [50, 99]) / 1e3 if len(lat_ns) else (np.nan, np.nan)
    return len(lat_ns), lost, p50, p99, t_last


def shm_consumer(name, n, ready, out):
    ring = Ring.attach(name)
    rd = Reader(ring)
    lat = np.empty(n, np.int64)
    got = t_last = 0
    ready.set()
    deadline = perf_counter_ns() + TIMEOUT_S * 10**9
    while got + rd.lost < n and perf_counter_ns() < deadline:
        recs, _ = rd.read()
        if recs.size:
            t_last = perf_counter_ns()
            lat[got:got + len(recs)] = t_last - recs["recv_ts"]
            got += len(recs)
    out.put(summary(lat[:got], rd.lost, t_last))
    ring.close()


def msg_consumer(src, n, ready, out):
    recv = src.get if hasattr(src, "get") else src.recv  # mp.Queue or Pipe connection
    lat = np.empty(n, np.int64)
    ready.set()
    for i in range(n):
        m = recv()
        lat[i] = perf_counter_ns() - m[4]
    out.put(summary(lat, 0, perf_counter_ns()))


def run(transport, rate, n):
    ready, out = mp.Event(), mp.Queue()
    ring = None
    if transport == "shm ring":
        ring = Ring.create(capacity=1 << 16)
        child = mp.Process(target=shm_consumer, args=(ring.name, n, ready, out))
        send = lambda i, ts: ring.write(1, 100.0, 0.5, i, ts, 0)  # noqa: E731
    elif transport == "mp.Queue":
        q = mp.Queue()
        child = mp.Process(target=msg_consumer, args=(q, n, ready, out))
        send = lambda i, ts: q.put((1, 100.0, 0.5, i, ts, 0))  # noqa: E731
    else:
        r, w = mp.Pipe(duplex=False)
        child = mp.Process(target=msg_consumer, args=(r, n, ready, out))
        send = lambda i, ts: w.send((1, 100.0, 0.5, i, ts, 0))  # noqa: E731
    child.start()
    try:
        ready.wait(30)
        period = 1e9 / rate if rate else 0.0
        t0 = perf_counter_ns()
        for i in range(n):
            if period:
                due = t0 + i * period
                while perf_counter_ns() < due:
                    sleep(0)  # releases the GIL: a pure spin starves mp.Queue's feeder thread for up to 5 ms at a time
            send(i, perf_counter_ns())
        t_sent = perf_counter_ns()
        got, lost, p50, p99, t_last = out.get(timeout=TIMEOUT_S)
        child.join(10)
    finally:
        if child.is_alive():
            child.terminate()
        if ring is not None:
            ring.close()
            ring.unlink()
    return n / (t_sent - t0) * 1e9, got / max(t_last - t0, 1) * 1e9, p50, p99, lost


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seconds", type=float, default=2.0, help="length of each paced run")
    p.add_argument("--max-n", type=int, default=200_000, help="messages in the flat-out run")
    p.add_argument("--transports", nargs="*", default=["shm ring", "mp.Queue", "mp.Pipe"])
    args = p.parse_args()

    print("| transport | target msg/s | sent msg/s | delivered msg/s | p50 us | p99 us | lost |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for transport in args.transports:
        for rate in RATES:
            n = int(rate * args.seconds) if rate else args.max_n
            sent, delivered, p50, p99, lost = run(transport, rate, n)
            target = f"{rate:,}" if rate else "max"
            print(f"| {transport} | {target} | {sent:,.0f} | {delivered:,.0f} | {p50:,.1f} | {p99:,.1f} | {lost} |", flush=True)


if __name__ == "__main__":
    main()
