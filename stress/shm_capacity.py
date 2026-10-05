"""How much shared memory can this machine hold, expressed as "symbols of ring buffer"?

Allocates one named SharedMemory ring buffer per fake symbol (touching every
page so it is really committed) until it hits the RAM budget or the OS refuses.
Everything is released at the end.

    python -m stress.shm_capacity                      # 25% of currently free RAM
    python -m stress.shm_capacity --cap-pct 60 --slots 16384

A ring buffer row is 8 float64 fields (ts, price, qty, first_id, last_id, agg_id,
is_sell, pad) = 64 bytes, plus a 64-byte header (head/tail counters).
"""
import argparse
import time
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import psutil

ROW_BYTES = 64
HEADER_BYTES = 64
PAGE = 4096


def mib(n):
    return n / (1 << 20)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slots", type=int, default=4096, help="ring buffer rows per symbol")
    p.add_argument("--cap-pct", type=float, default=25.0, help="stop at this %% of currently available RAM (safety)")
    args = p.parse_args()

    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    budget = vm.available * args.cap_pct / 100
    size = HEADER_BYTES + args.slots * ROW_BYTES
    print(f"RAM total={mib(vm.total):.0f} MiB  available={mib(vm.available):.0f} MiB  pagefile/swap={mib(sw.total):.0f} MiB")
    print(f"ring buffer per symbol: {args.slots} slots x {ROW_BYTES} B = {size / 1024:.0f} KiB; budget {mib(budget):.0f} MiB ({args.cap_pct}% of free)")

    segs: list[SharedMemory] = []
    t0 = time.perf_counter()
    used = 0
    reason = "budget reached"
    try:
        while used + size <= budget:
            shm = SharedMemory(create=True, size=size)
            segs.append(shm)
            view = np.ndarray((size,), dtype=np.uint8, buffer=shm.buf)
            view[::PAGE] = 1  # touch every page so it is actually committed
            del view
            used += size
            if len(segs) % 500 == 0:
                print(f"  {len(segs):6d} segments  {mib(used):8.0f} MiB  free RAM now {mib(psutil.virtual_memory().available):.0f} MiB")
    except (OSError, MemoryError, ValueError) as e:
        reason = f"OS refused: {e!r}"
    dt = time.perf_counter() - t0

    after = psutil.virtual_memory().available
    n = len(segs)
    print(f"\nstopped: {reason}")
    print(f"allocated {n} segments = {mib(used):.0f} MiB in {dt:.2f}s ({n / dt:.0f} segments/s)")
    print(f"free RAM dropped by {mib(vm.available - after):.0f} MiB (expected ~{mib(used):.0f} MiB)")
    per_gib = (1 << 30) // size
    print(f"=> {per_gib} symbols per GiB at {args.slots} slots; with all {mib(vm.available) / 1024:.1f} GiB free: ~{int(vm.available // size)} symbols")

    for s in segs:
        s.close()
        s.unlink()
    print("released.")


if __name__ == "__main__":
    main()
