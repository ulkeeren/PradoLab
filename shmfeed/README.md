# shmfeed: shared-memory trade feed prototype (TG-12)

A learning prototype for the transport, and the first step toward moving CPU-heavy work out of Python.
Production (`pradolab/`, `gofeed/`, the WAL) does not import or use it.

```
websocket (asyncio, 1 conn) ──write──► [ ring in shared memory ] ◄──read── consumer process 1
     producer process                    header + N × 64-byte slots ◄──read── consumer process 2 ...
```

- `ring.py`: `Ring` (create / attach / write / close / unlink) and `Reader` (one cursor per consumer)
- `bench.py`: ring vs `multiprocessing.Queue` vs `multiprocessing.Pipe`
- `demo.py`: live Binance futures aggTrade → ring → consumer process printing per-symbol stats
- `goproducer/`: Go writer for the same layout through a Windows named file mapping (synthetic trades)

```bash
python -m pytest -q tests/test_shmfeed.py
python -m shmfeed.bench                          # ~1 min
python -m shmfeed.demo btcusdt ethusdt solusdt --seconds 20
```

## Layout (version 1)

| offset | header (64 B) | | slot (64 B, one cache line) |
|---:|---|---|---|
| 0 | magic `"TGSHMRNG"` u64 | | seq i64 |
| 8 | version u32, record_size u32 | | price f64 |
| 16 | capacity u64 (power of two) | | qty f64 |
| 24 | write_seq i64 | | exch_ts i64 (ms) |
| 32 | pad | | recv_ts i64 (ns) |
| 40 | | | symbol_id u32, flags u32 (bit 0 = buyer is maker) |

Record n goes to slot `n % capacity`. Writer: `slot.seq = 2n+1` (busy) → payload → `slot.seq = 2n+2` (done) →
`write_seq = n+1`. Reader: read seq, copy, read seq again; keep the record only if both reads are `2n+2`.
A seq above `2n+2` means the writer has lapped this reader (count it as lost). A seq below it means the
writer is still busy on that slot (stop and retry). Readers copy in batches with numpy, so one `read()`
call can return thousands of records.

## Benchmark

`python -m shmfeed.bench`: producer in the main process, consumer in a fresh child process per row, every message
carries the same six trade fields. Latency runs from the producer's timestamp to the moment the consumer holds the record,
using `perf_counter_ns` (QueryPerformanceCounter, one clock for all processes). Paced rows: 2 s each; `max` = 200,000
messages as fast as the producer can send them.
Machine: i3-12100F (4 cores / 8 threads), Windows 11, Python 3.14.3, numpy 2.5.1, **not idle**: other sessions'
Python processes were using about 3 cores, and the production recorder was running.

| transport | target msg/s | sent msg/s | delivered msg/s | p50 µs | p99 µs | lost |
|---|---:|---:|---:|---:|---:|---:|
| shm ring | 1,000 | 1,000 | 1,000 | 44.3 | 2,939.9 | 0 |
| shm ring | 10,000 | 10,000 | 10,000 | 21.3 | 2,711.5 | 0 |
| shm ring | 100,000 | 100,000 | 100,000 | 18.8 | 1,348.2 | 0 |
| shm ring | max | 1,403,843 | 1,403,632 | 18.6 | 93.6 | 0 |
| mp.Queue | 1,000 | 1,000 | 1,000 | 65.7 | 3,675.9 | 0 |
| mp.Queue | 10,000 | 10,000 | 10,000 | 44.0 | 2,232.8 | 0 |
| mp.Queue | 100,000 | 100,000 | 70,697 | 891,379.6 | 1,132,484.1 | 0 |
| mp.Queue | max | 1,221,825 | 119,861 | 869,158.0 | 1,487,865.9 | 0 |
| mp.Pipe | 1,000 | 1,000 | 1,000 | 34.0 | 143.4 | 0 |
| mp.Pipe | 10,000 | 10,000 | 10,000 | 18.3 | 86.7 | 0 |
| mp.Pipe | 100,000 | 99,999 | 99,998 | 12.4 | 110.5 | 0 |
| mp.Pipe | max | 133,567 | 133,567 | 11.5 | 140.3 | 0 |

How to read it:
- **Throughput is where shared memory wins: about 10×.** The ring delivered 1.3–1.4 M msg/s across two runs,
  and the limit is the Python `write()` call (≈0.7 µs). Pipe tops out around 110–135 k msg/s, because every message
  is pickled and passes through two system calls. Queue tops out around 120 k msg/s.
- **`mp.Queue` "sent" is not "delivered".** `put()` only appends to a list inside the producer. A hidden feeder
  thread then pickles each message and writes it to a pipe. At 100 k msg/s that thread can't keep up, so the backlog
  grows and latency reaches about 1 s. The first version of this benchmark paced the producer with a pure spin loop.
  That loop held the GIL, which starved the feeder thread, and Queue latency hit 150 ms even at 1 k msg/s. A producer
  that does CPU work in its main thread delays its own Queue in the same way.
- **At low rates, Python's p50 latency is about the same for all three (10–60 µs).** The shared memory itself
  is not the slow part. The reader's numpy bookkeeping costs about 10 µs per `read()`. A C++ or Go reader spinning
  on `write_seq` would see a record roughly 100 ns after it is written.
- **The ring's p99 is noisy on a busy machine (0.1–4 ms across runs), while Pipe stays at 0.1–0.2 ms.** The ring's
  consumer busy-polls, so the OS treats it like any CPU-bound thread and pauses it when other work is waiting.
  The Pipe consumer sleeps in the kernel, and Windows gives a thread a priority boost when its I/O wakes it.
  In a scratch run with the consumer at HIGH priority, the ring's p99 fell to 95–190 µs at all three paced rates.
  That was one run per rate, so treat it as a strong hint, not a proof.

Live demo (`python -m shmfeed.demo`, 20 s, btcusdt/ethusdt/solusdt): 1,181 trades, 0 lost. Ring → consumer
p50 was 0.8 ms; that is mostly the consumer's 1 ms poll sleep. The exchange → producer lag p50 was 174 ms,
measured from trade time `T` after correcting for the clock offset.

## Control question: why is shared memory faster than a queue or a pipe, and what do you manage yourself?

**Why faster.** A queue or pipe sends a message in four steps: serialize it (pickle), copy it into the kernel
(system call), copy it out in the other process (system call), and rebuild Python objects (unpickle). That is
about 7–10 µs per message in Python. With shared memory, both processes map the *same physical pages*. Writing
a record is just storing 64 bytes at an address: no system call, no extra copy, no serialization, because the
layout is already binary. The reader can also take thousands of records in a single numpy copy. The kernel is out of
the data path, but it was also doing jobs for you, and now you have to do them yourself:

**1. Lifetime and cleanup.** A pipe disappears when both ends close. A shared-memory segment follows OS rules,
and those differ by OS:
- *Windows*: the segment is a named mapping backed by the pagefile, and it lives as long as any process holds a handle.
  `unlink()` does nothing. When the last process closes, the data is gone; nothing can keep a ring alive with no
  process attached. (`test_cleanup_and_lifetime` checks this.)
- *Linux/macOS*: the segment is a file in `/dev/shm` and stays there until someone unlinks it, even after every process
  has died. A crash leaks memory until a reboot or a manual cleanup. Python's resource tracker also unlinks segments
  when the process that registered them exits. That is why `Ring.attach` passes `track=False`: otherwise a consumer
  exiting would delete the producer's ring.
- *Python-specific*: numpy views keep the buffer pinned, so `SharedMemory.close()` raises `BufferError` while any
  view is alive. `Ring.close()` drops its views first, and `read()` returns copies, never views into the ring.

**2. Synchronization and memory ordering.** There is no lock, and nothing wakes the reader up. You get a
correct reader only by ordering the writes carefully (the seqlock above), and the guarantees come from the
CPU rather than the language:
- Python has no atomics or memory fences. The ring is correct on x86-64 because of TSO ordering: stores become
  visible in the order they were made, and loads are not reordered with other loads.
- Each sequence number is an aligned 8-byte numpy store, which compiles to a single `mov`. This is observed
  behaviour, not a documented guarantee.
- On ARM (Apple M-series, AWS Graviton), the same Python code could show a reader a new `write_seq` before the payload.
- So the ring is x86-64 only, and that includes `goproducer/`, which builds only for amd64. An atomic store on
  `seq` alone is not enough there: on arm64 it is a release store, and the plain payload stores after it may become
  visible first.
- To make it portable, C++ would use `std::atomic` (relaxed payload, a release fence after the busy mark,
  release stores and acquire loads). Go would write and read *every* field through `sync/atomic`, using
  `math.Float64bits` for the floats.

Waking up is a cost you choose:
- busy-polling uses a whole core and gets preempted on a loaded machine (the p99 above);
- sleep-polling adds the sleep to the latency (the demo's ~1 ms);
- an OS event brings back the system call you were trying to avoid.

**3. Slow consumers and back-pressure.** Each transport handles a slow reader differently:
- *Pipe*: when the OS buffer is full, the producer blocks. For a market data feed that is the worst outcome: the
  websocket stops being read and Binance eventually disconnects you.
- *Queue*: grows without limit in the producer's memory (the 1 s backlog above).
- *Ring*: never blocks and never grows. It overwrites the oldest data, and a lapped reader finds out through the
  sequence numbers (`lost`) instead of getting garbage.

That fits market data: a consumer that fell behind should know it lost data and resynchronize (in PradoLab's case,
from the WAL), not slow down the feed for everyone. If you really need back-pressure, each reader publishes its
position in shared memory and the writer waits for the slowest one (the LMAX Disruptor design). Then one stuck
reader stalls everybody.

**4. Crash recovery.** The kernel no longer tells you when the other side has died:
- *Producer dies mid-write*: the slot stays odd (busy), but `write_seq` was never advanced, so readers just wait
  at that point. A restarted producer resumes at `write_seq` (`Ring.__init__` reads it), but on Windows only if some
  reader still holds the mapping; otherwise the ring is gone and everyone starts fresh.
- *A reader cannot tell a dead producer from a quiet market.* That needs a heartbeat, for example a timestamp in the
  header that the producer updates every second. Not built here.
- *Consumer crash*: this is the good news. Readers share no state and take no locks, so a dying consumer cannot
  hurt the producer or the other readers. (A process that dies while holding a `multiprocessing.Lock` deadlocks
  everyone else.)

**5. Fixed schema and versioning.** With a queue you can send any Python object. Here the byte layout *is* the
interface, shared across processes and across languages (`ring.py` and `goproducer/main.go` must agree byte for byte).
- The header carries magic, version, record size and capacity, and `Ring.attach` refuses a mismatch
  (`test_attach_rejects_other_schema_version`).
- Any field change means bumping `VERSION` and redeploying every side.
- Records are fixed size: no strings, so symbols become integer ids. The id → symbol table is not in the ring;
  the demo passes it on the command line. A real system would put it in the header or in a second segment.
- Prices become f64, which is fine for analytics but not exact decimals; the WAL keeps the exact strings.

## Bugs fixed relative to `websocketConnection/websocket_connection.py`

The user's prototype in the main checkout was read but not changed:
- `register_endpoints` looped over `self.symbols_[0]`, so for several symbols it subscribed to the *letters of the first
  symbol*. `stream_url()` loops over the list.
- For one symbol it used `/ws/...`, whose messages are the bare event with no `"data"` wrapper, so `["data"]` raised
  `KeyError`. `stream_url()` always uses the combined `/stream?streams=` endpoint (as `pradolab/feed.py` does), and
  `unwrap()` accepts both shapes anyway. Both cases are tested, and both were run live.
