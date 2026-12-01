"""Single-producer, multi-consumer ring of fixed-size trade records in shared memory.

Layout (little-endian, version 1):

    [header, 64 B][slot 0, 64 B][slot 1, 64 B] ... [slot capacity-1, 64 B]

    header: magic u64 | version u32 | record_size u32 | capacity u64 | write_seq i64 | pad
    slot:   seq i64 | price f64 | qty f64 | exch_ts i64 (ms) | recv_ts i64 (ns) | symbol_id u32 | flags u32 | pad

Record number n (0, 1, 2, ...) lives in slot n % capacity. The producer writes it as a
seqlock: slot.seq = 2n+1 (busy), payload, slot.seq = 2n+2 (done), then header.write_seq = n+1.
A reader copies seq, payload, seq again and keeps the record only if both seq reads are 2n+2.
Fresh memory is zero, and 2n+2 is never 0, so an unwritten slot never looks valid.

There is no back-pressure: the producer never waits. A reader that falls more than `capacity`
records behind is lapped; read() skips what was overwritten and reports it as `lost`.

Memory-ordering assumptions (honest version):
- Python has no atomics or fences. This works on x86-64 because of TSO: stores become visible
  in program order and loads are not reordered with other loads. On ARM (Apple M-series,
  Graviton) the hardware may reorder, so a reader could see write_seq = n+1 before the payload.
- Each seq / write_seq store is one numpy assignment to an aligned 8-byte integer, which the
  compiler emits as a single mov: no reader sees half of it. That is an observed property of
  numpy on x86-64, not a guarantee anyone documents.
- The three steps (seq, payload, seq) are separate numpy calls, so the C compiler cannot reorder
  them either; the interpreter runs them in order.
So the ring is x86-64 only, Go writer included (goproducer/main.go builds only for amd64).
To make it portable in C++: std::atomic<int64_t> seq.store(odd, relaxed) + atomic_thread_fence(release)
before the payload, the payload as relaxed atomics, then seq.store(even, release) and write_seq.store(release);
readers use acquire loads and a fence before the second seq load. In Go, atomic stores on seq alone are
not enough: on arm64 they are release stores, which later plain payload stores may overtake, so the
payload must go through sync/atomic too (math.Float64bits for the floats), with atomic loads in readers.
"""
from multiprocessing.shared_memory import SharedMemory

import numpy as np

MAGIC = int.from_bytes(b"TGSHMRNG", "little")
VERSION = 1

HEADER = np.dtype({
    "names": ["magic", "version", "record_size", "capacity", "write_seq"],
    "formats": ["<u8", "<u4", "<u4", "<u8", "<i8"],
    "offsets": [0, 8, 12, 16, 24],
    "itemsize": 64,
})
RECORD = np.dtype({
    "names": ["seq", "price", "qty", "exch_ts", "recv_ts", "symbol_id", "flags"],
    "formats": ["<i8", "<f8", "<f8", "<i8", "<i8", "<u4", "<u4"],
    "offsets": [0, 8, 16, 24, 32, 40, 44],
    "itemsize": 64,  # one cache line per slot
})
FLAG_BUYER_MAKER = 1  # aggTrade "m": the seller was the aggressor

EMPTY = np.empty(0, RECORD)


class Ring:
    def __init__(self, shm: SharedMemory, capacity: int, owner: bool):
        self.shm, self.name, self.owner = shm, shm.name, owner
        self.capacity, self.mask = capacity, capacity - 1
        self.hdr = np.ndarray((), HEADER, shm.buf)
        self.head = np.ndarray((1,), "<i8", shm.buf, HEADER.fields["write_seq"][1])
        self.slots = np.ndarray((capacity,), RECORD, shm.buf, HEADER.itemsize)
        self.seq = self.slots["seq"]
        self._n = int(self.head[0])  # a restarted producer resumes after the last published record

    @classmethod
    def create(cls, name: str | None = None, capacity: int = 1 << 16) -> "Ring":
        if capacity <= 0 or capacity & (capacity - 1):
            raise ValueError("capacity must be a power of two")
        shm = SharedMemory(name, create=True, size=HEADER.itemsize + capacity * RECORD.itemsize)
        hdr = np.ndarray((), HEADER, shm.buf)
        hdr[()] = (0, VERSION, RECORD.itemsize, capacity, 0)
        hdr["magic"] = MAGIC  # last, so an attacher that sees the magic sees a complete header
        del hdr
        return cls(shm, capacity, owner=True)

    @classmethod
    def attach(cls, name: str) -> "Ring":
        shm = SharedMemory(name, track=False)  # track=False: a consumer exiting must not unlink the producer's ring (POSIX)
        hdr = np.ndarray((), HEADER, shm.buf)
        magic, version, rsize, cap = (int(hdr[k]) for k in ("magic", "version", "record_size", "capacity"))
        del hdr
        if (magic, version, rsize) != (MAGIC, VERSION, RECORD.itemsize) or shm.size < HEADER.itemsize + cap * RECORD.itemsize:
            shm.close()
            raise ValueError(f"{name}: not a v{VERSION} trade ring (magic={magic:#x} version={version} record_size={rsize})")
        return cls(shm, cap, owner=False)

    def write(self, symbol_id: int, price: float, qty: float, exch_ts: int, recv_ts: int, flags: int = 0):
        """Append one record. Only one process may write to a ring."""
        n = self._n
        i = n & self.mask
        busy = 2 * n + 1
        self.seq[i] = busy  # readers copying this slot from now on will reject it
        self.slots[i] = (busy, price, qty, exch_ts, recv_ts, symbol_id, flags)
        self.seq[i] = busy + 1  # slot now holds record n
        self.head[0] = n + 1  # publish
        self._n = n + 1

    def close(self):
        # Numpy views pin shm.buf: SharedMemory.close() raises BufferError while any of them lives.
        self.hdr = self.head = self.slots = self.seq = None
        self.shm.close()

    def unlink(self):
        """POSIX: removes the name now. Windows: no-op; the mapping dies when its last handle closes."""
        self.shm.unlink()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        if self.owner:
            self.unlink()


class Reader:
    """One consumer's cursor. Readers share nothing with each other and never write to the ring."""

    def __init__(self, ring: Ring, from_oldest: bool = False):
        self.ring = ring
        w = int(ring.head[0])
        self.pos = max(0, w - ring.capacity) if from_oldest else w  # next record number to read
        self.lost = 0

    def _copy(self, idx):
        return self.ring.slots[idx]

    def read(self, max_n: int | None = None) -> tuple[np.ndarray, int]:
        """Return (copied records in order, records lost since the last call)."""
        ring = self.ring
        r, w = self.pos, int(ring.head[0])
        lost = max(0, w - r - ring.capacity)  # already overwritten before we looked
        r += lost
        n = min(w - r, max_n or ring.capacity)
        if n <= 0:
            self.pos, self.lost = r, self.lost + lost
            return EMPTY, lost
        nums = np.arange(r, r + n)
        idx, want = nums & ring.mask, nums * 2 + 2
        before = ring.seq[idx]
        data = self._copy(idx)
        after = ring.seq[idx]
        # seq beyond what we want: the writer lapped us, before or during the copy. Everything up to
        # the last such slot is dropped so the records we return stay contiguous.
        lapped = np.flatnonzero((before > want) | (after > want))
        k = int(lapped[-1]) + 1 if lapped.size else 0
        # seq short of what we want: writer still busy on it (or never got there). Stop and retry later.
        busy = np.flatnonzero((before[k:] != want[k:]) | (after[k:] != want[k:]))
        end = k + int(busy[0]) if busy.size else n
        self.pos = r + end
        lost += k
        self.lost += lost
        return data[k:end], lost
