import multiprocessing as mp
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shmfeed.demo import stream_url, unwrap
from shmfeed.ring import Reader, Ring

GO_PRODUCER = Path(__file__).resolve().parents[1] / "shmfeed" / "goproducer"


@pytest.fixture
def ring():
    r = Ring.create(capacity=8)
    yield r
    r.close()
    r.unlink()


def write_n(ring, start, stop):
    for i in range(start, stop):
        ring.write(symbol_id=i % 3, price=100.0 + i, qty=0.5, exch_ts=i, recv_ts=1000 + i, flags=i & 1)


def test_wraparound_keeps_order_and_values(ring):
    rd = Reader(ring)
    got = []
    for start in range(0, 30, 3):  # 30 records through an 8-slot ring, read every 3
        write_n(ring, start, start + 3)
        recs, lost = rd.read()
        assert lost == 0
        got.extend(recs.tolist())
    recs = np.array(got, dtype=recs.dtype)
    assert recs["exch_ts"].tolist() == list(range(30))
    assert recs["price"].tolist() == [100.0 + i for i in range(30)]
    assert recs["symbol_id"].tolist() == [i % 3 for i in range(30)]
    assert recs["flags"].tolist() == [i & 1 for i in range(30)]
    assert rd.read()[0].size == 0


def test_slow_reader_is_told_it_was_lapped(ring):
    rd = Reader(ring)
    write_n(ring, 0, 20)  # 20 writes, 8 slots: the first 12 are gone
    recs, lost = rd.read()
    assert lost == 12
    assert recs["exch_ts"].tolist() == list(range(12, 20))
    assert rd.lost == 12


def test_reader_from_oldest_starts_at_what_is_still_in_the_ring(ring):
    write_n(ring, 0, 20)
    recs, lost = Reader(ring, from_oldest=True).read()
    assert (lost, recs["exch_ts"].tolist()) == (0, list(range(12, 20)))
    assert Reader(ring).read()[0].size == 0  # default: only new records


def test_writer_caught_mid_write_is_not_returned(ring):
    rd = Reader(ring)
    write_n(ring, 0, 3)
    # Writer died or stalled inside write() for sequence 3: slot marked busy (odd), payload half
    # written, but a reader somehow sees write_seq already past it (e.g. reordered stores).
    i = 3 & ring.mask
    ring.slots["seq"][i] = 2 * 3 + 1
    ring.slots["price"][i] = np.nan
    ring.hdr["write_seq"] = 4
    recs, lost = rd.read()
    assert (lost, recs["exch_ts"].tolist()) == (0, [0, 1, 2])
    assert rd.pos == 3  # stays at the busy slot and retries
    assert rd.read()[0].size == 0
    ring.slots["price"][i] = 103.0  # writer finishes and publishes
    ring.slots["seq"][i] = 2 * 3 + 2
    recs, _ = rd.read()
    assert recs["price"].tolist() == [103.0]


def test_torn_read_when_writer_laps_during_copy(ring):
    class LapDuringCopy(Reader):
        """Copies the payload, then lets the writer overwrite 5 slots before the reader re-checks seq."""

        lap = True

        def _copy(self, idx):
            out = super()._copy(idx)
            if self.lap:
                self.lap = False
                write_n(ring, 8, 13)
            return out

    rd = LapDuringCopy(ring)
    write_n(ring, 0, 8)
    recs, lost = rd.read()
    # Slots for sequences 0..4 changed under us: their copied payload is not trusted.
    assert lost == 5
    assert recs["exch_ts"].tolist() == [5, 6, 7]
    recs, lost = rd.read()
    assert (lost, recs["exch_ts"].tolist()) == (0, list(range(8, 13)))


def test_each_reader_keeps_its_own_position(ring):
    fast, slow = Reader(ring), Reader(ring)
    fast_got, slow_got = [], []
    for i in range(24):
        write_n(ring, i, i + 1)
        fast_got += fast.read()[0]["exch_ts"].tolist()
        if i % 6 == 5:
            slow_got += slow.read()[0]["exch_ts"].tolist()
    assert fast_got == slow_got == list(range(24))
    late = Reader(ring)
    write_n(ring, 24, 40)
    assert late.read()[1] == 8 and fast.read()[1] == 8  # both lapped by 16 writes into 8 slots


def _consume(name, n, out):
    ring = Ring.attach(name)
    rd = Reader(ring, from_oldest=True)
    total, seen = 0.0, 0
    while seen < n:
        recs, lost = rd.read()
        seen += len(recs) + lost
        total += float(recs["price"].sum())
    out.put((total, rd.lost))
    ring.close()


def test_two_consumer_processes_see_every_record():
    n = 5000
    ring = Ring.create(capacity=8192)
    try:
        out = mp.Queue()
        procs = [mp.Process(target=_consume, args=(ring.name, n, out)) for _ in range(2)]
        for p in procs:
            p.start()
        write_n(ring, 0, n)
        results = [out.get(timeout=60) for _ in procs]
        for p in procs:
            p.join(10)
        expected = sum(100.0 + i for i in range(n))
        assert results == [(expected, 0), (expected, 0)]
    finally:
        ring.close()
        ring.unlink()


def test_attach_rejects_other_schema_version(ring):
    ring.hdr["version"] = 99
    with pytest.raises(ValueError, match="version"):
        Ring.attach(ring.name)
    ring.hdr["version"] = 1


def test_cleanup_and_lifetime():
    ring = Ring.create(capacity=8)
    name = ring.name
    write_n(ring, 0, 3)
    other = Ring.attach(name)
    recs, _ = Reader(other, from_oldest=True).read()
    ring.close()  # must not raise BufferError: the ring drops its numpy views first
    ring.unlink()
    if sys.platform == "win32":
        # Windows: unlink() is a no-op; the mapping lives while any process holds a handle.
        Ring.attach(name).close()
    else:
        # POSIX: unlink removes the name at once; mapped processes keep their memory.
        with pytest.raises(FileNotFoundError):
            Ring.attach(name)
    other.close()
    with pytest.raises(FileNotFoundError):
        Ring.attach(name)
    assert recs["exch_ts"].tolist() == [0, 1, 2]  # records handed out are copies, still valid


@pytest.mark.skipif(sys.platform != "win32" or shutil.which("go") is None, reason="needs Windows and Go")
def test_go_producer_writes_the_same_layout():
    with Ring.create(capacity=1024) as ring:
        write_n(ring, 0, 5)  # Go resumes after records Python already wrote
        rd = Reader(ring)
        subprocess.run(["go", "run", ".", "-name", ring.name, "-n", "300"], cwd=GO_PRODUCER, check=True, timeout=180)
        recs, lost = rd.read()
        assert lost == 0
        assert recs["exch_ts"].tolist() == list(range(300))
        assert recs["price"].tolist() == [100.0 + i for i in range(300)]
        assert recs["symbol_id"].tolist() == [i % 3 for i in range(300)]
        assert int(ring.head[0]) == 305


def test_stream_url_one_and_many_symbols():
    base = "wss://fstream.binance.com/market/stream?streams="
    assert stream_url(["btcusdt"]) == base + "btcusdt@aggTrade"
    assert stream_url(["BTCUSDT", "ethusdt", "solusdt"]) == base + "btcusdt@aggTrade/ethusdt@aggTrade/solusdt@aggTrade"


def test_unwrap_accepts_both_payload_shapes():
    trade = {"e": "aggTrade", "s": "BTCUSDT", "p": "1.0"}
    assert unwrap({"stream": "btcusdt@aggTrade", "data": trade}) is trade  # /stream combined
    assert unwrap(trade) is trade  # /ws raw
    assert unwrap({"result": None, "id": 1}) is None
    assert unwrap({"stream": "x", "data": {"e": "markPriceUpdate"}}) is None
