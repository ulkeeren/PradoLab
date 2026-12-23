import os
import queue

import pytest

from stress.pipeline_load import gen
from pradolab.record.store import compact_closed, compact_hour, segment_path
from pradolab.record.wal import HOUR_MS, ReadStats, WalWriter, hour_start, read_wal, wal_path
from pradolab.replay.__main__ import run_replay
from pradolab.replay.engine import Pacer, replay
from pradolab.replay.source import SourceStats, trade_stream
from pradolab.workers import Worker

EX = "testex"
T0 = 1_700_000_000_000 // HOUR_MS * HOUR_MS  # an hour boundary


def trade(sym, agg, ts, price=100.0, qty=1.0, n=1, sell=False):
    return (sym, agg, price, qty, agg * 10, agg * 10 + n - 1, ts, sell)


def test_wal_roundtrip_and_hour_split(tmp_path):
    rows = [trade("BTCUSDT", i, T0 + i * 1000) for i in range(5)] + [trade("BTCUSDT", 5, T0 + HOUR_MS + 1)]
    WalWriter(tmp_path, EX, fsync=False).write(rows)
    assert os.path.exists(wal_path(tmp_path, EX, T0)) and os.path.exists(wal_path(tmp_path, EX, T0 + HOUR_MS))
    assert list(read_wal(wal_path(tmp_path, EX, T0))) == rows[:5]
    assert list(read_wal(wal_path(tmp_path, EX, T0 + HOUR_MS))) == rows[5:]


def test_wal_survives_torn_tail_and_corrupt_frame(tmp_path):
    w = WalWriter(tmp_path, EX, fsync=False)
    w.write([trade("A", 1, T0 + 1)])
    w.write([trade("A", 2, T0 + 2)])
    w.write([trade("A", 3, T0 + 3)])
    path = wal_path(tmp_path, EX, T0)
    data = bytearray(open(path, "rb").read())
    first_end = len(b"TGWAL1\n") + 12 + int.from_bytes(data[7:11], "little")
    data[first_end + 12 + 2] ^= 0xFF  # flip a byte inside the 2nd frame's body -> CRC mismatch
    open(path, "wb").write(bytes(data[:-3]))  # and tear the tail of the 3rd frame
    stats = ReadStats()
    rows = list(read_wal(path, stats))
    assert [r[1] for r in rows] == [1]
    assert stats.corrupt_frames == 1 and stats.truncated_tails == 1


def _torn(path, cut=5):
    data = open(path, "rb").read()
    open(path, "wb").write(data[:-cut])  # power cut mid-frame


def test_writer_cuts_torn_tail_before_appending(tmp_path):
    WalWriter(tmp_path, EX, fsync=False).write([trade("A", 1, T0 + 1)])
    WalWriter(tmp_path, EX, fsync=False).write([trade("A", 2, T0 + 2)])
    path = wal_path(tmp_path, EX, T0)
    _torn(path)
    w = WalWriter(tmp_path, EX, fsync=False)  # restart in the same hour, same tag
    w.write([trade("A", 3, T0 + 3)])
    w.write([trade("A", 4, T0 + 4)])
    stats = ReadStats()
    assert [r[1] for r in read_wal(path, stats)] == [1, 3, 4]
    assert stats.corrupt_frames == 0 and stats.truncated_tails == 0


def test_writer_checks_each_file_once(tmp_path):
    w = WalWriter(tmp_path, EX, fsync=False)
    w.write([trade("A", 1, T0 + 1)])
    path = wal_path(tmp_path, EX, T0)
    open(path, "ab").write(b"junk")  # appears after the first check: this process does not re-read the file
    w.write([trade("A", 2, T0 + 2)])
    assert open(path, "rb").read().count(b"junk") == 1


def test_writer_repairs_a_torn_magic(tmp_path):
    path = wal_path(tmp_path, EX, T0)
    os.makedirs(os.path.dirname(path))
    open(path, "wb").write(b"TGW")
    stats = ReadStats()
    assert list(read_wal(path, stats)) == [] and stats.truncated_tails == 1
    WalWriter(tmp_path, EX, fsync=False).write([trade("A", 1, T0 + 1)])
    assert [r[1] for r in read_wal(path)] == [1]


def _two_frames(tmp_path):
    w = WalWriter(tmp_path, EX, fsync=False)
    w.write([trade("A", 1, T0 + 1)])
    w.write([trade("A", 2, T0 + 2)])
    return wal_path(tmp_path, EX, T0)


@pytest.mark.parametrize("tail", ["zeros", "zero_body"])
def test_zero_filled_tail_is_one_torn_tail_and_gets_cut(tmp_path, tail):
    """NTFS can leave a power-cut tail full of zeros instead of cutting it short."""
    path = _two_frames(tmp_path)
    good = os.path.getsize(path)
    if tail == "zeros":
        open(path, "ab").write(b"\0" * 4096)
    else:  # frame 2's header made it to disk, its body is zeros
        data = open(path, "rb").read()
        good = len(b"TGWAL1\n") + 12 + int.from_bytes(data[7:11], "little")  # end of frame 1
        open(path, "wb").write(data[:good + 12] + b"\0" * (len(data) - good - 12))
    stats = ReadStats()
    assert [r[1] for r in read_wal(path, stats)] == ([1, 2] if tail == "zeros" else [1])
    assert stats.corrupt_frames + stats.truncated_tails == 1
    WalWriter(tmp_path, EX, fsync=False).write([trade("A", 3, T0 + 3)])
    stats = ReadStats()
    assert [r[1] for r in read_wal(path, stats)] == ([1, 2, 3] if tail == "zeros" else [1, 3])
    assert stats.corrupt_frames == stats.truncated_tails == 0


@pytest.mark.parametrize("junk", [b"\0" * 300, b"TGW" + b"\0" * 50, b"TGWAL1\n" + b"\0" * 12],
                         ids=["zeros", "torn_magic_zeros", "magic_zeros"])
def test_zeroed_first_write_starts_the_file_over(tmp_path, junk):
    path = wal_path(tmp_path, EX, T0)
    os.makedirs(os.path.dirname(path))
    open(path, "wb").write(junk)
    assert list(read_wal(path)) == []
    WalWriter(tmp_path, EX, fsync=False).write([trade("A", 1, T0 + 1)])
    assert [r[1] for r in read_wal(path)] == [1]


def test_unreadable_header_is_moved_aside_and_writes_go_on(tmp_path):
    path = wal_path(tmp_path, EX, T0)
    os.makedirs(os.path.dirname(path))
    open(path, "wb").write(b"garbage that is not a WAL")
    WalWriter(tmp_path, EX, fsync=False).write([trade("A", 1, T0 + 1)])
    assert [r[1] for r in read_wal(path)] == [1]
    aside = [f for f in os.listdir(os.path.dirname(path)) if ".corrupt-" in f]
    assert len(aside) == 1 and open(os.path.join(os.path.dirname(path), aside[0]), "rb").read() == b"garbage that is not a WAL"


def test_reader_resyncs_after_a_torn_frame_in_the_middle(tmp_path):
    """Files written before TG-22: a restart appended good frames behind a partial one."""
    WalWriter(tmp_path / "x", EX, fsync=False).write([trade("A", 3, T0 + 3), trade("A", 4, T0 + 4)])
    later = open(wal_path(tmp_path / "x", EX, T0), "rb").read()[len(b"TGWAL1\n"):]
    w = WalWriter(tmp_path, EX, fsync=False)
    w.write([trade("A", 1, T0 + 1)])
    w.write([trade("A", 2, T0 + 2)])
    path = wal_path(tmp_path, EX, T0)
    _torn(path)
    open(path, "ab").write(later)  # the old writer appended without a check
    stats = ReadStats()
    assert [r[1] for r in read_wal(path, stats)] == [1, 3, 4]
    assert stats.corrupt_frames == 1 and stats.truncated_tails == 0
    WalWriter(tmp_path, EX, fsync=False).write([trade("A", 5, T0 + 5)])  # good frames behind the bad one are kept
    assert [r[1] for r in read_wal(path)] == [1, 3, 4, 5]


def test_compact_to_parquet_dedupes_and_matches_wal(tmp_path):
    rows = [trade("B", 2, T0 + 20), trade("A", 1, T0 + 10), trade("A", 1, T0 + 10), trade("B", 3, T0 + 30, price=0.1 + 0.2)]
    WalWriter(tmp_path, EX, fsync=False).write(rows)
    assert compact_hour(tmp_path, EX, T0) == 3
    out = list(trade_stream(tmp_path, EX, start_ms=T0, end_ms=T0 + HOUR_MS))
    assert out == [rows[1], rows[0], rows[3]]  # replay order (ts, agg_id, symbol), floats bit-exact


def test_replay_order_is_deterministic_across_symbols(tmp_path):
    rows = [trade("B", 1, T0 + 5), trade("A", 1, T0 + 5), trade("A", 2, T0 + 5), trade("C", 9, T0 + 1)]
    WalWriter(tmp_path, EX, fsync=False).write(rows)
    compact_hour(tmp_path, EX, T0)
    got = [(r[0], r[1]) for r in trade_stream(tmp_path, EX, start_ms=T0, end_ms=T0 + HOUR_MS)]
    assert got == [("C", 9), ("A", 1), ("B", 1), ("A", 2)]
    only = [r[0] for r in trade_stream(tmp_path, EX, symbols=["b"], start_ms=T0, end_ms=T0 + HOUR_MS)]
    assert only == ["B"]
    window = [r[1] for r in trade_stream(tmp_path, EX, start_ms=T0 + 2, end_ms=T0 + 5)]
    assert window == []  # [start, end) is half open: ts == 5 is excluded


def test_uncompacted_wal_hour_is_replayed_and_missing_hour_skipped(tmp_path):
    WalWriter(tmp_path, EX, fsync=False).write([trade("A", 1, T0 + 1), trade("A", 2, T0 + 2 * HOUR_MS + 1)])
    stats = SourceStats()
    got = list(trade_stream(tmp_path, EX, start_ms=T0, end_ms=T0 + 3 * HOUR_MS, stats=stats))
    assert [r[1] for r in got] == [1, 2]
    assert stats.wal_hours == 2 and stats.missing_hours == [T0 + HOUR_MS]
    assert [r[1] for r in trade_stream(tmp_path, EX, start_ms=T0)] == [1, 2]  # open-ended end


def test_compact_closed_skips_current_hour_and_existing_segments(tmp_path):
    WalWriter(tmp_path, EX, fsync=False).write([trade("A", 1, T0 + 1), trade("A", 2, T0 + HOUR_MS + 1)])
    done = compact_closed(tmp_path, EX, now_ms=T0 + HOUR_MS + 5, grace_ms=0)  # second hour is still open
    assert list(done) == [T0] and os.path.exists(segment_path(tmp_path, EX, T0))
    assert compact_closed(tmp_path, EX, now_ms=T0 + 5 * HOUR_MS, grace_ms=0) == {T0 + HOUR_MS: 1}  # first already has a segment
    assert os.path.exists(wal_path(tmp_path, EX, T0))  # WAL never deleted unless asked


def test_pacer_modes():
    sleeps, now = [], [0.0]
    p = Pacer(2.0, clock=lambda: now[0], sleep=lambda d: (sleeps.append(d), now.__setitem__(0, now[0] + d)))
    for ts in (1000, 2000, 5000):  # trade-time gaps of 1 s and 3 s at 2x -> 0.5 s and 1.5 s
        p.wait(ts)
    assert sleeps == pytest.approx([0.5, 1.5])
    fast = Pacer(0.0, clock=lambda: 0 / 0, sleep=lambda d: pytest.fail("must not sleep"))
    for ts in (1, 10**9):
        fast.wait(ts)


def test_replay_pushes_in_order_and_counts_unrouted():
    q = queue.SimpleQueue()
    st = replay(iter([trade("A", 1, 1), trade("X", 1, 2), trade("A", 2, 3)]), {"A": q})
    assert (st.pushed, st.dropped_unrouted, st.first_ts, st.last_ts) == (2, 1, 1, 3)
    assert [q.get()[1], q.get()[1]] == [1, 2]


def test_record_then_replay_reproduces_live_bars_exactly(tmp_path):
    thresholds, trades = gen(12, 6000, seed=7)
    kinds = ("tick", "volume", "dollar", "tick_run", "volume_run", "dollar_run", "tick_imbalance",
             "volume_imbalance", "dollar_imbalance")

    live_out, tap = queue.SimpleQueue(), queue.SimpleQueue()
    live = Worker(0, thresholds, live_out, kinds, tap)  # never started, driven inline like pipeline_load
    for t in trades:
        live._process(t)
    recorded = []
    while not tap.empty():
        recorded.append(tap.get())
    assert recorded == trades

    WalWriter(tmp_path, EX, fsync=False).write(recorded)
    assert sum(compact_closed(tmp_path, EX, now_ms=10**15).values()) == len(trades)

    bars, rstats, sstats, workers = run_replay(tmp_path, EX, None, None, None, thresholds, kinds, speed=0, n_workers=3)
    live_bars = []
    while not live_out.empty():
        live_bars.append(live_out.get())
    assert rstats.pushed == len(trades) and sum(w.gaps for w in workers) == 0
    assert len(live_bars) > 100

    def by_key(bs):
        d = {}
        for b in bs:
            d.setdefault((b.symbol, b.kind), []).append(b)
        return d

    assert by_key(bars) == by_key(live_bars)  # per symbol and kind, bar for bar identical


def test_replay_gap_triggers_partial_bar_drop(tmp_path):
    thresholds, trades = gen(1, 400, seed=3)
    kinds = ("volume",)
    sym = next(iter(thresholds))
    dropped = trades[:150] + trades[151:]  # remove one aggTrade -> agg id hole
    WalWriter(tmp_path, EX, fsync=False).write(dropped)
    _, _, _, workers = run_replay(tmp_path, EX, None, None, None, thresholds, kinds, 0, 1)
    assert workers[0].gaps == 1 and sym in thresholds
