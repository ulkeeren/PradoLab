import os

from pradolab.record.store import cleanup_wal, compact_closed, segment_path, segment_rows
from pradolab.record.wal import HOUR_MS, WalWriter, wal_files

EX = "testex"
T0 = 1_700_000_000_000 // HOUR_MS * HOUR_MS


def trade(agg, ts):
    return ("A", agg, 100.0, 1.0, agg, agg, ts, False)


def test_wal_is_deleted_only_after_keep_period_and_only_if_segment_matches(tmp_path):
    WalWriter(tmp_path, EX, fsync=False).write([trade(i, T0 + i) for i in range(1, 6)])
    now = T0 + HOUR_MS + 400_000
    assert compact_closed(tmp_path, EX, now_ms=now) == {T0: 5}
    assert segment_rows(segment_path(tmp_path, EX, T0)) == 5

    assert cleanup_wal(tmp_path, EX, keep_hours=48, now_ms=now) == []  # too recent
    assert wal_files(tmp_path, EX, T0)
    assert cleanup_wal(tmp_path, EX, keep_hours=48, now_ms=T0 + 50 * HOUR_MS) == [T0]
    assert wal_files(tmp_path, EX, T0) == []
    assert os.path.exists(segment_path(tmp_path, EX, T0))  # the segment is what remains


def test_stale_segment_keeps_its_wal(tmp_path):
    WalWriter(tmp_path, EX, fsync=False).write([trade(i, T0 + i) for i in range(1, 4)])
    compact_closed(tmp_path, EX, now_ms=T0 + 2 * HOUR_MS)
    WalWriter(tmp_path, EX, fsync=False, tag="late").write([trade(9, T0 + 9)])  # arrives after compaction
    assert cleanup_wal(tmp_path, EX, keep_hours=1, now_ms=T0 + 100 * HOUR_MS) == []
    assert wal_files(tmp_path, EX, T0)


def test_hours_without_a_segment_are_never_cleaned(tmp_path):
    WalWriter(tmp_path, EX, fsync=False).write([trade(1, T0 + 1)])
    assert cleanup_wal(tmp_path, EX, keep_hours=0, now_ms=T0 + 100 * HOUR_MS) == []
    assert wal_files(tmp_path, EX, T0)
