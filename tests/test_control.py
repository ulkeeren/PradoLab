import os
import time

from pradolab.control import Control, is_healthy, read_status, touch
from pradolab.feed import FeedShard, FeedStats
from pradolab.record.store import compact_closed
from pradolab.record.wal import HOUR_MS, WalWriter, wal_files, wal_path
from pradolab.refresh import plan_refresh
from pradolab.replay.source import trade_stream

EX = "testex"
T0 = 1_700_000_000_000 // HOUR_MS * HOUR_MS


def trade(sym, agg, ts):
    return (sym, agg, 100.0, 1.0, agg * 10, agg * 10, ts, False)


def test_plan_refresh_adds_immediately_and_removes_only_after_two_misses():
    tracked = {"A", "B", "C"}
    added, removed, absent = plan_refresh(tracked, {"A", "B", "C", "D"}, {})
    assert (added, removed, absent) == (["D"], [], {})
    added, removed, absent = plan_refresh(tracked, {"A", "B"}, {})  # C missing once
    assert (added, removed, absent) == ([], [], {"C": 1})
    added, removed, absent = plan_refresh(tracked, {"A", "B", "C"}, absent)  # C is back: counter resets
    assert (added, removed, absent) == ([], [], {})
    _, _, absent = plan_refresh(tracked, {"A", "B"}, {})
    added, removed, absent = plan_refresh(tracked, {"A", "B"}, absent)  # missing twice in a row
    assert removed == ["C"] and absent == {}


def test_ctl_status_skips_a_status_file_zeroed_by_a_power_cut(tmp_path, monkeypatch, capsys):
    from pradolab import ctl

    Control(tmp_path).write_status({"tag": "A", "symbols": 1, "shards_connected": 1, "shards_total": 1,
                                    "recorded": 5, "reconnects": 0, "gaps": 0})
    (tmp_path / "control" / "status-999999.json").write_bytes(b"\0" * 200)
    monkeypatch.setattr("sys.argv", ["pradolab.ctl", "status", "--root", str(tmp_path)])
    ctl.main()
    out = capsys.readouterr().out
    assert "status-999999.json: unreadable" in out and f"pid {os.getpid()} tag=A running" in out


def test_stop_requests_only_affect_processes_started_before_them(tmp_path):
    older = Control(tmp_path, pid=111)
    assert not older.stop_requested()
    time.sleep(0.05)
    touch(os.path.join(older.dir, "stop-111"))
    assert older.stop_requested()
    assert not Control(tmp_path, pid=222).stop_requested()  # stop-111 is not for pid 222
    touch(os.path.join(older.dir, "stop"))
    assert older.stop_requested()
    os.utime(os.path.join(older.dir, "stop"), (time.time() - 3600, time.time() - 3600))
    assert not Control(tmp_path, pid=333).stop_requested()  # an old stop file must not stop a fresh process


def test_status_roundtrip_and_health(tmp_path):
    c = Control(tmp_path, pid=42)
    c.write_status({"tag": "A", "shards_total": 4, "shards_connected": 4, "recorded": 10})
    st = read_status(tmp_path, 42)
    assert st["pid"] == 42 and is_healthy(st)
    assert not is_healthy({**st, "shards_connected": 3})
    assert not is_healthy({**st, "recorded": 0})
    assert not is_healthy(st, now=st["updated"] + 60)  # stale heartbeat
    assert not is_healthy(None)
    c.clear_status()
    assert read_status(tmp_path, 42) is None


def test_feed_shard_drop_symbols_changes_next_connect_url():
    sh = FeedShard(0, ["BTCUSDT", "ETHUSDT", "XRPUSDT"], {}, FeedStats())
    assert "ethusdt@aggTrade" in sh.url
    sh.drop_symbols(["ETHUSDT"])
    assert sh.symbols == ["BTCUSDT", "XRPUSDT"] and "ethusdt" not in sh.url


def test_two_overlapping_recorders_merge_and_dedupe(tmp_path):
    rows_a = [trade("A", i, T0 + i) for i in range(1, 6)]
    rows_b = [trade("A", i, T0 + i) for i in range(4, 9)]  # B started while A was still running: 4,5 overlap
    WalWriter(tmp_path, EX, fsync=False).write(rows_a)  # an untagged (older) recorder
    WalWriter(tmp_path, EX, fsync=False, tag="A").write(rows_a[2:])
    WalWriter(tmp_path, EX, fsync=False, tag="B").write(rows_b)
    assert len(wal_files(tmp_path, EX, T0)) == 3 and wal_path(tmp_path, EX, T0, "B") in wal_files(tmp_path, EX, T0)
    # uncompacted: replay reads all files, de-duplicated and ordered
    assert [r[1] for r in trade_stream(tmp_path, EX, start_ms=T0, end_ms=T0 + HOUR_MS)] == list(range(1, 9))
    # compaction waits for the grace period, then merges everything into one segment
    assert compact_closed(tmp_path, EX, now_ms=T0 + HOUR_MS + 60_000) == {}
    assert compact_closed(tmp_path, EX, now_ms=T0 + HOUR_MS + 400_000) == {T0: 8}
    assert [r[1] for r in trade_stream(tmp_path, EX, start_ms=T0, end_ms=T0 + HOUR_MS)] == list(range(1, 9))


def test_a_pid_file_left_by_a_power_cut_does_not_block_the_supervisor(tmp_path, monkeypatch):
    from pradolab import supervisor

    pidfile = tmp_path / "supervisor.pid"
    pidfile.write_text(str(os.getppid()))  # a live process
    monkeypatch.setattr(supervisor, "boot_time", lambda: time.time() - 60)
    assert supervisor.running_supervisor(str(pidfile)) == os.getppid()
    os.utime(pidfile, (time.time() - 3600,) * 2)  # written before the boot: the pid is someone else's now
    assert supervisor.running_supervisor(str(pidfile)) is None
    assert supervisor.running_supervisor(str(tmp_path / "missing")) is None
