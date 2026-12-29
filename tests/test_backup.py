"""scripts/backup.py on a small copy of the data folder."""
import importlib.util
import os
import sqlite3

import pytest

spec = importlib.util.spec_from_file_location("backup", os.path.join(os.path.dirname(__file__), "..", "scripts", "backup.py"))
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)


@pytest.fixture
def world(tmp_path):
    root, to = tmp_path / "data", tmp_path / "copy"
    for f in backup.FOLDERS:
        (root / f / "in").mkdir(parents=True)
    (root / "book" / "in" / "a.parquet").write_bytes(b"book")
    (root / "desk" / "fills.jsonl").write_text("1\n2\n")
    (root / "desk" / "desk.lock").write_text("")
    (root / "wal").mkdir()
    (root / "wal" / "x").write_text("the recorder's")
    db = sqlite3.connect(root / "news" / "news.db")
    db.execute("pragma journal_mode=wal")
    db.execute("create table t (x)")
    db.execute("insert into t values (7)")
    db.commit()
    yield root, to
    db.close()


def later(path, text):
    t = os.path.getmtime(path) + 10
    path.write_text(text)
    os.utime(path, (t, t))


def test_copies_once_and_then_what_changed(world):
    root, to = world
    code, text = backup.run(root, to)
    assert code == 0 and text.startswith("3 files copied")
    assert (to / "book" / "in" / "a.parquet").read_bytes() == b"book"
    db = sqlite3.connect(to / "news" / "news.db")
    assert db.execute("select x from t").fetchall() == [(7,)]  # still in the writer's -wal
    db.close()
    assert [f.name for f in (to / "news").iterdir() if f.is_file()] == ["news.db"]
    assert not (to / "desk" / "desk.lock").exists() and not (to / "wal").exists()
    assert backup.run(root, to)[1].startswith("1 files copied")  # the database, every time
    later(root / "desk" / "fills.jsonl", "1\n2\n3\n")
    assert backup.check(root, to)[0] == 0
    assert backup.run(root, to)[1].startswith("2 files copied")
    assert (to / "desk" / "fills.jsonl").read_text() == "1\n2\n3\n"


def test_what_is_lost_at_the_source_stays_in_the_copy(world):
    root, to = world
    backup.run(root, to)
    os.remove(root / "book" / "in" / "a.parquet")
    later(root / "desk" / "fills.jsonl", "")
    assert backup.run(root, to)[0] == 0
    assert (to / "book" / "in" / "a.parquet").read_bytes() == b"book"
    old = [f for f in (to / "desk").iterdir() if f.name.endswith(".old")]
    assert (to / "desk" / "fills.jsonl").read_text() == "" and [f.read_text() for f in old] == ["1\n2\n"]


def test_says_what_is_wrong(world, monkeypatch):
    root, to = world
    backup.run(root, to)
    there = to / "book" / "in" / "a.parquet"
    t = os.path.getmtime(there)
    there.write_bytes(b"boot")
    os.utime(there, (t, t))
    assert backup.check(root, to)[0] == 1
    (root / "options" / "in").rmdir()
    (root / "options").rmdir()
    code, text = backup.run(root, to)
    assert code == 1 and "MISSING: options" in text
    monkeypatch.setattr(backup, "FLOOR", 1e18)
    later(root / "desk" / "fills.jsonl", "1\n2\n3\n")
    code, text = backup.run(root, to)
    assert code == 1 and "STOPPED" in text and (to / "desk" / "fills.jsonl").read_text() == "1\n2\n"
