"""Copies what cannot be downloaded again to another disk, once a day (TG-110). Standard library only: the task runs a copy of this file.

    python scripts/backup.py E:\\tgdata C:\\Users\\me\\tgdata-yedek             copies what is new or changed; a line a run in backup.log there
    python scripts/backup.py E:\\tgdata C:\\Users\\me\\tgdata-yedek --check     reads both sides again and compares them, byte by byte

Trades, bars and funding are not in it: Binance's archive has them, or they can be computed again. Nothing is ever deleted from the copy.
A log or database that has become smaller than its copy is suspicious: the old copy stays beside the new one with the date in its name.
It stops, and says so, before the other disk has less than FLOOR left. Same computer: it helps against a broken disk, not against theft or fire.
"""
import argparse
import os
import shutil
import sqlite3
import sys
import time

FOLDERS = ("book", "options", "news", "desk", "paper", "tradfi", "blends", "meta", "outside")
SKIP = (".lock", ".tmp", "-shm", "-wal", "-journal")
GROWS = (".jsonl", ".db", ".parquet")
FLOOR = 20e9  # bytes


def files(root, to):
    """(source, copy) of every file of FOLDERS."""
    for folder in FOLDERS:
        for where, _, names in os.walk(os.path.join(root, folder)):
            for name in names:
                if not name.endswith(SKIP):
                    path = os.path.join(where, name)
                    yield path, os.path.join(to, os.path.relpath(path, root))


def same_time(a: float, b: float) -> bool:
    return abs(a - b) < 2


def copy(path: str, there: str) -> int:
    """Bytes copied, 0 if the copy is up to date. The source is open only while it is read: a program that wants to replace it must wait."""
    now, old = os.stat(path), os.stat(there) if os.path.exists(there) else None
    database = path.endswith(".db")
    if old and not database and old.st_size == now.st_size and same_time(old.st_mtime, now.st_mtime):
        return 0
    if shutil.disk_usage(os.path.splitdrive(os.path.abspath(there))[0] + os.sep).free - now.st_size < FLOOR:
        raise MemoryError("too little room")
    os.makedirs(os.path.dirname(there), exist_ok=True)
    part = there + ".part"
    if os.path.exists(part):
        os.remove(part)
    if database:  # a consistent picture of it, also while others write
        source, out = sqlite3.connect(f"file:{path.replace(os.sep, '/')}?mode=ro", uri=True), sqlite3.connect(part)
        try:
            source.backup(out)
            out.execute("pragma journal_mode=delete")  # one file, without a -wal beside it
            if out.execute("pragma quick_check").fetchone()[0] != "ok":
                raise OSError("the copied database is damaged")
        finally:
            source.close()
            out.close()
    else:
        with open(path, "rb") as f:
            data = f.read()
        with open(part, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    size = os.path.getsize(part)
    os.utime(part, (now.st_atime, now.st_mtime))  # the time before the read: what came during it is copied the next time
    if old and size < old.st_size and path.endswith(GROWS):
        os.replace(there, f"{there}.{time.strftime('%Y-%m-%d-%H%M%S')}.old")
    os.replace(part, there)
    return size


def run(root, to) -> tuple[int, str]:
    """(exit code, what happened)."""
    missing = [f for f in FOLDERS if not os.path.isdir(os.path.join(root, f))]
    copied = size = kept = 0
    failed, full = [], False
    for path, there in files(root, to):
        try:
            n = copy(path, there)
            copied, size, kept = copied + (n > 0), size + n, kept + (n == 0)
        except FileNotFoundError:  # gone since it was listed
            continue
        except MemoryError:
            full = True
            break
        except (OSError, sqlite3.Error) as e:
            failed.append(f"{path}: {e}")
    text = f"{copied} files copied ({size / 1e6:.0f} MB), {kept} unchanged"
    text += f", FOLDERS MISSING: {', '.join(missing)}" if missing else ""
    text += f", {len(failed)} FAILED, the first: {failed[0]}" if failed else ""
    text += f", STOPPED: less than {FLOOR / 1e9:.0f} GB would be left" if full else ""
    return int(bool(missing or failed or full)), text


def check(root, to) -> tuple[int, str]:
    equal, changed, wrong = 0, 0, []
    for path, there in files(root, to):
        if not os.path.exists(there):
            changed += 1
            continue
        if path.endswith(".db") or not same_time(os.path.getmtime(path), os.path.getmtime(there)):
            changed += 1
            continue
        with open(path, "rb") as a, open(there, "rb") as b:
            one, other = a.read(), b.read()
        if one == other:
            equal += 1
        else:
            wrong.append(there)
    return int(bool(wrong)), f"checked: {equal} equal, {len(wrong)} DIFFERENT {wrong[:3]}, {changed} new, changed since or a database"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("root")
    a.add_argument("to")
    a.add_argument("--check", action="store_true")
    a = a.parse_args()
    os.makedirs(a.to, exist_ok=True)
    start = time.time()
    code, text = (check if a.check else run)(a.root, a.to)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {'ok' if code == 0 else 'PROBLEM'}: {text}, {time.time() - start:.0f} s"
    with open(os.path.join(a.to, "backup.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")
    if sys.stdout:  # none under pythonw
        print(line)
    sys.exit(code)


if __name__ == "__main__":
    main()
