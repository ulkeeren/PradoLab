"""The order book recorder's launcher (pradolab/record/book.py). The recorder itself is Go: gofeed/book_test.go."""
import subprocess
import sys
import time
from pathlib import Path

from pradolab.record import book

ROOT = Path(__file__).resolve().parents[1]
RECORDER = """import sys, pathlib
out = pathlib.Path(sys.argv[2])
(out / "started").write_text(" ".join(sys.argv[1:]))
sys.stdin.buffer.read()  # until the launcher is gone
(out / "ended").write_text("")
"""
LAUNCH = """import sys
from pradolab.record import book
real, script = book.subprocess.Popen, sys.argv[2]
book.subprocess.Popen = lambda args, **kw: real([sys.executable, script, *args[1:]], **kw)
sys.argv = ["book", sys.argv[1]]
sys.exit(book.main())
"""


def wait_for(path, s=20):
    end = time.time() + s
    while not path.exists() and time.time() < end:
        time.sleep(0.05)
    return path.exists()


def test_the_recorder_ends_when_its_launcher_is_killed(tmp_path):
    (tmp_path / "recorder.py").write_text(RECORDER)
    p = subprocess.Popen([sys.executable, "-c", LAUNCH, str(tmp_path), str(tmp_path / "recorder.py")], cwd=ROOT)
    try:
        assert wait_for(tmp_path / "started") and not (tmp_path / "ended").exists()
    finally:
        p.kill()
    assert wait_for(tmp_path / "ended")
    assert (tmp_path / "started").read_text() == f"book {tmp_path} --with-parent"


def test_the_program_is_looked_for_where_it_is_built():
    assert book.EXE == ROOT / "gofeed" / "tgbook.exe"
