"""Keeps one recorder process alive and hands over to a fresh one without a gap.

    python -m pradolab.supervisor --root E:\\tgdata -- --tradfi --quiet-bars
    python -m pradolab.supervisor --root E:\\tgdata --retire-pid 5420 -- --tradfi --quiet-bars

- crash / unexpected exit: restart with backoff
- `python -m pradolab.ctl reload`: start a second recorder next to the running one (each writes its own tagged WAL
  file), wait until it is healthy, then stop the old one gracefully. The overlap is de-duplicated when the hour
  is compacted or replayed. Use this after updating the code.
- `python -m pradolab.ctl stop`: stop the child gracefully, then exit.
- `--retire-pid`: take over from an already running recorder that has no control channel (older version):
  once the first child is healthy, that process is terminated.
Everything after `--` is passed to `python -m pradolab`, or to the Go listener given with `--feed-exe gofeed\\tgfeed.exe`
(same flags, same WAL and control files; `reload` hands over between the two without a gap).
"""
import argparse
import logging
import os
import signal
import subprocess
import sys
import time

from .control import Control, is_healthy, mtime, read_status, touch
from .ctl import alive

log = logging.getLogger("pradolab.supervisor")
TAGS = ("A", "B")


class Child:
    def __init__(self, proc: subprocess.Popen, tag: str):
        self.proc, self.tag = proc, tag

    @property
    def pid(self) -> int:
        return self.proc.pid

    def alive(self) -> bool:
        return self.proc.poll() is None


def start_child(root, exchange, extra, tag, feed_exe=None) -> Child:
    logs = os.path.join(root, "logs")
    os.makedirs(logs, exist_ok=True)
    logfile = open(os.path.join(logs, f"pradolab-{tag}-{time.strftime('%Y%m%dT%H%M%S')}.log"), "ab")
    exe = sys.executable
    if exe.lower().endswith("pythonw.exe"):  # children need a real stderr to log to; they are hidden by CREATE_NO_WINDOW anyway
        exe = exe[: -len("pythonw.exe")] + "python.exe"
    base = [feed_exe] if feed_exe else [exe, "-m", "pradolab"]
    cmd = [*base, "--record", root, "--exchange-id", exchange, "--writer-tag", tag, *extra]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=logfile, creationflags=flags)
    log.info("started recorder pid %d (tag %s)", proc.pid, tag)
    return Child(proc, tag)


def wait_healthy(root, child: Child, timeout_s: float = 240.0) -> bool:
    end = time.time() + timeout_s
    while time.time() < end:
        if not child.alive():
            log.error("recorder pid %d exited with code %s before becoming healthy", child.pid, child.proc.returncode)
            return False
        if is_healthy(read_status(root, child.pid)):
            return True
        time.sleep(2)
    log.error("recorder pid %d not healthy after %.0fs", child.pid, timeout_s)
    return False


def stop_child(root, child: Child, timeout_s: float = 90.0) -> None:
    """Graceful stop through the control directory; terminate only if it does not exit in time."""
    touch(os.path.join(root, "control", f"stop-{child.pid}"))
    try:
        child.proc.wait(timeout_s)
        log.info("recorder pid %d stopped gracefully (exit %s)", child.pid, child.proc.returncode)
    except subprocess.TimeoutExpired:
        log.error("recorder pid %d did not stop in %.0fs, terminating", child.pid, timeout_s)
        child.proc.terminate()


def other_tag(tag: str) -> str:
    return TAGS[1] if tag == TAGS[0] else TAGS[0]


def boot_time() -> float:
    """When Windows started (time.time() clock); 0 elsewhere."""
    if os.name != "nt":
        return 0.0
    import ctypes
    ticks = ctypes.windll.kernel32.GetTickCount64
    ticks.restype = ctypes.c_uint64
    return time.time() - ticks() / 1000


def running_supervisor(pidfile: str) -> int | None:
    """The pid in `pidfile` if that supervisor still runs. A file from before the last boot was left by a power cut:
    its pid may belong to any other program now, and trusting it would keep the recorder from starting."""
    try:
        pid = int(open(pidfile, encoding="ascii").read().strip())
    except (OSError, ValueError):
        return None
    return pid if pid != os.getpid() and mtime(pidfile) > boot_time() and alive(pid) else None


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser(prog="pradolab.supervisor")
    p.add_argument("--root", required=True)
    p.add_argument("--exchange-id", default="binance_futures")
    p.add_argument("--retire-pid", type=int, help="terminate this older recorder once the first child is healthy")
    p.add_argument("--poll", type=float, default=2.0)
    p.add_argument("--feed-exe", help="run this listener binary (e.g. gofeed\\tgfeed.exe) instead of python -m pradolab")
    args = p.parse_args(argv[: argv.index("--")] if "--" in argv else argv)

    root = args.root
    ctl = Control(root)  # also creates the control directory; its `started` is our start time
    os.makedirs(os.path.join(root, "logs"), exist_ok=True)
    handlers = [logging.FileHandler(os.path.join(root, "logs", "supervisor.log"), encoding="utf-8")]
    if sys.stderr is not None:  # None under pythonw.exe
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", handlers=handlers)

    pidfile = os.path.join(ctl.dir, "supervisor.pid")
    other = running_supervisor(pidfile)
    if other:
        log.error("another supervisor (pid %d) is already running for %s, exiting", other, root)
        return
    with open(pidfile, "w", encoding="ascii") as f:
        f.write(str(os.getpid()))
    try:
        supervise(args, root, extra, ctl)
    finally:
        try:
            os.remove(pidfile)
        except OSError:
            pass


def supervise(args, root, extra, ctl):
    log.info("supervisor pid %d, root %s, args %s", os.getpid(), root, extra)

    stop_file = os.path.join(ctl.dir, "supervisor-stop")
    reload_file = os.path.join(ctl.dir, "reload")
    handled_reload = max(mtime(reload_file), ctl.started)
    tag = TAGS[0]
    child = start_child(root, args.exchange_id, extra, tag, args.feed_exe)
    if args.retire_pid:
        if wait_healthy(root, child):
            log.info("new recorder is healthy, retiring old pid %d", args.retire_pid)
            try:
                os.kill(args.retire_pid, signal.SIGTERM)
            except OSError as e:
                log.warning("could not terminate pid %d: %r", args.retire_pid, e)
        else:
            log.error("new recorder is not healthy, leaving old pid %d running", args.retire_pid)
    backoff = 5.0

    while True:
        time.sleep(args.poll)
        if mtime(stop_file) > ctl.started:
            log.info("supervisor-stop requested")
            if child.alive():
                stop_child(root, child)
            break
        if not child.alive():
            log.error("recorder pid %d exited (code %s), restarting in %.0fs", child.pid, child.proc.returncode, backoff)
            time.sleep(backoff)
            backoff = min(backoff * 2, 120.0)
            tag = other_tag(child.tag)
            child = start_child(root, args.exchange_id, extra, tag, args.feed_exe)
            continue
        if mtime(reload_file) > handled_reload:
            handled_reload = mtime(reload_file)
            log.info("reload requested: starting a second recorder alongside pid %d", child.pid)
            new = start_child(root, args.exchange_id, extra, other_tag(child.tag), args.feed_exe)
            if wait_healthy(root, new):
                old, child = child, new
                backoff = 5.0
                stop_child(root, old)
                log.info("handover complete: pid %d (tag %s) is now the recorder", child.pid, child.tag)
            else:
                log.error("reload failed, keeping pid %d", child.pid)
                if new.alive():
                    new.proc.terminate()
    log.info("supervisor exiting")


if __name__ == "__main__":
    main()
