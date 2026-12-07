"""File-based control channel for a long-running recorder (works the same for hidden Windows processes).

<root>/control/
    stop              any file with an mtime newer than a process' start stops that process gracefully
    stop-<pid>        same, for one process only
    supervisor-stop   asks the supervisor to stop its children and exit
    reload            asks the supervisor for a zero-gap handover to a fresh child process
    status-<pid>.json heartbeat written by each recorder process every few seconds
"""
import json
import os
import time


def control_dir(root) -> str:
    d = os.path.join(root, "control")
    os.makedirs(d, exist_ok=True)
    return d


def touch(path: str) -> None:
    with open(path, "a"):
        pass
    os.utime(path, None)


def mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


class Control:
    def __init__(self, root, pid: int | None = None):
        self.dir = control_dir(root)
        self.pid = os.getpid() if pid is None else pid
        self.started = time.time()

    def stop_requested(self) -> bool:
        # small tolerance for coarse filesystem timestamps
        newer = lambda name: mtime(os.path.join(self.dir, name)) > self.started - 1.0
        return newer("stop") or newer(f"stop-{self.pid}")

    @property
    def status_path(self) -> str:
        return os.path.join(self.dir, f"status-{self.pid}.json")

    def write_status(self, status: dict) -> None:
        status = {**status, "pid": self.pid, "started": self.started, "updated": time.time()}
        tmp = self.status_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(status, f)
            f.flush()
            os.fsync(f.fileno())  # without it a power cut can leave the renamed file full of zero bytes
        os.replace(tmp, self.status_path)

    def clear_status(self) -> None:
        try:
            os.remove(self.status_path)
        except OSError:
            pass


def read_status(root, pid: int) -> dict | None:
    try:
        with open(os.path.join(root, "control", f"status-{pid}.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def is_healthy(status: dict | None, now: float | None = None, max_age_s: float = 20.0) -> bool:
    """Fresh heartbeat, every websocket connection up, and at least one trade recorded."""
    if not status:
        return False
    now = time.time() if now is None else now
    return (now - status["updated"] <= max_age_s and status.get("shards_total", 0) > 0
            and status.get("shards_connected") == status.get("shards_total") and status.get("recorded", 0) > 0)
