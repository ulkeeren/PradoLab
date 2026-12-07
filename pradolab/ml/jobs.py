"""Background jobs for the UI: one at a time (training already uses half the cores; a second submit is refused), in a
daemon thread, with progress that the page polls. State lives in memory: a server restart forgets running jobs, but
finished runs are in MLflow and studies in Optuna's storage (a stopped study resumes under the same name)."""
import logging
import secrets
import threading
import time

log = logging.getLogger("pradolab.ml")


class Jobs:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._stops: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._one_at_a_time = threading.Lock()

    def submit(self, fn, **info) -> str:
        """Run fn(progress, stop) in the background: progress(message, fraction 0..1, info dict or None), stop = a
        threading.Event set by stop(). Returns the job id; ValueError while another job is queued or running."""
        jid = secrets.token_hex(4)
        job = {"id": jid, "state": "queued", "message": "starting", "progress": 0.0, "info": {},
               "result": None, "error": None, "submitted": time.time(), "seconds": 0.0, "stopping": False, **info}
        stop = threading.Event()
        with self._lock:
            if any(j["state"] in ("queued", "running") for j in self._jobs.values()):
                raise ValueError("a job is already running: wait for it or stop it")
            self._jobs[jid] = job
            self._stops[jid] = stop

        def progress(message, fraction, extra=None):
            with self._lock:
                job.update(message=message, progress=float(fraction), info={**job["info"], **(extra or {})})

        def work():
            with self._one_at_a_time:
                with self._lock:
                    job.update(started=time.time())
                    if stop.is_set():  # stopped before it started: do nothing
                        job.update(state="stopped", message="stopped before it started")
                        return
                    job.update(state="running", message="starting")
                try:
                    result = fn(progress, stop)
                    update = {"state": "done", "message": "done", "progress": 1.0, "result": result}
                except Exception as e:  # reported to the page; the traceback goes to the console
                    log.exception("job %s failed", jid)
                    update = {"state": "error", "message": "failed", "error": f"{type(e).__name__}: {e}"}
                with self._lock:
                    job.update(update, seconds=round(time.time() - job["started"], 1))

        threading.Thread(target=work, name=f"ml-job-{jid}", daemon=True).start()
        return jid

    def stop(self, jid: str) -> dict:
        """Ask a job to stop at its next checkpoint (a study: after the running trial)."""
        self.get(jid)
        self._stops[jid].set()
        with self._lock:
            self._jobs[jid]["stopping"] = True
        return self.get(jid)

    def get(self, jid: str) -> dict:
        with self._lock:
            if jid not in self._jobs:
                raise ValueError(f"no job {jid!r}")
            job = dict(self._jobs[jid])
        if job["state"] == "running":  # elapsed also during long steps that report no progress
            job["seconds"] = round(time.time() - job["started"], 1)
        return job

    def active(self) -> list[dict]:
        with self._lock:
            return [dict(j) for j in self._jobs.values() if j["state"] in ("queued", "running")]
