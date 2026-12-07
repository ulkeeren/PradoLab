"""Recorder thread: drains raw trade tuples into the WAL in batches, off the workers' hot path."""
import logging
import queue
import threading
import time

from .wal import WalWriter

log = logging.getLogger("pradolab.record")


class TradeRecorder(threading.Thread):
    def __init__(self, root, exchange: str, batch_rows: int = 5000, flush_s: float = 1.0, fsync: bool = True, tag: str = ""):
        super().__init__(name="recorder", daemon=True)
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.writer = WalWriter(root, exchange, fsync=fsync, tag=tag)
        self.batch_rows, self.flush_s = batch_rows, flush_s
        self.written = self.failed = 0

    def run(self):
        batch, last = [], time.monotonic()
        stop = False
        while not stop:
            try:
                item = self.q.get(timeout=self.flush_s)
                if item is None:
                    stop = True
                else:
                    batch.append(item)
            except queue.Empty:
                pass
            if batch and (stop or len(batch) >= self.batch_rows or time.monotonic() - last >= self.flush_s):
                try:
                    self.written += self.writer.write(batch)
                except Exception:
                    self.failed += len(batch)
                    log.exception("WAL write failed, %d rows lost", len(batch))
                batch, last = [], time.monotonic()
