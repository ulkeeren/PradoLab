"""Worker threads: each owns a fixed set of symbols and builds their bars."""
import logging
import queue
import threading

from .bars import BUILDERS, DEFAULT_KINDS
from .symbols import Thresholds

log = logging.getLogger("pradolab.worker")


class Worker(threading.Thread):
    def __init__(self, idx: int, thresholds: dict[str, Thresholds], out: queue.SimpleQueue, kinds=DEFAULT_KINDS, tap=None):
        super().__init__(name=f"worker-{idx}", daemon=True)
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.out = out
        self.thresholds = thresholds
        self.kinds = kinds
        self.tap = tap  # optional queue-like receiving every raw trade (the recorder)
        self._builders: dict[str, list] = {}
        self._last_agg_id: dict[str, int] = {}
        self.trades = self.bars = self.gaps = 0

    def _builders_for(self, symbol: str) -> list:
        b = self._builders.get(symbol)
        if b is None:
            th = self.thresholds[symbol]
            b = self._builders[symbol] = [BUILDERS[k](symbol, th.for_kind(k)) for k in self.kinds]
        return b

    def run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            try:
                self._process(item)
            except Exception:
                log.exception("worker %s failed on %r", self.name, item)

    def _process(self, item):
        if self.tap is not None:
            self.tap.put(item)
        symbol, agg_id, price, qty, first_id, last_id, ts, is_sell = item
        builders = self._builders_for(symbol)

        # aggTrade ids are sequential per symbol: a hole means we lost trades
        # (reconnect, drop) and any bar spanning it would be wrong -> discard it.
        prev = self._last_agg_id.get(symbol)
        if prev is not None and agg_id != prev + 1:
            self.gaps += 1
            log.warning("%s: agg id gap %d -> %d, dropping partial bars", symbol, prev, agg_id)
            for b in builders:
                b.reset()
        self._last_agg_id[symbol] = agg_id

        self.trades += 1
        n_trades = last_id - first_id + 1
        for b in builders:
            for bar in b.update(ts, price, qty, n_trades, is_sell):
                self.bars += 1
                self.out.put(bar)
