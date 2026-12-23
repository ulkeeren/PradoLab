"""Bar sinks. A SinkThread drains the bar queue in batches so slow I/O never blocks workers."""
import logging
import os
import queue
import threading
import time

from .bars import Bar

log = logging.getLogger("pradolab.sink")


class PrintSink:
    def write(self, bars: list[Bar]):
        for b in bars:
            log.info(
                "%-12s %-6s O=%g H=%g L=%g C=%g trades=%d vol=%g delta=%g",
                b.symbol, b.kind, b.open, b.high, b.low, b.close, b.n_trades,
                b.buy_qty + b.sell_qty, b.buy_qty - b.sell_qty,
            )

    def close(self):
        pass


DDL = """
CREATE TABLE IF NOT EXISTS bars (
    symbol    text             NOT NULL,
    kind      text             NOT NULL,
    threshold double precision NOT NULL,
    t_open    timestamptz      NOT NULL,
    t_close   timestamptz      NOT NULL,
    open double precision, high double precision, low double precision, close double precision,
    n_agg     bigint,
    n_trades  bigint,
    buy_qty   double precision, sell_qty double precision,
    buy_usd   double precision, sell_usd double precision,
    PRIMARY KEY (symbol, kind, t_close, t_open)
)
"""
INSERT = """
INSERT INTO bars VALUES %s ON CONFLICT DO NOTHING
"""
TEMPLATE = "(%s,%s,%s,to_timestamp(%s/1000.0),to_timestamp(%s/1000.0),%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"


class TimescaleSink:
    """Config from env: DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME."""

    def __init__(self):
        self._conn = None

    def _connect(self):
        import psycopg2

        conn = psycopg2.connect(
            host=os.environ.get("DB_HOST", "localhost"),
            port=int(os.environ.get("DB_PORT", 5432)),
            user=os.environ.get("DB_USER", "postgres"),
            password=os.environ["DB_PASSWORD"],
            dbname=os.environ.get("DB_NAME", "CryptoData"),
        )
        with conn, conn.cursor() as cur:
            cur.execute(DDL)
        try:
            with conn, conn.cursor() as cur:
                cur.execute("SELECT create_hypertable('bars', 't_close', if_not_exists => TRUE)")
        except Exception as e:  # plain postgres without the timescaledb extension
            log.warning("create_hypertable failed (%s); using a regular table", e)
        self._conn = conn

    def write(self, bars: list[Bar]):
        from psycopg2.extras import execute_values

        try:
            if self._conn is None:
                self._connect()
            with self._conn, self._conn.cursor() as cur:
                execute_values(cur, INSERT, [b.row() for b in bars], template=TEMPLATE)
        except Exception:
            if self._conn is not None:
                self._conn.close()
            self._conn = None  # reconnect on next attempt
            raise

    def close(self):
        if self._conn is not None:
            self._conn.close()


class SinkThread(threading.Thread):
    def __init__(self, sink, batch_size: int = 500, flush_s: float = 1.0):
        super().__init__(name="sink", daemon=True)
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.sink = sink
        self.batch_size = batch_size
        self.flush_s = flush_s
        self.written = self.dropped = 0

    def run(self):
        batch: list[Bar] = []
        last_flush = time.monotonic()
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
            if batch and (stop or len(batch) >= self.batch_size or time.monotonic() - last_flush >= self.flush_s):
                self._flush(batch, retries=1 if stop else 5)
                batch = []
                last_flush = time.monotonic()
        self.sink.close()

    def _flush(self, batch, retries):
        for attempt in range(retries):
            try:
                self.sink.write(batch)
                self.written += len(batch)
                return
            except Exception as e:
                log.error("sink write failed (%d/%d): %r", attempt + 1, retries, e)
                time.sleep(min(2**attempt, 10))
        self.dropped += len(batch)
        log.error("dropped %d bars", len(batch))
