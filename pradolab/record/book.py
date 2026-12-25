"""python -m pradolab.record.book --root E:\\tgdata [--log-file E:\\tgdata\\logs\\book.log]

Records the best 20 bids and asks of 20 perps, twice a second, day and night (TG-75). A program of its own, on a
connection of its own: the trade recorder does not know about it.

Layout: ROOT/book/exchange=binance_futures/date=YYYY-MM-DD/hour=HH/part-<first ts>.parquet, a file every five minutes, so a
power cut costs five minutes at most. One row per level, sorted by symbol, time, side and level:
    symbol, ts (the exchange's time of the snapshot, UTC ms), bid (True: a bid), level (0 = best), price, qty
Read a day with `pyarrow.parquet.read_table(".../date=2026-12-26", filters=[("symbol", "=", "BTCUSDT")])`.

- SYMBOLS were the 20 busiest USD-M perps of 2026-12-25 with gold and the Nasdaq 100 always in: fixed, because a list that
  follows the market would leave holes in every coin's history.
- Measured that night: 36 messages and 0.12 Mbit a second, about 0.25 GB a day.
- shortcut: 288 small files a day; join them per day when reading gets slow.
"""
import argparse
import asyncio
import logging
import os
import shutil
import socket
import sys
from collections import deque
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from urllib.parse import urlsplit

import numpy as np
import orjson
import pyarrow as pa
import pyarrow.parquet as pq
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .store import atomic_write

log = logging.getLogger("pradolab.record.book")

EXCHANGE = "binance_futures"
SYMBOLS = ("BTCUSDT", "ETHUSDT", "XAUUSDT", "QQQUSDT", "SOXLUSDT", "ZECUSDT", "ANTUSDT", "SOLUSDT", "XRPUSDT", "SNDKUSDT",
           "NVDAUSDT", "SKHYNIXUSDT", "XAGUSDT", "SOXSUSDT", "KORUUSDT", "HYPEUSDT", "SKYAIUSDT", "MUUSDT", "BZUSDT",
           "BTWUSDT")
URL = "wss://fstream.binance.com/public/stream?streams=" + "/".join(f"{s.lower()}@depth20@500ms" for s in SYMBOLS)
PART_MS = 300_000
SILENT_S = 15  # BTC alone sends two messages a second: this long without any means the connection is dead
RCVBUF = 256 * 1024  # small, so that the line never delivers a burst next to the trade recorder
MIN_FREE = 20 * 2**30  # below this the disk belongs to the trade recorder
KEEP = 12  # parts held in memory while the disk refuses them


def snapshot(message) -> tuple:
    """(symbol, ts, [price, qty] of the bids, of the asks), best first, from one raw message."""
    d = orjson.loads(message)["data"]
    return d["s"], d["T"], np.array(d["b"], dtype=float).reshape(-1, 2), np.array(d["a"], dtype=float).reshape(-1, 2)


def table(rows: list) -> pa.Table:
    rows = sorted(rows, key=lambda x: x[:2])
    sides = [side for _, _, bids, asks in rows for side in (bids, asks)]
    n = np.array([len(x) for x in sides])
    levels = np.concatenate(sides)
    return pa.table({
        "symbol": np.repeat([s for s, *_ in rows for _ in "ba"], n).tolist(),
        "ts": np.repeat([t for _, t, *_ in rows for _ in "ba"], n).astype(np.int64),
        "bid": np.repeat(np.tile([True, False], len(rows)), n),
        "level": np.concatenate([np.arange(k) for k in n]).astype(np.int8),
        "price": levels[:, 0], "qty": levels[:, 1]})


def part_path(root, ts: int) -> str:
    at = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
    return os.path.join(root, "book", f"exchange={EXCHANGE}", f"date={at:%Y-%m-%d}", f"hour={at:%H}", f"part-{ts}.parquet")


def write(root, rows: list) -> str:
    if shutil.disk_usage(root).free < MIN_FREE:
        raise OSError(f"less than {MIN_FREE / 2**30:.0f} GB free on {root}")
    path = part_path(root, rows[0][1])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write(path, lambda f: pq.write_table(table(rows), f, compression="zstd", compression_level=3))
    return path


class Book:
    """The snapshots in memory: `rows` of the part that is open, `waiting` the complete ones not on the disk yet."""

    def __init__(self, root):
        self.root, self.rows, self.waiting = root, [], deque()

    def add(self, row) -> bool:
        """Take a snapshot; True when a part got complete and `flush` should run."""
        full = bool(self.rows) and row[1] // PART_MS > self.rows[0][1] // PART_MS
        if full:
            self.close()
        self.rows.append(row)
        return full

    def close(self):
        if self.rows:
            self.waiting.append(self.rows)
            self.rows = []

    def flush(self):
        """Write what is complete, oldest first; what the disk refuses waits for the next call, `KEEP` parts at most."""
        while self.waiting:
            rows = self.waiting[0]
            try:
                path = write(self.root, rows)
            except OSError as e:
                log.error("not written, %d parts wait: %s", len(self.waiting), e)
                while len(self.waiting) > KEEP:
                    log.error("lost: the %d snapshots from %d on", len(self.waiting[0]), self.waiting.popleft()[0][1])
                return
            self.waiting.popleft()
            ts = np.sort([r[1] for r in rows])
            log.info("%s: %d snapshots of %d symbols, longest silence %.1f s, %.0f KB", os.path.basename(path), len(rows),
                     len({r[0] for r in rows}), np.diff(ts).max(initial=0) / 1e3, os.path.getsize(path) / 1024)


def dial(url: str) -> socket.socket:
    """A connected TCP socket with a small receive window, which has to be set before it connects."""
    at = urlsplit(url)
    s = socket.socket()
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, RCVBUF)
        s.settimeout(15)
        s.connect((at.hostname, at.port or 443))
        s.setblocking(False)
        return s
    except BaseException:
        s.close()
        raise


async def record(root, url: str = URL, silent_s: float = SILENT_S, wait_s: float = 1.0):
    """Listen for ever; connect again after an error, Binance's daily disconnect or a silence."""
    book, wait, writing = Book(root), wait_s, None
    try:
        while True:
            try:
                async with connect(url, sock=await asyncio.to_thread(dial, url)) as ws:
                    log.info("connected")
                    while True:
                        row = snapshot(await asyncio.wait_for(ws.recv(), silent_s))
                        wait = wait_s
                        if book.add(row):
                            if writing is not None:
                                await writing  # one writer at a time
                            writing = asyncio.create_task(asyncio.to_thread(book.flush))
            except (OSError, WebSocketException, TimeoutError, LookupError, ValueError) as e:  # the last two: not a book
                log.warning("connection lost (%s: %s), next try in %.0f s", type(e).__name__, e, wait)
            await asyncio.sleep(wait)
            wait = min(wait * 2, 60)
    finally:  # ctrl-c: keep what is in memory
        if writing is not None:
            await writing
        book.close()
        book.flush()


def main():
    ap = argparse.ArgumentParser(prog="pradolab.record.book")
    ap.add_argument("--root", required=True)
    ap.add_argument("--log-file", help="log here, rotated (needed under pythonw)")
    args = ap.parse_args()
    handlers = [logging.StreamHandler()] if sys.stderr is not None else []  # None under pythonw.exe
    if args.log_file:
        handlers.append(RotatingFileHandler(args.log_file, maxBytes=5_000_000, backupCount=2, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers, format="%(asctime)s %(levelname)-7s %(message)s")
    try:
        asyncio.run(record(args.root))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
