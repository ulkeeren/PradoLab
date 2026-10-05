"""Append-only, row-oriented write-ahead log for raw aggTrades.

Layout: <root>/wal/exchange=<id>/date=YYYY-MM-DD/hour=HH.wal (UTC, by trade time).
File  = MAGIC + frames. Frame = <u32 compressed length><u32 crc32 of compressed><u32 rows> + zstd(rows).
Row   = <24s symbol, i64 agg_id, f64 price, f64 qty, i64 first_id, i64 last_id, i64 ts_ms, u8 is_sell>.

Crash safety: frames are flushed (and fsynced) whole. A torn tail frame is detected by length/CRC and
skipped on read; everything before it is intact.
"""
import itertools
import logging
import os
import struct
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone

import zstandard as zstd

log = logging.getLogger("tgbot.record")

MAGIC = b"TGWAL1\n"
ROW = struct.Struct("<24sqddqqqB")
FRAME = struct.Struct("<III")
HOUR_MS = 3_600_000


@dataclass
class ReadStats:
    frames: int = 0
    rows: int = 0
    corrupt_frames: int = 0
    truncated_tails: int = 0


def hour_start(ts_ms: int) -> int:
    return ts_ms // HOUR_MS * HOUR_MS


def wal_path(root, exchange: str, hour_ms: int) -> str:
    dt = datetime.fromtimestamp(hour_ms / 1000, tz=timezone.utc)
    return os.path.join(root, "wal", f"exchange={exchange}", f"date={dt:%Y-%m-%d}", f"hour={dt:%H}.wal")


def encode_rows(rows) -> bytes:
    out = []
    for sym, agg, price, qty, first, last, ts, is_sell in rows:
        s = sym.encode()
        if len(s) > 24:
            raise ValueError(f"symbol too long for WAL row: {sym}")
        out.append(ROW.pack(s, agg, price, qty, first, last, ts, int(is_sell)))
    return b"".join(out)


class WalWriter:
    def __init__(self, root, exchange: str, level: int = 3, fsync: bool = True):
        self.root, self.exchange, self.fsync = root, exchange, fsync
        self._cctx = zstd.ZstdCompressor(level=level)

    def write(self, rows: list) -> int:
        """Append rows (tuples in the live trade shape); rows are grouped into one frame per UTC hour."""
        if not rows:
            return 0
        rows = sorted(rows, key=lambda r: r[6])
        n = 0
        for hour, grp in itertools.groupby(rows, key=lambda r: hour_start(r[6])):
            grp = list(grp)
            body = self._cctx.compress(encode_rows(grp))
            path = wal_path(self.root, self.exchange, hour)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            new = not os.path.exists(path)
            with open(path, "ab") as f:
                if new:
                    f.write(MAGIC)
                f.write(FRAME.pack(len(body), zlib.crc32(body), len(grp)) + body)
                f.flush()
                if self.fsync:
                    os.fsync(f.fileno())
            n += len(grp)
        return n


def read_wal(path, stats: ReadStats | None = None):
    """Yield row tuples from a WAL file, skipping corrupt frames and a torn tail."""
    stats = stats if stats is not None else ReadStats()
    dctx = zstd.ZstdDecompressor()
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"not a TGBot WAL file: {path}")
        while True:
            hdr = f.read(FRAME.size)
            if not hdr:
                return
            if len(hdr) < FRAME.size:
                stats.truncated_tails += 1
                return
            n, crc, nrows = FRAME.unpack(hdr)
            body = f.read(n)
            if len(body) < n:
                stats.truncated_tails += 1
                return
            try:
                if zlib.crc32(body) != crc:
                    raise ValueError("crc")
                raw = dctx.decompress(body)
                if len(raw) != nrows * ROW.size:
                    raise ValueError("size")
            except (ValueError, zstd.ZstdError):
                stats.corrupt_frames += 1
                log.warning("corrupt WAL frame in %s skipped", path)
                continue
            stats.frames += 1
            for off in range(0, len(raw), ROW.size):
                sym, agg, price, qty, first, last, ts, is_sell = ROW.unpack_from(raw, off)
                stats.rows += 1
                yield (sym.rstrip(b"\0").decode(), agg, price, qty, first, last, ts, bool(is_sell))
