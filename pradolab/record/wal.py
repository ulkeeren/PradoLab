"""Append-only, row-oriented write-ahead log for raw aggTrades.

Layout: <root>/wal/exchange=<id>/date=YYYY-MM-DD/hour=HH[.<tag>].wal (UTC, by trade time). Each writer process
uses its own tag, so two recorders can overlap (a zero-gap handover) without sharing a file; readers merge all
files of an hour and drop duplicates.
File  = MAGIC + frames. Frame = <u32 compressed length><u32 crc32 of compressed><u32 rows> + zstd(rows).
Row   = <24s symbol, i64 agg_id, f64 price, f64 qty, i64 first_id, i64 last_id, i64 ts_ms, u8 is_sell>.

Crash safety: frames are written with one write and fsynced. A crash leaves at most a partial frame at the
end, so before a writer first appends to a file in a process it cuts the file back to its last good frame
(else new frames would land behind the partial one). Readers skip bad frames by CRC and resync at the next
valid frame, so files damaged before that check still yield every good frame.
"""
import glob
import itertools
import logging
import os
import re
import struct
import time
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone

import zstandard as zstd

log = logging.getLogger("pradolab.record")

MAGIC = b"TGWAL1\n"
ROW = struct.Struct("<24sqddqqqB")
FRAME = struct.Struct("<III")
HOUR_MS = 3_600_000
ZSTD_MAGIC = bytes.fromhex("28b52ffd")  # every frame body starts with it: the anchor for resyncing


@dataclass
class ReadStats:
    frames: int = 0
    rows: int = 0
    corrupt_frames: int = 0
    truncated_tails: int = 0


def hour_start(ts_ms: int) -> int:
    return ts_ms // HOUR_MS * HOUR_MS


TAG_RE = re.compile(r"[A-Za-z0-9_-]*")


def wal_path(root, exchange: str, hour_ms: int, tag: str = "") -> str:
    if not TAG_RE.fullmatch(tag):
        raise ValueError(f"bad WAL tag: {tag!r}")
    dt = datetime.fromtimestamp(hour_ms / 1000, tz=timezone.utc)
    name = f"hour={dt:%H}.{tag}.wal" if tag else f"hour={dt:%H}.wal"
    return os.path.join(root, "wal", f"exchange={exchange}", f"date={dt:%Y-%m-%d}", name)


def wal_files(root, exchange: str, hour_ms: int) -> list[str]:
    """All WAL files of an hour, whichever writers produced them."""
    base = wal_path(root, exchange, hour_ms)[: -len(".wal")]
    return sorted(set(glob.glob(glob.escape(base) + ".wal") + glob.glob(glob.escape(base) + ".*.wal")))


def read_wal_hour(root, exchange: str, hour_ms: int, stats: "ReadStats | None" = None):
    for path in wal_files(root, exchange, hour_ms):
        yield from read_wal(path, stats)


def encode_rows(rows) -> bytes:
    out = []
    for sym, agg, price, qty, first, last, ts, is_sell in rows:
        s = sym.encode()
        if len(s) > 24:
            raise ValueError(f"symbol too long for WAL row: {sym}")
        out.append(ROW.pack(s, agg, price, qty, first, last, ts, int(is_sell)))
    return b"".join(out)


class WalWriter:
    """One process per tag: only this writer appends to its files, which is what makes the tail check safe."""

    def __init__(self, root, exchange: str, level: int = 3, fsync: bool = True, tag: str = ""):
        self.root, self.exchange, self.fsync, self.tag = root, exchange, fsync, tag
        self._cctx = zstd.ZstdCompressor(level=level)
        self._checked = set()  # files whose tail this process has validated

    def write(self, rows: list) -> int:
        """Append rows (tuples in the live trade shape); rows are grouped into one frame per UTC hour."""
        if not rows:
            return 0
        rows = sorted(rows, key=lambda r: r[6])
        n = 0
        for hour, grp in itertools.groupby(rows, key=lambda r: hour_start(r[6])):
            grp = list(grp)
            body = self._cctx.compress(encode_rows(grp))
            path = wal_path(self.root, self.exchange, hour, self.tag)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if path not in self._checked:
                try:
                    repair_tail(path)
                except OSError:  # never let a failed check stop writes: append as before
                    log.exception("WAL %s: tail check failed, appending anyway", path)
                self._checked.add(path)
            with open(path, "ab") as f:
                head = MAGIC if f.tell() == 0 else b""
                f.write(head + FRAME.pack(len(body), zlib.crc32(body), len(grp)) + body)  # one write per frame
                f.flush()
                if self.fsync:
                    os.fsync(f.fileno())
            n += len(grp)
        return n


def _frame_end(buf, p: int):
    """End offset of a CRC-valid frame starting at p, or None. Writers never write empty frames, and twelve zero
    bytes (a zero-filled power-cut tail) would otherwise pass: crc32 of nothing is 0."""
    if len(buf) - p < FRAME.size:
        return None
    n, crc, _ = FRAME.unpack_from(buf, p)
    end = p + FRAME.size + n
    return end if n and end <= len(buf) and zlib.crc32(buf[p + FRAME.size:end]) == crc else None


def _frames(buf, path, stats: ReadStats):
    """Yield (start, end) of each CRC-valid frame. After a bad one, resync at the next valid frame."""
    p = len(MAGIC)
    while p < len(buf):
        end = _frame_end(buf, p)
        if end is not None:
            yield p, end
            p = end
            continue
        q, m = None, buf.find(ZSTD_MAGIC, p + 1 + FRAME.size)  # a candidate header starts at p+1 or later
        while m != -1:
            if _frame_end(buf, m - FRAME.size) is not None:
                q = m - FRAME.size
                break
            m = buf.find(ZSTD_MAGIC, m + 1)
        n = FRAME.unpack_from(buf, p)[0] if len(buf) - p >= FRAME.size else 0
        claimed = p + FRAME.size + n if n else len(buf) + 1  # a cut or empty (zeroed) header leads nowhere
        if q is None and claimed > len(buf):
            stats.truncated_tails += 1  # nothing good follows: a cut or zero-filled tail
            return
        stats.corrupt_frames += 1
        log.warning("corrupt WAL frame in %s at byte %d skipped", path, p)
        p = q if q is not None else claimed


def _torn_magic(buf) -> bool:
    """A crash in the file's first write: the magic cut short or zero-filled."""
    return MAGIC.startswith(buf.rstrip(b"\x00"))


def _load(path) -> bytes:
    """The file's bytes, or b"" for a torn first write."""
    with open(path, "rb") as f:
        buf = f.read()
    if buf.startswith(MAGIC):
        return buf
    if _torn_magic(buf):
        return b""
    raise ValueError(f"not a PradoLab WAL file: {path}")


def _keep_len(buf, path="") -> int:
    """Bytes of a WAL to keep: up to its last good frame, 0 for a torn first write, -1 if the header is not a
    WAL's. Same rule as gofeed keepLen."""
    if buf.startswith(MAGIC):
        good = len(MAGIC)
        for _, good in _frames(buf, path, ReadStats()):
            pass
        return good
    return 0 if _torn_magic(buf) else -1


def repair_tail(path) -> None:
    """Cut a WAL back to the end of its last good frame, so new frames don't land behind a partial one.
    A file whose header is not a WAL's is moved aside, so the writer starts a fresh one."""
    try:
        with open(path, "rb") as f:
            buf = f.read()
    except FileNotFoundError:
        return
    good = _keep_len(buf, path)
    if good < 0:
        aside = f"{path}.corrupt-{time.time_ns() // 1_000_000}"
        log.error("WAL %s: NOT A WAL HEADER, moved to %s; starting a fresh file", path, aside)
        os.rename(path, aside)
    elif good < len(buf):  # the length read, not a fresh stat: only this process appends here
        log.warning("WAL %s: cutting %d bytes of torn tail", path, len(buf) - good)
        os.truncate(path, good)


def read_wal(path, stats: ReadStats | None = None):
    """Yield row tuples from a WAL file, skipping corrupt frames and a torn tail."""
    stats = stats if stats is not None else ReadStats()
    dctx = zstd.ZstdDecompressor()
    buf = _load(path)
    if not buf:
        stats.truncated_tails += 1
        return
    for p, end in _frames(buf, path, stats):
        nrows = FRAME.unpack_from(buf, p)[2]
        try:
            raw = dctx.decompress(buf[p + FRAME.size:end])
            if len(raw) != nrows * ROW.size:
                raise ValueError("size")
        except (ValueError, zstd.ZstdError):
            stats.corrupt_frames += 1
            log.warning("corrupt WAL frame in %s at byte %d skipped", path, p)
            continue
        stats.frames += 1
        for off in range(0, len(raw), ROW.size):
            sym, agg, price, qty, first, last, ts, is_sell = ROW.unpack_from(raw, off)
            stats.rows += 1
            yield (sym.rstrip(b"\0").decode(), agg, price, qty, first, last, ts, bool(is_sell))
