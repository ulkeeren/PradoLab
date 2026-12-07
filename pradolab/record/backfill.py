"""Years of Binance USDⓈ-M history for research: funding, 1-minute mark prices and aggTrades (TG-25).

    pythonw -m pradolab.record backfill --root E:\\tgdata --log-file E:\\tgdata\\logs\\backfill.log

Phases, each resumable (finished units are saved in meta/backfill-state.json and backfill-funding.json):
1. Funding: every settlement since Sep 2019 from GET /fapi/v1/fundingRate without a symbol, which includes
   delisted symbols, into futures/exchange=binance_futures/funding.parquet.
2. Mark price: data.binance.vision monthly 1m markPriceKlines of every symbol Vision lists (delisted ones too),
   into futures/exchange=binance_futures/mark_1m/<SYMBOL>.parquet; REST fills the current month.
3. aggTrades: Vision monthly files into trades/exchange=binance_futures_hist, ranked by the total size of each
   symbol's files (≈ its number of trades over its life). Wave 1 is the top `top` symbols over their whole history,
   wave 2 widens to rank `widen`; both go newest month first and stop at the disk budget. Every month's hourly
   segments are written once for all symbols of the wave. Daily files fill the current month.

Every file is checked against its published SHA-256. Downloads share a token bucket (default 20 Mbit/s) and pause
while the live recorder suffers (its newest pradolab-*.log stats line: feed lag p99 above 2 s, or more gaps or
reconnects than at the last reading) until it has been quiet for a while. They stop cleanly when
<root>/meta/backfill.stop exists or free disk space falls under the floor; run the same command again to resume.
"""
import ctypes
import glob
import hashlib
import html
import http.client
import io
import json
import logging
import os
import re
import shutil
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import quote

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv

from ..ctl import alive
from ..replay.source import _recorded_bounds
from . import futures
from .store import atomic_write, replace_file
from .vision import (CSV_COLS, CSV_TYPES, CorruptSegment, _save_manifest, day_url, dedupe, import_days, load_manifest,
                     to_millis, write_hour)
from .vision import EXCHANGE as HIST
from .wal import HOUR_MS

log = logging.getLogger("pradolab.backfill")

VENUE = "binance_futures"
VISION = "https://data.binance.vision/"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FUNDING_START = 1_567_296_000_000  # 2019-09-01, before the first USDT-M perpetual
PARQUET_PER_ZIP = 0.8  # measured 0.59 (BTCUSDT) to 0.81 (a mid alt); used only to check the budget ahead
UA = {"User-Agent": "pradolab"}
RCVBUF = 128 << 10  # TCP receive window per download connection, see _small_window


def meta_path(root, name: str) -> str:
    return os.path.join(root, "meta", name)


def load_state(root, name: str = "backfill-state.json") -> dict:
    try:
        with open(meta_path(root, name), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def save_state(root, state: dict, name: str = "backfill-state.json"):
    path = meta_path(root, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write(path, lambda fh: fh.write(json.dumps(state, ensure_ascii=False).encode("utf-8")))


# --- protecting the live recorder ----------------------------------------------------------------------------------

class Throttle:
    """Token bucket shared by all download threads: on average `rate` bytes/s, bursts up to `burst` bytes."""

    def __init__(self, rate: float, burst: float | None = None, clock=time.monotonic, sleep=time.sleep):
        self.rate, self.burst = rate, burst or rate
        self.clock, self.sleep = clock, sleep
        self.tokens, self.t = self.burst, clock()
        self.lock = threading.Lock()

    def take(self, n: int):
        with self.lock:
            now = self.clock()
            self.tokens = min(self.burst, self.tokens + (now - self.t) * self.rate) - n
            self.t = now
            wait = -self.tokens / self.rate if self.tokens < 0 else 0.0
        if wait:  # each caller sleeps off its own debt, so the threads together stay at `rate`
            self.sleep(wait)


SIGNAL_RE = re.compile(r"feed lag p50=-?\d+ms p99=(-?\d+)ms.*?\bgaps=(\d+) reconnects=(\d+)")
QUEUE_RE = re.compile(r"\bqueue=(\d+)|\bbacklog=\[([\d, ]*)\]")  # Go listener / Python recorder


def parse_signal(line: str) -> dict | None:
    m = SIGNAL_RE.search(line)
    if not m:
        return None
    q = QUEUE_RE.search(line)
    queue = 0 if not q else int(q[1]) if q[1] else sum(int(x) for x in q[2].split(",") if x.strip())
    return {"p99_ms": int(m[1]), "gaps": int(m[2]), "reconnects": int(m[3]), "queue": queue}


def recorder_signal(root, max_age_s: float = 120) -> dict | None:
    """The newest stats line of the recorder's newest log (it writes one every 10 s). Without a fresh one: {"stale":
    True} while a fresh control/status-*.json says the recorder runs (it may be stuck: pause rather than guess), else
    None (no recorder running, nothing to protect). Read-only."""
    # tgbot-*.log: the recorder started before the PradoLab rename (TG-41) keeps its old log name until restarted
    logs = [p for pat in ("pradolab-*.log", "tgbot-*.log") for p in glob.glob(os.path.join(root, "logs", pat))]
    path = max(logs, key=os.path.getmtime) if logs else None
    if path and time.time() - os.path.getmtime(path) <= max_age_s:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 16384))
            lines = f.read().decode("utf-8", "replace").splitlines()
        for line in reversed(lines):
            s = parse_signal(line)
            if s:
                return {"file": os.path.basename(path), **s}
    status = glob.glob(os.path.join(root, "control", "status-*.json"))
    if status and time.time() - max(os.path.getmtime(p) for p in status) <= max_age_s:
        return {"file": os.path.basename(path or ""), "stale": True}
    return None


class PauseRule:
    """Pause while the recorder suffers: feed lag p99 above `max_p99_ms`, its write queue above `max_queue` (E: is a
    USB hard disk shared with its WAL; it holds 131,072 trades, spikes of a few thousand are harmless), or its gap or reconnect counters grew since the last reading. Resume once
    `quiet_s` passed without any of that. A new log file is a new recorder process whose counters restart at 0: a new
    baseline, not a reason to pause."""

    def __init__(self, max_p99_ms: float = 2000, quiet_s: float = 180, max_queue: int = 5000):
        self.max_p99_ms, self.quiet_s, self.max_queue = max_p99_ms, quiet_s, max_queue
        self.paused, self.last, self.last_bad, self.pauses = False, None, None, 0

    def update(self, sig: dict | None, now: float) -> str | None:
        """Take one reading (None: no fresh one); returns a message when this pauses or resumes."""
        reason = None
        if sig and sig.get("stale"):
            reason = "the recorder runs but its log has no fresh stats line"
        elif sig:
            prev, self.last = self.last, sig
            same = prev is not None and prev["file"] == sig["file"]
            if sig["p99_ms"] > self.max_p99_ms:
                reason = f"feed lag p99 {sig['p99_ms']} ms"
            elif sig.get("queue", 0) > self.max_queue:
                reason = f"recorder write queue {sig['queue']}"
            elif same and sig["gaps"] > prev["gaps"]:
                reason = f"recorder gaps +{sig['gaps'] - prev['gaps']}"
            elif same and sig["reconnects"] > prev["reconnects"]:
                reason = f"recorder reconnects +{sig['reconnects'] - prev['reconnects']}"
        if reason:
            self.last_bad = now
            if not self.paused:
                self.paused = True
                self.pauses += 1
                return f"pausing downloads: {reason}"
        elif self.paused and now - self.last_bad >= self.quiet_s:
            self.paused = False
            return f"resuming downloads after {now - self.last_bad:.0f} s without trouble"
        return None


class Stopped(Exception):
    pass


class Gate:
    """Every downloaded chunk passes here: stop file, free disk space and recorder health (waits while paused) are
    checked every `poll_s`, then the throttle is paid."""

    def __init__(self, root, throttle: Throttle, rule: PauseRule, stop_file, min_free: float, poll_s: float = 5,
                 signal=recorder_signal, clock=time.time, sleep=time.sleep, report_s: float = 300):
        self.root, self.throttle, self.rule, self.stop_file, self.min_free = root, throttle, rule, stop_file, min_free
        self.poll_s, self.signal, self.clock, self.sleep, self.report_s = poll_s, signal, clock, sleep, report_s
        self.lock = threading.Lock()
        self.next_poll = 0.0
        self.downloaded = 0
        self.paused_s = 0.0
        self.started = self.next_report = clock()
        self.next_report += report_s

    def check(self):
        with self.lock:
            now = self.clock()
            if now < self.next_poll:
                return
            while True:
                if os.path.exists(self.stop_file):
                    raise Stopped(f"stop file {self.stop_file}")
                free = shutil.disk_usage(self.root).free
                if free < self.min_free:
                    raise Stopped(f"free disk space {free / 1e9:.0f} GB is under the {self.min_free / 1e9:.0f} GB floor")
                msg = self.rule.update(self.signal(self.root), now)
                if msg:
                    (log.warning if self.rule.paused else log.info)(msg)
                self.next_poll = now + self.poll_s
                if now >= self.next_report:
                    self.next_report = now + self.report_s
                    log.info("progress: %.2f GB downloaded in %.1f h, %.2f MB/s, %d pause(s) for %.0f min so far, "
                             "%.0f GB free", self.downloaded / 1e9, (now - self.started) / 3600, self.rate() / 1e6,
                             self.rule.pauses, self.paused_s / 60, free / 1e9)
                if not self.rule.paused:
                    return
                self.sleep(self.poll_s)
                self.paused_s += self.clock() - now
                now = self.clock()

    def take(self, n: int):
        self.check()
        self.throttle.take(n)
        self.downloaded += n

    def rate(self) -> float:
        return self.downloaded / max(self.clock() - self.started, 1.0)


# --- downloads -----------------------------------------------------------------------------------------------------

def _small_window(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None, *args, **kwargs):
    """socket.create_connection with a small receive buffer set before connecting. A default (autotuned) window lets
    the server send megabytes at line rate whatever the throttle does, which queued the recorder's websocket behind
    them (p99 lag 3.9-6.9 s with six downloads); with RCVBUF at most that much per connection is ever in flight."""
    err = None
    for af, kind, proto, _, addr in socket.getaddrinfo(*address, 0, socket.SOCK_STREAM):
        s = socket.socket(af, kind, proto)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, RCVBUF)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                s.settimeout(timeout)
            s.connect(addr)
            return s
        except OSError as e:
            err = e
            s.close()
    raise err or OSError(f"cannot resolve {address}")


class _Conn(http.client.HTTPSConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = _small_window  # __init__ sets the default on the instance, so set it after


class KeepAlive:
    """urlopen-like opener with one persistent small-window HTTPS connection per thread and host: a new TLS connection
    costs several round trips, and bursts of new connections to data.binance.vision get reset."""

    def __init__(self):
        self.local = threading.local()

    def __call__(self, req, timeout=60):
        u = urllib.parse.urlsplit(req.full_url)
        conns = self.local.__dict__.setdefault("conns", {})
        conn = conns.pop(u.netloc, None) or _Conn(u.netloc, timeout=timeout)
        try:
            conn.request("GET", f"{u.path}?{u.query}" if u.query else u.path, headers=dict(req.header_items()))
            r = conn.getresponse()
        except (OSError, http.client.HTTPException):
            conn.close()
            raise
        conns[u.netloc] = conn  # reusable once this response has been read to the end
        if r.status >= 400:
            r.read()
            raise urllib.error.HTTPError(req.full_url, r.status, r.reason, r.headers, None)
        return r


OPENER = KeepAlive()


def _req(url: str, start: int = 0) -> urllib.request.Request:
    return urllib.request.Request(url, headers={**UA, **({"Range": f"bytes={start}-"} if start else {})})


def fetch(url: str, dest, gate, opener=OPENER, chunk: int = 1 << 16) -> bool:
    """Download `url` to `dest`, verified against `url`.CHECKSUM and its Content-Length. False when Binance has no such
    file (404) or it could not be fetched intact (the caller does not count it as done: the next run asks again).
    A cut transfer continues from its .part file with a Range request."""
    if os.path.exists(dest):
        return True
    part, expected, bad = f"{dest}.part", None, 0
    for attempt in range(12):
        gate.check()
        try:
            if expected is None:
                try:
                    with opener(_req(url + ".CHECKSUM"), timeout=60) as r:
                        expected = r.read().split()[0].decode()
                except urllib.error.HTTPError as e:
                    if e.code != 404:
                        raise
                    expected = ""
            have = os.path.getsize(part) if os.path.exists(part) else 0
            with opener(_req(url, have), timeout=60) as r:
                length = r.headers.get("Content-Length")
                got = 0
                with open(part, "ab" if have and r.status == 206 else "wb") as f:
                    while data := r.read(chunk):
                        gate.take(len(data))
                        f.write(data)
                        got += len(data)
                    f.flush()
                    os.fsync(f.fileno())
            if length is not None and got < int(length):  # a clean close mid-body returns b"", no error: resume
                raise http.client.IncompleteRead(b"", int(length) - got)
            h = hashlib.sha256()
            with open(part, "rb") as f:
                while block := f.read(1 << 20):
                    h.update(block)
            if not expected:
                log.warning("%s has no published checksum, keeping it unverified", url)
            elif h.hexdigest() != expected:
                os.remove(part)
                bad += 1
                if bad >= 2:  # skipped, not imported: the next run asks again
                    log.error("SHA-256 mismatch for %s twice, skipping it", url)
                    return False
                log.warning("SHA-256 mismatch for %s, downloading it again", url)
                continue
            replace_file(part, dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            if e.code == 416 and os.path.exists(part):  # the .part is longer than the file: start over
                os.remove(part)
            elif e.code < 500 and e.code not in (403, 408, 429):
                raise
            log.warning("%s: HTTP %d, retrying", url, e.code)
        except (OSError, http.client.HTTPException) as e:  # resets, timeouts (also after a long pause), cut bodies
            log.warning("%s: %s, retrying", url, e)
        time.sleep(min(60, 2**attempt))
    log.error("giving up on %s for this run", url)
    return False


def vision_url(path: str) -> str:
    return VISION + quote(path)  # quote: some symbol names are not ASCII


def list_keys(prefix: str, gate) -> list[tuple[str, int]]:
    """(key, size) of every file under `prefix` on data.binance.vision (its S3 bucket listing, 1000 per page)."""
    out, marker = [], ""
    while True:
        gate.check()
        for attempt in range(6):
            try:
                with urllib.request.urlopen(_req(f"{S3}?prefix={quote(prefix)}&marker={quote(marker)}"), timeout=60) as r:
                    page = r.read().decode("utf-8")
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(2**attempt)
        keys = [(html.unescape(k), int(s)) for k, s in re.findall(r"<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>", page)]
        out += keys
        if "<IsTruncated>true</IsTruncated>" not in page or not keys:
            return out
        marker = keys[-1][0]


def inventory(root, gate, max_age_h: float = 12) -> dict[str, dict[str, int]]:
    """{SYMBOL: {"YYYY-MM": zip bytes}} of the monthly aggTrade files, for every symbol Vision has (delisted ones
    too). Cached in meta/backfill-inventory.json."""
    path = meta_path(root, "backfill-inventory.json")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < max_age_h * 3600:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    inv = {}
    for key, size in list_keys("data/futures/um/monthly/aggTrades/", gate):
        m = re.search(r"/aggTrades/([^/]+)/\1-aggTrades-(\d{4}-\d\d)\.zip$", key)
        if m:
            inv.setdefault(m[1], {})[m[2]] = size
    atomic_write(path, lambda fh: fh.write(json.dumps(inv, ensure_ascii=False).encode("utf-8")))
    log.info("Vision lists %d symbols with %d monthly aggTrade files (%.0f GB zipped)", len(inv),
             sum(len(v) for v in inv.values()), sum(sum(v.values()) for v in inv.values()) / 1e9)
    return inv


# --- aggTrades -----------------------------------------------------------------------------------------------------

class OutOfOrder(ValueError):
    """The file's rows go back in time: read it whole with hour_tables(path, sort=True)."""


def _sorted_hours(path, block_size: int = 1 << 20):
    # some Vision files interleave two runs of trades (SOLUSDT 2023-12): bucket the rows by hour, then sort each
    # hour (dedupe sorts by agg_id). Holds the month in memory once (~2 GB for 45 M rows), never the CSV text.
    buckets = {}
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        header = not f.peek(1)[:1].isdigit()
        reader = pacsv.open_csv(f, read_options=pacsv.ReadOptions(column_names=CSV_COLS, skip_rows=int(header),
                                                                  block_size=block_size),
                                convert_options=pacsv.ConvertOptions(column_types=CSV_TYPES))
        for batch in reader:
            t = to_millis(pa.Table.from_batches([batch]))
            hours = t["ts"].to_numpy() // HOUR_MS * HOUR_MS
            for h in np.unique(hours):
                buckets.setdefault(int(h), []).append(t.filter(pa.array(hours == h)))
    for h in sorted(buckets):
        yield h, dedupe(pa.concat_tables(buckets.pop(h)))


def hour_tables(path, block_size: int = 1 << 20, sort: bool = False):
    """Yield (hour_ms, CSV_COLS table) for each UTC hour of an aggTrades zip, streaming: a month of BTCUSDT is
    ~30 M rows and never sits in memory at once. Rows sorted by agg_id without duplicates, ts in ms. A file whose
    rows go back in time raises OutOfOrder; sort=True reads such a file whole and sorts it."""
    if sort:
        yield from _sorted_hours(path)
        return
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        header = not f.peek(1)[:1].isdigit()
        reader = pacsv.open_csv(f, read_options=pacsv.ReadOptions(column_names=CSV_COLS, skip_rows=int(header),
                                                                  block_size=block_size),
                                convert_options=pacsv.ConvertOptions(column_types=CSV_TYPES))
        cur, parts = None, []
        for batch in reader:
            t = to_millis(pa.Table.from_batches([batch]))
            if not len(t):
                continue
            hours = t["ts"].to_numpy() // HOUR_MS * HOUR_MS
            cuts = np.flatnonzero(np.diff(hours)) + 1
            for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(t)]):
                h = int(hours[a])
                if cur is not None and h != cur:
                    if h < cur:
                        raise OutOfOrder(f"{path}: trades out of time order")
                    yield cur, dedupe(pa.concat_tables(parts))
                    parts = []
                cur = h
                parts.append(t.slice(a, b - a))
        if parts:
            yield cur, dedupe(pa.concat_tables(parts))


def month_bounds(month: str) -> tuple[int, int]:
    y, m = map(int, month.split("-"))
    start = datetime(y, m, 1, tzinfo=timezone.utc)
    end = datetime(y + m // 12, m % 12 + 1, 1, tzinfo=timezone.utc)
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


def merge_month(root, sources: dict, start_ms: int, end_ms: int, exchange: str = HIST, gate=None) -> tuple[dict, int, int]:
    """Write several symbols' (hour, table) streams into the hourly segments, each hour's file once.

    Hours outside [start_ms, end_ms) are dropped: write_hour replaces a symbol's rows in an hour, so a stray row of
    the next month must not overwrite that hour. An hour file that cannot be read is replaced by these symbols'
    rows. Returns ({symbol: days with trades}, rows, bytes the files grew, hours whose other rows were lost).
    """
    # an unfinished pyarrow CSV reader still reads its zip from a background thread: left open, an exception
    # here crashed or hung the interpreter's shutdown (pythonw sat idle for 14 h after the SOLUSDT error)
    try:
        heads = {}

        def advance(s):
            nxt = next(sources[s], None)
            if nxt is None:
                heads.pop(s, None)
            else:
                heads[s] = nxt

        for s in sources:
            advance(s)
        days, rows, grew, lost = {}, 0, 0, []
        while heads:
            if gate is not None:  # disk writes pause with the downloads: the recorder's WAL is on the same disk
                gate.check()
            h = min(v[0] for v in heads.values())
            parts = {s: v[1] for s, v in heads.items() if v[0] == h}
            for s in parts:
                advance(s)
            if not start_ms <= h < end_ms:
                log.warning("dropping %d trades outside the month at hour %d", sum(len(t) for t in parts.values()), h)
                continue
            try:
                grew += write_hour(root, h, parts, exchange)
            except CorruptSegment as e:
                log.error("%s cannot be read (%s): replacing it", e.path, e.__cause__)
                os.remove(e.path)
                lost.append(h)
                grew += write_hour(root, h, parts, exchange)
            day = datetime.fromtimestamp(h / 1000, tz=timezone.utc).date().isoformat()
            for s, t in parts.items():
                days.setdefault(s, set()).add(day)
                rows += len(t)
        return days, rows, grew, lost
    finally:
        for g in sources.values():
            g.close()


def backfill_trades(root, inv: dict, symbols: list[str], gate, state: dict, budget: float, min_free: float,
                    fetch=fetch, workers: int = 3, label: str = "trades", since: str = "") -> tuple[bool, int]:
    """Monthly aggTrade files of `symbols` from month `since` on, newest month first. Returns (finished, bytes
    added); not finished when the next month would cross `budget` bytes or leave less than `min_free` bytes free."""
    root = str(root)
    done = state.setdefault("trades", {})
    tmp = meta_path(root, "backfill-tmp")
    os.makedirs(tmp, exist_ok=True)
    todo = []
    for m in sorted({m for s in symbols for m in inv.get(s, {}) if m >= since}, reverse=True):
        syms = [s for s in symbols if m in inv.get(s, {}) and m not in done.get(s, [])]
        if syms:
            todo.append((m, syms))
    total = sum(inv[s][m] for m, syms in todo for s in syms)
    log.info("%s: %d symbols, %d months to go, %.1f GB of zips", label, len(symbols), len(todo), total / 1e9)
    added = zipped = 0
    t0, d0 = time.time(), gate.downloaded
    for month, syms in todo:
        size = sum(inv[s][month] for s in syms)
        est = size * PARQUET_PER_ZIP
        free = shutil.disk_usage(root).free
        if added + est > budget or free - size - est < min_free:
            log.info("%s: stopping before %s: budget reached (%.1f GB added, %.0f GB free)", label, month,
                     added / 1e9, free / 1e9)
            return False, added

        def get(s, month=month):
            p = os.path.join(tmp, f"{s}-aggTrades-{month}.zip")
            ok = fetch(vision_url(f"data/futures/um/monthly/aggTrades/{s}/{s}-aggTrades-{month}.zip"), p, gate)
            return s, (p if ok else None)

        with ThreadPoolExecutor(workers) as pool:
            paths = {s: p for s, p in pool.map(get, syms) if p}
        unsorted = set()
        while True:  # write_hour replaces a symbol's rows in an hour, so the month can be merged again
            try:
                days, rows, grew, lost = merge_month(
                    root, {s: hour_tables(p, sort=s in unsorted) for s, p in paths.items()}, *month_bounds(month),
                    gate=gate)
                break
            except OutOfOrder as e:
                bad = next(s for s, p in paths.items() if str(p) in str(e))
                if bad in unsorted:
                    raise
                unsorted.add(bad)
                log.warning("%s %s: rows out of time order, merging the month again with it sorted", bad, month)
        manifest = load_manifest(root)
        for s, d in days.items():
            manifest[s] = sorted(set(manifest.get(s, [])) | d)
        _save_manifest(root, HIST, manifest)
        for s in paths:  # a symbol without a file (404, bad checksum) is asked for again on the next run
            done[s] = sorted(set(done.get(s, [])) | {month})
        if len(paths) < len(syms):
            log.warning("%s %s: no file for %s, trying again next run", label, month,
                        ", ".join(s for s in syms if s not in paths))
        for h in lost:  # that hour's rows of the other symbols are gone: import their month again
            redo = [s for s, ms in done.items() if month in ms and s not in paths]
            for s in redo:
                done[s].remove(month)
            log.error("hour %d was unreadable: %s of %d other symbol(s) will be imported again", h, month, len(redo))
        save_state(root, state)
        for p in paths.values():
            os.remove(p)
        added += grew
        zipped += size
        rate = (gate.downloaded - d0) / max(time.time() - t0, 1)
        left = min(total - zipped, (budget - added) / max(added / zipped, 0.3)) if zipped else total
        log.info("%s %s: %d symbols, %s trades, +%.2f GB | %.1f of %.1f GB zips done, %.2f MB/s, ETA %.1f h "
                 "(budget allowing)", label, month, len(syms), f"{rows:,}", grew / 1e9, zipped / 1e9, total / 1e9,
                 rate / 1e6, left / max(rate, 1) / 3600)
    return True, added


def trades_current_month(root, symbols: list[str], gate):
    """Daily files of the current month (the monthly file appears after it ends), for symbols with history."""
    today = datetime.now(timezone.utc).date()
    first = today.replace(day=1)
    tmp = meta_path(root, "backfill-tmp")

    def download(symbol, day):
        p = os.path.join(tmp, f"{symbol}-aggTrades-{day}.zip")
        if not fetch(day_url(symbol, day), p, gate):
            return None
        with open(p, "rb") as f:
            data = f.read()
        os.remove(p)
        return data

    if symbols and first < today:
        import_days(root, symbols, first, today, download=download)


# --- funding and mark price ----------------------------------------------------------------------------------------

def backfill_funding(root, gate, chunk_ms: int = 60 * 86_400_000):
    """Every symbol's funding settlements from Sep 2019 (or the last run) to now, 60 days per stored chunk. Runs
    next to the mark price downloads, so it keeps its progress in a file of its own."""
    def get(url, body=None):
        gate.check()
        return futures.request_json(url, body)

    state = load_state(root, "backfill-funding.json")
    t = max(FUNDING_START, state.get("funding_until", FUNDING_START) - 8 * HOUR_MS)
    now = int(time.time() * 1000)
    while t < now:
        end = min(t + chunk_ms, now)
        rows = futures.fetch_funding(t, end, get)
        n = futures.store_funding(root, VENUE, rows)
        state["funding_until"] = end
        save_state(root, state, "backfill-funding.json")
        log.info("funding: %s, %d settlements of %d symbols (%d stored)", datetime.fromtimestamp(
            end / 1000, tz=timezone.utc).date(), len(rows), len({r[0] for r in rows}), n)
        t = end
    snapshot = futures.store_brackets(root, VENUE, futures.fetch_brackets(get))  # public endpoint, no API key
    log.info("margin brackets: %s", snapshot or "unchanged since the last snapshot")


def mark_table(path) -> pa.Table:
    """Vision 1m markPriceKlines zip -> futures.MARK_SCHEMA table (open time in ms, o, h, l, c)."""
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    names = ["f0", "f1", "f2", "f3", "f4"]
    t = pacsv.read_csv(io.BytesIO(raw), read_options=pacsv.ReadOptions(autogenerate_column_names=True,
                                                                       skip_rows=0 if raw[:1].isdigit() else 1),
                       convert_options=pacsv.ConvertOptions(include_columns=names, column_types={
                           "f0": pa.int64(), **{n: pa.float64() for n in names[1:]}}))
    t = t.rename_columns(futures.MARK_SCHEMA.names)
    if len(t) and t["ts"].to_numpy().max() > 10**14:  # microseconds
        t = t.set_column(0, "ts", pa.array(t["ts"].to_numpy() // 1000))
    return t


def backfill_mark(root, symbols: list[str], inv: dict, gate, state: dict, fetch=fetch, workers: int = 6,
                  group: int = 20, daily_workers: int = 16):
    """1-minute mark price candles of `symbols` for every month Vision has their trades, `group` symbols at a time
    (their months download in parallel), one merge per symbol. A finished month whose monthly file is not out yet
    (it comes ~9 days after the month) is taken from the daily files; it counts as done once every day had one."""
    done = state.setdefault("mark", {})
    never = state.setdefault("mark_missing", {})  # finished long ago and Vision has nothing: not asked again
    tmp = meta_path(root, "backfill-tmp")
    os.makedirs(tmp, exist_ok=True)
    todo = [s for s in symbols if set(inv.get(s, {})) - set(done.get(s, [])) - set(never.get(s, []))]
    log.info("mark price: %d of %d symbols to fetch", len(todo), len(symbols))
    for k in range(0, len(todo), group):
        jobs = [(s, m) for s in todo[k:k + group]
                for m in sorted(set(inv[s]) - set(done.get(s, [])) - set(never.get(s, [])))]

        def get(job):
            s, m = job
            p = os.path.join(tmp, f"{s}-1m-{m}.zip")
            ok = fetch(vision_url(f"data/futures/um/monthly/markPriceKlines/{s}/1m/{s}-1m-{m}.zip"), p, gate)
            return s, m, (p if ok else None)

        def get_day(job):
            s, m, day = job
            p = os.path.join(tmp, f"{s}-1m-{day}.zip")
            ok = fetch(vision_url(f"data/futures/um/daily/markPriceKlines/{s}/1m/{s}-1m-{day}.zip"), p, gate)
            return s, m, (p if ok else None)

        got = {}
        with ThreadPoolExecutor(workers) as pool:
            for s, m, p in pool.map(get, jobs):
                got.setdefault(s, {})[m] = [p] if p else []
        this_month = datetime.now(timezone.utc).strftime("%Y-%m")
        cutoff = time.time() * 1000 - 40 * 86_400_000  # monthly files come ~9 days after the month, dailies daily
        days = [(s, m, datetime.fromtimestamp(d / 1000, tz=timezone.utc).date()) for s, ms in got.items()
                for m, ps in ms.items() if not ps and m < this_month for d in range(*month_bounds(m), 86_400_000)]
        with ThreadPoolExecutor(daily_workers) as pool:  # ~35 KB files: round trips, not bandwidth, set the pace
            for s, m, p in pool.map(get_day, days):
                got[s][m].append(p)
        for s, months in got.items():
            gate.check()  # each merge rewrites the symbol's file on the recorder's disk
            paths = [p for ps in months.values() for p in ps if p]
            if paths:
                futures._merge(futures.mark_path(root, VENUE, s), pa.concat_tables([mark_table(p) for p in paths]),
                               ["ts"], futures.MARK_SCHEMA)
            complete = {m for m, ps in months.items() if ps and all(ps)}
            gone = {m for m in set(months) - complete if month_bounds(m)[1] < cutoff}  # it would be out by now
            if set(months) - complete - gone:  # not published yet: try again later
                log.warning("mark price %s: no complete Vision file (yet) for %s", s,
                            ", ".join(sorted(set(months) - complete - gone)))
            if gone:
                log.warning("mark price %s: Vision has no complete 1m file for %s, not asking again", s,
                            ", ".join(sorted(gone)))
                never[s] = sorted(set(never.get(s, [])) | gone)
            done[s] = sorted(set(done.get(s, [])) | complete)
            for p in paths:
                os.remove(p)
        save_state(root, state)
        log.info("mark price: %d/%d symbols, %.2f GB downloaded so far", min(k + group, len(todo)), len(todo),
                 gate.downloaded / 1e9)


def mark_tail(root, gate):
    """REST 1m mark candles from the end of the monthly files (or the start of this month) to now, for the symbols
    trading now."""
    def get(url):
        gate.check()
        return futures.request_json(url)

    info = get(f"{futures.REST}/fapi/v1/exchangeInfo")
    symbols = sorted(s["symbol"] for s in info["symbols"] if s.get("status") == "TRADING")
    now = int(time.time() * 1000)
    month = datetime.now(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    n = 0
    for s in symbols:
        for a, b in futures.missing_mark_ranges(root, VENUE, s, int(month.timestamp() * 1000), now):
            try:
                rows = futures.fetch_mark(s, a, b, get)
            except urllib.error.HTTPError as e:  # e.g. a symbol listed but without mark prices yet
                log.warning("mark price %s: HTTP %d from REST, skipped", s, e.code)
                continue
            if rows:
                futures.store_mark(root, VENUE, s, rows)
                n += len(rows)
    log.info("mark price: %d recent candles of %d trading symbols from REST", n, len(symbols))


# --- the whole run -------------------------------------------------------------------------------------------------

def dir_bytes(path) -> int:
    total = 0
    for dirpath, _, files in os.walk(path):
        total += sum(os.path.getsize(os.path.join(dirpath, f)) for f in files)
    return total


def card_bytes(root) -> int:
    """Disk used by this backfill: imported trades, mark candles, funding and its downloads in progress."""
    fut = futures.futures_dir(root, VENUE)
    fund = os.path.join(fut, "funding.parquet")
    return (dir_bytes(os.path.join(root, "trades", f"exchange={HIST}")) + dir_bytes(os.path.join(fut, "mark_1m"))
            + (os.path.getsize(fund) if os.path.exists(fund) else 0) + dir_bytes(meta_path(root, "backfill-tmp")))


TMP_RE = re.compile(r"^(?P<sym>.+)-(?P<kind>aggTrades|1m)-(?P<month>\d{4}-\d\d)(?:-\d\d)?\.zip(?:\.part)?$")


def clean_tmp(root, state: dict):
    """Remove downloads of months already done (a stop between saving the state and deleting them leaves them)."""
    tmp = meta_path(root, "backfill-tmp")
    gone = 0
    for name in os.listdir(tmp) if os.path.isdir(tmp) else []:
        m = TMP_RE.match(name)
        if not m:
            continue
        done = state.get("trades", {}) if m["kind"] == "aggTrades" else {
            s: state.get("mark", {}).get(s, []) + state.get("mark_missing", {}).get(s, []) for s in [m["sym"]]}
        if m["month"] in done.get(m["sym"], []):
            os.remove(os.path.join(tmp, name))
            gone += 1
    if gone:
        log.info("removed %d leftover download(s) of finished months", gone)


def make_plan(inv: dict, top: int, widen: int) -> list[list[str]]:
    ranked = sorted(inv, key=lambda s: (-sum(inv[s].values()), s))
    return [ranked[:top], ranked[top:widen]]


def _claim(root):
    path = meta_path(root, "backfill.pid")
    try:
        with open(path, encoding="utf-8") as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        pid = None
    if pid and pid != os.getpid() and alive(pid):
        raise SystemExit(f"a backfill is already running (pid {pid}, see {path})")
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    return path


def run(root, rate_mbit: float = 20, budget_gb: float = 300, min_free_gb: float = 200, top: int = 20,
        widen: int = 100, workers: int = 3, max_p99_ms: float = 2000, quiet_s: float = 180, stop_file=None,
        max_queue: int = 5000):
    root = str(root)
    os.makedirs(meta_path(root, ""), exist_ok=True)
    stop_file = stop_file or meta_path(root, "backfill.stop")
    pid_file = _claim(root)  # first: a second start must not delete the stop file meant for the running one
    if os.path.exists(stop_file):
        os.remove(stop_file)
        log.info("removed the old stop file %s", stop_file)
    if os.name == "nt":  # background mode: low CPU and I/O priority, the recorder (same USB disk) goes first
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00100000)
    gate = Gate(root, Throttle(rate_mbit * 125_000, rate_mbit * 125_000 / 4), PauseRule(max_p99_ms, quiet_s, max_queue),
                stop_file, min_free_gb * 1e9)
    log.info("backfill started, pid %d: %.0f Mbit/s, budget %.0f GB, keep %.0f GB free, pause at p99 > %.0f ms; "
             "stop with: echo > %s", os.getpid(), rate_mbit, budget_gb, min_free_gb, max_p99_ms, stop_file)
    try:
        state = load_state(root)
        clean_tmp(root, state)
        inv = inventory(root, gate)
        waves = make_plan(inv, top, widen)
        for i, w in enumerate(waves, 1):
            zips = sum(sum(inv[s].values()) for s in w)
            log.info("plan: wave %d = %d symbols (%s ... %s), %.0f GB of zips, ~%.0f GB as Parquet", i, len(w),
                     w[0] if w else "-", w[-1] if w else "-", zips / 1e9, zips * 0.65 / 1e9)
        with ThreadPoolExecutor(1) as pool:  # funding is REST at ~1 page/s: it runs beside the downloads
            funding = pool.submit(backfill_funding, root, gate)
            live = _recorded_bounds(root, VENUE)[0]
            if live:  # wave 1 over the recorded months first, so the overlap check (qc) can run early
                since = datetime.fromtimestamp(live / 1000, tz=timezone.utc).strftime("%Y-%m")
                backfill_trades(root, inv, waves[0], gate, state, budget_gb * 1e9 - card_bytes(root),
                                min_free_gb * 1e9, workers=workers, label="trades wave 1 (recorded months)", since=since)
            backfill_mark(root, sorted(inv, key=lambda s: (-sum(inv[s].values()), s)), inv, gate, state)
            funding.result()
        left = budget_gb * 1e9 - card_bytes(root)
        finished = True
        for i, w in enumerate(waves, 1):
            finished, added = backfill_trades(root, inv, w, gate, state, left, min_free_gb * 1e9, workers=workers,
                                              label=f"trades wave {i}")
            left -= added
            if not finished:
                break
        if finished:  # after a budget stop no more trades
            trades_current_month(root, sorted(state.get("trades", {})), gate)
        # mark months Vision had not published when they came up (a day or two after the month ends), then REST again
        backfill_mark(root, sorted(inv, key=lambda s: (-sum(inv[s].values()), s)), inv, gate, state)
        mark_tail(root, gate)
        log.info("backfill done: %.1f GB downloaded, this card uses %.1f GB", gate.downloaded / 1e9,
                 card_bytes(root) / 1e9)
    except Stopped as e:
        log.info("stopped cleanly (%s). Run the same command again to resume.", e)
    except Exception:  # pythonw has no stderr: the traceback must reach the log
        log.exception("backfill failed; finished work is saved, run the same command again to resume")
        raise
    finally:
        log.info("%d pause(s), %.0f min paused in total", gate.rule.pauses, gate.paused_s / 60)
        os.remove(pid_file)
