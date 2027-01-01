"""Every signal that decides more often than once a day, live on desk, the simulated exchange (engine/desk/PROTOCOL.md, TG-80).

    python -m pradolab.xs.deskfast run    --root E:\\tgdata [--desk http://127.0.0.1:8071] [--log-file E:\\tgdata\\logs\\deskfast.log]
    python -m pradolab.xs.deskfast once   --root E:\\tgdata      everything that is due now, then exit
    python -m pradolab.xs.deskfast status --root E:\\tgdata

Needs requirements-ml.txt and, for the release models, websockets. There is no path to a real order: desk has no key.

One code. The trials of intraday, release, learned/sessions, learned/hourly, learned/pooled, learned/release and
learned/combos/hourly run as they stand, on a window of the last weeks that ends now. `swapped` replaces only
- the function that PRICES a trial's orders or weights: it hands them over instead, and the last row is the decision;
- `core.walk_forward`, by `Models`: it reads the model that is valid now, which the original has fitted on all rows since 2020.

The data. The stored minutes, rates and positioning values end where somebody last updated them. `Tail` copies the last LOOKBACK
days into ROOT/desk/fast/, a folder laid out like the data root, and goes on from there by REST, so the loaders of the
backtest read it. Nothing outside that folder is written. For a training `Joined` reads the store and then the tail.

The clock (UTC, the exchange's, a full hour is H):
- every 5 minutes: BTC's and ETH's last candles, CANDLE_MS after they closed (Binance corrects a mark candle for a few
  seconds). Every rule of the minute grids decides at such a time. Two-sided orders go out STRADDLE_MS before a release:
  their range lacks those seconds, but they are in the market when the number comes.
- H + 8 s, every 4 hours from 01:00 on: marks and positioning data of the coins of the day.
- H + 170 s: BTC's and ETH's candles, rates and positioning data of H (out after about 2.6 minutes), then all hourly models.
  Their weights go to desk at H:05, when the backtest fills them.
- a release: news_60m of the running paper books writes what its reader saw and when; we read that file (`paper_says`) and ask
  no source ourselves. FOMC decisions are not in it, so only the model without the number trades them.
- 00:40: a child process makes the day's file (universe, regime) from `today.world`; another one refits models that are due,
  every 91 days. Until a new model is there, the old one goes on.

What an account holds:
- A rule with a stop: market order in, stop and target as a one-cancels-other pair, out at its time. The backtest's stop looks at
  the mark, desk's at trades. Sizes are weight x equity / mark, rounded down to the lot.
- A straddle: both ends are stop orders of the same size, so the second one is the stop of the first.
- Everything else goes as target weights. A row equal to the last one sent trades nothing, as in `hourly.book`.
- The hourly books start flat at the first run (`opened`), as the backtest would with no forecast before that hour, and are
  computed from there each time, so an hour that was missed is caught up by the next one. In a replay of 3 to 10 December 2026
  every book and order equalled the backtest's, but for one or two of the 18 coins of hourly_rank: many coins pay the same
  funding, and rounding breaks these ties one way over 7 years and another way over 45 days.
- An order whose time was missed is skipped, an exit never is. What is held is saved before it is sent, and ids are made of
  the time, so a restart repeats nothing.
- Regimes (frozen on 2026-12-26 in card TG-80, before the first decision): NAME@target enters only while phases.detect(..., "market") of
  the last daily close says so, and leaves at the rule's own time. Models are always on.
"""
import argparse
import contextlib
import dataclasses
import functools
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import ROUND_DOWN, ROUND_UP
from logging.handlers import RotatingFileHandler
from urllib.parse import quote

if __name__ == "__main__":  # numpy reserves 28 MB for each thread; the children that compute get their own setting
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..control import background
from ..exec.backends import _to_step, filters_from
from ..macro import expect, live, store
from ..record import futures, metrics
from ..record.futures import MINUTE_MS, REST
from ..record.store import atomic_write
from . import deskrun, intraday, phases, release, signals
from .learned import core, hourly, pooled, sessions
from .learned import release as learned_release
from .learned.combos import hourly as combos
from .panel import DAY_MS, EXCHANGE, DailyPanel

log = logging.getLogger("pradolab.deskfast")

HOUR_MS, FIVE_MS = 60 * MINUTE_MS, 5 * MINUTE_MS
T0 = int(np.datetime64("2020-01-01", "ms").astype(np.int64))  # the first row of every panel: refits are counted from it
LOOKBACK = 45 * DAY_MS  # the longest input: a mean of 30 days over moves of 3 days, and 21 weekdays
AHEAD = 9 * DAY_MS  # the calendar is known: "hours to the next release" looks up to a week ahead
STEP_MS = hourly.STEP * HOUR_MS
CANDLE_MS, STRADDLE_MS, COLLECT_MS, HOURLY_MS, NEWDAY_MS = 3_000, 5_000, 8_000, 170_000, 40 * MINUTE_MS
LATE_MS = 60_000  # a decision later than this is missed
PAUSE_S = 0.2  # between two requests: the recorder shares the line
AT_ONCE = 4  # coins read side by side: one by one, 47 coins took 4 min 20 s, and the hourly models start after 2 min 50 s
GIVE_UP_MS = 95_000  # the paper books stop waiting for a figure after 90 s
STAY = 5  # days a coin's data go on after it left the universe: outcomes run up to 72 hours
LOCK = "desk/fast/runner.lock"
POSITIONING = {"openInterestHist": ({"oi": "sumOpenInterest", "oi_usd": "sumOpenInterestValue"}, 0),
               "topLongShortAccountRatio": ({"top_accounts": "longShortRatio"}, 0),
               "topLongShortPositionRatio": ({"top_positions": "longShortRatio"}, 0),
               "globalLongShortAccountRatio": ({"all_accounts": "longShortRatio"}, 0),
               "takerlongshortRatio": ({"taker_ratio": "buySellRatio"}, FIVE_MS)}  # the daily files stamp it 5 minutes later
TARGET = {**dict.fromkeys(("opening_range", "london_breakout", "intraday_momentum", "news_breakout", "news_follow"), "trend"),
          **dict.fromkeys(("news_fade", "small_surprise_fade"), "neutral"),
          **dict.fromkeys(("overnight_btc", "pre_fomc"), "bull")}
SOURCES = tuple(m.__name__ for m in (core, hourly, pooled, sessions, learned_release, combos, release, intraday))


def text(ms) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ms / 1000))


def stamp(ms) -> str:
    return time.strftime("%Y%m%dT%H%M%S", time.gmtime(ms / 1000))


@functools.cache
def catalogue() -> tuple[signals.Signal, ...]:
    grids = (("fast.sessions", "event", intraday.GRIDS["sessions"]), ("fast.news", "event", intraday.GRIDS["news"]),
             ("fast.release", "event", release.GRID), ("learned.sessions", "event", sessions.GRID),
             ("learned.release", "event", learned_release.GRID), ("learned.hourly", "hour", hourly.GRID),
             ("learned.pooled", "hour", pooled.GRID), ("learned.combos.hourly", "hour", [t for job in combos.GRID for t in job]))
    out = []
    for group, every, grid in grids:
        for family, params, fn in grid:
            s = dataclasses.replace(signals._signal(group, family, params, fn), target=TARGET.get(family), every=every)
            if group == "learned.combos.hourly":  # its whole name is longer than desk allows
                s = dataclasses.replace(s, name=f"{family}:{params['book']},{params['hours']}h,{params['inputs']}", model="xgboost")
            out.append(s)
    return tuple(out)


@contextlib.contextmanager
def swapped(*new):
    """`value` stands at module.name for each (module, name, value), then the original again."""
    old = [(m, name, getattr(m, name)) for m, name, _ in new]
    try:
        for m, name, value in new:
            setattr(m, name, value)
        yield
    finally:
        for m, name, value in old:
            setattr(m, name, value)


HAND_OVER = ((hourly, "book", lambda p, ctx, P, w: (P, w)), (intraday, "evaluate", lambda p, ctx, orders, **cost: orders),
             (sessions, "pool", lambda parts: parts), (release, "evaluate", lambda p, ctx, w, lag, hold, **cost: w))


# --- the data --------------------------------------------------------------------------------------------------------------

class Tail:
    """The minutes, rates and positioning values since `first`, under `dir` in the store's own layout."""

    def __init__(self, root, folder, first: int, get=futures.request_json, pause: float = PAUSE_S):
        self.root, self.dir, self.first, self.pause, self.requests = str(root), str(folder), first, pause, 0

        def counted(url):
            self.requests += 1
            return get(url)
        self.get = counted

    def _end(self, path: str, schema, keys, now: int):
        """The last stored time; a file that is not there yet begins with what the store has."""
        if not os.path.exists(path):
            old = path.replace(self.dir, self.root, 1)
            if not os.path.exists(old):
                return None
            t = pq.read_table(old, filters=[("ts", ">=", self.first), ("ts", "<", now)])
            futures._merge(path, t, keys, schema)
        ts = pq.read_table(path, columns=["ts"])["ts"].to_numpy()
        return int(ts.max()) if len(ts) else None

    def marks(self, symbols, end: int):
        """The minutes that open before `end`; the last ones again, they may have been read too early."""
        for s in symbols:
            last = self._end(futures.mark_path(self.dir, EXCHANGE, s), futures.MARK_SCHEMA, ["ts"], end)
            start = self.first if last is None else max(self.first, last - 4 * MINUTE_MS)
            rows = futures.fetch_mark(s, start, end, self.get, self.pause)
            if rows:
                futures.store_mark(self.dir, EXCHANGE, s, rows)

    def funding(self, now: int):
        """Every coin's settlements, one or two pages an hour."""
        path = os.path.join(futures.futures_dir(self.dir, EXCHANGE), "funding.parquet")
        last = self._end(path, futures.FUNDING_SCHEMA, ["symbol", "ts"], now)
        futures.store_funding(self.dir, EXCHANGE, futures.fetch_funding(
            self.first if last is None else last - HOUR_MS, now, self.get))

    def metrics(self, symbols, now: int) -> int:
        """Open interest and the ratios, as the daily files stamp them. Binance keeps 30 days. Returns the oldest of the coins'
        last snapshots."""
        ends = []
        for s in symbols:
            path = metrics.path(self.dir, s)
            last, rows = self._end(path, metrics.SCHEMA, ["ts"], now), {}
            start = max(self.first if last is None else last - 6 * FIVE_MS, now // FIVE_MS * FIVE_MS - 29 * DAY_MS)
            for a in range(start, now, 500 * FIVE_MS):
                for name, (fields, late) in POSITIONING.items():
                    for r in self.get(f"{REST}/futures/data/{name}?symbol={quote(s)}&period=5m&limit=500&startTime={a - late}"
                                      f"&endTime={min(a + 500 * FIVE_MS, now + 1) - late - 1}"):
                        rows.setdefault(int(r["timestamp"]) + late, {}).update({c: float(r[k]) for c, k in fields.items()})
                    time.sleep(self.pause)
            rows = {t: r for t, r in rows.items() if t >= start}  # the taker ratio also comes with the snapshot before
            if rows:
                futures._merge(path, pa.Table.from_pylist([{"ts": t, **rows[t]} for t in sorted(rows)], metrics.SCHEMA), ["ts"],
                               metrics.SCHEMA)
            ends.append(max((t for t, r in rows.items() if "oi" in r), default=0))
        return min(ends, default=0)

    def calendar(self):
        """The newest snapshot of the macro calendar, where intraday.load looks for it."""
        path = store.latest_path(self.root, "events")
        to = path and path.replace(self.root, self.dir, 1)
        if to and not os.path.exists(to):
            os.makedirs(os.path.dirname(to), exist_ok=True)
            shutil.copyfile(path, to + ".tmp")
            os.replace(to + ".tmp", to)


class Joined:
    """pyarrow.parquet, but a file of the store goes on in the tail where it ends."""

    def __init__(self, root, folder):
        self.root, self.dir = str(root), str(folder)

    def __getattr__(self, name):
        return getattr(pq, name)

    def read_table(self, path, columns=None, filters=None, **kw):
        t, more = pq.read_table(path, columns=columns, filters=filters, **kw), str(path).replace(self.root, self.dir, 1)
        if self.dir in str(path) or not os.path.exists(more):
            return t
        end = int(t["ts"].to_numpy().max()) if len(t) else -1
        return pa.concat_tables([t, pq.read_table(more, columns=columns, filters=[*(filters or ()), ("ts", ">", end)], **kw)])


# --- the models ------------------------------------------------------------------------------------------------------------

class Models:
    """Two stand-ins for core.walk_forward. A model is a file named after the trial that first asks for it, the settings and
    source files that made it, and the grid time from which it is valid."""

    def __init__(self, folder):
        self.dir, self.walk, self.read = str(folder), core.walk_forward, {}
        os.makedirs(self.dir, exist_ok=True)

    def _name(self, name: str, fit) -> str:
        made = repr((core._settings(fit), core.XGB, [core._source(m) for m in SOURCES]))
        return re.sub(r"[^\w+.-]", "_", name) + "-" + hashlib.sha256(made.encode()).hexdigest()[:12] + "-"

    def train(self, name: str, t0: int, step: int, now: int):
        """Fits, with the original, the model that is valid at `now`, on a grid whose row k is at t0 + k * step."""
        def walk_forward(X, y, mask, h, fit, *, first=None, every=None, **kw):
            usual, row, kept = self.walk.__kwdefaults__, (now - t0) // step, []
            first, every = first or usual["first"], every or usual["every"]
            start = first + (row - first) // every * every
            path = os.path.join(self.dir, f"{self._name(name, fit)}{t0 + start * step}.pkl")

            def keep(*data):
                kept.append(fit(*data))
                return kept[-1]
            if not os.path.exists(path):
                data = [a[:start + 1] for a in (X, y, mask)]
                if len(y) == start:  # the data end where the model begins: it needs no row of its own time, `walk` does
                    data = [np.concatenate([a, np.full((1, *a.shape[1:]), v, a.dtype)]) for a, v in zip(data, (0, np.nan, False))]
                if row >= first:
                    self.walk(*data, h, keep, first=start, every=every, **kw)
                if not kept:
                    raise LookupError(f"{name}: not enough history for a model")
                import cloudpickle  # the models are closures; comes with joblib
                atomic_write(path, lambda f: f.write(cloudpickle.dumps(kept[0])))
            return np.full(np.shape(y), np.nan)
        return walk_forward

    def _load(self, path: str):
        if path not in self.read:
            import cloudpickle
            with open(path, "rb") as f:
                self.read[path] = cloudpickle.load(f)
        return self.read[path]

    def serve(self, name: str, times, opened: int):
        """The forecasts of the rows at `times` from `opened` on, each by the newest model that was valid by then."""
        def walk_forward(X, y, mask, h, fit, **kw):
            begin = self._name(name, fit)
            since = sorted(int(f[len(begin):-4]) for f in os.listdir(self.dir) if f.startswith(begin) and f.endswith(".pkl"))
            if not since or since[0] > times[-1]:
                raise LookupError(f"no model for {name} yet")
            out = np.full(np.shape(y), np.nan)
            t, j = np.nonzero(mask & (np.asarray(times) >= opened)[:, None])
            model = np.searchsorted(since, np.asarray(times)[t], "right") - 1
            for k in np.unique(model[model >= 0]):
                own = model == k
                out[t[own], j[own]] = self._load(f"{os.path.join(self.dir, begin)}{since[k]}.pkl")(X[t[own], j[own]])
            return out
        return walk_forward


# --- once a day, in a process of its own --------------------------------------------------------------------------------------

def is_hourly(s) -> bool:
    return s.strategy in ("hourly_direction", "hourly_barrier")


def releases(root, before: int) -> list[dict]:
    """What each US release before that moment said: the rows of release.load."""
    return [e for e in expect.joint(expect.surprises(root)) if T0 <= e["ts"] < before]


def make_day(root, folder, first: int, now: int, world=None) -> str:
    """The day's file: who is in the universe and a member of the pooled model since `first`, the regime, and what the release
    models know about the coins they would trade today."""
    if world is None:
        from .today import world
    p, ctx = world(root, now)
    rows, keep = p.day >= first, p.universe[p.day >= first].any(axis=0) | np.isin(p.symbols, intraday.SYMBOLS)
    member, last = pooled.members(root, p), int(p.day[-1])
    coins, _ = release.pool(p, ctx["ohlcv"]["volume"], np.array([last + DAY_MS // 2]))
    known, col = core.coin_features(p, ctx), {s: j for j, s in enumerate(p.symbols)}
    path = os.path.join(folder, "day.npz")
    atomic_write(path, lambda f: np.savez_compressed(
        f, day=p.day[rows], symbols=np.array(p.symbols)[keep], universe=p.universe[rows][:, keep], member=member[rows][:, keep],
        hole=p.hole[rows], state=phases.detect(p, ctx, signals.DETECTOR)[-1], coins=coins[0],
        **{f"coin_{k}": [known[k][-1, col[s]] if s in col else np.nan for s in coins[0]]
           for k in (*learned_release.MONTH, "volume_30")}))
    return path


def train(root, folder, now: int, sigs, world=None) -> dict:
    """Fit every model that is valid at `now` and not there yet. Returns {signal: error}."""
    if world is None:
        from .today import world
    p, base = world(root, now)
    models, joined, failed, group = Models(os.path.join(folder, "models")), Joined(root, folder), {}, None
    begin, seen = int(p.day[0]), len(releases(root, now))
    for s in sorted((s for s in sigs if s.group.startswith("learned")),
                    key=lambda s: s.group.replace(".combos", "").replace("hourly", "z")):
        if s.group != group:  # what a group keeps in the context goes with it
            group, ctx, q = s.group, {**base, "start": 0, "cost": deskrun.COST, "root": root}, p
        t0, step = (begin + HOUR_MS, HOUR_MS if is_hourly(s) else STEP_MS) if s.every == "hour" else (begin, DAY_MS)
        at, t = now, time.perf_counter()
        try:
            with swapped(*HAND_OVER, (hourly, "pq", joined), (intraday, "pq", joined), (futures, "pq", joined)):
                if group == "learned.sessions":
                    q = minute_panel(begin, int(p.day[-1]) + AHEAD, p.day, p.hole)
                    ctx["intraday"] = ctx.get("intraday") or intraday.load(root, q)
                if group == "learned.release":
                    t0, step, at = 0, 1, seen
                    ctx["release"] = ctx.get("release") or stored_releases(root, p, ctx)
                with swapped((core, "walk_forward", models.train(s.name, t0, step, at))):
                    s.fn(q, ctx, **s.params)
        except Exception as e:
            log.exception("%s: no model", s.name)
            failed[s.name] = repr(e)
        if (took := time.perf_counter() - t) > 1:
            log.info("%s: %.0f s", s.name, took)
    row = (now - begin) // DAY_MS
    due = begin + (core.FIRST + ((row - core.FIRST) // core.EVERY + 1) * core.EVERY) * DAY_MS + HOUR_MS
    more = learned_release.FIRST + ((seen - learned_release.FIRST) // learned_release.EVERY + 1) * learned_release.EVERY
    atomic_write(os.path.join(folder, "trained.json"), lambda f: f.write(json.dumps(
        {"at": now, "due": due, "releases": more, "made_by": made_by(sigs), "failed": failed}).encode()))
    return failed


def made_by(sigs) -> str:
    return hashlib.sha256(repr(([s.name for s in sigs], core.XGB, [core._source(m) for m in SOURCES])).encode()).hexdigest()


def stored_releases(root, p, ctx) -> release.Releases:
    """release.load from its newest cache: the trades of a release that is not in it are not looked for.
    shortcut: the refit after 12 more releases (spring 2027) needs their trades in the store, then a new cache."""
    found = sorted(f for f in os.listdir(os.path.join(root, "xs")) if re.fullmatch(r"releases-2020-01-01-\d{4}-\d\d-\d\d\.npz", f))
    if not found:
        raise LookupError("no stored releases (run: python -m pradolab.xs learned --only release)")
    k = int(np.searchsorted(p.day, int(np.datetime64(found[-1][20:30], "ms").astype(np.int64)), "right"))
    cut = DailyPanel(p.day[:k], p.symbols, p.sector, *(x[:k] for x in (p.close, p.fill, p.fresh, p.funding, p.universe, p.hole)), p.meta)
    with np.load(os.path.join(root, "xs", found[-1])) as z:
        ts, coins = z["ts"], z["coins"]
    mine = release.pool(cut, ctx["ohlcv"]["volume"][:k], ts)[0]
    if not np.array_equal(mine, coins):
        log.warning("%d of %d releases have another pool of coins than their stored prices", (mine != coins).any(axis=1).sum(), len(ts))
    with swapped((release, "pool", lambda p, volume, ts: (coins, np.searchsorted(p.day, ts, "right") - 1))):
        return release.load(root, cut, None)


def minute_panel(first: int, end: int, day=(), hole=()) -> DailyPanel:
    """What the minute rules read of a panel: its days [first, end], and which of them are data holes."""
    days = np.arange(first, end + 1, DAY_MS, dtype=np.int64)
    holes = np.isin(days, np.asarray(day)[np.asarray(hole, bool)])
    return DailyPanel(days, [], [], *[np.zeros((len(days), 0))] * 5, holes, {"lag_min": 60})


# --- the release the paper books read ------------------------------------------------------------------------------------------

def paper_says(root, ts: int) -> dict | None:
    """What the reader of newsbooks.py saw at the release of `ts`, from the log of news_60m; None: nothing yet."""
    try:
        with open(os.path.join(root, "paper", "books", "news_60m", "events.jsonl"), "rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - 65_536))
            for line in reversed(f.read().splitlines()):
                if b'"release"' in line:
                    with contextlib.suppress(ValueError):  # a line that is still being written
                        r = json.loads(line)
                        if r.get("type") == "release" and r["release"] == ts:
                            return r
    except FileNotFoundError:
        pass
    return None


class Listener(threading.Thread):
    """The trades of `coins` from desk's websocket, for the flow and the first move after a release."""

    def __init__(self, url: str, coins):
        super().__init__(daemon=True, name="trades")
        self.url, self.coins, self.rows, self.stop = re.sub("^http", "ws", url) + "/ws", list(coins), {c: [] for c in coins}, False
        self.start()

    def run(self):
        try:
            from websockets.sync.client import connect
            with connect(self.url, max_size=None) as ws:
                ws.send(json.dumps({"symbols": self.coins, "channels": ["trade"]}))
                while not self.stop:
                    with contextlib.suppress(TimeoutError):
                        r = json.loads(ws.recv(timeout=1))
                        if r.get("channel") == "trade" and r["symbol"] in self.rows:
                            self.rows[r["symbol"]].append((r["time"], r["price"], r["qty"], r["buyer_maker"]))
        except Exception:
            log.exception("no trades from desk: the release models see the marks alone")

    def trades(self) -> dict[str, dict]:
        out = {}
        for s, rows in self.rows.items():
            if rows := sorted(rows[:]):
                out[s] = dict(zip(("ts", "price", "qty", "is_sell"), map(np.array, zip(*rows))))
        return out


# --- the runner ---------------------------------------------------------------------------------------------------------------

def spawn(root, folder, cmd: str):
    env = os.environ | {k: "2" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    with open(os.path.join(folder, f"{cmd}.log"), "ab") as f:
        return subprocess.Popen([sys.executable, "-m", "pradolab.xs.deskfast", cmd, "--root", str(root)], stdout=f, stderr=f,
                                stdin=subprocess.DEVNULL, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


STARTED = time.time() * 1000 - time.monotonic() * 1000


def steady() -> float:
    """This PC's time in ms, without the steps Windows corrects the wall clock with: it loses 3.7 s a day and gets them back at once,
    and until the next measurement of the offset a decision came that much too early (TG-107)."""
    return time.monotonic() * 1000 + STARTED


class Runner:
    """`get`, `clock`, `sleep`, `spawn` and `listen` are replaced in the tests. `clock` is this PC's; `self.now` the exchange's."""

    def __init__(self, root, desk, sigs=None, folder=None, get=futures.request_json, clock=steady, sleep=time.sleep,
                 spawn=spawn, listen=Listener, pause: float = PAUSE_S):
        self.root, self.desk, self.sigs = str(root), desk, sigs or catalogue()
        self.dir = str(folder or os.path.join(root, "desk", "fast"))
        self.clock, self.sleep, self.spawn, self.listen, self.offset = clock, sleep, spawn, listen, 0.0
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "state.json")
        try:
            with open(self.path, encoding="utf-8") as f:
                self.s = json.load(f)
        except FileNotFoundError:
            self.s = {"opened": self.now() // HOUR_MS * HOUR_MS, "held": {}, "rows": {}, "last": {}, "errors": {}}
        self.tail = Tail(root, self.dir, self.s["opened"] // DAY_MS * DAY_MS - LOOKBACK, get, pause)
        self.models = Models(os.path.join(self.dir, "models"))
        self.child, self.tried, self.ready, self.trades = None, {}, False, None
        self.day, self.made, self.complete = None, None, set()
        self.save()

    def now(self) -> int:
        return int(self.clock() + self.offset)

    def measure(self):
        with contextlib.suppress(Exception):
            self.offset = live.offset_ms(lambda: self.tail.get(REST + "/fapi/v1/time"), 3, self.clock)

    def save(self):
        atomic_write(self.path, lambda f: f.write(json.dumps(self.s).encode()))

    def wait(self, until: int):
        while (left := (until - self.now()) / 1000) > 0:
            self.sleep(min(left, 60))

    def failed(self, what: str, e: Exception):
        """Logged in full the first time, in a line while it repeats."""
        log.error("%s: %r", what, e, exc_info=self.s["errors"].get(what, [None])[0] != repr(e))
        self.s["errors"][what] = [repr(e), self.now()]

    def fine(self, what: str):
        self.s["errors"].pop(what, None)

    # --- the day ----------------------------------------------------------------------------------------------------------
    def load_day(self) -> bool:
        path = os.path.join(self.dir, "day.npz")
        if not os.path.exists(path) or os.path.getmtime(path) == self.made:
            return False
        with np.load(path) as z:
            self.day = dict(z)
        self.made = os.path.getmtime(path)
        return True

    def state(self) -> float:
        return float(self.day["state"]) if self.day else math.nan

    def coins(self, of: str, rows: int) -> list[str]:
        """Those that were `of` this kind on one of the last `rows` days (0: of all)."""
        return self.day["symbols"][self.day[of][-rows:].any(axis=0)].tolist()

    def trained(self) -> dict:
        try:
            with open(os.path.join(self.dir, "trained.json"), encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def children(self, wait: bool = False):
        """The day's file and the models, one process after the other, tried again every hour."""
        now = self.now()
        today = now // DAY_MS * DAY_MS
        while True:
            if self.child:
                name, process = self.child
                if process.poll() is None and not wait:
                    return
                if code := process.wait():
                    log.error("%s failed (%d), next try in an hour; see %s.log", name, code, os.path.join(self.dir, name))
                self.child = None
            if self.load_day():
                log.info("the day of %s: %d coins, regime %s", text(self.day["day"][-1])[:10], len(self.coins("universe", 1)),
                         phases.NAMES.get(self.state(), "unknown"))
                self.guarded("the data of all coins", self.collect, now // HOUR_MS * HOUR_MS)
            old, t = self.day is None or (self.day["day"][-1] < today and now >= today + NEWDAY_MS), self.trained()
            todo = "day" if old else "train" if (
                t.get("made_by") != made_by(self.sigs) or now >= t["due"] or len(releases(self.root, now)) >= t["releases"]) else None
            if todo is None or now < self.tried.get(todo, 0) + HOUR_MS:
                return
            self.tried[todo] = now
            self.child = todo, self.spawn(self.root, self.dir, todo)

    def guarded(self, what: str, fn, *args):
        try:
            fn(*args)
            self.fine(what)
        except Exception as e:
            self.failed(what, e)

    # --- desk -------------------------------------------------------------------------------------------------------------
    def send(self, batch: list[dict]):
        for i in range(0, len(batch), deskrun.BATCH):
            got = self.desk.call("POST", "/targets", {"batch": batch[i:i + deskrun.BATCH]})
            for r in got["rejected"]:
                log.error("desk rejected %s: %s", r["account"], r["error"])
            for b in batch[i:i + deskrun.BATCH]:
                if b["account"] in {*got["accepted"], *got["duplicate"]}:
                    self.s["last"][b["account"]] = b["decided_ms"]
                    if not b["hold"]:
                        self.s["rows"][b["account"]] = b["weights"]
        self.save()

    def target(self, account: str, at: int, tag: str = "", hold: bool = False, active: bool = True, weights=None) -> dict:
        state = self.state()
        return {"account": account, "id": stamp(at) + tag, "decided_ms": at, "weights": weights or {}, "hold": hold,
                "state": None if math.isnan(state) else int(state), "active": active}

    def held(self, account: str) -> dict[str, float]:
        """The weights of the orders an account is in."""
        out = {}
        for r in self.s["held"].get(account, ()):
            out[r["symbol"]] = out.get(r["symbol"], 0.0) + r["side"] * r["weight"]
        return {s: w for s, w in out.items() if w}

    def enter(self, sig, rows: list[dict], at: int):
        """`rows` {"symbol", "side", "weight", "end", "lo", "hi", "reward", "price"}: at the market now, or two-sided (side 0)."""
        for account, regime in sig.accounts().items():
            if regime and self.state() not in signals.REGIMES[regime]:
                self.send([self.target(account, at, hold=True, active=False)])
                continue
            mine = [{**r, "at": at} for r in rows]
            stops = any(math.isfinite(r["lo"]) or math.isfinite(r["hi"]) for r in rows)
            if stops:
                self.size(account, mine)
            self.s["held"].setdefault(account, []).extend(mine)
            self.save()  # before it is sent: whatever happens now, the exit will come
            if not stops:
                self.send([self.target(account, at, "-in", weights=self.held(account))])
                continue
            for r in mine:
                key = f"{stamp(at)}-{r['symbol']}"
                if r["side"]:
                    self.order(account, f"{key}-in", r, r["side"], "MARKET")
                else:
                    self.order(account, f"{key}-up", r, 1, "STOP_MARKET", r["hi"], expires_ms=r["end"])
                    self.order(account, f"{key}-down", r, -1, "STOP_MARKET", r["lo"], expires_ms=r["end"])
            self.s["last"][account] = at
            self.protect(account, mine)
            log.info("%s: in %s", account, [(r["symbol"], r["side"], r["qty"]) for r in mine])

    @functools.cached_property
    def rules(self) -> dict:
        """{SYMBOL: (lot step, tick)}"""
        return filters_from(self.tail.get(REST + "/fapi/v1/exchangeInfo"))

    def size(self, account: str, rows):
        equity = self.desk.call("GET", "/accounts/" + quote(account, safe=""))["equity"]
        for r in rows:  # at the last candle's close: desk has marks only of the coins it follows already
            r["qty"] = float(_to_step(r["weight"] * equity / r["price"], self.rules[r["symbol"]][0], ROUND_DOWN))

    def order(self, account: str, oid: str, r: dict, side: int, kind: str, stop=None, **more):
        if not r["qty"]:
            return
        if stop is not None:  # the first tick at which the backtest's level is reached
            up = (side > 0) == (kind == "STOP_MARKET")
            more["stop_price"] = float(_to_step(stop, self.rules[r["symbol"]][1], ROUND_UP if up else ROUND_DOWN))
        try:
            self.desk.call("POST", "/orders", {"account": account, "id": oid, "symbol": r["symbol"], "type": kind,
                                               "side": "BUY" if side > 0 else "SELL", "quantity": r["qty"], "decided_ms": r["at"], **more})
        except RuntimeError as e:  # refused: the others of this rule go on
            log.error("%s %s: %s", account, oid, e)

    def protect(self, account: str, rows):
        """The stop and the target of positions that were entered at the market. Again after a restart: the ids are the same."""
        for r in (r for r in rows if r["side"] and r["qty"]):
            key, stop = f"{stamp(r['at'])}-{r['symbol']}", r["lo"] if r["side"] > 0 else r["hi"]
            pair = {"reduce_only": True, "expires_ms": r["end"], "group_id": key}
            self.order(account, f"{key}-stop", r, -r["side"], "STOP_MARKET", stop, **pair)
            for _ in range(20):  # both reach the exchange a moment later
                a = self.desk.call("GET", "/accounts/" + quote(account, safe=""))
                held = [x for x in a["positions"] if x["symbol"] == r["symbol"]]
                mine = [o["status"].upper() for o in a["orders"] if o["id"] == f"{key}-stop"]
                if held and mine != ["SENT"]:
                    break
                self.sleep(0.25)
            else:
                log.warning("%s: no position in %s, refused or out already", account, r["symbol"])
                continue
            if math.isfinite(r["reward"]):
                target = held[0]["entry"] + r["reward"] * (held[0]["entry"] - stop)
                self.order(account, f"{key}-target", r, -r["side"], "TAKE_PROFIT_MARKET", target, **pair)
            if not mine:
                log.warning("%s: %s is beyond its stop already, out at the market", account, r["symbol"])
                self.order(account, f"{key}-out", r, -r["side"], "MARKET", reduce_only=True)

    def next_exit(self) -> float:
        return min((r["end"] for rows in self.s["held"].values() for r in rows), default=math.inf)

    def leave(self, now: int):
        """Close what has reached its time, however late."""
        for account, rows in list(self.s["held"].items()):
            over = [r["end"] for r in rows if r["end"] <= now]
            if not over:
                continue
            try:
                self.s["held"][account] = [r for r in rows if r["end"] > now]
                self.send([self.target(account, max(over), "-out", weights=self.held(account))])
                if not self.s["held"][account]:
                    del self.s["held"][account]
                self.fine(f"the exit of {account}")
            except Exception as e:  # it stays in the list and is tried again
                self.s["held"][account] = rows
                self.failed(f"the exit of {account}", e)
        self.save()

    # --- the minute rules --------------------------------------------------------------------------------------------------
    def minutes(self, m: int, early: bool = False):
        """The orders that start at minute `m`, of every rule. `early`: only the two-sided ones, before it begins."""
        self.tail.marks(intraday.SYMBOLS, m)
        self.tail.calendar()
        day = self.day or {"day": (), "hole": ()}
        p = minute_panel(self.tail.first, m // DAY_MS * DAY_MS + AHEAD, day["day"], day["hole"])
        x = intraday.load(self.tail.dir, p)
        k, ctx = (m - x.t0) // MINUTE_MS, {"intraday": x, "start": 0, "cost": deskrun.COST, "root": self.tail.dir}
        if not all(math.isfinite(x.bars[s]["close"][k - 1]) for s in intraday.SYMBOLS):
            raise LookupError(f"no candle for the minute before {text(m)}")
        for sig in self.sigs:
            if sig.group not in ("fast.sessions", "fast.news", "learned.sessions"):
                continue
            try:
                with swapped(*HAND_OVER, (core, "walk_forward", self.models.serve(sig.name, p.day, self.tail.first))):
                    parts = sig.fn(p, ctx, **sig.params)
                parts = parts if isinstance(parts, list) else [parts]
                rows = [{"symbol": s, "side": od.side or 0, "weight": intraday.WEIGHT / len(parts), "end": x.t0 + od.end * MINUTE_MS,
                         "lo": float(od.lo), "hi": float(od.hi), "reward": od.reward, "price": float(x.bars[s]["close"][k - 1])}
                        for orders in parts for s, todo in orders.items() for od in todo
                        if od.start == k and (od.side is None) == early]
                if rows:
                    self.enter(sig, rows, m)
                self.fine(sig.name)
            except Exception as e:
                self.failed(sig.name, e)
        self.save()

    # --- the hourly models -------------------------------------------------------------------------------------------------
    def collect(self, h: int):
        """Marks up to the full hour `h` and positioning data for all coins of the 4-hourly models, those that left the universe
        inside the window too: the past days of a rank need them."""
        if self.day is None:
            raise LookupError("no day file yet")
        day, inside, members, todo = self.day["day"], self.day["universe"], set(self.coins("member", 0)), []
        for s, was in zip(self.day["symbols"].tolist(), inside.T):
            if not was.any():
                continue
            end = min(h, int(day[np.flatnonzero(was)[-1]]) + (STAY + 1) * DAY_MS)
            if end < h and s in self.complete:
                continue
            todo.append((s, end))

        def read(s, end):
            self.tail.marks([s], end)
            if s in members:
                self.tail.metrics([s], end - 1)
        with ThreadPoolExecutor(AT_ONCE) as pool:
            for s, done in [(s, pool.submit(read, s, end)) for s, end in todo]:
                try:
                    done.result()
                    self.complete.add(s)
                    self.fine(f"the data of {s}")
                except Exception as e:  # not fresh, so not in the universe of this row
                    self.failed(f"the data of {s}", e)

    def hourly(self, h: int, wait: bool = True):
        """Decide at the full hour `h` and send at h + 5 minutes."""
        self.measure()
        self.tail.marks(intraday.SYMBOLS, self.now() // MINUTE_MS * MINUTE_MS)
        self.tail.funding(self.now())
        while self.tail.metrics(intraday.SYMBOLS, self.now()) < h:
            if not wait or self.now() > h + hourly.LAG_MS - 45_000:
                log.warning("the positioning data of %s are not out, the ones before are used", text(h))
                break
            self.sleep(15)
        batch = self.decide(h)
        if wait:
            self.wait(h + hourly.LAG_MS)
        self.send(batch)
        trades = [b["account"] for b in batch if not b["hold"]]
        log.info("%s: %d books, %d trade, sent %.1f s after the backtest's fill", text(h), len(batch), len(trades),
                 (self.now() - h - hourly.LAG_MS) / 1000)

    def window(self, h: int) -> tuple[DailyPanel, np.ndarray]:
        """A panel whose grid ends at the hour `h` (hourly.load reads its first and last day), and the pooled model's members."""
        d, days = self.day, np.arange(self.tail.first, h - HOUR_MS + 1, DAY_MS, dtype=np.int64)
        row = np.minimum(np.searchsorted(d["day"], days), len(d["day"]) - 1)  # a day without a file: the coins of the last one
        row = np.r_[row, row[-1]]
        names, none = d["symbols"].tolist(), np.zeros((len(row), 0))
        known = [os.path.exists(futures.mark_path(self.tail.dir, EXCHANGE, s)) for s in names]  # else one coin stops all books
        return DailyPanel(np.r_[days, h - HOUR_MS], names, [""] * len(names), *[none] * 4, d["universe"][row] & known, d["hole"][row],
                          {"lag_min": 60}), d["member"][row]

    def decide(self, h: int) -> list[dict]:
        """The targets of every hourly book at `h`."""
        if self.day is None:
            raise LookupError("no day file yet")
        p, member = self.window(h)
        ctx, batch = {"root": self.tail.dir, "start": 0, "cost": deskrun.COST}, []
        for sig in (s for s in self.sigs if s.every == "hour"):
            step = HOUR_MS if is_hourly(sig) else STEP_MS
            if (h - HOUR_MS) % step:
                continue
            times = np.arange(p.day[0] + HOUR_MS, h + 1, step)
            try:
                with swapped(*HAND_OVER, (pooled, "members", lambda root, p: member),
                             (core, "walk_forward", self.models.serve(sig.name, times, self.s["opened"]))):
                    P, w = sig.fn(p, ctx, **sig.params)
                row = {s: float(v) for s, v in zip(P.symbols, w[-1]) if v}
                for account in sig.accounts():
                    hold = bool(P.hole[-1]) or row == self.s["rows"].get(account, {})
                    batch.append(self.target(account, h, hold=hold, weights={} if hold else row))
                self.fine(sig.name)
            except Exception as e:
                self.failed(sig.name, e)
        return batch

    # --- a US release ------------------------------------------------------------------------------------------------------
    def prepare(self, ts: int):
        """A minute before: the marks and positioning data the models want, and desk's trades from now on."""
        if self.day is None:
            raise LookupError("no day file yet")
        coins = [s for s in self.day["coins"].tolist() if s]
        self.trades = self.listen(self.desk.url, coins)
        self.tail.metrics(intraday.SYMBOLS, self.now())
        self.tail.marks(coins, self.now() // MINUTE_MS * MINUTE_MS)

    def release(self, ts: int):
        """Each release rule once: `lag` seconds after the release, or when the paper books' reader knows the number."""
        todo, told = [s for s in self.sigs if s.group in ("fast.release", "learned.release")], None
        while todo and self.now() < ts + GIVE_UP_MS:
            told = told or paper_says(self.root, ts)
            due = [s for s in todo if self.now() >= ts + 1000 * s.params["lag"] and (told or not s.params.get("number", True))]
            if due:
                x = self.live_release(ts, told, max(s.params["lag"] for s in due))
            for sig in due:
                todo.remove(sig)
                try:
                    self.follow_release(sig, x, ts)
                    self.fine(sig.name)
                except Exception as e:
                    self.failed(sig.name, e)
            self.sleep(0.1)
        if self.trades:
            self.trades.stop, self.trades = True, None
        log.info("release of %s: %s, %d rules without a number", text(ts), told and {k: told[k] for k in ("score", "decided_s")}, len(todo))

    def live_release(self, ts: int, told: dict | None, lag: int) -> release.Releases:
        """The rows of release.Releases for the release before and this one, as far as it is known now."""
        coins = self.day["coins"] if self.day else np.array([*intraday.SYMBOLS, *[""] * (release.COINS - 2)])
        got, before = self.trades.trades() if self.trades else {}, releases(self.root, ts)
        if lag >= 60 and "BTCUSDT" not in got:  # the move since the release from the marks then, as in the backtest
            self.tail.marks([s for s in coins if s], ts + 2 * MINUTE_MS)
        kinds = next((e["kinds"] for e in releases(self.root, ts + 1) if e["ts"] == ts), [])
        info = {"ts": ts, "kinds": kinds, "z": {}, "surprise": {}, "score": math.nan, "rate_change": None}
        if told:
            info |= {"z": told["z"], "score": told["score"],
                     "surprise": {k: v - told["expected"][k] for k, v in told["figures"].items()}}
        when, shape = np.array([before[-1]["ts"], ts]), (2, len(coins))
        x = release.Releases(when, [before[-1], info], np.array([coins, coins]), np.zeros(2, np.int64),
                             np.full((*shape, len(release.AT), 3), np.nan), np.full((*shape, len(release.LAGS), 2), np.nan),
                             np.full((*shape, release.AFTER + 1), np.nan), np.full((*shape, 4), np.nan),
                             release._read_crowd(self.tail.dir, when))
        for j, s in enumerate(coins):
            if s:
                x.opens[:, j], x.past[:, j] = release._read_marks(self.tail.dir, str(s), when)
            if s in got:
                x.quote[1, j] = release.quotes(got[s], ts + np.array(release.AT))
                x.flow[1, j] = [release._flow(got[s], ts, ts + k * 1000 - release.ORDER_MS) for k in release.LAGS]
        return x

    def follow_release(self, sig, x, ts: int):
        n = len(releases(self.root, ts))  # the row of this release: the models count releases
        day = self.day or {}
        p = DailyPanel(np.array([ts // DAY_MS * DAY_MS]), x.coins[1].tolist(), [""] * x.coins.shape[1],
                       *[np.zeros((1, x.coins.shape[1]))] * 5, np.zeros(1, bool), {"lag_min": 60})
        ctx = {"release": x, "root": self.tail.dir, "cost": deskrun.COST, "start": 0,
               "coin_features": {k[5:]: v[None] for k, v in day.items() if k.startswith("coin_")}}
        with swapped(*HAND_OVER, (core, "walk_forward", self.models.serve(sig.name, np.array([n - 1, n]), n))):
            w = sig.fn(p, ctx, **sig.params)[1]
        at = self.now()
        rows = [{"symbol": str(s), "side": int(np.sign(v)), "weight": abs(float(v)), "lo": -math.inf, "hi": math.inf, "reward": math.inf,
                 "end": at + sig.params.get("hold", learned_release.HOLD) * MINUTE_MS} for s, v in zip(x.coins[1], w) if v]
        if rows:
            self.enter(sig, rows, at)

    # --- the clock ----------------------------------------------------------------------------------------------------------
    def jobs(self, after: int, until: int) -> list[tuple]:
        """(time, order, what, function, its moment) of everything due in (after, until]."""
        events = {r["ts"]: r["kind"] for r in store.load(self.root) if r["exact"] and after - HOUR_MS < r["ts"] < until + HOUR_MS}
        figures = {r["ts"] for r in store.load(self.root) if r["country"] == "US" and r["kind"] in live.KINDS}
        out = []
        for m in range(after // FIVE_MS * FIVE_MS, until + 2 * FIVE_MS, FIVE_MS):
            out.append((m + CANDLE_MS, 1, "the minute rules", self.minutes, m))
            if m % HOUR_MS == 0:
                out.append((m + HOURLY_MS, 3, "the hourly models", self.hourly, m))
                if (m - HOUR_MS) % STEP_MS == 0:
                    out.append((m + COLLECT_MS, 2, "the data of all coins", self.collect, m))
        for ts in events:
            if events[ts] in intraday.NEWS:
                out.append((ts - STRADDLE_MS, 0, "the straddles", functools.partial(self.minutes, early=True), ts))
            if ts in figures:
                out += [(ts - 60_000, 0, "before the release", self.prepare, ts), (ts + CANDLE_MS + 1, 2, "the release", self.release, ts)]
        return sorted((j for j in out if after < j[0] <= until), key=lambda j: j[:2])

    def begin(self):
        """Accounts, and what a restart finds: orders that ran out while nobody looked, positions without a stop."""
        self.measure()
        deskrun.register(self.desk, self.sigs)
        self.leave(self.now())
        for account, rows in self.s["held"].items():
            self.guarded(f"the stops of {account}", self.protect, account, [r for r in rows if "qty" in r])
        self.ready = True

    def step(self, after: int) -> int:
        """Wait for the next job after that time and do it; returns its time."""
        if not self.ready:
            self.guarded("desk", self.begin)
        self.guarded("the child process", self.children)
        t, _, what, fn, m = self.jobs(after, after + HOUR_MS)[0]
        if (out := self.next_exit()) <= t:
            self.wait(out)
            self.leave(self.now())
            if self.next_exit() <= self.now():  # desk is not there: once in a while is enough
                self.sleep(5)
            return after
        self.wait(t)
        if self.now() - t > LATE_MS:
            missed = self.jobs(after, self.now() - LATE_MS)
            log.warning("late or asleep since %s: %d decision times missed", text(t), len(missed))
            return self.now() - LATE_MS
        self.guarded(what, fn, m)
        return t

    def once(self):
        """The day and the models if they are due, then the last full hour and the last five minutes."""
        self.begin()
        self.children(wait=True)
        self.children(wait=True)
        now = self.now()
        self.guarded("the minute rules", self.minutes, now // FIVE_MS * FIVE_MS)
        self.guarded("the hourly models", self.hourly, now // HOUR_MS * HOUR_MS, False)
        self.save()


# --- the command line -----------------------------------------------------------------------------------------------------------

def run(root, desk, once: bool = False) -> int:
    held = deskrun.lock(root, LOCK)
    if held is None:
        log.error("another deskfast is already running on %s, exiting", root)
        return 1
    with held:
        r = Runner(root, desk)
        log.info("%d signals on %d accounts of %s, books opened %s", len(r.sigs), sum(len(s.accounts()) for s in r.sigs), desk.url,
                 text(r.s["opened"]))
        if once:
            r.once()
            return 0
        after = r.now()
        try:
            while True:
                try:
                    after = r.step(after)
                except Exception:
                    log.exception("this step failed")
                    time.sleep(5)
        except KeyboardInterrupt:
            return 0


def status(root, desk):
    held, folder = deskrun.lock(root, LOCK), os.path.join(root, "desk", "fast")
    if held:
        held.close()
    print("runner: " + ("NOT running" if held else "running"))
    try:
        with open(os.path.join(folder, "state.json"), encoding="utf-8") as f:
            s = json.load(f)
    except FileNotFoundError:
        return print(f"never ran under {folder}")
    print(f"books opened {text(s['opened'])}, last decision {text(max(s['last'].values(), default=0))}, "
          f"in {sum(map(len, s['held'].values()))} timed positions of {len(s['held'])} accounts")
    with contextlib.suppress(FileNotFoundError), open(os.path.join(folder, "trained.json"), encoding="utf-8") as f:
        t = json.load(f)
        print(f"models of {text(t['at'])}, next refit {text(t['due'])}, {len(t['failed'])} failed")
    for what, (error, at) in s["errors"].items():
        print(f"  {text(at)}  {what}: {error}")
    try:
        rows = {a["name"] for a in desk.call("GET", "/accounts")}
    except (OSError, RuntimeError) as e:
        return print(f"desk: no answer from {desk.url} ({e})")
    mine = [a for x in catalogue() for a in x.accounts()]
    print(f"desk: {sum(a in rows for a in mine)} of {len(mine)} accounts")


def main():
    ap = argparse.ArgumentParser(prog="pradolab.xs.deskfast")
    ap.add_argument("cmd", choices=("run", "once", "status", "day", "train"), help="day, train: the child processes of `run`")
    ap.add_argument("--root", required=True)
    ap.add_argument("--desk", default=deskrun.DESK)
    ap.add_argument("--log-file")
    args = ap.parse_args()
    if args.cmd == "status":
        return status(args.root, deskrun.Desk(args.desk))
    handlers = [logging.StreamHandler()] if sys.stderr is not None else []  # None under pythonw.exe
    if args.log_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_file)), exist_ok=True)
        handlers.append(RotatingFileHandler(args.log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    background()
    folder, now = os.path.join(args.root, "desk", "fast"), int(time.time() * 1000)
    if args.cmd in ("day", "train"):
        with open(os.path.join(folder, "state.json"), encoding="utf-8") as f:
            first = json.load(f)["opened"] // DAY_MS * DAY_MS - LOOKBACK
        if args.cmd == "day":
            make_day(args.root, folder, first, now)
        else:
            train(args.root, folder, now, catalogue())
        return 0
    return run(args.root, deskrun.Desk(args.desk), args.cmd == "once")


if __name__ == "__main__":
    sys.exit(main())
