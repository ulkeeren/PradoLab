"""Paper books: the daily trend and mean-reversion strategies traded around the clock on paper accounts (TG-58).

    python -m pradolab.xs books run    --root E:\\tgdata [--once] [--log-file E:\\tgdata\\logs\\paper-books.log]
    python -m pradolab.xs books status --root E:\\tgdata

Three independent books (`BOOKS`), each a `paper.core.Paper` of 10,000 USDT, run to compare live paper with the
backtest. There is no path to a real order: the only requests are public GETs, without a key.

- Data: REST once a minute, no websocket (the trade recorder shares the line). One premiumIndex call marks every held
  coin through `Paper.on_mark`, which settles funding and liquidations.
- Decision: as in `lab.evaluate`, on the close of 00:00 UTC, traded at 01:00 UTC. Later in the day if the PC was off at
  01:00 (`late_min` says how late); a day missed completely is skipped. Without a usable panel nothing trades and the
  day is tried again every `RETRY_MS`.
- Trades: target = weight x equity / mark, rounded down to the lot step; a change under the symbol's minimum notional is
  skipped, closing to zero never is. Reductions go first, all as market orders against a fresh 100-level book, one
  snapshot per symbol for the three books. A rejected order waits for the next day.
- Downtime: settlements missed are charged at their real rates (/fapi/v1/fundingRate) before the first new mark.
  shortcut: liquidation is checked at the marks of those settlements and at the new mark, not on the path between
  them; replay the 1-minute marks if a book ever runs near its liquidation price (they run at a gross of about 1).
- A coin that left premiumIndex is closed at its last mark on the next tick; one that only stopped trading (Binance
  keeps a frozen mark for it) at the next decision, which reads exchangeInfo.

Two more accounts (`NEWS`) trade the US releases the moment their figures are out: newsbooks.py. While they wait for
one, at most a minute and a half, the other books stand still.

Files in ROOT/paper/books/<name>/: state.json, fills.jsonl, events.jsonl, equity.jsonl (hourly and after a rebalance).
A tick changes memory only, then `Book.commit` appends the log rows and replaces state.json, in that order. A rebalance
is one commit: a power cut anywhere before the state is replaced leaves the book as it was before the rebalance, and the
next start drops the log rows the state does not know (`seq`) and decides the day again. Any exception takes the same
way: the book goes back to its last saved state.
"""
import functools
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone
from decimal import ROUND_DOWN, Decimal
from logging.handlers import RotatingFileHandler
from urllib.parse import quote

import numpy as np

from ..exec.backends import _to_step, filters_from
from ..paper.core import Paper, Reject, new_state
from ..paper.server import _rows, now_ms
from ..record.futures import MINUTE_MS, REST, load_brackets, request_json
from ..record.store import atomic_write
from . import lab, release, strategies
from . import sectors as sec
from .panel import DAY_MS, EXCHANGE

log = logging.getLogger("pradolab.books")

BOOKS = {"trend": (strategies.tsmom, {"lookback": 30}),
         "reversal": (strategies.reversal, {"lookback": 1, "by_sector": True}),
         "residual_mr": (strategies.residual_mr, {"window": 90, "entry": 1.25})}
NEWS = {"news_60m": (release.surprise, {"hold": 60}), "news_5m": (release.surprise, {"hold": 5})}  # newsbooks.py
BALANCE = 10_000.0
LEVERAGE = 3  # a third of Binance's coins do not allow the core's default of 20x; the books need about 1x
HOUR_MS = 3_600_000
LAG_MS = 60 * MINUTE_MS  # signal at midnight, trade at 01:00 (the panel's lag_min)
RETRY_MS = 10 * MINUTE_MS  # after a failed decision
GAP_MS = 5 * MINUTE_MS  # a rate seen this long before a settlement is no longer close to the real one
PUBLISH_MS = 2 * MINUTE_MS  # a settlement (on the full hour) is in /fapi/v1/fundingRate by then
SAVE_MS = 5 * MINUTE_MS  # marks alone are saved this often; anything that changes the account at once
LOGS = ("fills.jsonl", "events.jsonl", "equity.jsonl")


class Stopped(Exception):
    """This book needs a human; the others go on."""


class Snapshot:
    """The public market data of one tick, each URL fetched at most once."""

    def __init__(self, get):
        self._get = functools.cache(lambda path: get(REST + path))
        self.marks = {r["symbol"]: (float(r["markPrice"]), float(r["lastFundingRate"] or 0), int(r["nextFundingTime"]))
                      for r in self._get("/fapi/v1/premiumIndex") if float(r["markPrice"]) > 0}
        if "BTCUSDT" not in self.marks:  # a broken answer must not look like every coin was delisted
            raise ValueError("premiumIndex has no BTCUSDT")

    @functools.cached_property
    def rules(self) -> dict:
        """{SYMBOL: (lot step, minimum notional)} of the symbols that trade."""
        live = [s for s in self._get("/fapi/v1/exchangeInfo")["symbols"] if s["status"] == "TRADING"]
        least = {s["symbol"]: float(f["notional"]) for s in live for f in s["filters"]
                 if f["filterType"] == "MIN_NOTIONAL"}
        rules = {s: (step, least.get(s, 0.0)) for s, (step, _) in filters_from({"symbols": live}).items()}
        if "BTCUSDT" not in rules:
            raise ValueError("exchangeInfo has no trading BTCUSDT")
        return rules

    def depth(self, sym: str) -> dict:
        """A new copy each time: `Paper.place` consumes the levels."""
        d = self._get(f"/fapi/v1/depth?symbol={quote(sym)}&limit=100")
        return {k: [[float(p), float(q)] for p, q in d[k]] for k in ("bids", "asks")}

    def funding(self, sym: str, start: int) -> list[tuple]:
        """[(settlement time, rate, mark or None)] from `start` on, oldest first. fundingTime is a few ms late.
        shortcut: the first 1000 settlements (41 days at one an hour); page like fetch_funding for longer gaps"""
        page = self._get(f"/fapi/v1/fundingRate?symbol={quote(sym)}&startTime={start}&limit=1000")
        return sorted((int(r["fundingTime"]) // MINUTE_MS * MINUTE_MS, float(r["fundingRate"]),
                       float(r.get("markPrice") or 0) or None) for r in page)


def read_state(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        try:
            s = json.load(f)
            if not math.isfinite(s["account"]["balance"]) or not {"seq", "decided", "started"} <= s.keys():
                raise ValueError("fields missing")
            return s
        except (ValueError, KeyError, TypeError) as e:
            raise Stopped(f"{path} is corrupt ({e!r}). Restore it, or delete the book's folder to start over.") from e


def summary(s: dict, paper: Paper) -> dict:
    a, notional = paper.account(), [p["notional"] for p in paper.positions()]
    eq = a["totalMarginBalance"]
    return {"equity": eq, "fees": a["fees"], "funding": a["funding"], "spread": a["spread"], "slippage": s["slippage"],
            "gross": sum(map(abs, notional)) / eq if eq > 0 else 0.0, "net": sum(notional) / eq if eq > 0 else 0.0}


class Book:
    def __init__(self, root, name: str, spec=None):
        self.root, self.name, self.dir = root, name, os.path.join(root, "paper", "books", name)
        self.path = os.path.join(self.dir, "state.json")
        self.strategy, self.params = spec or BOOKS[name]
        self.paper = None  # None: load before use
        self.wait, self.error = 0, None  # no decision before `wait`; the last error in events.jsonl

    # --- persistence -------------------------------------------------------------------------------------------
    def load(self, now: int):
        os.makedirs(self.dir, exist_ok=True)
        self.rows = {name: [] for name in LOGS}
        paths = {name: os.path.join(self.dir, name) for name in LOGS}
        try:
            self.s = read_state(self.path)
        except FileNotFoundError:
            if any(map(os.path.exists, paths.values())):  # a new account saves its state before any log
                raise Stopped(f"{self.path} is gone but its logs are there. Restore it, or delete the book's folder "
                              "to start over.") from None
            self.s = {"started": now, "time": now, "decided": None, "late_min": None, "hour": None, "seq": 0,
                      "slippage": 0.0, "account": new_state(BALANCE)}
        for name, path in paths.items():
            if os.path.exists(path):
                with open(path, encoding="utf-8", errors="replace") as f:
                    lines = f.read().splitlines()
                good = [r for r in _rows(lines) if r["seq"] < self.s["seq"]]
                if len(good) < len(lines):
                    log.warning("%s/%s: dropped %d rows the saved state does not have", self.name, name,
                                len(lines) - len(good))
                    atomic_write(path, lambda f: f.write("".join(json.dumps(r) + "\n" for r in good).encode()))
        self.paper = Paper(self.s["account"], load_brackets(self.root, EXCHANGE))
        if not self.s["seq"]:
            self.commit(now)

    def commit(self, now: int):
        """Logs first, then the state (see the module doc)."""
        self.s["time"] = now
        self.paper.closed.clear()  # the core keeps finished orders for the server's order log
        for name, rows in self.rows.items():
            if rows:
                with open(os.path.join(self.dir, name), "ab") as f:
                    f.write("".join(json.dumps(r) + "\n" for r in rows).encode())
                    f.flush()
                    os.fsync(f.fileno())
        atomic_write(self.path, lambda f: f.write(json.dumps(self.s).encode()))
        self.rows = {name: [] for name in LOGS}

    def failed(self, now: int, err: Exception):
        """Back to the last saved state, with the error in events.jsonl (once while it repeats)."""
        self.paper, self.wait = None, now + RETRY_MS
        try:
            self.load(now)
            if repr(err) != self.error:
                self.event(now, "error", error=repr(err))
                self.commit(now)
                self.error = repr(err)
        except Exception:  # the next tick loads again
            self.paper = None
            log.exception("%s: could not go back to the saved state", self.name)

    def _log(self, name: str, row: dict):
        self.rows[name].append({"seq": self.s["seq"], **row})
        self.s["seq"] += 1

    def event(self, now: int, kind: str, **kw):
        self._log("events.jsonl", {"time": now, "type": kind, **kw})

    def _equity(self, now: int):
        self.s["hour"] = now // HOUR_MS
        self._log("equity.jsonl", {"time": now, **summary(self.s, self.paper)})

    # --- market data -------------------------------------------------------------------------------------------
    def _mark(self, sym: str, mark: float, rate: float, next_funding: int, now: int) -> list:
        """`Paper.on_mark` with its liquidations logged; returns the funding settled."""
        paid, fills = self.paper.on_mark(sym, mark, rate, next_funding, now)
        for f in fills:
            self._log("fills.jsonl", f)
            self.event(now, "liquidation", symbol=f["symbol"], price=f["price"], lost=f["liquidationFee"])
        return [e for e in paid if e["funding"]]

    def update(self, snap: Snapshot, now: int) -> bool:
        """Funding, liquidations, coins that are gone and the hourly equity row. False: a settlement missed while we
        were away may not be published yet, nothing was done."""
        seen, held = self.paper.s["marks"], sorted(self.paper.symbols())
        gap = [s for s in held if now - seen[s]["time"] > GAP_MS and 0 < seen[s]["nextFundingTime"] <= now]
        if gap and now % HOUR_MS < PUBLISH_MS:
            log.info("%s: waiting for the last funding settlement to be published", self.name)
            return False
        steps, paid = [], []
        for s in gap:
            following = (s in snap.marks and snap.marks[s][2]) or now
            rows = [r for r in snap.funding(s, seen[s]["nextFundingTime"]) if r[0] < following]
            steps += [(t, s, rate, mark, after) for (t, rate, mark), after
                      in zip(rows, [r[0] for r in rows[1:]] + [following])]
            seen[s]["fundingRate"] = 0.0  # no settlement at the expected time: nothing to pay
        for t, s, rate, mark, after in sorted(steps):  # the core charges the last rate it saw: make that the real one
            seen[s]["fundingRate"] = rate
            paid += self._mark(s, mark or seen[s]["markPrice"], 0.0, after, t)
        for s in held:
            if s in snap.marks:
                paid += self._mark(s, *snap.marks[s], now)
            elif s not in snap.rules:  # both lists agree that it is gone; one missing answer is not enough
                self._gone(s, now)
        if paid:
            self.event(now, "funding", funding=sum(e["funding"] for e in paid),
                       settled=[[e["symbol"], e["time"], e["fundingRate"], e["funding"]] for e in paid])
        if now // HOUR_MS != self.s["hour"]:
            self._equity(now)
        if any(self.rows.values()) or now - self.s["time"] >= SAVE_MS:
            self.commit(now)
        return True

    # --- trading -----------------------------------------------------------------------------------------------
    def _order(self, sym: str, qty: float, reduce: bool, depth: dict, now: int) -> bool:
        side = "BUY" if qty > 0 else "SELL"
        # not parse_order: it only takes ASCII symbols, and the universe has perps with Chinese names
        req = {"symbol": sym, "side": side, "type": "MARKET", "quantity": abs(qty), "price": None, "reduceOnly": reduce}
        try:
            if not reduce:
                self.paper.set_leverage(sym, LEVERAGE)
            _, fills = self.paper.place(req, depth, now)
        except Reject as e:
            self.event(now, "reject", symbol=sym, side=side, qty=abs(qty), error=str(e))
            return False
        for f in fills:
            self.s["slippage"] += f["slippage"]
            self._log("fills.jsonl", f)
        return True

    def _gone(self, sym: str, now: int):
        qty, mark = self.paper.pos(sym)["positionAmt"], self.paper.mark(sym)
        if qty and self._order(sym, -qty, True, {"bids": [[mark, abs(qty)]], "asks": [[mark, abs(qty)]]}, now):
            self.event(now, "gone", symbol=sym, qty=qty, price=mark)

    def due(self, now: int) -> bool:
        day = now - now % DAY_MS
        return self.paper is not None and now >= max(day + LAG_MS, self.wait) and (self.s["decided"] or 0) < day

    def weights(self, p, ctx) -> dict | None:
        """{SYMBOL: weight} of the last row, as `lab.evaluate` reads it; None: no trade."""
        row = self.strategy(p, ctx, **self.params)[-1]
        if np.isnan(row).all():
            return None
        return {s: float(w) for s, w, ok in zip(p.symbols, np.nan_to_num(row), p.universe[-1]) if ok and w}

    def decide(self, snap: Snapshot, day: int, p, ctx, now: int):
        if not self.update(snap, now):
            return
        weights, late = self.weights(p, ctx), round((now - day - LAG_MS) / MINUTE_MS, 1)
        if self.s["decided"] and day - self.s["decided"] > DAY_MS:
            self.event(now, "missed", days=(day - self.s["decided"]) // DAY_MS - 1)
        done = {} if weights is None else self._rebalance(snap, weights, now)
        self.event(now, "decision", day=day, late_min=late, trade=weights is not None, **done, weights=weights)
        self.s.update(decided=day, late_min=late)
        self._equity(now)
        self.commit(now)
        log.info("%s: decided %s, %.1f min late: %s", self.name, _date(day), late, done or "no trade")

    def _rebalance(self, snap: Snapshot, weights: dict, now: int) -> dict:
        p = self.paper
        for s in weights.keys() & snap.marks.keys():
            self._mark(s, *snap.marks[s], now)
        equity = max(p.account()["totalMarginBalance"], 0.0)
        cuts, adds, small, no_market = [], [], [], []
        for s in sorted(weights.keys() | p.symbols()):
            q, w = Decimal(str(p.pos(s)["positionAmt"])), weights.get(s, 0.0)
            if s not in snap.rules or s not in snap.marks:
                no_market.append(s)
                if s not in snap.rules:
                    self._gone(s, now)
                continue
            (step, least), mark = snap.rules[s], snap.marks[s][0]
            target = _to_step(abs(w) * equity / mark, step, ROUND_DOWN) * (1 if w > 0 else -1)
            if q and q * target <= 0:  # closed first, also when it flips: closing is always allowed
                cuts.append((s, -q, True))
                q = Decimal(0)
            diff = _to_step(abs(target - q), step, ROUND_DOWN)
            if diff and float(diff) * mark >= least:
                reduce = abs(target) < abs(q)
                (cuts if reduce else adds).append((s, diff if target > q else -diff, reduce))
            elif diff or (w and not target):
                small.append(s)
        rejected, books = [], {}
        for s, qty, reduce in cuts + adds:
            if s in rejected:  # a flip whose close was refused must not go on
                continue
            books[s] = books.get(s) or snap.depth(s)
            if not self._order(s, float(qty), reduce, books[s], now):
                rejected.append(s)
        return {"equity": equity, "orders": len(cuts + adds), "rejected": rejected, "small": small,
                "no_market": no_market}


class Runner:
    def __init__(self, root, get=request_json, panel=None, clock=now_ms, desk=None):
        from .newsbooks import Desk, NewsBook  # it imports this module
        self.root, self.get, self.panel, self.clock = root, get, panel, clock
        self.books = [Book(root, name) for name in BOOKS] + [NewsBook(root, name) for name in NEWS]
        self.desk = desk or Desk(root)
        self.today = None  # (day, panel, lab context)

    def _each(self, books, step, now: int):
        """`step(book)` for each; what goes wrong in one book stays in that book."""
        for b in list(books):
            try:
                if b.paper is None:
                    b.load(now)
                step(b)
            except Stopped as e:
                log.error("%s stopped, the other books go on: %s", b.name, e)
                self.books.remove(b)
            except Exception as e:
                log.exception("%s failed, back to its saved state", b.name)
                b.failed(now, e)

    def _load_panel(self, day: int, now: int):
        if self.today and self.today[0] == day:
            return
        build = self.panel
        if build is None:
            from .live import live_panel as build
        p = build(self.root, now)
        if int(p.day[-1]) != day or p.hole[-1]:
            raise ValueError(f"the panel ends at {_date(p.day[-1])}{' (a data hole)' if p.hole[-1] else ''}, not at a "
                             f"usable {_date(day)}")
        p.universe &= np.array([s != sec.OTHER for s in p.sector])  # as the backtest (`analysis_panel`)
        self.today = (day, p, lab.context(p))

    def tick(self):
        now = self.clock()
        snap = Snapshot(self.get)
        self._each(self.books, lambda b: b.update(snap, now), now)
        if news := [b for b in self.books if b.name in NEWS]:
            self.desk.refresh(now)
            if self.desk.coming(now):
                return self.desk.trade(news, snap, self._each)
        due, day = [b for b in self.books if b.due(now)], now - now % DAY_MS
        if not due:
            return
        try:
            self._load_panel(day, now)
        except Exception as e:
            log.exception("no usable panel, nothing traded; next try in %d min", RETRY_MS // MINUTE_MS)
            for b in due:
                b.failed(now, e)
            return
        now, snap = self.clock(), Snapshot(self.get)  # building the panel took a while: fresh marks
        self._each(due, lambda b: b.decide(snap, *self.today, now), now)


def _date(ms) -> str:
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).strftime("%Y-%m-%d")


def lock(root):
    """The open lock file, or None while another process holds it. Windows drops the lock when its process ends, however
    it ends, so there is no stale one after a power cut. shortcut: Windows only; add fcntl.flock for a Linux host"""
    import msvcrt
    f = open(os.path.join(root, "paper", "books", "runner.lock"), "ab")
    try:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        return f
    except OSError:
        f.close()
        return None


def run(root, once: bool = False, log_file: str | None = None) -> int:
    handlers = [logging.StreamHandler()] if sys.stderr is not None else []  # None under pythonw.exe
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        handlers.append(RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    os.makedirs(os.path.join(root, "paper", "books"), exist_ok=True)
    held = lock(root)
    if held is None:
        log.error("another `books run` is already running on %s, exiting", root)
        return 1
    with held:
        log.info("paper books on %s: %s", root, ", ".join([*BOOKS, *NEWS]))
        r = Runner(root)
        try:
            while r.books:
                try:
                    r.tick()
                except Exception:
                    log.exception("tick failed, next try in a minute")
                if once:
                    return 0
                time.sleep(60 - (time.time() - 5) % 60)  # 5 s past each minute: a settlement has moved on by then
        except KeyboardInterrupt:
            return 0
        log.error("every book has stopped, exiting")
        return 1


def status(root):
    if not os.path.isdir(os.path.join(root, "paper", "books")):
        return print(f"no paper books under {root}")
    held = lock(root)  # a runner that starts in this instant exits; its task starts it again a minute later
    if held:
        held.close()
    print("runner: " + ("NOT running" if held else "running"))
    brackets, now = load_brackets(root, EXCHANGE), now_ms()
    print(f"{'book':<12}{'start':>11}{'equity':>11}{'PnL':>9}{'PnL %':>8}{'fees':>8}{'funding':>9}{'spread':>8}{'slippage':>9}"
          f"{'gross':>7}{'net':>7}{'pos':>5}  last decision (saved)")
    for name in [*BOOKS, *NEWS]:
        try:
            s = read_state(os.path.join(root, "paper", "books", name, "state.json"))
        except (OSError, Stopped) as e:
            print(f"{name:<12}{'no state.json' if isinstance(e, FileNotFoundError) else e}")
            continue
        paper = Paper(s["account"], brackets)
        v = summary(s, paper)
        pnl = v["equity"] - BALANCE
        last = f"{_date(s['decided'])}, {s['late_min']:,.0f} min late" if s["decided"] else "none"
        if s.get("release"):
            last = f"release of {_date(s['release'])}"
        print(f"{name:<12}{_date(s['started']):>11}{v['equity']:>11,.2f}{pnl:>+9.2f}{pnl / BALANCE:>+8.2%}"
              f"{v['fees']:>8.2f}{v['funding']:>+9.2f}{v['spread']:>8.2f}{v['slippage']:>9.2f}{v['gross']:>7.2f}{v['net']:>+7.2f}"
              f"{len(paper.positions()):>5}  {last} ({(now - s['time']) / MINUTE_MS:,.0f} min ago)")
