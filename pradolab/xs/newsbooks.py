"""Paper accounts that trade a US release the moment its figures are out (TG-67); run by `pradolab.xs books run`.

The runner of `books.py` ticks once a minute. When a release is less than WAKE_MS away it hands over to `Desk.trade`:

1. Before the release: what each series is expected to say and how big its usual miss is (`macro/expect.py`), the lot
   rules, the sources' old pages, and a kept connection to the exchange.
2. The mid prices of BTC and ETH right before the release.
3. `macro/live.py` reads the figures at their official source. It decides when every series of the release is known, or
   SETTLE_S after the first figure. Without a figure GIVE_UP_S after the release nobody trades.
4. The order books are fetched AFTER that, as an order would reach the exchange, and every account asks its own rule
   (`release.book`, the functions the backtest uses) and trades as a taker against its own copy of them.
5. The position is closed at the first tick `hold` minutes after the entry.

The other books wait at most GIVE_UP_S for it; their funding and marks catch up by themselves. What was read and when,
the score and the orders are in events.jsonl ("release"). The Fed's decisions are not traded: nothing free that we may
store says what was expected. Once a day the desk refreshes the calendar and the nowcasts.
"""
import copy
import http.client
import json
import logging
import math
import threading
import time
from decimal import ROUND_DOWN

from ..exec.backends import _to_step
from ..macro import expect, live, store
from ..macro.__main__ import update as update_calendar
from ..macro.sources import ssl_context
from ..record.futures import MINUTE_MS, REST
from . import release
from .books import DAY_MS, HOUR_MS, NEWS, Book

log = logging.getLogger("pradolab.books")

WAKE_MS = 65_000
SETTLE_S, GIVE_UP_S = 3.0, 90.0
REFRESH_H = 6  # UTC: hours before any release


class Quotes:
    """Order books over one kept connection: a new one costs two more round trips."""

    def __init__(self):
        self.conn = None

    def __call__(self, sym: str) -> dict:
        for last in (False, True):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPSConnection(REST.split("//")[1], timeout=5, context=ssl_context())
                self.conn.request("GET", f"/fapi/v1/depth?symbol={sym}&limit=100")
                d = json.loads(self.conn.getresponse().read())
                return {k: [[float(p), float(q)] for p, q in d[k]] for k in ("bids", "asks")}
            except (OSError, http.client.HTTPException, KeyError, ValueError):
                self.conn = None
                if last:
                    raise


def _mid(depth: dict) -> float:
    return (depth["bids"][0][0] + depth["asks"][0][0]) / 2


class NewsBook(Book):
    """One rule on its own account. `s["exit"]`: when the open position is to be closed, or None."""

    def __init__(self, root, name: str):
        super().__init__(root, name, NEWS[name])

    def due(self, now: int) -> bool:
        return False  # no daily decision

    def update(self, snap, now: int) -> bool:
        if not super().update(snap, now):
            return False
        if self.s.get("exit") and now >= self.s["exit"] and self._close({s: snap.depth(s) for s in self.held()}, now):
            self.event(now, "release_exit", equity=self.paper.account()["totalMarginBalance"])
            self._equity(now)
            self.commit(now)
        return True

    def held(self) -> list[str]:
        return [p["symbol"] for p in self.paper.positions() if p["positionAmt"]]

    def _close(self, depth: dict, now: int) -> bool:
        """False: a thin book refused an order, the next tick tries again."""
        ok = all([self._order(s, -self.paper.pos(s)["positionAmt"], True, depth[s], now) for s in self.held()])
        if ok:
            self.s["exit"] = None
        return ok

    def enter(self, ts: int, score: float, moves, depth: dict, snap, now: int, told: dict):
        """Trade the release of `ts` against `depth` {symbol: order book}. An earlier release's position goes first."""
        depth = copy.deepcopy(depth)  # `Paper.place` consumes the levels
        for sym in release.SYMBOLS:
            self._mark(sym, _mid(depth[sym]), *snap.marks[sym][1:], now)
        orders = []
        if self._close(depth, now):
            equity = max(self.paper.account()["totalMarginBalance"], 0.0)
            for sym, w in zip(release.SYMBOLS, release.book(self.strategy, score, moves)):
                (step, least), mid = snap.rules[sym], _mid(depth[sym])
                qty = float(_to_step(abs(w) * equity / mid, step, ROUND_DOWN))
                if qty and qty * mid >= least:
                    orders.append([sym, w, mid, self._order(sym, math.copysign(qty, w), False, depth[sym], now)])
        if self.held():
            self.s["exit"] = now + self.params["hold"] * MINUTE_MS
        self.s["release"] = ts
        self.event(now, "release", release=ts, after_s=round((now - ts) / 1000, 2), score=score, moves=moves,
                   orders=orders, **told)
        self._equity(now)
        self.commit(now)
        log.info("%s: %s", self.name, orders or "no trade")


def figures(answers, known, clock) -> tuple[dict, list]:
    """({series: figure} for the series in `known`, every answer) of `live.read`. Returns when all are there, or
    SETTLE_S after the first."""
    got, heard, first = {}, [], math.inf
    for r in answers:
        if r is not None:
            heard.append(r)
            got = {**{k: v for k, v in r["values"].items() if k in known}, **got}  # the first to say it counts
            if got:
                first = min(first, clock())
        if got.keys() == set(known) or clock() - first >= SETTLE_S * 1000:
            break
    return got, heard


class Desk:
    """`read`, `quotes`, `offset`, `sleep` and `clock` are replaced in the tests."""

    def __init__(self, root, read=live.read, quotes=Quotes, offset=live.offset_ms, sleep=time.sleep,
                 clock=lambda: time.time() * 1000):
        self.root, self._read, self._quotes, self._offset = root, read, quotes, offset
        self._sleep, self._clock = sleep, clock
        self.next, self.fresh = None, None  # (time, kinds) of the coming release; the day of the last refresh
        self.job = None  # the thread of that refresh

    def refresh(self, now: int):
        """The calendar and the nowcasts, once a day and beside the ticks: a slow site can take minutes. A failure is
        tried again the next day."""
        if self.fresh == now // DAY_MS or now % DAY_MS < REFRESH_H * HOUR_MS or self.coming(now, 5 * MINUTE_MS):
            return
        self.fresh = now // DAY_MS
        self.job = threading.Thread(target=self._refresh, daemon=True, name="macro")
        self.job.start()

    def _refresh(self):
        for step in (lambda: update_calendar(self.root, log=log.info), lambda: expect.update(self.root)):
            try:
                step()
            except Exception:
                log.exception("the macro calendar could not be refreshed")
        self.next = None

    def coming(self, now: int, within: int = WAKE_MS):
        """(time, kinds) of the next release if it is less than `within` ms away."""
        if self.next is None or self.next[0] <= now:
            self.next = live.coming(self.root, now)
        return self.next if self.next and self.next[0] - now < within else None

    def trade(self, books: list, snap, each):
        """`each(books, step, now)` is the runner's guard: an error in one book stays in that book."""
        ts, kinds = self.next
        self.next = None
        known = {r["series"]: r for r in expect.surprises(self.root)
                 if r["ts"] == ts and r["expected"] is not None and r["sd"]}
        if not known:
            return log.info("%s at %s: nothing expected, no trade", "+".join(kinds), store.utc_text(ts))
        snap.rules  # fetched now, not between the figure and the order
        quotes, off = self._quotes(), self._offset()
        clock = lambda: self._clock() + off  # noqa: E731
        answers = self._read(kinds, ts, GIVE_UP_S, clock)
        self._sleep(max(0.0, (ts - clock()) / 1000 - 1))
        before = [_mid(quotes(s)) for s in release.SYMBOLS]
        got, heard = figures(answers, known, clock)
        decided = clock()
        depth = {s: quotes(s) for s in release.SYMBOLS} if got else {}
        now = int(clock())
        for r in heard:
            live.record(self.root, ts, r)
        if not got:
            return log.warning("%s at %s: no figure within %.0f s, no trade", "+".join(kinds), store.utc_text(ts),
                               GIVE_UP_S)
        z = {k: (v - known[k]["expected"]) / known[k]["sd"] for k, v in got.items()}
        moves = [_mid(depth[s]) / b - 1 for s, b in zip(release.SYMBOLS, before)]
        told = {"figures": got, "expected": {k: known[k]["expected"] for k in got}, "z": z,
                "decided_s": round((decided - ts) / 1000, 2),
                "read": [[r["source"], round((r["seen"] - ts) / 1000, 2)] for r in heard]}
        log.info("%s: score %+.2f, %s", "+".join(kinds), expect.score(z), told)
        each(books, lambda b: b.enter(ts, expect.score(z), moves, depth, snap, now, told), now)
