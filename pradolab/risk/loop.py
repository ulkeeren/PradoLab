"""The paper loop: closed klines -> strategy signal -> volatility-targeted size -> limits -> order (pradolab.exec).

One `step()` per tick: kill switch, market data age, account and positions, daily loss and position limits, then on a
newly closed bar the strategy's last position, sized and clipped, and one market order per symbol whose target
moved enough. Anything unexpected raises `Halt`; `run()` then cancels the open orders of its symbols, flattens them
with reduce-only market orders and writes the reason to <dir>/status.json. The loop owns the symbols it trades.
"""
import asyncio
import json
import logging
import os
import threading
import time
import uuid
from decimal import ROUND_DOWN

import numpy as np
from websockets.asyncio.client import connect

from ..backtest.data import Bars
from ..backtest.strategies import STRATEGIES
from ..exec import binance as bn
from ..exec.backends import _to_step
from .core import Halt, Limits, check_loss, check_positions, clip_targets, vol_target_qty

log = logging.getLogger(__name__)
KILL, STATUS, EVENTS = "KILL", "status.json", "events.jsonl"
SKIP_CODES = {-4164, -1111}  # below the exchange's min notional, quantity off the lot step: skip, not halt
INTERVAL_S = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600}
YEAR_S = 365 * 86_400  # crypto trades every day


def write_kill(out_dir: str, reason: str = ""):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, KILL), "w", encoding="utf-8") as f:
        f.write(reason)


def read_status(out_dir: str) -> dict | None:
    try:
        with open(os.path.join(out_dir, STATUS), encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return None


def bars_from_klines(symbol: str, interval: str, rows: list) -> Bars:
    """Binance kline payloads ({"t", "T", "o", "h", "l", "c", "n", "v", "V", "q", "Q"}, strings or numbers) -> Bars."""
    col = lambda k, t=float: np.array([t(r[k]) for r in rows], dtype=np.int64 if t is int else np.float64)  # noqa: E731
    v, V, q, Q = col("v"), col("V"), col("q"), col("Q")
    return Bars(symbol, "kline", INTERVAL_S[interval], col("t", int), col("T", int), col("o"), col("h"), col("l"),
                col("c"), col("n", int), V, v - V, Q, q - Q)


class KlineFeed:
    """Closed klines per symbol from a public market stream, the latest price, and the local receive time (ms)."""

    def __init__(self, ws_base: str, symbols: list[str], interval: str, keep: int = 1000):
        streams = "/".join(f"{s.lower()}@kline_{interval}" for s in symbols)
        self.url, self.interval, self.keep = f"{ws_base}/market/stream?streams={streams}", interval, keep
        self.rows, self.last, self.recv = {s: [] for s in symbols}, {}, {}
        self._stop = threading.Event()

    def start(self):
        threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True, name="klines").start()
        return self

    def handle(self, d: dict):
        if d.get("e") != "kline":
            return
        k, s = d["k"], d["s"]
        self.last[s], self.recv[s] = float(k["c"]), round(time.time() * 1000)
        rows = self.rows.setdefault(s, [])
        if k["x"] and (not rows or rows[-1]["t"] < k["t"]):
            rows.append(k)
            del rows[:-self.keep]

    async def _run(self):
        while not self._stop.is_set():
            try:
                async with connect(self.url, open_timeout=10, max_size=None) as ws:
                    while not self._stop.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), 1.0)
                        except asyncio.TimeoutError:
                            continue
                        self.handle(json.loads(raw).get("data") or {})
            except Exception as e:  # a reconnect; a long gap shows up as stale data and halts the loop
                log.warning("kline stream: %s; reconnecting", type(e).__name__)
                await asyncio.sleep(2)

    def bars(self, sym: str) -> Bars:
        return bars_from_klines(sym, self.interval, list(self.rows.get(sym, [])))

    def last_recv(self, sym: str):
        return self.recv.get(sym)

    def price(self, sym: str):
        return self.last.get(sym)

    def close(self):
        self._stop.set()


class Loop:
    def __init__(self, ex, feed, strategy: str, params: dict, symbols: list[str], limits: Limits, target_vol: float,
                 out_dir: str, clock=time.time, side: str = "long_short", interval: str = "1m", lookback: int = 60,
                 band: float = 0.25, min_notional: float = 100.0, flatten: bool = True, resolve_s: int = 30,
                 sleep=time.sleep):
        self.ex, self.feed, self.symbols, self.lim, self.target_vol = ex, feed, symbols, limits, target_vol
        self.strategy, self.side, self.interval, self.lookback = STRATEGIES[strategy], side, interval, lookback
        self.params = self.strategy.resolve(params)  # a bad parameter fails here, not on the first bar
        self.band, self.min_notional, self.flatten, self.clock, self.dir = band, min_notional, flatten, clock, out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.started, self.done, self.signals, self.orders, self.ack_ms = clock(), {}, {}, 0, None
        self.unknown, self.resolve_s, self.sleep = None, resolve_s, sleep
        old = read_status(out_dir) or {}
        today = int(clock() // 86_400)
        same_day = old.get("day") == today
        self.day, self.day_start = (today, old["day_start"]) if same_day else (None, None)  # a restart keeps the day
        self.start_equity, self.curve = None, old.get("curve", []) if same_day else []
        # a restart that halts on its first tick must still write the day's start, or the next one re-bases it
        self.view = {"day": today, "day_start": old["day_start"]} if same_day else {}

    # --- output ------------------------------------------------------------------------------------------------
    def _event(self, row: dict):
        with open(os.path.join(self.dir, EVENTS), "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(self.clock() * 1000), **row}) + "\n")

    def _write(self, **kw):
        self.view.update(kw, updated=round(self.clock() * 1000), pid=os.getpid())
        path = os.path.join(self.dir, STATUS)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(self.view, f)
        os.replace(path + ".tmp", path)

    # --- one tick ------------------------------------------------------------------------------------------------
    def _check_kill(self):
        kill = os.path.join(self.dir, KILL)
        if os.path.exists(kill):
            with open(kill, encoding="utf-8") as f:
                raise Halt(f"kill switch: {f.read().strip() or 'file present'}")

    def step(self):
        t0 = now = self.clock()
        self._check_kill()
        ages = {}
        for s in self.symbols:
            t = self.feed.last_recv(s)
            age = now - (t / 1000 if t else self.started)  # before the first message: time since start
            ages[s] = round(age * 1000) if t else None
            if age > self.lim.stale_s:
                raise Halt(f"no market data for {s} for {age:.0f} s (limit {self.lim.stale_s:g} s)")
        try:
            acct, rows = self.ex.account(), self.ex.positions()
        except bn.BinanceError as e:
            raise Halt(f"account or positions unreadable: {type(e).__name__}: {e}") from None
        equity = float(acct["totalMarginBalance"])
        day = int(now // 86_400)
        if day != self.day:
            self.day, self.day_start, self.curve = day, equity, []
        if self.start_equity is None:
            self.start_equity = equity
        prices = {s: self.feed.price(s) for s in self.symbols}
        held = {r["symbol"]: float(r["positionAmt"]) for r in rows if float(r["positionAmt"])}
        marks = {r["symbol"]: float(r.get("markPrice") or 0) for r in rows}
        px = {s: prices.get(s) or marks.get(s) or 0.0 for s in held}
        check_loss(equity, self.day_start, self.lim)
        check_positions(held, px, self.lim)

        if all(prices.values()):
            self._decide(held, {**px, **prices}, equity)
        self.curve = (self.curve + [[round(now * 1000), equity]])[-720:]
        self._write(state="running", reason=None, equity=equity, start_equity=self.start_equity, day=self.day,
                    day_start=self.day_start, pnl_day=equity - self.day_start, pnl_run=equity - self.start_equity,
                    realized=acct.get("realizedPnl"), fees=acct.get("fees"), orders=self.orders,
                    positions=[{"symbol": r["symbol"], "qty": float(r["positionAmt"]),
                                "entry": float(r.get("entryPrice") or 0), "mark": px.get(r["symbol"]),
                                "notional": abs(float(r["positionAmt"])) * px.get(r["symbol"], 0.0),
                                "upnl": float(r.get("unRealizedProfit") or 0)} for r in rows
                               if float(r["positionAmt"])],
                    signals=self.signals, curve=self.curve,
                    latency={"order_ack_ms": self.ack_ms, "data_age_ms": ages,
                             "step_ms": round((self.clock() - t0) * 1000)})

    def _decide(self, held: dict, prices: dict, equity: float):
        bars = {s: self.feed.bars(s) for s in self.symbols}
        new = [s for s in self.symbols if len(bars[s]) and bars[s].t_open[-1] != self.done.get(s)]
        if not new:
            return
        per_year = YEAR_S / INTERVAL_S[self.interval]
        targets = {}
        for s in self.symbols:
            b = bars[s]
            sig = float(self.strategy.run(b, self.params, self.side).position[-1]) if len(b) else 0.0
            targets[s] = vol_target_qty(sig, b.close, equity, self.target_vol, per_year, self.lookback)
            self.signals[s] = {"signal": sig, "bar": int(b.t_open[-1]) if len(b) else None, "bars": len(b)}
        targets = clip_targets({s: targets[s] for s in self.symbols}, prices, self.lim)
        for s in new:
            self.signals[s]["target"] = targets[s]
        self._rebalance(new, held, targets, prices)
        for s in new:
            self.done[s] = int(bars[s].t_open[-1])

    def _fits(self, book: dict, prices: dict) -> bool:
        n = {s: abs(q) * prices[s] for s, q in book.items()}
        return (all(x <= self.lim.symbol_notional * (1 + 1e-9) for x in n.values())
                and sum(n.values()) <= self.lim.total_notional * (1 + 1e-9))

    def _rebalance(self, new: list, held: dict, targets: dict, prices: dict):
        """Trade the symbols with a new bar toward their targets so that the book after the trades fits the caps:
        the band is dropped for reductions when skipping one would overfill, increases shrink to the room left by
        symbols that do not trade now, and reductions go first."""
        cur = {s: held.get(s, 0.0) for s in new}
        want = {s: targets[s] for s in new}
        go = {s: self._worth(cur[s], want[s], prices[s]) for s in new}
        after = lambda: {**held, **{s: want[s] if go[s] else cur[s] for s in new}}  # noqa: E731
        if not self._fits(after(), prices):
            for s in new:
                if abs(want[s]) < abs(cur[s]):
                    go[s] = True
        if not self._fits(after(), prices):
            base = {s: abs(cur[s]) if np.sign(want[s]) == np.sign(cur[s]) else 0.0 for s in new}
            ups = [s for s in new if go[s] and abs(want[s]) > base[s]]
            add = sum((abs(want[s]) - base[s]) * prices[s] for s in ups)
            over = sum(abs(q) * prices[s] for s, q in after().items()) - self.lim.total_notional
            f = max(0.0, 1 - over / add) if add > 0 else 0.0
            for s in ups:
                want[s] = np.sign(want[s]) * (base[s] + (abs(want[s]) - base[s]) * f)
                go[s] = self._worth(cur[s], want[s], prices[s], band=False)
        for s in sorted(new, key=lambda s: abs(want[s]) >= abs(cur[s])):  # reductions first
            if go[s]:
                self._trade(s, cur[s], want[s], prices[s])

    def _worth(self, cur: float, tgt: float, price: float, band: bool = True) -> bool:
        delta = tgt - cur
        if abs(delta) * price < self.min_notional and tgt != 0:  # closing to zero is reduce-only: no minimum
            return False
        flip = np.sign(tgt) != np.sign(cur)
        # inside the rebalance band: vol targeting alone would trade every bar
        return not (band and not flip and abs(delta) <= self.band * max(abs(tgt), abs(cur)))

    def _trade(self, s: str, cur: float, tgt: float, price: float):
        delta = tgt - cur
        side, qty, cid = ("BUY" if delta > 0 else "SELL"), round(abs(delta), 8), uuid.uuid4().hex
        step = getattr(self.ex, "filters", {}).get(s, (None,))[0]
        if step:
            qty = float(_to_step(qty, step, ROUND_DOWN))
        if qty <= 0 or (qty * price < self.min_notional and tgt != 0):
            self._event({"kind": "skip", "symbol": s, "side": side, "qty": qty, "why": "below the lot step or minimum"})
            return
        reduce = tgt * cur >= 0 and abs(tgt) < abs(cur)
        self._check_kill()  # a kill that came in during this tick stops its orders too
        t0 = self.clock()
        try:
            ack = self.ex.place(s, side, qty, reduce_only=reduce, newClientOrderId=cid)
        except bn.ExecutionUnknown as e:
            self._event({"kind": "order", "symbol": s, "side": side, "qty": qty, "clientOrderId": cid,
                         "unknown": True, "error": str(e)})
            self.unknown = (s, cid)
            raise Halt(f"order outcome unknown: {s} {side} {qty:g} clientOrderId {cid} ({e})") from None
        except bn.BinanceError as e:
            if e.code in SKIP_CODES:
                self._event({"kind": "skip", "symbol": s, "side": side, "qty": qty, "why": str(e)})
                return
            raise Halt(f"order rejected: {s} {side} {qty:g}: {type(e).__name__}: {e}") from None
        self.ack_ms, self.orders = round((self.clock() - t0) * 1000), self.orders + 1
        self._event({"kind": "order", "symbol": s, "side": side, "qty": qty, "clientOrderId": cid, "from": cur,
                     "to": tgt, "price": price, "ack_ms": self.ack_ms, "orderId": ack.get("orderId"),
                     "status": ack.get("status")})

    # --- stopping ------------------------------------------------------------------------------------------------
    def halt(self, err: Halt) -> str:
        """Cancel this loop's open orders, flatten its symbols (reduce-only), record why. Returns the reason."""
        reason, notes, state, extra = str(err), [], "halted", {}
        if self.unknown:  # first learn whether it executed: a flatten before it lands would leave its fill open
            sym, cid = self.unknown
            got = self._resolve(sym, cid)
            if got is None:  # it may still fill after the flatten: someone has to look it up
                state, extra = "halted-unreconciled", {"unreconciled": {"symbol": sym, "clientOrderId": cid}}
                notes.append(f"UNRECONCILED: order {sym} clientOrderId {cid} still unknown after {self.resolve_s} s, "
                             f"it may fill later; look it up before restarting")
            else:
                notes.append(f"unknown order {cid} resolved: {got}")
        try:
            for o in self.ex.open_orders():
                if o["symbol"] in self.symbols:
                    self.ex.cancel(o["symbol"], o["orderId"])
        except bn.BinanceError as e:
            notes.append(f"cancel failed: {type(e).__name__}: {e}")
        if self.flatten:
            notes += self._flatten()
        try:
            left = [r for r in self.ex.positions() if float(r["positionAmt"])]
            mine = [f"{r['symbol']} {float(r['positionAmt']):g}" for r in left if r["symbol"] in self.symbols]
            if mine:
                notes.append("still open: " + ", ".join(mine))
            self.view["positions"] = [{"symbol": r["symbol"], "qty": float(r["positionAmt"]),
                                       "entry": float(r.get("entryPrice") or 0), "mark": float(r.get("markPrice") or 0),
                                       "notional": abs(float(r["positionAmt"]) * float(r.get("markPrice") or 0)),
                                       "upnl": float(r.get("unRealizedProfit") or 0)} for r in left]
        except bn.BinanceError as e:
            notes.append(f"positions unreadable after the halt: {type(e).__name__}")
        try:  # equity after the flatten's fills, not the last tick's
            acct = self.ex.account()
            equity = float(acct["totalMarginBalance"])
            self.view.update(equity=equity, realized=acct.get("realizedPnl"), fees=acct.get("fees"))
            if self.day_start is not None:
                self.view["pnl_day"] = equity - self.day_start
            if self.start_equity is not None:
                self.view["pnl_run"] = equity - self.start_equity
        except bn.BinanceError:
            pass  # the last tick's figures stay; the halt reason already says why the account failed, if it did
        full = "; ".join([reason, *notes])
        self._event({"kind": "halt", "reason": full})
        self._write(state=state, reason=full, day=self.day, day_start=self.day_start, **extra)
        log.error("halted: %s", full)
        return full

    def _flatten(self, rounds: int = 5) -> list:
        """Reduce-only market orders for every symbol of the loop; a failed one (a thin book, a timeout) is retried
        from freshly read positions 2 s later, so a reduce-only order whose outcome was unknown cannot overshoot."""
        errors = {}
        for i in range(rounds):
            if errors:  # a thin book refills, a venue recovers
                self.sleep(2)
            try:
                open_ = [(r["symbol"], float(r["positionAmt"])) for r in self.ex.positions()
                         if r["symbol"] in self.symbols and float(r["positionAmt"])]
            except bn.BinanceError as e:
                errors["positions"] = f"{type(e).__name__}: {e}"
                continue
            if not open_:
                return []
            errors = {}
            for sym, q in open_:
                try:
                    self.ex.place(sym, "SELL" if q > 0 else "BUY", abs(q), reduce_only=True)
                except bn.BinanceError as e:
                    errors[sym] = f"{type(e).__name__}: {e}"
        return [f"flatten failed after {rounds} tries, positions may be open: " +
                "; ".join(f"{k}: {v}" for k, v in errors.items())] if errors else []

    def _resolve(self, sym: str, cid: str) -> str | None:
        """The order's status, asked by clientOrderId about once a second until the exchange knows it (an order
        still in flight is "does not exist" at first) or `resolve_s` seconds have passed; None if it never did.
        shortcut: one lookup can still block for the HTTP timeout past the deadline."""
        deadline = self.clock() + self.resolve_s
        while self.clock() < deadline:
            try:
                return self.ex.order(sym, client_id=cid)["status"]
            except bn.BinanceError:  # UnknownOrder while in flight, or the venue still unreachable
                self.sleep(1)
        return None

    def run(self, tick_s: float = 2.0) -> str:
        try:
            while True:
                self.step()
                time.sleep(tick_s)
        except Halt as e:
            return self.halt(e)
        except KeyboardInterrupt:
            return self.halt(Halt("stopped with Ctrl+C"))
        except Exception as e:  # a bug is unexpected too: stop flat rather than keep trading blind
            log.exception("loop crashed")
            return self.halt(Halt(f"unexpected error: {type(e).__name__}: {e}"))
