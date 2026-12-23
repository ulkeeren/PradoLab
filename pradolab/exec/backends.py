"""One execution interface, two backends: the local paper server and Binance USDⓈ-M futures testnet.

Both speak the same REST paths (the paper server mirrors Binance), so `Execution` holds the operations and the
backends differ only in where fills come from: the paper backend polls /fapi/v1/userTrades, the testnet backend
listens to the user-data stream (ORDER_TRADE_UPDATE) behind a kept-alive listenKey. Fills land in `fills` (a queue)
in /fapi/v1/userTrades form. Live trading would be a third backend with its own opt-in; it does not exist.

Every order carries a newClientOrderId (one per order, reused by the client's retries), so an `ExecutionUnknown`
can be resolved with `order(symbol, client_id=...)`.
"""
import asyncio
import copy
import json
import logging
import os
import queue
import threading
import time
import uuid
from decimal import ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR, Decimal

from websockets.asyncio.client import connect

from . import binance as bn

log = logging.getLogger(__name__)
PAPER_WS = "wss://fstream.binance.com"  # the public market data the paper server fills against


def filters_from(info: dict) -> dict:
    """{SYMBOL: (LOT_SIZE stepSize, PRICE_FILTER tickSize)} as Decimals, from exchangeInfo."""
    out = {}
    for s in info["symbols"]:
        f = {x["filterType"]: x for x in s["filters"]}
        if "LOT_SIZE" in f and "PRICE_FILTER" in f:
            out[s["symbol"]] = (Decimal(f["LOT_SIZE"]["stepSize"]), Decimal(f["PRICE_FILTER"]["tickSize"]))
    return out


def _to_step(x, step: Decimal, rounding: str) -> Decimal:
    return (Decimal(str(x)) / step).to_integral_value(rounding) * step


class Execution:
    name = "?"
    ws = ""  # websocket base of the market data this backend fills against

    def __init__(self, rest: bn.Rest, filters: dict | None = None):
        self.rest, self.fills, self.filters = rest, queue.Queue(), filters or {}
        self._stop = threading.Event()

    @property
    def offset_ms(self) -> int:
        return self.rest.offset_ms

    def place(self, symbol: str, side: str, quantity, type: str = "MARKET", price=None, reduce_only: bool = False,
              **extra) -> dict:
        if symbol in self.filters:  # quantity down to the lot step, a price toward the passive side of the tick
            step, tick = self.filters[symbol]
            quantity = _to_step(quantity, step, ROUND_DOWN)
            if quantity <= 0:
                raise bn.BadRequest(0, -1111, f"{symbol} quantity rounds to 0 at step {step}")
            if price is not None:
                price = _to_step(price, tick, ROUND_FLOOR if side == "BUY" else ROUND_CEILING)
        params = {"symbol": symbol, "side": side, "type": type, "quantity": quantity, "price": price, **extra}
        params.setdefault("newClientOrderId", uuid.uuid4().hex)
        if type == "LIMIT":
            params.setdefault("timeInForce", "GTC")
        if reduce_only:
            params["reduceOnly"] = "true"
        return self.rest.request("POST", "/fapi/v1/order", params, signed=True)

    def cancel(self, symbol: str, order_id) -> dict:
        return self.rest.request("DELETE", "/fapi/v1/order", {"symbol": symbol, "orderId": order_id}, signed=True)

    def order(self, symbol: str, order_id=None, client_id: str | None = None) -> dict:
        return self.rest.request("GET", "/fapi/v1/order", {"symbol": symbol, "orderId": order_id,
                                                            "origClientOrderId": client_id}, signed=True)

    def trades(self, symbol: str, order_id) -> list:
        """One order's fills from /fapi/v1/userTrades, numbers as floats (Binance sends strings)."""
        rows = self.rest.request("GET", "/fapi/v1/userTrades", {"symbol": symbol, "orderId": order_id}, signed=True)
        return [{**r, **{k: float(r[k]) for k in ("price", "qty", "commission", "realizedPnl") if k in r}}
                for r in rows if str(r["orderId"]) == str(order_id)]

    def open_orders(self, symbol: str | None = None) -> list:
        return self.rest.request("GET", "/fapi/v1/openOrders", {"symbol": symbol}, signed=True)

    def positions(self) -> list:
        return self.rest.request("GET", "/fapi/v2/positionRisk", signed=True)

    def account(self) -> dict:
        return self.rest.request("GET", "/fapi/v2/account", signed=True)

    def hedge_mode(self) -> bool:
        """True when the account holds LONG and SHORT positions apart (reduceOnly then needs positionSide)."""
        return bool(self.rest.request("GET", "/fapi/v1/positionSide/dual", signed=True)["dualSidePosition"])

    def start(self):
        return self

    def close(self):
        self._stop.set()


class Paper(Execution):
    name, ws = "paper", PAPER_WS

    def __init__(self, port: int = 8060, poll_s: float = 0.5, **kw):
        super().__init__(bn.Rest(f"http://127.0.0.1:{port}", **kw))
        self.poll_s, self._last = poll_s, 0

    def hedge_mode(self) -> bool:
        return False  # the paper server keeps one position per symbol

    def _trades(self) -> list:
        # shortcut: reads the last 1000 fills per poll; a burst of more between two polls would be missed
        return self.rest.request("GET", "/fapi/v1/userTrades", {"limit": 1000}, signed=True)

    def start(self):
        self.filters = filters_from(self.rest.request("GET", "/fapi/v1/exchangeInfo"))  # as the testnet: the server's venue
        self._last = max((f["id"] for f in self._trades()), default=0)  # older fills are history, not news
        threading.Thread(target=self._poll, daemon=True, name="paper-fills").start()
        return self

    def _poll(self):
        while not self._stop.wait(self.poll_s):
            try:
                rows = self._trades()
            except bn.BinanceError as e:
                log.warning("paper fills: %s", e)
                continue
            for f in sorted(rows, key=lambda f: f["id"]):
                if f["id"] > self._last:
                    self._last = f["id"]
                    self.fills.put(f)


def fill_from_event(ev: dict) -> dict | None:
    """ORDER_TRADE_UPDATE with execution type TRADE -> a fill in /fapi/v1/userTrades form; anything else -> None."""
    o = ev.get("o") if ev.get("e") == "ORDER_TRADE_UPDATE" else None
    if not o or o.get("x") != "TRADE":
        return None
    return {"symbol": o["s"], "id": o["t"], "orderId": o["i"], "side": o["S"], "price": float(o["L"]),
            "qty": float(o["l"]), "commission": float(o.get("n", 0)), "commissionAsset": o.get("N"),
            "realizedPnl": float(o.get("rp", 0)), "maker": o["m"], "time": o["T"]}


class Testnet(Execution):
    name, ws = "testnet", bn.TESTNET_WS

    def __init__(self, rest: bn.Rest, connect=connect, retry_s: float = 2.0):
        super().__init__(rest)
        self.listen, self._connect, self.retry_s, self.connected = None, connect, retry_s, threading.Event()

    @classmethod
    def from_env(cls, **kw) -> "Testnet":
        """Keys from BINANCE_TESTNET_API_KEY / _SECRET; raises binance.Disabled when they are not set."""
        return cls(bn.from_env(**kw))

    def start(self, timeout: float = 15.0):
        self.rest.sync_time()
        info = self.rest.request("GET", "/fapi/v1/exchangeInfo")
        self.rest.load_limits(info)
        self.filters = filters_from(info)
        self.listen = bn.ListenKey(self.rest)
        self.listen.open()
        threading.Thread(target=lambda: asyncio.run(self._user_stream()), daemon=True, name="testnet-user").start()
        if not self.connected.wait(timeout):  # fills of orders sent before the stream is up would only be backfilled
            raise TimeoutError(f"the user-data stream did not connect within {timeout:.0f} s")
        return self

    async def _user_stream(self):
        """Never dies: any error reconnects. The URL holds the listenKey, so only error types are logged."""
        while not self._stop.is_set():
            self.connected.clear()
            try:
                self.listen.tick()  # also while disconnected: a dead key would otherwise be refused forever
                if self.listen.key is None:  # re-creating it failed; tick() retries
                    await asyncio.sleep(self.retry_s)
                    continue
                async with self._connect(f"{self.ws}/private/ws/{self.listen.key}", open_timeout=10) as ws:
                    self.connected.set()
                    while not self._stop.is_set():
                        if self.listen.tick():  # recreated: reconnect with the new key
                            break
                        try:
                            raw = await asyncio.wait_for(ws.recv(), 1.0)
                        except asyncio.TimeoutError:
                            continue
                        try:
                            ev = json.loads(raw)
                            if ev.get("e") == "listenKeyExpired":
                                self.listen.due = 0  # tick() recreates it before the next connect
                                break
                            f = fill_from_event(ev)
                        except (ValueError, KeyError, TypeError, AttributeError) as e:
                            log.warning("user stream: skipped a malformed event (%s)", type(e).__name__)
                            continue
                        if f:
                            self.fills.put(f)
            except Exception as e:
                log.warning("user stream: %s; reconnecting", type(e).__name__)
                self.listen.due = min(self.listen.due, time.time() + 60)  # refused handshake: check the key soon
                await asyncio.sleep(self.retry_s)

    def close(self):
        super().close()
        if self.listen and self.listen.key:
            self.listen.close()


class BookWatcher:
    """Latest depth20@100ms book per symbol from a public stream, stamped with the local receive time (ms)."""

    def __init__(self, ws_base: str, symbols: list[str]):
        streams = "/".join(f"{s.lower()}@depth20@100ms" for s in symbols)
        self.url, self.books, self._stop = f"{ws_base}/public/stream?streams={streams}", {}, threading.Event()

    def start(self):
        threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True, name="books").start()
        return self

    async def _run(self):
        while not self._stop.is_set():
            try:
                async with connect(self.url, open_timeout=10, max_size=None) as ws:
                    while not self._stop.is_set():
                        try:
                            d = json.loads(await asyncio.wait_for(ws.recv(), 1.0)).get("data", {})
                        except asyncio.TimeoutError:
                            continue
                        if d.get("e") == "depthUpdate":
                            self.books[d["s"]] = {"bids": [[float(p), float(q)] for p, q in d["b"]],
                                                  "asks": [[float(p), float(q)] for p, q in d["a"]],
                                                  "E": d["E"], "recv": round(time.time() * 1000)}
            except Exception as e:  # like the user stream: a bad frame or a dropped connection only reconnects
                log.warning("book stream: %s; reconnecting", type(e).__name__)
                await asyncio.sleep(2)

    def get(self, symbol: str) -> dict | None:
        return self.books.get(symbol)

    def wait(self, symbol: str, timeout: float = 15.0) -> dict:
        deadline = time.monotonic() + timeout
        while (b := self.get(symbol)) is None:
            if time.monotonic() > deadline:
                raise TimeoutError(f"no {symbol} book from {self.url} within {timeout:.0f} s")
            time.sleep(0.1)
        return b

    def close(self):
        self._stop.set()


class Recorder:
    """Places orders through a backend and appends JSONL rows to `path`: one "order" row with the book seen at send,
    the send/ack times (local ms; `offset` = exchange clock - local) and the clientOrderId, and one "fill" row per
    fill. A failed send is recorded too: `unknown` when its outcome is (ExecutionUnknown), else a rejection."""

    def __init__(self, ex: Execution, books, path, clock=time.time):
        self.ex, self.books, self.path, self.clock = ex, books, str(path), clock
        self.got, self.seen, self.symbols = {}, set(), {}
        self.cond, self._write_lock = threading.Condition(), threading.Lock()
        self._stop, self._thread = threading.Event(), None
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)

    def _ms(self) -> int:
        return round(self.clock() * 1000)

    def _write(self, row: dict):
        with self._write_lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def place(self, symbol: str, side: str, quantity, **kw) -> dict:
        cid = kw.setdefault("newClientOrderId", uuid.uuid4().hex)
        book = self.books.get(symbol)
        row = {"kind": "order", "backend": self.ex.name, "symbol": symbol, "side": side, "qty": float(quantity),
               "type": kw.get("type", "MARKET"), "clientOrderId": cid, "book": copy.deepcopy(book),
               "offset": self.ex.offset_ms, "sent": self._ms()}
        try:
            ack = self.ex.place(symbol, side, quantity, **kw)
        except bn.BinanceError as e:
            self._write({**row, "ack": self._ms(), "error": str(e), "code": e.code,
                         "unknown": isinstance(e, bn.ExecutionUnknown)})
            raise
        with self.cond:
            self.symbols[ack["orderId"]] = symbol
        self._write({**row, "ack": self._ms(), "orderId": ack["orderId"], "status": ack.get("status"),
                     "qty": float(ack.get("origQty") or quantity)})  # after rounding to the step / reduce-only cut
        return ack

    def start(self):
        self._thread = threading.Thread(target=self._drain, daemon=True, name="recorder")
        self._thread.start()
        return self

    def _add(self, f: dict, backfill: bool = False):
        """Record a fill once (the stream and a backfill may both bring it). Call with `cond` held."""
        if (f["orderId"], f["id"]) in self.seen:
            return
        self.seen.add((f["orderId"], f["id"]))
        self._write({"kind": "fill", "backend": self.ex.name, **f, **({"backfill": True} if backfill else {})})
        self.got.setdefault(f["orderId"], []).append(f)
        self.cond.notify_all()

    def _drain(self):
        while not self._stop.is_set():
            try:
                f = self.ex.fills.get(timeout=0.2)
            except queue.Empty:
                continue
            with self.cond:
                self._add(f)

    def _filled(self, order_id) -> float:
        return sum(f["qty"] for f in self.got.get(order_id, []))

    def wait_filled(self, order_id, qty: float, timeout: float = 10.0) -> list:
        """The fills of `order_id` once they add up to `qty`. After `timeout` seconds the missing ones are asked
        from /fapi/v1/userTrades (the stream drops fills around a reconnect); returns what is known then."""
        deadline = time.monotonic() + timeout
        with self.cond:
            while self._filled(order_id) < qty - 1e-12:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self.cond.wait(left)
            if self._filled(order_id) >= qty - 1e-12 or order_id not in self.symbols:
                return list(self.got.get(order_id, []))
            symbol = self.symbols[order_id]
        try:
            rows = self.ex.trades(symbol, order_id)
        except bn.BinanceError as e:
            log.warning("backfill of order %s: %s", order_id, e)
            rows = []
        with self.cond:
            for f in rows:
                self._add(f, backfill=True)
            return list(self.got.get(order_id, []))

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
