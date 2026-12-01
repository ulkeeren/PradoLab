"""One execution interface, two backends: the local paper server and Binance USDⓈ-M futures testnet.

Both speak the same REST paths (the paper server mirrors Binance), so `Execution` holds the operations and the
backends differ only in where fills come from: the paper backend polls /fapi/v1/userTrades, the testnet backend
listens to the user-data stream (ORDER_TRADE_UPDATE) behind a kept-alive listenKey. Fills land in `fills` (a queue)
in /fapi/v1/userTrades form. Live trading would be a third backend with its own opt-in; it does not exist.
"""
import asyncio
import copy
import json
import logging
import os
import queue
import threading
import time

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from . import binance as bn

log = logging.getLogger(__name__)
PAPER_WS = "wss://fstream.binance.com"  # the public market data the paper server fills against


class Execution:
    name = "?"
    ws = ""  # websocket base of the market data this backend fills against

    def __init__(self, rest: bn.Rest):
        self.rest, self.fills = rest, queue.Queue()
        self._stop = threading.Event()

    @property
    def offset_ms(self) -> int:
        return self.rest.offset_ms

    def place(self, symbol: str, side: str, quantity, type: str = "MARKET", price=None, reduce_only: bool = False,
              **extra) -> dict:
        params = {"symbol": symbol, "side": side, "type": type, "quantity": quantity, "price": price, **extra}
        if type == "LIMIT":
            params.setdefault("timeInForce", "GTC")
        if reduce_only:
            params["reduceOnly"] = "true"
        return self.rest.request("POST", "/fapi/v1/order", params, signed=True)

    def cancel(self, symbol: str, order_id) -> dict:
        return self.rest.request("DELETE", "/fapi/v1/order", {"symbol": symbol, "orderId": order_id}, signed=True)

    def order(self, symbol: str, order_id) -> dict:
        return self.rest.request("GET", "/fapi/v1/order", {"symbol": symbol, "orderId": order_id}, signed=True)

    def open_orders(self, symbol: str | None = None) -> list:
        return self.rest.request("GET", "/fapi/v1/openOrders", {"symbol": symbol}, signed=True)

    def positions(self) -> list:
        return self.rest.request("GET", "/fapi/v2/positionRisk", signed=True)

    def account(self) -> dict:
        return self.rest.request("GET", "/fapi/v2/account", signed=True)

    def start(self):
        return self

    def close(self):
        self._stop.set()


class Paper(Execution):
    name, ws = "paper", PAPER_WS

    def __init__(self, port: int = 8060, poll_s: float = 0.5, **kw):
        super().__init__(bn.Rest(f"http://127.0.0.1:{port}", **kw))
        self.poll_s, self._last = poll_s, 0

    def _trades(self) -> list:
        # shortcut: reads the last 1000 fills per poll; a burst of more between two polls would be missed
        return self.rest.request("GET", "/fapi/v1/userTrades", {"limit": 1000}, signed=True)

    def start(self):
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

    def __init__(self, rest: bn.Rest):
        super().__init__(rest)
        self.listen = None

    @classmethod
    def from_env(cls, **kw) -> "Testnet":
        """Keys from BINANCE_TESTNET_API_KEY / _SECRET; raises binance.Disabled when they are not set."""
        return cls(bn.from_env(**kw))

    def start(self):
        self.rest.sync_time()
        self.rest.load_limits()
        self.listen = bn.ListenKey(self.rest)
        self.listen.open()
        threading.Thread(target=lambda: asyncio.run(self._user_stream()), daemon=True, name="testnet-user").start()
        return self

    async def _user_stream(self):
        # shortcut: fills during a reconnect gap are not backfilled; query /fapi/v1/userTrades if that ever matters
        while not self._stop.is_set():
            try:
                async with connect(f"{self.ws}/private/ws/{self.listen.key}", open_timeout=10) as ws:
                    while not self._stop.is_set():
                        if self.listen.tick():  # recreated: reconnect with the new key
                            break
                        try:
                            ev = json.loads(await asyncio.wait_for(ws.recv(), 1.0))
                        except asyncio.TimeoutError:
                            continue
                        if ev.get("e") == "listenKeyExpired":
                            self.listen.open()
                            break
                        if f := fill_from_event(ev):
                            self.fills.put(f)
            except (OSError, WebSocketException, asyncio.TimeoutError) as e:  # the URL holds the listenKey: not logged
                log.warning("user stream: %s; reconnecting", type(e).__name__)
                await asyncio.sleep(2)

    def close(self):
        super().close()
        if self.listen:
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
            except (OSError, WebSocketException, asyncio.TimeoutError) as e:
                log.warning("book stream: %s; reconnecting", e)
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
    """Places orders through a backend and appends JSONL rows to `path`: one "order" row with the book seen at send
    and the send/ack times (local ms; `offset` = exchange clock - local), and one "fill" row per fill."""

    def __init__(self, ex: Execution, books, path, clock=time.time):
        self.ex, self.books, self.path, self.clock = ex, books, str(path), clock
        self.got, self.cond, self._write_lock = {}, threading.Condition(), threading.Lock()
        self._stop, self._thread = threading.Event(), None
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)

    def _ms(self) -> int:
        return round(self.clock() * 1000)

    def _write(self, row: dict):
        with self._write_lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def place(self, symbol: str, side: str, quantity, **kw) -> dict:
        book = self.books.get(symbol)
        row = {"kind": "order", "backend": self.ex.name, "symbol": symbol, "side": side, "qty": float(quantity),
               "type": kw.get("type", "MARKET"), "book": copy.deepcopy(book), "offset": self.ex.offset_ms,
               "sent": self._ms()}
        try:
            ack = self.ex.place(symbol, side, quantity, **kw)
        except bn.BinanceError as e:
            self._write({**row, "ack": self._ms(), "error": str(e), "code": e.code})
            raise
        self._write({**row, "ack": self._ms(), "orderId": ack["orderId"], "status": ack.get("status")})
        return ack

    def start(self):
        self._thread = threading.Thread(target=self._drain, daemon=True, name="recorder")
        self._thread.start()
        return self

    def _drain(self):
        while not self._stop.is_set():
            try:
                f = self.ex.fills.get(timeout=0.2)
            except queue.Empty:
                continue
            self._write({"kind": "fill", "backend": self.ex.name, **f})
            with self.cond:
                self.got.setdefault(f["orderId"], []).append(f)
                self.cond.notify_all()

    def wait_filled(self, order_id, qty: float, timeout: float = 10.0) -> list:
        """The fills of `order_id` once they add up to `qty`, or what arrived within `timeout` seconds."""
        deadline = time.monotonic() + timeout
        with self.cond:
            while sum(f["qty"] for f in self.got.get(order_id, [])) < qty - 1e-12:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self.cond.wait(left)
            return list(self.got.get(order_id, []))

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
