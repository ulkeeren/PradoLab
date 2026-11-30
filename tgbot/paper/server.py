"""Paper trading server: a local HTTP API on Binance USDT-M REST paths, filled against live public market data.

State lives in <root>/paper/: state.json (balance, positions, open orders, last marks; rewritten atomically after
every change, so a restart resumes where it stopped), fills.jsonl, funding.jsonl and orders.jsonl (orders that
left the book: filled, canceled, expired; append-only logs).

Market data comes from the server's own websocket connections, only for symbols with open orders or positions (and
the symbol of an order being placed): <sym>@depth20@100ms on /public/stream for fills, <sym>@aggTrade and
<sym>@markPrice@1s on /market/stream for resting limits and trailing stops, mark price, funding and liquidation. A change of symbols
reconnects. Nothing but these public streams goes to Binance; no API key is used. Binds to 127.0.0.1 only.
"""
import asyncio
import json
import logging
import os
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from ..record.futures import load_brackets
from .core import Paper, Reject, new_state, parse_order, parse_symbol

log = logging.getLogger("tgbot.paper")

PUBLIC = "wss://fstream.binance.com/public/stream?streams="
MARKET = "wss://fstream.binance.com/market/stream?streams="
FRESH_MS = 5_000  # an order waits for a book and a mark younger than this
WAIT_S = 15.0
SAVE_EVERY_S = 5.0  # marks, funding rate and trailing-stop extremes are saved at least this often


def now_ms() -> int:
    return int(time.time() * 1000)


def _limit(params: dict) -> int:
    return max(1, min(int(params.get("limit") or 50), 1000))


class Service:
    def __init__(self, root, balance: float = 10_000.0, taker_bps: float = 5.0, maker_bps: float = 2.0):
        self.dir = os.path.join(root, "paper")
        os.makedirs(self.dir, exist_ok=True)
        self.state_path = os.path.join(self.dir, "state.json")
        try:
            with open(self.state_path, encoding="utf-8") as f:
                state = json.load(f)  # a corrupt file stops the server rather than starting a fresh account
        except FileNotFoundError:
            state = new_state(balance)
        self.paper = Paper(state, load_brackets(root, "binance_futures"), taker_bps, maker_bps)
        self.lock = threading.Lock()
        self.books: dict[str, dict] = {}
        self.pending = Counter()  # symbols of orders waiting for market data
        self.saved = 0.0
        self.routes = {
            ("POST", "/fapi/v1/order"): self.order,
            ("DELETE", "/fapi/v1/order"): self.cancel,
            ("GET", "/fapi/v1/openOrders"): self.open_orders,
            ("GET", "/fapi/v2/positionRisk"): lambda _: self._read(self.paper.positions),
            ("GET", "/fapi/v2/account"): lambda _: self._read(self.paper.account),
            ("GET", "/fapi/v1/userTrades"): self.fills,
            ("GET", "/fapi/v1/allOrders"): self.all_orders,
            ("POST", "/fapi/v1/leverage"): lambda p: self._write(self.paper.set_leverage, parse_symbol(
                p.get("symbol")), p.get("leverage")),
            ("POST", "/fapi/v1/marginType"): lambda p: self._write(self.paper.set_margin_type, parse_symbol(
                p.get("symbol")), p.get("marginType")),
        }

    # --- persistence (callers hold the lock) -------------------------------------------------------------------
    def commit(self, fills=(), funding=()):
        self._append("fills.jsonl", fills)  # log first: a crash in between leaves a log line, never a lost fill
        self._append("funding.jsonl", funding)
        self._append("orders.jsonl", self.paper.closed)
        self.paper.closed.clear()
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.paper.s, f)
            f.flush()
            os.fsync(f.fileno())  # without it a power cut can leave the renamed file full of zero bytes
        os.replace(tmp, self.state_path)
        self.saved = time.time()

    def _append(self, name: str, rows):
        if rows:
            with open(os.path.join(self.dir, name), "a", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
                f.flush()
                os.fsync(f.fileno())

    # --- requests ----------------------------------------------------------------------------------------------
    def _read(self, fn, *args):
        with self.lock:
            return fn(*args)

    def _write(self, fn, *args):
        with self.lock:
            out = fn(*args)
            self.commit()
            return out

    def order(self, params: dict) -> dict:
        req = parse_order(params)
        sym = req["symbol"]
        with self.lock:
            self.pending[sym] += 1
        try:
            deadline = time.time() + WAIT_S
            while not self._fresh(sym):
                if time.time() > deadline:
                    raise Reject(-1007, f"No market data for {sym} within {WAIT_S:.0f} s (unknown symbol or feed down).")
                time.sleep(0.1)
            with self.lock:
                order, fills = self.paper.place(req, self.books[sym], now_ms())
                self.commit(fills)
            return {**order, "fills": fills}
        finally:
            with self.lock:
                self.pending[sym] -= 1

    def _fresh(self, sym: str) -> bool:
        t = now_ms() - FRESH_MS
        with self.lock:
            book, mark = self.books.get(sym), self.paper.s["marks"].get(sym)
            return book is not None and mark is not None and book["time"] > t and mark["time"] > t

    def cancel(self, params: dict) -> dict:
        return self._write(lambda: self.paper.cancel(parse_symbol(params.get("symbol")), params.get("orderId"),
                                                     now_ms()))

    def open_orders(self, params: dict) -> list:
        sym = parse_symbol(params["symbol"]) if params.get("symbol") else None
        return self._read(self.paper.open_orders, sym)

    def fills(self, params: dict) -> list:
        return self._log("fills.jsonl", params)[-_limit(params):]

    def all_orders(self, params: dict) -> list:
        """Open orders and the ones that left the book (orders.jsonl), oldest first."""
        rows = self._log("orders.jsonl", params) + self.open_orders(params)
        return sorted(rows, key=lambda o: o["orderId"])[-_limit(params):]

    def _log(self, name: str, params: dict) -> list:
        sym = parse_symbol(params["symbol"]) if params.get("symbol") else None
        path = os.path.join(self.dir, name)
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:  # shortcut: reads the whole log; fine for a paper account's volume
            return [r for r in map(json.loads, f) if sym is None or r["symbol"] == sym]

    # --- market data -------------------------------------------------------------------------------------------
    def symbols(self) -> list[str]:
        with self.lock:
            return sorted(self.paper.symbols() | {s for s, n in self.pending.items() if n > 0})

    def handle(self, d: dict):
        """One websocket payload (the "data" of a combined-stream message)."""
        kind, sym, now = d.get("e"), d.get("s"), now_ms()
        if kind == "depthUpdate":
            book = {"bids": [[float(p), float(q)] for p, q in d["b"]], "asks": [[float(p), float(q)] for p, q in d["a"]],
                    "time": now}
            with self.lock:
                self.books[sym] = book
        elif kind == "aggTrade":
            with self.lock:
                book = self.books.get(sym)
                fresh = book if book and book["time"] > now - FRESH_MS else None  # a trailing stop fills on it
                fills = self.paper.on_trade(sym, float(d["p"]), float(d["q"]), int(d["T"]), fresh)
                if fills or self.paper.closed:
                    self.commit(fills)
        elif kind == "markPriceUpdate":
            with self.lock:
                funding, fills = self.paper.on_mark(sym, float(d["p"]), float(d.get("r") or 0), int(d["T"]), now)
                if funding or fills or self.paper.closed or time.time() - self.saved > SAVE_EVERY_S:
                    self.commit(fills, funding)

    async def _stream(self, base: str, kinds: list[str]):
        backoff = 1.0
        while True:
            syms = self.symbols()
            if not syms:
                await asyncio.sleep(0.2)
                continue
            url = base + "/".join(f"{s.lower()}@{k}" for s in syms for k in kinds)
            try:
                async with connect(url, max_size=None) as ws:  # permessage-deflate is negotiated by default
                    log.info("subscribed %s", url)
                    backoff = 1.0
                    while self.symbols() == syms:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), 1.0)
                        except TimeoutError:
                            continue
                        try:
                            self.handle(json.loads(raw).get("data") or {})
                        except Exception:  # keep the feed alive; the traceback goes to the console
                            log.exception("bad message %.200s", raw)
            except asyncio.CancelledError:
                raise
            except (WebSocketException, OSError, TimeoutError) as e:
                log.warning("%s dropped: %r; reconnecting in %.0fs", base, e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)

    async def _feed(self):
        await asyncio.gather(self._stream(PUBLIC, ["depth20@100ms"]),
                             self._stream(MARKET, ["aggTrade", "markPrice@1s"]))

    def start_feed(self) -> threading.Thread:
        t = threading.Thread(target=asyncio.run, args=(self._feed(),), name="paper-feed", daemon=True)
        t.start()
        return t


class Handler(BaseHTTPRequestHandler):
    svc: Service = None  # set by make_server

    def log_message(self, fmt, *args):
        log.debug("%s " + fmt, self.address_string(), *args)

    def _reply(self, code: int, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _route(self, method: str):
        url = urlsplit(self.path)
        fn = self.svc.routes.get((method, url.path))
        if fn is None:
            return self._reply(404, {"code": -1, "msg": f"{method} {url.path} not found"})
        params = dict(parse_qsl(url.query))  # Binance style: query string and/or form body
        n = int(self.headers.get("Content-Length") or 0)
        if n:
            params.update(parse_qsl(self.rfile.read(n).decode()))
        try:
            self._reply(200, fn(params))
        except Reject as e:
            self._reply(400, {"code": e.code, "msg": str(e)})
        except (ValueError, KeyError) as e:
            self._reply(400, {"code": -1100, "msg": f"{type(e).__name__}: {e}"})
        except Exception as e:  # keep serving
            log.exception("request failed")
            self._reply(500, {"code": -1000, "msg": f"{type(e).__name__}: {e}"})

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def do_DELETE(self):
        self._route("DELETE")


def make_server(svc: Service, host: str = "127.0.0.1", port: int = 8060) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), type("BoundHandler", (Handler,), {"svc": svc}))
