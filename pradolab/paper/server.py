"""Paper trading server: a local HTTP API on Binance USDT-M REST paths, filled against live public market data of
Binance, Bybit, OKX or Hyperliquid (one server and one account per exchange; feeds.py).

State lives in <root>/paper/ (other exchanges: <root>/paper/<exchange>/): state.json (balance, positions, open orders, last marks; rewritten atomically after
every change, so a restart resumes where it stopped), fills.jsonl, funding.jsonl and orders.jsonl (orders that
left the book: filled, canceled, expired; append-only logs).

Market data comes from the server's own websocket connections, only for symbols with open orders or positions (and
the symbol of an order being placed): <sym>@depth20@100ms on /public/stream for fills, <sym>@aggTrade and
<sym>@markPrice@1s on /market/stream for resting limits and trailing stops, mark price, funding and liquidation. A change of symbols
reconnects. The other exchanges' streams are in feeds.py. Nothing but these public streams goes to an exchange; no API
key is used. Binds to 127.0.0.1 only.

An order takes effect one round trip to the exchange after it was sent (the ping time of these connections), on the book
of that moment; so does a cancel.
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

from .. import venues
from ..record.futures import load_brackets, request_json
from .core import Paper, Reject, mid, new_state, parse_order, parse_symbol
from .feeds import FEEDS

log = logging.getLogger("pradolab.paper")

FRESH_MS = 5_000  # an order waits for a book and a mark younger than this
TRIGGER_FRESH_MS = 1_000  # a triggered trailing stop fills on a book this fresh, else on the next one
LOGS = ("fills.jsonl", "funding.jsonl", "orders.jsonl")
WAIT_S = 15.0
PUBLISH_MS = 120_000  # a settlement (on the full hour) can be looked up by then
SAVE_EVERY_S = 5.0  # marks, funding rate and trailing-stop extremes are saved at least this often


def now_ms() -> int:
    return int(time.time() * 1000)


def _limit(params: dict) -> int:
    return max(1, min(int(params.get("limit") or 50), 1000))


def _rows(lines) -> list[dict]:
    """The rows of a JSONL log; a torn line (power cut) is skipped."""
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def _replace(path: str, text: str):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())  # without it a power cut can leave the renamed file full of zero bytes
    os.replace(tmp, path)


class Service:
    def __init__(self, root, balance: float = 10_000.0, taker_bps: float | None = None, maker_bps: float | None = None,
                 venue: str = "binance_futures", rules: dict | None = None):
        self.feed, v, home = FEEDS[venue](root), venues.VENUES[venue], venue == "binance_futures"
        self.dir = os.path.join(root, "paper") if home else os.path.join(root, "paper", venue)
        os.makedirs(self.dir, exist_ok=True)
        self.state_path = os.path.join(self.dir, "state.json")
        try:
            with open(self.state_path, encoding="utf-8") as f:
                state = json.load(f)  # a corrupt file stops the server rather than starting a fresh account
        except FileNotFoundError:
            state = new_state(balance)
        self.paper = Paper(state, load_brackets(root, venue) if home else venues.brackets(root, venue),
                           v.taker_bps if taker_bps is None else taker_bps,
                           v.maker_bps if maker_bps is None else maker_bps, venue in venues.LIQ_TO_BOOK, rules)
        self.pings: dict[int, float | None] = {}  # {connection: seconds of its last round trip, None: not measured yet}
        self.lock = threading.Lock()
        self.books: dict[str, dict] = {}
        self.pending = Counter()  # symbols of orders waiting for market data
        self.saved = 0.0
        self.unlogged = {name: [] for name in LOGS}  # rows a failed write still owes the logs
        self._repair_logs()
        self.root, self.venue = root, venue
        self.routes = {
            ("POST", "/fapi/v1/order"): self.order,
            ("DELETE", "/fapi/v1/order"): self.cancel,
            ("GET", "/fapi/v1/order"): self.query_order,
            ("GET", "/fapi/v1/openOrders"): self.open_orders,
            ("GET", "/fapi/v2/positionRisk"): lambda _: self._read(self.paper.positions),
            ("GET", "/fapi/v2/account"): lambda _: {**self._read(self.paper.account), "latencyMs": round(self.rtt() * 1e3, 1)},
            ("GET", "/fapi/v1/exchangeInfo"): self.exchange_info,
            ("GET", "/fapi/v1/userTrades"): self.fills,
            ("GET", "/fapi/v1/allOrders"): self.all_orders,
            ("POST", "/fapi/v1/leverage"): lambda p: self._write(self.paper.set_leverage, parse_symbol(
                p.get("symbol")), p.get("leverage")),
            ("POST", "/fapi/v1/marginType"): lambda p: self._write(self.paper.set_margin_type, parse_symbol(
                p.get("symbol")), p.get("marginType")),
        }

    # --- persistence (callers hold the lock) -------------------------------------------------------------------
    def commit(self, fills=(), funding=()):
        """Logs first, then the state: a crash in between leaves log rows the state lacks, which the next start drops.
        A failed write (say, another program holds state.json open) is logged and retried by the next commit, at the
        latest with the next mark price; what already happened in memory stands, and the caller still gets it."""
        for name, rows in zip(LOGS, (fills, funding, self.paper.closed)):
            self.unlogged[name] += rows
        self.paper.closed.clear()
        try:
            for name, rows in self.unlogged.items():
                self._append(name, rows)
                rows.clear()
            _replace(self.state_path, json.dumps(self.paper.s))
            self.saved = time.time()
        except OSError:
            log.exception("saving %s failed; retrying with the next update", self.dir)
            self.saved = 0.0

    def _append(self, name: str, rows):
        if not rows:
            return
        with open(os.path.join(self.dir, name), "a+b") as f:
            end, lead = f.seek(0, os.SEEK_END), b""
            if end:
                f.seek(end - 1)
                lead = b"" if f.read(1) == b"\n" else b"\n"  # after a torn line, start on a new one
            f.write(lead + "".join(json.dumps(r) + "\n" for r in rows).encode())
            f.flush()
            os.fsync(f.fileno())

    def _repair_logs(self):
        """Drops log rows the saved state never got (a crash between the log and the state write) and torn lines, so
        a restart neither repeats trade ids nor shows a fill twice."""
        s = self.paper.s
        keep = {"fills.jsonl": lambda r: r["id"] < s["nextTradeId"],
                "funding.jsonl": lambda r: r["time"] < s["marks"].get(r["symbol"], {}).get("nextFundingTime", 0),
                "orders.jsonl": lambda r: r["orderId"] < s["nextOrderId"] and str(r["orderId"]) not in s["orders"]}
        for name, ok in keep.items():
            path = os.path.join(self.dir, name)
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
            good = [r for r in _rows(lines) if ok(r)]
            if len(good) < len(lines):
                log.warning("%s: dropped %d torn rows or rows the saved state does not have", name,
                            len(lines) - len(good))
                _replace(path, "".join(json.dumps(r) + "\n" for r in good))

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
        if not self.feed.lists(sym):
            raise Reject(-1121, f"Invalid symbol {sym}: this exchange does not list it.")
        with self.lock:
            self.pending[sym] += 1
        try:
            deadline = time.time() + WAIT_S
            while not self._fresh(sym):
                if time.time() > deadline:
                    raise Reject(-1007, f"No market data for {sym} within {WAIT_S:.0f} s (unknown symbol or feed down).")
                time.sleep(0.1)
            with self.lock:
                req["arrivalMid"] = mid(self.books[sym])
            time.sleep(self.rtt())  # what we see a round trip later is the book the order meets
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
            return (book is not None and mark is not None and book["time"] > t and mark["time"] > t
                    and None not in self.pings.values())

    def rtt(self) -> float:
        return max((p or 0.0 for p in self.pings.values()), default=0.0)

    def exchange_info(self, _) -> dict:
        """The order rules in Binance's form, for clients that round to them (exec/backends.py)."""
        return {"symbols": [{"symbol": s, "status": "TRADING", "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": str(r["tick"])},
            {"filterType": "LOT_SIZE", "stepSize": str(r["step"]), "minQty": str(r["min_qty"])},
            {"filterType": "MIN_NOTIONAL", "notional": str(r["min_notional"])}]} for s, r in self.paper.rules.items()]}

    def cancel(self, params: dict) -> dict:
        time.sleep(self.rtt())
        return self._write(lambda: self.paper.cancel(parse_symbol(params.get("symbol")), params.get("orderId"),
                                                     now_ms()))

    def open_orders(self, params: dict) -> list:
        sym = parse_symbol(params["symbol"]) if params.get("symbol") else None
        return self._read(self.paper.open_orders, sym)

    def fills(self, params: dict) -> list:
        return self._log("fills.jsonl", params)[-_limit(params):]

    def query_order(self, params: dict) -> dict:
        """By orderId or origClientOrderId. shortcut: looks at the last 1000 orders only."""
        key, want = (("orderId", params["orderId"]) if params.get("orderId")
                     else ("clientOrderId", params.get("origClientOrderId")))
        for o in self.all_orders({"symbol": params.get("symbol"), "limit": 1000})[::-1]:
            if str(o.get(key)) == str(want):
                return o
        raise Reject(-2013, "Order does not exist.")

    def all_orders(self, params: dict) -> list:
        """Open orders and the ones that left the book (orders.jsonl), oldest first."""
        rows = self._log("orders.jsonl", params) + self.open_orders(params)
        return sorted(rows, key=lambda o: o["orderId"])[-_limit(params):]

    def _log(self, name: str, params: dict) -> list:
        sym = parse_symbol(params["symbol"]) if params.get("symbol") else None
        path = os.path.join(self.dir, name)
        if not os.path.exists(path):
            return []
        with self.lock, open(path, encoding="utf-8", errors="replace") as f:  # shortcut: reads the whole log
            rows = _rows(f)
        return [r for r in rows if sym is None or r.get("symbol") == sym]

    def settle_missed(self, get=request_json):
        """Funding of the settlements while the server was off, at their real rates; on the last mark seen, before the
        feed starts. Unreachable: the core charges one settlement at the last rate it saw."""
        marks = self.paper.s["marks"]
        gap = [s for s, _ in self.paper._open() if s in marks and 0 < marks[s]["nextFundingTime"] <= now_ms()]
        if gap and (wait := PUBLISH_MS - now_ms() % venues.HOUR_MS) > 0:
            log.info("waiting %d s for the last funding settlement to be published", wait // 1000)
            time.sleep(wait / 1000)
        for sym in sorted(gap):
            seen, now = marks[sym], now_ms()
            try:
                rows = venues.missed_funding(self.root, self.venue, sym, seen["nextFundingTime"], now, get)
            except Exception as e:
                log.warning("%s: missed funding not available (%r), charged once at the last rate seen", sym, e)
                continue
            events, liquidated, after = [], [], [t for t, _ in rows[1:]] + [now + 1]
            seen["fundingRate"] = 0.0  # no settlement at the expected time: nothing to pay
            for (_, rate), following in zip(rows, after):
                marks[sym]["fundingRate"] = rate
                paid, fills = self.paper.on_mark(sym, seen["markPrice"], 0.0, following, seen["time"])
                events += paid
                liquidated += fills
            log.info("%s: %d missed funding settlements, %.4f USDT", sym, len(events), sum(e["funding"] for e in events))
            with self.lock:
                self.commit(liquidated, events)

    # --- market data -------------------------------------------------------------------------------------------
    def symbols(self) -> list[str]:
        with self.lock:
            return sorted(self.paper.symbols() | {s for s, n in self.pending.items() if n > 0})

    def handle(self, d: dict):
        """One payload from the feed, in Binance's form."""
        kind, sym, now = d.get("e"), d.get("s"), now_ms()
        if kind == "depthUpdate":
            book = {"bids": [[float(p), float(q)] for p, q in d["b"]], "asks": [[float(p), float(q)] for p, q in d["a"]],
                    "time": now}
            with self.lock:
                self.books[sym] = book
                fills = self.paper.on_book(sym, book, now)  # triggered trailing stops waiting for liquidity
                if fills or self.paper.closed:
                    self.commit(fills)
        elif kind == "aggTrade":
            with self.lock:
                book = self.books.get(sym)
                fresh = book if book and book["time"] > now - TRIGGER_FRESH_MS else None  # for trailing stops
                fills = self.paper.on_trade(sym, float(d["p"]), float(d["q"]), int(d["T"]), fresh)
                if fills or self.paper.closed:
                    self.commit(fills)
        elif kind == "markPriceUpdate":
            with self.lock:
                funding, fills = self.paper.on_mark(sym, float(d["p"]), float(d.get("r") or 0), int(d["T"]), now)
                if funding or fills or self.paper.closed or time.time() - self.saved > SAVE_EVERY_S:
                    self.commit(fills, funding)

    async def _stream(self, i: int):
        backoff = 1.0
        while True:
            syms = self.symbols()
            if not syms:
                await asyncio.sleep(0.2)
                continue
            url, messages = self.feed.streams(syms)[i]
            try:
                async with connect(url, max_size=None) as ws:  # permessage-deflate is negotiated by default
                    for m in messages:
                        await ws.send(json.dumps(m))
                    log.info("subscribed %s %s", url, ",".join(syms) if messages else "")
                    backoff, pong = 1.0, await ws.ping()
                    while self.symbols() == syms:
                        if ws.latency or pong.done():
                            self.pings[i] = ws.latency or pong.result()  # `latency`: the library's own ping, every 20 s
                        try:
                            raw = await asyncio.wait_for(ws.recv(), 1.0)
                        except TimeoutError:
                            continue
                        try:
                            for event in self.feed.parse(json.loads(raw)):
                                self.handle(event)
                        except ConnectionError:  # the feed lost its place: connect again for a fresh book
                            raise
                        except Exception:  # keep the feed alive; the traceback goes to the console
                            log.exception("bad message %.200s", raw)
            except asyncio.CancelledError:
                raise
            except (WebSocketException, OSError, TimeoutError) as e:
                log.warning("%.60s dropped: %r; reconnecting in %.0fs", url, e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)

    async def _feed(self):
        await asyncio.gather(*(self._stream(i) for i in range(len(self.feed.streams([])))))

    def start_feed(self) -> threading.Thread:
        self.pings = dict.fromkeys(range(len(self.feed.streams([]))))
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
        try:
            params = dict(parse_qsl(url.query))  # Binance style: query string and/or form body
            n = int(self.headers.get("Content-Length") or 0)
            if n < 0:
                raise ValueError(f"Content-Length {n}")
            if n:
                params.update(parse_qsl(self.rfile.read(n).decode()))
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
