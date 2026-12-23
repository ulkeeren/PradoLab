"""Live market data for the paper server: which websocket to open and how to read it, per exchange (TG-63).

`streams(symbols)` gives the connections as (url, messages to send after connecting), `parse(message)` turns one message
into the payloads the server's `handle` knows from Binance: depthUpdate (the best 20 levels a side), aggTrade and
markPriceUpdate (mark, funding rate, next settlement). Symbols, prices and quantities come out in our spelling and units
(BTCUSDT, 1000PEPEUSDT; coins, not OKX's contracts). `streams` starts every connection from an empty state.

Kept alive by the traffic itself: marks arrive at least every few seconds and `websockets` answers and sends pings.
"""
import time

from .. import venues
from ..record.futures import load_brackets, request_json

LEVELS = 20


class Binance:
    PUBLIC = "wss://fstream.binance.com/public/stream?streams="
    MARKET = "wss://fstream.binance.com/market/stream?streams="

    def __init__(self, root=None):
        pass

    def lists(self, sym: str) -> bool:
        return True  # an unknown symbol simply gets no data

    def streams(self, syms):
        return [(base + "/".join(f"{s.lower()}@{k}" for s in syms for k in kinds), [])
                for base, kinds in ((self.PUBLIC, ["depth20@100ms"]), (self.MARKET, ["aggTrade", "markPrice@1s"]))]

    def parse(self, m: dict) -> list[dict]:
        return [m.get("data") or {}]


class _Other:
    """Names, units and order books shared by the other exchanges. A subclass reads messages in its own names and units."""
    size: dict = {}  # coins per contract, where sizes come in contracts

    def __init__(self, root):
        self.names = venues.names(load_brackets(root, self.venue))
        if not self.names:
            raise SystemExit(f"no contracts of {self.venue}: run python -m pradolab.record futures --root {root} "
                             f"--exchange {self.venue} --symbols BTCUSDT")

    def lists(self, sym: str) -> bool:
        return sym in self.names

    def _start(self, syms) -> list[str]:
        """The venue's names of `syms`; forgets the last connection's state."""
        self.ours: dict[str, list[str]] = {}
        for s in syms:  # PEPEUSDT and 1000PEPEUSDT are one contract
            self.ours.setdefault(self.names[s][0], []).append(s)
        self.books, self.last = {}, {}
        return list(self.ours)

    def parse(self, m: dict) -> list[dict]:
        return [self._scaled(e, sym) for e in self.read(m) for sym in self.ours[e["s"]]]

    def _scaled(self, e: dict, sym: str) -> dict:
        px = self.names[sym][1]
        qty = self.size.get(e["s"], 1.0) / px
        if e["e"] == "depthUpdate":
            return {**e, "s": sym, **{k: [[_times(p, px), _times(q, qty)] for p, q in e[k]] for k in "ba"}}
        out = {**e, "s": sym, "p": _times(e["p"], px)}
        return {**out, "q": _times(e["q"], qty)} if "q" in e else out

    def _book(self, native, snapshot: bool, bids, asks) -> dict:
        """Apply a snapshot or the changed levels (size 0 = gone) and give the best levels."""
        book = self.books[native] = ({}, {}) if snapshot else self.books[native]
        for levels, rows in zip(book, (bids, asks)):
            for price, size, *_ in rows:
                levels.pop(float(price), None)
                if float(size):
                    levels[float(price)] = float(size)
        b, a = sorted(book[0].items(), reverse=True)[:LEVELS], sorted(book[1].items())[:LEVELS]
        if b and a and b[0][0] >= a[0][0]:
            raise ConnectionError(f"{native}: crossed book, an update was missed")
        return {"e": "depthUpdate", "s": native, "b": b, "a": a}


def _times(x: float, factor: float) -> float:
    return x if factor == 1 else float(f"{x * factor:.12g}")  # 9.1169, not 9.116900000000001


def _trade(native, price, size, ts) -> dict:
    return {"e": "aggTrade", "s": native, "p": float(price), "q": float(size), "T": int(ts)}


def _mark(native, price, rate, settles) -> dict:
    return {"e": "markPriceUpdate", "s": native, "p": float(price), "r": float(rate), "T": int(settles)}


class Bybit(_Other):
    venue = "bybit_futures"

    def streams(self, syms):
        topics = [f"{t}.{s}" for s in self._start(syms) for t in ("orderbook.50", "publicTrade", "tickers")]
        return [("wss://stream.bybit.com/v5/public/linear", [{"op": "subscribe", "args": topics}])]

    def read(self, m):
        topic, d = m.get("topic", ""), m.get("data")
        if topic.startswith("orderbook"):
            return [self._book(d["s"], m["type"] == "snapshot", d["b"], d["a"])]
        if topic.startswith("publicTrade"):
            return [_trade(t["s"], t["p"], t["v"], t["T"]) for t in d]
        if topic.startswith("tickers"):  # a delta leaves out what did not change
            t = self.last.setdefault(d["symbol"], {})
            t.update(d)
            return [_mark(d["symbol"], t["markPrice"], t["fundingRate"], t["nextFundingTime"])]
        return []


class Okx(_Other):
    venue = "okx_futures"

    def __init__(self, root, get=request_json):
        super().__init__(root)
        self.size = venues.okx_contracts(get)

    def streams(self, syms):
        args = [{"channel": c, "instId": s} for s in self._start(syms)
                for c in ("books", "trades", "funding-rate", "mark-price")]
        return [("wss://ws.okx.com/ws/v5/public", [{"op": "subscribe", "args": args}])]

    def read(self, m):
        if "data" not in m:
            return []
        channel, native, rows = m["arg"]["channel"], m["arg"]["instId"], m["data"]
        if channel == "books":
            return [self._book(native, m["action"] == "snapshot", d["bids"], d["asks"]) for d in rows]
        if channel == "trades":
            return [_trade(native, t["px"], t["sz"], t["ts"]) for t in rows]
        self.last.setdefault(native, {}).update(rows[-1])  # fundingTime is the next settlement, fundingRate its rate
        t = self.last[native]
        return [_mark(native, t["markPx"], t["fundingRate"], t["fundingTime"])] if {"markPx", "fundingTime"} <= t.keys() else []


class Hyperliquid(_Other):
    venue = "hyperliquid_futures"

    def streams(self, syms):
        self.since = time.time() * 1000
        kinds = ({"type": "l2Book", "fast": True}, {"type": "trades"}, {"type": "activeAssetCtx"})
        return [("wss://api.hyperliquid.xyz/ws", [{"method": "subscribe", "subscription": {**k, "coin": s}}
                                                  for s in self._start(syms) for k in kinds])]

    def read(self, m):
        channel, d = m.get("channel"), m.get("data")
        if channel == "l2Book":  # always the whole book; without `fast` it came only every 18 s (measured 2026-12-23),
            # with it every 0.5 s but 5 levels a side: a larger market order is refused
            b, a = ([(float(x["px"]), float(x["sz"])) for x in side] for side in d["levels"])
            return [{"e": "depthUpdate", "s": d["coin"], "b": b, "a": a}]
        if channel == "trades":  # the first message repeats trades from before we listened
            return [_trade(t["coin"], t["px"], t["sz"], t["time"]) for t in d if t["time"] >= self.since]
        if channel == "activeAssetCtx":  # settles every full hour; pays on the oracle price, we use the mark
            hour = venues.HOUR_MS
            return [_mark(d["coin"], d["ctx"]["markPx"], d["ctx"]["funding"], (int(time.time() * 1000) // hour + 1) * hour)]
        return []


FEEDS = {"binance_futures": Binance, "bybit_futures": Bybit, "okx_futures": Okx, "hyperliquid_futures": Hyperliquid}

