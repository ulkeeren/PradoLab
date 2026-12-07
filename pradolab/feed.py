"""Binance aggTrade websocket feed.

One FeedShard = one websocket connection carrying up to ~200 streams. Shards run
as asyncio tasks in a single event loop; each message is parsed once and pushed
onto the queue of the worker thread that owns the symbol.
"""
import asyncio
import json
import logging
import time

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

log = logging.getLogger("pradolab.feed")

WS_BASE = "wss://fstream.binance.com/market/stream?streams="


class FeedStats:
    def __init__(self, clock_offset_ms: float = 0.0):
        self.clock_offset_ms = clock_offset_ms
        self.msgs = 0
        self.reconnects = 0
        self.bad_msgs = 0
        self.lag_ms: list[float] = []  # local receive time - exchange event time

    def drain_lag(self) -> list[float]:
        lag, self.lag_ms = self.lag_ms, []
        return lag


class FeedShard:
    def __init__(self, shard_id: int, symbols: list[str], routes: dict, stats: FeedStats):
        """`routes` maps SYMBOL -> queue of the worker owning it."""
        self.shard_id = shard_id
        self.symbols = list(symbols)
        self.routes = routes
        self.stats = stats
        self.connected = False

    @property
    def url(self) -> str:
        # Always the /stream endpoint (even for 1 symbol) so messages are always wrapped in {"stream","data"}.
        return WS_BASE + "/".join(f"{s.lower()}@aggTrade" for s in self.symbols)

    def drop_symbols(self, symbols):
        """Stop subscribing to these on the next (re)connect; the live connection keeps carrying them until then."""
        gone = set(symbols)
        self.symbols = [s for s in self.symbols if s not in gone]

    def _handle(self, raw):
        d = json.loads(raw).get("data")
        if d is None or d.get("e") != "aggTrade":
            return
        self.stats.msgs += 1
        self.stats.lag_ms.append(time.time() * 1000 + self.stats.clock_offset_ms - d["E"])
        # (agg id, price, qty, first trade id, last trade id, trade time, buyer-is-maker)
        self.routes[d["s"]].put((d["s"], d["a"], float(d["p"]), float(d["q"]), d["f"], d["l"], d["T"], d["m"]))

    async def run(self):
        backoff = 1.0
        while True:
            if not self.symbols:
                log.info("shard %d has no symbols left, exiting", self.shard_id)
                return
            try:
                async with connect(self.url, max_size=None) as ws:
                    log.info("shard %d connected (%d streams)", self.shard_id, len(self.symbols))
                    self.connected = True
                    backoff = 1.0
                    async for raw in ws:
                        try:
                            self._handle(raw)
                        except (ValueError, KeyError):
                            self.stats.bad_msgs += 1
            except asyncio.CancelledError:
                raise
            except (WebSocketException, OSError, TimeoutError) as e:
                log.warning("shard %d dropped: %r; reconnecting in %.0fs", self.shard_id, e, backoff)
            else:
                log.warning("shard %d closed by server; reconnecting", self.shard_id)
            self.connected = False
            self.stats.reconnects += 1
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 30.0)
