"""The pipeline: sources -> archive -> normalize -> dedup -> enrich -> store -> live subscribers, plus a monitor line.

Everything runs on one asyncio loop. SQLite writes happen on the loop too (about a millisecond each); FinBERT, the
only slow step, runs in a thread.
"""
import asyncio
import logging
import os
import statistics
import time

import aiohttp

from . import adapters
from .config import MissingSecret, Secrets, max_age_s, trust_rank
from .enrich import SymbolLinker, TopicTagger, latest_universe, make_scorer
from .model import Deduper, Event, Item, RawItem, normalize, now_ms
from .store import Archive, Store, news_dir

log = logging.getLogger("pradolab.news")


class Filters:
    """The same filters for /api/news and the live stream."""

    def __init__(self, topic=None, symbol=None, source=None, q=None):
        self.topic, self.symbol, self.source = topic or None, (symbol or "").upper() or None, source or None
        self.q = (q or "").strip() or None  # blank means no text filter (a blank FTS query is a syntax error)
        self.words = [w.casefold() for w in (q or "").split()]

    @classmethod
    def from_query(cls, qs) -> "Filters":
        return cls(qs.get("topic"), qs.get("symbol"), qs.get("source"), qs.get("q"))

    def match(self, item: dict) -> bool:
        if self.topic and self.topic not in item["topics"]:
            return False
        if self.symbol and self.symbol not in item["symbols"]:
            return False
        if self.source and self.source != item["source_id"]:
            return False
        if self.words:  # shortcut: all words as substrings on the live stream; FTS syntax only in /api/news
            hay = f"{item['title']} {item['text']}".casefold()
            return all(w in hay for w in self.words)
        return True

    def kwargs(self) -> dict:
        return {"topic": self.topic, "symbol": self.symbol, "source": self.source, "q": self.q}


class Subscriber(asyncio.Queue):
    """A live-stream client's queue. `dropped` is set when it fell `queue_size` items behind: the server then ends
    that stream and the browser's EventSource reconnects with Last-Event-ID, replaying the gap from the store."""
    dropped = False


class Pipeline:
    """Ingest logic without any I/O besides the store: what the tests drive directly."""
    queue_size = 1000

    def __init__(self, cfg: dict, store: Store, root=None, archive: Archive | None = None, universe=None):
        self.cfg, self.store, self.root, self.archive = cfg, store, root, archive
        svc = cfg.get("service", {})
        self.deduper = Deduper(window_ms=int(svc.get("dedup_window_h", 24) * 3600_000),
                               threshold=float(svc.get("near_dup_threshold", 0.6)))
        for r in store.recent(now_ms() - self.deduper.window_ms):
            self.deduper.add(r["id"], r["title"], r["text"], r["received_at"], r["source_id"])
        self.tagger = TopicTagger(cfg.get("topics", {}))
        s = cfg.get("sentiment", {})
        self.scorer = make_scorer(s.get("scorer", "lexicon"), s.get("model", ""))
        self.aliases = cfg.get("symbols", {}).get("aliases", {})
        self.universe_path = ""
        self.linker = SymbolLinker(universe or [], self.aliases)
        if universe is None:
            self.reload_universe()
        self.subscribers: set[Subscriber] = set()
        self.trust = {s["id"]: trust_rank(s) for s in cfg.get("source", [])}
        self.max_age = {s["id"]: max_age_s(s) for s in cfg.get("source", [])}
        self.health: dict[str, adapters.Health] = {}
        self.new_items = 0
        self.dups = 0

    def reload_universe(self) -> None:
        if not self.root:
            return
        path, symbols = latest_universe(self.root)
        if path != self.universe_path:
            self.universe_path = path
            self.linker = SymbolLinker(symbols, self.aliases)
            log.info("symbol universe: %d symbols from %s", len(symbols), os.path.basename(path) or "(none)")

    async def ingest(self, x: RawItem | Event) -> Item | None:
        """Store one entry; returns the new Item, or None for events and duplicates."""
        if isinstance(x, Event):
            self.store.upsert_event(x)
            return None
        if self.archive:
            self.archive.add(x)
        h = self.health.get(x.source_id)
        item = normalize(x)
        if h:  # before dedup: carrying a story another source had first is still this source's activity
            h.newest_at = max(h.newest_at or 0, item.published_at or item.received_at)
        dup = (self.store.id_for_dedup_key(item.dedup_key)
               or self.deduper.match(item.title, item.text, item.received_at, item.source_id))
        if dup:
            self.store.add_seen(dup, x.source_id, x.received_at)
            self.dups += 1
            if h:
                h.dups += 1
            # A more trusted source's copy (CoinDesk's RSS after a random post linking to it) takes over the content;
            # the first-seen time and source stay. The live stream already carried the first version: not resent.
            if self.trust.get(x.source_id, 0) > self.trust.get(self.store.source_of(dup), 0):
                await self.enrich(item)
                self.store.take_over(dup, item)
                self.deduper.add(dup, item.title, item.text, item.received_at, item.source_id)
            return None
        await self.enrich(item)
        if self.store.insert(item) is None:  # same URL arrived in the meantime
            return None
        self.deduper.add(item.id, item.title, item.text, item.received_at, item.source_id)
        self.new_items += 1
        if h:
            h.items += 1
            if not item.backfill and item.published_at:
                h.latencies.append(item.received_at - item.published_at)
        d = item.to_dict()
        for q in list(self.subscribers):
            try:
                q.put_nowait(d)
            except asyncio.QueueFull:  # a stuck client: drop it rather than grow memory; its stream ends
                q.dropped = True
                self.subscribers.discard(q)
        return item

    async def enrich(self, item: Item) -> None:
        body = f"{item.title}\n{item.text}"
        item.topics = self.tagger.tag(body)
        item.symbols = self.linker.link(body)
        if self.scorer.blocking:
            item.sentiment = await asyncio.to_thread(self.scorer.score, item.title, item.text)
        else:
            item.sentiment = self.scorer.score(item.title, item.text)

    def subscribe(self) -> Subscriber:
        q = Subscriber(maxsize=self.queue_size)
        self.subscribers.add(q)
        return q

    def unsubscribe(self, q) -> None:
        self.subscribers.discard(q)


class Service(Pipeline):
    """The long-running process: owns the HTTP session, one task per enabled source, the monitor and the archive."""

    def __init__(self, cfg: dict, root, env_file=".env"):
        d = news_dir(root)
        super().__init__(cfg, Store(os.path.join(d, "news.db")), root=root, archive=Archive(os.path.join(d, "raw")))
        self.dir = d
        self.secrets = Secrets(env_file)
        self.sources: list[adapters.Source] = []
        self.started = time.time()

    def build_sources(self, http: adapters.Http) -> list[adapters.Source]:
        reg = adapters.registry()
        out = []
        for s in self.cfg.get("source", []):
            if not s.get("enabled", True):
                continue
            src = reg[s["type"]](dict(s, _dir=self.dir), http, self.secrets)
            self.health[src.id] = src.health
            out.append(src)
        return out

    async def pump(self, src: adapters.Source) -> None:
        try:
            async for x in src.items():
                try:
                    await self.ingest(x)
                except Exception:  # one bad item must not stop the source
                    log.exception("%s: ingest failed", src.id)
        except (adapters.SourceDisabled, MissingSecret) as e:
            msg = f"disabled: {e}" if isinstance(e, adapters.SourceDisabled) else f"disabled: missing {e.args[0]}"
            src.health.status, src.health.last_error = "disabled", msg
            log.warning("%s %s", src.id, msg)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            src.error(e)
            log.exception("%s: stopped", src.id)

    def health_rows(self) -> list[dict]:
        now = now_ms()
        stats = self.store.source_stats(now - 3600_000)
        rows = []
        for src in self.sources:
            h, st = src.health, stats.get(src.id, {"items": 0, "latencies": []})
            lat = sorted(st["latencies"])
            # age of the newest item; with none yet, how long the source has run without one
            age = (now - (h.newest_at or h.started_at)) / 1000
            limit = self.max_age.get(src.id)
            rows.append({
                "id": src.id, "type": src.type, "status": h.status, "last_ok": h.last_ok, "last_error": h.last_error,
                "last_error_at": h.last_error_at, "errors": h.errors, "items": h.items, "dups": h.dups,
                "items_per_hour": st["items"], "latency_p50_s": _q(lat, 0.5), "latency_p95_s": _q(lat, 0.95),
                "newest_at": h.newest_at, "newest_age_s": round(age), "max_age_s": limit,
                "stale": bool(limit is not None and h.status != "disabled" and age > limit),
            })
        return rows

    def status_line(self, rate: float, dups: int, lat: list) -> str:
        rows = self.health_rows()
        down = [f"{r['id']}({r['status']})" for r in rows if r["status"] in ("error", "disabled")]
        stale = [f"{r['id']}({_age(r['newest_age_s'])})" for r in rows if r["stale"]]
        up = sum(r["status"] == "ok" and not r["stale"] for r in rows)
        detail = "; ".join(x for x in (f"down: {', '.join(down)}" if down else "",
                                       f"stale: {', '.join(stale)}" if stale else "") if x)
        median = f"{statistics.median(lat) / 1000:.0f} s" if lat else "n/a"
        return (f"news: {rate:.1f} items/min, {dups} dups, sources {up} up / {len(down)} down / {len(stale)} stale"
                + (f" [{detail}]" if detail else "") + f", median latency {median}")

    async def monitor(self, every: float = 30.0) -> None:
        last_items = last_dups = 0
        while True:
            await asyncio.sleep(every)
            lat = [x for s in self.sources for x in s.health.latencies]
            for s in self.sources:
                s.health.latencies.clear()
            try:
                log.info("%s", self.status_line((self.new_items - last_items) * 60 / every, self.dups - last_dups,
                                                lat))
            except Exception:
                log.exception("monitor line failed")
            last_items, last_dups = self.new_items, self.dups
            try:
                self.store.save_health(self.health_rows())
                self.reload_universe()
            except Exception:
                log.exception("monitor housekeeping failed")

    async def flush_archive(self, every: float = 5.0) -> None:
        """Never stops the service: a locked file (antivirus, OneDrive) or a lost disk keeps the lines buffered
        (bounded) for the next try."""
        failing = False
        while True:
            await asyncio.sleep(every)
            try:
                self.archive.flush()
                if failing:
                    log.info("raw archive writes work again")
                failing = False
            except Exception as e:
                if not failing:
                    log.warning("raw archive flush failed (%s: %s); keeping %s lines for the next try",
                                type(e).__name__, e, getattr(self.archive, "size", "?"))
                failing = True

    async def run(self, port: int = 8070, host: str = "127.0.0.1") -> None:
        from aiohttp import web

        from .server import make_app
        svc = self.cfg.get("service", {})
        ua = svc.get("user_agent", "PradoLab-news/0.1")
        conn = aiohttp.TCPConnector(ssl=adapters.ssl_context(), limit_per_host=4)
        async with aiohttp.ClientSession(headers={"User-Agent": ua}, connector=conn) as session:
            http = adapters.Http(session, float(svc.get("host_gap_s", 1.0)), svc.get("host_gaps", {}),
                                 max_bytes=int(float(svc.get("max_response_mb", 10)) * 2**20))
            self.sources = self.build_sources(http)
            runner = web.AppRunner(make_app(self), access_log=None)  # the page polls; keep the monitor log readable
            await runner.setup()
            await web.TCPSite(runner, host, port).start()
            log.info("news service: %d sources, http://%s:%d, data %s", len(self.sources), host, port, self.dir)
            tasks = [asyncio.create_task(self.pump(s), name=s.id) for s in self.sources]
            tasks += [asyncio.create_task(self.monitor()), asyncio.create_task(self.flush_archive())]
            try:
                await asyncio.gather(*tasks)
            finally:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                # each step on its own: a failing archive write must not leave the store or the web server open
                for what, step in (("archive flush", self.archive.flush),
                                   ("health save", lambda: self.store.save_health(self.health_rows()))):
                    try:
                        step()
                    except Exception:
                        log.exception("shutdown: %s failed", what)
                try:
                    await runner.cleanup()
                except Exception:
                    log.exception("shutdown: web server cleanup failed")
                self.store.close()


def _age(seconds: float) -> str:
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.0f}h" if seconds < 172800 else f"{seconds / 86400:.0f}d"


def _q(sorted_ms: list, q: float) -> float | None:
    if not sorted_ms:
        return None
    return round(sorted_ms[min(len(sorted_ms) - 1, int(q * len(sorted_ms)))] / 1000, 1)
