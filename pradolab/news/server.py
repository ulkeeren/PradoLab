"""HTTP API on 127.0.0.1 (aiohttp): query, Server-Sent Events stream, source health, calendar, and the page.

GET /api/news?since&until&topic&symbol&source&q&limit   since/until: UTC ms or ISO 8601; q: FTS5 query
GET /api/news/stream?topic&symbol&source&q              SSE, one `item` event per new story; resumes after
                                                        Last-Event-ID (the item's seq) on reconnect
GET /api/sources                                        per-source health
GET /api/events?from&to                                 calendar events (default: now .. +7 days)
GET /api/topics                                         topic names from the config (for the page's filter)

Only requests whose Host header is 127.0.0.1:<port> or localhost:<port> are served (403 otherwise), so a web page
cannot read the API through DNS rebinding.
"""
import asyncio
import json
from pathlib import Path

from aiohttp import web

from .adapters import iso_ms
from .model import now_ms
from .service import Filters

PAGE = Path(__file__).with_name("static") / "index.html"


MAX_MS = 10**15  # ~ year 33658: anything larger is a typo, and SQLite integers end at 2**63


def _int(v: str | None) -> int | None:
    """A plain ASCII integer ('²'.isdigit() is True, int('²') fails), else None."""
    if v and v.isascii() and v.lstrip("-").isdigit():
        return int(v)
    return None


def _time(v, name):
    if v is None or v == "":
        return None
    n = _int(v)
    if n is not None:
        if abs(n) > MAX_MS:
            raise web.HTTPBadRequest(text=f"{name}: {v[:30]}... is out of range")
        return n
    ms = iso_ms(v)
    if ms is None:
        raise web.HTTPBadRequest(text=f"{name}: expected UTC ms or ISO 8601, got {v!r}")
    return ms


def _limit(v, default=100, cap=1000) -> int:
    try:
        return max(1, min(cap, int(v))) if v else default
    except ValueError:
        raise web.HTTPBadRequest(text=f"limit must be an integer, got {v!r}") from None


def _json(data) -> web.Response:
    return web.json_response(data, dumps=lambda x: json.dumps(x, ensure_ascii=False))


def sse(item: dict) -> bytes:
    return f"id: {item['seq']}\nevent: item\ndata: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8")


def make_app(svc) -> web.Application:
    """`svc` is a Pipeline/Service: needs .store, .subscribe/.unsubscribe and (for /api/sources) .health_rows."""

    async def page(_):
        return web.FileResponse(PAGE)

    async def news(req):
        qs, f = req.query, Filters.from_query(req.query)
        items = svc.store.query(since=_time(qs.get("since"), "since"), until=_time(qs.get("until"), "until"),
                                limit=_limit(qs.get("limit")), **f.kwargs())
        return _json({"items": items})

    async def stream(req):
        f = Filters.from_query(req.query)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                                           "X-Accel-Buffering": "no"})
        await resp.prepare(req)
        q = svc.subscribe()  # subscribe before the replay query so nothing falls between them
        try:
            last = _int(req.headers.get("Last-Event-ID") or req.query.get("after"))
            sent = 0
            if last is not None and 0 <= last <= MAX_MS:
                sent = last
                while True:  # page through everything after `last`, not just the first 500
                    batch = svc.store.query(after_seq=sent, limit=500, **f.kwargs())
                    for it in batch:
                        await resp.write(sse(it))
                    if batch:
                        sent = batch[-1]["seq"]
                    if len(batch) < 500:
                        break
            await resp.write(b": connected\n\n")
            while not q.dropped:
                try:
                    it = await asyncio.wait_for(q.get(), 15)
                except TimeoutError:
                    await resp.write(b": ping\n\n")  # keeps proxies and the browser from timing out
                    continue
                if q.dropped:  # fell behind: end the stream; the client reconnects and replays from its last id
                    break
                if it["seq"] > sent and f.match(it):
                    await resp.write(sse(it))
                    sent = it["seq"]
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            svc.unsubscribe(q)
        return resp

    async def sources(_):
        return _json({"sources": svc.health_rows()})

    async def events(req):
        frm = _time(req.query.get("from"), "from") or now_ms()
        to = _time(req.query.get("to"), "to") or frm + 7 * 86400_000
        return _json({"events": svc.store.events(frm, to, _limit(req.query.get("limit"), 500, 5000))})

    async def topics(_):
        return _json({"topics": sorted(svc.cfg.get("topics", {}))})

    @web.middleware
    async def local_host_only(req, handler):
        port = (req.transport.get_extra_info("sockname") or (None, None))[1] if req.transport else None
        if req.headers.get("Host", "") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            raise web.HTTPForbidden(text="this API answers only to 127.0.0.1 / localhost")
        return await handler(req)

    app = web.Application(middlewares=[local_host_only])
    app.add_routes([web.get("/", page), web.get("/api/news", news), web.get("/api/news/stream", stream),
                    web.get("/api/sources", sources), web.get("/api/events", events), web.get("/api/topics", topics)])
    return app
