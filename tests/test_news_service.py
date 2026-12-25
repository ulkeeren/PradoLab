"""News pipeline, HTTP behaviour (conditional GET, politeness, backoff), API/SSE, stream and key-based adapters.
Local only: aiohttp test servers on 127.0.0.1 and fakes; no internet."""
import asyncio
import json
import time
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")

from aiohttp import ClientSession, web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from pradolab.news import adapters, keyed  # noqa: E402
from pradolab.news.config import Secrets  # noqa: E402
from pradolab.news.model import Event, RawItem  # noqa: E402
from pradolab.news.server import make_app  # noqa: E402
from pradolab.news.service import Filters, Pipeline  # noqa: E402
from pradolab.news.store import Store  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "news"
CFG = {"topics": {"fed_rates": {"keywords": ["FOMC"], "regex": [r"\bFed\b.{0,40}\brates?\b"]}},
       "symbols": {"aliases": {"bitcoin": "BTC"}}}


def pipeline() -> Pipeline:
    return Pipeline(CFG, Store(":memory:"), universe=["BTCUSDT", "ETHUSDT"])


def raw(title, source, url="", received=1_000_000, published=None, text="", native=None):
    return RawItem(source_id=source, source_type="rss", native_id=native or url or title, title=title, url=url,
                   text=text, received_at=received, published_at=published)


# ---- pipeline ----------------------------------------------------------------------------------------------------

def test_same_story_from_five_sources_is_one_item():
    p = pipeline()

    async def go():
        first = await p.ingest(raw("Fed holds rates steady as bitcoin climbs", "fed", "https://fed.gov/a",
                                   received=1000, published=400))
        dups = [
            raw("Fed holds rates steady as bitcoin climbs", "gdelt", "https://www.fed.gov/a/?utm_source=x",
                received=2000),                                                      # same URL
            raw("FED HOLDS RATES STEADY AS BITCOIN CLIMBS", "coindesk", "https://cd.com/1", received=3000),  # title
            raw("JUST IN: Fed holds rates steady as Bitcoin climbs higher", "tg", "https://t.me/x/1",
                received=4000),                                                      # near duplicate
            raw("Fed holds rates steady as bitcoin climbs", "bsky", "https://bsky.app/p/1", received=5000),
        ]
        return first, [await p.ingest(d) for d in dups]

    first, rest = asyncio.run(go())
    assert rest == [None] * 4 and p.dups == 4
    [row] = p.store.query()
    assert row["id"] == first.id and row["received_at"] == 1000 and row["first_seen_source"] == "fed"
    assert [s["source"] for s in row["also_seen_in"]] == ["gdelt", "coindesk", "tg", "bsky"]
    assert row["topics"] == ["fed_rates"] and row["symbols"] == ["BTCUSDT"]
    assert row["sentiment"]["model"] == "lexicon-v1" and row["sentiment"]["label"] == "positive"
    assert p.store.query(source="tg")[0]["id"] == first.id  # source filter sees later copies too


def test_events_are_upserted_not_items():
    p = pipeline()
    assert asyncio.run(p.ingest(Event(id="e", source_id="cal", ts=1, title="CPI"))) is None
    assert p.store.query() == [] and len(p.store.events(0, 10)) == 1


def test_filters_match_live_items():
    item = {"topics": ["fed_rates"], "symbols": ["BTCUSDT"], "source_id": "fed", "title": "Fed holds", "text": "x"}
    assert Filters(topic="fed_rates", symbol="btcusdt", source="fed", q="fed HOLDS").match(item)
    assert not Filters(topic="hacks").match(item)
    assert not Filters(q="cuts").match(item)


# ---- HTTP: conditional GET, politeness, Retry-After, backoff --------------------------------------------------------

def test_conditional_get_and_host_gap():
    seen = []

    async def feed(req):
        seen.append((time.monotonic(), req.headers.get("If-None-Match"), req.headers.get("User-Agent")))
        if req.headers.get("If-None-Match") == '"v1"':
            return web.Response(status=304)
        return web.Response(body=b"<rss/>", headers={"ETag": '"v1"', "Last-Modified": "Mon, 30 Nov 2026 10:00:00 GMT"})

    async def go():
        app = web.Application()
        app.router.add_get("/feed", feed)
        async with TestServer(app) as srv, ClientSession(headers={"User-Agent": "PradoLab-news/0.1"}) as s:
            http = adapters.Http(s, host_gap=0.3)
            url = str(srv.make_url("/feed"))
            return await http.get(url), await http.get(url), await http.get(url, conditional=False)

    first, second, third = asyncio.run(go())
    assert first == b"<rss/>" and second is None and third == b"<rss/>"
    assert [x[1] for x in seen] == [None, '"v1"', None]
    assert seen[1][0] - seen[0][0] >= 0.29  # same host spaced by the gap
    assert seen[0][2] == "PradoLab-news/0.1"


def test_http_error_carries_retry_after():
    async def busy(_):
        return web.Response(status=503, headers={"Retry-After": "7"})

    async def go():
        app = web.Application()
        app.router.add_get("/", busy)
        async with TestServer(app) as srv, ClientSession() as s:
            with pytest.raises(adapters.HttpError) as e:
                await adapters.Http(s, 0).get(str(srv.make_url("/")))
            return e.value

    err = asyncio.run(go())
    assert err.status == 503 and err.retry_after == 7.0 and "127.0.0.1" in str(err)


def test_backoff_grows_caps_and_honours_retry_after():
    b = adapters.Backoff(base=5, cap=40)
    delays = [b.next() for _ in range(6)]
    assert 4 <= delays[0] <= 6 and 8 <= delays[1] <= 12 and all(d <= 48 for d in delays)
    assert delays[-1] >= 32  # reached the cap (+-20%)
    assert b.next(retry_after=300) == 300
    b.reset()
    assert b.next() <= 6


class FakeHttp:
    """Hands out canned bodies (or exceptions) in order and records the URLs asked for."""

    def __init__(self, *answers):
        self.answers, self.urls = list(answers), []

    async def get(self, url, **kw):
        self.urls.append((url, kw))
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


def test_poll_source_backfill_new_only_and_backoff_on_error():
    feed = (FIX / "fed_press.xml").read_bytes()
    pytest.importorskip("feedparser")
    src = adapters.Rss({"id": "fed", "url": "https://x/feed", "interval": 30},
                       FakeHttp(feed, adapters.HttpError(503, "x", 120), None, feed))

    async def go():
        return [await src.poll_once() for _ in range(4)]

    first, failed, not_modified, again = asyncio.run(go())
    assert len(first) == 3 and all(i.backfill for i in first)
    assert failed == [] and src.health.errors == 1 and "HTTP 503" in src.health.last_error
    assert not_modified == [] and again == []  # 304, then the same entries: nothing new
    assert src.health.status == "ok" and src.backoff.n == 0


def test_poll_source_error_sets_backoff_delay():
    src = adapters.Rss({"id": "x", "url": "https://x", "interval": 60}, FakeHttp(adapters.HttpError(429, "x", 500)))
    asyncio.run(src.poll_once())
    assert src._delay == 500 and src.health.status == "error"
    bare = adapters.Gdelt({"id": "g", "query": "q", "interval": 600}, FakeHttp(adapters.HttpError(429, "x")))
    asyncio.run(bare.poll_once())
    assert bare._delay >= 600  # a 429 without Retry-After waits at least one interval, not 30 s doubling


# ---- stream and API adapters on fixtures --------------------------------------------------------------------------

def test_jetstream_messages():
    msgs = [json.loads(x) for x in (FIX / "jetstream.jsonl").read_text(encoding="utf-8").splitlines()]
    items = [adapters.parse_jetstream(m, "bsky") for m in msgs]
    news, cashtag, chat = items[:3]
    assert items[3:] == [None, None, None]  # like, delete, identity
    assert news.url.startswith("https://www.reuters.com/markets/us/fed-holds-rates-steady")
    assert news.title == "Fed holds rates steady, signals patience on further cuts"
    assert news.raw["post_url"] == "https://bsky.app/profile/did:plc:jbvnehrrdqoulco4rf5gxg5r/post/3n3j6f4dews24"
    assert news.published_at == 1796022550697 and news.lang == "en"
    assert cashtag.title == "Loading up on $BTC before the FOMC meeting"
    kw = adapters.keyword_regex(["$BTC", "FOMC"])
    assert [bool(adapters.parse_jetstream(m, "b", kw)) for m in msgs[:3]] == [False, True, False]


def test_gdelt_response_and_rate_limit():
    items = adapters.parse_gdelt((FIX / "gdelt.json").read_bytes(), "gdelt_fed")
    assert len(items) == 3 and items[0].title == "Morning Bid : Mr Huang goes to Washington"
    assert items[0].published_at == 1796021100000 and items[0].lang == "en" and items[0].author == "aol.com"
    src = adapters.Gdelt({"id": "g", "query": "FOMC", "interval": 600},
                         FakeHttp(b"Please limit requests to one every 5 seconds or contact ..."))
    with pytest.raises(adapters.HttpError) as e:
        asyncio.run(src.poll())
    assert e.value.status == 429 and e.value.retry_after == 600


def test_macro_calendar_emits_item_when_actual_appears():
    events = adapters.parse_ff_calendar((FIX / "ff_calendar.json").read_bytes(), "cal")
    assert len(events) == 4
    gdp = events[1]
    assert (gdp.country, gdp.title, gdp.forecast, gdp.previous) == ("CAD", "GDP m/m", "-0.1%", "0.0%")
    assert gdp.ts == 1796045400000  # 08:30 -05:00
    src = adapters.Calendar({"id": "cal", "url": "u", "format": "ff_json"}, None)
    assert src.diff(events) == events  # first poll: all events, no items
    assert src.diff(events) == []  # unchanged
    released = Event(**{**gdp.__dict__, "actual": "0.2%"})
    out = src.diff([released])
    assert out[0] == released and isinstance(out[1], RawItem)
    assert out[1].title == "CAD GDP m/m: 0.2% (forecast -0.1%, previous 0.0%)"
    assert out[1].published_at == gdp.ts and out[1].native_id == f"{gdp.id}:actual"


def test_json_api_with_key_from_env(monkeypatch):
    pytest.importorskip("bs4")  # descriptions are HTML
    monkeypatch.setenv("FAKE_NEWS_KEY", "s3cret")
    body = json.dumps({"status": "ok", "articles": [
        {"url": "https://n.com/1", "title": "Ethereum upgrade goes live", "description": "<b>Big</b> day",
         "publishedAt": "2026-11-30T10:00:00Z", "source": {"name": "N"}},
        {"url": "", "title": ""}]}).encode()
    http = FakeHttp(body)
    cfg = {"id": "api", "url": "https://n.com/v2?q=eth&apiKey=${FAKE_NEWS_KEY}", "items_path": "articles",
           "headers": {"X-Api-Key": "${FAKE_NEWS_KEY}"}, "fields": {"author": "source.name"}}
    secrets = Secrets("does-not-exist.env")
    items = asyncio.run(adapters.JsonApi(cfg, http, secrets).poll())
    assert http.urls[0][0].endswith("apiKey=s3cret") and http.urls[0][1]["headers"] == {"X-Api-Key": "s3cret"}
    assert len(items) == 1 and items[0].text == "Big day" and items[0].author == "N"
    assert secrets.redact("failed https://n.com/v2?apiKey=s3cret") == "failed https://n.com/v2?apiKey=***"


# ---- X filtered stream (fake session) ------------------------------------------------------------------------------

class FakeResp:
    def __init__(self, status=200, data=None, lines=(), headers=None):
        self.status, self.data, self.headers = status, data or {}, headers or {}
        self.content = self._lines(lines)

    @staticmethod
    async def _lines(lines):
        for x in lines:
            yield x

    async def json(self):
        return self.data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class FakeXSession:
    def __init__(self, stream_lines):
        self.calls, self.stream_lines = [], stream_lines
        self.headers = {"User-Agent": "PradoLab-news/0.1"}

    def request(self, method, url, headers=None, json=None, timeout=None):
        self.calls.append((method, url.removeprefix(keyed.X_API), json))
        if method == "GET":
            return FakeResp(data={"data": [
                {"id": "1", "value": "from:old", "tag": "pradolab:x"},
                {"id": "2", "value": "from:federalreserve", "tag": "pradolab:x"},
                {"id": "3", "value": "someone else's rule", "tag": "other-app"}]})
        return FakeResp(data={})

    def get(self, url, headers=None, params=None, timeout=None):
        assert headers["Authorization"] == "Bearer tok"
        return FakeResp(lines=self.stream_lines)


X_TWEET = {"data": {"id": "190", "text": "FOMC holds rates steady", "created_at": "2026-11-30T19:00:01.000Z",
                    "author_id": "9", "lang": "en"},
           "includes": {"users": [{"id": "9", "username": "federalreserve"}]},
           "matching_rules": [{"id": "2", "tag": "pradolab:x"}]}


def test_x_rule_sync_and_stream(monkeypatch):
    monkeypatch.setenv("X_BEARER_TOKEN", "tok")
    session = FakeXSession([b"\r\n", json.dumps(X_TWEET).encode() + b"\r\n"])
    src = keyed.XStream({"id": "x", "rules": ["from:federalreserve", "from:binance"]},
                        adapters.Http(session), Secrets("does-not-exist.env"))

    async def first_item():
        gen = src.items()
        try:
            return await gen.__anext__()
        finally:
            await gen.aclose()

    it = asyncio.run(first_item())
    assert it.url == "https://x.com/federalreserve/status/190" and it.published_at == 1796065201000
    posts = [c[2] for c in session.calls if c[0] == "POST"]
    assert posts == [{"delete": {"ids": ["1"]}}, {"add": [{"value": "from:binance", "tag": "pradolab:x"}]}]


def test_x_without_token_is_disabled(monkeypatch):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    src = keyed.XStream({"id": "x", "rules": ["a"]}, adapters.Http(FakeXSession([])), Secrets("does-not-exist.env"))
    with pytest.raises(adapters.SourceDisabled, match="X_BEARER_TOKEN"):
        asyncio.run(src.items().__anext__())


def test_rule_changes_only_touch_our_tag():
    existing = [{"id": "1", "value": "a", "tag": "t"}, {"id": "2", "value": "b", "tag": "other"}]
    assert keyed.rule_changes(existing, ["a", "c"], "t") == (["c"], [])
    assert keyed.rule_changes(existing, ["b"], "t") == (["b"], ["1"])


# ---- Telegram MTProto (fake client) --------------------------------------------------------------------------------

class FakeTelegram:
    def __init__(self, authorized=True):
        self.authorized, self.callback, self.disconnected = authorized, None, False

    async def connect(self):
        pass

    async def is_user_authorized(self):
        return self.authorized

    def on_new_message(self, channels, callback):
        self.channels, self.callback = channels, callback

    async def disconnect(self):
        self.disconnected = True


def test_telegram_mtproto_pushes_messages(monkeypatch):
    monkeypatch.setenv("TG_API_ID", "123")
    monkeypatch.setenv("TG_API_HASH", "hash")
    fake = FakeTelegram()
    src = keyed.TelegramMTProto({"id": "tg", "channels": ["chan"]}, None, Secrets("does-not-exist.env"))
    src.client_factory = lambda session, api_id, api_hash: fake

    async def go():
        gen = src.items()
        task = asyncio.ensure_future(gen.__anext__())
        await asyncio.sleep(0.01)
        fake.callback("chan", 5, "Binance will list Foo\nmore text", 1796065201000)
        it = await asyncio.wait_for(task, 1)
        await gen.aclose()
        return it

    it = asyncio.run(go())
    assert it.native_id == "chan/5" and it.url == "https://t.me/chan/5" and it.title == "Binance will list Foo"
    assert fake.channels == ["chan"] and fake.disconnected


def test_telegram_mtproto_needs_login_and_credentials(monkeypatch):
    monkeypatch.delenv("TG_API_ID", raising=False)
    src = keyed.TelegramMTProto({"id": "tg", "channels": ["c"]}, None, Secrets("does-not-exist.env"))
    src.client_factory = lambda *a: FakeTelegram()
    with pytest.raises(adapters.SourceDisabled, match="TG_API_ID"):
        asyncio.run(src.items().__anext__())
    monkeypatch.setenv("TG_API_ID", "1")
    monkeypatch.setenv("TG_API_HASH", "h")
    src.client_factory = lambda *a: FakeTelegram(authorized=False)
    with pytest.raises(adapters.SourceDisabled, match="telegram-login"):
        asyncio.run(src.items().__anext__())


# ---- API and SSE ---------------------------------------------------------------------------------------------------

def test_api_query_and_sse_delivers_new_item():
    p = pipeline()

    async def go():
        await p.ingest(raw("Old ETH story", "a", "https://a/1"))
        async with TestClient(TestServer(make_app(p))) as c:
            r = await c.get("/api/news", params={"symbol": "ETHUSDT"})
            listed = (await r.json())["items"]
            bad = await c.get("/api/news", params={"since": "yesterday"})
            stream = await c.get("/api/news/stream", params={"symbol": "BTCUSDT"})
            assert stream.headers["Content-Type"].startswith("text/event-stream")
            assert await asyncio.wait_for(stream.content.readline(), 2) == b": connected\n"
            assert await asyncio.wait_for(stream.content.readline(), 2) == b"\n"
            await p.ingest(raw("ETH only, filtered out", "a", "https://a/2"))
            await p.ingest(raw("Bitcoin jumps after FOMC", "b", "https://b/1", published=999_000))
            lines = []
            while not lines or lines[-1] != b"\n":
                lines.append(await asyncio.wait_for(stream.content.readline(), 2))
            stream.close()
            replay = await c.get("/api/news/stream", headers={"Last-Event-ID": "1"})
            await asyncio.wait_for(replay.content.readline(), 2)  # id: of the first replayed item
            replayed = await asyncio.wait_for(replay.content.readline(), 2)
            replay.close()
            topics = await (await c.get("/api/topics")).json()
            return listed, bad.status, lines, replayed, topics

    listed, bad_status, lines, replayed, topics = asyncio.run(go())
    assert [x["title"] for x in listed] == ["Old ETH story"] and bad_status == 400
    assert lines[0] == b"id: 3\n" and lines[1] == b"event: item\n"
    item = json.loads(lines[2].removeprefix(b"data: "))
    assert item["title"] == "Bitcoin jumps after FOMC" and item["symbols"] == ["BTCUSDT"]
    assert item["topics"] == ["fed_rates"] and item["published_at"] == 999_000
    assert replayed == b"event: item\n"  # reconnect replays items after Last-Event-ID
    assert topics == {"topics": ["fed_rates"]}


# ---- review regressions (990e623) --------------------------------------------------------------------------------

def test_bluesky_link_card_must_be_http():
    msg = {"kind": "commit", "did": "did:plc:x", "time_us": 1, "commit": {
        "operation": "create", "collection": "app.bsky.feed.post", "rkey": "r1", "record": {
            "text": "$BTC to the moon", "createdAt": "2026-11-30T10:00:00Z",
            "embed": {"external": {"uri": "javascript:alert(document.domain)", "title": "Big BTC news"}}}}}
    it = adapters.parse_jetstream(msg, "bsky")
    assert it.url == "https://bsky.app/profile/did:plc:x/post/r1"


def test_api_rejects_bad_numbers_and_accepts_blank_query():
    p = pipeline()

    async def go():
        await p.ingest(raw("Story one about markets today", "a", "https://a/1"))
        async with TestClient(TestServer(make_app(p))) as c:
            out = {}
            for name, params in (("blank_q", {"q": "  "}), ("sup_digit", {"since": "²"}),
                                 ("huge", {"since": "9" * 23}), ("neg_huge", {"until": "-" + "9" * 23})):
                r = await c.get("/api/news", params=params)
                out[name] = (r.status, (await r.json())["items"] if r.status == 200 else None)
            r = await c.get("/api/news/stream", headers={"Last-Event-ID": "²"})
            out["sse_bad_id"] = r.status
            r.close()
            return out

    out = asyncio.run(go())
    assert out["blank_q"][0] == 200 and len(out["blank_q"][1]) == 1
    assert out["sup_digit"][0] == out["huge"][0] == out["neg_huge"][0] == 400
    assert out["sse_bad_id"] == 200  # a bad Last-Event-ID is ignored, not a 500


def test_slow_sse_client_is_closed_and_resumes_from_last_event_id():
    p = pipeline()
    p.queue_size = 5

    async def go():
        async with TestClient(TestServer(make_app(p))) as c:
            r = await c.get("/api/news/stream", params={"after": "0"})
            assert await asyncio.wait_for(r.content.readuntil(b": connected\n\n"), 2)
            for i in range(12):  # no await inside ingest: the client cannot read in between, like a stuck reader
                await p.ingest(raw(f"burst story number {i} about markets", "a", f"https://a/{i}"))
            first = []
            while True:  # the server must end this stream (not keep pinging) so EventSource reconnects
                line = await asyncio.wait_for(r.content.readline(), 3)
                if not line:
                    break
                if line.startswith(b"id: "):
                    first.append(int(line[4:]))
            r.close()
            last = str(first[-1]) if first else "0"
            r2 = await c.get("/api/news/stream", headers={"Last-Event-ID": last})
            second = []
            while len(first) + len(second) < 12:
                line = await asyncio.wait_for(r2.content.readline(), 3)
                if line.startswith(b"id: "):
                    second.append(int(line[4:]))
            r2.close()
            return first, second

    first, second = asyncio.run(go())
    assert first + second == list(range(1, 13))  # nothing lost, nothing twice


def test_sse_replay_pages_past_500():
    p = pipeline()

    async def go():
        for i in range(620):
            await p.ingest(raw(f"replay story number {i} about markets", "a", f"https://a/{i}"))
        async with TestClient(TestServer(make_app(p))) as c:
            r = await c.get("/api/news/stream", headers={"Last-Event-ID": "0"})
            ids = []
            while True:
                line = await asyncio.wait_for(r.content.readline(), 3)
                if line == b": connected\n":
                    break
                if line.startswith(b"id: "):
                    ids.append(int(line[4:]))
            r.close()
            return ids

    assert asyncio.run(go()) == list(range(1, 621))


def _serve(handlers: dict):
    app = web.Application()
    for path, h in handlers.items():
        app.router.add_get(path, h)
    return TestServer(app)


def test_http_caps_response_size():
    import gzip as gz
    bomb = gz.compress(b"\0" * (50 * 1024 * 1024), 9)

    async def bomb_h(_):
        return web.Response(body=bomb, headers={"Content-Encoding": "gzip"})

    async def big_h(_):
        return web.Response(body=b"x" * 3_000_000)

    async def ok_h(_):
        return web.Response(body=b"x" * 1000)

    async def go():
        async with _serve({"/bomb": bomb_h, "/big": big_h, "/ok": ok_h}) as srv, ClientSession() as s:
            http = adapters.Http(s, 0, max_bytes=2_000_000)
            out = []
            for path in ("/bomb", "/big"):
                with pytest.raises(adapters.ResponseTooLarge):
                    await http.get(str(srv.make_url(path)))
            out.append(len(await http.get(str(srv.make_url("/ok")))))
            return out

    assert asyncio.run(go()) == [1000]


def test_http_redirects_checked_and_bounded(monkeypatch):
    async def to_loopback(req):
        raise web.HTTPFound(f"http://127.0.0.1:{req.url.port}/internal")

    async def to_file(_):
        raise web.HTTPFound("file:///C:/Windows/win.ini")

    async def internal(_):
        return web.Response(text="internal admin page")

    async def hop(req):
        n = int(req.query.get("n", "0"))
        if n >= 3:
            return web.Response(text="arrived")
        raise web.HTTPFound(f"/hop?n={n + 1}")

    async def loop_(_):
        raise web.HTTPFound("/loop")

    async def go():
        async with _serve({"/r": to_loopback, "/f": to_file, "/internal": internal, "/hop": hop,
                           "/loop": loop_}) as srv, ClientSession() as s:
            http = adapters.Http(s, 0)
            for path in ("/r", "/f"):
                with pytest.raises(adapters.UnsafeRedirect):
                    await http.get(str(srv.make_url(path)))
            # the test server is itself on loopback: allow it to check hop following and the hop limit
            monkeypatch.setattr(adapters, "is_internal_host", lambda host: False)
            arrived = await http.get(str(srv.make_url("/hop")))
            with pytest.raises(adapters.UnsafeRedirect, match="redirects"):
                await http.get(str(srv.make_url("/loop")))
            return arrived

    assert asyncio.run(go()) == b"arrived"


def test_is_internal_host():
    for h in ("127.0.0.1", "localhost", "10.1.2.3", "192.168.1.1", "172.16.0.1", "169.254.169.254", "[::1]", "0.0.0.0"):
        assert asyncio.run(adapters.check_redirect_target(f"http://{h}/x", raise_=False)) is False, h
    assert asyncio.run(adapters.check_redirect_target("http://8.8.8.8/x", raise_=False)) is True


def test_archive_errors_do_not_stop_the_service(tmp_path):
    from pradolab.news.service import Service

    def boom():
        raise OSError("archive locked")

    svc = Service({"source": []}, str(tmp_path))
    svc.archive.flush = boom
    with pytest.raises(TimeoutError):  # the flush loop keeps running instead of raising
        asyncio.run(asyncio.wait_for(svc.flush_archive(every=0.01), 0.2))

    svc2 = Service({"source": []}, str(tmp_path))
    svc2.archive.flush = boom
    svc2.store.save_health = lambda rows: boom()

    async def stopped_once_up():
        run = asyncio.create_task(svc2.run(port=0))

        async def stop():
            run.cancel()
        svc2.monitor = stop  # runs when the service is up; a fixed time was too short on a busy PC
        await run

    with pytest.raises(asyncio.CancelledError):  # shutdown steps are guarded one by one; the store still closes
        asyncio.run(stopped_once_up())
    import sqlite3
    with pytest.raises(sqlite3.ProgrammingError):
        svc2.store.db.execute("SELECT 1")


def test_trusted_source_takes_over_story():
    cfg = dict(CFG, source=[{"id": "bsky", "type": "bluesky", "keywords": ["$BTC"]},
                            {"id": "coindesk", "type": "rss", "url": "https://coindesk.com/rss"},
                            {"id": "tg", "type": "telegram_web", "channel": "x"}])
    p = Pipeline(cfg, Store(":memory:"), universe=["BTCUSDT", "ETHUSDT"])

    def item(source, title, text, author, received):
        return RawItem(source_id=source, source_type="rss", native_id=f"{source}-1", title=title, text=text,
                       url="https://www.coindesk.com/markets/eth-etf?utm_source=bsky", author=author,
                       received_at=received, published_at=received - 50)

    async def go():
        first = await p.ingest(item("bsky", "$BTC to the moon, buy now", "$BTC to the moon", "did:plc:rando", 1000))
        await p.ingest(item("coindesk", "Ether ETF inflows hit record as ETH rallies", "Spot ether funds took in",
                            "CoinDesk", 2000))
        await p.ingest(item("tg", "lol scam pump", "lol", "anon", 3000))  # lower trust: no takeover
        return first

    first = asyncio.run(go())
    [row] = p.store.query()
    assert row["id"] == first.id and row["received_at"] == 1000 and row["first_seen_source"] == "bsky"
    assert (row["source_id"], row["author"], row["title"]) == ("coindesk", "CoinDesk",
                                                               "Ether ETF inflows hit record as ETH rallies")
    assert row["symbols"] == ["ETHUSDT"] and row["sentiment"]["label"] == "positive"
    assert [s["source"] for s in row["also_seen_in"]] == ["coindesk", "tg"]
    assert p.store.query(q="moon") == [] and p.store.query(q="inflows")[0]["id"] == first.id  # FTS follows


def test_api_rejects_foreign_host_header():
    p = pipeline()

    async def go():
        async with TestClient(TestServer(make_app(p))) as c:
            port = c.server.port
            ok = (await c.get("/api/topics")).status
            local = (await c.get("/api/topics", headers={"Host": f"localhost:{port}"})).status
            evil = (await c.get("/api/topics", headers={"Host": f"evil.example:{port}"})).status
            other_port = (await c.get("/api/topics", headers={"Host": "127.0.0.1:1"})).status
            return ok, local, evil, other_port

    assert asyncio.run(go()) == (200, 200, 403, 403)


def test_calendar_memory_is_bounded():
    src = adapters.Calendar({"id": "cal", "url": "u", "format": "ff_json"}, None)
    src.max_known = 100
    src.diff([Event(id=f"e{i}", source_id="cal", ts=i, title="x") for i in range(250)])
    assert len(src.known) == 100 and "e249" in src.known and "e0" not in src.known


# ---- follow-up: source timeout, staleness -------------------------------------------------------------------------

def test_source_timeout_fails_fast_and_retries_soon():
    async def stall(_):
        await asyncio.sleep(2)
        return web.Response(text="<ul></ul>")

    async def go():
        async with _serve({"/s": stall}) as srv, ClientSession() as s:
            src = adapters.HtmlList({"id": "rg", "url": str(srv.make_url("/s")), "item": "li", "interval": 900,
                                     "timeout": 0.3}, adapters.Http(s, 0))
            t0 = time.monotonic()
            got = await src.poll_once()
            return got, time.monotonic() - t0, src

    got, took, src = asyncio.run(go())
    assert got == [] and took < 1.5 and src.health.last_error == "timeout"
    assert src._delay <= 36  # backoff retry in ~30 s, not the 15-min interval


def test_source_health_reports_newest_age_and_stale(tmp_path):
    from pradolab.news.service import Service
    now = int(time.time() * 1000)
    cfg = {"source": [
        {"id": "old_feed", "type": "rss", "url": "https://a/rss", "max_age": "30d"},
        {"id": "fresh_feed", "type": "rss", "url": "https://b/rss", "max_age": "6h"},
        {"id": "quiet_stream", "type": "bluesky", "keywords": ["x"], "max_age": "1h"},
        {"id": "cal", "type": "calendar", "url": "https://c", "format": "ff_json"}]}
    svc = Service(cfg, str(tmp_path))
    svc.sources = svc.build_sources(None)
    svc.health["quiet_stream"].started_at = now - 2 * 3600_000  # up for 2 h without a single post
    svc.health["cal"].started_at = now - 400 * 86400_000

    async def go():
        await svc.ingest(RawItem("old_feed", "rss", "o1", "Faiz Oranlarına İlişkin Basın Duyurusu (2025-63)",
                                 url="https://a/1", received_at=now, published_at=now - 354 * 86400_000))
        await svc.ingest(RawItem("fresh_feed", "rss", "f1", "Fresh story about the markets today",
                                 url="https://b/1", received_at=now, published_at=now - 3600_000))
        # a copy of the old feed's story still counts as the fresh feed's activity (newest_at is set before dedup)
        await svc.ingest(RawItem("fresh_feed", "rss", "f2", "Faiz Oranlarına İlişkin Basın Duyurusu (2025-63)",
                                 url="https://a/1", received_at=now, published_at=now - 600_000))

    asyncio.run(go())
    rows = {r["id"]: r for r in svc.health_rows()}
    assert rows["old_feed"]["stale"] and round(rows["old_feed"]["newest_age_s"] / 86400) == 354
    assert not rows["fresh_feed"]["stale"] and 500 < rows["fresh_feed"]["newest_age_s"] < 700
    assert rows["quiet_stream"]["stale"] and rows["quiet_stream"]["newest_at"] is None
    assert not rows["cal"]["stale"]  # calendars are exempt
    assert rows["old_feed"]["max_age_s"] == 30 * 86400
    line = svc.status_line(0.0, 0, [])
    assert "2 stale" in line and "old_feed(354d)" in line and "quiet_stream(2h)" in line
    svc.store.save_health(svc.health_rows())
    assert svc.store.db.execute("SELECT stale FROM sources WHERE id = 'old_feed'").fetchone()[0] == 1


def test_default_max_age_by_type():
    from pradolab.news.config import max_age_s
    assert max_age_s({"type": "telegram_web"}) == 2 * 86400
    assert max_age_s({"type": "rss", "max_age": "6h"}) == 6 * 3600
    assert max_age_s({"type": "calendar"}) is None
