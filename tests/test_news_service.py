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

from tgbot.news import adapters, keyed  # noqa: E402
from tgbot.news.config import Secrets  # noqa: E402
from tgbot.news.model import Event, RawItem  # noqa: E402
from tgbot.news.server import make_app  # noqa: E402
from tgbot.news.service import Filters, Pipeline  # noqa: E402
from tgbot.news.store import Store  # noqa: E402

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
        async with TestServer(app) as srv, ClientSession(headers={"User-Agent": "TGBot-news/0.1"}) as s:
            http = adapters.Http(s, host_gap=0.3)
            url = str(srv.make_url("/feed"))
            return await http.get(url), await http.get(url), await http.get(url, conditional=False)

    first, second, third = asyncio.run(go())
    assert first == b"<rss/>" and second is None and third == b"<rss/>"
    assert [x[1] for x in seen] == [None, '"v1"', None]
    assert seen[1][0] - seen[0][0] >= 0.29  # same host spaced by the gap
    assert seen[0][2] == "TGBot-news/0.1"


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
        self.headers = {"User-Agent": "TGBot-news/0.1"}

    def request(self, method, url, headers=None, json=None, timeout=None):
        self.calls.append((method, url.removeprefix(keyed.X_API), json))
        if method == "GET":
            return FakeResp(data={"data": [
                {"id": "1", "value": "from:old", "tag": "tgbot:x"},
                {"id": "2", "value": "from:federalreserve", "tag": "tgbot:x"},
                {"id": "3", "value": "someone else's rule", "tag": "other-app"}]})
        return FakeResp(data={})

    def get(self, url, headers=None, params=None, timeout=None):
        assert headers["Authorization"] == "Bearer tok"
        return FakeResp(lines=self.stream_lines)


X_TWEET = {"data": {"id": "190", "text": "FOMC holds rates steady", "created_at": "2026-11-30T19:00:01.000Z",
                    "author_id": "9", "lang": "en"},
           "includes": {"users": [{"id": "9", "username": "federalreserve"}]},
           "matching_rules": [{"id": "2", "tag": "tgbot:x"}]}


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
    assert posts == [{"delete": {"ids": ["1"]}}, {"add": [{"value": "from:binance", "tag": "tgbot:x"}]}]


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
