"""Source adapters. Each one is an async iterator of RawItem (or Event) plus a `health` record.

Parsing lives in plain functions (`parse_feed`, `parse_tme`, ...) so tests run them on recorded fixtures.
HTTP goes through `Http`: one shared aiohttp session, a generic User-Agent, conditional GET (ETag /
If-Modified-Since), a minimum gap between requests to the same host, and errors that carry Retry-After.
"""
import asyncio
import calendar
import email.utils
import ipaddress
import json
import logging
import random
import re
import socket
import ssl
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from html import unescape
from urllib.parse import quote, urljoin, urlsplit

import aiohttp

from .config import MissingSecret
from .model import Event, RawItem, now_ms, short_hash

log = logging.getLogger("pradolab.news")


class SourceDisabled(Exception):
    """The source cannot run here (missing credentials or package); reported in health, not retried."""


class ResponseTooLarge(Exception):
    """A body (after decompression) over Http.max_bytes: a broken or hostile server, never a news page."""


class UnsafeRedirect(Exception):
    """A redirect to something other than a public http(s) address, or too many redirects."""


MAX_REDIRECTS = 5


def is_internal_host(host: str) -> bool:
    """True when `host` is, or resolves to, a loopback, private, link-local, reserved or multicast address.
    Unresolvable names count as internal (refused rather than guessed). Blocking: call it in a thread."""
    try:
        addrs = [ipaddress.ip_address(host.strip("[]"))]
    except ValueError:
        try:
            addrs = [ipaddress.ip_address(ai[4][0].split("%")[0]) for ai in socket.getaddrinfo(host, None)]
        except (OSError, UnicodeError, ValueError):
            return True
    return any(a.is_loopback or a.is_private or a.is_link_local or a.is_reserved or a.is_multicast
               or a.is_unspecified for a in addrs)


async def check_redirect_target(url: str, raise_: bool = True) -> bool:
    """Redirects may only lead to public http(s) hosts: a feed must not make us fetch 127.0.0.1 or the LAN.
    shortcut: the name is resolved here and again by the connector (a rebinding DNS could answer differently);
    good enough for feed redirects, pin the resolved address if sources ever become untrusted input."""
    p = urlsplit(url)
    ok = (p.scheme in ("http", "https") and bool(p.hostname)
          and not await asyncio.to_thread(is_internal_host, p.hostname))
    if not ok and raise_:
        raise UnsafeRedirect(f"redirect to {p.scheme or '?'}://{p.hostname or '?'} refused (not a public http host)")
    return ok


class HttpError(Exception):
    def __init__(self, status: int, host: str, retry_after: float | None = None):
        super().__init__(f"HTTP {status} from {host}")
        self.status, self.retry_after = status, retry_after


def ssl_context() -> ssl.SSLContext:
    """System trust store plus certifi when installed: some servers (ECB) chain to roots Windows lacks."""
    ctx = ssl.create_default_context()
    try:
        import certifi
        ctx.load_verify_locations(certifi.where())
    except ImportError:
        pass
    return ctx


class Http:
    def __init__(self, session: aiohttp.ClientSession, host_gap: float = 1.0, host_gaps: dict | None = None,
                 max_bytes: int = 10 * 2**20):
        self.session = session
        self.host_gap, self.host_gaps = host_gap, host_gaps or {}
        self.max_bytes = max_bytes
        self.validators: dict[str, tuple[str | None, str | None]] = {}  # url -> (etag, last-modified)
        self._locks: dict[str, asyncio.Lock] = {}
        self._last: dict[str, float] = {}

    async def get(self, url: str, *, conditional: bool = True, headers: dict | None = None, timeout: float = 30,
                  params: dict | None = None) -> bytes | None:
        """Body, or None on 304 Not Modified. Raises HttpError on 4xx/5xx (with Retry-After when sent),
        ResponseTooLarge over max_bytes, UnsafeRedirect for a redirect to a non-public address or more than 5."""
        host = urlsplit(url).hostname or ""
        lock = self._locks.setdefault(host, asyncio.Lock())
        h = dict(headers or {})
        etag, lm = self.validators.get(url, (None, None))
        if conditional and etag:
            h["If-None-Match"] = etag
        if conditional and lm:
            h["If-Modified-Since"] = lm
        async with lock:  # politeness: requests to one host are spaced by its gap
            wait = self._last.get(host, 0) + self.host_gaps.get(host, self.host_gap) - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            try:
                target = url
                for _ in range(MAX_REDIRECTS + 1):  # redirects by hand, so each target is checked
                    async with self.session.get(target, headers=h, params=params, allow_redirects=False,
                                                timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                        if r.status in (301, 302, 303, 307, 308) and r.headers.get("Location"):
                            target, params = urljoin(str(r.url), r.headers["Location"]), None
                            await check_redirect_target(target)
                            continue
                        if r.status == 304:
                            return None
                        if r.status >= 400:
                            raise HttpError(r.status, host, _retry_after(r.headers.get("Retry-After")))
                        body = await self._read(r, host)
                        if conditional and (r.headers.get("ETag") or r.headers.get("Last-Modified")):
                            self.validators[url] = (r.headers.get("ETag"), r.headers.get("Last-Modified"))
                        return body
                raise UnsafeRedirect(f"more than {MAX_REDIRECTS} redirects from {host}")
            finally:
                self._last[host] = time.monotonic()

    async def _read(self, r: aiohttp.ClientResponse, host: str) -> bytes:
        """The decompressed body in chunks, stopping at max_bytes (a 100 KB gzip can inflate to 100 MB)."""
        if r.content_length is not None and r.content_length > self.max_bytes:
            raise ResponseTooLarge(f"{host} announced {r.content_length} bytes (limit {self.max_bytes})")
        chunks, size = [], 0
        async for chunk in r.content.iter_chunked(1 << 16):
            size += len(chunk)
            if size > self.max_bytes:
                raise ResponseTooLarge(f"response from {host} is over {self.max_bytes} bytes")
            chunks.append(chunk)
        return b"".join(chunks)


def _retry_after(v: str | None) -> float | None:
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        try:
            return max(0.0, email.utils.parsedate_to_datetime(v).timestamp() - time.time())
        except (TypeError, ValueError):
            return None


class Backoff:
    """Exponential backoff with +-20% jitter: base, 2*base, 4*base ... capped; Retry-After wins when longer."""

    def __init__(self, base: float = 5.0, cap: float = 900.0):
        self.base, self.cap, self.n = base, cap, 0

    def next(self, retry_after: float | None = None) -> float:
        d = min(self.cap, self.base * 2 ** self.n) * random.uniform(0.8, 1.2)
        self.n += 1
        return max(d, retry_after or 0.0)

    def reset(self):
        self.n = 0


@dataclass
class Health:
    status: str = "starting"  # starting | ok | error | disabled
    last_ok: int | None = None
    last_error: str = ""
    last_error_at: int | None = None
    errors: int = 0
    items: int = 0
    dups: int = 0
    latencies: list = field(default_factory=list)  # ms, live items since the last monitor tick
    started_at: int = field(default_factory=now_ms)
    newest_at: int | None = None  # newest item's publish (else receive) time: a dead feed stays "ok" but goes stale

    def ok(self):
        self.status, self.last_ok = "ok", now_ms()

    def fail(self, msg: str):
        self.status, self.last_error, self.last_error_at = "error", msg[:300], now_ms()
        self.errors += 1


def describe(e: BaseException) -> str:
    """Short error text without URLs (a URL may carry an API key)."""
    if isinstance(e, HttpError):
        return str(e)
    if isinstance(e, asyncio.TimeoutError):
        return "timeout"
    if isinstance(e, aiohttp.ClientConnectorError):
        return f"{type(e).__name__}: cannot connect to {e.host}"
    return f"{type(e).__name__}: {str(e)[:200]}"


class Source:
    """Base adapter. `items()` runs forever; it handles its own errors and records them in `health`."""
    type = ""
    default_timeout = 30.0

    def __init__(self, cfg: dict, http: Http, secrets=None):
        self.cfg, self.http, self.secrets = cfg, http, secrets
        self.id = cfg["id"]
        self.lang = cfg.get("lang", "")
        self.timeout = float(cfg.get("timeout", self.default_timeout))  # seconds per request
        self.health = Health()

    async def items(self):  # pragma: no cover - interface
        raise NotImplementedError
        yield

    def error(self, e: BaseException) -> str:
        msg = describe(e)
        if self.secrets:
            msg = self.secrets.redact(msg)
        self.health.fail(msg)
        log.warning("%s: %s", self.id, msg)
        return msg


class PollSource(Source):
    """Polls `poll()` every `interval` seconds and yields only entries it has not yielded before.
    Entries of the first successful poll are marked backfill (they were published before we watched)."""
    interval = 60.0

    def __init__(self, cfg, http, secrets=None):
        super().__init__(cfg, http, secrets)
        self.interval = float(cfg.get("interval", self.interval))
        self.seen: OrderedDict[str, None] = OrderedDict()
        self.backoff = Backoff(base=min(30.0, self.interval), cap=max(900.0, self.interval))
        self.first = True

    async def poll(self) -> list:  # pragma: no cover - interface
        raise NotImplementedError

    def fresh(self, got: list) -> list:
        out = []
        for x in got:
            key = x.native_id if isinstance(x, RawItem) else None
            if key is not None:
                if key in self.seen:
                    continue
                self.seen[key] = None
                if len(self.seen) > 5000:
                    self.seen.popitem(last=False)
                x.backfill = self.first
            out.append(x)
        return out

    async def poll_once(self) -> list:
        """One poll with health bookkeeping; returns new entries, [] after an error. Also used by `sources --test`."""
        try:
            got = await self.poll()
        except (SourceDisabled, MissingSecret):
            raise
        except Exception as e:
            ra = getattr(e, "retry_after", None)
            if isinstance(e, HttpError) and e.status == 429 and ra is None:
                ra = self.interval  # rate-limited without a hint: never sooner than the normal poll (GDELT)
            self.error(e)
            self._delay = self.backoff.next(ra)
            return []
        self.health.ok()
        self.backoff.reset()
        self._delay = self.interval * random.uniform(0.9, 1.1)
        out = self.fresh(got)
        self.first = False
        return out

    async def items(self):
        while True:
            for x in await self.poll_once():
                yield x
            await asyncio.sleep(self._delay)


# ---- parsing helpers ---------------------------------------------------------------------------------------------

def html_text(fragment: str) -> str:
    """Plain text of an HTML fragment. Entities are decoded even without tags (TCMB puts '&rsquo;' inside CDATA)."""
    if not fragment or "<" not in fragment:
        return unescape(fragment or "").strip()
    from bs4 import BeautifulSoup
    return BeautifulSoup(fragment, "html.parser").get_text(" ", strip=True)


def iso_ms(s: str | None, tz_hours: float = 0) -> int | None:
    """ISO 8601 (with Z or offset) -> UTC ms. A naive time is read at UTC + tz_hours (a source's local time)."""
    if not s:
        return None
    try:
        d = datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone(timedelta(hours=tz_hours)))
    return int(d.timestamp() * 1000)


_TR_MONTHS = {m: i + 1 for i, m in enumerate("oca şub mar nis may haz tem ağu eyl eki kas ara".split())}


def tr_date_ms(s: str | None) -> int | None:
    """'26 Kas 2026 14:00:00' (TCMB feeds, Istanbul time, UTC+3 all year since 2016) -> UTC ms."""
    m = re.match(r"\s*(\d{1,2})\s+(\w{3})\w*\s+(\d{4})(?:\s+(\d{1,2}):(\d{2})(?::(\d{2}))?)?", s or "")
    if not m or m.group(2).lower() not in _TR_MONTHS:
        return None
    d = datetime(int(m.group(3)), _TR_MONTHS[m.group(2).lower()], int(m.group(1)), int(m.group(4) or 0),
                 int(m.group(5) or 0), int(m.group(6) or 0), tzinfo=timezone(timedelta(hours=3)))
    return int(d.timestamp() * 1000)


def first_line(text: str, limit: int = 200) -> str:
    """Headline of a post: the first line with at least 4 words (else the first line), cut at `limit`."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    for ln in lines:
        if len(ln.split()) >= 4:
            return ln[:limit]
    return lines[0][:limit] if lines else ""


# ---- RSS / Atom --------------------------------------------------------------------------------------------------

def parse_feed(body: bytes, source_id: str, lang: str = "", source_type: str = "rss") -> list[RawItem]:
    import feedparser
    f = feedparser.parse(body)
    if not f.entries and (f.bozo or not f.version):  # an HTML error page parses "fine" with no entries
        raise ValueError(f"not a feed: {type(f.get('bozo_exception')).__name__ if f.bozo else 'no RSS/Atom'}")
    lang = lang or (f.feed.get("language") or "")[:2]
    out = []
    for e in f.entries:
        link = e.get("link", "")
        native = e.get("id") or link or e.get("title", "")
        if not native:
            continue
        g = lambda k: dict.get(e, k)  # noqa: E731 - plain lookup: skips feedparser's deprecated updated alias
        st = g("published_parsed") or g("updated_parsed")
        published = calendar.timegm(st) * 1000 if st else tr_date_ms(g("published") or g("updated"))
        summary = html_text(e.get("summary", ""))
        out.append(RawItem(
            source_id=source_id, source_type=source_type, native_id=native.strip(), title=html_text(e.get("title", "")),
            text=summary, url=link, author=e.get("author", ""), lang=lang, published_at=published,
            raw={k: g(k) for k in ("id", "link", "title", "published", "updated", "author") if g(k)}
            | {"summary": summary[:2000], "tags": [t.get("term") for t in e.get("tags", []) if t.get("term")]},
        ))
    return out


class Rss(PollSource):
    type = "rss"
    interval = 60.0

    async def poll(self):
        body = await self.http.get(self.cfg["url"], headers=self.cfg.get("headers"), timeout=self.timeout)
        if body is None:
            return []
        return await asyncio.to_thread(parse_feed, body, self.id, self.lang)


# ---- Telegram public channel web preview (t.me/s/<channel>) -------------------------------------------------------

def parse_tme(html: str | bytes, source_id: str, lang: str = "") -> list[RawItem]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for m in soup.select("div.tgme_widget_message[data-post]"):
        post = m["data-post"]
        t = m.select_one(".tgme_widget_message_text")
        if t:
            for br in t.find_all("br"):
                br.replace_with("\x0b")  # lines break only at <br>: "🚨 <b>JUST IN:</b> text" stays one line
        text = "\n".join(" ".join(x.split()) for x in t.get_text().split("\x0b") if x.strip()) if t else ""
        if not text:
            continue  # media-only post without caption
        tm = m.select_one(".tgme_widget_message_date time[datetime]") or m.select_one("time[datetime]")
        owner = m.select_one(".tgme_widget_message_owner_name")
        links = [a["href"] for a in (t.select("a[href]") if t else []) if a["href"].startswith("http")]
        out.append(RawItem(
            source_id=source_id, source_type="telegram_web", native_id=post, title=first_line(text), text=text,
            url=f"https://t.me/{post}", author=owner.get_text(strip=True) if owner else post.split("/")[0],
            lang=lang, published_at=iso_ms(tm["datetime"]) if tm else None,
            raw={"post": post, "datetime": tm["datetime"] if tm else None, "links": links[:10]},
        ))
    return out


class TelegramWeb(PollSource):
    """Public channels through https://t.me/s/<channel>, no login. Only channels that enable the web preview."""
    type = "telegram_web"
    interval = 20.0

    async def poll(self):
        body = await self.http.get(f"https://t.me/s/{self.cfg['channel']}", conditional=False,
                                   timeout=self.timeout)
        return await asyncio.to_thread(parse_tme, body, self.id, self.lang)


# ---- Bluesky Jetstream ---------------------------------------------------------------------------------------------

def parse_jetstream(msg: dict, source_id: str, keyword_re: re.Pattern | None = None) -> RawItem | None:
    """A Jetstream commit event -> RawItem for new posts (matching `keyword_re` when given), else None."""
    c = msg.get("commit") or {}
    if msg.get("kind") != "commit" or c.get("operation") != "create" or c.get("collection") != "app.bsky.feed.post":
        return None
    rec = c.get("record") or {}
    text = rec.get("text") or ""
    ext = ((rec.get("embed") or {}).get("external") or {})
    if keyword_re and not keyword_re.search(f"{text} {ext.get('title', '')}"):
        return None
    did, rkey = msg.get("did", ""), c.get("rkey", "")
    post_url = f"https://bsky.app/profile/{did}/post/{rkey}"
    title = ext.get("title") or first_line(text)
    uri = ext.get("uri") or ""
    return RawItem(
        source_id=source_id, source_type="bluesky", native_id=f"{did}/{rkey}", title=title, text=text,
        # a news account's link card is the article itself; anything but http(s) (javascript:...) is not a link
        url=uri if uri.lower().startswith(("http://", "https://")) else post_url,
        author=did, lang=((rec.get("langs") or [""])[0])[:2], published_at=iso_ms(rec.get("createdAt")),
        raw={"did": did, "rkey": rkey, "post_url": post_url, "time_us": msg.get("time_us"),
             "external": {k: ext.get(k) for k in ("uri", "title", "description") if ext.get(k)}},
    )


def keyword_regex(words) -> re.Pattern | None:
    if not words:
        return None
    return re.compile(r"(?<![\w$])(" + "|".join(map(re.escape, words)) + r")(?!\w)", re.I)


class Bluesky(Source):
    """Jetstream websocket (real time, no auth). `handles` are resolved to DIDs once at start; `dids`/`handles`
    filter on the server, `keywords` on our side (both apply when both are set). Reconnects resume from the last
    event's time_us cursor, so a short drop loses nothing."""
    type = "bluesky"
    ENDPOINT = "wss://jetstream2.us-east.bsky.network/subscribe"

    async def resolve(self, handle: str) -> str:
        body = await self.http.get("https://public.api.bsky.app/xrpc/com.atproto.identity.resolveHandle",
                                   params={"handle": handle}, conditional=False)
        return json.loads(body)["did"]

    async def items(self):
        from websockets.asyncio.client import connect
        dids = list(self.cfg.get("dids", []))
        for h in self.cfg.get("handles", []):
            try:
                dids.append(await self.resolve(h))
            except Exception as e:
                self.error(e)
                log.warning("%s: cannot resolve handle %s", self.id, h)
        if (self.cfg.get("dids") or self.cfg.get("handles")) and not dids:
            raise SourceDisabled("no handle could be resolved")
        kw = keyword_regex(self.cfg.get("keywords"))
        cursor, backoff = None, Backoff(base=2, cap=120)
        while True:
            q = "wantedCollections=app.bsky.feed.post" + "".join(f"&wantedDids={quote(d)}" for d in dids)
            if cursor:
                q += f"&cursor={cursor - 5_000_000}"  # rewind 5 s; duplicates are dropped by native id below
            try:
                async with connect(f"{self.cfg.get('endpoint', self.ENDPOINT)}?{q}", max_size=2**21,  # 2 MiB/msg cap
                                   user_agent_header=self.http.session.headers.get("User-Agent")) as ws:
                    self.health.ok()
                    backoff.reset()
                    recent: OrderedDict = OrderedDict()
                    async for raw in ws:
                        msg = json.loads(raw)
                        cursor = msg.get("time_us") or cursor
                        self.health.last_ok = now_ms()
                        it = parse_jetstream(msg, self.id, kw)
                        if it and it.native_id not in recent:
                            recent[it.native_id] = None
                            if len(recent) > 2000:
                                recent.popitem(last=False)
                            yield it
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self.error(e)
                await asyncio.sleep(backoff.next())


# ---- GDELT DOC 2.0 -----------------------------------------------------------------------------------------------

_GDELT_LANG = {"english": "en", "turkish": "tr", "german": "de", "french": "fr", "spanish": "es", "chinese": "zh",
               "japanese": "ja", "korean": "ko", "russian": "ru", "arabic": "ar", "italian": "it",
               "portuguese": "pt"}


def parse_gdelt(body: bytes, source_id: str) -> list[RawItem]:
    text = body.decode("utf-8", "replace").strip()
    if not text.startswith("{"):
        raise ValueError(f"GDELT: {text[:120]}")  # rate-limit and query errors come back as plain text
    out = []
    for a in json.loads(text, strict=False).get("articles", []):
        seen = a.get("seendate", "")
        try:
            published = calendar.timegm(time.strptime(seen, "%Y%m%dT%H%M%SZ")) * 1000
        except ValueError:
            published = None
        out.append(RawItem(
            source_id=source_id, source_type="gdelt", native_id=a["url"], title=a.get("title", ""), url=a["url"],
            author=a.get("domain", ""), lang=_GDELT_LANG.get((a.get("language") or "").lower(), ""),
            published_at=published, raw=a,
        ))
    return out


class Gdelt(PollSource):
    """GDELT DOC 2.0 article search. GDELT refreshes every 15 min and asks for at most one request per 5 s."""
    type = "gdelt"
    interval = 300.0
    default_timeout = 60.0
    URL = "https://api.gdeltproject.org/api/v2/doc/doc"

    async def poll(self):
        body = await self.http.get(self.URL, conditional=False, timeout=self.timeout, params={
            "query": self.cfg["query"], "mode": "ArtList", "format": "json", "sort": "DateDesc",
            "maxrecords": str(self.cfg.get("maxrecords", 75)), "timespan": self.cfg.get("timespan", "1h")})
        if body.lstrip().startswith(b"Please limit requests"):  # GDELT's rate limit answer comes with HTTP 200
            raise HttpError(429, "api.gdeltproject.org", retry_after=self.interval)
        return parse_gdelt(body, self.id)


# ---- generic HTML list ---------------------------------------------------------------------------------------------

def parse_html_list(html: str | bytes, base_url: str, cfg: dict, source_id: str) -> list[RawItem]:
    """Sites without feeds. cfg: item (CSS, required), link (CSS inside item, default 'a'), title, text, time
    (CSS inside item), time_attr (default: datetime attribute, else the element text), tz (hours east of UTC for
    times without an offset, default 0). Links that are not http(s) after resolving are skipped."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for el in soup.select(cfg["item"]):
        a = el.select_one(cfg.get("link", "a"))
        href = a.get("href") if a else None
        tel = el.select_one(cfg["title"]) if cfg.get("title") else a
        title = (tel.get_text(" ", strip=True) if tel else "").lstrip("–—-•· ").strip()
        if not href or not title:
            continue
        url = urljoin(base_url, href)
        if urlsplit(url).scheme not in ("http", "https"):
            continue
        published = None
        if cfg.get("time") and (t := el.select_one(cfg["time"])):
            v = t.get(cfg.get("time_attr", "datetime")) or t.get_text(strip=True)
            published = iso_ms(v, cfg.get("tz", 0)) or tr_date_ms(v)
        xel = el.select_one(cfg["text"]) if cfg.get("text") else None
        out.append(RawItem(source_id=source_id, source_type="html", native_id=url, title=title,
                           text=xel.get_text(" ", strip=True) if xel else "", url=url, lang=cfg.get("lang", ""),
                           published_at=published, raw={"href": href, "title": title}))
    return out


class HtmlList(PollSource):
    type = "html"
    interval = 300.0

    async def poll(self):
        body = await self.http.get(self.cfg["url"], timeout=self.timeout)
        if body is None:
            return []
        return await asyncio.to_thread(parse_html_list, body, self.cfg["url"], self.cfg, self.id)


# ---- economic calendar --------------------------------------------------------------------------------------------

def parse_ff_calendar(body: bytes, source_id: str) -> list[Event]:
    """Weekly macro calendar JSON (title, country, date with offset, impact, forecast, previous[, actual])."""
    out = []
    for x in json.loads(body):
        ts = iso_ms(x.get("date"))
        if ts is None:
            continue
        out.append(Event(id=short_hash(f"{x.get('country')}|{x.get('title')}|{x.get('date')}"), source_id=source_id,
                         ts=ts, title=x.get("title", ""), country=x.get("country", ""), impact=x.get("impact", ""),
                         forecast=x.get("forecast") or "", previous=x.get("previous") or "",
                         actual=x.get("actual") or "", url=x.get("url") or ""))
    return out


def _us_eastern_offset(d: datetime) -> int:
    """Hours to add to US Eastern local time for UTC (DST: 2nd Sunday of March to 1st Sunday of November).
    shortcut: the DST rule since 2007 in place of tzdata (not installed on this Windows Python)."""
    mar = datetime(d.year, 3, 8 + (6 - datetime(d.year, 3, 8).weekday()) % 7)
    nov = datetime(d.year, 11, 1 + (6 - datetime(d.year, 11, 1).weekday()) % 7)
    return 4 if mar <= d.replace(tzinfo=None) < nov else 5


_MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split())}


def parse_fomc(html: str | bytes, source_id: str) -> list[Event]:
    """federalreserve.gov FOMC calendar: one event per meeting at 14:00 ET on its last day. `actual` becomes the
    statement link once the Fed posts it, so the service emits an item the moment the decision is out."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for h in soup.find_all(["h4", "h5"]):
        m = re.match(r"\s*(\d{4}) FOMC Meetings", h.get_text())
        if not m:
            continue
        year, panel = int(m.group(1)), h.find_parent(class_="panel")
        for row in panel.select(".fomc-meeting") if panel else []:
            mon_el, day_el = row.select_one(".fomc-meeting__month"), row.select_one(".fomc-meeting__date")
            if not mon_el or not day_el:
                continue
            months = [_MONTHS.get(_full_month(x)) for x in re.split(r"[/-]", mon_el.get_text(" ", strip=True))
                      if x.strip()]
            days = [int(x) for x in re.findall(r"\d+", day_el.get_text(" ", strip=True))]
            if not days or not months or months[-1] is None:
                continue
            last = datetime(year, months[-1], days[-1], 14, 0)
            ts = int((last + timedelta(hours=_us_eastern_offset(last))).replace(tzinfo=timezone.utc).timestamp()
                     * 1000)
            stmt = next((a["href"] for a in row.select("a[href]")
                         if re.search(r"pressreleases/monetary\d{8}a\.htm", a["href"])), "")
            sep = "*" in day_el.get_text()
            out.append(Event(
                id=f"fomc-{last:%Y%m%d}", source_id=source_id, ts=ts, country="USD", impact="High",
                title="FOMC rate decision" + (" + projections" if sep else ""),
                actual="statement released" if stmt else "",
                url=urljoin("https://www.federalreserve.gov/", stmt) if stmt else
                "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"))
    return out


def _full_month(x: str) -> str:
    x = x.strip().lower()
    return next((m for m in _MONTHS if m.startswith(x[:3])), x)


TCMB_PPK_PAGE = "https://www.tcmb.gov.tr/wps/wcm/connect/TR/TCMB+TR/Main+Menu/Temel+Faaliyetler/Para+Politikasi/PPK"


def parse_tcmb_ppk(html: str | bytes, source_id: str) -> list[Event]:
    """TCMB's yearly PPK page: a table of rate-decision days (first column) and meeting-summary days. A decision
    day links to its press release once published, which becomes the event's `actual` and url; the announcement
    is at 14:00 Istanbul time."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for table in soup.select("table"):
        if "Toplantı Kararı" not in table.get_text():
            continue
        for tr in table.select("tr"):
            cell = tr.find("td")
            day = tr_date_ms(" ".join(cell.get_text(" ", strip=True).split())) if cell else None
            if day is None:
                continue
            a = cell.select_one("a[href]")
            url = urljoin("https://www.tcmb.gov.tr/", a["href"]) if a else ""
            local = datetime.fromtimestamp(day / 1000, timezone(timedelta(hours=3)))
            out.append(Event(id=f"tcmb-ppk-{local:%Y%m%d}", source_id=source_id, ts=day + 14 * 3600_000,
                             title="TCMB PPK rate decision", country="TRY", impact="High",
                             actual="decision released" if url else "", url=url or TCMB_PPK_PAGE))
    return out


def actual_item(e: Event, source_id: str) -> RawItem:
    vs = ", ".join(f"{k} {v}" for k, v in (("forecast", e.forecast), ("previous", e.previous)) if v)
    title = f"{e.country} {e.title}: {e.actual}" + (f" ({vs})" if vs else "")
    return RawItem(source_id=source_id, source_type="calendar", native_id=f"{e.id}:actual", title=title,
                   text=title, url=e.url if e.url.startswith("http") and "fomccalendars" not in e.url else "",
                   published_at=e.ts, raw={"event": e.__dict__})


class Calendar(PollSource):
    """Upserts events every poll (only changed ones) and emits an item when an event's `actual` appears.
    format = "ff_json" (weekly macro feed) or "fomc_html" (Fed meeting calendar)."""
    type = "calendar"
    interval = 900.0

    max_known = 5000  # ~a year of weekly calendars; older events drop out of memory (they stay in the store)

    def __init__(self, cfg, http, secrets=None):
        super().__init__(cfg, http, secrets)
        self.known: dict[str, Event] = {}

    async def poll(self):
        # "{year}" in the url: the source's current year (TCMB's PPK page is one page per year)
        year = datetime.now(timezone(timedelta(hours=self.cfg.get("tz", 0)))).year
        body = await self.http.get(self.cfg["url"].replace("{year}", str(year)), timeout=self.timeout)
        if body is None:
            return []
        parse = {"ff_json": parse_ff_calendar, "fomc_html": parse_fomc, "tcmb_ppk_html": parse_tcmb_ppk}
        events = await asyncio.to_thread(parse[self.cfg["format"]], body, self.id)
        return self.diff(events)

    def diff(self, events: list[Event]) -> list:
        out: list = []
        for e in events:
            old = self.known.get(e.id)
            if old == e:
                continue
            out.append(e)
            if old is not None and e.actual and not old.actual:
                out.append(actual_item(e, self.id))
            self.known.pop(e.id, None)
            self.known[e.id] = e  # most recently seen last
        while len(self.known) > self.max_known:
            del self.known[next(iter(self.known))]
        return out


# ---- generic JSON news API (keyless endpoints, or a paid API with a key from the environment) ----------------------

def dig(obj, path: str):
    for part in path.split(".") if path else []:
        if isinstance(obj, list):
            obj = obj[int(part)] if part.isdigit() and int(part) < len(obj) else None
        elif isinstance(obj, dict):
            obj = obj.get(part)
        else:
            return None
    return obj


def parse_json_api(body: bytes, cfg: dict, source_id: str) -> list[RawItem]:
    """cfg: items_path (dot path to the list), fields {id,title,url,text,published,author} -> dot paths."""
    f = {"id": "id", "title": "title", "url": "url", "text": "description", "published": "publishedAt",
         "author": "author"} | cfg.get("fields", {})
    out = []
    for x in dig(json.loads(body), cfg["items_path"]) or []:
        url, title = dig(x, f["url"]) or "", dig(x, f["title"]) or ""
        native = str(dig(x, f["id"]) or url or title)
        if not native or not title:
            continue
        p = dig(x, f["published"])
        published = (int(p * 1000 if p < 1e11 else p) if isinstance(p, (int, float))
                     else iso_ms(p, cfg.get("tz", 0)))
        out.append(RawItem(source_id=source_id, source_type="json_api", native_id=native, title=str(title),
                           text=html_text(str(dig(x, f["text"]) or "")), url=url, author=str(dig(x, f["author"]) or ""),
                           lang=cfg.get("lang", ""), published_at=published, raw=x))
    return out


class JsonApi(PollSource):
    """Any JSON news endpoint. `url` and `headers` may hold ${ENV_VAR} placeholders for API keys."""
    type = "json_api"
    interval = 120.0

    async def poll(self):
        url = self.secrets.fill(self.cfg["url"]) if self.secrets else self.cfg["url"]
        headers = {k: self.secrets.fill(v) if self.secrets else v for k, v in self.cfg.get("headers", {}).items()}
        body = await self.http.get(url, headers=headers, timeout=self.timeout)
        if body is None:
            return []
        return parse_json_api(body, self.cfg, self.id)


def registry() -> dict:
    from .keyed import TelegramMTProto, XStream
    return {c.type: c for c in (Rss, TelegramWeb, Bluesky, Gdelt, HtmlList, Calendar, JsonApi, XStream,
                                TelegramMTProto)}
