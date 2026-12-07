"""The normalized item every source is turned into, plus URL/title canonicalization and duplicate detection.

Pure stdlib (no aiohttp/feedparser), so the store, the enrichment and their tests run on any interpreter.
"""
import hashlib
import re
import time
import unicodedata
from collections import deque
from dataclasses import asdict, dataclass, field
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


def now_ms() -> int:
    return int(time.time() * 1000)


def short_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


@dataclass
class RawItem:
    """One post or article as an adapter got it, before normalization."""
    source_id: str
    source_type: str
    native_id: str                 # the source's own id (guid, post id, url): unique within the source
    title: str
    text: str = ""
    url: str = ""
    author: str = ""
    lang: str = ""
    published_at: int | None = None  # UTC ms, None when the source gives no time
    received_at: int = field(default_factory=now_ms)
    raw: dict = field(default_factory=dict)
    backfill: bool = False         # came in the source's first poll (published before we watched): no latency stats


@dataclass
class Event:
    """A calendar entry (FOMC meeting, macro release). Upserted by id; `actual` fills in when it is released."""
    id: str
    source_id: str
    ts: int                        # scheduled time, UTC ms
    title: str
    country: str = ""
    impact: str = ""
    forecast: str = ""
    previous: str = ""
    actual: str = ""
    url: str = ""


@dataclass
class Item:
    """The normalized item: one schema for every source. Stored, served and streamed as `to_dict()`."""
    id: str
    source_id: str
    source_type: str
    url: str
    title: str
    text: str
    author: str
    lang: str
    published_at: int | None
    received_at: int
    dedup_key: str
    first_seen_source: str
    symbols: list = field(default_factory=list)
    topics: list = field(default_factory=list)
    sentiment: dict = field(default_factory=dict)   # {"score": [-1, 1], "label": ..., "model": scorer name}
    also_seen_in: list = field(default_factory=list)  # [{"source": id, "at": ms}], later copies of the same story
    raw: dict = field(default_factory=dict)
    backfill: bool = False
    seq: int | None = None         # store row number, also the SSE event id

    def to_dict(self) -> dict:
        return asdict(self)


# Query parameters that only track the click; dropping them makes the same article's URLs compare equal.
_TRACKING = re.compile(r"^(utm_\w+|fbclid|gclid|dclid|msclkid|mc_cid|mc_eid|ref|ref_src|cmpid|ocid|taid|"
                       r"guccounter|guce_\w+|_ga|mkt_tok|src|via|output|feed|rss|traffic_source)$", re.I)


def canonical_url(url: str) -> str:
    """https, lower-case host without www., no fragment, no tracking params, sorted query, no trailing slash.
    Anything but an absolute http(s) URL becomes "": a javascript:/data: link would run in the page."""
    url = (url or "").strip()
    if not url:
        return ""
    p = urlsplit(url)
    if p.scheme.lower() not in ("http", "https") or not p.hostname:
        return ""
    host = p.netloc.lower().removeprefix("www.").removeprefix("m.")
    query = urlencode(sorted((k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if not _TRACKING.match(k)))
    path = p.path.rstrip("/") or "/"
    return urlunsplit(("https", host, path, query, ""))


_FOLD = str.maketrans({"ı": "i", "İ": "i"})


def fold(text: str) -> str:
    """Case- and accent-insensitive form for matching in any language (Turkish dotless i folds to i)."""
    text = unicodedata.normalize("NFKD", text.translate(_FOLD))
    return "".join(c for c in text if not unicodedata.combining(c)).casefold()


_URL_RE = re.compile(r"https?://\S+")
_PREFIX = re.compile(r"^\W*(breaking( news)?|just in|latest|update|flash|alert|son dakika)\s*[:\-–—|]+\s*", re.I)
_WORD = re.compile(r"\d+(?:[.,]\d+)*(?!\w)|\w+")  # numbers stay whole: 3.2 and 2.3 must not both be {2, 3}


def tokens(text: str) -> list[str]:
    """Normalized words: folded, no URLs, no punctuation or emoji, no 'BREAKING:' style prefix."""
    return _WORD.findall(fold(_PREFIX.sub("", _URL_RE.sub(" ", text or ""))))


MIN_TOKENS = 5  # titles shorter than this ("Markets wrap") are too generic to merge on


def story_tokens(title: str, text: str = "") -> frozenset:
    """Words the near-duplicate check compares: the title, or title + lead when the title is too short."""
    t = tokens(title)
    if len(t) < MIN_TOKENS:
        t = tokens(f"{title} {(text or '')[:300]}")
    return frozenset(t)


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _numbers(toks) -> frozenset:
    return frozenset(t for t in toks if any(c.isdigit() for c in t))


class Deduper:
    """Same story from another source inside a time window: exact normalized-title hash first, then token-set
    Jaccard. Both require the same numbers ("(2025-63)" vs "(2024-70)", "$90,000" vs "$85,000" are different news)
    and a different source (one source's look-alike titles are a series, not copies; its exact re-posts share a URL
    or post id and are caught by the store's unique dedup_key).

    URL identity is permanent and lives in the store; titles repeat over time ("Morning Bid", "Crypto market
    update"), so title matches only count inside the window.
    Simhash was the first idea, but on 10-word headlines one changed word flips ~10 of 64 bits, so it misses the
    copies it is meant to catch; Jaccard on the word sets is exact and cheap at this volume.
    """

    def __init__(self, window_ms: int = 24 * 3600_000, threshold: float = 0.6):
        self.window_ms, self.threshold = window_ms, threshold
        self.recent: deque = deque()  # (received_at, item_id, source_id, tokens), oldest first
        self.by_title: dict[str, tuple[str, str]] = {}  # title hash -> (item_id, source_id) of its first item

    @staticmethod
    def _key(toks) -> str:
        return short_hash(" ".join(sorted(toks)))

    def _prune(self, now: int):
        while self.recent and self.recent[0][0] < now - self.window_ms:
            _, item_id, _, toks = self.recent.popleft()
            key = self._key(toks)
            if self.by_title.get(key, ("",))[0] == item_id:
                del self.by_title[key]

    def match(self, title: str, text: str, now: int, source_id: str = "") -> str | None:
        """Id of an earlier item from another source that is the same story, or None."""
        self._prune(now)
        toks = story_tokens(title, text)
        if len(toks) < MIN_TOKENS:
            return None
        hit = self.by_title.get(self._key(toks))
        if hit and hit[1] != source_id:
            return hit[0]
        n, nums = len(toks), _numbers(toks)
        # shortcut: linear scan of the window (~1 us per item); fine below ~50k items/day, an inverted index beyond
        for _, item_id, src, other in reversed(self.recent):
            if (src != source_id and self.threshold * n <= len(other) <= n / self.threshold
                    and jaccard(toks, other) >= self.threshold and _numbers(other) == nums):
                return item_id
        return None

    def add(self, item_id: str, title: str, text: str, received_at: int, source_id: str = ""):
        toks = story_tokens(title, text)
        if len(toks) < MIN_TOKENS:
            return
        self.recent.append((received_at, item_id, source_id, toks))
        self.by_title.setdefault(self._key(toks), (item_id, source_id))


FUTURE_SLACK_MS = 5 * 60_000


def normalize(r: RawItem) -> Item:
    """RawItem -> Item without enrichment (symbols, topics and sentiment are added by the service).
    A publish time more than 5 min after we received the item is wrong (a poster's clock, a local time read as
    UTC) and would give a negative latency: it becomes None."""
    url = canonical_url(r.url)
    item_id = short_hash(f"{r.source_id}|{r.native_id}")
    published = r.published_at if r.published_at is None or r.published_at <= r.received_at + FUTURE_SLACK_MS \
        else None
    return Item(
        id=item_id, source_id=r.source_id, source_type=r.source_type, url=url,
        title=" ".join((r.title or "").split())[:500], text=(r.text or "").strip()[:20000],
        author=r.author or "", lang=(r.lang or "").lower()[:8], published_at=published,
        received_at=r.received_at, dedup_key="u:" + short_hash(url) if url else "s:" + item_id,
        first_seen_source=r.source_id, raw=r.raw, backfill=r.backfill,
    )
