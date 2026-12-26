"""News service: schema, dedup, topics, symbols, sentiment, config, store. Stdlib only: runs on any interpreter."""
import gzip
import json

import pytest

from pradolab.news import config
from pradolab.news.enrich import LexiconScorer, SymbolLinker, TopicTagger, make_scorer
from pradolab.news.model import Deduper, Event, RawItem, canonical_url, normalize, tokens
from pradolab.news.store import Archive, Store

UNIVERSE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ONEUSDT", "OPENUSDT", "HOMEUSDT", "SAFEUSDT", "TRUMPUSDT", "GSUSDT",
            "1000PEPEUSDT", "XAUUSDT", "币安人生USDT", "OPUSDT"]
ALIASES = {"bitcoin": "BTC", "ethereum": "ETH", "pepe": "PEPE", "gold": "XAU", "altın": "XAU"}


def raw(title, source="a", url="", text="", native=None, received=1_000_000, published=None):
    return RawItem(source_id=source, source_type="rss", native_id=native or url or title, title=title, text=text,
                   url=url, received_at=received, published_at=published)


# ---- normalization -----------------------------------------------------------------------------------------------

def test_canonical_url_drops_tracking_and_noise():
    assert canonical_url("http://www.Reuters.com/markets/x/?utm_source=bsky&b=2&a=1#top") == \
        "https://reuters.com/markets/x?a=1&b=2"
    assert canonical_url("https://m.example.com/") == "https://example.com/"
    assert canonical_url("") == ""


def test_tokens_fold_case_accents_turkish_and_prefix():
    assert tokens("BREAKING: Fed cuts rates https://x.y/z") == ["fed", "cuts", "rates"]
    assert tokens("🚨 JUST IN: Fed cuts rates") == tokens("⚡️LATEST - Fed cuts rates") == ["fed", "cuts", "rates"]
    assert tokens("FAİZ KARARI") == tokens("faiz kararı") == ["faiz", "karari"]


def test_normalize_builds_ids_and_keys():
    a = normalize(raw("Some title", url="https://www.x.com/a?utm_medium=rss"))
    b = normalize(raw("Other", source="b", url="http://x.com/a/"))
    assert a.url == b.url == "https://x.com/a"
    assert a.dedup_key == b.dedup_key and a.id != b.id  # same article URL, different source posts
    assert normalize(raw("No url", native="post-1")).dedup_key.startswith("s:")
    assert a.first_seen_source == "a" and a.received_at == 1_000_000


# ---- dedup -------------------------------------------------------------------------------------------------------

def test_dedup_exact_title_across_sources():
    d = Deduper()
    d.add("i1", "Bitcoin ETF sees record inflows of $1.2 billion", "", 0, "coindesk")
    assert d.match("BITCOIN ETF SEES RECORD INFLOWS OF $1.2 BILLION!", "", 10, "cointelegraph") == "i1"


def test_dedup_near_duplicate_across_sources():
    d = Deduper()
    d.add("i1", "Fed cuts rates by 25 bps to 3.75%", "", 0, "fed_press")
    assert d.match("JUST IN: Fed cuts rates by 25 bps to 3.75%, its third cut this year", "", 5, "tg") == "i1"
    assert d.match("Bank of Japan holds rates at 0.75% as yen slides", "", 5, "tg") is None


def test_dedup_needs_same_numbers():
    """TCMB '(2025-63)' vs '(2025-55)' once merged: different numbers are different news."""
    d = Deduper()
    d.add("i1", "Faiz Oranlarına İlişkin Basın Duyurusu (2025-63)", "", 0, "tcmb_ppk")
    assert d.match("Faiz Oranlarına İlişkin Basın Duyurusu (2025-55)", "", 1, "gdelt_turkey") is None
    assert d.match("Faiz Oranlarına İlişkin Basın Duyurusu (2024-70)", "", 1, "gdelt_turkey") is None
    assert d.match("Bitcoin falls below $85,000 as ETF outflows mount", "", 1, "x") is None
    assert d.match("faiz oranlarına ilişkin basın duyurusu (2025-63)", "", 1, "gdelt_turkey") == "i1"


def test_dedup_ignores_same_source_series_and_expires():
    d = Deduper(window_ms=1000)
    d.add("i1", "Anayasa Mahkemesinin 25/6/2026 Tarihli Kararı hakkında", "", 0, "resmi_gazete")
    assert d.match("Anayasa Mahkemesinin 25/6/2026 Tarihli Kararı hakkında", "", 1, "resmi_gazete") is None
    assert d.match("Anayasa Mahkemesinin 25/6/2026 Tarihli Kararı hakkında", "", 1, "gdelt") == "i1"
    assert d.match("Anayasa Mahkemesinin 25/6/2026 Tarihli Kararı hakkında", "", 5000, "gdelt") is None


def test_dedup_skips_short_titles_but_uses_lead():
    d = Deduper()
    d.add("i1", "Markets wrap", "", 0, "a")
    assert d.match("Markets wrap", "", 1, "b") is None  # too generic to merge
    d.add("i2", "BREAKING", "Binance will list Foo token on December 3 with seed tag", 0, "a")
    assert d.match("🚨 BREAKING", "Binance will list Foo token on December 3 with seed tag", 1, "b") == "i2"


# ---- topics ------------------------------------------------------------------------------------------------------

def seed_topics():
    return TopicTagger(config.load()["topics"])


def test_fed_rates_needs_rate_context():
    t = seed_topics()
    assert "fed_rates" not in t.tag("Federal Reserve Board announces termination of enforcement actions with "
                                    "Gardner Bancshares, Inc.")
    assert "fed_rates" not in t.tag("Federal Reserve Board releases results of the 2025 Survey of Consumer Finances")
    assert "fed_rates" in t.tag("Fed holds rates steady as inflation cools")
    assert "fed_rates" in t.tag("Federal Reserve cuts interest rates by 25 basis points")
    assert "fed_rates" in t.tag("Minutes of the Federal Open Market Committee (FOMC)")


def test_topic_rules_any_language():
    t = seed_topics()
    assert t.tag("Cumhurbaşkanlığı Atama Kararları") == ["appointments"]
    assert "appointments" in t.tag("Trump nominates new SEC commissioner")
    assert "central_banks" in t.tag("FAİZ ORANLARINA İLİŞKİN BASIN DUYURUSU")
    assert "listings" in t.tag("Binance Will List Foo (FOO) with Seed Tag Applied")
    assert "hacks" in t.tag("Bridge exploited, $40M drained")
    assert "conferences" in t.tag("Speakers announced for Consensus 2026")
    assert t.tag("Morning all, happy Monday!") == []


def test_topic_keyword_prefix_and_regex():
    t = TopicTagger({"x": {"keywords": ["atan*"]}, "y": {"regex": [r"\bQ[1-4] earnings\b"]}})
    assert t.tag("Yeni başkan atandı") == ["x"]
    assert t.tag("Strong Q3 earnings") == ["y"]
    assert t.tag("Satan") == []  # prefix must start a word


# ---- symbols -----------------------------------------------------------------------------------------------------

def test_symbols_ticker_name_cashtag():
    lk = SymbolLinker(UNIVERSE, ALIASES)
    assert lk.link("BTC rallies") == lk.link("Bitcoin rallies") == lk.link("$btc rallies") == ["BTCUSDT"]
    assert lk.link("Ethereum and SOL outperform; PEPE pumps") == ["1000PEPEUSDT", "ETHUSDT", "SOLUSDT"]
    assert lk.link("BTC/USDT and OP-USDT perpetuals") == ["BTCUSDT", "OPUSDT"]
    assert lk.link("Goldman Sachs (GS) upgrades") == ["GSUSDT"]
    assert lk.link("Altın rekor kırdı") == ["XAUUSDT"]
    assert lk.link("币安人生 涨了") == ["币安人生USDT"]


def test_symbols_no_false_match_on_common_words():
    lk = SymbolLinker(UNIVERSE, ALIASES)
    assert lk.link("The one thing people open at home is a safe; open interest rises") == []
    assert lk.link("The ONE thing: OPEN your HOME SAFE") == []  # STOP words, even in capitals
    assert lk.link("TRUMP SAYS TARIFFS ON EVERYTHING START MONDAY") == []  # mostly-capitals line
    assert lk.link("Memecoin $TRUMP jumps 20%") == ["TRUMPUSDT"]
    assert lk.link("OP said the US and the UK agreed") == []  # 2-letter tickers need $ or a pair


# ---- sentiment ---------------------------------------------------------------------------------------------------

def test_lexicon_scorer():
    s = LexiconScorer()
    pos = s.score("Bitcoin surges to all-time high as ETF inflows soar")
    neg = s.score("Exchange hacked, $40M stolen; token plunges")
    neutral = s.score("Fed publishes minutes of its November meeting")
    assert pos["label"] == "positive" and pos["score"] > 0.5
    assert neg["label"] == "negative" and neg["score"] < -0.5
    assert neutral == {"score": 0.0, "label": "neutral", "model": "lexicon-v1"}
    assert s.score("Bitcoin fails to rally")["label"] == "negative"  # negation flips
    assert s.score("Borsa rekor düzeyde yükseliş gösterdi")["label"] == "positive"
    assert -1 < neg["score"] < pos["score"] < 1


def test_scorer_interface_and_finbert_fallback():
    s = make_scorer("finbert")  # transformers is not installed here, or the model is not cached: lexicon
    try:
        import transformers  # noqa: F401
    except ImportError:
        assert s.name == "lexicon-v1"
    out = s.score("Shares jump", "")
    assert set(out) == {"score", "label", "model"} and out["model"] == s.name


# ---- config ------------------------------------------------------------------------------------------------------

def test_seed_config_is_valid():
    cfg = config.load()
    ids = [s["id"] for s in cfg["source"]]
    assert len(ids) == len(set(ids)) >= 20
    assert {s["type"] for s in cfg["source"]} >= {"rss", "telegram_web", "bluesky", "gdelt", "html", "calendar"}


def test_config_validation_errors():
    bad = {"source": [
        {"id": "a", "type": "rss", "url": "https://x"},
        {"id": "a", "type": "rss", "url": "https://y"},
        {"id": "b", "type": "nope"},
        {"id": "c", "type": "rss", "interval": 1},
        {"id": "Bad Id", "type": "gdelt", "query": "x"},
        {"id": "d", "type": "bluesky"},
        {"id": "e", "type": "calendar", "url": "https://x", "format": "ics"},
        {"id": "f", "type": "bluesky", "keywords": ["x"], "interval": 5},
        {"id": "g", "type": "rss", "url": "https://x", "trust": 500, "tz": 30},
    ], "topics": {"t": {"regex": ["("]}, "u": {}}, "sentiment": {"scorer": "gpt"},
        "service": {"max_response_mb": 0}}
    with pytest.raises(config.ConfigError) as e:
        config.validate(bad)
    msg = str(e.value)
    for needle in ("duplicate id", "unknown type 'nope'", "missing 'url'", "interval must be", "id must be",
                   "needs dids, handles", "format must be", "is a stream", "bad regex", "needs keywords",
                   "scorer must be", "trust must be", "tz must be", "max_response_mb"):
        assert needle in msg, needle


def test_config_file_errors(tmp_path):
    p = tmp_path / "x.toml"
    p.write_text("[[source]]\nid = ", encoding="utf-8")
    with pytest.raises(config.ConfigError):
        config.load(p)
    with pytest.raises(config.ConfigError, match="not found"):
        config.load(tmp_path / "missing.toml")


def test_secrets_env_then_dotenv_and_redaction(tmp_path, monkeypatch):
    env = tmp_path / "fake.env"
    env.write_text("# comment\nFROM_FILE='file-secret'\nexport OTHER=2\n", encoding="utf-8")
    monkeypatch.setenv("FROM_ENV", "env-secret")
    s = config.Secrets(env)
    assert s.fill("k=${FROM_ENV}&f=${FROM_FILE}") == "k=env-secret&f=file-secret"
    assert s.get("OTHER") == "2"
    with pytest.raises(config.MissingSecret):
        s.get("NOT_SET_ANYWHERE")
    assert s.redact("GET /?k=env-secret failed") == "GET /?k=*** failed"


# ---- store -------------------------------------------------------------------------------------------------------

def enriched(title, source="a", url="", **kw):
    it = normalize(raw(title, source=source, url=url, **{k: v for k, v in kw.items() if k in ("text", "received")}))
    it.topics, it.symbols = kw.get("topics", []), kw.get("symbols", [])
    it.sentiment = {"score": 0.5, "label": "positive", "model": "lexicon-v1"}
    return it


def test_store_roundtrip_filters_and_fts(tmp_path):
    st = Store(str(tmp_path / "news.db"))
    a = enriched("Bitcoin rallies after FOMC", url="https://x.com/1", topics=["fed_rates"], symbols=["BTCUSDT"],
                 received=1000, text="Powell signalled cuts")
    b = enriched("Faiz Oranlarına İlişkin Basın Duyurusu", source="tcmb", url="https://tcmb/1",
                 topics=["central_banks"], received=2000)
    assert st.insert(a) == 1 and st.insert(b) == 2
    assert st.insert(enriched("same url again", source="z", url="https://x.com/1")) is None  # unique dedup_key
    got = st.query()
    assert [x["title"] for x in got] == [b.title, a.title]  # newest first
    assert got[1]["sentiment"] == {"score": 0.5, "label": "positive", "model": "lexicon-v1"}
    assert got[1]["symbols"] == ["BTCUSDT"] and got[1]["backfill"] is False
    assert [x["seq"] for x in st.query(topic="fed_rates")] == [1]
    assert [x["seq"] for x in st.query(symbol="btcusdt")] == [1]
    assert [x["seq"] for x in st.query(source="tcmb")] == [2]
    assert [x["seq"] for x in st.query(since=1500)] == [2]
    assert [x["seq"] for x in st.query(until=1500)] == [1]
    assert [x["seq"] for x in st.query(q="powell")] == [1]  # FTS over text
    assert [x["seq"] for x in st.query(q="faiz")] == [2]
    assert [x["seq"] for x in st.query(q='"unbalanced')] == []  # FTS syntax error -> literal search, no crash
    assert [x["seq"] for x in st.query(after_seq=1)] == [2]
    st.add_seen(a.id, "gdelt", 3000)
    st.add_seen(a.id, "gdelt", 4000)  # once per source
    assert st.query(source="gdelt")[0]["also_seen_in"] == [{"source": "gdelt", "at": 3000}]
    st.close()
    ro = Store(str(tmp_path / "news.db"), readonly=True)
    assert len(ro.query(q="bitcoin")) == 1


def test_store_events_and_health(tmp_path):
    st = Store(str(tmp_path / "news.db"))
    e = Event(id="e1", source_id="cal", ts=5000, title="CPI m/m", country="USD", impact="High", forecast="0.2%")
    st.upsert_event(e)
    st.upsert_event(Event(**{**e.__dict__, "actual": "0.3%"}))
    assert [x["actual"] for x in st.events(0, 10_000)] == ["0.3%"]
    assert st.events(6000, 10_000) == []
    st.save_health([{"id": "s", "type": "rss", "status": "ok", "last_ok": 1, "last_error": "", "last_error_at": None,
                     "errors": 0, "items": 3, "dups": 1}])
    assert st.db.execute("SELECT items FROM sources WHERE id='s'").fetchone()[0] == 3


def test_archive_appends_readable_gzip_members(tmp_path):
    a = Archive(str(tmp_path))
    a.add(raw("one", received=0))
    a.flush()
    a.add(raw("two", received=1000))
    assert a.flush() == 1
    lines = gzip.open(tmp_path / "raw-1970-01-01.jsonl.gz", "rt", encoding="utf-8").read().splitlines()
    assert [json.loads(x)["title"] for x in lines] == ["one", "two"]


# ---- review regressions (990e623) --------------------------------------------------------------------------------

def test_canonical_url_keeps_only_http_links():
    for bad in ("javascript:alert(document.domain)", "JaVaScRiPt:alert(1)", "data:text/html,<script>1</script>",
                "file:///C:/Windows/win.ini", "//evil.example/x", "vbscript:msgbox(1)", "https:///nohost"):
        assert canonical_url(bad) == "", bad
    assert normalize(raw("t", url="javascript:alert(1)", native="n1")).dedup_key.startswith("s:")


def test_page_sets_href_only_for_http_urls():
    from pathlib import Path

    import pradolab.news
    page = (Path(pradolab.news.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    href = 'href="${esc(it.url)}"'
    assert page.count(href) == 1
    assert "/^https?:/i.test(it.url" in page[page.index(href) - 200:page.index(href)]  # guarded right before


def test_blank_fts_query_lists_everything():
    st = Store(":memory:")
    st.insert(enriched("Some story about markets today", url="https://x.com/1"))
    assert len(st.query(q="  ")) == 1


def test_symbols_no_false_match_on_acronyms():
    lk = SymbolLinker(["BTCUSDT", "GMTUSDT", "AIUSDT", "NFPUSDT", "HFTUSDT", "GPSUSDT", "IPUSDT", "OPUSDT",
                       "BBUSDT", "APRUSDT", "APYUSDT"], {})
    for text in ("Fed decision due at 19:00 GMT on Wednesday", "Nvidia leads artificial intelligence (AI) rally",
                 "US NFP beats estimates", "HFT firms pile into crypto",
                 "Patent and intellectual property (IP) dispute",
                 "GPS jamming hits shipping", "As the OP (original poster) said", "Price touches the upper BB band",
                 "Earn up to 35% APR, 12% APY"):
        assert lk.link(text) == [], text
    assert lk.link("$GMT and IP/USDT rally") == ["GMTUSDT", "IPUSDT"]  # still linkable when explicit


def test_dedup_keeps_numbers_whole():
    assert tokens("Bitcoin tops $90,000; rates 4.25-4.50%, CPI 3.2%") == \
        ["bitcoin", "tops", "90,000", "rates", "4.25", "4.50", "cpi", "3.2"]
    d = Deduper()
    d.add("a", "US CPI rises 3.2% in October", "", 0, "s1")
    assert d.match("US CPI rises 2.3% in October", "", 1, "s2") is None
    assert d.match("US CPI rises 3.2% in October", "", 1, "s2") == "a"


def test_future_published_time_is_dropped():
    t = 10_000_000
    assert normalize(raw("t", received=t, published=t + 6 * 60_000)).published_at is None
    assert normalize(raw("t", received=t, published=t + 4 * 60_000)).published_at == t + 4 * 60_000
    assert normalize(raw("t", received=t, published=t - 3600_000)).published_at == t - 3600_000


def test_topic_false_matches_from_review():
    t = seed_topics()
    assert "fed_rates" not in t.tag("Investors are fed up as mortgage rates climb")
    assert "conferences" not in t.tag("Bitcoin 2025 in review: the year ETFs won")
    assert "regulation" not in t.tag("Exchange restores service within 30 sec after outage")
    assert "regulation" in t.tag("SEC sues exchange over unregistered offering")
    assert "conferences" in t.tag("Saylor to speak at Bitcoin 2026 in Las Vegas")


def test_archive_failed_flush_keeps_buffer_without_duplicates(tmp_path, monkeypatch):
    import builtins

    from pradolab.news import store as store_mod
    a = Archive(str(tmp_path))
    a.add(raw("day one", received=0))
    a.add(raw("day two", received=86_400_000))
    calls = []

    def flaky_open(*args, **kw):
        calls.append(args[0])
        if len(calls) == 2:
            raise OSError("file locked by another process")
        return builtins.open(*args, **kw)

    monkeypatch.setattr(store_mod, "open", flaky_open, raising=False)
    with pytest.raises(OSError):
        a.flush()
    assert a.flush() == 1  # only the day that failed is retried
    for day in ("1970-01-01", "1970-01-02"):
        assert len(gzip.open(tmp_path / f"raw-{day}.jsonl.gz", "rt", encoding="utf-8").read().splitlines()) == 1


def test_archive_buffer_is_bounded(tmp_path):
    a = Archive(str(tmp_path / "missing" / "dir"), max_lines=3)
    for i in range(5):
        a.add(raw(f"t{i}", received=0))
    assert sum(len(v) for v in a.buf.values()) == 3 and a.dropped == 2


# ---- follow-up: dead TCMB feed, staleness (22067d8 live check) ---------------------------------------------------

def test_seed_config_uses_live_tcmb_sources():
    cfg = config.load()
    assert not any("PPK+Kararlari" in s.get("url", "") for s in cfg["source"])  # that feed stopped at 2025-63
    by_id = {s["id"]: s for s in cfg["source"]}
    assert by_id["tcmb_ppk"]["type"] == "calendar" and by_id["tcmb_ppk"]["format"] == "tcmb_ppk_html"
    assert "{year}" in by_id["tcmb_ppk"]["url"]
    assert by_id["tcmb_press"]["interval"] <= 60  # it carries the rate decisions now
    assert by_id["resmi_gazete"]["timeout"] <= 15  # about half its connections hang: fail fast, retry soon


def test_parse_duration():
    assert [config.parse_duration(x) for x in ("45s", "90m", "6h", "3d", "1.5h")] == [45, 5400, 21600, 259200, 5400]
    for bad in ("soon", "6", "-1h", "", 6):
        with pytest.raises(ValueError):
            config.parse_duration(bad)


def test_config_rejects_bad_max_age_and_timeout():
    bad = {"source": [{"id": "a", "type": "rss", "url": "https://x", "max_age": "soon", "timeout": 0}]}
    with pytest.raises(config.ConfigError) as e:
        config.validate(bad)
    assert "max_age" in str(e.value) and "timeout" in str(e.value)


def test_store_adds_health_columns_to_an_existing_db(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE sources (id TEXT PRIMARY KEY, type TEXT, status TEXT, last_ok INTEGER, last_error TEXT,"
               " last_error_at INTEGER, errors INTEGER, items INTEGER, dups INTEGER, updated_at INTEGER)")
    db.commit()
    db.close()
    st = Store(str(path))  # the smoke-test DB on E: was created before newest_at / stale existed
    st.save_health([{"id": "s", "type": "rss", "status": "ok", "last_ok": 1, "last_error": "", "last_error_at": None,
                     "errors": 0, "items": 3, "dups": 1, "newest_at": 5, "stale": True}])
    assert tuple(st.db.execute("SELECT newest_at, stale FROM sources").fetchone()) == (5, 1)


def test_page_shows_newest_age_and_stale():
    from pathlib import Path

    import pradolab.news
    page = (Path(pradolab.news.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    assert "newest_age_s" in page and "s.stale" in page


def test_a_worktree_finds_the_main_folders_env_file(tmp_path, monkeypatch):
    inside = tmp_path / "trees" / "one"
    inside.mkdir(parents=True)
    (tmp_path / ".env").write_text("TEST_ONLY_NAME=above\n", encoding="utf-8")
    monkeypatch.chdir(inside)
    assert config.Secrets().get("TEST_ONLY_NAME") == "above"
    (inside / ".env").write_text("TEST_ONLY_NAME=here\n", encoding="utf-8")
    assert config.Secrets().get("TEST_ONLY_NAME") == "here"
