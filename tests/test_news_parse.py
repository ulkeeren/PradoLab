"""News adapters' HTML/feed parsing on recorded fixtures (tests/fixtures/news). Needs the news venv."""
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("feedparser")
pytest.importorskip("bs4")

from pradolab.news.adapters import parse_feed, parse_fomc, parse_html_list, parse_tme  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "news"


def utc_ms(y, mo, d, h=0, mi=0):
    import calendar
    return calendar.timegm((y, mo, d, h, mi, 0)) * 1000


def test_rss_fed_press():
    items = parse_feed((FIX / "fed_press.xml").read_bytes(), "fed_press")
    assert len(items) == 3
    a = items[0]
    assert a.native_id == a.url == "https://www.federalreserve.gov/newsevents/pressreleases/bcreg20261125b.htm"
    assert a.title.startswith("Agencies announce dollar thresholds")
    assert a.published_at == utc_ms(2026, 11, 25, 20)
    assert a.lang == "en" and a.source_type == "rss"
    assert items[2].title.startswith("Minutes of the Board's discount rate")  # HTML entity decoded


def test_atom_tcmb_turkish_dates():
    items = parse_feed((FIX / "tcmb_ppk.atom").read_bytes(), "tcmb_ppk", lang="tr")
    assert [i.title for i in items] == [f"Faiz Oranlarına İlişkin Basın Duyurusu ({n})"
                                        for n in ("2025-63", "2025-55", "2025-47")]
    assert items[0].published_at == utc_ms(2025, 12, 11, 11)  # 14:00 Istanbul (UTC+3)
    assert items[0].url.endswith("/duy2025-63") and items[0].lang == "tr"


def test_entities_decoded_without_tags():
    from pradolab.news.adapters import html_text
    assert html_text("Başkan Karahan&rsquo;ın &ldquo;Görünüm&rdquo; Sunumu &#39;x&#39;") == \
        "Başkan Karahan’ın “Görünüm” Sunumu 'x'"
    assert html_text("<p>a &amp; <b>b</b></p>") == "a & b"


def test_not_a_feed():
    with pytest.raises(ValueError):
        parse_feed(b"<html><body>maintenance</body></html>", "x")


def test_telegram_web_preview():
    items = parse_tme((FIX / "tme_binance.html").read_text(encoding="utf-8"), "binance_announcements")
    assert [i.native_id for i in items] == [f"binance_announcements/{n}" for n in (9180, 9181, 9182)]
    last = items[-1]
    assert last.url == "https://t.me/binance_announcements/9182"
    assert last.title == "Binance Will Add TTWOB bStocks Tokenized Securities as Collateral Asset - 2026-11-30"
    assert "eligible collateral asset" in last.text
    assert last.published_at == utc_ms(2026, 11, 30, 3, 34) + 47_000
    assert last.author == "Binance Announcements"


def test_telegram_inline_tags_do_not_split_lines():
    html = """<div class="tgme_widget_message" data-post="ct/7"><div class="tgme_widget_message_text"><b><i
      class="emoji"><b>🚨</b></i> JUST IN: </b>Binance founder CZ weighs <a href="https://x.co/a">legal action</a>
      against Netflix<br/><br/>Details here</div><a class="tgme_widget_message_date" href="https://t.me/ct/7"><time
      datetime="2026-11-30T10:00:00+00:00">10:00</time></a></div>"""
    [it] = parse_tme(html, "ct")
    assert it.title == "🚨 JUST IN: Binance founder CZ weighs legal action against Netflix"  # source newline = space
    assert it.text.splitlines()[-1] == "Details here" and it.raw["links"] == ["https://x.co/a"]


def test_html_list_resmi_gazete():
    cfg = {"item": "#html-content .fihrist-item", "link": "a"}
    items = parse_html_list((FIX / "resmi_gazete.html").read_bytes(), "https://www.resmigazete.gov.tr/", cfg, "rg")
    assert len(items) == 8
    assert items[0].title.startswith("Dokuz Eylül Üniversitesi")  # leading '––' stripped
    assert items[0].url == "https://www.resmigazete.gov.tr/eskiler/2026/11/20261130-1.htm"
    assert items[0].published_at is None


def test_html_list_relative_links_and_time():
    html = """<ul><li class="n"><a href="/a/1">First story here</a><time datetime="2026-11-30T10:00:00Z">x</time>
              <p>lead</p></li><li class="n"><span>no link</span></li></ul>"""
    cfg = {"item": "li.n", "time": "time", "text": "p"}
    items = parse_html_list(html, "https://example.org/news/", cfg, "s")
    assert len(items) == 1
    assert items[0].url == "https://example.org/a/1" and items[0].text == "lead"
    assert items[0].published_at == utc_ms(2026, 11, 30, 10)


def test_fomc_calendar():
    ev = parse_fomc((FIX / "fomc.html").read_text(encoding="utf-8"), "fomc")
    assert [e.id for e in ev] == ["fomc-20260128", "fomc-20261209"]
    jan, dec = ev
    assert jan.ts == utc_ms(2026, 1, 28, 19)  # 14:00 EST
    assert jan.actual == "statement released"
    assert jan.url == "https://www.federalreserve.gov/newsevents/pressreleases/monetary20260128a.htm"
    assert dec.ts == utc_ms(2026, 12, 9, 19) and dec.actual == "" and "projections" in dec.title


def test_html_list_drops_non_http_links():
    html = (b'<ul><li><a href="javascript:alert(1)">Click me now please</a></li>'
            b'<li><a href="/ok">Fine story</a></li></ul>')
    items = parse_html_list(html, "https://x.org/", {"item": "li"}, "h")
    assert [i.url for i in items] == ["https://x.org/ok"]


def test_html_list_naive_time_in_source_timezone():
    html = '<div class="n"><a href="/a">Story</a><time datetime="2026-11-30T15:00:00">15:00</time></div>'
    cfg = {"item": "div.n", "time": "time", "tz": 3}  # Istanbul local time
    [it] = parse_html_list(html, "https://x.org/", cfg, "h")
    assert it.published_at == utc_ms(2026, 11, 30, 12)
    [utc] = parse_html_list(html, "https://x.org/", {"item": "div.n", "time": "time"}, "h")
    assert utc.published_at == utc_ms(2026, 11, 30, 15)  # default: naive = UTC


def test_tcmb_ppk_decision_calendar():
    from pradolab.news.adapters import parse_tcmb_ppk
    ev = parse_tcmb_ppk((FIX / "tcmb_ppk_2026.html").read_text(encoding="utf-8"), "tcmb_ppk")
    assert [e.id for e in ev] == ["tcmb-ppk-20260122", "tcmb-ppk-20261022", "tcmb-ppk-20261210"]
    jan, oct_, dec = ev
    assert jan.ts == utc_ms(2026, 1, 22, 11)  # decisions are announced at 14:00 Istanbul
    assert oct_.actual == "decision released"
    assert oct_.url == "https://www.tcmb.gov.tr/wps/wcm/connect/tr/tcmb+tr/main+menu/duyurular/basin/2026/duy2026-45"
    assert (dec.actual, dec.country, dec.impact) == ("", "TRY", "High") and dec.ts == utc_ms(2026, 12, 10, 11)


def test_tcmb_ppk_calendar_fills_year_and_emits_decision():
    import asyncio
    from datetime import datetime, timezone

    from pradolab.news.adapters import Calendar
    from pradolab.news.model import RawItem
    page = (FIX / "tcmb_ppk_2026.html").read_text(encoding="utf-8")

    class OneBody:
        def __init__(self, body):
            self.body, self.urls = body, []

        async def get(self, url, **kw):
            self.urls.append(url)
            return self.body.encode()

    http = OneBody(page)
    src = Calendar({"id": "tcmb_ppk", "type": "calendar", "format": "tcmb_ppk_html", "interval": 300,
                    "url": "https://www.tcmb.gov.tr/x/PPK/{year}"}, http)
    first = asyncio.run(src.poll())
    assert http.urls[0] == f"https://www.tcmb.gov.tr/x/PPK/{datetime.now(timezone.utc).year}"
    assert len(first) == 3 and not any(isinstance(x, RawItem) for x in first)
    http.body = page.replace("<td style=\"text-align: center;\">10 Aralık 2026</td>",
                             '<td><a href="/wps/wcm/connect/tr/tcmb+tr/main+menu/duyurular/basin/2026/duy2026-55">'
                             "10 Aralık 2026</a></td>")
    out = asyncio.run(src.poll())
    item = next(x for x in out if isinstance(x, RawItem))
    assert item.title == "TRY TCMB PPK rate decision: decision released" and item.url.endswith("/duy2026-55")
