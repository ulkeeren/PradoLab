"""Macro calendar (TG-54): parsers on trimmed real pages, first releases, versioned store, event study."""
import io
import json
import os
import zipfile
from datetime import date

import numpy as np
import pytest

from pradolab.macro import __main__ as cli
from pradolab.macro import sources as s
from pradolab.macro import store, study

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "macro")


def fx(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return f.read()


# ---- time zones --------------------------------------------------------------------------------------------------

def test_time_zones():
    assert s.utc_text(s.et_ms(2026, 7, 15, 8, 30)) == "2026-07-15 12:30"      # EDT
    assert s.utc_text(s.et_ms(2026, 12, 9, 14, 0)) == "2026-12-09 19:00"      # EST
    assert s.utc_text(s.cet_ms(2026, 12, 17, 14, 15)) == "2026-12-17 13:15"   # CET
    assert s.utc_text(s.cet_ms(2024, 6, 6, 14, 15)) == "2024-06-06 12:15"     # CEST
    assert s.utc_text(s.cet_ms(2026, 3, 29, 12, 0)) == "2026-03-29 10:00"     # last Sunday of March: summer time
    assert s.utc_text(s.cet_ms(2026, 10, 25, 12, 0)) == "2026-10-25 11:00"    # last Sunday of October: winter
    assert s.ist_text(s.et_ms(2026, 12, 9, 14, 0)) == "2026-12-09 22:00"


def test_fraction_numbers():
    assert s._num("3-3/4") == 3.75 and s._num("1") == 1 and s._num("0") == 0 and s._num("1‑1/4") == 1.25


# ---- FOMC ---------------------------------------------------------------------------------------------------------

def test_fomc_calendar():
    m = s.parse_fomc_calendar(fx("fomc_calendar.htm"))
    assert [x["day"] for x in m] == [date(2025, 1, 29), date(2025, 3, 19), date(2027, 1, 27)]
    assert m[0]["statement"].endswith("/newsevents/pressreleases/monetary20250129a.htm")
    assert m[1]["sep"] and not m[0]["sep"]
    assert m[2]["statement"] == ""  # future meeting: no statement yet


def test_fomc_history_skips_notation_votes_and_cancelled():
    m = s.parse_fomc_history(fx("fomc_hist_2020.htm"))
    assert [x["day"] for x in m] == [date(2020, 1, 29), date(2020, 3, 2), date(2020, 3, 15)]
    assert m[1]["statement"].endswith("monetary20200303a.htm")  # unscheduled: released the next morning


def test_fomc_statement_time_and_range():
    ts, lo, hi = s.parse_fomc_statement(fx("fomc_statement_20200303.htm"), date(2020, 3, 3))
    assert (s.utc_text(ts), lo, hi) == ("2020-03-03 15:00", 1.0, 1.25)  # 10:00 a.m. EST, cut to 1 to 1-1/4
    ts, lo, hi = s.parse_fomc_statement(fx("fomc_statement_20251210.htm"), date(2025, 12, 10))
    assert (s.utc_text(ts), lo, hi) == ("2025-12-10 19:00", 3.5, 3.75)


class FakeHttp:
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def get(self, url):
        self.calls.append(url)
        for k, v in self.pages.items():
            if k in url:
                return v.encode()
        raise AssertionError(f"unexpected fetch {url}")


def test_fomc_rows_previous_and_no_refetch():
    pages = {"fomccalendars": fx("fomc_calendar.htm"), "fomchistorical2020": "<html></html>",
             "monetary20250129a": fx("fomc_statement_20251210.htm").replace("December 10, 2025", "January 29, 2025"),
             "monetary20250319a": fx("fomc_statement_20251210.htm")}
    http = FakeHttp(pages)
    rows = s.fomc(http, {}, log=lambda *_: None)
    assert [r["id"] for r in rows] == ["fomc-20250129", "fomc-20250319", "fomc-20270127"]
    assert rows[1]["previous"] == rows[0]["actual"] == 3.75 and rows[2]["previous"] == 3.75
    assert rows[2]["actual"] is None and s.utc_text(rows[2]["ts"]) == "2027-01-27 19:00"
    assert rows[1]["press_ts"] - rows[1]["ts"] == 30 * 60_000
    http2 = FakeHttp(pages)
    s.fomc(http2, {r["id"]: r for r in rows}, log=lambda *_: None)
    assert not any("pressreleases" in u for u in http2.calls)  # known decisions are not fetched again


# ---- ECB, BoJ, TCMB -----------------------------------------------------------------------------------------------

def test_ecb_parsers():
    arch = s.parse_ecb_archive(fx("ecb_archive_2024.html"))
    assert arch[0][0] == date(2024, 12, 12) and "ecb.mp241212" in arch[0][1]
    cal = s.parse_ecb_calendar(fx("ecb_calendar.html"))
    assert cal[:3] == [date(2026, 12, 17), date(2027, 2, 4), date(2027, 3, 18)]
    dfr = s.parse_ecb_dfr("KEY,FREQ,TIME_PERIOD,OBS_VALUE\nX,B,2024-06-12,3.75\nX,B,2024-12-18,3.0\nX,B,2019-09-18,-0.5\n")
    assert dfr[0] == (date(2019, 9, 18), -0.5)
    assert s._rate_at(dfr, date(2024, 12, 12)) == 3.75  # decision day: the old rate is in force
    assert s._rate_at(dfr, date(2024, 12, 26)) == 3.0   # two weeks on: the decided one


def test_ecb_times_change_in_july_2022():
    old, new = s.cet_ms(2022, 6, 9, 13, 45), s.cet_ms(2022, 7, 21, 14, 15)
    assert s.utc_text(old)[11:] == "11:45" and s.utc_text(new)[11:] == "12:15"
    assert s.ECB_NEW_TIMES == date(2022, 7, 21)


def test_boj():
    st = s.parse_boj_statements(fx("boj_statements_2025.htm"))
    assert st[0][0] == date(2025, 1, 24) and st[-1][0] == date(2025, 12, 19)
    ts, rate = s.parse_boj_statement(fx("boj_statement_250501.htm"), date(2025, 5, 1))
    assert (s.utc_text(ts), rate) == ("2025-05-01 02:55", 0.5)  # meeting ended 11:55 Tokyo
    neg = "<p>apply a negative interest rate of minus 0.1 percent to the Policy-Rate Balances</p>"
    assert s.parse_boj_statement(neg, date(2023, 1, 18)) == (None, -0.1)
    rng = "<p>encourage the uncollateralized overnight call rate to remain at around 0 to 0.1 percent.</p>"
    assert s.parse_boj_statement(rng, date(2024, 3, 19))[1] == 0.1
    days = s.parse_boj_schedule(fx("boj_schedule.htm"))
    assert days[:2] == [date(2027, 1, 22), date(2027, 3, 18)]


def test_tcmb():
    ppk = s.parse_tcmb_ppk(fx("tcmb_ppk_2026.html"))
    assert [d for d, _ in ppk] == [date(2026, 9, 10), date(2026, 10, 22), date(2026, 12, 10)]  # '22&nbsp;Ekim'
    assert ppk[-1][1].endswith("duy2026-53")
    assert s.parse_tcmb_decision(fx("tcmb_decision_2021_13.html")) == (17.0, 19.0)
    assert s.parse_tcmb_decision("<p>bir hafta vadeli repo ihale faiz oranının yüzde 17 düzeyinde sabit</p>") == (17, 17)
    assert s.parse_tcmb_decision("<p>bir hafta vadeli repo ihale faiz oranının yüzde 39,5'ten yüzde 38'e</p>") == (
        39.5, 38.0)
    assert s.utc_text(s._utc_ms(2026, 12, 10, 14, 0, 3)) == "2026-12-10 11:00"


# ---- US data: BEA and BLS --------------------------------------------------------------------------------------------

def listing(*rows):
    return "<table>" + "".join(
        f'<tr class="release-row"><td headers="a" class="b"><a href="/news/{u}" hreflang="en">{n}</a>        </td>'
        f'<td headers="c"><time datetime="{t}">some day</time>\n</td></tr>' for u, n, t in rows) + "</table>"


GDP2 = ("2026/gdp-second-3q", "GDP (Second Estimate) and Corporate Profits, 3rd Quarter 2026",
        "2026-11-25T08:31:00-05:00")
GDP1 = ("2026/gdp-advance-3q", "GDP (Advance Estimate), 3rd Quarter 2026", "2026-10-29T08:30:00-04:00")
GDP0 = ("2026/gdp-third-2q", "GDP (Third Estimate), Industries, 2nd Quarter 2026; State PCE, 2025",
        "2026-09-30T08:30:00-04:00")
OLD = ("2019/gdp", "Gross Domestic Product, Third quarter 2019 (third estimate)", "2019-12-20T08:30:00-05:00")
PCE1 = ("2026/pio-november", "Personal Income and Outlays, November 2026", "2026-12-23T08:30:00-05:00")
PCE0 = ("2026/pio-october", "Personal Income and Outlays, October 2026", "2026-11-25T10:00:00-05:00")
SIDE = ("2026/county", "GDP by County and Personal Income by County, 2025", "2026-12-02T08:30:00-05:00")
growth = "<p>Real gross domestic product (GDP{}) {} percent in the third quarter, before that 9.9</p>"
income = ("<p>From the same month one year ago, the PCE price index increased 2.9 percent. From the preceding month, "
          "the PCE price index for November {}. Excluding food and energy, the PCE price index {}.</p>")
PAGES = {GDP2[0]: growth.format(" ", "increased at an annual rate of 3.1"),
         GDP1[0]: growth.format("", "increased at an annual rate of 3.4"),
         GDP0[0]: growth.format("", "decreased at an annual rate of 0.2"),
         PCE1[0]: income.format("increased 0.2 percent", "was unchanged"),
         PCE0[0]: income.format("decreased 0.1 percent", "increased less than 0.1 percent")}
DATES = {"Gross Domestic Product": {"release_dates": ["2026-10-29T12:30:00+00:00", "2027-01-28T13:30:00+00:00"]},
         "Personal Income and Outlays": {"release_dates": ["2026-12-23T13:30:00+00:00", "2027-01-28T13:30:00+00:00"]}}


class Bea:
    def __init__(self):
        self.asked = []

    def get(self, url, data=None):
        self.asked.append(url)
        assert "stlouisfed" not in url
        if url == s.BEA_DATES:
            return json.dumps(DATES).encode()
        if url == s.BEA_CURRENT:
            return listing(PCE1, SIDE).encode()
        if "/archive" in url:
            pages = [[GDP2, GDP1], [GDP0, OLD]] if "=451&" in url else [[PCE0, OLD]]
            return listing(*pages[int(url.split("page=")[1])]).encode()
        return PAGES[url.split("/news/")[1]].encode()


def test_bea_reads_each_release_once_and_adds_the_schedule():
    http = Bea()
    rows = {r["id"]: r for r in s.bea(http, {}, log=lambda *_: None)}
    gdp = [r for r in rows.values() if r["kind"] == "GDP"]
    assert [(r["title"], r["previous"], r["actual"]) for r in gdp] == [
        ("Real GDP (Q2 2026)", None, -0.2), ("Real GDP (Q3 2026)", -0.2, 3.4), ("Real GDP (Q3 2026)", 3.4, 3.1),
        ("Real GDP", 3.1, None)]  # an earlier estimate counts as the previous figure; the next one is not out
    assert s.utc_text(rows["us-gdp-20261125"]["ts"]) == "2026-11-25 13:30"  # the page is stamped 08:31
    assert s.utc_text(rows["us-pce_mm-20261125"]["ts"]) == "2026-11-25 15:00"  # BEA does move to 10:00
    assert [rows[f"us-{m}-20261125"]["actual"] for m in ("pce_mm", "core_pce_mm")] == [-0.1, 0.0]
    assert [rows[f"us-{m}-20261223"]["actual"] for m in ("pce_mm", "core_pce_mm")] == [0.2, 0.0]
    assert rows["us-core_pce_mm-20270128"]["actual"] is None and len(rows) == 4 + 2 * 3

    again = Bea()
    assert s.bea(again, rows, log=lambda *_: None) == list(rows.values())
    assert len(again.asked) == 4  # schedule, current releases, one archive page per kind: no release a second time


def test_bea_titles():
    p = s.bea_period
    assert p("GDP", "Gross Domestic Product, Fourth Quarter and Year 2019 (Advance Estimate)") == "Q4 2019"
    assert p("GDP", "Gross Domestic Product, 3rd Quarter 2025 (Initial Estimate) and Corporate Profits") == "Q3 2025"
    assert p("GDP", "GDP by Industry, 3rd Quarter 2018") is None and p("GDP", SIDE[1]) is None
    assert p("PCE", "Personal Income and Outlays: May 2020") == "May 2020"
    assert p("PCE", "Personal Income and Outlays, October and November 2025") == "Nov 2025"
    assert p("PCE", "Personal Income and Outlays, Data Update, September 2025") is None


@pytest.mark.parametrize("page, headline, core", [
    (b"The PCE price index increased 0.1 percent. Excluding food and energy, the PCE price index also increased 0.2 "
     b"percent.", 0.1, 0.2),
    (b"The PCE price index had no change. Excluding food and energy, the PCE price index had no change.", 0, 0),
    (b"The PCE price index was unchanged from September. The PCE price index excluding food and energy was also "
     b"unchanged (table 9).", 0, 0)])
def test_bea_pages_of_2020(page, headline, core):
    page = b"<p>Real PCE increased 0.4 percent. " + page + b"</p>"
    assert s.bea_income(page) == {"pce_mm": headline, "core_pce_mm": core}


def workbook(rows):
    """{cell: text} per row -> an xlsx as the Philadelphia Fed writes it: words shared, numbers in place."""
    words = [v for r in rows for v in r.values() if not v.lstrip("-").replace(".", "").isdigit()]
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    cells = lambda i, r: "".join(  # noqa: E731
        f'<c r="{c}{i}" t="s"><v>{words.index(v)}</v></c>' if v in words else f'<c r="{c}{i}"><v>{v}</v></c>'
        for c, v in r.items())
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("xl/sharedStrings.xml", f"<sst {ns}>" + "".join(f"<si><t>{w}</t></si>" for w in words) + "</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet {ns}><sheetData/></worksheet>")
        z.writestr("xl/worksheets/sheet2.xml", f"<worksheet {ns}><sheetData>" + "".join(
            f'<row r="{i}">{cells(i, r)}</row>' for i, r in enumerate(rows, 1)) + "</sheetData></worksheet>")
    return out.getvalue()


def test_philadelphia_fed_workbooks():
    head = [{"A": "Consumer Price Index"}, {"A": "Date", "B": "First", "C": "Second"}]
    body = workbook(head + [{"A": "2026:09", "B": "8.0663", "C": "7.1"}, {"A": "2025:10", "B": "#N/A", "C": "1.0"},
                            {"A": "2026:06", "B": "-4.9536"}])
    assert s.philly_first(body, annual=True) == {date(2026, 9, 1): 0.6, date(2026, 6, 1): -0.4}
    assert s.philly_first(body, annual=False)[date(2026, 9, 1)] == 8.0663
    rate = workbook([{"A": "DATE", "B": "RUC25Q4", "C": "RUC26Q1", "D": "RUC26Q2"},
                     {"A": "2025:09", "B": "#N/A", "C": "4.4"},  # out late: only seen after January's revision
                     {"A": "2025:10", "B": "4.3", "C": "4.5"}, {"A": "2025:11", "C": "4.6"},
                     {"A": "2025:12", "C": "4.2", "D": "4.1"}, {"A": "2026:01", "C": "4.0"},
                     {"A": "2026:04", "D": "3.9"}])
    assert s.philly_unemployment(rate) == {date(2025, 10, 1): 4.3, date(2025, 12, 1): 4.2, date(2026, 1, 1): 4.0,
                                           date(2026, 4, 1): 3.9}


def test_bls_days():
    for kind in s.BLS_DAYS:
        days = s.bls_days(kind)
        assert all(len(x.split()) == 12 for x in s.BLS_DAYS[kind].values())
        assert days == sorted(days) and all(d.weekday() < 5 for d, _ in days)
        assert len({m for _, m in days}) == len(days)  # no month twice
    assert (date(2025, 11, 20), date(2025, 9, 1)) in s.bls_days("NFP")
    assert (date(2025, 12, 18), date(2025, 11, 1)) in s.bls_days("CPI")


class Bls:
    """The API with 1% inflation a month until `newest`, and first releases for October 2026 only."""

    def __init__(self, newest):
        self.newest, self.asked = newest, []

    def get(self, url, data=None):
        self.asked.append(url)
        if url == s.BLS_API:
            q = json.loads(data)
            months = [(y, m) for y in range(int(q["startyear"]), int(q["endyear"]) + 1) for m in range(1, 13)
                      if (y, m) <= self.newest]
            level = lambda i: f"{100 * 1.01 ** i:.6f}"  # noqa: E731
            return json.dumps({"status": "REQUEST_SUCCEEDED", "message": [], "Results": {"series": [
                {"seriesID": x, "data": [{"year": str(y), "period": f"M{m:02d}",
                                          "value": "-" if (y, m) == (2025, 10) else level(i)}
                                         for i, (y, m) in enumerate(months)][::-1]} for x in q["seriesid"]]}}).encode()
        if "rucQvMd" in url:
            return workbook([{"A": "DATE", "B": "RUC26Q4"}, {"A": "2026:10", "B": "4.1"}])
        return workbook([{"A": "Date", "B": "First"}, {"A": "2026:10", "B": "165.0" if "employ" in url else "4.2853"}])


def test_bls_first_releases():
    now = s.et_ms(2026, 12, 25)
    rows = {r["id"]: r for r in s.bls(Bls((2026, 11)), {}, now_ms=now, log=lambda *_: None)}
    oct_, nov, dec = (rows[f"us-cpi_mm-{d}"] for d in ("20261110", "20261210", "20270113"))
    assert (oct_["actual"], oct_["revised"]) == (0.4, 1.0)  # as first published, and today
    assert (nov["title"], nov["previous"], nov["actual"]) == ("CPI m/m (Nov 2026)", 0.4, 1.0)  # newest: from the API
    assert (dec["title"], dec["previous"], dec["actual"]) == ("CPI m/m", 1.0, None)
    assert s.utc_text(dec["ts"]) == "2027-01-13 13:30"
    assert rows["us-payrolls-20261106"]["actual"] == 165.0 and rows["us-unemployment-20261106"]["actual"] == 4.1
    assert rows["us-cpi_mm-20260911"]["actual"] is None  # no first release on record: empty, not today's value
    assert rows["us-cpi_yy-20260911"]["actual"] == 12.7  # this index is never revised
    assert rows["us-cpi_yy-20261110"]["actual"] is None  # a year earlier was never collected
    # what an update stored as the first release stays, whatever the API says a month later
    later = s.bls(Bls((2026, 12)), rows | {nov["id"]: nov | {"actual": 0.5}}, now_ms=s.et_ms(2027, 1, 14),
                  log=lambda *_: None)
    assert {r["id"]: r["actual"] for r in later}[nov["id"]] == 0.5


def test_bls_release_that_did_not_come():
    said = []
    def at(day): return {r["id"]: r for r in s.bls(Bls((2026, 11)), {}, now_ms=day, log=said.append)}  # noqa: E704
    assert at(s.et_ms(2027, 1, 14))["us-cpi_mm-20270113"]["actual"] is None  # a day late: still in the calendar
    said.clear()
    assert "us-cpi_mm-20270113" not in at(s.et_ms(2027, 1, 20)) and any("Dec 2026 is not out" in x for x in said)
    said.clear()
    at(s.et_ms(2027, 11, 20))
    assert any("BLS_DAYS ends" in x for x in said)
    with pytest.raises(ValueError, match="threshold"):
        s.parse_bls(b'{"status": "REQUEST_NOT_PROCESSED", "message": ["daily threshold reached"], "Results": {}}')


def test_mpt():
    page = ('var RateMovesBasisPoints = ["400 - 425"];\n'
            'var contract1_startDate = ["2027-03-17"];\n'
            'var contract1_ProbsCut = [["2026-12-16",3.3],["2026-12-15",2.9]];\n'
            'var contract1_ProbsHike = [["2026-12-16",91.5],["2026-12-15",91.6]];\n')
    rows = s.parse_mpt(page)
    assert rows[0] == {"date": "2026-12-16", "period_start": "2027-03-17", "p_cut": 3.3, "p_hike": 91.5,
                       "current_range": "400 - 425"}
    assert len(rows) == 2


# ---- store and update ------------------------------------------------------------------------------------------

def _row(id, ts, **kw):
    return s.row(id, "FOMC", "US", "x", ts, **kw)


def test_store_versions(tmp_path):
    root = str(tmp_path)
    rows = store.finish([_row("a", 1_800_000_000_000, actual=4.25, expected=4.0)])
    assert rows[0]["surprise"] == 0.25 and rows[0]["istanbul"] == "2027-01-15 11:00"
    from datetime import datetime, timezone
    p1 = store.save(root, "events", rows, store.EVENTS, now=datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert p1 and store.save(root, "events", rows, store.EVENTS) is None  # unchanged: no new version
    rows2 = store.finish([_row("a", 1_800_000_000_000, actual=4.5)])
    p2 = store.save(root, "events", rows2, store.EVENTS, now=datetime(2026, 1, 2, tzinfo=timezone.utc))
    assert p2 != p1 and os.path.exists(p1) and store.load(root)[0]["actual"] == 4.5


def test_update_keeps_failed_source_rows(tmp_path, monkeypatch):
    root = str(tmp_path)
    store.save(root, "events", store.finish([s.row("ecb-20260101", "ECB", "EA", "old", 1_767_000_000_000),
                                             s.row("fomc-20260101", "FOMC", "US", "old", 1_767_000_000_000),
                                             s.row("us-gdp-20260101", "GDP", "US", "old", 1_767_000_000_000,
                                                   source="bea.gov"),
                                             s.row("us-cpi_mm-20260101", "CPI", "US", "old", 1_767_000_000_000,
                                                   source="FRED/ALFRED")]),
               store.EVENTS)
    monkeypatch.setattr(s, "fomc", lambda http, known, log: [s.row("fomc-20260101", "FOMC", "US", "new",
                                                                   1_767_000_000_000)])
    monkeypatch.setattr(s, "ecb", lambda http, log: (_ for _ in ()).throw(OSError("down")))
    for name in ("boj", "tcmb"):
        monkeypatch.setattr(s, name, lambda http, known, log: [])
    monkeypatch.setattr(s, "fed_probs", lambda http: [])
    for name in ("bea", "bls"):
        monkeypatch.setattr(s, name, lambda http, known, log: 1 / 0)
    cli.update(root, log=lambda *_: None)
    got = {r["id"]: r["title"] for r in store.load(root)}
    assert got == {"ecb-20260101": "old", "fomc-20260101": "new", "us-gdp-20260101": "old"}  # FRED's rows are gone


def test_upcoming_prints_both_clocks(tmp_path):
    root = str(tmp_path)
    ts = s.et_ms(2027, 1, 27, 14, 0)
    store.save(root, "events", store.finish([_row("fomc-20270127", ts, previous=4.25)]), store.EVENTS)
    out = io.StringIO()
    cli.upcoming(root, days=30, now_ms=ts - 86_400_000, out=out)
    text = out.getvalue()
    assert "2027-01-27 22:00" in text and "19:00" in text and "4.25" in text


# ---- event study -------------------------------------------------------------------------------------------------

def test_event_study_finds_a_planted_spike():
    rng = np.random.default_rng(1)
    days = 40
    t0 = 1_767_225_600_000  # 2026-01-01 00:00 UTC (a Thursday)
    n = days * 1440
    minute = t0 + np.arange(n) * 60_000
    ret = rng.normal(0, 1e-4, n)
    events = []
    for d in (10, 17, 24, 31):  # Fridays, 13:30 UTC
        e = d * 1440 + 13 * 60 + 30
        ret[e:e + 5] += rng.choice([-1, 1]) * 2e-3  # a 5-minute jump, 20x the normal minute
        events.append({"kind": "NFP", "ts": t0 + e * 60_000, "exact": True, "titles": ["NFP"], "rows": []})
    last = 100 * np.exp(np.cumsum(ret))
    trades = np.full(n, 100.0)
    m = {"ALL": (minute, trades, trades * 10, last)}
    for sym in study.SYMBOLS:
        m[sym] = (minute, trades, trades * 10, last)
    g, total = study.grids(m, t0, t0 + n * 60_000)
    busy = study.mark_busy(events, t0, n)
    r = study.study_kind(events, g, busy, t0, n)
    btc = r["symbols"]["BTCUSDT"]
    assert r["n"] == 4
    assert btc["windows"]["first_5"]["median"] > 5 and btc["windows"]["first_5"]["share_above_1"] == 1
    assert 0.5 < btc["windows"]["60_180"]["median"] < 2
    assert btc["duration"]["under_1_5"] <= 5
    assert btc["direction"]["up_first_5"] + btc["direction"]["down_first_5"] == 4


def test_controls_skip_event_days_and_weekends():
    t0 = 1_767_225_600_000  # Thursday
    n = 30 * 1440
    busy = np.zeros(n, dtype=bool)
    e = 8 * 1440 + 600  # Friday 2026-01-09 10:00
    busy[e + 1440 - 30:e + 1440 + 120] = True  # Saturday is weekend anyway; mark next Monday's slot busy
    busy[e + 3 * 1440 - 30:e + 3 * 1440 + 120] = True
    cs = study.controls(e, busy, n, t0 // 86_400_000)
    days = [(c - e) // 1440 for c in cs]
    assert 3 not in days and 1 not in days and 2 not in days and -1 in days  # Monday busy; Sat/Sun other class
