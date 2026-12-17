"""Macro calendar (TG-54): parsers on trimmed real pages, ALFRED vintage logic, versioned store, event study."""
import io
import json
import os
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


# ---- FRED / ALFRED -------------------------------------------------------------------------------------------------

def test_fred_vintages_first_release_previous_revised():
    rel = [date(2026, 2, 11), date(2026, 3, 11), date(2026, 4, 10)]
    vint = [  # (realtime_start, realtime_end, observation, value)
        (date(2026, 1, 1), date(2026, 2, 10), date(2025, 11, 1), 100.0),
        (date(2026, 1, 1), date(2026, 3, 10), date(2025, 12, 1), 100.2),
        (date(2026, 2, 11), date(2026, 3, 10), date(2026, 1, 1), 100.5),   # January, first print: +0.3%
        (date(2026, 3, 11), date(9999, 12, 31), date(2026, 1, 1), 100.6),  # January revised to +0.4%
        (date(2026, 2, 11), date(9999, 12, 31), date(2025, 11, 1), 100.0),
        (date(2026, 3, 11), date(9999, 12, 31), date(2025, 12, 1), 100.2),
        (date(2026, 3, 11), date(9999, 12, 31), date(2026, 2, 1), 100.8),  # February: +0.2% on the revised Jan
    ]
    rows = s.us_metric_rows("cpi_mm", rel, vint, today=date(2026, 4, 9))
    jan, feb, apr = rows
    assert (jan["actual"], jan["previous"], jan["revised"]) == (0.3, 0.2, 0.4)
    assert (feb["actual"], feb["previous"]) == (0.2, 0.4)  # previous: January as revised that day
    assert apr["actual"] is None and s.utc_text(apr["ts"]) == "2026-04-10 12:30"  # scheduled, not out yet
    assert "Jan 2026" in jan["title"] and jan["kind"] == "CPI"


def test_fred_gdp_second_estimate_previous_is_advance():
    rel = [date(2026, 1, 29), date(2026, 2, 26)]
    vint = [(date(2025, 12, 1), date(9999, 12, 31), date(2025, 7, 1), 2.0),
            (date(2026, 1, 29), date(2026, 2, 25), date(2025, 10, 1), 1.4),
            (date(2026, 2, 26), date(9999, 12, 31), date(2025, 10, 1), 1.9)]
    adv, sec = s.us_metric_rows("gdp", rel, vint)
    assert (adv["actual"], adv["previous"]) == (1.4, 2.0) and "Q4 2025" in adv["title"]
    assert (sec["actual"], sec["previous"], sec["revised"]) == (1.9, 1.4, 1.9)
    # third estimate unchanged at 1.9: no new growth vintage, but the level series moved that day -> still an event;
    # a BEA side-table day (neither moved) is dropped, a coming day is kept
    rel += [date(2026, 3, 26), date(2026, 4, 2), date(2026, 4, 30)]
    rows = s.us_metric_rows("gdp", rel, vint, event_days={date(2026, 1, 29), date(2026, 2, 26), date(2026, 3, 26)},
                            today=date(2026, 4, 20))
    assert [r["id"][-8:] for r in rows] == ["20260129", "20260226", "20260326", "20260430"]
    assert (rows[2]["actual"], rows[2]["previous"]) == (1.9, 1.9) and rows[3]["actual"] is None


def test_fred_json_parsers():
    rd = json.dumps({"release_dates": [{"release_id": 10, "date": "2026-01-13"}, {"release_id": 10,
                                                                                  "date": "2026-02-11"}]})
    assert s.parse_release_dates(rd.encode()) == [date(2026, 1, 13), date(2026, 2, 11)]
    ob = json.dumps({"observations": [{"realtime_start": "2026-01-13", "realtime_end": "9999-12-31",
                                       "date": "2025-12-01", "value": "1.5"},
                                      {"realtime_start": "2026-01-13", "realtime_end": "9999-12-31",
                                       "date": "2026-01-01", "value": "."}]})
    assert s.parse_vintages(ob.encode()) == [(date(2026, 1, 13), date(9999, 12, 31), date(2025, 12, 1), 1.5)]
    assert "api_key=K" in s.fred_url("release/dates", "K", release_id=10)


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
                                             s.row("fomc-20260101", "FOMC", "US", "old", 1_767_000_000_000)]),
               store.EVENTS)
    monkeypatch.setattr(s, "fomc", lambda http, known, log: [s.row("fomc-20260101", "FOMC", "US", "new",
                                                                   1_767_000_000_000)])
    monkeypatch.setattr(s, "ecb", lambda http, log: (_ for _ in ()).throw(OSError("down")))
    for name in ("boj", "tcmb"):
        monkeypatch.setattr(s, name, lambda http, known, log: [])
    monkeypatch.setattr(s, "fed_probs", lambda http: [])
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    cli.update(root, env_file=str(tmp_path / "none.env"), log=lambda *_: None)
    got = {r["id"]: r["title"] for r in store.load(root)}
    assert got == {"ecb-20260101": "old", "fomc-20260101": "new"}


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
