"""Official sources of the macro calendar: fetch with `Http`, parse with plain functions (tests run them on fixtures).

Every parser returns event rows (dicts with the columns of `store.COLUMNS`). Times are UTC epoch ms.

| kind | dates and time                                          | actual                                    |
|------|---------------------------------------------------------|-------------------------------------------|
| FOMC | federalreserve.gov calendar (2021+) and 2020 history;   | target range from the statement (upper);  |
|      | the statement's own "For release at" time               | press conference 30 min later             |
| ECB  | ecb.europa.eu decision archive and meeting calendar;    | deposit facility rate (ECB Data Portal)   |
|      | 13:45 CET until 2022-07-20, 14:15 CET since             | press conference 14:30, then 14:45 CET    |
| BOJ  | boj.or.jp statements (meeting end time) and schedule    | call-rate target from the statement       |
| TCMB | tcmb.gov.tr yearly PPK page, 14:00 Istanbul             | one-week repo rate from the press release |
| US   | GDP, PCE, core PCE: bea.gov's list of news releases     | the figure in each release's own text     |
|      | and its schedule (release_dates.json)                   |                                           |
|      | CPI, core CPI, CPI y/y, payrolls, unemployment: the     | first release: the BLS API while a period |
|      | days in `BLS_DAYS`, 08:30 ET                            | is the newest, before that `philly`       |

Terms of the US sources, read on their own sites on 2026-12-25 (FRED, used until then, forbids storing its data,
building software on it and machine learning: nothing here may ask it again):
- bea.gov (help/faq/147): "may be used or reproduced without specific permission"; name the Bureau of Economic Analysis.
- BLS public API (bls.gov/developers/termsOfService.htm, as search engines quote it: bls.gov answers programs with 403,
  so its schedule and its old releases are not read either): 25 questions a day without a key; name the BLS and the day
  the data were read, and say that "BLS.gov cannot vouch for the data or analyses derived from these data after the
  data have been retrieved from BLS.gov".
- Federal Reserve Bank of Philadelphia, Real-Time Data Set for Macroeconomists (about-us/privacy-notice):
  "informational, educational, and research purposes only".
- `BLS_DAYS`: the White House's yearly Schedule of Release Dates for Principal Federal Economic Indicators.

Market-priced Fed expectation: the Atlanta Fed Market Probability Tracker (SOFR futures options, CME data used with
CME's permission): "Probability of a Rate Hike or Cut by" each of the next four quarterly SOFR periods, i.e. of a
25 bp cut or hike from the current target range by then. Personal research use only; never republish its numbers.
"""
import io
import json
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import date, datetime, timedelta, timezone
from html import unescape
from urllib.parse import urljoin, urlsplit

from pradolab.news.adapters import _MONTHS, _full_month, _us_eastern_offset, ssl_context, tr_date_ms

UA = "macro-calendar/0.1"  # generic: no name of a person or of this project
HOUR = 3_600_000


class Http:
    """Blocking GET with a generic User-Agent, a minimum gap per host, retries on 5xx/timeouts and a size cap."""

    def __init__(self, gap_s=1.0, timeout=30, max_mb=30, log=print):
        self.gap_s, self.timeout, self.max_bytes, self.log = gap_s, timeout, max_mb << 20, log
        self.last: dict[str, float] = {}
        self.ctx = ssl_context()  # system store + certifi: the ECB chains to a root Windows lacks

    def get(self, url: str, data: bytes | None = None) -> bytes:
        """The answer to a GET, or to a POST of the JSON `data`."""
        host = urlsplit(url).hostname
        for attempt in range(3):
            wait = self.last.get(host, 0) + self.gap_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.last[host] = time.monotonic()
            try:
                req = urllib.request.Request(url, data, {
                    "User-Agent": UA, "Accept-Encoding": "identity",
                    **({"Content-Type": "application/json"} if data else {})})
                with urllib.request.urlopen(req, timeout=self.timeout, context=self.ctx) as r:
                    body = r.read(self.max_bytes + 1)
                if len(body) > self.max_bytes:
                    raise ValueError(f"response over {self.max_bytes >> 20} MB: {host}")
                return body
            except urllib.error.HTTPError as e:
                if e.code < 500 or attempt == 2:
                    raise
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise
            time.sleep(5 * (attempt + 1))


# ---- time zones (no tzdata on this Windows Python) -----------------------------------------------------------------

def _utc_ms(y, mo, d, hh, mm, offset_h) -> int:
    return int((datetime(y, mo, d, hh, mm, tzinfo=timezone.utc) - timedelta(hours=offset_h)).timestamp() * 1000)


def et_ms(y, mo, d, hh=8, mm=30) -> int:
    """US Eastern local time -> UTC ms."""
    return _utc_ms(y, mo, d, hh, mm, -_us_eastern_offset(datetime(y, mo, d, hh, mm)))


def _last_sunday(y, mo) -> date:
    d = date(y, mo + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() + 1) % 7)


def cet_ms(y, mo, d, hh, mm) -> int:
    """Central European local time -> UTC ms (summer time from the last Sunday of March to the last of October)."""
    summer = _last_sunday(y, 3) <= date(y, mo, d) < _last_sunday(y, 10)
    return _utc_ms(y, mo, d, hh, mm, 2 if summer else 1)


def ist_text(ms: int) -> str:
    """Istanbul local time (UTC+3 all year since September 2016)."""
    return datetime.fromtimestamp(ms / 1000, timezone(timedelta(hours=3))).strftime("%Y-%m-%d %H:%M")


def _et_day(ms: int) -> date:
    """The date in New York."""
    utc = datetime.fromtimestamp(ms / 1000, timezone.utc).replace(tzinfo=None)
    return (utc + timedelta(hours=_us_eastern_offset(utc - timedelta(hours=5)))).date()


def utc_text(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


def _text(html: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", html))).replace("‑", "-").strip()


def _num(x: str) -> float:
    """'3-3/4' -> 3.75, '1' -> 1, '0' -> 0 (Fed statements write fractions)."""
    x = x.strip().replace("‑", "-")
    whole, _, frac = x.partition("-")
    if "/" in whole:  # '1/4' alone
        whole, frac = "0", whole
    v = float(whole)
    if frac:
        a, b = frac.split("/")
        v += int(a) / int(b)
    return v


def row(id, kind, country, title, ts, exact=True, press_ts=None, previous=None, expected=None, actual=None,
        revised=None, unit="", expected_src="", url="", source="") -> dict:
    return {"id": id, "kind": kind, "country": country, "title": title, "ts": int(ts), "exact": bool(exact),
            "press_ts": press_ts, "previous": previous, "expected": expected, "actual": actual, "revised": revised,
            "unit": unit, "expected_src": expected_src, "url": url, "source": source}


# ---- FOMC ------------------------------------------------------------------------------------------------------------

FED = "https://www.federalreserve.gov"
FOMC_CAL = FED + "/monetarypolicy/fomccalendars.htm"
FOMC_HIST = FED + "/monetarypolicy/fomchistorical{year}.htm"
_STMT = re.compile(r'href="([^"]*pressreleases/monetary(\d{8})a\.htm)"')


def parse_fomc_calendar(html: str) -> list[dict]:
    """fomccalendars.htm -> one meeting per row: {day (last day of the meeting), sep, statement url or ''}.
    Rows marked notation vote or cancelled are skipped; unscheduled meetings are kept."""
    out = []
    panels = re.split(r"<h4[^>]*>(?:<a[^>]*>)?\s*(\d{4}) FOMC Meetings", html)
    for year, body in zip(panels[1::2], panels[2::2]):
        for r in re.split(r'class="[^"]*\bfomc-meeting"', body)[1:]:
            mon = re.search(r'fomc-meeting__month[^>]*>(.*?)</div>', r, re.S)
            day = re.search(r'fomc-meeting__date[^>]*>(.*?)</div>', r, re.S)
            if not mon or not day:
                continue
            dtext = _text(day.group(1))
            if re.search(r"notation|cancel", dtext, re.I):
                continue
            months = [_MONTHS.get(_full_month(x)) for x in re.split(r"[/-]", _text(mon.group(1))) if x.strip()]
            days = [int(x) for x in re.findall(r"\d+", dtext)]
            if not days or not months or months[-1] is None:
                continue
            m = _STMT.search(r)
            out.append({"day": date(int(year), months[-1], days[-1]), "sep": "*" in dtext,
                        "statement": urljoin(FED, m.group(1)) if m else ""})
    return out


def parse_fomc_history(html: str) -> list[dict]:
    """fomchistorical<year>.htm (2020 and before): panels titled 'January 28-29 Meeting - 2020' or
    'March 15 (unscheduled) Meeting - 2020'; notation votes and cancelled meetings are skipped."""
    out = []
    parts = re.split(r"<h5[^>]*>([^<]*)</h5>", html)
    for head, body in zip(parts[1::2], parts[2::2]):
        m = re.match(r"\s*(\w+) ([\d-]+)(?: \((unscheduled)\))? Meeting - (\d{4})", unescape(head))
        if not m:
            continue
        mon, year = _MONTHS.get(_full_month(m.group(1))), int(m.group(4))
        last = int(m.group(2).split("-")[-1])
        if not mon:
            continue
        s = _STMT.search(body)
        out.append({"day": date(year, mon, last), "sep": False, "statement": urljoin(FED, s.group(1)) if s else ""})
    return out


_RANGE = re.compile(r"target range for the federal funds rate (?:by [^,]*?,? )?(?:at|to) ([\d\-/]+) to ([\d\-/]+) "
                    r"percent")


def parse_fomc_statement(html: str, day: date) -> tuple[int | None, float | None, float | None]:
    """A statement page -> (release time UTC ms, lower, upper). The time is the page's 'For release at 2:00 p.m.'
    on the statement's date (unscheduled meetings: 10:00 a.m., 5:00 p.m.); None when the page has none."""
    t = _text(html)
    ts = None
    m = re.search(r"For release at (\d{1,2}):(\d{2}) ([ap])\.m\.", t)
    if m:
        hh = int(m.group(1)) % 12 + (12 if m.group(3) == "p" else 0)
        ts = et_ms(day.year, day.month, day.day, hh, int(m.group(2)))
    r = _RANGE.search(t)
    return ts, (_num(r.group(1)) if r else None), (_num(r.group(2)) if r else None)


def fomc(http: Http, known: dict, years=range(2020, 2021), log=print) -> list[dict]:
    meetings = parse_fomc_calendar(http.get(FOMC_CAL).decode("utf-8", "replace"))
    for y in years:
        meetings += parse_fomc_history(http.get(FOMC_HIST.format(year=y)).decode("utf-8", "replace"))
    meetings.sort(key=lambda m: m["day"])
    out, prev = [], None
    for m in meetings:
        d = m["day"]
        id = f"fomc-{d:%Y%m%d}"
        old = known.get(id)
        if old is not None and old.get("actual") is not None:  # a past decision never changes: no refetch
            out.append(old)
            prev = old["actual"]
            continue
        ts, lo, hi = et_ms(d.year, d.month, d.day, 14, 0), None, None
        if m["statement"]:
            s_day = datetime.strptime(re.search(r"monetary(\d{8})a", m["statement"]).group(1), "%Y%m%d").date()
            t, lo, hi = parse_fomc_statement(http.get(m["statement"]).decode("utf-8", "replace"), s_day)
            ts = t or ts
            log(f"fomc {d}: {lo}-{hi}%")
        title = "FOMC rate decision" + (" + projections" if m["sep"] else "")
        if hi is not None:
            title += f": {lo:g}-{hi:g}%"
        out.append(row(id, "FOMC", "US", title, ts, press_ts=ts + 30 * 60_000, previous=prev, actual=hi, unit="%",
                       url=m["statement"] or FOMC_CAL, source="federalreserve.gov"))
        if hi is not None:
            prev = hi
    return out


# ---- ECB -------------------------------------------------------------------------------------------------------------

ECB = "https://www.ecb.europa.eu"
ECB_ARCHIVE = ECB + "/press/govcdec/mopo/{year}/html/index_include.en.html"
ECB_CAL = ECB + "/press/calendars/mgcgc/html/index.en.html"
ECB_DFR = ("https://data-api.ecb.europa.eu/service/data/FM/B.U2.EUR.4F.KR.DFR.LEV"
           "?format=csvdata&startPeriod=2014-01-01")
ECB_NEW_TIMES = date(2022, 7, 21)  # decisions 13:45 -> 14:15 CET, press conference 14:30 -> 14:45 CET


def parse_ecb_archive(html: str) -> list[tuple[date, str]]:
    """A year of the ECB's monetary policy decision archive -> [(day, press release url)]."""
    out = re.findall(r'<dt isoDate="(\d{4}-\d{2}-\d{2})">.{0,200}?<a href="(/press/pr/date/\d{4}/html/'
                     r'ecb\.mp\d{6}[^"]*)"\s*>\s*Monetary policy decisions', html, re.S)
    return [(date.fromisoformat(d), ECB + u) for d, u in out]


def parse_ecb_calendar(html: str) -> list[date]:
    """The Governing Council calendar -> days of monetary policy decisions (Day 2, followed by press conference)."""
    t = _text(html)
    return [datetime.strptime(d, "%d/%m/%Y").date() for d in
            re.findall(r"(\d{2}/\d{2}/\d{4}) Governing Council of the ECB: monetary policy meeting[^/]*?"
                       r"followed by press conference", t)]


def parse_ecb_dfr(csv: str) -> list[tuple[date, float]]:
    """ECB Data Portal CSV of the deposit facility rate (one row per change, the day it takes effect)."""
    lines = csv.strip().splitlines()
    head = lines[0].split(",")
    i, v = head.index("TIME_PERIOD"), head.index("OBS_VALUE")
    return sorted((date.fromisoformat(r.split(",")[i]), float(r.split(",")[v])) for r in lines[1:])


def _rate_at(changes: list[tuple[date, float]], d: date) -> float | None:
    r = None
    for day, v in changes:
        if day > d:
            break
        r = v
    return r


def ecb(http: Http, years=range(2020, 2100), log=print) -> list[dict]:
    this_year = datetime.now(timezone.utc).year
    days: dict[date, str] = {}
    for y in years:
        if y > this_year:
            break
        days.update(dict(parse_ecb_archive(http.get(ECB_ARCHIVE.format(year=y)).decode("utf-8", "replace"))))
    for d in parse_ecb_calendar(http.get(ECB_CAL).decode("utf-8", "replace")):
        days.setdefault(d, ECB_CAL)
    dfr = parse_ecb_dfr(http.get(ECB_DFR).decode("utf-8", "replace"))
    today = datetime.now(timezone.utc).date()
    out = []
    for d, url in sorted(days.items()):
        new = d >= ECB_NEW_TIMES
        ts = cet_ms(d.year, d.month, d.day, 14 if new else 13, 15 if new else 45)
        # a decision takes effect the next Wednesday; the data portal lists a change as soon as it is decided
        nxt = [v for day, v in dfr if d < day <= d + timedelta(days=8)]
        actual = nxt[-1] if nxt else (_rate_at(dfr, d) if today >= d + timedelta(days=8) else None)
        title = "ECB rate decision" + (f": deposit rate {actual:g}%" if actual is not None else "")
        out.append(row(f"ecb-{d:%Y%m%d}", "ECB", "EA", title, ts, press_ts=ts + (30 if new else 45) * 60_000,
                       previous=_rate_at(dfr, d), actual=actual, unit="%", url=url, source="ecb.europa.eu"))
    return out


# ---- Bank of Japan -------------------------------------------------------------------------------------------------

BOJ = "https://www.boj.or.jp"
BOJ_STATEMENTS = BOJ + "/en/mopo/mpmdeci/state_{year}/index.htm"
BOJ_SCHEDULE = BOJ + "/en/mopo/mpmsche_minu/index.htm"
_MON3 = {m[:3]: i for m, i in _MONTHS.items()}


def parse_boj_statements(html: str) -> list[tuple[date, str]]:
    """A year's list of monetary policy statements -> [(day, url)] (k<yymmdd>a.htm, one per meeting)."""
    return sorted({(datetime.strptime(d, "%y%m%d").date(), urljoin(BOJ, u)) for u, d in
                   re.findall(r'href="(/en/mopo/mpmdeci/state_\d{4}/k(\d{6})a\.htm)"', html)})


def parse_boj_statement(html: str, day: date) -> tuple[int | None, float | None]:
    """A statement -> (meeting end on the decision day, UTC ms; the statement follows within minutes, so not exact)
    and the policy rate: 'call rate to remain at around 0.5 percent' (a range '0 to 0.1' gives its top), or
    'negative interest rate of minus 0.1 percent' before March 2024."""
    t = _text(html)
    ts = None
    hours = re.findall(r"(\w+), (\w+)\.? (\d{1,2}): (\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})", t)
    for _, mon, dd, *_, eh, em in hours:
        if _MON3.get(mon[:3].lower()) == day.month and int(dd) == day.day:
            ts = _utc_ms(day.year, day.month, day.day, int(eh), int(em), 9)
    m = re.search(r"call rate to (?:remain|be) at around ([\d.]+)(?: to ([\d.]+))? percent", t)
    if m:
        return ts, float(m.group(2) or m.group(1))
    m = re.search(r"negative interest rate of minus ([\d.]+) percent", t)
    return ts, (-float(m.group(1)) if m else None)


def parse_boj_schedule(html: str) -> list[date]:
    """The meeting schedule page: 'Table : 2027 ... Jan. 21 (Thurs.), 22 (Fri.)' -> the second day of each meeting."""
    out = []
    for year, body in re.findall(r"Table\s*:\s*(\d{4})(.*?)</table>", html, re.S):
        for row_ in re.findall(r"<tr>(.*?)</tr>", body, re.S):
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row_, re.S)
            if not cells:
                continue
            m = re.match(r"(\w+)\.? (\d{1,2}) \(\w+\.?\)(?:, (?:(\w+)\.? )?(\d{1,2}) \(\w+\.?\))?", _text(cells[0]))
            if not m or m.group(1)[:3].lower() not in _MON3:
                continue
            mon = _MON3[(m.group(3) or m.group(1))[:3].lower()]
            out.append(date(int(year), mon, int(m.group(4) or m.group(2))))
    return out


def boj(http: Http, known: dict, years=range(2020, 2100), log=print) -> list[dict]:
    this_year = datetime.now(timezone.utc).year
    days: dict[date, str] = {}
    for y in years:
        if y > this_year:
            break
        try:
            days.update(dict(parse_boj_statements(http.get(BOJ_STATEMENTS.format(year=y)).decode("utf-8",
                                                                                                    "replace"))))
        except urllib.error.HTTPError as e:  # the new year's page appears with its first meeting
            if e.code != 404:
                raise
    today = datetime.now(timezone.utc).date()
    for d in parse_boj_schedule(http.get(BOJ_SCHEDULE).decode("utf-8", "replace")):
        if d >= today:
            days.setdefault(d, BOJ_SCHEDULE)
    out, prev = [], None
    for d, url in sorted(days.items()):
        id = f"boj-{d:%Y%m%d}"
        old = known.get(id)
        if old is not None and old.get("actual") is not None:
            out.append(old)
            prev = old["actual"]
            continue
        ts, rate = _utc_ms(d.year, d.month, d.day, 12, 0, 9), None  # typical: around noon Tokyo time
        if url != BOJ_SCHEDULE:
            t, rate = parse_boj_statement(http.get(url).decode("utf-8", "replace"), d)
            ts = t or ts
            log(f"boj {d}: {rate}%")
        title = "BoJ rate decision" + (f": {rate:g}%" if rate is not None else "")
        # the governor's press conference is usually at 15:30 Tokyo
        out.append(row(id, "BOJ", "JP", title, ts, exact=False, press_ts=_utc_ms(d.year, d.month, d.day, 15, 30, 9),
                       previous=prev, actual=rate, unit="%", url=url, source="boj.or.jp"))
        if rate is not None:
            prev = rate
    return out


# ---- TCMB ------------------------------------------------------------------------------------------------------------

TCMB = "https://www.tcmb.gov.tr"
TCMB_PPK = TCMB + "/wps/wcm/connect/TR/TCMB+TR/Main+Menu/Temel+Faaliyetler/Para+Politikasi/PPK/{year}"


def parse_tcmb_ppk(html: str) -> list[tuple[date, str]]:
    """TCMB's yearly PPK page: the decision column (first) of the table -> [(day, press release url or '')]."""
    i = html.find("Toplantı Kararı")
    if i < 0:
        return []
    out = []
    for cell in re.findall(r"<tr>\s*<td[^>]*>(.*?)</td>", html[i:html.find("</table>", i)], re.S):
        ms = tr_date_ms(_text(cell))
        if ms is None:
            continue
        a = re.search(r'href="([^"]+)"', cell)
        out.append((datetime.fromtimestamp(ms / 1000, timezone(timedelta(hours=3))).date(),
                    urljoin(TCMB, a.group(1)) if a else ""))
    return out


def parse_tcmb_decision(html: str) -> tuple[float | None, float | None]:
    """A PPK decision press release -> (previous, new) one-week repo rate: 'yüzde 17'den yüzde 19'a yükseltilmesine'
    or 'yüzde 17 düzeyinde sabit tutulmasına'."""
    m = re.search(r"bir hafta vadeli repo ihale faiz oranının yüzde ([\d,]+)(?:[’'][a-zğüşıöç]+ yüzde ([\d,]+))?",
                  _text(html))
    if not m:
        return None, None
    a = float(m.group(1).replace(",", "."))
    return (a, float(m.group(2).replace(",", "."))) if m.group(2) else (a, a)


def tcmb(http: Http, known: dict, years=range(2020, 2100), log=print) -> list[dict]:
    this_year = datetime.now(timezone(timedelta(hours=3))).year
    days: list[tuple[date, str]] = []
    for y in years:
        if y > this_year + 1:
            break
        try:
            days += parse_tcmb_ppk(http.get(TCMB_PPK.format(year=y)).decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:  # next year's page may not exist yet
            if e.code != 404 or y <= this_year:
                raise
    out, last = [], None
    for d, url in sorted(set(days)):
        id = f"tcmb-{d:%Y%m%d}"
        old = known.get(id)
        prev, rate = (old.get("previous"), old.get("actual")) if old else (None, None)
        if rate is None and url:
            prev, rate = parse_tcmb_decision(http.get(url).decode("utf-8", "replace"))
            log(f"tcmb {d}: {prev} -> {rate}%")
        prev = last if prev is None else prev  # upcoming meetings: the rate in force
        last = rate if rate is not None else last
        title = "TCMB PPK rate decision" + (f": {rate:g}%" if rate is not None else "")
        out.append(row(id, "TCMB", "TR", title, _utc_ms(d.year, d.month, d.day, 14, 0, 3), previous=prev,
                       actual=rate, unit="%", url=url or TCMB_PPK.format(year=d.year), source="tcmb.gov.tr"))
    return out


# ---- US data -------------------------------------------------------------------------------------------------------

# metric: (kind, series of the BLS API, how, lag, unit, title); BEA's figures are read from the release's text
METRICS = {
    "cpi_mm": ("CPI", "CUSR0000SA0", "pct", 1, "% m/m", "CPI m/m"),
    "core_cpi_mm": ("CPI", "CUSR0000SA0L1E", "pct", 1, "% m/m", "Core CPI m/m"),
    "cpi_yy": ("CPI", "CUUR0000SA0", "pct", 12, "% y/y", "CPI y/y"),
    "payrolls": ("NFP", "CES0000000001", "diff", 1, "k", "Nonfarm payrolls"),
    "unemployment": ("NFP", "LNS14000000", "level", 0, "%", "Unemployment rate"),
    "pce_mm": ("PCE", "", "", 0, "% m/m", "PCE price index m/m"),
    "core_pce_mm": ("PCE", "", "", 0, "% m/m", "Core PCE m/m"),
    "gdp": ("GDP", "", "", 0, "% q/q ann.", "Real GDP"),
}
US_START = date(2020, 1, 1)


def _of(kind: str) -> list[str]:
    return [m for m, spec in METRICS.items() if spec[0] == kind]


def _us_id(metric: str, day: date) -> str:
    return f"us-{metric}-{day:%Y%m%d}"


def _us_row(metric: str, day: date, ts: int, period: str, **values) -> dict:
    """`period` ("Nov 2026", "Q3 2026") is in the title only once the release is out."""
    kind, *_, unit, title = METRICS[metric]
    return row(_us_id(metric, day), kind, "US", title + (f" ({period})" if period else ""), ts, unit=unit, **values)


# BEA: GDP and PCE

BEA = "https://www.bea.gov"
BEA_CURRENT = BEA + "/news/current-releases"  # the newest release of each kind; the archive has it only once it is old
BEA_ARCHIVE = BEA + "/news/archive?field_related_product_target_id={product}&created_1=All&title={title}&page={page}"
BEA_DATES = "https://apps.bea.gov/API/signup/release_dates.json"  # last year's, this year's and the coming ones
# kind: (its name in BEA_DATES, the archive's filter)
BEA_KINDS = {"GDP": ("Gross Domestic Product", {"product": 451, "title": ""}),
             "PCE": ("Personal Income and Outlays", {"product": "All", "title": "personal%20income%20and%20outlays"})}
_QUARTER = re.compile(r"\b(first|second|third|fourth|1st|2nd|3rd|4th) quarter (?:and year )?(\d{4})", re.I)
_MOVE = r"(increased|rose|decreased|declined|fell)(?: by)? (\d+\.\d+) percent"
_NONE = r"((?:increased|decreased)(?: by)? less than 0\.1 percent|unchanged|no change)"


def parse_bea_list(html: str) -> list[tuple[int, str, str]]:
    """A page of the news release archive, or of the current releases -> [(release time UTC ms, url, title)]."""
    out = []
    item = r'<a href="(/news/\d{4}/[^"]+)"[^>]*>([^<]*)</a>\s*</td>.*?<time datetime="([^"]+)"'
    for url, title, t in re.findall(item, html, re.S):
        ms = int(datetime.fromisoformat(t).timestamp() * 1000)
        out.append((ms - ms % (HOUR // 2), BEA + url, _text(title)))  # one page is stamped 08:31
    return out


def bea_period(kind: str, title: str) -> str | None:
    """The period a release of `kind` is about; None for the title of anything else (GDP by county, data updates)."""
    if kind == "PCE":
        m = re.match(r"Personal Income and Outlays[,:] (?:\w+ and )?(\w+) (\d{4})", title)
        return f"{m[1][:3]} {m[2]}" if m and m[1].lower() in _MONTHS else None
    m = _QUARTER.search(title)
    if not (m and re.match(r"(GDP|Gross Domestic Product)\b", title) and re.search(r"estimate\)", title, re.I)):
        return None
    word = m[1].lower()
    return f"Q{word[0] if word[0].isdigit() else ('first', 'second', 'third', 'fourth').index(word) + 1} {m[2]}"


def _signed(word: str, number: str) -> float:
    return float(number) * (1 if word in ("increased", "rose") else -1)


def bea_income(body: bytes) -> dict:
    """The page of a Personal Income and Outlays release -> {"pce_mm", "core_pce_mm"}, what it says of them."""
    t = _text(body.decode("utf-8", "replace"))
    out = {}
    for series, start in (("pce_mm", r"(?:From the preceding month, the|\. The) PCE price index"),
                          ("core_pce_mm", r"(?:Excluding food and energy, the PCE price index"
                                          r"|PCE price index excluding food and energy)")):
        s = re.search(start + r"([^.]{0,60}?)(?:" + _MOVE + "|" + _NONE + ")", t)
        if s:
            out[series] = 0.0 if s[4] else _signed(s[2], s[3])
    return out


def bea_growth(body: bytes) -> dict:
    """The page of a GDP release -> {"gdp"}: real growth, % at an annual rate."""
    m = re.search(r"Real gross domestic product \(GDP ?\) (increased|decreased) at an annual rate of (\d+\.\d+) "
                  "percent", _text(body.decode("utf-8", "replace")))
    return {"gdp": _signed(m[1], m[2])} if m else {}


def bea(http: Http, known: dict, start=US_START, log=print) -> list[dict]:
    dates = json.loads(http.get(BEA_DATES))
    current = parse_bea_list(http.get(BEA_CURRENT).decode("utf-8", "replace"))
    first_ms, out = et_ms(start.year, start.month, start.day, 0, 0), []
    for kind, (name, query) in BEA_KINDS.items():
        def old(ts):
            rows = [known.get(_us_id(m, _et_day(ts)), {}) for m in _of(kind)]
            return rows if all(r.get("actual") is not None for r in rows) else None

        # what is stored, with the period in its title; then the lists, back to a page that brings nothing new
        found = {r["ts"]: (r["url"], r["title"].split("(")[1][:-1]) for r in known.values()
                 if r["id"].startswith(f"us-{_of(kind)[0]}-") and "(" in r["title"]}
        stored, listed, page = set(found), current, 0
        while listed:
            mine = {ts: (url, p) for ts, url, title in listed if (p := bea_period(kind, title)) and ts >= first_ms}
            found |= mine
            if page and (min(ts for ts, *_ in listed) < first_ms or mine and stored >= mine.keys()):
                break
            listed = parse_bea_list(http.get(BEA_ARCHIVE.format(page=page, **query)).decode("utf-8", "replace"))
            page += 1
        if not found:
            raise ValueError(f"no {kind} release in the lists of bea.gov")
        last = {}
        for ts, (url, period) in sorted(found.items()):
            if rows := old(ts):
                got = {m: r["actual"] for m, r in zip(_of(kind), rows)}
            else:
                got = (bea_growth if kind == "GDP" else bea_income)(http.get(url))
                log(f"bea {kind} {period}: {got}")
            for m in _of(kind):
                out.append(_us_row(m, _et_day(ts), ts, period, previous=last.get(m), actual=got.get(m), url=url,
                                   source="bea.gov"))
            last |= got
        for t in sorted(set(dates[name]["release_dates"])):
            ts = int(datetime.fromisoformat(t).timestamp() * 1000)
            if ts > max(found):
                out += [_us_row(m, _et_day(ts), ts, "", previous=last.get(m), url=BEA + "/news/schedule",
                                source="bea.gov") for m in _of(kind)]
    return out


# BLS: CPI and the employment report

BLS_API = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
# The day of the month of each release, January to December, all at 08:30 New York; "-": none came out. As scheduled by
# the White House, and as it happened where the government's shutdowns moved it (from October 2025 to February 2026: CPI
# by the Cleveland Fed's nowcast file, payrolls by the BLS's notice).
# shortcut: typed in by hand, the next schedule comes out in the autumn; a release that moves has to be moved here too.
BLS_DAYS = {
    "CPI": {2020: "14 13 11 10 12 10 14 12 11 13 12 10", 2021: "13 10 10 13 12 10 13 11 14 13 10 10",
            2022: "12 10 10 12 11 10 13 10 13 13 10 13", 2023: "12 14 14 12 10 13 12 10 13 12 14 12",
            2024: "11 13 12 10 15 12 11 14 11 10 13 11", 2025: "15 12 12 10 13 11 15 12 11 24 -  18",
            2026: "13 13 11 10 12 10 14 12 11 14 10 10", 2027: "13 11 10 13 12 10 14 11 14 14 10 10"},
    "NFP": {2020: "10 7  6  3  8  5  2  7  4  2  6  4", 2021: "8  5  5  2  7  4  2  6  3  8  5  3",
            2022: "7  4  4  1  6  3  8  5  2  7  4  2", 2023: "6  3  10 7  5  2  7  4  1  6  3  8",
            2024: "5  2  8  5  3  7  5  2  6  4  1  6", 2025: "10 7  7  4  2  6  3  1  5  -  20 16",
            2026: "9  11 6  3  8  5  2  7  4  2  6  4", 2027: "8  5  5  2  7  4  2  6  3  8  5  3"}}
BLS_PERIOD = {date(2025, 11, 20): date(2025, 9, 1)}  # every other release is about the month before it
PHILLY = ("https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/"
          "{}.xlsx")


def bls_days(kind: str) -> list[tuple[date, date]]:
    """[(release day, first of the month it is about)]"""
    out = []
    for year, days in BLS_DAYS[kind].items():
        for month, d in enumerate(days.split(), 1):
            if d != "-":
                day = date(year, month, int(d))
                out.append((day, BLS_PERIOD.get(day) or _months_back(day, 1)))
    return out


def _months_back(d: date, n: int) -> date:
    m = d.year * 12 + d.month - 1 - n
    return date(m // 12, m % 12 + 1, 1)


def parse_bls(body: bytes) -> dict[str, dict[date, float]]:
    """An answer of the BLS API -> {series: {month: value today}}; "-" is a month that was never collected."""
    d = json.loads(body)
    if d["status"] != "REQUEST_SUCCEEDED":
        raise ValueError(f"BLS API: {d['status']} {d.get('message')}")
    return {s["seriesID"]: {date(int(x["year"]), int(x["period"][1:]), 1): float(x["value"]) for x in s["data"]
                            if x["value"] != "-"} for s in d["Results"]["series"]}


def _metric(level: dict, d: date, how: str, lag: int) -> float | None:
    v, p = level.get(d), level.get(_months_back(d, lag))
    if v is None or p is None:
        return None
    return {"level": v, "diff": round(v - p, 1), "pct": round((v / p - 1) * 100, 1)}[how]  # 1 decimal, as published


def parse_xlsx(body: bytes) -> list[dict[str, str]]:
    """The last sheet of a workbook -> one {column letters: text} per row."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        shared = ["".join(t.text or "" for t in s.iter(ns + "t"))
                  for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheet = max(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d\.xml", n))
        rows = ET.fromstring(z.read(sheet)).iter(ns + "row")
    return [{re.match("[A-Z]+", c.get("r"))[0]: shared[int(v)] if c.get("t") == "s" else v
             for c in r.iter(ns + "c") if (v := c.findtext(ns + "v")) is not None} for r in rows]


def _monthly(rows: list[dict], column) -> dict[date, float]:
    """{month: number} from the rows that start with "2026:11"; `column(month)`: the letters of the one to read."""
    out = {}
    for r in rows:
        if m := re.fullmatch(r"(\d{4}):(\d\d)", r.get("A", "")):
            d = date(int(m[1]), int(m[2]), 1)
            if re.fullmatch(r"-?[\d.]+", v := r.get(column(d), "")):
                out[d] = float(v)
    return out


def philly_first(body: bytes, annual: bool) -> dict[date, float]:
    """A "first, second and third release" workbook -> {month: first release}. The price files hold growth at an annual
    rate: `annual` turns it back into the month's, with the one decimal that is published."""
    first = _monthly(parse_xlsx(body), lambda d: "B")
    return {d: round(((1 + v / 100) ** (1 / 12) - 1) * 100, 1) for d, v in first.items()} if annual else first


def philly_unemployment(body: bytes) -> dict[date, float]:
    """The unemployment rate as first published, from the workbook of its history as it stood in the middle of each
    February, May, August and November. A rate is revised only each January, so the first of these that knows a month
    has its first value, except for November: January comes before February."""
    rows = parse_xlsx(body)
    column = {name: c for c, name in rows[0].items()}

    def vintage(d):
        q = (d.month + 1) // 3 + 1  # December: 5, the next year's first
        return None if d.month == 11 else column.get(f"RUC{(d.year + (q == 5)) % 100:02d}Q{1 if q == 5 else q}")

    return _monthly(rows[1:], vintage)


def bls(http: Http, known: dict, start=US_START, now_ms=None, log=print) -> list[dict]:
    now = now_ms or int(time.time() * 1000)
    year = _et_day(now).year
    metrics = [m for k in BLS_DAYS for m in _of(k)]
    level = parse_bls(http.get(BLS_API, json.dumps({  # at most ten years at a time
        "seriesid": [METRICS[m][1] for m in metrics], "startyear": str(year - 9), "endyear": str(year)}).encode()))
    first = {"cpi_mm": philly_first(http.get(PHILLY.format("pcpi_first_second_third")), True),
             "core_cpi_mm": philly_first(http.get(PHILLY.format("pcpix_first_second_third")), True),
             "payrolls": philly_first(http.get(PHILLY.format("employ_level_first_second_third")), False),
             "unemployment": philly_unemployment(http.get(PHILLY.format("rucQvMd")))}
    out = []
    for metric in metrics:
        kind, series, how, lag, *_ = METRICS[metric]
        lv, last = level[series], None
        newest = max(lv)
        for day, month in bls_days(kind):
            ts = et_ms(day.year, day.month, day.day)
            if day < start:
                continue
            released = ts <= now and month <= newest
            if not released and ts < now - 3 * 24 * HOUR:
                log(f"bls {kind} {day}: {month:%b %Y} is not out, left out (moved? then correct BLS_DAYS)")
                continue
            actual = None
            if released:  # what was stored first, then the first release on record, then what is new right now
                actual = known.get(_us_id(metric, day), {}).get("actual")
                if actual is None:
                    actual = first.get(metric, {}).get(month)
                if actual is None and (month == newest or metric == "cpi_yy"):  # this index is never revised
                    actual = _metric(lv, month, how, lag)
            out.append(_us_row(metric, day, ts, f"{month:%b %Y}" if released else "", previous=last, actual=actual,
                               revised=_metric(lv, month, how, lag) if released else None,
                               url=f"https://data.bls.gov/timeseries/{series}", source="BLS; Philadelphia Fed"))
            last = actual if released else last
    ahead = min(bls_days(k)[-1][0] for k in BLS_DAYS)
    if et_ms(ahead.year, ahead.month, ahead.day) < now + 60 * 24 * HOUR:
        log(f"bls: BLS_DAYS ends on {ahead}, add the White House's next schedule")
    return out


# ---- Fed: market-priced expectation (Atlanta Fed Market Probability Tracker) ---------------------------------------

MPT = "https://www.atlantafed.org/cenfis/market-probability-tracker"


def parse_mpt(html: str) -> list[dict]:
    """The tracker page embeds, per SOFR contract (contract1..4, the next four quarterly reference periods), the
    daily "Probability of 25bps rate cut / hike" (%) by that period, from the current target range.
    -> [{date, period_start, p_cut, p_hike, current_range (bp)}]."""
    cur = re.search(r'var RateMovesBasisPoints = \["([^"]+)"\]', html)
    out = []
    for n in range(1, 9):
        start = re.search(rf'var contract{n}_startDate = \["([\d-]+)"\]', html)
        cut = re.search(rf"var contract{n}_ProbsCut = (\[.*?\]\]);", html, re.S)
        hike = re.search(rf"var contract{n}_ProbsHike = (\[.*?\]\]);", html, re.S)
        if not (start and cut and hike):
            continue
        h = dict(json.loads(hike.group(1)))
        for d, p in json.loads(cut.group(1)):
            out.append({"date": d, "period_start": start.group(1), "p_cut": float(p),
                        "p_hike": float(h[d]) if d in h else None,
                        "current_range": cur.group(1) if cur else ""})
    return out


def fed_probs(http: Http) -> list[dict]:
    return parse_mpt(http.get(MPT).decode("utf-8", "replace"))
