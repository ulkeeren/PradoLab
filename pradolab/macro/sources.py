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
| US   | FRED/ALFRED (needs FRED_API_KEY): release dates, 08:30  | first release (what the market saw) and   |
|      | ET; CPI, core CPI, CPI y/y, payrolls, unemployment,     | today's revised value                     |
|      | PCE, core PCE, GDP                                      |                                           |

Market-priced Fed expectation: the Atlanta Fed Market Probability Tracker (SOFR futures options, CME data used with
CME's permission): "Probability of a Rate Hike or Cut by" each of the next four quarterly SOFR periods, i.e. of a
25 bp cut or hike from the current target range by then. Personal research use only; never republish its numbers.
"""
import json
import re
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from html import unescape
from urllib.parse import urlencode, urljoin, urlsplit

from pradolab.news.adapters import _MONTHS, _full_month, _us_eastern_offset, ssl_context, tr_date_ms

UA = "macro-calendar/0.1"  # generic: no name of a person or of this project
HOUR = 3_600_000


class Http:
    """Blocking GET with a generic User-Agent, a minimum gap per host, retries on 5xx/timeouts and a size cap."""

    def __init__(self, gap_s=1.0, timeout=30, max_mb=30, log=print):
        self.gap_s, self.timeout, self.max_bytes, self.log = gap_s, timeout, max_mb << 20, log
        self.last: dict[str, float] = {}
        self.ctx = ssl_context()  # system store + certifi: the ECB chains to a root Windows lacks

    def get(self, url: str) -> bytes:
        host = urlsplit(url).hostname
        for attempt in range(3):
            wait = self.last.get(host, 0) + self.gap_s - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.last[host] = time.monotonic()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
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


# ---- US data through FRED / ALFRED -----------------------------------------------------------------------------------

FRED_API = "https://api.stlouisfed.org/fred/"
# release id -> kind; every one is published at 08:30 US Eastern
RELEASES = {10: "CPI", 50: "NFP", 53: "GDP", 54: "PCE"}
# metric: (kind, series, how, lag, unit, title)
METRICS = {
    "cpi_mm": ("CPI", "CPIAUCSL", "pct", 1, "% m/m", "CPI m/m"),
    "core_cpi_mm": ("CPI", "CPILFESL", "pct", 1, "% m/m", "Core CPI m/m"),
    "cpi_yy": ("CPI", "CPIAUCNS", "pct", 12, "% y/y", "CPI y/y"),
    "payrolls": ("NFP", "PAYEMS", "diff", 1, "k", "Nonfarm payrolls"),
    "unemployment": ("NFP", "UNRATE", "level", 0, "%", "Unemployment rate"),
    "pce_mm": ("PCE", "PCEPI", "pct", 1, "% m/m", "PCE price index m/m"),
    "core_pce_mm": ("PCE", "PCEPILFE", "pct", 1, "% m/m", "Core PCE m/m"),
    "gdp": ("GDP", "A191RL1Q225SBEA", "level", 0, "% q/q ann.", "Real GDP"),
}
# A release date is an announcement only if this series got a new vintage that day. The release calendars also list
# days that move no market: CPI's seasonal-factor revision in February (only the adjusted series change), the payroll
# benchmark notice, BEA side tables. GDP is tested on the real level, because an unchanged growth estimate (2.1% then
# 2.1%) leaves the growth series without a new vintage.
EVENT_SERIES = {"CPI": "CPIAUCNS", "NFP": "PAYEMS", "PCE": "PCEPI", "GDP": "GDPC1"}


def fred_url(path: str, key: str, **params) -> str:
    return FRED_API + path + "?" + urlencode({**params, "api_key": key, "file_type": "json"})


def parse_release_dates(body: bytes) -> list[date]:
    return sorted({date.fromisoformat(x["date"]) for x in json.loads(body)["release_dates"]})


def parse_vintages(body: bytes) -> list[tuple[date, date, date, float]]:
    """ALFRED observations over all vintages -> [(realtime_start, realtime_end, observation date, value)]."""
    out = []
    for o in json.loads(body)["observations"]:
        if o["value"] in (".", ""):
            continue
        out.append((date.fromisoformat(o["realtime_start"]), date.fromisoformat(o["realtime_end"]),
                    date.fromisoformat(o["date"]), float(o["value"])))
    return out


def _period_back(d: date, n: int, quarterly: bool) -> date:
    m = d.year * 12 + d.month - 1 - n * (3 if quarterly else 1)
    return date(m // 12, m % 12 + 1, 1)


def _metric(vint: dict, d: date, how: str, lag: int, quarterly: bool) -> float | None:
    v = vint.get(d)
    if v is None:
        return None
    if how == "level":
        return round(v, 3)
    p = vint.get(_period_back(d, lag, quarterly))
    if p is None:
        return None
    return round(v - p, 1) if how == "diff" else round((v / p - 1) * 100, 1)  # 1 decimal, as published


def us_metric_rows(metric: str, releases: list[date], vintages: list[tuple], event_days: set | None = None,
                   today: date | None = None) -> list[dict]:
    """One row per release day: actual = the newest period as published that day (first release); previous = the
    same period's earlier estimate if it had one (GDP second and third estimates), else the period before as revised
    that day; revised = the same period today. event_days: the days the kind's EVENT_SERIES got a vintage (default:
    this series' own); past release days outside it are no announcement and are dropped."""
    kind, series, how, lag, unit, title = METRICS[metric]
    quarterly = metric == "gdp"
    snap = lambda day: {o: v for rs, re_, o, v in vintages if rs <= day <= re_}
    latest = snap(date(9999, 12, 31))
    days = {rs for rs, _, _, _ in vintages} if event_days is None else event_days
    settled = (today or date.today()) - timedelta(days=3)  # FRED posts a vintage the same day; allow a little slack
    out = []
    for i, r in enumerate(releases):
        if r not in days and r < settled:
            continue
        ts = et_ms(r.year, r.month, r.day, 8, 30)
        actual = previous = revised = None
        newest = None
        vr = snap(r)
        if vr and r in days:  # the release is out
            newest = max(vr)
            actual = _metric(vr, newest, how, lag, quarterly)
            before = snap(r - timedelta(days=1))
            previous = (_metric(before, newest, how, lag, quarterly) if newest in before
                        else _metric(vr, _period_back(newest, 1, quarterly), how, lag, quarterly))
            revised = _metric(latest, newest, how, lag, quarterly)
        t = title
        if newest is not None:
            t += f" ({newest:%b %Y})" if not quarterly else f" (Q{(newest.month - 1) // 3 + 1} {newest.year})"
        out.append(row(f"us-{metric}-{r:%Y%m%d}", kind, "US", t, ts, previous=previous, actual=actual,
                       revised=revised, unit=unit, url=f"https://fred.stlouisfed.org/series/{series}",
                       source="FRED/ALFRED"))
    return out


def us_data(http: Http, key: str, start=date(2020, 1, 1), log=print) -> list[dict]:
    dates = {}
    for rid, kind in RELEASES.items():
        body = http.get(fred_url("release/dates", key, release_id=rid, realtime_start=start.isoformat(),
                                 realtime_end="9999-12-31", include_release_dates_with_no_data="true",
                                 sort_order="asc", limit=10000))
        dates[kind] = [d for d in parse_release_dates(body) if d >= start]
    events = {}
    for kind, series in EVENT_SERIES.items():
        body = http.get(fred_url("series/vintagedates", key, series_id=series,
                                 realtime_start=(start - timedelta(days=60)).isoformat(), limit=10000))
        events[kind] = {date.fromisoformat(d) for d in json.loads(body)["vintage_dates"]}
    out = []
    for metric, (kind, series, how, lag, unit, title) in METRICS.items():
        body = http.get(fred_url("series/observations", key, series_id=series,
                                 realtime_start=(start - timedelta(days=60)).isoformat(), realtime_end="9999-12-31",
                                 observation_start=(start - timedelta(days=800)).isoformat(), limit=100000))
        rows = us_metric_rows(metric, dates[kind], parse_vintages(body), events[kind])
        log(f"fred {metric}: {len(rows)} releases, {sum(r['actual'] is not None for r in rows)} with values")
        out += rows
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
