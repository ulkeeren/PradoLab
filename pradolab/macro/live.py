"""python -m pradolab.macro.live --root E:\\tgdata      wait for the next US release, print each source's figures

Reads WHAT a scheduled US release said, in the first seconds (TG-67). `read` asks every source of that kind at once and
gives each answer with the time we had it:

    PCE           bea.gov, the release's own page
    GDP           bea.gov's RSS file, which carries the figure itself
    FOMC          federalreserve.gov, the statement's page
    CPI, NFP      the BLS public API: bls.gov itself refuses programs. Without a key it answers 25 questions a day from
                  one address, so it is asked at BLS_AT only; with BLS_API_KEY (environment or .env) a second source
                  asks as often as the others. How late it is after 08:30 is not documented.
    all but FOMC  the two news desks of headlines.py, over Bluesky's public stream (no polling); they also carry the
                  economists' forecast

Each source is asked once a second (the BLS blocks programs that ask more often) over LANES connections that take turns,
so an answer that hangs holds up nothing.
bea.gov keeps its pages, and its "not found", in a cache for 60 seconds. So a page that is born with the release is
asked under an address of its own each time (?number), which the cache has never seen. On 2026-12-23 the PCE page was
written after 7 seconds and we read it after 25; the RSS file, not cached, had GDP after 7, the cached GDP page only
after 32.

Every page is read before the release: only what CHANGED since then counts, so last month's page is never taken for
the new one, and a source whose old state could not be read stays silent. Times are on the exchange's clock
(`offset_ms`): this PC's own is off by about a second. All answers are appended to ROOT/macro/readings.jsonl, late ones
too: that file is the record of how fast each source really is.
"""
import argparse
import copy
import http.client
import json
import logging
import os
import queue
import re
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone

from ..news.config import MissingSecret, Secrets
from . import headlines, store
from .sources import FED, UA, _text, parse_fomc_statement, ssl_context

log = logging.getLogger("pradolab.release")

STREAM = "wss://jetstream2.us-east.bsky.network/subscribe?wantedCollections=app.bsky.feed.post&" + "&".join(
    f"wantedDids={d}" for d in headlines.ACCOUNTS)
BLS = {"CPI": {"CUSR0000SA0": "cpi_mm", "CUSR0000SA0L1E": "core_cpi_mm"},
       "NFP": {"CES0000000001": "payrolls", "LNS14000000": "unemployment"}}
BLS_AT = (0.5, 2, 4, 7, 11, 16, 25, 40, 60, 90, 180, 600)  # seconds after the release
LANES = 3
READY_S = 20  # sources connect and read their old state this long before the release
IDLE_S = 0.2
TIMEOUT_S = 3  # in the crowd right after a release bea.gov leaves some requests hanging: ask again
KINDS = ("CPI", "NFP", "PCE", "GDP", "FOMC")
GDP_ITEM = r"<title>GDP,? \(\w+ Estimate\)[^<]*"
_MONTHS = "january february march april may june july august september october november december".split()
_MOVE = r"(increased|rose|decreased|declined|fell)(?: by)? (\d+\.\d+) percent"


def _signed(m) -> float:
    return float(m[2]) * (1 if m[1] in ("increased", "rose") else -1)


# --- what each page says: bytes -> {series: figure}, {} when it does not say it ---------------------------------------

def bea_income(body: bytes) -> dict:
    t = _text(body.decode("utf-8", "replace"))
    out = {}
    for series, start in (("pce_mm", r"From the preceding month, the PCE price index"),
                          ("core_pce_mm", r"Excluding food and energy, the PCE price index")):
        s = re.search(start + r"([^.]{0,60}?)(?:" + _MOVE + r"|(?:was |remained )?(?:virtually )?(unchanged))", t)
        if s:
            out[series] = 0.0 if s[4] else _signed((None, s[2], s[3]))
    return out


def bea_gdp(body: bytes) -> dict:
    """The newest GDP item of the RSS file, not "GDP by County" and the like."""
    m = re.search(GDP_ITEM + r"(?:(?!</item>).)*?<percentChange>\s*([+-]?\d+\.\d+)",
                  body.decode("utf-8", "replace"), re.S)
    return {"gdp": float(m[1])} if m else {}


def fed_statement(day):
    def parse(body: bytes) -> dict:
        upper = parse_fomc_statement(body.decode("utf-8", "replace"), day)[2]
        return {} if upper is None else {"fomc": upper}
    return parse


def bls(kind: str):
    """The API's levels -> the published figures: a month's change in % (CPI) or thousands (payrolls), or the level."""
    def parse(body: bytes) -> dict:
        out = {}
        for s in (json.loads(body).get("Results") or {}).get("series", []):
            series = BLS[kind][s["seriesID"]]
            v = [float(d["value"]) for d in s["data"][:2]]  # newest first
            if len(v) == 2:
                out[series] = {"unemployment": v[0], "payrolls": round(v[0] - v[1], 1)}.get(
                    series, round((v[0] / v[1] - 1) * 100, 1))
        return out
    return parse


# --- the sources ------------------------------------------------------------------------------------------------------

class Page:
    """One https page or API call that is asked again and again over kept connections. `born`: it appears with the
    release, so before that it is missing."""

    def __init__(self, name: str, url: str, parse, at=None, body: str | None = None, born: bool = False):
        self.name, self.parse, self.at, self.body, self.born = name, parse, at, body, born
        self.host, self.path = re.match(r"https://([^/]+)(/.*)", url).groups()
        self.conn = None

    def get(self) -> bytes:
        """The answer; empty when the page is not there yet."""
        try:
            if self.conn is None:
                self.conn = http.client.HTTPSConnection(self.host, timeout=TIMEOUT_S, context=ssl_context())
            path = f"{self.path}?{time.time_ns()}" if self.born else self.path  # past the site's cache
            self.conn.request("POST" if self.body else "GET", path, self.body, {
                "User-Agent": UA, "Accept-Encoding": "identity", "Cache-Control": "no-cache",
                **({"Content-Type": "application/json"} if self.body else {})})
            r = self.conn.getresponse()
            body = r.read()
        except Exception:
            self.conn = None  # a dropped connection cannot be used again
            raise
        if r.status not in (200, 404):  # an overloaded site says nothing about the page
            raise http.client.HTTPException(r.status)
        return body if r.status == 200 else b""

    def state(self):
        """(figures, the period they are for), or None when the page does not say them."""
        body = self.get()
        got = self.parse(body) if body else {}
        return (got, _label(body)) if got else None

    def times(self):
        """When to ask, in seconds after the release: every second, slower after two minutes."""
        if self.at:
            yield from self.at
            return
        t = 0.0
        while True:
            yield t
            t += 1 if t < 120 else 10

    def run(self, ts: int, clock, out, stop):
        """The first lane with a new figure ends it for all."""
        turns, lock, seen = self.times(), threading.Lock(), {}

        def after() -> float:
            return (clock() - ts) / 1000

        def lane(i):
            page = copy.copy(self)  # with a connection of its own
            if stop.wait(max(0.0, i - READY_S - after())):
                return
            while after() < -TIMEOUT_S:
                try:
                    seen.setdefault("old", page.state())
                    break
                except Exception as e:
                    log.warning("%s before the release: %r", self.name, e)
                    if stop.wait(1):
                        return
            if not self.born and not seen.get("old"):
                return log.warning("%s: what it said before the release is unknown, not used", self.name)
            while True:
                with lock:  # turns that nobody was free for are skipped
                    now = after()
                    t = next((t for t in turns if t >= now), None)
                if t is None or stop.wait(max(0.0, t - after())) or "new" in seen:
                    return
                t0 = time.monotonic()
                try:
                    state = page.state()
                except Exception as e:
                    log.warning("%s: %r", self.name, e)
                    continue
                if state and state != seen.get("old"):
                    with lock:
                        if seen.setdefault("new", page) is page:
                            out.put({"source": self.name, "values": state[0], "seen": clock(),
                                     "took_ms": round((time.monotonic() - t0) * 1000)})
                    return

        for i in range(1, LANES):
            threading.Thread(target=lane, args=(i,), daemon=True, name=self.name).start()
        lane(0)


def _label(body: bytes) -> str:
    """What tells one period's page from the next when the figure is the same: its title, or the period named in it."""
    t = body.decode("utf-8", "replace")
    m = re.search(GDP_ITEM, t) or re.search(r"<title>[^<]*", t) or re.search(r'"year":"\d+","period":"\w+"', t)
    return m[0] if m else ""


class Desks:
    """The news desks' posts, pushed to us by the network."""
    name = "bluesky"

    def run(self, ts: int, clock, out, stop):
        from websockets.exceptions import WebSocketException
        from websockets.sync.client import connect
        if stop.wait(max(0.0, (ts - clock()) / 1000 - READY_S)):
            return
        while not stop.is_set():
            try:
                with connect(STREAM, max_size=None, ssl=ssl_context()) as ws:
                    while not stop.is_set():
                        try:
                            d = json.loads(ws.recv(timeout=1))
                        except TimeoutError:
                            continue
                        got = headlines.parse(((d.get("commit") or {}).get("record") or {}).get("text") or "")
                        if got and clock() >= ts:
                            out.put({"source": headlines.ACCOUNTS.get(d["did"], "?"), "seen": clock(), "took_ms": None,
                                     "values": {r["series"]: r["actual"] for r in got},
                                     "expected": {r["series"]: r["expected"] for r in got
                                                  if r["expected"] is not None}})
            except (WebSocketException, OSError) as e:
                log.warning("bluesky: %s", type(e).__name__)
                stop.wait(1)


def sources(kinds, ts: int) -> list:
    """The sources of a release of `kinds` at `ts`."""
    day = datetime.fromtimestamp(ts / 1000, timezone.utc).date()  # US releases: the same date in New York and in UTC
    month = _MONTHS[day.month - 2]  # the month before the release's
    year = day.year - (day.month == 1)
    out = []
    if "PCE" in kinds:
        out.append(Page("bea_income", f"https://www.bea.gov/news/{day.year}/personal-income-and-outlays-{month}-{year}",
                        bea_income, born=True))
    if "GDP" in kinds:
        out.append(Page("bea_rss", "https://apps.bea.gov/rss/rss.xml", bea_gdp))
    if "FOMC" in kinds:
        out.append(Page("fed", f"{FED}/newsevents/pressreleases/monetary{day:%Y%m%d}a.htm", fed_statement(day),
                        born=True))
    for k in BLS.keys() & set(kinds):
        out.append(Page("bls_api", "https://api.bls.gov/publicAPI/v1/timeseries/data/", bls(k), at=BLS_AT,
                        body=json.dumps({"seriesid": list(BLS[k])})))
        try:
            key = Secrets().get("BLS_API_KEY")
        except MissingSecret:
            continue
        out.append(Page("bls_key", "https://api.bls.gov/publicAPI/v2/timeseries/data/", bls(k),
                        body=json.dumps({"seriesid": list(BLS[k]), "registrationkey": key})))
    return out + ([Desks()] if set(kinds) - {"FOMC"} else [])


def offset_ms(get=None, tries: int = 5) -> float:
    """The exchange's clock minus ours, from the quickest of a few answers."""
    if get is None:
        from pradolab.record.futures import REST, request_json as get
        get = (lambda g: lambda: g(REST + "/fapi/v1/time"))(get)
    best = None
    for _ in range(tries):
        a = time.time() * 1000
        server = float(get()["serverTime"])
        b = time.time() * 1000
        best = min(best or (1e9, 0.0), (b - a, server - (a + b) / 2))
    return best[1]


def read(kinds, ts: int, until_s: float, clock, given=None):
    """Starts every source at once and gives an iterator over their answers {"source", "values", "seen", "took_ms",
    ["expected"]}, with a None at least every IDLE_S while nobody says anything, until `until_s` seconds after the
    release or until the caller stops asking. `clock`: exchange time in ms. Call it READY_S before the release."""
    out, stop = queue.Queue(), threading.Event()
    for s in given if given is not None else sources(kinds, ts):
        threading.Thread(target=s.run, args=(ts, clock, out, stop), daemon=True, name=s.name).start()
    return _answers(ts, until_s, clock, out, stop)


def _answers(ts, until_s, clock, out, stop):
    try:
        while (ts - clock()) / 1000 + until_s > 0:
            try:
                yield out.get(timeout=IDLE_S)
            except queue.Empty:
                yield None
    finally:
        stop.set()


def coming(root, now: float) -> tuple[int, list[str]] | None:
    """(time, kinds) of the next US release."""
    at = defaultdict(set)
    for r in store.load(root):
        if r["country"] == "US" and r["kind"] in KINDS and r["ts"] > now:
            at[r["ts"]].add(r["kind"])
    return (min(at), sorted(at[min(at)])) if at else None


def record(root, ts: int, reading: dict):
    with open(os.path.join(root, "macro", "readings.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"release": ts, **reading, "seen": round(reading["seen"])}) + "\n")


def main():
    ap = argparse.ArgumentParser(prog="pradolab.macro.live")
    ap.add_argument("--root", required=True)
    ap.add_argument("--minutes", type=float, default=10, help="how long to go on listening after the release")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    nxt = coming(a.root, time.time() * 1000)
    if nxt is None:
        raise SystemExit("no US release ahead (run: python -m pradolab.macro update)")
    ts, kinds = nxt
    print(f"waiting for {'+'.join(kinds)} at {store.utc_text(ts)} UTC", flush=True)
    time.sleep(max(0.0, ts / 1000 - time.time() - 60))
    off = offset_ms()
    for r in filter(None, read(kinds, ts, a.minutes * 60, lambda: time.time() * 1000 + off)):
        record(a.root, ts, r)
        print(f"+{(r['seen'] - ts) / 1000:7.2f} s  {r['source']:<15} {r['values']}"
              + (f"  forecast {r['expected']}" if r.get("expected") else ""), flush=True)


if __name__ == "__main__":
    main()
