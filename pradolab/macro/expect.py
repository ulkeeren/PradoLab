"""python -m pradolab.macro.expect --root E:\\tgdata      fetch the inflation nowcasts, print what the next releases are
expected to say

What a US release was expected to be, from sources whose terms allow storing it, and by how much it surprised (TG-67). A
consensus of economists may not be stored (README, "Expectations"), so the expected value is one of two stand-ins:
- CPI, core CPI, PCE, core PCE m/m: the Federal Reserve Bank of Cleveland's inflation nowcast (doi 10.26509/
  frbc-inflationnowcast; non-commercial use with that source named; Knotek & Zaman 2017). It appears every business day
  about 10:00 New York time and the releases at 08:30, so the last value a release could be compared with carries an
  EARLIER day's date. Are old values the ones published then? The chart file does not say. The Bank's Economic
  Commentary 2023-06 (footnote 3) uses "for 2013:Q3 onward" the nowcasts published on its site in real time, and the
  file starts in that quarter; our own snapshots will show from now on whether an old value ever changes. The core
  nowcast is little more than an average of past core inflation: not what the market expected.
- Payrolls, unemployment, GDP: no source, so a NAIVE statistical forecast from first prints only (`naive` is True):
  payrolls the mean of the last three first prints; unemployment the last one; GDP's first estimate of a quarter the
  mean of the last three first estimates, a later estimate the one before it.
FOMC has no expectation here: the futures' odds before each meeting are not stored.

The surprise is actual minus expected, the actual being the first print. Its z-score divides by the typical size of the
SAME series' last WINDOW PAST surprises (1.4826 x their median absolute value: April 2020's payrolls would blow up a
standard deviation for years), with at least MIN_PAST of them, and by at least one unit of the last published digit,
since a smaller miss is rounding. GDP's first and later estimates of a quarter are scaled apart.
"""
import argparse
import json
import math
import re
from bisect import bisect_left
from datetime import date, datetime, timezone

import pyarrow as pa

from . import store
from .sources import METRICS, Http

URL = "https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_month.json?sc_lang=en"
NOWCAST = pa.schema([("series", pa.string()), ("month", pa.string()),  # month: "2026-11", the one being nowcast
                     ("date", pa.string()), ("value", pa.float64())])  # date: the business day it was published
LINES = {"CPI Inflation": "cpi_mm", "Core CPI Inflation": "core_cpi_mm", "PCE Inflation": "pce_mm",
         "Core PCE Inflation": "core_pce_mm"}
# +1: more than expected speaks for higher interest rates; -1: less does
HAWKISH = {"cpi_mm": 1, "core_cpi_mm": 1, "pce_mm": 1, "core_pce_mm": 1, "payrolls": 1, "unemployment": -1, "gdp": 1}
STEP = {"k": 1.0}  # one unit of the last published digit by unit of measure; 0.1 for the percentages
MIN_PAST, WINDOW = 12, 24
_MONTH = {m: i for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}


def parse_nowcasts(body: bytes) -> list[dict]:
    """The month-over-month chart file (one chart per month) -> rows of NOWCAST. A chart's labels are month/day without
    a year; the days run from the month being nowcast to its PCE release, a few months later."""
    out = []
    for doc in json.loads(body):
        y, m = map(int, doc["chart"]["subcaption"].split("-"))
        days = []
        for c in doc["categories"][0]["category"]:
            if "vline" not in c:  # the vertical lines mark releases and have no value
                mm, dd = map(int, c["label"].split("/"))
                days.append(date(y + (mm < m), mm, dd).isoformat())
        if days != sorted(set(days)):
            raise ValueError(f"nowcast {y}-{m}: days out of order")
        for line in doc["dataset"]:
            if line["seriesname"] in LINES:
                if len(line["data"]) != len(days):
                    raise ValueError(f"nowcast {y}-{m}: {len(line['data'])} values for {len(days)} days")
                out += [{"series": LINES[line["seriesname"]], "month": f"{y}-{m:02d}", "date": d,
                         "value": float(v["value"])}
                        for d, v in zip(days, line["data"]) if v.get("value") not in (None, "")]
    if not out:
        raise ValueError("nowcast file without values")
    return out


def update(root, http: Http | None = None) -> str | None:
    """Fetch the nowcasts (8 MB) into a new snapshot; its path, or None when nothing changed."""
    return store.save(root, "nowcast", parse_nowcasts((http or Http()).get(URL)), NOWCAST)


def _period(title: str) -> tuple[int, int] | None:
    """'CPI m/m (Dec 2019)' -> (2019, 12), 'Real GDP (Q3 2026)' -> (2026, 3); None while the release is not out."""
    m = re.search(r"\((\w{2,3}) (\d{4})\)$", title)
    return (int(m[2]), _MONTH.get(m[1]) or int(m[1][1:])) if m else None


def _next(period, per_year: int):
    y, n = period
    return (y, n + 1) if n < per_year else (y + 1, 1)


def _naive(metric: str, first_prints: dict, period) -> float | None:
    """The forecast for `period` from {earlier period: its first print}, see the module doc."""
    past = [v for k, v in sorted(first_prints.items()) if k < period]
    if metric == "unemployment":
        return past[-1] if past else None
    return sum(past[-3:]) / 3 if len(past) >= 3 else None


def surprises(root) -> list[dict]:
    """One row per series and release, in time order, coming releases included (actual, surprise and z None):
    kind, series, ts, expected, actual (the first print), surprise, sd (the typical past surprise, known before the
    release: z = (actual - expected) / sd), z, naive, previous. FOMC rows have only actual and previous."""
    nowcast: dict = {}
    for r in store.load(root, "nowcast"):
        nowcast.setdefault((r["series"], r["month"]), []).append((r["date"], r["value"]))
    if not nowcast:
        raise SystemExit(f"no inflation nowcasts under {root}/macro "
                         f"(run: python -m pradolab.macro.expect --root {root})")
    for v in nowcast.values():
        v.sort()
    events, out = sorted(store.load(root), key=lambda r: r["ts"]), []
    for metric in HAWKISH:
        kind, *_, unit, _ = METRICS[metric]
        first, last, errors, period = {}, {}, {}, None
        for r in (r for r in events if r["id"].startswith(f"us-{metric}-")):
            day = datetime.fromtimestamp(r["ts"] / 1000, timezone.utc).date()  # 08:30 New York: the same date in UTC
            if _period(r["title"]):
                period = _period(r["title"])
            elif period:  # not out yet: the next period, or the next estimate of the same quarter
                # shortcut: assumes BEA's usual months; a shutdown shifts them, then the forecast is off until the print
                period = _next(period, 12) if metric != "gdp" else _next(period, 4) if day.month % 3 == 1 else period
            again = period in last  # a later estimate of a quarter already published
            if metric in LINES.values():
                past = nowcast.get((metric, f"{period[0]}-{period[1]:02d}"), []) if period else []
                i = bisect_left(past, (day.isoformat(),))  # the first value dated on the release day or later
                expected = past[i - 1][1] if i else None
            else:
                expected = last[period] if again else _naive(metric, first, period) if period else None
            known = sorted(map(abs, errors.get(again, [])[-WINDOW:]))
            sd = None
            if len(known) >= MIN_PAST:
                median = (known[(len(known) - 1) // 2] + known[len(known) // 2]) / 2
                sd = max(1.4826 * median, STEP.get(unit, 0.1))
            a = r["actual"]
            s = a - expected if a is not None and expected is not None else None
            out.append({"kind": kind, "series": metric, "ts": r["ts"], "expected": expected, "actual": a, "surprise": s,
                        "sd": sd, "z": s / sd if s is not None and sd else None, "naive": metric not in LINES.values(),
                        "previous": r["previous"]})
            if s is not None:
                errors.setdefault(again, []).append(s)
            if a is not None and period:
                first.setdefault(period, a)
                last[period] = a
    out += [{"kind": "FOMC", "series": "fomc", "ts": r["ts"], "expected": None, "actual": r["actual"], "surprise": None,
             "sd": None, "z": None, "naive": False, "previous": r["previous"]} for r in events if r["kind"] == "FOMC"]
    return sorted(out, key=lambda r: (r["ts"], r["series"]))


def score(z: dict) -> float:
    """One number for everything a release published at once: the mean of the series' z-scores, each signed so that
    above zero speaks for higher interest rates. NaN when no series has one."""
    v = [HAWKISH[k] * x for k, x in z.items() if x is not None and math.isfinite(x)]
    return sum(v) / len(v) if v else math.nan


def joint(rows: list[dict]) -> list[dict]:
    """The rows of `surprises` per release minute (CPI and core CPI arrive together, PCE and GDP often do): ts, kinds,
    {series: z}, {series: surprise}, score, and the change of the Fed's rate (None without a decision)."""
    out: dict = {}
    for r in rows:
        e = out.setdefault(r["ts"], {"ts": r["ts"], "kinds": [], "z": {}, "surprise": {}, "rate_change": None})
        if r["kind"] not in e["kinds"]:
            e["kinds"].append(r["kind"])
        if r["z"] is not None:
            e["z"][r["series"]], e["surprise"][r["series"]] = r["z"], r["surprise"]
        if r["kind"] == "FOMC" and None not in (r["actual"], r["previous"]):
            e["rate_change"] = r["actual"] - r["previous"]
    return [{**e, "score": score(e["z"])} for _, e in sorted(out.items())]


def main():
    ap = argparse.ArgumentParser(prog="pradolab.macro.expect")
    ap.add_argument("--root", required=True)
    root = ap.parse_args().root
    print(update(root) or "nowcasts unchanged")
    now = datetime.now(timezone.utc).timestamp() * 1000
    for r in surprises(root):
        if now < r["ts"] < now + 45 * 86_400_000 and r["expected"] is not None:
            print(f"{store.utc_text(r['ts'])} UTC  {r['series']:<13} expected {r['expected']:.2f}"
                  f"{' (naive)' if r['naive'] else ''}, usual surprise {r['sd'] or math.nan:.2f}")


if __name__ == "__main__":
    main()
