"""python -m pradolab.macro.headlines --root E:\\tgdata      fetch the posts, print how the forecasts did

The released figure and the forecast of economists, as two news desks post them on Bluesky (TG-67):

    FinancialJuice   "US CPI MOM ACTUAL 0.4% (FORECAST 0.3%, PREVIOUS 0.6%) $MACRO"             one post per series
    LiveSquawk       "US CPI (M/M) Oct: 0.4% (est 0.3%; prev 0.6%)\\n- Core CPI (M/M): ..."      one post per release

Why there: calendar sites forbid storing their forecasts (README), and Telegram's terms forbid collecting its posts and any
use of them for machine learning. Bluesky is an open network, read here through its public API without an account; its
terms of service and community guidelines (read 2026-12-23) have no rule against it. Its developer guidelines could not be
opened, so look at them before doing more than this. Personal research: we store the figures, the time and the post's
address, never the text, and publish nothing. Neither account carries a checked name, so a figure is only trusted where
the official one agrees (`checked`).

The posts start in April 2025, come 20 seconds to several minutes after the release, and miss some releases.
"""
import argparse
import json
import re
from datetime import datetime
from urllib.parse import urlencode

import pyarrow as pa

from . import store
from .sources import Http

FEED = "https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed?"
ACCOUNTS = {"did:plc:w4nk6pbhjbx5t7roxfgnlo73": "FinancialJuice", "did:plc:pehp4bugsgjil44yqxji6gpi": "LiveSquawk"}
HEADLINES = pa.schema([("series", pa.string()), ("ts", pa.int64()),  # ts: when the network got the post, UTC ms
                       ("actual", pa.float64()), ("expected", pa.float64()),
                       ("account", pa.string()), ("uri", pa.string())])
NAMES = {"CPI MOM": "cpi_mm", "CORE CPI MOM": "core_cpi_mm", "NONFARM PAYROLLS": "payrolls",
         "UNEMPLOYMENT RATE": "unemployment",
         "CPI (M/M)": "cpi_mm", "CORE CPI (M/M)": "core_cpi_mm", "PCE PRICE INDEX (M/M)": "pce_mm",
         "CORE PCE PRICE INDEX (M/M)": "core_pce_mm", "CHANGE IN NONFARM PAYROLLS": "payrolls",
         "GDP ANNUALISED (Q/Q)": "gdp", "GDP ANNUALIZED (Q/Q)": "gdp"}
KIND = {"cpi_mm": "CPI", "core_cpi_mm": "CPI", "payrolls": "NFP", "unemployment": "NFP", "pce_mm": "PCE",
        "core_pce_mm": "PCE", "gdp": "GDP"}
MAX_LATE_MS = 3 * 3_600_000  # a post belongs to the release at most this long before it (BEA has moved to 10:00 at times)
_NUM = r"([-–]?\d[\d.]*)\s*([%kK]?)"
_JUICE = re.compile(rf"\bUS ([A-Z][A-Z &-]*?) ACTUAL {_NUM} \(FORECAST (?:{_NUM}|-)")
_SQUAWK = re.compile(rf"^(?:-\s*)?(?:US )?([A-Z][^:\n]*?)(?: (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Q\d)[^:\n]*)?"
                     rf"\s*:\s*{_NUM}\s*\((?:est {_NUM})?", re.M | re.I)


def _value(series: str, num: str | None, unit: str | None) -> float | None:
    """The figure in the calendar's unit, None if it is missing or in another unit (payrolls: thousands, else %)."""
    if not num or (unit or "").upper() != ("K" if series == "payrolls" else "%"):
        return None
    return float(num.rstrip(".").replace("–", "-"))


def parse(text: str) -> list[dict]:
    """[{series, actual, expected}] of a post; [] for any other post."""
    if " ACTUAL " in text:
        found = _JUICE.findall(text)
    elif text.startswith("US "):
        found = _SQUAWK.findall(text)
    else:
        return []
    out = {}
    for name, *actual, est, est_unit in found:
        series = NAMES.get(" ".join(name.upper().split()))
        if series and (value := _value(series, *actual)) is not None:
            out[series] = {"series": series, "actual": value, "expected": _value(series, est, est_unit)}
    return list(out.values())


def _ms(iso: str) -> int:
    return int(datetime.fromisoformat(iso).timestamp() * 1000)


def update(root, http: Http | None = None) -> str | None:
    """Fetch the posts newer than the stored ones (all of them the first time: some 180 requests, one a second)."""
    http, old = http or Http(), store.load(root, "headlines")
    rows = {(r["uri"], r["series"]): r for r in old}
    for did, name in ACCOUNTS.items():
        newest = max((r["ts"] for r in old if r["account"] == name), default=0)
        cursor, seen = None, None
        while seen is None or (cursor and seen > newest):
            q = {"actor": did, "limit": 100, "filter": "posts_no_replies", **({"cursor": cursor} if cursor else {})}
            page = json.loads(http.get(FEED + urlencode(q)))
            for x in page["feed"]:
                post = x["post"]
                if post["author"]["did"] != did:  # a repost
                    continue
                seen = _ms(post["indexedAt"])
                for r in parse(post["record"].get("text", "")):
                    rows[post["uri"], r["series"]] = {**r, "ts": seen, "account": name, "uri": post["uri"]}
            cursor = page.get("cursor") if page["feed"] else None
            seen = seen or 0
    return store.save(root, "headlines", sorted(rows.values(), key=lambda r: (r["ts"], r["series"], r["account"])),
                      HEADLINES)


def checked(root) -> dict:
    """{(series, release ts): {expected, actual, seen}} from the stored posts whose figure is the official first print;
    `seen`: the first post's time. Where the desks' forecasts differ, the first one posted."""
    events = {}
    for e in store.load(root):
        m = re.match(r"us-(\w+)-\d", e["id"])
        if m and m[1] in KIND and e["actual"] is not None:
            events.setdefault(m[1], []).append((e["ts"], e["actual"]))
    out = {}
    for r in store.load(root, "headlines"):
        for ts, actual in events.get(r["series"], ()):
            if 0 <= r["ts"] - ts <= MAX_LATE_MS and abs(actual - r["actual"]) < 1e-6 and r["expected"] is not None:
                out.setdefault((r["series"], ts), {"expected": r["expected"], "actual": actual, "seen": r["ts"]})
    return out


def main():
    ap = argparse.ArgumentParser(prog="pradolab.macro.headlines")
    ap.add_argument("--root", required=True)
    root = ap.parse_args().root
    print(update(root) or "no new posts")
    good = checked(root)
    for s in KIND:
        rows = [v for (k, _), v in sorted(good.items()) if k == s]
        if rows:
            late = sorted((v["seen"] - ts) / 1000 for (k, ts), v in good.items() if k == s)
            err = [v["actual"] - v["expected"] for v in rows]
            print(f"{s:<13}{len(rows):>4} releases, forecast missed by {sum(map(abs, err)) / len(err):.2f} on average, "
                  f"known after {late[0]:.0f} s at best, {late[len(late) // 2]:.0f} s typically")


if __name__ == "__main__":
    main()
