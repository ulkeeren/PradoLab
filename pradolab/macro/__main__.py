"""python -m pradolab.macro {update,upcoming,study} --root E:\\tgdata

  update    fetch the calendar from the official sources (sources.py) into ROOT/macro/ (a new snapshot only when
            something changed). US data needs FRED_API_KEY in the environment or in --env-file (default .env).
  upcoming  the next events with UTC and Istanbul time, and the Fed probabilities the market prices.
  study     the crypto event study (study.py) -> ROOT/macro/study/study-<exchange>.json
"""
import argparse
import sys
import time

from pradolab.news.config import MissingSecret, Secrets

from . import sources, store


def update(root, env_file=".env", only=None, log=print) -> dict:
    http = sources.Http(log=log)
    known = {r["id"]: r for r in store.load(root)}
    parts = {
        "fomc": lambda: sources.fomc(http, known, log=log),
        "ecb": lambda: sources.ecb(http, log=log),
        "boj": lambda: sources.boj(http, known, log=log),
        "tcmb": lambda: sources.tcmb(http, known, log=log),
        "us": lambda: sources.us_data(http, key, log=log),
    }
    secrets = Secrets(env_file)
    try:
        key = secrets.get("FRED_API_KEY")
    except MissingSecret:
        key = None
    rows, failed = [], []
    for name, fetch in parts.items():
        if only and name not in only:
            continue
        if name == "us" and not key:
            log("us: skipped, no FRED_API_KEY (README: Macro calendar)")
            failed.append(name)
            continue
        try:
            got = fetch()
            rows += got
            log(f"{name}: {len(got)} events")
        except Exception as e:  # one source down must not lose the others: keep its rows from the last snapshot
            log(secrets.redact(f"{name}: FAILED {type(e).__name__}: {e}"))
            failed.append(name)
    # a source that failed or was skipped keeps its previous rows
    have = {r["id"] for r in rows}
    prefix = {"fomc": "fomc-", "ecb": "ecb-", "boj": "boj-", "tcmb": "tcmb-", "us": "us-"}
    for name in failed + [n for n in parts if only and n not in only]:
        rows += [r for r in known.values() if r["id"].startswith(prefix[name]) and r["id"] not in have]
    out = {"events": store.save(root, "events", store.finish(rows), store.EVENTS)}
    if not only or "fed" in only:
        try:
            out["fed_probs"] = store.save(root, "fed_probs", sources.fed_probs(http), store.FED_PROBS)
        except Exception as e:
            log(f"fed_probs: FAILED {type(e).__name__}: {e}")
    for k, v in out.items():
        log(f"{k}: {'new snapshot ' + v if v else 'unchanged'}")
    return out


def _fmt(v):
    return "-" if v is None else f"{v:g}"


def upcoming(root, days=30, now_ms=None, out=sys.stdout):
    now_ms = now_ms or int(time.time() * 1000)
    rows = [r for r in store.load(root) if now_ms - 3_600_000 <= r["ts"] <= now_ms + days * 86_400_000]
    if not rows:
        print(f"no events in the next {days} days under {root} (run: python -m pradolab.macro update)", file=out)
    print(f"{'Istanbul':16}  {'UTC':5}  {'kind':5} {'event':46} {'previous':>9} {'expected':>9} {'actual':>8}",
          file=out)
    for r in rows:
        approx = "~" if not r["exact"] else " "
        print(f"{r['istanbul']:16}{approx} {r['utc'][11:]:5}  {r['kind']:5} {r['title'][:46]:46} "
              f"{_fmt(r['previous']):>9} {_fmt(r['expected']):>9} {_fmt(r['actual']):>8}  {r['unit']}", file=out)
    probs = store.load(root, "fed_probs")
    if probs:
        last = max(p["date"] for p in probs)
        cur = [p for p in probs if p["date"] == last]
        print(f"\nFed, market-priced (Atlanta Fed Market Probability Tracker, SOFR options, {last}); "
              f"current target range {cur[0]['current_range']} bp:", file=out)
        for p in sorted(cur, key=lambda p: p["period_start"]):
            print(f"  by the SOFR period from {p['period_start']}: a 25 bp cut {p['p_cut']:.0f}%, "
                  f"a 25 bp hike {p['p_hike']:.0f}%", file=out)
    print("\nexpected: no free consensus source allows storing its forecasts (see README); ~ = typical time, "
          "not published.", file=out)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["update", "upcoming", "study"])
    p.add_argument("--root", required=True)
    p.add_argument("--env-file", default=".env", help="where FRED_API_KEY may be (KEY=VALUE lines); never logged")
    p.add_argument("--only", help="update: comma list of fomc,ecb,boj,tcmb,us,fed")
    p.add_argument("--days", type=int, default=30, help="upcoming: how far ahead")
    p.add_argument("--exchange", default="binance_futures_hist", help="study: trades to use")
    p.add_argument("--start", default="2023-09-01",
                   help="study: first date; days before the activity cache (TG-44) are built first, hours of reads")
    p.add_argument("--end", help="study: last date")
    a = p.parse_args()
    if a.command == "update":
        update(a.root, a.env_file, set(a.only.split(",")) if a.only else None)
    elif a.command == "upcoming":
        upcoming(a.root, a.days)
    else:
        from pradolab.xs.__main__ import background
        from . import study
        background()  # low CPU and disk priority: the recorder shares the disk
        path = study.run(a.root, a.exchange, a.start, a.end)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
