"""Do the positions that the CFTC publishes every week forecast returns? Nine rules from the literature on the markets we have prices
for (TG-78).

    python -m pradolab.xs.cot --root E:\\tgdata --coins PANEL.npz

- Files: `fundamentals.py` puts them in ROOT/fundamentals/raw. The legacy report (futures only, since 1986) splits every contract into
  hedgers ("commercial"), speculators ("non-commercial") and traders too small to report. Traders in Financial Futures (positions since
  2006) splits it into dealers, asset managers and leveraged funds. Contracts are matched by code: names change, codes do not. The one
  code that changed its meaning is 099741, the ECU until 1998 and the euro since. S&P 500 and Nasdaq-100 are the CFTC's consolidated
  contracts (with a "+"), and before June 2010 the same sum made here: the big contract plus a fifth of the e-mini.
- A report counts from the first close after `released`, which is never earlier than its real publication, and is traded at the next
  one. Shutdowns hold the whole block back until after the CFTC had caught up, although the reports came out one by one.
- The rules, their one setting each and the pass rule were frozen in ROOT/fundamentals/plan-cot.md before the first run. The book
  (inverse volatility inside a kind, then between the kinds, 10% a year) and the costs are those of `portfolio.py`.

Not here: oil, gas, silver, copper, grains, meat, sugar, cotton, the dollar index, VIX, the DJIA, small and mid caps and the sector
e-minis are in the files, but we have no price for them (or, like the sectors, only a few years of thin reports). We hold the cash market
instead of the future: currencies without the interest difference, French's portfolios instead of the index. The history is today's
copy of the files, with the corrections and new classes of traders that the CFTC made since.
"""
import argparse
import csv
import glob
import io
import json
import os
import zipfile
from dataclasses import dataclass, replace

import numpy as np

from pradolab.backtest.reality import reality_check
from pradolab.record.store import atomic_write
from pradolab.xs import portfolio as pf

D, DAY = np.dtype("M8[D]"), np.timedelta64(1, "D")
VERSION = 1
CONTRACTS = {  # market of `markets.py`: (kind, code, what the code replaced: {code: size in units of the first})
    "US stocks": ("stocks", "13874+", {"138741": 1.0, "13874A": 0.2}), "Technology": ("stocks", "20974+", {"209741": 1.0, "209742": 0.2}),
    "2-year bond": ("bonds", "042601", {}), "5-year bond": ("bonds", "044601", {}), "10-year bond": ("bonds", "043602", {}),
    "30-year bond": ("bonds", "020601", {}), "EUR": ("currencies", "099741", {}), "JPY": ("currencies", "097741", {}),
    "GBP": ("currencies", "096742", {}), "CHF": ("currencies", "092741", {}), "CAD": ("currencies", "090741", {}),
    "AUD": ("currencies", "232741", {}), "NZD": ("currencies", "112741", {}), "MXN": ("currencies", "095741", {}),
    "BRL": ("currencies", "102741", {}), "ZAR": ("currencies", "122741", {}), "Gold": ("gold", "088691", {}),
    "BTCUSDT": ("coins", "133741", {}), "ETHUSDT": ("coins", "146021", {})}
KIND = np.array([k for k, _, _ in CONTRACTS.values()])
FIRST = {"EUR": np.datetime64("1999-01-01")}
LEGACY = ("openinterestall", "noncommercialpositionslongall", "noncommercialpositionsshortall", "commercialpositionslongall",
          "commercialpositionsshortall", "nonreportablepositionslongall", "nonreportablepositionsshortall")
TFF = ("dealerpositionslongall", "dealerpositionsshortall", "assetmgrpositionslongall", "assetmgrpositionsshortall",
       "levmoneypositionslongall", "levmoneypositionsshortall")
OPEN, SPEC_L, SPEC_S, HEDGE_L, HEDGE_S, SMALL_L, SMALL_S, DEAL_L, DEAL_S, ASSET_L, ASSET_S, LEV_L, LEV_S = range(13)
HELD_BACK = (("1995-11-07", "1995-11-21", "1995-12-08"), ("1995-12-12", "1996-01-30", "1996-02-16"),  # shutdowns; no schedule found: ours
             ("2013-10-01", "2013-11-05", "2013-11-15"), ("2018-12-24", "2019-03-05", "2019-03-15"),  # CFTC releases 6745-13, 7864-19
             ("2023-01-31", "2023-03-14", "2023-03-24"), ("2025-09-30", "2025-12-23", "2026-01-09"))  # the attack on ION; shutdown
GONE = 35  # days without a report after which a contract is dropped
START, START_TFF = np.datetime64("1989-01-01"), np.datetime64("2011-01-01")


@dataclass(frozen=True)
class Reports:
    day: np.ndarray  # [R] dates of the positions
    x: np.ndarray  # [R x len(CONTRACTS) x 13] contracts, NaN where a market has no report; the columns are OPEN .. LEV_S


def _table(path: str, codes: set, columns) -> dict:
    """{(date, code): values} of one yearly file."""
    out = {}
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        rows = csv.reader(io.TextIOWrapper(f, encoding="latin-1"))
        head = ["".join(c for c in k.lower() if c.isalnum()) for k in next(rows)]
        at, code = [head.index(k) for k in columns], head.index("cftccontractmarketcode")
        for r in rows:
            if len(r) > code and r[code].strip() in codes:
                d = r[1].strip()  # YYMMDD: the only date that is written the same way in every file
                key = np.datetime64(f"{'19' if d[0] > '7' else '20'}{d[:2]}-{d[2:4]}-{d[4:]}"), r[code].strip()
                if key in out:
                    raise ValueError(f"{path}: {key} twice")
                out[key] = [float(r[i]) for i in at]
    return out


def build(raw: str) -> Reports:
    codes = {c for _, code, parts in CONTRACTS.values() for c in (code, *parts)}
    got = ({}, {})
    for path in sorted(glob.glob(os.path.join(raw, "*.zip"))):
        name = os.path.basename(path)
        if name.startswith("deacot"):
            got[0].update(_table(path, codes, LEGACY))
        elif name.startswith(("fin_fut", "fut_fin")):
            got[1].update(_table(path, codes, TFF))
    day = np.array(sorted({d for g in got for d, _ in g}), dtype=D)
    x = np.full((len(day), len(CONTRACTS), len(LEGACY) + len(TFF)), np.nan)
    for i, d in enumerate(day):
        for j, (name, (_, code, parts)) in enumerate(CONTRACTS.items()):
            if d < FIRST.get(name, d):
                continue
            for table, to in zip(got, (slice(0, len(LEGACY)), slice(len(LEGACY), None))):
                if (d, code) in table:
                    x[i, j, to] = table[d, code]
                else:
                    some = [size * np.array(table[d, c]) for c, size in parts.items() if (d, c) in table]
                    if some:
                        x[i, j, to] = np.sum(some, axis=0)
    return Reports(day, x)


def load(root: str) -> Reports:
    raw, path = os.path.join(root, "fundamentals", "raw"), os.path.join(root, "fundamentals", "cot.npz")
    key = json.dumps([VERSION, [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in sorted(os.scandir(raw), key=lambda f: f.name)]])
    if os.path.exists(path):
        with np.load(path) as z:
            if str(z["key"]) == key:
                return Reports(z["day"], z["x"])
    c = build(raw)
    atomic_write(path, lambda f: np.savez_compressed(f, key=np.array(key), day=c.day, x=c.x))
    return c


# ---- when a report could be used


def holidays(first: int, last: int) -> np.ndarray:
    """The federal holidays that can fall between a Tuesday and its Friday; those on a Monday do not move the report."""
    out = []
    for y in range(first, last + 1):
        for md in ("01-01", "07-04", "11-11", "12-25") + (("06-19",) if y >= 2021 else ()):
            d = np.datetime64(f"{y}-{md}")
            out += [d, d - DAY, d + DAY] if not np.is_busday(d) else [d]  # kept on the Friday before or the Monday after
        out.append(np.busday_offset(f"{y}-11", 3, roll="forward", weekmask="Thu"))
    return np.array(out, dtype=D)


def released(day, shut=()) -> np.ndarray:
    """[R] the first date at whose close the positions of `day` may be used: on or after the publication at 15:30 New York time.
    `shut`: weekdays without US stock trading."""
    day = np.asarray(day, dtype=D)
    off = np.concatenate([holidays(*day[[0, -1]].astype("M8[Y]").astype(int) + 1970), np.asarray(shut, dtype=D)])
    late = (day.astype(int) + 3) % 7 != 1  # not a Tuesday
    for k in (1, 2, 3):
        late |= np.isin(day + k * DAY, off)
    out = day + np.where(late, 7, 3) * DAY
    out = np.where(day < np.datetime64("2001-01-01"), day + 14 * DAY, out)  # every two weeks from 1992 to 2000
    out = np.where(day < np.datetime64("1990-01-01"), (day.astype("M8[M]") + np.timedelta64(1, "M")).astype(D) + 19 * DAY, out)  # on the 11th or 12th
    for a, b, until in HELD_BACK:
        out = np.where((day >= np.datetime64(a)) & (day <= np.datetime64(b)), np.maximum(out, np.datetime64(until)), out)
    return np.maximum.accumulate(out)


# ---- the rules: [R x N] 1, -1 or 0 for every report, NaN without enough history


def window(day, x, days: int, least: int, oldest: int, fn) -> np.ndarray:
    """fn([n x N] reports of the last `days`) per report; NaN below `least` reports or if the first is younger than `oldest` days."""
    out, first = np.full(x.shape, np.nan), np.searchsorted(day, day - days * DAY, side="right")
    for i in range(len(day)):
        w, age = x[first[i]:i + 1], (day[i] - day[first[i]:i + 1]).astype(int)
        some = np.isfinite(w)
        ok = some[-1] & (some.sum(axis=0) >= least) & (age[some.argmax(axis=0)] >= oldest)
        if ok.any():
            out[i, ok] = fn(w[:, ok])
    return out


def year(day, x) -> np.ndarray:
    return window(day, x, 364, 20, 300, lambda w: np.nanmean(w, axis=0))


def place(day, x) -> np.ndarray:
    """0 at the lowest value of the last three years, 1 at the highest."""
    def fn(w):
        lo, hi = np.nanmin(w, axis=0), np.nanmax(w, axis=0)
        return np.where(hi > lo, (w[-1] - lo) / np.where(hi > lo, hi - lo, 1), 0.5)
    return window(day, x, 1092, 40, 700, fn)


def above(x) -> np.ndarray:
    """1 above the median of the market's kind, -1 below; 0 for the median itself and for a market without a second of its kind."""
    out = np.where(np.isfinite(x), 0.0, np.nan)
    for k in dict.fromkeys(KIND):
        i = np.flatnonzero(KIND == k)
        for t in np.flatnonzero(np.isfinite(x[:, i]).any(axis=1)):
            out[t, i] = np.sign(x[t, i] - np.nanmedian(x[t, i]))
    return out


def change(day, x) -> np.ndarray:
    """Since the market's report before, if that is at most 20 days old."""
    out = np.full(x.shape, np.nan)
    for j in range(x.shape[1]):
        i = np.flatnonzero(np.isfinite(x[:, j]))
        near = np.diff(day[i]).astype(int) <= 20
        out[i[1:][near], j] = np.diff(x[i, j])[near]
    return out


def signals(c: Reports) -> dict[str, np.ndarray]:
    day, x = c.day, c.x
    net = lambda a, b: (x[..., a] - x[..., b]) / x[..., OPEN]  # noqa: E731
    share = lambda a, b: x[..., a] / np.maximum(x[..., a] + x[..., b], 1)  # noqa: E731
    spec, crowd = net(SPEC_L, SPEC_S), place(day, net(SPEC_L, SPEC_S))
    long_spec, short_hedge = above(year(day, share(SPEC_L, SPEC_S))), -above(year(day, share(HEDGE_L, HEDGE_S)))
    fast, deal = net(LEV_L, LEV_S) - net(ASSET_L, ASSET_S), net(DEAL_L, DEAL_S)
    return {"hedgers": -np.sign(year(day, net(HEDGE_L, HEDGE_S))), "pressure": long_spec,
            "both": np.where(np.isfinite(long_spec + short_hedge), np.where(long_spec == short_hedge, long_spec, 0.0), np.nan),
            "flow": -np.sign(change(day, spec)), "follow": np.sign(spec - year(day, spec)),
            "extreme": np.where(np.isfinite(crowd), (crowd <= 0.1) * 1.0 - (crowd >= 0.9), np.nan),
            "small": -np.sign(place(day, net(SMALL_L, SMALL_S)) - 0.5),
            "leveraged": np.sign(fast - year(day, fast)), "dealers": np.sign(deal - year(day, deal))}


SINCE = {"leveraged": START_TFF, "dealers": START_TFF}


def sides(m, g: pf.Grid, c: Reports) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(rows on which a report became known, {rule: [T x M] the way each market is held after that close})."""
    date = (g.day - 1).astype("M8[ms]").astype(D)  # a row is the midnight that ends its date
    week = np.arange(date[0], date[-1] + DAY, DAY)
    out = released(c.day, week[np.is_busday(week) & ~np.isin(week, date)])
    seen = np.searchsorted(out, date, side="right") - 1  # the last report known at each close
    rows = np.flatnonzero(np.diff(seen, prepend=-1) > 0)
    names = m.name.tolist()
    j, col = zip(*[(i, names.index(k)) for i, k in enumerate(CONTRACTS) if k in names])
    ready = np.abs(pf.sides(m, g, "trend"))  # 252 days of prices, and still trading
    got = {}
    for name, s in signals(c).items():
        last = np.maximum.accumulate(np.where(np.isfinite(s), np.arange(len(s))[:, None], -1), axis=0)
        fresh = (last >= 0) & ((c.day[:, None] - c.day[np.maximum(last, 0)]).astype(int) <= GONE)
        now = np.where(fresh, np.take_along_axis(s, np.maximum(last, 0), axis=0), 0.0)
        side = np.zeros(g.x.shape)
        side[np.ix_(rows, col)] = now[np.ix_(seen[rows], j)]
        got[name] = side * ready
    return rows, got


# ---- the verdict


def book(m, g: pf.Grid, side, start) -> dict:
    """The run of `side`, decided on the rows `g.ends` from the date `start` on."""
    at = int(np.searchsorted(g.day, np.datetime64(start, "ms").astype(np.int64), side="right"))
    rows, w = pf.decide(m, g, side, pf.PLAIN["kinds ivol"], at)
    return {**pf.trade(m, g, rows, w), "rows": rows, "weights": w}


def judge(m, g: pf.Grid, c: Reports) -> tuple[list[dict], dict[str, np.ndarray], np.ndarray]:
    """(table, {rule: [T] net returns, NaN before its start}, [T] those of the trend rule); the pass rule is the one of the plan."""
    rows, side = sides(m, g, c)
    weekly = replace(g, ends=rows)
    trend = pf.sides(m, g, "trend") * np.isin(m.name, list(CONTRACTS))
    runs = {n: book(m, weekly, s, SINCE.get(n, START)) for n, s in side.items()}
    yard = {s: book(m, g, trend, s) for s in (START, START_TFF)}
    first = {n: max(r["rows"][0], yard[SINCE.get(n, START)]["rows"][0]) + 2 for n, r in runs.items()}
    unit = lambda x: x / x.std() if x.std() > 0 else x  # noqa: E731
    weeks = lambda x: x[len(x) % 5:].reshape(-1, 5).sum(axis=1)  # noqa: E731
    pad = lambda n, x: weeks(np.r_[np.zeros(first[n] - min(first.values())), x])  # noqa: E731
    net = {n: pf.net(r)[first[n]:] for n, r in runs.items()}
    base = {n: pf.net(yard[SINCE.get(n, START)])[first[n]:] for n in runs}
    pair = {n: unit(net[n]) + unit(base[n]) for n in runs}
    p = reality_check(np.column_stack([pad(n, unit(net[n])) for n in runs]))["p_adj"]
    more = reality_check(np.column_stack([pad(n, unit(pair[n]) - unit(base[n])) for n in runs]))["p_adj"]
    table = []
    for i, (n, r) in enumerate(runs.items()):
        dear, parts = pf.sharpe(pf.net(r, 2)[first[n]:]), [pf.sharpe(x) for x in np.array_split(net[n], 4)]
        row = {"rule": n, "sharpe": pf.sharpe(net[n]), "gross": pf.sharpe(r["gross"][first[n]:]), "dear": dear, "p": float(p[i]), "parts": parts,
               "drawdown": pf.drawdown(net[n]) if net[n].std() > 0 else 0.0, "turnover": r["turnover"],
               "corr": float(np.corrcoef(weeks(net[n]), weeks(base[n]))[0, 1]), "trend": pf.sharpe(base[n]), "pair": pf.sharpe(pair[n]),
               "p_more": float(more[i])}
        row["passed"] = bool(row["sharpe"] > 0 and row["p"] < 0.05 and sum(x > 0 for x in parts) >= 3 and dear > 0 and row["pair"] > row["trend"])
        table.append(row)
    full = lambda x, n: np.r_[np.full(first[n], np.nan), x]  # noqa: E731
    return table, {n: full(x, n) for n, x in net.items()}, full(base["hedgers"], "hedgers")


def same_week(m, c: Reports, first="1993-01-01", last="2003-12-31") -> dict:
    """{currency: (share of weeks in which speculators' net position and the rate moved the same way, R2, the share with the week
    after, R2)}: Klitgaard & Weir 2004 found 75% and 30-45%, and nothing in the week after."""
    date, out = (m.day - 1).astype("M8[ms]").astype(D), {}
    for j, name in enumerate(CONTRACTS):
        if KIND[j] != "currencies":
            continue
        k = m.name.tolist().index(name)
        i = np.flatnonzero((c.day >= np.datetime64(first)) & (c.day <= np.datetime64(last)) & np.isfinite(c.x[:, j, OPEN]))
        i = i[np.isfinite(m.price[np.searchsorted(date, c.day[i], side="right") - 1, k])]
        if len(i) < 200:
            continue
        rate = np.log(m.price[np.searchsorted(date, c.day[i], side="right") - 1, k])
        spec, move = np.diff(c.x[i, j, SPEC_L] - c.x[i, j, SPEC_S]), np.diff(rate)
        week = np.diff(c.day[i]).astype(int) <= 8
        now, after = week, week[:-1] & week[1:]
        pick = lambda a, b: (float(np.mean(np.sign(a) == np.sign(b))), float(np.corrcoef(a, b)[0, 1] ** 2))  # noqa: E731
        out[name] = pick(spec[now], move[now]) + pick(spec[:-1][after], move[1:][after])
    return out


def main():
    a = argparse.ArgumentParser(prog="python -m pradolab.xs.cot")
    a.add_argument("--root", required=True)
    a.add_argument("--coins", help="panel .npz with the coins")
    o = a.parse_args()
    m, c = pf._world(o.root, o.coins), load(o.root)
    g = pf.grid(m)
    for name, (hit, fit, hit1, fit1) in same_week(m, c).items():
        print(f"check {name}, 1993-2003: same week {hit:.0%} the same way, R2 {fit:.0%}; week after {hit1:.0%}, {fit1:.0%} (published 75%, 30-45%; none)")
    table, net, trend = judge(m, g, c)
    print(f"{'rule':10} {'net':>5} {'gross':>6} {'x2':>6} {'SPA p':>6} {'fall':>5} {'turn':>5}  {'quarters':23} {'corr':>5} {'trend':>5} {'pair':>5} {'p':>5}")
    for r in table:
        print(f"{r['rule']:10} {r['sharpe']:5.2f} {r['gross']:6.2f} {r['dear']:6.2f} {r['p']:6.3f} {r['drawdown']:5.0%} {r['turnover']:5.0f}  "
              f"{' '.join(f'{x:5.2f}' for x in r['parts'])} {r['corr']:5.2f} {r['trend']:5.2f} {r['pair']:5.2f} {r['p_more']:5.3f}"
              f"{'  PASSED' if r['passed'] else ''}")
    best = max(table, key=lambda r: r["sharpe"])
    print(f"{len(table)} trials: best {best['rule']} {best['sharpe']:.2f}, median {np.median([r['sharpe'] for r in table]):.2f}, "
          f"passed: {', '.join(r['rule'] for r in table if r['passed']) or 'none'}")
    atomic_write(os.path.join(o.root, "fundamentals", "returns-cot.npz"), lambda f: np.savez_compressed(
        f, day=(g.day - 1).astype("M8[ms]").astype(D), names=np.array(list(net)), net=np.column_stack(list(net.values())), trend=trend))


if __name__ == "__main__":
    main()
