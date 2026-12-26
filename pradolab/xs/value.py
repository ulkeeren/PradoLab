"""Value, carry and mood: monthly long-short books from official statistics on stocks, bonds, currencies and gold (TG-78).

    python -m pradolab.xs.value --root E:\\tgdata

The list of trials, their settings, the pass rule and the faults of the data were frozen in <root>/fundamentals/plan-value.md before
the first run; `books` is that list in code. The trading, costs and scaling are those of `portfolio.py`.

Sources, all in <root>/fundamentals/raw: BIS statistics (central bank rates, real effective exchange rates, consumer prices); Bank of
Canada commodity index; excess bond premium (Gilchrist & Zakrajsek, Federal Reserve); economic policy uncertainty (Baker, Bloom &
Davis); geopolitical risk (Caldara & Iacoviello); first releases of US inflation (Philadelphia Fed); World Bank Pink Sheet (CC BY 4.0).
The last two are used for checks only, the World Bank's because its prices are monthly averages nobody could trade at.

A number is used only when it was out: `known(series, month, lag)`. What was revised later is still today's version.

Of 11 trials three passed: the currency books `fx_cvm` (net Sharpe 0.60 since 1973) and `fx_ratechange` (0.55), and `all` (0.59), which
holds both. Read them with this in mind: a central bank rate stands in for the rate of a currency forward, and with the same weights
`fx_cvm` loses on the spot changes alone, so its whole gain is interest at that stand-in rate. Half a point a year worse on both sides
costs 0.13 to 0.19 of Sharpe. `fx_ratechange` makes 0.37 on spot alone. Switching on policy uncertainty or geopolitical risk lost money in all four parts.
"""
import argparse
import csv
import io
import math
import os
import re
import struct
import zipfile
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import rankdata

from ..backtest.reality import reality_check
from ..macro.sources import parse_xlsx, philly_first
from ..record.store import atomic_write
from . import markets as mk
from . import portfolio as pf
from .panel import DAY_MS

AREA = {"USD": "US", "EUR": "XM", "JPY": "JP", "GBP": "GB", "CHF": "CH", "CAD": "CA", "AUD": "AU", "NZD": "NZ", "SEK": "SE", "NOK": "NO",
        "BRL": "BR", "MXN": "MX", "ZAR": "ZA", "KRW": "KR", "THB": "TH"}
BROAD = ("BRL", "ZAR", "THB")  # not in the narrow index, which starts in 1964; the broad one starts in 1994
EXPORTERS = ("AUD", "CAD", "NZD", "NOK", "ZAR", "BRL")
MIXED = ("fx_cvm", "fx_ratechange", "fx_commodity", "bond_value", "ebp", "epu", "gpr")  # what `all` holds


@dataclass(frozen=True)
class Facts:
    """Monthly series are (months since January 1970, values), daily ones (midnight that ends the date in ms, values)."""
    rate: dict  # {currency: daily, per cent a year}
    real: dict  # {currency: monthly real effective rate}
    cpi: tuple  # monthly, US consumer prices, not seasonally adjusted: such an index is not revised
    ebp: tuple  # monthly
    epu: tuple  # monthly means of a daily index
    gpr: tuple  # monthly means of a daily index
    commodity: tuple  # daily steps of a weekly index


# ---- reading


def _month(dates) -> np.ndarray:
    return np.array(dates, dtype="M8[M]").astype(int)


def _bis(path: str, at: int, want: dict) -> dict:
    """{want[key]: (times, values)} from a flat BIS file: column `at` is the time, the next one the value, and the key is the codes
    of the columns from the fourth up to it."""
    got = {k: ([], []) for k in want.values()}
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        for line in f:
            x = line.split(b",", at + 2)
            to = want.get(b" ".join(v.partition(b":")[0].strip(b'" ') for v in x[3:at]).decode("latin1"))
            if to and x[at + 1] not in (b"", b"NaN"):
                got[to][0].append(x[at].decode())
                got[to][1].append(float(x[at + 1]))
    if empty := [k for k, v in got.items() if not v[0]]:
        raise ValueError(f"{path}: nothing for {empty}")
    if late := [k for k, (t, _) in got.items() if t != sorted(t)]:
        raise ValueError(f"{path}: {late} not in order of time")
    return {k: (t, np.array(v)) for k, (t, v) in got.items()}


def _workbook(body: bytes) -> bytes:
    """The Workbook stream of an old .xls file (sectors of 512 bytes, fewer than 110 of them for the allocation table)."""
    def sector(i):
        return body[512 * (i + 1):512 * (i + 2)]
    fat = [n for i in struct.unpack_from("<109i", body, 76) if i >= 0 for n in struct.unpack("<128i", sector(i))]

    def chain(i):
        out = []
        while i >= 0:
            out.append(sector(i))
            i = fat[i]
        return b"".join(out)
    folder = chain(struct.unpack_from("<i", body, 48)[0])
    for k in range(0, len(folder), 128):
        if folder[k:k + 16] == "Workbook".encode("utf-16le"):
            start, size = struct.unpack_from("<iI", folder, k + 116)
            return chain(start)[:size]
    raise ValueError("no Workbook stream")


def _column(book: bytes, column: int) -> dict:
    """{row: number} of the floating-point cells of one column."""
    at, out = 0, {}
    while at < len(book):
        kind, size = struct.unpack_from("<HH", book, at)
        if kind == 0x0203:
            row, col, _, v = struct.unpack_from("<HHHd", book, at + 4)
            if col == column:
                out[row] = v
        at += 4 + size
    return out


def _gpr(path: str) -> tuple:
    """(dates, index) of the daily file: the third column, one row a day from 1 January 1985, the dates being text."""
    with open(path, "rb") as f:
        book = _workbook(f.read())
    got = _column(book, 2)
    day = np.datetime64("1984-12-31") + np.array(sorted(got))
    v = np.array([got[r] for r in sorted(got)])
    base = v[day <= np.datetime64("2019-12-31")].mean()
    if abs(base - 100) > 1 or str(day[-1]).replace("-", "").encode("utf-16le") not in book:
        raise ValueError(f"{path}: not the layout it had (1985-2019 averages {base:.1f} instead of 100, last day {day[-1]})")
    return day, v


def _means(day, v) -> tuple:
    """Monthly means of a daily series."""
    month, to = np.unique(np.asarray(day, dtype="M8[M]").astype(int), return_inverse=True)
    return month, np.bincount(to, v) / np.bincount(to)


def load(raw: str) -> Facts:
    path = lambda name: os.path.join(raw, name)  # noqa: E731
    rate = _bis(path("WS_CBPOL_csv_flat.zip"), 5, {f"D {a}": c for c, a in AREA.items()})
    real = _bis(path("WS_EER_csv_flat.zip"), 7, {f"M R {'B' if c in BROAD else 'N'} {a}": c for c, a in AREA.items()})
    cpi = _bis(path("WS_LONG_CPI_csv_flat.zip"), 7, {"M US 628 2010 = 100": "US"})["US"]
    with open(path("ebp_csv.csv"), encoding="utf-8", newline="") as f:
        ebp = [(x["date"][:7], float(x["ebp"])) for x in csv.DictReader(f)]
    with open(path("All_Daily_Policy_Data.csv"), encoding="utf-8", newline="") as f:
        epu = [(f"{int(x['year'])}-{int(x['month']):02d}-{int(x['day']):02d}", float(x["daily_policy_index"])) for x in csv.DictReader(f)]
    with open(path("BCPI_WEEKLY.csv"), encoding="utf-8", newline="") as f:
        bcpi = [(x[0], float(x[1])) for x in csv.reader(f) if len(x) > 1 and re.fullmatch(r"\d{4}-\d\d-\d\d", x[0]) and x[1]]
    return Facts({k: (mk._ends(t), v) for k, (t, v) in rate.items()}, {k: (_month(t), v) for k, (t, v) in real.items()},
                 (_month(cpi[0]), cpi[1]), (_month([d for d, _ in ebp]), np.array([v for _, v in ebp])),
                 _means([d for d, _ in epu], np.array([v for _, v in epu])), _means(*_gpr(path("data_gpr_daily_recent.xls"))),
                 (mk._ends([d for d, _ in bcpi]), np.array([v for _, v in bcpi])))


# ---- what was known


def stair(series, at) -> np.ndarray:
    """The last value of a daily series at the times `at`, NaN before the first."""
    i = np.searchsorted(series[0], at, "right") - 1
    return np.where(i >= 0, series[1][np.maximum(i, 0)], np.nan)


def known(series, month, lag: int) -> np.ndarray:
    """The value for `lag` months before each `month`; if that one was never published, one of up to two months earlier."""
    want = np.asarray(month) - lag
    i = np.searchsorted(series[0], want, "right") - 1
    return np.where((i >= 0) & (want - series[0][np.maximum(i, 0)] <= 2), series[1][np.maximum(i, 0)], np.nan)


def honest(m: mk.Markets, rate: dict) -> mk.Markets:
    """`m` with what a holder of a currency earns: the spot change and the difference between the two central bank rates in force
    since the day before. A currency starts when it has a rate."""
    r, price = m.r.copy(), m.price.copy()
    years = np.diff(m.day) / (365 * DAY_MS)
    for j in np.flatnonzero(m.kind == "currencies"):
        more = (stair(rate[str(m.name[j])], m.day) - stair(rate["USD"], m.day)) / 100
        price[:, j] *= np.exp(np.r_[0, np.cumsum(np.nan_to_num(more[:-1]) * years)])
        price[~np.isfinite(more), j] = np.nan
        traded = np.isfinite(m.r[:, j])
        traded[np.argmax(np.isfinite(m.price[:, j]))] = True  # the first price has no return yet
        at = np.flatnonzero(traded & np.isfinite(price[:, j]))
        r[:, j] = np.nan
        r[at[1:], j] = price[at[1:], j] / price[at[:-1], j] - 1
    return replace(m, r=r, price=price)


# ---- the trials


def high(v, least: int) -> np.ndarray:
    """[n] 1 where a value is above the median of all so far, itself included, else -1; 0 before there are `least` of them."""
    out = np.zeros(len(v))
    for k in np.flatnonzero(np.isfinite(v)):
        seen = v[:k + 1][np.isfinite(v[:k + 1])]
        if len(seen) >= least:
            out[k] = 1 if v[k] > np.median(seen) else -1
    return out


def ranked(score) -> np.ndarray:
    """[months x M] weights by rank, the longs adding up to a half and the shorts to minus a half; nothing with under 4 markets."""
    out = np.zeros(score.shape)
    for k, s in enumerate(score):
        i = np.flatnonzero(np.isfinite(s))
        w = rankdata(s[i]) - (len(i) + 1) / 2
        if len(i) >= 4 and w.any():
            out[k, i] = w / np.abs(w).sum()
    return out


def sized(g: pf.Grid, rows, raw) -> np.ndarray:
    """`raw` weights scaled to the volatility target, as `portfolio.decide` does."""
    x, out = np.nan_to_num(g.x), np.zeros(raw.shape)
    for k, t in enumerate(rows):
        vol = (x[t - pf.FAST + 1:t + 1] @ raw[k]).std() * math.sqrt(pf.YEAR)
        if vol > 0:
            out[k] = raw[k] * min(pf.TARGET / vol, pf.MOST / np.abs(raw[k]).sum())
    return out


def books(m: mk.Markets, g: pf.Grid, f: Facts) -> tuple[np.ndarray, dict]:
    """(rows, {trial: [months x M] weights}): `m` and `g` with honest currencies, a decision at the end of each month."""
    rows, name = g.ends[g.ends >= pf.YEAR], m.name.tolist()
    now, month = g.day[rows], (g.day[rows] - 1).astype("M8[ms]").astype("M8[M]").astype(int)
    alive = pf.sides(replace(m, kind=np.full(len(name), "stocks")), g, "hold", look=pf.FAST)[rows] > 0
    fx = m.kind == "currencies"
    vol = np.array([np.nan_to_num(g.x[t - pf.FAST + 1:t + 1]).std(axis=0) for t in rows])

    def each(fn):
        """[months x M] fn(currency), NaN where it cannot be held."""
        out = np.full(alive.shape, np.nan)
        for j in np.flatnonzero(fx):
            out[:, j] = fn(j, str(m.name[j]))
        return np.where(alive, out, np.nan)

    def cheap(j, c):
        past = np.array([known(f.real[c], month, lag) for lag in range(54, 67)]).mean(axis=0)
        return np.log(past / known(f.real[c], month, 2))

    raw = {"fx_carry": ranked(each(lambda j, c: stair(f.rate[c], now - DAY_MS))),
           "fx_value": ranked(each(cheap)),
           "fx_ratechange": ranked(each(lambda j, c: stair(f.rate[c], now - DAY_MS) - stair(f.rate[c], now - 366 * DAY_MS)))}
    trend = ranked(each(lambda j, c: g.price[rows - 21, j] / g.price[rows - pf.YEAR, j]))
    raw["fx_cvm"] = (raw["fx_carry"] + raw["fx_value"] + trend) / 3

    up = np.sign(stair(f.commodity, now - 7 * DAY_MS) - stair(f.commodity, now - 371 * DAY_MS))
    sell, buy = (fx & (np.isin(m.name, EXPORTERS) == k) & alive for k in (False, True))
    n, k = sell.sum(axis=1, keepdims=True), buy.sum(axis=1, keepdims=True)
    raw["fx_commodity"] = np.where((n > 0) & (k > 0) & (n + k >= 4), np.nan_to_num(up)[:, None], 0) * (
        buy / np.maximum(k, 1) - sell / np.maximum(n, 1)) / 2

    prices = np.log(known(f.cpi, month, 1) / known(f.cpi, month, 13))
    last = np.searchsorted(m.day, now, "right") - 1
    seen = np.maximum.accumulate(np.where(np.isfinite(m.curve[:, 0]), np.arange(len(m.day)), -1))[last]
    raw["bond_value"] = np.zeros(alive.shape)
    for j in np.flatnonzero(m.kind == "bonds"):
        there = alive[:, j] & (seen >= 0)
        s = high(np.where(there, mk.zero(m.curve[seen], int(name[j].partition("-")[0])) - prices, np.nan), 120)
        raw["bond_value"][:, j] = s / np.maximum(vol[:, j], 1e-9)

    def switch(series, lag, other):
        """High: short US stocks and long `other` at equal risk; low: the other way round."""
        a, b = name.index("US stocks"), name.index(other)
        out, s = np.zeros(alive.shape), high(known(series, month, lag), 60) * (alive[:, a] & alive[:, b])
        out[:, a], out[:, b] = -s / np.maximum(vol[:, a], 1e-9), s / np.maximum(vol[:, b], 1e-9)
        return out

    raw |= {"ebp": switch(f.ebp, 2, "10-year bond"), "epu": switch(f.epu, 1, "10-year bond"), "gpr": switch(f.gpr, 1, "10-year bond"),
            "gpr_gold": switch(f.gpr, 1, "Gold")}
    out = {k: sized(g, rows, w) for k, w in raw.items()}
    out["all"] = sized(g, rows, sum(out[k] for k in MIXED) / len(MIXED))
    return rows, out


# ---- the verdict


def first_day(rows, w) -> int:
    """The first row on which a book earns something: two after the first decision."""
    return int(rows[np.flatnonzero(np.abs(w).sum(axis=1))[0]]) + 2


def judge(m, g: pf.Grid, rows, weights: dict, base) -> tuple[list[dict], np.ndarray]:
    """(table, [T x trials] net returns, NaN before a trial starts); `base` [T]: net returns of the trend book."""
    unit = lambda x: x / x.std()  # noqa: E731
    start = {n: first_day(rows, w) for n, w in weights.items()}
    runs = {n: pf.trade(m, g, rows, w) for n, w in weights.items()}
    all_ = np.full((len(g.day), len(runs)), np.nan)
    for i, (n, run) in enumerate(runs.items()):
        all_[start[n]:, i] = pf.net(run)[start[n]:]
    even = np.nan_to_num(all_ / np.nanstd(all_, axis=0))[min(start.values()):]  # zeros before a start leave its t-value as it is
    p = reality_check(even[len(even) % 5:].reshape(-1, 5, len(runs)).sum(axis=1))["p_adj"]
    table = []
    for i, (n, run) in enumerate(runs.items()):
        x, trend = all_[start[n]:, i], base[start[n]:]
        week = lambda v: v[len(v) % 5:].reshape(-1, 5).sum(axis=1)  # noqa: E731
        row = {"trial": n, "start": start[n], "sharpe": pf.sharpe(x), "dear": pf.sharpe(pf.net(run, times=2, borrow=0.006)[start[n]:]),
               "drawdown": pf.drawdown(x), "exposure": float(np.abs(weights[n]).sum(axis=1)[np.abs(weights[n]).any(axis=1)].mean()),
               "turnover": run["turnover"] * (len(g.day) - rows[0]) / (len(g.day) - start[n]), "p": float(p[i]),
               "parts": [pf.sharpe(v) for v in np.array_split(x, 4)], "corr": float(np.corrcoef(week(x), week(trend))[0, 1]),
               "trend": pf.sharpe(trend), "pair": pf.sharpe(unit(x) + unit(trend))}
        row["passed"] = bool(row["p"] < 0.05 and sum(v > 0 for v in row["parts"]) >= 3 and row["dear"] > 0 and row["pair"] > row["trend"])
        table.append(row)
    return table, all_


def trend_book(m, g: pf.Grid) -> np.ndarray:
    """[T] net returns of the 12-month trend rule on stocks, bonds and currencies, risk equal between and inside the kinds."""
    side = pf.sides(m, g, "trend", ("stocks", "bonds", "currencies"))
    start = int(np.flatnonzero(np.isfinite(g.x[:, m.kind == "bonds"]).any(axis=1))[0]) + pf.LOOK
    return pf.net(pf.trade(m, g, *pf.decide(m, g, side, pf.PLAIN["kinds ivol"], start)))


# ---- shown, not trials


def _gold_means(path: str) -> tuple:
    """Monthly average gold prices of the World Bank's file, whose sheet "Monthly Prices" is the second."""
    body = io.BytesIO()
    with zipfile.ZipFile(path) as z, zipfile.ZipFile(body, "w") as one:
        for a, b in (("xl/sharedStrings.xml",) * 2, ("xl/worksheets/sheet2.xml", "xl/worksheets/sheet1.xml")):
            one.writestr(b, z.read(a))
    rows = parse_xlsx(body.getvalue())
    column = next(c for r in rows[:6] for c, v in r.items() if v == "Gold")
    got = [(r["A"].replace("M", "-"), float(r[column])) for r in rows if re.fullmatch(r"\d{4}M\d\d", r.get("A", "")) and column in r]
    return _month([d for d, _ in got]), np.array([v for _, v in got])


def checks(root: str, m, g, f: Facts, rows, weights, all_) -> None:
    raw, name = os.path.join(root, "fundamentals", "raw"), m.name.tolist()
    day = (g.day - 1).astype("M8[ms]").astype("M8[D]")
    i = list(weights).index("fx_carry")
    seen = (day >= np.datetime64("1983-11-01")) & (day <= np.datetime64("2009-12-31"))
    gross = pf.trade(m, g, rows, weights["fx_carry"])["gross"]
    print(f"currency carry, Nov 1983 to 2009: {pf.sharpe(all_[seen, i]):.2f} after costs, {pf.sharpe(gross[seen]):.2f} before (Lustig et al. 0.54 "
          f"after spreads); since 2010: {pf.sharpe(all_[day > np.datetime64('2009-12-31'), i]):.2f}")

    d, factors = mk._french(os.path.join(root, "markets", "raw", mk.FACTORS))
    late = d >= mk._ends(["1954-07-01"])[0]
    month = (d[late] - 1).astype("M8[ms]").astype("M8[D]")
    _, bill = _means(month, factors["RF"][late] * 252 * 100)
    of, policy = _means(month, stair(f.rate["USD"], d[late]))
    gap = policy - bill
    for a, b in ((1954, 1984), (1985, 2007), (2008, 2026)):
        on = (of >= (a - 1970) * 12) & (of < (b - 1969) * 12)
        print(f"US central bank rate less the one-month bill, {a}-{b}: {gap[on].mean():+.2f} points on average, {np.abs(gap[on]).mean():.2f} off")

    with open(os.path.join(raw, "pcpi_first_second_third.xlsx"), "rb") as fh:
        first = philly_first(fh.read(), True)
    mm = np.array([first[k] for k in sorted(first)])
    at = _month(sorted(first))
    year = np.array([(np.prod(1 + mm[k - 11:k + 1] / 100) - 1) * 100 for k in range(11, len(mm)) if at[k] - at[k - 11] == 11])
    when = np.array([at[k] for k in range(11, len(mm)) if at[k] - at[k - 11] == 11])
    ours = (known(f.cpi, when, 0) / known(f.cpi, when, 12) - 1) * 100
    print(f"US inflation over 12 months against 12 first releases, {len(year)} months: {np.nanmean(np.abs(ours - year)):.2f} points off on average")

    a, b = name.index("US stocks"), name.index("Gold")
    on = np.flatnonzero(np.abs(weights["gpr_gold"]).any(axis=1))
    hold = np.zeros((len(on), len(name)))
    hold[:, a], hold[:, b] = weights["gpr_gold"][on, a] > 0, weights["gpr_gold"][on, b] > 0
    lo = int(rows[on[0]]) + 2
    x = pf.net(pf.trade(m, g, rows[on], hold))[lo:]
    print(f"gold after a high month of geopolitical risk, stocks after a low one, {day[lo]} to {day[-1]}: gold in {hold[:, b].mean():.0%} of "
          f"{len(on)} months; Sharpe {pf.sharpe(x):.2f}, stocks {pf.sharpe(np.nan_to_num(g.x[lo:, a])):.2f}, gold "
          f"{pf.sharpe(np.nan_to_num(g.x[lo:, b])):.2f}; standard error of a Sharpe over {len(x) / pf.YEAR:.1f} years: {math.sqrt(pf.YEAR / len(x)):.2f}")

    gold, stock = _gold_means(os.path.join(raw, "CMO-Historical-Data-Monthly.xlsx")), _means(day, np.nan_to_num(g.price[:, a]))
    t = np.arange((1985 - 1970) * 12 + 1, gold[0][-1] - 1)
    s = high(known(f.gpr, t, 1), 60)
    cash = known(_means((f.rate["USD"][0] - 1).astype("M8[ms]"), f.rate["USD"][1]), t, -1) / 1200
    made = {k: known(v, t, -2) / known(v, t, -1) - 1 for k, v in (("gold", gold), ("stocks", stock))}
    made["gold"] = made["gold"] - cash
    for label, on in (("to July 2020", (s != 0) & (t < _month(["2020-08"])[0])), ("to today", s != 0)):
        turn = np.where(s > 0, made["gold"], made["stocks"])[on]
        y = lambda v: v.mean() / v.std() * math.sqrt(12)  # noqa: E731
        print(f"  on monthly averages from 1990 {label} (information, not tradable): {y(turn):.2f}, stocks {y(made['stocks'][on]):.2f}, gold "
              f"{y(made['gold'][on]):.2f}; gold less stocks {(made['gold'] - made['stocks'])[on & (s > 0)].mean():+.2%} a month after a high one, "
              f"{(made['gold'] - made['stocks'])[on & (s < 0)].mean():+.2%} after a low one")


def main():
    a = argparse.ArgumentParser(prog="python -m pradolab.xs.value")
    a.add_argument("--root", required=True)
    root = a.parse_args().root
    f, spot = load(os.path.join(root, "fundamentals", "raw")), mk.load(root)
    m = honest(spot, f.rate)
    g = pf.grid(m)
    rows, weights = books(m, g, f)
    base = trend_book(m, g)
    table, all_ = judge(m, g, rows, weights, base)
    day = (g.day - 1).astype("M8[ms]").astype("M8[D]")
    late = int(np.flatnonzero(day >= np.datetime64("1962-06-30"))[0])
    print(f"trend book since {day[late]}: {pf.sharpe(base[late:]):.2f} with the interest of currencies, "
          f"{pf.sharpe(trend_book(spot, pf.grid(spot))[late:]):.2f} without\n")
    print(f"{'trial':<14}{'from':>8}{'Sharpe':>8}{'dear':>7}{'fall':>7}{'gross':>7}{'turnover':>9}{'four parts':>26}{'p':>8}{'corr':>7}{'trend':>7}{'pair':>7}")
    for v in sorted(table, key=lambda v: -v["sharpe"]):
        print(f"{v['trial']:<14}{str(day[v['start']])[:7]:>8}{v['sharpe']:>8.2f}{v['dear']:>7.2f}{v['drawdown']:>7.0%}{v['exposure']:>7.1f}"
              f"{v['turnover']:>9.1f}  " + "".join(f"{q:>+6.2f}" for q in v["parts"]) + f"{v['p']:>8.4f}{v['corr']:>+7.2f}{v['trend']:>7.2f}"
              f"{v['pair']:>7.2f}" + ("  PASSED" if v["passed"] else ""))
    print(f"\n{len(table)} trials, median Sharpe {np.median([v['sharpe'] for v in table]):.2f}\n")
    checks(root, m, g, f, rows, weights, all_)
    atomic_write(os.path.join(root, "fundamentals", "returns-value.npz"), lambda fh: np.savez_compressed(
        fh, day=g.day, date=day.astype(str), name=np.array(list(weights)), net=all_, trend=base))


if __name__ == "__main__":
    main()
