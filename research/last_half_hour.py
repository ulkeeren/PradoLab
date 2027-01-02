r"""Does the last half hour of the US session go the way of the day, on Binance's perps, and is it worth trading? (TG-97, paper 19)

    python -m research.last_half_hour --root E:\tgdata --out E:\tgdata\xs\runs\lasthour-tg97 --coins E:\tgdata\xs\runs\micro-tg97\instruments.json
    needs: python -m pradolab.xs.dollar build, also --folder fine (1,000 bars a day; where it ends the 200 a day go on)

Baltussen, Da, Lammers, Martens 2021, "Hedging demand and market intraday momentum" (JFE 142): on 62 futures the return from yesterday's close to 30 minutes
before today's (ROD) has the sign of the last 30 minutes (LH): those who are short options and leveraged ETFs must trade with the day before the close. Two to
three days later it is given back. Sharpe 0.87 to 1.73 before costs, which are left out.
Groups, each at the close of its own market in New York: US stocks and ETFs 16:00, metals (gold 13:30, silver 13:25, copper, platinum, palladium about 13:00) and
energy 14:30 as in the paper's Table 1, and coins at 16:00: they have no close, but the ETFs on them do. Days on which New York is open until 16:00.
Fixed before the first run, 6 trials:
- `momentum` of each group: at 30 minutes before the close take the sign of ROD, from the prices known then, in at the next bar's close, out at the first bar after the
  close. All instruments with a price at most STALE old alike; coins while in the lab's universe.
- `reversal` of each group: after the close take the other side of LH for two trading days, half the capital each day, only changes of the position are paid.
- 7 bps a side, funding as settled. A trial passes with a net mean above 0 with p < 5% (stationary bootstrap) after Holm over the 6 AND above 0 at double costs.
Counted nowhere: the paper's regression LH = a + b ROD (t clustered by day); the same trade filled at the signal's own price, as in the paper; the trade at each of
the 48 half hours of the day as if the close were then, and for coins at weekends: is 16:00 special?; the days needed to prove the paper's size of the effect at
our noise (80% power at 5%).
No bonds, no currencies (Binance has had them for weeks), no foreign stocks (other closes): not tested.
"""
import argparse
import datetime
import glob
import json
import logging
import math
import os
from zoneinfo import ZoneInfo

import numpy as np

from pradolab.backtest.compare import paired
from pradolab.backtest.data import HOUR_MS
from pradolab.record.backfill import background
from pradolab.record.futures import load_funding
from pradolab.record.store import atomic_write
from pradolab.xs import dollar
from pradolab.xs.panel import EXCHANGE
from research.chain_models import holm

log = logging.getLogger("pradolab.lasthour")

NY, HALF, STALE, PER_SIDE, YEAR = ZoneInfo("America/New_York"), HOUR_MS // 2, HOUR_MS, 7e-4, 252
CLOSE = {"XAUUSDT": (13, 30), "XAGUSDT": (13, 25), "COPPERUSDT": (13, 0), "XPTUSDT": (13, 5), "XPDUSDT": (13, 0), "CLUSDT": (14, 30), "BZUSDT": (14, 30),
         "NATGASUSDT": (14, 30)}
FIRST = {"coins": "2021-01-01", "stocks": "2026-01-01", "commodities": "2025-12-15"}
PAPER_BPS = {"coins": 6.86e2 / YEAR, "stocks": 6.86e2 / YEAR, "commodities": 4.34e2 / YEAR}  # Table 6: a year's return of the trade, in bps a day
OWN = {"commodities": ("13:30", "14:30")}
MIN_DAYS = 40  # of an instrument


def shut(year: int) -> tuple[set, set]:
    """(days New York is closed, days it closes early), by the exchange's rules; known years ahead, but for one day of mourning in 2025."""
    D = datetime.date
    def nth(month, weekday, n):  # the n-th such weekday; n = 0: the last one of the month before
        d = D(year, month, 1)
        return d + datetime.timedelta((weekday - d.weekday()) % 7 + 7 * (n - 1))
    a, b, c = year % 19, year // 100, year % 100  # Easter (Butcher)
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    k = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * k) // 451
    easter = D(year, (h + k - 7 * m + 114) // 31, (h + k - 7 * m + 114) % 31 + 1)
    fixed = [D(year, 1, 1), D(year, 7, 4), D(year, 12, 25), *([D(year, 6, 19)] if year >= 2022 else [])]
    moved = {d + datetime.timedelta({5: -1, 6: 1}.get(d.weekday(), 0)) for d in fixed if not (d.month == 1 and d.weekday() == 5)}
    thanks = nth(11, 3, 4)
    off = moved | {nth(1, 0, 3), nth(2, 0, 3), easter - datetime.timedelta(2), nth(6, 0, 0), nth(9, 0, 1), thanks} | ({D(2025, 1, 9)} if year == 2025 else set())
    early = {thanks + datetime.timedelta(1), D(year, 7, 3), D(year, 12, 24)}
    return off, {d for d in early if d.weekday() < 5 and d not in off}


def trading_days(first: str, last: str) -> list[datetime.date]:
    a, b = datetime.date.fromisoformat(first), datetime.date.fromisoformat(last)
    off = {d for y in range(a.year, b.year + 1) for part in shut(y) for d in part}
    days = [a + datetime.timedelta(i) for i in range((b - a).days + 1)]
    return [d for d in days if d.weekday() < 5 and d not in off]


def month_end(month: str) -> str:
    return str((np.datetime64(month, "M") + np.timedelta64(1, "M")).astype("datetime64[D]") - np.timedelta64(1, "D"))


def at(days, hour: int, minute: int) -> np.ndarray:
    """New York's wall clock as milliseconds; summer time moves it."""
    return np.array([int(datetime.datetime(d.year, d.month, d.day, hour, minute, tzinfo=NY).timestamp()) * 1000 for d in days], np.int64)


def known(x, t) -> np.ndarray:
    """The last price at each time; NaN when it is older than STALE."""
    i = np.searchsorted(x["t"], t, "right") - 1
    return np.where((i >= 0) & (t - x["t"][np.maximum(i, 0)] <= STALE), x["p"][np.maximum(i, 0)], np.nan)


def after(x, t) -> tuple[np.ndarray, np.ndarray]:
    """(price, time) of the first bar that closes after each time; NaN when it takes longer than STALE."""
    i = np.minimum(np.searchsorted(x["t"], t, "right"), len(x["t"]) - 1)
    ok = (x["t"][i] > t) & (x["t"][i] - t <= STALE)
    return np.where(ok, x["p"][i], np.nan), x["t"][i]


def half_hour(x, close) -> dict:
    """[days] of one instrument at the closing times `close`: what was known 30 minutes before, and what a trade from there made."""
    before = close - HALF
    p, q = known(x, before), known(x, close)
    (a, ta), (b, tb) = after(x, before), after(x, close)
    with np.errstate(invalid="ignore"):
        rod = np.r_[np.nan, p[1:] / q[:-1] - 1]
        made = np.where(ta < close, b / a - 1, np.nan)
    ok = np.isfinite(rod + made) & (rod != 0)
    return {"rod": np.where(ok, rod, np.nan), "lh": np.where(ok, q / p - 1, np.nan), "made": np.where(ok, made, np.nan), "ta": ta, "tb": tb, "exit": b}


def funding_between(f, a, b) -> np.ndarray:
    if f is None:
        return np.zeros(len(a))
    total = np.r_[0.0, np.cumsum(f["rate"])]
    return total[np.searchsorted(f["ts"], b, "right")] - total[np.searchsorted(f["ts"], a, "right")]


def average(v) -> np.ndarray:
    """[days] the mean over the instruments that have one; NaN on days without any."""
    ok = np.isfinite(v)
    return np.where(ok.any(axis=1), np.nansum(v, axis=1) / np.maximum(ok.sum(axis=1), 1), np.nan)


def slope(x, y) -> tuple[float, float, float]:
    """(b, t clustered by day, R2) of y = a + b x over all [days x instruments]."""
    ok = np.isfinite(x + y)
    day = np.nonzero(ok)[0]
    u, v = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
    b = (u * v).sum() / (u * u).sum()
    score = np.bincount(day, u * (v - b * u))
    return float(b), float(b * (u * u).sum() / math.sqrt((score ** 2).sum())), float(1 - ((v - b * u) ** 2).sum() / (v ** 2).sum())


def tested(net, fees) -> dict:
    """Of a daily series in which NaN is a day without a trade."""
    k = np.isfinite(net)
    n = net[k]
    mean, t, p = paired(n, np.zeros(len(n)))
    sharpe = lambda v: float(v.mean() / v.std() * math.sqrt(YEAR)) if v.std() > 0 else 0.0  # noqa: E731
    return {"days": int(k.sum()), "net_bps": mean * 1e4, "t": t, "p": p, "sharpe": sharpe(n), "sharpe_double_costs": sharpe(n - fees[k]),
            "sharpe_before_costs": sharpe(n + fees[k]), "gross_bps": float((n + fees[k]).mean() * 1e4)}


def momentum(h: dict, paid, inside) -> dict:
    side = np.where(inside, np.sign(h["rod"]), np.nan)
    gross = average(side * h["made"] - side * paid)
    return tested(gross - 2 * PER_SIDE, np.full(len(gross), 2 * PER_SIDE))


def reversal(h: dict, funding, inside) -> dict:
    """Day d's position is half of minus the sign of LH of each of the last two closes, from the fill after close d to the one after close d + 1."""
    side = np.where(inside & np.isfinite(h["lh"] + h["exit"]), -np.sign(h["lh"]), 0.0)
    n = np.maximum((side != 0).sum(axis=1, keepdims=True), 1)
    w = side / n / 2
    w[1:] += side[:-1] / n[:-1] / 2
    r = np.full(w.shape, np.nan)
    r[:-1] = h["exit"][1:] / h["exit"][:-1] - 1 - funding[:-1]
    fees = PER_SIDE * np.abs(np.diff(w, axis=0, prepend=0)).sum(axis=1)
    held = ((w != 0).any(axis=1) | (fees > 0)) & np.isfinite(r).any(axis=1)
    return tested(np.where(held, np.nansum(w * r, axis=1) - fees, np.nan), fees)


def prices(root, symbols):
    """(symbol, its bars' closing times and prices): 1,000 a day, then 200 a day where those end."""
    for s in symbols:
        fine, coarse = (dollar.load(root, [s], folder=f).get(s) for f in ("fine", "dollar"))
        if coarse is None:
            continue
        end = fine["t_close"][-1] if fine is not None and len(fine["close"]) else 0
        k = coarse["t_close"] > end
        t, p = (coarse[c][k] if not end else np.r_[fine[c], coarse[c][k]] for c in ("t_close", "close"))
        yield s, {"t": t, "p": p}


def members(root, symbols, days) -> np.ndarray:
    """[days x coins] in the lab's universe at the midnight before."""
    path = sorted(f for f in os.listdir(os.path.join(root, "xs")) if f.startswith("panel-") and "top50" in f)[-1]
    with np.load(os.path.join(root, "xs", path)) as z:
        day, names, inside = z["day"], z["symbols"].tolist(), z["universe"]
    row = np.clip(np.searchsorted(day, at(days, 0, 0), "right") - 1, 0, len(day) - 1)
    return np.column_stack([inside[row, names.index(s)] if s in names else np.zeros(len(days), bool) for s in symbols])


def study(root, group: str, symbols, last: str) -> dict:
    days, tables, clocks, weekend, kept = trading_days(FIRST[group], last), [], [], [], []
    every = [datetime.date.fromisoformat(FIRST[group]) + datetime.timedelta(i) for i in range((days[-1] - days[0]).days)]
    off = [d for d in every if d.weekday() >= 5]
    grid = [at(days, h, m) for h in range(24) for m in (0, 30)]
    rates = load_funding(root, EXCHANGE, symbols)
    for s, x in prices(root, symbols):
        close = at(days, *CLOSE.get(s, (16, 0)))
        h = half_hour(x, close)
        if np.isfinite(h["made"]).sum() < MIN_DAYS:
            continue
        kept.append(s)
        h["paid"], h["funding"] = funding_between(rates.get(s), h["ta"], h["tb"]), np.r_[funding_between(rates.get(s), h["tb"][:-1], h["tb"][1:]), 0.0]
        tables.append(h)
        clocks.append(np.column_stack([np.sign(g["rod"]) * g["made"] for g in (half_hour(x, c) for c in grid)]))
        if group == "coins":
            g = half_hour(x, at(every, 16, 0))  # each day's close is 24 hours after the last one's
            weekend.append((np.sign(g["rod"]) * g["made"])[np.isin(every, off)])
    h = {k: np.column_stack([t[k] for t in tables]) for k in tables[0]}
    inside = members(root, kept, days) if group == "coins" else np.ones(h["rod"].shape, bool)
    masked = lambda v: np.where(inside, v, np.nan)  # noqa: E731
    m, r = momentum(h, h["paid"], inside), reversal(h, h["funding"], inside)
    b, t, r2 = slope(masked(h["rod"]), masked(h["lh"]))
    daily = average(masked(np.sign(h["rod"]) * h["made"]))
    sd, effect = np.nanstd(daily) * 1e4, PAPER_BPS[group]
    by_clock = []
    for i in range(48):
        v = average(masked(np.column_stack([c[:, i] for c in clocks])))
        v = v[np.isfinite(v)]
        by_clock.append({"close": f"{i // 2:02d}:{30 * (i % 2):02d}", "bps": float(v.mean() * 1e4), "t": float(v.mean() / v.std() * math.sqrt(len(v)))})
    signal_price = average(masked(np.sign(h["rod"]) * h["lh"]))
    year = np.array([d.year for d in days])
    out = {"group": group, "instruments": len(kept), "first": str(days[0]), "last": str(days[-1]), "momentum": m, "reversal": r,
           "slope": b, "slope_t": t, "r2": r2, "bps_at_signal_price": float(np.nanmean(signal_price) * 1e4), "sd_bps": float(sd), "paper_bps": effect,
           "days_needed": math.ceil((1.96 + 0.8416) ** 2 * (sd / effect) ** 2), "by_year": {int(y): float(np.nanmean(daily[year == y]) * 1e4) for y in np.unique(year)},
           "by_clock": by_clock, "symbols": kept}
    if weekend:
        v = average(np.column_stack(weekend))
        out["weekend_bps"], out["weekend_t"] = float(np.nanmean(v) * 1e4), float(np.nanmean(v) / np.nanstd(v) * math.sqrt(np.isfinite(v).sum()))
    return out


def run(root, out, coins) -> list[dict]:
    with open(os.path.join(root, "bars", "dollar", "kinds.json"), encoding="utf-8") as f:
        kinds = json.load(f)
    last = month_end(max(os.path.basename(f)[:7] for e in dollar.EXCHANGES for f in glob.glob(dollar.out_path(root, e, "*"))))
    stocks = sorted(s for s in dollar.names(root, dollar.TRADFI) if kinds.get(s) == "EQUITY")
    found = []
    for group, symbols in (("commodities", sorted(CLOSE)), ("stocks", stocks), ("coins", coins)):
        found.append(study(root, group, symbols, last))
        log.info("%s: %d instruments", group, found[-1]["instruments"])
    tests = [r[k] for r in found for k in ("momentum", "reversal")]
    for t, p in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"], t["passes"] = float(p), bool(t["net_bps"] > 0 and p < 0.05 and t["sharpe_double_costs"] > 0)
    atomic_write(os.path.join(out, "result.json"), lambda f: f.write(json.dumps(found, indent=1).encode()))
    return found


def show(found):
    for r in found:
        print(f"\n{r['group']}: {r['instruments']} instruments, {r['first']} to {r['last']}; LH on ROD {100 * r['slope']:+.2f}% (t {r['slope_t']:+.1f}, R2 {100 * r['r2']:.2f}%)")
        for k in ("momentum", "reversal"):
            t = r[k]
            print(f"  {k:9} {t['days']:5} days  before costs {t['gross_bps']:+6.1f} bps (Sharpe {t['sharpe_before_costs']:+.2f})  net {t['net_bps']:+6.1f} (Sharpe {t['sharpe']:+.2f}, "
                  f"double costs {t['sharpe_double_costs']:+.2f})  p {t['p']:.3f} Holm {t['p_holm']:.3f}" + "  PASSES" * t["passes"])
        order = sorted(r["by_clock"], key=lambda c: -c["bps"])
        own = ", ".join(f"{c['close']} ({c['bps']:+.1f} bps) is number {i + 1}" for i, c in enumerate(order) if c["close"] in OWN.get(r["group"], ("16:00",)))
        print(f"  at the signal's own price {r['bps_at_signal_price']:+.1f} bps; of 48 half hours {own}; best " + ", ".join(f"{c['close']} {c['bps']:+.1f} (t {c['t']:+.1f})" for c in order[:3])
              + "; worst " + ", ".join(f"{c['close']} {c['bps']:+.1f} (t {c['t']:+.1f})" for c in order[-2:]))
        print(f"  the paper's {r['paper_bps']:.1f} bps a day needs {r['days_needed']} days here (noise {r['sd_bps']:.0f} bps a day); by year " + " ".join(f"{y} {v:+.1f}" for y, v in r["by_year"].items())
              + (f"; weekends {r['weekend_bps']:+.1f} (t {r['weekend_t']:+.1f})" if "weekend_bps" in r else ""))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--coins", required=True)
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    background()
    os.makedirs(a.out, exist_ok=True)
    with open(a.coins) as f:
        show(run(a.root, a.out, json.load(f)["coins"]))


if __name__ == "__main__":
    main()
