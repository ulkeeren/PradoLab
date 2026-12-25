"""One bench for every way to see a turn of the market: how early, how often wrong, and what it earns, on all markets (TG-76).

A method is a function of one market's closes: `fn(c, r) -> [T]`, the exposure it wants after each close between -1
(bearish) and 1 (bullish), 0 for neutral. `c` are the closes of the days the market was open, `r` the daily returns less
financing. A method with `sizes=True` does not name a direction: its answer (0 to 1) scales the position of the yardstick
instead. A method that looks at several markets at once has `whole=True`: `fn(m) -> [T x M]` on the rows of the panel. NaN
means "I do not know" (too early, or a market it is not made for): there the yardstick stands in for it, so that a method is
judged only on what it says itself.

The yardstick is the simplest rule known to work in many markets, `trend12`: long after a year of gains, short after a year
of losses (Moskowitz, Ooi & Pedersen, "Time Series Momentum", 2012). A new method has to beat it, not zero.

What is measured, the same for all:
- `caught` (`caught12`: the yardstick on the same phases): over a bull or bear phase dated afterwards (phases.swings,
  thresholds of each market), the part of its move that the exposure earned: 1 is perfect, -1 always wrong, 0 a coin that is
  flipped every day or no position. Being late, missing a phase and false alarms all lower it, so nothing is gained by
  flipping often.
- `delay`: closes from the turn until the exposure has the right sign ten times in a row (ours), the median over the phases;
  a phase that ends before counts as endless. `flips`: changes of sign per year.
- money: exposure x 10% / the market's volatility (at most 2), decided at a close and traded at the NEXT close (the closes of
  different markets are hours apart, and nobody trades at the price that made the signal), less `COST` per side. Markets of
  a kind in equal parts, then the kinds in equal parts, added up by week, because coins trade on Sundays and stocks do not.

`passed` was fixed before the first run. A method passes if its gain over the yardstick has p < 5% after counting every
method that was tried (Hansen's SPA test on the differences, stepwise after Romano & Wolf), is above zero in at least three
of the kinds of market and in both halves of the history. `candidate`: the same with the p-value of the method alone. Most methods come from papers that
saw parts of this history, so even a pass is a reason for a paper account, not for money.
"""
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..backtest.reality import reality_check
from . import phases

WEEK_MS = 7 * 86_400_000
WEEKS = 365.25 / 7
COST = {"stocks": 2.0, "bonds": 1.0, "currencies": 1.0, "gold": 2.0, "coins": 7.0}  # bp a side (ours; dearer before 1990)
TARGET, MOST, STEADY = 0.10, 2.0, 10


@dataclass(frozen=True)
class Method:
    fn: Callable
    source: str = ""
    sizes: bool = False
    whole: bool = False


def closes_of(m, i: int) -> tuple[np.ndarray, np.ndarray]:
    """(rows, closes) of the days market i was open; the closes start at the one before its first return."""
    rows = np.flatnonzero(np.isfinite(m.r[:, i]))
    return rows, np.r_[1.0, np.cumprod(1 + m.r[rows, i])]


def exposures(m, method: Method) -> list[np.ndarray]:
    """What the method wants after each open day of each market."""
    if method.whole:
        x = method.fn(m)
        return [x[closes_of(m, i)[0], i] for i in range(len(m.name))]
    out = []
    for i in range(len(m.name)):
        rows, c = closes_of(m, i)
        out.append(np.asarray(method.fn(c[1:], m.r[rows, i]), dtype=float))
    return out


def volatility(r, com: float = 60.0) -> np.ndarray:
    """Volatility per open day, EWMA of squared returns, known at each close; NaN for the first 30."""
    a, var, out = 1 / (1 + com), float(np.mean(r[:30] ** 2)), np.full(len(r), np.nan)
    for t in range(30, len(r)):
        var = (1 - a) * var + a * r[t] ** 2
        out[t] = math.sqrt(var)
    return out


def trend12(c, r) -> np.ndarray:
    """1 or -1 by the sign of the last 252 open days."""
    out = np.full(len(c), np.nan)
    out[252:] = np.sign(c[252:] / c[:-252] - 1)
    return out


def weekly(m, wanted: list[np.ndarray]) -> np.ndarray:
    """[W x M] net returns per calendar week of the positions, NaN in weeks before a market has a volatility."""
    week = (m.day // WEEK_MS).astype(int)
    out = np.full((week[-1] - week[0] + 1, len(m.name)), np.nan)
    for i, x in enumerate(wanted):
        rows = np.flatnonzero(np.isfinite(m.r[:, i]))
        r, per_year = m.r[rows, i], len(rows) / (m.day[rows[-1]] - m.day[rows[0]]) * 86_400_000 * 365.25
        vol = volatility(r)
        size = np.nan_to_num(x) * np.minimum(TARGET / np.maximum(vol * math.sqrt(per_year), 1e-9), MOST)
        held = np.r_[0.0, 0.0, np.nan_to_num(size)[:-2]]  # close t decides, close t + 1 trades, t + 2 is the first return
        net = held * r - np.abs(np.diff(held, prepend=0.0)) * COST[m.kind[i]] / 1e4
        live = np.flatnonzero(np.isfinite(vol))[2:]
        w = week[rows[live]] - week[0]
        out[w[0]:w[-1] + 1, i] = np.bincount(w - w[0], net[live])
    return out


def together(m, by_market) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """([W] all kinds in equal parts, {kind: [W]}); a kind is NaN before its first market."""
    kinds = {}
    for k in dict.fromkeys(m.kind):
        x = by_market[:, [i for i, v in enumerate(m.kind) if v == k]]
        n = np.isfinite(x).sum(axis=1)
        kinds[k] = np.where(n > 0, np.nansum(x, axis=1) / np.maximum(n, 1), np.nan)
    x = np.column_stack(list(kinds.values()))
    n = np.isfinite(x).sum(axis=1)
    return np.nansum(x, axis=1) / np.maximum(n, 1), kinds


def sharpe(x) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std() * math.sqrt(WEEKS)) if len(x) > 1 and x.std() > 0 else 0.0


def turns(x, c, up: float, down: float) -> dict:
    """How the exposures `x` lived through the phases of the closes `c`: a list per phase of sign, caught and delay. The first
    phase began before the data and the last one is not over: both are left out, and so is one in which `x` begins with NaN."""
    dated = phases.swings(c, up, down)[1]
    run = phases.episodes(dated)
    move, x = np.diff(np.log(c), prepend=np.nan), np.r_[np.nan, np.asarray(x, dtype=float)[:-1]]  # held into close t, for free
    got = {"sign": [], "caught": [], "delay": []}
    for k in range(1, run.max()):
        rows = np.flatnonzero(run == k)
        if np.isnan(x[rows[0]]):
            continue
        g = dated[rows[0]]
        right = np.sign(np.nan_to_num(x[rows])) == g
        steady = np.flatnonzero(np.convolve(right, np.ones(STEADY), "valid") == STEADY) if len(rows) >= STEADY else []
        got["sign"].append(g)
        got["caught"].append(float(np.nansum(x[rows] * move[rows]) / abs(np.nansum(move[rows]))))
        got["delay"].append(float(steady[0]) if len(steady) else math.inf)
    return got


def run(m, methods: dict[str, Method], limits, wanted: dict | None = None) -> tuple[list[dict], np.ndarray]:
    """(a row for each method, [W x K] weekly returns of all markets together). `limits(m)` gives the (up, down) that date the
    phases of each market; `wanted` holds the `exposures` of methods that were worked out before. The yardstick and a constant long position come first."""
    methods = {"trend12": Method(trend12, "Moskowitz, Ooi & Pedersen 2012"), "hold": Method(lambda c, r: np.ones(len(c)))} | methods
    up, down = limits(m)
    base = exposures(m, methods["trend12"])

    def lived(x):
        seen = {"sign": [], "caught": [], "delay": []}
        for i, v in enumerate(x):
            for k, more in turns(np.r_[np.nan, v], closes_of(m, i)[1], up[i], down[i]).items():
                seen[k].append(more)
        return seen

    plain = lived(base)
    rows, book = [], []
    for name, method in methods.items():
        x = (wanted or {}).get(name) or exposures(m, method)
        if method.sizes:
            x = [a * b for a, b in zip(x, base)]
        seen, flips, days = lived(x), 0, 0
        for v in x:
            s = np.sign(v[np.isfinite(v)])
            flips, days = flips + int(np.sum(s[1:] != s[:-1])), days + len(s)
        all_, kinds = together(m, weekly(m, [np.where(np.isfinite(a), a, b) for a, b in zip(x, base)]))
        sign, caught, delay = (np.array([v for part in seen[k] for v in part]) for k in ("sign", "caught", "delay"))
        late = float(np.median(delay)) if len(delay) else math.nan
        same = [v for a, b in zip(seen["sign"], plain["caught"]) for v in (b[len(b) - len(a):] if a else [])]
        rows.append({"method": name, "source": method.source, "sizes": method.sizes, "phases": len(sign), "speaks": days,
                     "caught": float(caught.mean()), "caught12": float(np.mean(same)),
                     "caught_bull": float(caught[sign > 0].mean()), "caught_bear": float(caught[sign < 0].mean()), "delay": late if math.isfinite(late) else None,
                     "missed": float(np.mean(np.isinf(delay))), "flips": 252 * flips / days,
                     "sharpe": sharpe(all_), "kinds": {k: sharpe(v) for k, v in kinds.items()}})
        book.append((all_, kinds))
    return judge(rows, book), np.column_stack([b[0] for b in book])


def judge(rows: list[dict], book: list) -> list[dict]:
    """Adds the gain over the yardstick, its p-value alone and after counting all methods, and `passed` / `candidate`."""
    base, base_kinds = book[0]
    others = range(2, len(rows))
    scaled = lambda x: x / x.std()  # equal risk: the difference in Sharpe ratios, not in volatility  # noqa: E731
    half = len(base) // 2
    if others:
        d = np.column_stack([scaled(book[i][0]) - scaled(base) for i in others])
        many = reality_check(d)
    for n, i in enumerate(others):
        m, (x, kinds) = rows[i], book[i]
        gain = scaled(x) - scaled(base)
        m["gain"] = float(gain.mean() * math.sqrt(WEEKS))
        m["p"] = float(reality_check(gain[:, None])["spa_p"])
        m["kinds_better"] = sum(sharpe(kinds[k]) > sharpe(base_kinds[k]) for k in kinds)
        m["halves"] = [sharpe(x[h]) - sharpe(base[h]) for h in (slice(0, half), slice(half, None))]
        steady = m["kinds_better"] >= min(3, len(kinds)) and min(m["halves"]) > 0
        m["candidate"] = bool(steady and m["p"] < 0.05)
        m["p_adj"], m["p_best"] = float(many["p_adj"][n]), float(many["spa_p"])
        m["passed"] = bool(steady and m["p_adj"] < 0.05)
    return rows


def show(rows: list[dict]):
    kinds = list(rows[0]["kinds"])
    print(f"{'method':<22}{'caught':>8}{'by 12m':>8}{'bull':>7}{'bear':>7}{'delay':>7}{'missed':>8}{'flips/y':>9}{'Sharpe':>8}"
          + "".join(f"{k[:9]:>11}" for k in kinds) + f"{'gain':>7}{'p':>7}{'halves':>15}")
    for m in rows:
        print(f"{m['method'][:21]:<22}{m['caught']:>8.2f}{m['caught12']:>8.2f}{m['caught_bull']:>7.2f}{m['caught_bear']:>7.2f}"
              f"{'never' if m['delay'] is None else format(m['delay'], '.0f'):>7}{m['missed']:>8.0%}{m['flips']:>9.1f}{m['sharpe']:>8.2f}"
              + "".join(f"{m['kinds'][k]:>11.2f}" for k in kinds)
              + (f"{m['gain']:>+7.2f}{m['p']:>7.2f}{m['halves'][0]:>+8.2f}{m['halves'][1]:>+7.2f}" if "gain" in m else "")
              + ("  PASSED" if m.get("passed") else "  candidate" if m.get("candidate") else ""))
    if len(rows) > 2:
        print(f"chance that the best of {len(rows) - 2} methods without any gain over trend12 looks this good: {rows[-1]['p_best']:.0%}")
