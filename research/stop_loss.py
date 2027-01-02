r"""When does a stop-loss pay? On the 12-month trend of 36 markets, and as the losing barrier of our dollar bar models (TG-95).

    python -m research.stop_loss --root E:\tgdata --coins E:\tgdata\xs\panel-2020-01-01-2026-12-15-top50-map1.npz --cache FOLDER --out E:\tgdata\xs\runs\stoploss-tg95
    FOLDER: the forecasts of research/hold_spread.py (forecasts-25.pkl, forecasts-175.pkl); nothing is trained here.

Lo, Remorov 2017, "Stop-loss strategies with serial correlation, regime switching, and transaction costs" (J. Financial Markets 34). Their rule: out when
the return of the last J days is at or below the stop, back in when that of the last J days is at or above the start level. If returns follow an
AR(1), a one-day stop earns in proportion to autocorrelation x volatility and beats holding only if autocorrelation > 1.25 (mean + cost) / volatility.
On US stocks 1964-2014 tight stops lost a lot, two-week ones were about even. Their base rule trades at the very close that sets it off; nothing here does.

Fixed before the first run, 6 trials:
A. The 12-month trend on the bench of TG-76 (xs/turns.py: 36 markets, 10% volatility each, the NEXT close, its costs). The return of the last J days is taken on
   the side of the position, in standard deviations of J days. The paper's stops in the units of its average stock (42.17% a year):
   - `day`: J = 1, stop -0.75, start 0: its "typical" tight rule, -2% and 0%.
   - `two weeks`: J = 10, stop -1.67, start +0.12: the middle of its best range, -14% and +1%.
   - `two weeks wide`: J = 10, stop -2.4, start +0.12: -20%, the widest in its grid.
B. The losing barrier of the dollar bar models (xs/sampled.py), forecasts and entries as they are, 25 and 175 bars ahead, XGBoost and the line (4 models):
   - `half`, `double`, `none`: the barrier against the bet at 0.5 or 2 units or nowhere; today it stands at 1. The winning side stays at 1, the time limit too.
   Looked at on bar closes as today, filled at the close of the NEXT fine bar. If the forecast asks for the same side there, the bet goes on, as today: the
   model is the re-entry rule.
Pass, each of the 6: mean gain in Sharpe (B: over the 4 models; coins; stocks, metals, oil and currencies have a year of trades: shown, no verdict) above zero, p < 5%
after Holm's correction for the 6 (bootstrap of blocks of 20 days, in A of 4 weeks; the same for all rules), and a gain at double costs. The stop helps the trend if the
mean gain of its 3 rules is above zero with p < 5% and at double costs. A single one of the 12 pairs of B: Holm for the 12.

Controls, counted nowhere:
- `take ...`: the same rule turned around, out after a gain: is it the stop, or only being out after something big?
- random: the days out moved along each market by a random number of days, as many and as long: does the time of the stop matter?
- `hold`: the paper's own setting, a stop on being long. `at once`: filled at the close that sets it off, which the paper assumes and nobody gets.
- Theory: the formula (Prop. 1 and 2) with each market's own mean and autocorrelation against what the one-day rule did there; and what bets earn after a
  losing barrier is touched, the thing a stop is a bet on. The paper's regression (Table 2) on the market-years 1964-2014 of our 6 US stock indices.
Added after the first run, and deciding nothing: the gains of A by period, and what the book did with the money of a stopped bet until the bet would have ended.
"""
import argparse
import copy
import json
import logging
import math
import os
import pickle
from functools import lru_cache
from unittest.mock import patch

import numpy as np
from scipy.stats import multivariate_normal, norm

from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import lab, sampled, turns
from pradolab.xs.turning.__main__ import world
from research.chain_models import HORIZONS, holm, p_of

log = logging.getLogger("pradolab.stop")

RULES = {"day": (1, -0.75, 0.0), "two weeks": (10, -1.67, 0.12), "two weeks wide": (10, -2.4, 0.12)}  # days, stop, start
WIDTHS = {"half": 0.5, "double": 2.0, "none": math.inf}
PERIODS = ((1926, 1949), (1950, 1974), (1975, 1989), (1990, 2026))
DRAWS, YEAR = 2000, 252


# --- the paper's rule and formula ---------------------------------------------------------------------------------------------

def inside(past, stop: float, start: float) -> np.ndarray:
    """1 or 0 after each day: out once `past` is at or below `stop`, in again once it is at or above `start`; in before anything is known."""
    said = np.where(past <= stop, 0.0, np.where(past >= start, 1.0, np.nan))
    said[0] = 1.0 if np.isnan(said[0]) else said[0]
    return said[np.maximum.accumulate(np.where(np.isfinite(said), np.arange(len(said)), 0))]


def past(r, days: int) -> np.ndarray:
    """Log return of the last `days` days in standard deviations, by the volatility known at the close."""
    total = np.r_[np.zeros(days), np.cumsum(np.log1p(r))]
    out = total[days:] - total[:-days]
    out[:days - 1] = np.nan
    return out / (turns.volatility(r) * math.sqrt(days))


def stopped(rule: str, base=turns.trend12, take: bool = False):
    """A method for turns.py: `base` with the stop `rule`, or with its mirror image, out after a gain and in again after a loss."""
    days, stop, start = RULES[rule]

    def fn(c, r):
        x = base(c, r)
        return x * inside((-1 if take else 1) * np.nan_to_num(x) * past(r, days), stop, start)
    return fn


def formula(mu: float, sd: float, rho: float, a: float, b: float, ahead: float | None = None) -> tuple[float, float]:
    """(log return a day, trades a day) of the one-day rule with stop `a` and start `b` >= a, Propositions 1 and 2. `ahead`: the autocorrelation between the day that
    decides and the first day that is earned, if that is not the next one."""
    ahead = rho if ahead is None else ahead
    za, zb = (a - mu) / sd, (b - mu) / sd
    below = lambda x, y: multivariate_normal.cdf([x, y], cov=[[1, rho], [rho, 1]])  # noqa: E731
    up_mid = (norm.cdf(zb) - below(zb, zb)) - (norm.cdf(za) - below(zb, za))  # yesterday above b, today between
    low_mid = below(za, zb) - below(za, za)
    p = up_mid / (up_mid + low_mid) if b > a else 0.0
    held = mu * (norm.sf(zb) + p * (norm.cdf(zb) - norm.cdf(za))) + ahead * sd * (norm.pdf(zb) + p * (norm.pdf(za) - norm.pdf(zb)))
    low_up = norm.cdf(za) - below(za, zb)
    mid_low, mid_up = below(zb, za) - below(za, za), (norm.cdf(zb) - norm.cdf(za)) - (below(zb, zb) - below(za, zb))
    return float(held), float(2 * low_up + p * mid_low + (1 - p) * mid_up)


def one_day(u, rule=RULES["day"], wait: int = 1) -> tuple[float, float]:
    """(log return a day, trades a day) that the one-day rule made of the returns `u`, filled `wait` closes after the one before the first day earned."""
    s = inside(u / u.std(), *rule[1:])
    return float(np.mean(s[:-wait] * u[wait:])), float(np.mean(s[1:] != s[:-1]))


def corr(u, lag: int) -> float:
    return float(np.corrcoef(u[lag:], u[:-lag])[0, 1])


def theory(m) -> dict:
    """For each market, long and with the trend: its autocorrelation, the one the paper asks for, and the gain of the one-day stop over no stop, by the
    formula and as it was, in units of a Sharpe ratio. Returns are those of a position of constant volatility, as the bench holds."""
    out = {}
    for i, name in enumerate(m.name):
        rows, c = turns.closes_of(m, i)
        r = m.r[rows, i]
        vol = turns.volatility(r)
        u, side = np.log1p(r[1:]) / vol[:-1], turns.trend12(c[1:], r)[:-1]
        cost = turns.COST[m.kind[i]] / 1e4 / float(np.nanmedian(vol))
        for way, v in (("long", u), ("trend", side * u)):
            v = v[np.isfinite(v)]
            got = {"kind": str(m.kind[i]), "rho1": corr(v, 1), "rho2": corr(v, 2), "needed": 1.25 * (v.mean() + cost) / v.std()}
            a, b = (x * v.std() for x in RULES["day"][1:])
            scale = math.sqrt(YEAR) / v.std()
            for fill, wait in (("at once", 1), ("next close", 2)):
                held, trades = formula(v.mean(), v.std(), got["rho1"], a, b, got[f"rho{wait}"])
                real, done = one_day(v, wait=wait)
                got[fill] = {"formula": (held - v.mean() - cost * trades) * scale, "was": (real - v.mean() - cost * done) * scale}
            out.setdefault(way, {})[str(name)] = got
    for way, markets in list(out.items()):
        g = list(markets.values())
        each = {}
        for fill in ("at once", "next close"):
            f, w = (np.array([x[fill][k] for x in g]) for k in ("formula", "was"))
            each[fill] = {"formula": float(f.mean()), "was": float(w.mean()), "correlation": float(np.corrcoef(f, w)[0, 1]),
                          "slope": float(np.polyfit(f, w, 1)[0]), "same_sign": int((np.sign(f) == np.sign(w)).sum())}
        out[f"{way}, all"] = {"markets": len(g), "rho1_above_needed": int(sum(x["rho1"] > x["needed"] for x in g)),
                              "rho2_above_needed": int(sum(x["rho2"] > x["needed"] for x in g)), **each}
    return out


def paper_regression(m, first: int = 1964, last: int = 2014) -> dict:
    """Table 2: the excess return a year of (-2%, 0%, 1, 1) over holding, on the year's mean and on autocorrelation x volatility, a dummy for each year, no costs."""
    year = (m.day - 1).astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    y, X, when = [], [], []
    for i in np.flatnonzero(m.kind == "stocks"):
        for k in range(first, last + 1):
            r = m.r[(year == k) & np.isfinite(m.r[:, i]), i]
            u = np.log1p(r)
            s = inside(u, math.log(0.98), 0.0)
            y.append(np.sum((s[:-1] - 1) * u[1:]))
            X.append([u.mean() * YEAR, corr(u, 1) * u.std() * math.sqrt(YEAR)])
            when.append(k - first)
    y, X = np.array(y), np.column_stack([np.eye(last - first + 1)[when], X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return {"market_years": len(y), "mean": float(b[-2]), "rho x volatility": float(b[-1]), "paper": [-0.429, 2.246]}


# --- A: the trend of 36 markets ----------------------------------------------------------------------------------------------

def gains(a, b, block: int, per_year: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """([k] gain in Sharpe of the columns of b over those of a, [DRAWS x k] the same on drawn blocks of rows)."""
    of = lambda x: x.mean(axis=0) / x.std(axis=0) * math.sqrt(per_year)  # noqa: E731
    rng, n = np.random.default_rng(seed), len(a)
    draws = np.empty((DRAWS, a.shape[1]))
    for i in range(DRAWS):
        k = ((rng.integers(n, size=n // block + 1)[:, None] + np.arange(block)) % n).ravel()[:n]
        draws[i] = of(b[k]) - of(a[k])
    return of(b) - of(a), draws


def book(m, x) -> np.ndarray:
    return turns.together(m, turns.weekly(m, x))[0]


def worst(x) -> float:
    """Largest drawdown at 10% volatility a year."""
    v = np.cumprod(1 + 0.10 / math.sqrt(turns.WEEKS) * x / x.std())
    return float((v / np.maximum(np.maximum.accumulate(v), 1) - 1).min())


def at_once(m, x) -> np.ndarray:
    """The book if every order were filled at the close that decides it."""
    return book(m, [np.r_[v[1:], v[-1]] for v in x])


def trend(m, shifts: int = 200) -> tuple[dict, dict]:
    """(numbers, weekly returns) of part A."""
    slow = turns.volatility
    fast = lru_cache(None)(lambda raw: slow(np.frombuffer(raw)))  # every book asks for the same 36
    with patch.object(turns, "volatility", lambda r, com=60.0: fast(r.tobytes())):
        long = lambda c, r: np.ones(len(c))  # noqa: E731
        fns = {"today": turns.trend12, **{k: stopped(k) for k in RULES}, **{f"take {k}": stopped(k, take=True) for k in RULES},
               "hold": long, **{f"hold {k}": stopped(k, long) for k in RULES}}
        x = {k: turns.exposures(m, turns.Method(f)) for k, f in fns.items()}
        net = {k: book(m, v) for k, v in x.items()}
        with patch.dict(turns.COST, {k: 2 * v for k, v in turns.COST.items()}):
            double = {k: turns.sharpe(book(m, v)) for k, v in x.items()}
        with patch.dict(turns.COST, dict.fromkeys(turns.COST, 0.0)):
            free = {k: turns.sharpe(book(m, v)) for k, v in x.items()}
        once = {k: turns.sharpe(at_once(m, v)) for k, v in x.items()}
        out = {}
        year = (np.arange(len(net["today"])) * turns.WEEK_MS + m.day[0]).astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
        for k, v in x.items():
            base = "hold" if k.startswith("hold") else "today"
            flips = sum(int(np.sum(np.diff(np.nan_to_num(a)) != 0)) for a in v) / sum(np.isfinite(a).sum() for a in v) * YEAR
            out[k] = {"sharpe": turns.sharpe(net[k]), "gain": turns.sharpe(net[k]) - turns.sharpe(net[base]), "gain_double_costs": double[k] - double[base],
                      "gain_before_costs": free[k] - free[base], "gain_at_once": once[k] - once[base], "drawdown_same_vol": worst(net[k]),
                      "skew": float(((net[k] - net[k].mean()) ** 3).mean() / net[k].std() ** 3), "changes_a_year": flips,
                      "time_in": float(np.nanmean(np.abs(np.concatenate(v)))),
                      "gain_by_period": {f"{a}-{z}": turns.sharpe(net[k][on]) - turns.sharpe(net[base][on]) for a, z in PERIODS for on in [(year >= a) & (year <= z)]},
                      "kinds": {str(i): turns.sharpe(s) for i, s in turns.together(m, turns.weekly(m, v))[1].items()}}
        rng = np.random.default_rng(0)
        for k in RULES:
            lucky = []
            for _ in range(shifts):
                moved = []
                for a, b in zip(x["today"], x[k]):
                    on = np.flatnonzero(np.isfinite(a) & (a != 0))
                    moved.append(a.copy())
                    moved[-1][on] = a[on] * np.roll(np.abs(b[on]), rng.integers(len(on)))
                lucky.append(turns.sharpe(book(m, moved)) - out["today"]["sharpe"])
            out[k]["random"] = {"gain": float(np.mean(lucky)), "share_as_good": float(np.mean(np.array(lucky) >= out[k]["gain"]))}
    return out, net


# --- B: the losing barrier of the dollar bar models --------------------------------------------------------------------------

def bar_closes(root, rows, path) -> np.ndarray:
    """[rows] each dollar bar's own close; kept in the file `path`."""
    if not os.path.exists(path):
        out = np.full(len(rows.at), np.nan)
        for s, fine in rows.world.chunks(rows.world.names):
            j = rows.world.names.index(s)
            if j in rows.of:
                b, at = sampled.bars_of(fine, "dollar", rows.world.grid)
                n = rows.of[j].stop - rows.of[j].start  # the store has grown since the forecasts were made
                if not np.array_equal(at[:n], rows.at[rows.of[j]]):
                    raise ValueError(f"{s}: the bars are not those of the forecasts")
                out[rows.of[j]] = b["close"][:n]
        atomic_write(path, lambda f: np.save(f, out))
    return np.load(path)


def volatility(rows, logc, horizon: int) -> np.ndarray:
    """One barrier unit at each row, as sampled.Rows makes it."""
    out = np.full(len(logc), np.nan)
    for s in rows.of.values():
        out[s] = sampled.std_of(np.diff(logc[s], prepend=np.nan), 4 * horizon) * math.sqrt(horizon)
    return out


def touch(path, unit: float, side: float, stop: float, take: float) -> tuple[int, int]:
    """(bars until the first barrier is touched, or all of them; 1 winning, -1 losing, 0 time) on the log closes `path`, the entry's first."""
    r = side * (path[1:] - path[0])
    hit = np.flatnonzero((r >= take * unit) | (r <= -stop * unit))
    return (int(hit[0]) + 1, 1 if r[hit[0]] > 0 else -1) if len(hit) else (len(r), 0)


def exits(rows, side, logc, unit, horizon: int, stop: float = 1.0, take: float = 1.0) -> np.ndarray:
    """[rows] the last bar of a bet begun at each row, counted from its instrument's first as in sampled.Rows.t1, filled in for the rows that sampled.turns comes by."""
    may, t1 = sampled.weights(rows, side) > 0, np.full(len(side), -1)
    for s in rows.of.values():
        go, c, i = np.flatnonzero(may[s]), logc[s], 0
        while i < len(go):
            a = go[i]
            t1[s.start + a] = a + touch(c[a:a + horizon + 1], unit[s.start + a], side[s.start + a], stop, take)[0]
            i = np.searchsorted(go, t1[s.start + a])
    return t1


def after(rows, b: dict, begun, ended, logc, unit, horizon: int) -> dict:
    """What the bets of today earned after a losing barrier, in bps of the bet, from the next price on: from half a unit to today's exit, and from today's
    losing barrier to where the bet would have ended without one. `instead`: what the same money made there in the bets that followed. `t`: bets of one
    day count as one. The bets come instrument by instrument."""
    found = {"half a unit": [], "one unit": [], "instead": []}
    for k, (i, z) in enumerate(zip(begun, ended)):
        end = rows.of[rows.j[i]].stop
        path, side = logc[i:min(i + horizon + 1, end)], b["side"][k]
        n, way = touch(path, unit[i], side, 0.5, 1.0)
        if way < 0 and i + n < z:
            found["half a unit"].append((rows.at[i + n], b["w"][k], side * (rows.price[z] / rows.price[i + n] - 1)))
        n, way = touch(path, unit[i], side, 1.0, 1.0)
        if way < 0:
            last = i + touch(path, unit[i], side, math.inf, 1.0)[0]
            found["one unit"].append((rows.at[i + n], b["w"][k], side * (rows.price[last] / rows.price[i + n] - 1)))
            made, q = 0.0, k + 1
            while q < len(begun) and rows.j[begun[q]] == rows.j[i] and begun[q] < last:
                made, q = made + b["side"][q] * (rows.price[min(ended[q], last)] / rows.price[begun[q]] - 1), q + 1
            found["instead"].append((rows.at[i + n], b["w"][k], made))
    out = {}
    for k, v in found.items():
        at, w, r = np.array(v).T
        day = np.unique(at // 86_400_000, return_inverse=True)[1]
        mean = (w * r).sum() / w.sum()
        e = np.bincount(day, w * (r - mean))
        out[k] = {"bets": len(v), "mean_bps": float(1e4 * mean), "t": float(mean * w.sum() / math.sqrt((e ** 2).sum()))}
    return out


def models(root, cache, out) -> tuple[list[dict], dict, dict]:
    """(trials, {key: daily returns}, `bars`) of part B."""
    trials, nets, known = [], {}, None
    for h in HORIZONS:
        with open(os.path.join(cache, f"forecasts-{h}.pkl"), "rb") as f:
            rows = pickle.load(f)
        rows.world.root = str(root)
        close = bar_closes(root, rows, os.path.join(out, f"closes-{h}.npy"))  # a longer horizon has fewer instruments
        logc = np.log(close)
        unit, known = volatility(rows, logc, h), known or bars(rows, logc)
        for model, p in rows.p.items():
            side = sampled.direction(rows, p)
            for rule, (stop, take) in {"today": (1.0, 1.0), **{k: (v, 1.0) for k, v in WIDTHS.items()}, **{f"take {k}": (1.0, v) for k, v in WIDTHS.items()}}.items():
                mine = copy.copy(rows)
                mine.t1 = exits(rows, side, logc, unit, h, stop, take)
                if rule == "today":
                    went = mine.t1 >= 0
                    if not np.array_equal(mine.t1[went], rows.t1[went]):
                        raise ValueError("the barriers are not those of the labels")
                b = sampled.bets(mine, side)
                begun = np.flatnonzero(mine.t1 >= 0)
                for name, members in (("coins", rows.world.coin), ("other markets", ~rows.world.coin)):
                    r, in_book = sampled.daily(rows.world, b, members), members[b["j"]]
                    if name != "coins":  # from the first day on that any of them could be held
                        first = int(np.argmax((rows.world.share[:, members] > 0).any(axis=1)))
                        r = {k: v[r["day"] >= rows.world.day[first]] for k, v in r.items()}
                    key = f"{name}|{h}|{model}|{rule}"
                    nets |= {f"{key}|{k}": r[k] for k in ("day", "net", "fees", "before_costs")}
                    t = {"book": name, "horizon": h, "model": model, "rule": rule, **lab.summary(r["net"], r), "bets": int(in_book.sum()),
                         "days_held": float(np.mean((b["out"] - b["in"])[in_book]) / 86_400_000)}
                    if rule == "today":
                        if not np.array_equal(rows.filled[begun], b["in"]):
                            raise ValueError("bets and rows do not match")
                        ended = np.array([rows.of[j].start for j in b["j"]]) + rows.t1[begun]
                        t["after_the_barrier"] = after(rows, {k: v[in_book] for k, v in b.items()}, begun[in_book], ended[in_book], logc, unit, h)
                    trials.append(t)
                    log.info("%-32s Sharpe %+.2f, before costs %+.2f, %.0f trades a year", key, t["sharpe"], t["sharpe_before_costs"], t["turnover_per_year"])
        del rows, mine
    return trials, nets, known


def bars(rows, logc) -> dict:
    """Autocorrelation of the dollar bars' returns against the one the paper asks for at 7 bps a side, medians over the coins."""
    found = []
    for j, s in rows.of.items():
        r = np.diff(logc[s])
        if rows.world.coin[j] and len(r) > 2000:
            found.append([corr(r, 1), 1.25 * sampled.PER_SIDE / r.std(), corr(np.add.reduceat(r, np.arange(0, len(r), 25))[:-1], 1)])
    x = np.array(found)
    return {"coins": len(x), "rho": float(np.median(x[:, 0])), "needed_for_costs_alone": float(np.median(x[:, 1])), "above": int((x[:, 0] > x[:, 1]).sum()),
            "rho_of_25_bars": float(np.median(x[:, 2]))}


# --- the verdict -------------------------------------------------------------------------------------------------------------

def judge(a: dict, weekly: dict, trials: list[dict], nets: dict) -> dict:
    """Gains, p-values and passes of the 6 rules; writes each pair's numbers into its trial."""
    out = {"A": {}, "B": {}}
    gain, draws = gains(np.column_stack([weekly["today"]] * 3), np.column_stack([weekly[k] for k in RULES]), 4, turns.WEEKS)
    for i, k in enumerate(RULES):
        out["A"][k] = {"gain": float(gain[i]), "interval": np.quantile(draws[:, i], [0.025, 0.975]).tolist(), "p": float(p_of(draws)[i]),
                       "gain_double_costs": a[k]["gain_double_costs"]}
    whole = {"gain": float(gain.mean()), "p": float(p_of(draws.mean(axis=1)[:, None])[0]), "gain_double_costs": float(np.mean([a[k]["gain_double_costs"] for k in RULES]))}
    out["the stop helps the trend"] = whole | {"passes": bool(whole["gain"] > 0 and whole["p"] < 0.05 and whole["gain_double_costs"] > 0)}
    for name in ("coins", "other markets"):
        mine = [t for t in trials if t["book"] == name]
        twin = {(t["horizon"], t["model"]): t for t in mine if t["rule"] == "today"}
        of = lambda t, k: nets[f"{name}|{t['horizon']}|{t['model']}|{t['rule']}|{k}"]  # noqa: E731, B023
        pairs = [t for t in mine if t["rule"] != "today"]
        old = [twin[t["horizon"], t["model"]] for t in pairs]
        column = lambda ts, cost: np.column_stack([of(t, "net") - cost * of(t, "fees") for t in ts])  # noqa: E731, B023
        gain, draws = gains(column(old, 0), column(pairs, 0), 20, lab.YEAR)
        double = gains(column(old, 1), column(pairs, 1), 20, lab.YEAR)[0]
        counted = [i for i, t in enumerate(pairs) if t["rule"] in WIDTHS]
        fixed = dict(zip(counted, holm(p_of(draws)[counted])))
        for i, t in enumerate(pairs):
            t |= {"gain": float(gain[i]), "gain_double_costs": float(double[i]), "p": float(p_of(draws)[i])} | ({"holm": float(fixed[i])} if i in fixed else {})
        table = {}
        for rule in dict.fromkeys(t["rule"] for t in pairs):
            k = [i for i, t in enumerate(pairs) if t["rule"] == rule]
            x = draws[:, k].mean(axis=1)
            table[rule] = {"gain": float(gain[k].mean()), "interval": np.quantile(x, [0.025, 0.975]).tolist(), "p": float(p_of(x[:, None])[0]),
                           "gain_double_costs": float(double[k].mean()), "better": int((gain[k] > 0).sum())}
        out["B" if name == "coins" else "B, other markets, no verdict"] = table
    six = [out["A"][k] for k in RULES] + [out["B"][k] for k in WIDTHS]
    for t, q in zip(six, holm([t["p"] for t in six])):
        t |= {"holm": float(q), "passes": bool(t["gain"] > 0 and q < 0.05 and t["gain_double_costs"] > 0)}
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("root", "coins", "cache", "out"):
        a.add_argument(f"--{k}", required=True)
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    background()
    os.makedirs(a.out, exist_ok=True)
    save = lambda name, v: atomic_write(os.path.join(a.out, name), lambda f: f.write(json.dumps(v, indent=1).encode()))  # noqa: E731
    m = world(a.root, a.coins)
    save("theory.json", theory(m) | {"regression": paper_regression(m)})
    log.info("theory done")
    table, weekly = trend(m)
    save("trend.json", table)
    log.info("trend done")
    trials, nets, known = models(a.root, a.cache, a.out)
    nets |= {f"trend|{k}": v for k, v in weekly.items()}
    atomic_write(os.path.join(a.out, "nets.npz"), lambda f: np.savez_compressed(f, **nets))
    save("result.json", judge(table, weekly, trials, nets) | {"bars": known})
    save("trials.json", trials)
    log.info("done")


if __name__ == "__main__":
    main()
