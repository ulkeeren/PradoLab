"""Ten strategies that join several kinds of data, over all markets we have prices for: does joining the data pay? (TG-83)

    python -m pradolab.xs.blends --root E:\\tgdata --coins PANEL.npz

The list, its settings, the funnel from 7,700 combinations and the pass rule were frozen in <root>/blends/plan.md before the first run; `books`
is that list in code. Each strategy is compared with its own ingredients, one kind of data at a time (`parts`), because a combination
that does no better than its best ingredient has only added ways to be wrong. Costs, scaling and timing are those of `portfolio.py` and
`value.py`: decided on the last close of a month, traded at the next close, a number used only when it was out. Positions are brought back
to the decided weights every five days (`steady`).
"""
import argparse
import math
import os
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import rankdata

from ..backtest.reality import block_length, reality_check
from ..macro.sources import philly_first
from ..record.store import atomic_write
from . import cot
from . import markets as mk
from . import panel
from . import portfolio as pf
from . import value as v
from .turning import macro as tm

COINS = ("coins",)
LATE = {"AUD": 4, "NZD": 4}  # months until a price index is surely out: quarterly there, two months elsewhere, one in the US
SEEDS, FROM = 3, 1973  # the first year with a model: ten years of bonds, and all currencies float
TREES = {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.5, "colsample_bytree": 0.5, "min_child_weight": 50,
         "tree_method": "hist", "n_jobs": 2}


@dataclass(frozen=True)
class More:
    """What `value.Facts` does not hold."""
    cpi: dict  # {currency: monthly consumer prices}
    jobs: tuple  # monthly growth of US employment as first published
    epu: tuple
    gpr: tuple
    coins: object = None  # panel.DailyPanel, for the funding
    cot: object = None  # cot.Reports


def load(root: str, coins=None) -> tuple[v.Facts, More]:
    raw = os.path.join(root, "fundamentals", "raw")
    f = v.load(raw)
    cpi = v._bis(os.path.join(raw, "WS_LONG_CPI_csv_flat.zip"), 7, {f"M {a} 628 2010 = 100": c for c, a in v.AREA.items()})
    with open(os.path.join(raw, "employ_pct_chg_first_second_third.xlsx"), "rb") as fh:
        jobs = philly_first(fh.read(), False)
    return f, More({c: (v._month(t), x) for c, (t, x) in cpi.items()}, (v._month(sorted(jobs)), np.array([jobs[k] for k in sorted(jobs)])),
                   f.epu, f.gpr, coins, cot.load(root))


# ---- small pieces


def agree(*x) -> np.ndarray:
    """The common sign of several scores, 0 where they differ, NaN where one is missing."""
    s = [np.sign(a) for a in x]
    return np.where(np.isfinite(sum(s)), np.where(np.all([a == s[0] for a in s], axis=0), s[0], 0.0), np.nan)


def ordered(score, least: int = 3) -> np.ndarray:
    """[months x M] by rank within the columns that have a score, longs a half and shorts minus a half."""
    out = np.zeros(score.shape)
    for k, s in enumerate(score):
        i = np.flatnonzero(np.isfinite(s))
        w = rankdata(s[i]) - (len(i) + 1) / 2
        if len(i) >= least and w.any():
            out[k, i] = w / np.abs(w).sum()
    return out


class World:
    """Everything known at each month's end, on the rows of `g`."""

    def __init__(self, m, g: pf.Grid, f: v.Facts, more: More):
        self.m, self.g, self.f, self.more = m, g, f, more
        self.rows = g.ends[g.ends >= pf.YEAR]
        self.name, self.kind = m.name.tolist(), m.kind
        self.now = g.day[self.rows]
        self.month = (self.now - 1).astype("M8[ms]").astype("M8[M]").astype(int)
        self.alive = pf.sides(replace(m, kind=np.full(len(self.name), "stocks")), g, "hold", look=pf.FAST)[self.rows] > 0
        self.vol = np.array([np.nan_to_num(g.x[t - pf.FAST + 1:t + 1]).std(axis=0) for t in self.rows])
        self.curve_row = np.maximum.accumulate(np.where(np.isfinite(m.curve[:, 0]), np.arange(len(m.day)), -1))
        self.fx, self.bonds, self.coin = (self.kind == k for k in ("currencies", "bonds", "coins"))

    def back(self, days: int, skip: int = 0) -> np.ndarray:
        """[months x M] the return of `days` rows up to `skip` rows ago; NaN where the market did not trade over all of them."""
        out = np.full(self.alive.shape, np.nan)
        ok = self.rows >= days
        out[ok] = self.g.price[self.rows[ok] - skip] / self.g.price[self.rows[ok] - days] - 1
        return np.where(self.alive, out, np.nan)

    def each(self, on, fn) -> np.ndarray:
        """[months x M] fn(name) in the columns `on`, NaN elsewhere and where the market cannot be held."""
        out = np.full(self.alive.shape, np.nan)
        for j in np.flatnonzero(on):
            out[:, j] = fn(self.name[j])
        return np.where(self.alive, out, np.nan)

    def all(self, on, x) -> np.ndarray:
        return self.each(on, lambda _: x)

    def zero(self, years: float, ago: int = 0) -> np.ndarray:
        """[months] the zero yield `ago` rows of `g` before each decision."""
        t = np.maximum(self.rows - ago, 0)
        last = np.searchsorted(self.m.day, self.g.day[t], "right") - 1
        at = self.curve_row[last]
        return np.where((at >= 0) & (self.rows >= ago), mk.zero(self.m.curve[np.maximum(at, 0)], years), np.nan)

    def funding(self, days: int = 30, ago: int = 0) -> np.ndarray:
        """[months x M] the mean daily funding a long coin paid. A row of the panel holds what is paid from its midnight on, so the row
        of the decision itself is not known yet."""
        p = self.more.coins
        if p is None:
            return np.full(self.alive.shape, np.nan)
        total = np.vstack([np.zeros(len(p.symbols)), np.cumsum(np.nan_to_num(p.funding), axis=0)])
        to = np.searchsorted(p.day, self.now) - ago
        col = {s: j for j, s in enumerate(list(p.symbols))}
        return self.each(self.coin, lambda c: np.where(to >= days, (total[np.maximum(to, 0), col[c]] - total[np.maximum(to - days, 0), col[c]]) / days, np.nan))

    # books

    def unit(self, raw) -> np.ndarray:
        """`raw` at a volatility of one over the last 60 days, zero where it holds nothing."""
        x, out = np.nan_to_num(self.g.x), np.zeros(raw.shape)
        for k, t in enumerate(self.rows):
            if raw[k].any() and (s := (x[t - pf.FAST + 1:t + 1] @ raw[k]).std()) > 0:
                out[k] = raw[k] / s
        return out

    def sized(self, raw) -> np.ndarray:
        return v.sized(self.g, self.rows, raw)

    def book(self, score) -> np.ndarray:
        """Scores -> weights: equal risk inside a kind of market, then between the kinds."""
        w = np.nan_to_num(score) / np.maximum(self.vol, 1e-9) * (self.vol > 0)
        return self.sized(sum(self.unit(np.where(self.kind == k, w, 0.0)) for k in dict.fromkeys(self.kind)))


# ---- the ten


def carry(w: World) -> np.ndarray:
    """[months x M] a year's pay for holding: bonds, currencies and coins."""
    base = w.zero(0.25)
    out = w.each(w.bonds, lambda n: w.zero(int(n.partition("-")[0])) - base)
    fx = w.each(w.fx, lambda c: (v.stair(w.f.rate[c], w.now - v.DAY_MS) - v.stair(w.f.rate["USD"], w.now - v.DAY_MS)) / 100)
    return np.where(w.fx, fx, np.where(w.coin, -365 * w.funding(), out))


def votes(w: World) -> dict[str, np.ndarray]:
    """{theme: [months x M]} the votes of `macro`."""
    f, now, day = w.f, w.now, v.DAY_MS
    known = lambda s, lag: v.known(s, w.month, lag)  # noqa: E731
    jobs = np.sign(jobs_turn(w))
    heat = lambda c: known(w.more.cpi[c], lag(c)) * known(w.more.cpi[c], lag(c) + 24) / known(w.more.cpi[c], lag(c) + 12) ** 2 - 1  # noqa: E731
    lag = lambda c: 1 if c == "USD" else LATE.get(c, 2)  # noqa: E731
    hike = lambda c: v.stair(f.rate[c], now - day) - v.stair(f.rate[c], now - 366 * day)  # noqa: E731
    dear = lambda c: known(f.real[c], 2) / known(f.real[c], 14) - 1  # noqa: E731
    up = np.sign(w.back(pf.YEAR)[:, w.name.index("US stocks")])
    side = lambda s, b, x: np.where(w.bonds, w.all(w.bonds, b * x), w.all(w.kind == "stocks", s * x))  # noqa: E731
    fx = lambda fn: w.each(w.fx, fn)  # noqa: E731
    pick = lambda a, b: np.where(w.fx, b, a)  # noqa: E731
    return {"jobs": side(1, -1, jobs),
            "inflation": pick(side(-1, -1, np.sign(heat("USD"))), fx(lambda c: np.sign(heat(c) - heat("USD")))),
            "rates": pick(side(-1, -1, np.sign(hike("USD"))), fx(lambda c: np.sign(hike(c) - hike("USD")))),
            "trade": pick(side(-1, 1, np.sign(dear("USD"))), fx(lambda c: -np.sign(dear(c)))),
            "stocks": side(1, -1, up)}


def jobs_turn(w: World) -> np.ndarray:
    """[months] growth of US employment, the last three months published less the last twelve."""
    past = np.array([v.known(w.more.jobs, w.month, k) for k in range(1, 13)])
    return past[:3].mean(axis=0) - past.mean(axis=0)


def fx_books(w: World) -> dict[str, np.ndarray]:
    old = v.books(w.m, w.g, w.f)[1]
    past = np.where(w.fx, w.back(pf.YEAR, 21), np.nan)
    return {"carry": old["fx_carry"], "value": old["fx_value"], "momentum": w.sized(ordered(past, 4)), "rate change": old["fx_ratechange"],
            "commodity": old["fx_commodity"]}


def brake(w: World) -> np.ndarray:
    """[months] 1, a half or 0: credit stress and the volatility of currencies."""
    seen = np.where(w.alive & w.fx, w.vol, np.nan)
    n = np.isfinite(seen).sum(axis=1)
    wild = np.where(n > 0, np.nansum(seen, axis=1) / np.maximum(n, 1), np.nan)
    return 1 - ((v.high(v.known(w.f.ebp, w.month, 2), 60) > 0) * 0.5 + (v.high(wild, 60) > 0) * 0.5)


def styles(w: World) -> dict[str, np.ndarray]:
    """{style: [months x M] unit books, one per kind of market, summed}."""
    industry = (w.kind == "stocks") & (np.array(w.name) != "US stocks")
    on = lambda mask, x: np.where(mask, x, np.nan)  # noqa: E731
    risk = np.maximum(w.vol, 1e-9)
    years = lambda n: int(n.partition("-")[0])  # noqa: E731
    fx, slope = v.books(w.m, w.g, w.f)[1], carry(w)
    raw = {"value": [ordered(on(industry, -w.back(5 * pf.YEAR, pf.YEAR))),
                     ordered(w.each(w.bonds, lambda n: w.zero(years(n)) - w.zero(years(n), 5 * pf.YEAR))), fx["fx_value"]],
           "momentum": [ordered(on(industry, w.back(pf.YEAR, 21))), ordered(on(w.bonds, w.back(pf.YEAR) / risk)),
                        ordered(on(w.fx, w.back(pf.YEAR, 21)), 4), ordered(on(w.coin, w.back(pf.YEAR, 21)))],
           "carry": [ordered(on(w.bonds, slope / risk)), fx["fx_carry"], ordered(on(w.coin, slope))]}
    return {k: sum(w.unit(x) for x in books) for k, books in raw.items()}


def kinds_even(w: World, raw) -> np.ndarray:
    return w.sized(sum(w.unit(np.where(w.kind == k, raw, 0.0)) for k in dict.fromkeys(w.kind)))


def stock_votes(w: World) -> dict[str, np.ndarray]:
    """{name: [months] 1 in favour of stocks, 0 against, NaN while unknown}."""
    us = w.name.index("US stocks")
    stress = v.high(v.known(w.f.ebp, w.month, 2), 60)
    into = np.searchsorted(w.m.day, w.now, "right") - 1
    heat = v.known(w.more.cpi["USD"], w.month, 1) * v.known(w.more.cpi["USD"], w.month, 25) / v.known(w.more.cpi["USD"], w.month, 13) ** 2 - 1
    vote = lambda good, x: np.where(np.isfinite(x), good, np.nan)  # noqa: E731
    past, turn = w.back(pf.YEAR)[:, us], jobs_turn(w)
    return {"trend": vote(past > 0, past), "credit": vote(stress < 0, np.where(stress != 0, stress, np.nan)),
            "curve": tm.forward(w.m)[into, us], "jobs": vote(turn > 0, turn), "inflation": vote(heat <= 0, heat)}


def one(w: World, name: str, size=1.0) -> np.ndarray:
    """[months x M] a single market at a volatility of one, times `size`."""
    out, j = np.zeros(w.alive.shape), w.name.index(name)
    out[:, j] = w.alive[:, j] * np.nan_to_num(size) / np.maximum(w.vol[:, j], 1e-9)
    return out


def full(w: World, raw) -> np.ndarray:
    """Weights at a volatility of one a day -> at 10% a year."""
    out = raw * pf.TARGET / math.sqrt(pf.YEAR)
    return out * np.minimum(1, pf.MOST / np.maximum(np.abs(out).sum(axis=1, keepdims=True), 1e-9))


def quiet(w: World) -> np.ndarray:
    """[months] do bonds protect stocks: apart over the last year, or inflation under 3%?"""
    a, b = w.name.index("US stocks"), w.name.index("10-year bond")
    z = np.cumsum(np.nan_to_num(w.g.x[:, [a, b]]), axis=0)
    corr = np.array([np.corrcoef((z[t - 246:t + 1] - z[t - 251:t - 4]).T)[0, 1] if z[t, 1] != z[t - 251, 1] else np.nan for t in w.rows])
    cpi = v.known(w.more.cpi["USD"], w.month, 1) / v.known(w.more.cpi["USD"], w.month, 13) - 1
    return (corr < 0) | (cpi < 0.03)


def crowd(w: World, side) -> np.ndarray:
    """[months x M] is the funding of the last 30 days, in the direction held, in the top fifth of the coin's own last year?"""
    past = np.array([w.funding(ago=k) * side for k in range(0, 360, 5)])  # shortcut: every fifth day of the year is enough for a fifth
    return np.isfinite(past).all(axis=0) & ((past <= past[0]).mean(axis=0) >= 0.8)


def books(w: World, model: bool = True, since: int = FROM) -> tuple[dict, dict, dict]:
    """({strategy: [months x M] weights}, {strategy: {ingredient: weights}}, {strategy: weights of its benchmark}). `since`: the first
    year in which `model` decides; it says nothing before."""
    out, parts = {}, {}
    trend, paid = np.sign(w.back(pf.YEAR)), carry(w)
    three = np.isin(w.kind, ("bonds", "currencies", "coins")) & np.isfinite(paid + trend)
    in_three = lambda x: np.where(three, x, np.nan)  # noqa: E731
    out["trend_carry"] = w.book(in_three(agree(trend, paid)))
    parts["trend_carry"] = {"trend": w.book(in_three(trend)), "carry": w.book(in_three(np.sign(paid)))}

    vote = votes(w)
    theme = np.where(w.fx, np.nansum([vote[k] for k in ("inflation", "rates", "trade")], axis=0) / 3, sum(vote.values()) / 5)
    have = np.isfinite(np.where(w.fx, vote["inflation"] + vote["rates"] + vote["trade"], sum(vote.values())))
    out["macro"] = w.book(np.where(have, theme, np.nan))
    parts["macro"] = {k: w.book(np.where(have, x, np.nan)) for k, x in vote.items()}

    fx = fx_books(w)
    even = w.sized(sum(fx.values()) / len(fx))
    out["fx_brake"], parts["fx_brake"] = even * brake(w)[:, None], {**fx, "no brake": even}

    style = styles(w)
    out["everywhere"], parts["everywhere"] = kinds_even(w, sum(style.values())), {k: kinds_even(w, x) for k, x in style.items()}

    yes = stock_votes(w)
    ready = np.isfinite(sum(yes.values()))
    hold = lambda size: full(w, one(w, "US stocks", np.where(ready, size, 0.0)))  # noqa: E731
    out["stock_votes"], parts["stock_votes"] = hold(sum(yes.values()) / len(yes)), {k: hold(x) for k, x in yes.items()}

    follow = w.unit(w.book(np.where(np.isin(w.kind, ("currencies", "gold")), trend, np.nan)))
    bond, stock = one(w, "10-year bond"), one(w, "US stocks")
    there = (np.abs(follow).sum(axis=1) > 0) & (np.abs(bond).sum(axis=1) > 0)
    pair = lambda hedge: w.sized((stock + hedge) * there[:, None])  # noqa: E731
    out["hedge"] = pair(np.where(quiet(w)[:, None], bond, follow))
    parts["hedge"] = {"bond": pair(bond), "trend": pair(follow)}

    price = lambda weeks: v.stair(w.f.commodity, w.now - (7 + 7 * weeks) * v.DAY_MS)  # noqa: E731
    boom = np.nan_to_num(agree(price(0) - price(52), price(0) - price(13)))
    maker = np.isin(w.m.name, v.EXPORTERS)
    buy, sell = w.alive & w.fx & maker, w.alive & w.fx & ~maker
    enough = buy.any(axis=1) & sell.any(axis=1) & ((buy | sell).sum(axis=1) >= 4)
    legs = {"currencies": w.unit((buy / np.maximum(buy.sum(axis=1, keepdims=True), 1) - sell / np.maximum(sell.sum(axis=1, keepdims=True), 1)) * enough[:, None]),
            "industries": w.unit((one(w, "Manufacturing") - one(w, "Consumer")) * enough[:, None]), "bond": -one(w, "5-year bond", enough)}
    out["commodity"] = w.sized(sum(legs.values()) * boom[:, None])
    parts["commodity"] = {k: w.sized(x * boom[:, None]) for k, x in legs.items()}

    near = np.where(w.coin, np.sign(w.back(pf.FAST)), np.nan)
    wild = v.high(w.vol[:, w.name.index("US stocks")], 60) > 0
    calm = np.where(crowd(w, near), 0.0, near)
    out["coins_calm"] = w.book(calm) * np.where(wild, 0.5, 1.0)[:, None]
    parts["coins_calm"] = {"trend": w.book(near), "not crowded": w.book(calm)}

    away = w.back(pf.FAST)
    n = np.isfinite(np.where(w.fx, away, np.nan)).sum(axis=1)
    weak = np.sign(np.where(n > 0, np.nansum(np.where(w.fx, away, np.nan), axis=1) / np.maximum(n, 1), np.nan))
    four = {"own trend": near, "dollar": w.all(w.coin, weak), "two-year yield": w.all(w.coin, -np.sign(w.zero(2) - w.zero(2, pf.FAST))),
            "US stocks": w.all(w.coin, np.sign(away[:, w.name.index("US stocks")]))}
    some = np.isfinite(sum(four.values()))
    out["coins_world"] = w.book(np.where(some, sum(four.values()) / 4, np.nan))
    parts["coins_world"] = {k: w.book(np.where(some, x, np.nan)) for k, x in four.items()}

    if model:
        x, y, columns = table(w, paid, vote, yes)
        out["model"], parts["model"] = w.book(forecast(w, x, y, boosted, since)), {"ridge": w.book(forecast(w, x, y, ridge, since))}
    out["mix"], parts["mix"] = w.sized(sum(out.values()) / len(out)), dict(out)
    return out, parts, {"stock_votes": hold(1.0), "hedge": parts["hedge"]["bond"]}


# ---- the model


def table(w: World, paid, vote, yes) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(x [months x M x columns], y [months x M] the return from the trade to the next one over volatility, names)."""
    x = {f"r{d}": w.back(d) / np.maximum(w.vol, 1e-9) / math.sqrt(d) for d in (21, 63, 252, 1260)}
    year = np.array([np.nan_to_num(w.g.x[t - pf.YEAR + 1:t + 1]).std(axis=0) for t in w.rows])
    x["calm"] = w.vol / np.maximum(year, 1e-9)
    x["carry"] = paid / np.maximum(w.vol, 1e-9)
    x["cheap"] = np.where(w.fx, w.each(w.fx, lambda c: -np.log(v.known(w.f.real[c], w.month, 2) / v.known(w.f.real[c], w.month, 62))),
                          np.where(w.bonds, w.each(w.bonds, lambda n: w.zero(int(n.partition("-")[0])) - w.zero(int(n.partition("-")[0]), 1260)), np.nan))
    x |= {f"vote {k}": a for k, a in vote.items()}
    if w.more.cot is not None:
        c = w.more.cot
        at = np.searchsorted(cot.released(c.day), (w.now - 1).astype("M8[ms]").astype("M8[D]"), "right") - 1
        net = (c.x[..., cot.SPEC_L] - c.x[..., cot.SPEC_S]) / c.x[..., cot.OPEN]
        col = {k: j for j, k in enumerate(cot.CONTRACTS)}
        for label, a in (("speculators", net), ("crowd", cot.place(c.day, net))):
            x[label] = w.each(np.isin(w.name, list(col)), lambda n: np.where(at >= 0, a[np.maximum(at, 0), col[n]], np.nan))  # noqa: B023
    everywhere = np.ones(len(w.name), dtype=bool)
    cpi = w.more.cpi["USD"]
    world = {"stress": v.known(w.f.ebp, w.month, 2), "policy": v.known(w.more.epu, w.month, 1), "tension": v.known(w.more.gpr, w.month, 1),
             "prices": v.known(cpi, w.month, 1) / v.known(cpi, w.month, 13) - 1, "jobs": jobs_turn(w), "slope": w.zero(10) - w.zero(0.25),
             "hike": v.stair(w.f.rate["USD"], w.now - v.DAY_MS) - v.stair(w.f.rate["USD"], w.now - 366 * v.DAY_MS),
             "raw52": np.log(v.stair(w.f.commodity, w.now - 7 * v.DAY_MS) / v.stair(w.f.commodity, w.now - 371 * v.DAY_MS)),
             "stock vol": w.vol[:, w.name.index("US stocks")], "stocks": w.back(pf.YEAR)[:, w.name.index("US stocks")], "curve": yes["curve"]}
    x |= {k: w.all(everywhere, a) for k, a in world.items()}
    x |= {f"is {k}": w.all(everywhere, 0.0) + (w.kind == k) for k in dict.fromkeys(w.kind)}
    y, p = np.full(w.alive.shape, np.nan), w.g.price
    y[:-1] = p[w.rows[1:] + 1] / p[w.rows[:-1] + 1] - 1
    return np.stack(list(x.values()), axis=2), np.clip(np.where(w.alive, y, np.nan) / np.maximum(w.vol, 1e-9) / math.sqrt(21), -4, 4), list(x)


def forecast(w: World, x, y, fit, since: int | None = None) -> np.ndarray:
    """[months x M] walk-forward: each January a model of all months whose outcome was complete by then."""
    out, year = np.full(y.shape, np.nan), w.month // 12
    usable = np.isfinite(x[:, :, 0]) & w.alive
    for a in range((since or FROM) - 1970, year[-1] + 1):
        test, begin = year == a, int(np.argmax(year == a))
        learn = usable & np.isfinite(y)
        learn[max(begin - 1, 0):] = False  # the outcome of the month before is known only at the close after the first decision
        if learn.sum() >= 500 and test.any():
            out[test] = np.where(usable[test], fit(x[learn], y[learn], x[test].reshape(-1, x.shape[2])).reshape(test.sum(), -1), np.nan)
    return out


def boosted(x, y, new) -> np.ndarray:
    import xgboost as xgb
    return np.mean([xgb.XGBRegressor(**TREES, random_state=s).fit(x, y).predict(new) for s in range(SEEDS)], axis=0)


def ridge(x, y, new) -> np.ndarray:
    mean, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    z = lambda a: np.clip(np.nan_to_num((a - mean) / np.where(sd > 0, sd, 1)), -4, 4)  # noqa: E731
    a = z(x)
    return z(new) @ np.linalg.solve(a.T @ a + len(a) / 10 * np.eye(a.shape[1]), a.T @ (y - y.mean())) + y.mean()


# ---- the verdict


def steady(g: pf.Grid, rows, weights, every: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """The same decisions, but positions are brought back to them every `every` rows: a short that rises fourfold within a month (XRP in
    November 2024) would otherwise be four times as large when it hurts most."""
    at = np.union1d(rows, np.arange(rows[0], len(g.day) - 1, every))
    return at, weights[np.searchsorted(rows, at, "right") - 1]


def tame(weeks, most: float = 8.0) -> np.ndarray:
    """Weekly returns cut at `most` robust standard deviations, per trial. The luck test redraws weeks: a trial with one ruinous week misses
    it in 37% of the draws, looks superb there, and gives every other trial a p-value of 0.37."""
    out = weeks.copy()
    for j in range(out.shape[1]):
        x = out[:, j]
        on = x[x != 0]
        if len(on):
            top = most * 1.4826 * np.median(np.abs(on - np.median(on)))
            out[:, j] = np.clip(x, -top, top)
    return out


def luck(weeks) -> np.ndarray:
    """[trials] p-values of trials of unequal length, zero before they start. The length of the blocks that are redrawn comes from each
    trial's own life: with the zeros it came out at four years, and five years of coins were drawn whole or not at all."""
    x = tame(weeks)
    return reality_check(x, block=max(block_length(c[np.argmax(c != 0):]) for c in x.T))["p_adj"]


def judge(w: World, out, parts, bench, trend, others=None) -> tuple[list[dict], np.ndarray]:
    """(table, [T x strategies] net returns, NaN before a start). `trend` [T]: net returns of the trend rule. `others` [T x n]: trials
    that are only counted, as are the same strategies resized once a month."""
    g, rows, unit = w.g, w.rows, lambda x: x / x.std() if x.std() > 0 else x
    start = {n: v.first_day(rows, x) for n, x in out.items()}
    run = lambda x, n, **k: pf.net(pf.trade(w.m, g, *steady(g, rows, x)), **k)[start[n]:]  # noqa: E731
    monthly = np.full((len(g.day), len(out)), np.nan)
    all_, table_ = np.full((len(g.day), len(out)), np.nan), []
    judged = np.full(all_.shape, np.nan)
    for i, (n, x) in enumerate(out.items()):
        base = unit(run(bench[n], n)) if n in bench else 0.0
        edge = lambda r: unit(r) - base  # noqa: B023, E731
        r = run(x, n)
        all_[start[n]:, i], judged[start[n]:, i] = r, edge(r)
        monthly[start[n]:, i] = edge(pf.net(pf.trade(w.m, g, rows, x))[start[n]:])
        alone = {k: float(edge(run(b, n)).mean() / unit(run(b, n)).std() * math.sqrt(pf.YEAR)) if np.abs(b).any() else float("nan")
                 for k, b in parts[n].items()}
        s = lambda q: float(q.mean() * math.sqrt(pf.YEAR))  # Sharpe, or the gain in Sharpe over the benchmark  # noqa: E731
        pair = pf.sharpe(unit(r) + unit(trend[start[n]:]))
        table_.append({"strategy": n, "start": start[n], "sharpe": pf.sharpe(r), "edge": s(edge(r)), "dear": s(edge(run(x, n, times=2, borrow=0.006))),
                       "quarters": [s(q) for q in np.array_split(edge(r), 4)], "fall": pf.drawdown(r), "alone": alone, "trend": pf.sharpe(trend[start[n]:]),
                       "pair": pair, "corr": float(np.corrcoef(r, trend[start[n]:])[0, 1]),
                       "late": s(edge(r)[g.day[start[n]:] >= mk._ends(["2010-01-01"])[0]])})
    even = np.column_stack([judged, monthly] + ([others] if others is not None else []))
    even = np.nan_to_num(even / np.nanstd(even, axis=0))[min(start.values()):]
    p = luck(even[len(even) % 5:].reshape(-1, 5, even.shape[1]).sum(axis=1))
    for i, t in enumerate(table_):
        t["p"], best = float(p[i]), np.nanmax(list(t["alone"].values()))
        t["passed"] = bool(t["p"] < 0.05 and sum(q > 0 for q in t["quarters"]) >= 3 and t["dear"] > 0 and t["pair"] > t["trend"] and t["edge"] > best)
    return table_, all_


def main():
    a = argparse.ArgumentParser(prog="python -m pradolab.xs.blends")
    a.add_argument("--root", required=True)
    a.add_argument("--coins", required=True, help="panel .npz with the coins")
    o = a.parse_args()
    p = panel.DailyPanel.load(o.coins)
    f, more = load(o.root, p)
    m = v.honest(mk.with_coins(mk.load(o.root), p), f.rate)
    g = pf.grid(m)
    w = World(m, g, f, more)
    out, parts, bench = books(w)
    day = (g.day - 1).astype("M8[ms]").astype("M8[D]")
    others = []
    for name in ("returns-cot.npz", "returns-value.npz"):
        with np.load(os.path.join(o.root, "fundamentals", name)) as z:
            others.append(z["net"])
    table_, all_ = judge(w, out, parts, bench, v.trend_book(m, g), np.column_stack(others))
    print(f"{'strategy':<13}{'from':>8}{'Sharpe':>8}{'edge':>7}{'dear':>7}{'fall':>6}{'four parts':>26}{'p':>8}{'2010+':>7}{'corr':>7}{'trend':>7}{'pair':>7}   ingredients alone")
    for t in table_:
        print(f"{t['strategy']:<13}{str(day[t['start']])[:7]:>8}{t['sharpe']:>8.2f}{t['edge']:>7.2f}{t['dear']:>7.2f}{t['fall']:>6.0%}  "
              + "".join(f"{q:>+6.2f}" for q in t["quarters"]) + f"{t['p']:>8.3f}{t['late']:>7.2f}{t['corr']:>+7.2f}{t['trend']:>7.2f}{t['pair']:>7.2f}   "
              + ", ".join(f"{k} {x:.2f}" for k, x in t["alone"].items()) + ("  PASSED" if t["passed"] else ""))
    os.makedirs(os.path.join(o.root, "blends"), exist_ok=True)
    atomic_write(os.path.join(o.root, "blends", "returns.npz"), lambda fh: np.savez_compressed(
        fh, day=g.day, name=np.array(list(out)), net=all_, rows=w.rows, market=m.name, weights=np.stack(list(out.values()))))


if __name__ == "__main__":
    main()
