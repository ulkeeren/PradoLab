r"""Tomorrow's and next week's volatility, from what happened within each day, with one model for all markets. (TG-96)

    python -m research.risk_everywhere --root E:\tgdata --out E:\tgdata\xs\runs\riskeverywhere-tg96

Bollerslev, Hood, Huss & Pedersen, "Risk Everywhere" (Review of Financial Studies 2018). Realised variance (RV) of a day = the sum of its squared small
returns. Measured as a multiple of its own mean so far, it behaves alike in every market, so one regression serves all:
    RV(next days) / level - 1 = sum of b_j (EWMA_j(RV) / level - 1),  centres of mass 1, 5, 25 and 125 days (`HExp`);  `global` adds the mean of all markets.
`forecast` is the function to use: daily variances in, the expected variance a day over the next `ahead` days out.

Ours. Perpetuals on Binance (coins since 2020; shares, metals, energy and currencies since December 2025): RV of a UTC day from about 200 dollar bars a day.
The 36 markets of the lab (stocks since 1926, Treasuries, currencies): only daily prices exist, so the same model on squared daily returns. That is not the
paper's data.

Fixed before the first run, 6 trials: `hexp` and `global` one day and one week ahead on the perpetuals, `hexp` one day and one week ahead on the 36 markets.
- Rivals. Perpetuals: `bars100`, the lab's volatility of the last 100 bars of 25 a day, and `ewma`, squared daily returns with 0.94. The 36 markets: `ewma`, and
  `lab`, the 60-day EWMA of xs/portfolio.py. Each rival is first brought to the right level by the mean of variance / forecast so far, in its group: a wrong
  level is no news. `... raw` shows them as they are. (Repaired after the first run: a rival's first days spoiled its level and made it lose; see plan.txt.)
- Loss: QLIKE against the RV that came (the 36 markets: squared returns), the mean of a day's markets. Coins that the lab may hold, from 2021 on; the other perpetuals
  from their 126th day on; the 36 markets from 1962 on, as in xs/portfolio.py.
- Money: the paper's utility of a position of 20% / forecast (constant Sharpe ratio 0.4, aversion 2; 4% a year is perfect), after our costs (7 bps a side; the 36
  markets as in turns.COST), moved 15% of the way each day as in the paper (`gradual`); `full` goes all the way.
- A trial passes in a group (coins, others, markets) if its loss is below both rivals' with p < 5% after Holm over all 20 comparisons (blocks of 20 days or more),
  and its utility after costs is above both rivals' with p < 5%, and above them at twice the costs.
- Sharpe ratios of equal-risk books sized by each forecast (`hold`: long; `trend`: the sign of the last year, coins and the 36 markets), after costs and funding,
  filled at the next bar or close. They decide nothing about the forecast; a gain of money is claimed only if the difference to both rivals has p < 5%.
Controls, no trials: `daily` is `hexp` on squared daily returns (what do the small bars add?), `rv21` the mean RV of 21 days (what does the model add?), `har` the
steps of 1, 5 and 20 days instead of the curves, `alone` a regression for each market by itself (what does pooling add?).
"""
import argparse
import json
import logging
import os
from statistics import NormalDist

import numpy as np

from pradolab.backtest.compare import qlike, sharpe_diff
from pradolab.backtest.data import DAY_MS
from pradolab.backtest.reality import block_length, mean_se
from pradolab.record.backfill import background
from pradolab.record.futures import load_funding
from pradolab.record.store import atomic_write
from pradolab.xs import dollar, sampled
from pradolab.xs import portfolio as pf
from research.chain_models import holm

log = logging.getLogger("pradolab.risk")

CENTRES, WORLD, LEAST = (1, 5, 25, 125), 5, 125  # days; a market needs LEAST days behind it
RISK_BUDGET, SLOW = 0.20, 0.15
START = int(np.datetime64("2020-01-01", "ms").astype(np.int64))
GROUPS = {"coins": ("bars100", "ewma"), "others": ("bars100", "ewma"), "markets": ("ewma", "lab")}


# ---- the model


def ewma(x, centre: float) -> np.ndarray:
    """[T x N] the weighted mean of the days so far, a day k days back weighs (c / (1 + c))^k; days without a number (NaN) count for nothing."""
    a, top, weight, out = centre / (1 + centre), np.zeros(x.shape[1]), np.zeros(x.shape[1]), np.full(x.shape, np.nan)
    for t, row in enumerate(x):
        on = np.isfinite(row)
        top, weight = a * top + np.where(on, row, 0), a * weight + on
        out[t] = np.divide(top, weight, out=np.full(len(row), np.nan), where=weight > 0)
    return out


def so_far(x) -> np.ndarray:
    """[T x N] the mean of the days so far."""
    on = np.isfinite(x)
    n = np.cumsum(on, axis=0)
    return np.divide(np.cumsum(np.where(on, x, 0), axis=0), n, out=np.full(x.shape, np.nan), where=n > 0)


def last(x, n: int) -> np.ndarray:
    """[T x N] the mean of the last n days; NaN unless all are there."""
    total = np.cumsum(np.vstack([np.zeros(x.shape[1]), np.nan_to_num(x)]), axis=0)
    gone = np.cumsum(np.vstack([np.zeros(x.shape[1]), ~np.isfinite(x)]), axis=0)
    out = np.full(x.shape, np.nan)
    out[n - 1:] = np.where(gone[n:] == gone[:-n], (total[n:] - total[:-n]) / n, np.nan)
    return out


def ahead_of(rv, ahead: int) -> np.ndarray:
    """[T x N] the variance a day over the next `ahead` days."""
    out = np.full(rv.shape, np.nan)
    out[:-ahead] = last(rv, ahead)[ahead:]
    return out


def forecast(rv, ahead: int, world: bool = False, steps: bool = False, alone: bool = False) -> np.ndarray:
    """[T x N] the variance a day expected over the next `ahead` days, known when day t is over. `rv` [T x N]: each day's variance, NaN before a
    market's first day. One set of coefficients for all markets (`alone`: one for each), refitted every day on all days whose outcome is known."""
    level, n = so_far(rv), np.cumsum(np.isfinite(rv), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        parts = [last(rv, k) for k in (1, 5, 20)] if steps else [ewma(rv, c) for c in CENTRES]
        x = [p / level - 1 for p in parts]
        if world:
            on = np.isfinite(rv) & (n >= LEAST)
            mean = np.divide(np.where(on, rv / level, 0).sum(axis=1), on.sum(axis=1), out=np.full(len(rv), np.nan), where=on.any(axis=1))
            x.append(ewma(mean[:, None], WORLD) * np.ones(rv.shape[1]) - 1)
        x = np.stack(x, axis=-1)
        seen = last(rv, ahead)
        y = ahead_of(rv, ahead) / level - 1
    ready = np.isfinite(x).all(axis=-1) & (n >= LEAST) & (level > 0)
    known = ready & np.isfinite(y)
    _, j_ = k = rv.shape[1] if alone else 1, x.shape[-1]
    a, b, out = np.zeros((*k, j_)), np.zeros(k), np.full(rv.shape, np.nan)
    high, low = np.fmax.accumulate(seen, axis=0), np.fmin.accumulate(last(rv, 21), axis=0)
    for t in range(ahead, len(rv)):
        on = known[t - ahead]
        u, v = np.where(on[:, None], x[t - ahead], 0), np.where(on, y[t - ahead], 0)
        a += np.einsum("ni,nj->nij", u, u) if alone else (u.T @ u)[None]
        b += u * v[:, None] if alone else (u.T @ v)[None]
        fit = np.linalg.solve(a + 1e-9 * np.eye(j_), b[..., None])[..., 0]
        f = level[t] * (1 + (x[t] * fit).sum(axis=1))
        f = np.where(f > high[t], level[t], np.fmax(f, low[t]))  # the paper's filter: beyond all that was seen, believe the mean; our floor: the calmest month
        out[t] = np.where(ready[t] & (a[:, 0, 0] > 0), f, np.nan)
    return out


def levelled(f, rv, ahead: int, group) -> np.ndarray:
    """A rival at the right level: times the mean of variance / forecast over all outcomes of its group known so far, of markets with
    LEAST days behind them: an average of two or three days can be next to nothing, and the ratio anything."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.cumsum(np.isfinite(rv), axis=0) >= LEAST, ahead_of(rv, ahead) / f, np.nan)
    out = np.full(f.shape, np.nan)
    for g in np.unique(group):
        z = ratio[:, group == g]
        on = np.isfinite(z)
        n, total = np.cumsum(on.sum(axis=1)), np.cumsum(np.where(on, z, 0).sum(axis=1))
        scale = np.divide(total, n, out=np.full(len(n), np.nan), where=n > 0)
        out[ahead:, group == g] = f[ahead:, group == g] * scale[:-ahead, None]
    return out


# ---- the data


def day_table(x: dict, days, coin: bool) -> dict:
    """What one instrument's fine bars say at each midnight `days`: RV of the day before it, the day's return, `bars100`, and the next bar's close."""
    at, c = x["t_close"], np.log(x["close"])
    i, step = np.searchsorted(days, at), np.diff(c, prepend=c[0])  # a bar that ends at midnight belongs to the day before
    ok = i < len(days)
    sums = lambda v: np.bincount(i[ok], v[ok], len(days))  # noqa: E731
    n = np.bincount(i[ok], minlength=len(days))
    broken = (sums((np.diff(at, prepend=at[0]) > sampled.HOLE).astype(float)) > 0) & coin  # Binance's files lack days
    out = {"rv": np.where((n > 0) & ~broken, sums(step ** 2), np.nan)}
    for k in (4, 8):
        b = dollar.merge(x, k)
        j, m = np.searchsorted(days, b["t_close"]), np.diff(np.log(b["close"]), prepend=np.nan)
        on = (j < len(days)) & np.isfinite(m)
        out[f"rv{dollar.PER_DAY // k}"] = np.where(np.isfinite(out["rv"]), np.bincount(j[on], m[on] ** 2, len(days)), np.nan)
    sigma = sampled.std_of(m, 100)
    close = sampled.asof(at, c, days, 3 * DAY_MS)
    nxt = np.searchsorted(at, days, "right")
    known = nxt < len(at)
    fill = np.where(known, x["close"][np.minimum(nxt, len(at) - 1)], np.nan)
    first = int(np.argmax(n > 0))
    for v in out.values():
        v[first] = np.nan  # a part of a day
    return {**out, "r": np.diff(close, prepend=np.nan), "bars100": sampled.asof(b["t_close"], sigma, days, 3 * DAY_MS) ** 2 * sampled.PER_DAY,
            "fill": np.where(np.isfinite(close), fill, np.nan)}


def perpetuals(root, cache: str, chunk: int = 5) -> dict:
    """The tables of all instruments of xs/sampled.py side by side [days x N], read once and kept in `cache`."""
    if os.path.exists(cache):
        with np.load(cache) as z:
            return dict(z)
    with open(os.path.join(root, "bars", "dollar", "kinds.json"), encoding="utf-8") as f:
        kinds = json.load(f)
    path = sorted(f for f in os.listdir(os.path.join(root, "xs")) if f.startswith("panel-") and "top50" in f)[-1]
    with np.load(os.path.join(root, "xs", path)) as z:
        day, listed, inside = z["day"], z["symbols"].tolist(), z["universe"]
    old, *new = (dollar.names(root, e) for e in dollar.EXCHANGES)
    held = {s for s, x in zip(listed, inside[-90:].T) if x.any()}
    want = sorted(s for s in old.union(*new) if s in old | held or kinds.get(s, "COIN") != "COIN")
    days = np.arange(START, int(dollar.span(root, dollar.LIVE)[1]) + 1, DAY_MS)
    row = np.clip(np.searchsorted(day, days, "right") - 1, 0, len(day) - 1)
    funding, tables, names = load_funding(root, sampled.EXCHANGE, want), [], []
    for i in range(0, len(want), chunk):
        for s, x in sorted(dollar.load(root, want[i:i + chunk]).items()):
            if len(x["close"]) < sampled.MIN_DAYS * dollar.PER_DAY:
                continue
            coin = kinds.get(s, "COIN") == "COIN"
            t = day_table(x, days, coin)
            f = funding.get(s, {"ts": np.zeros(0), "rate": np.zeros(0)})
            j = np.searchsorted(days, f["ts"] - 60_000)  # a settlement at midnight is paid by who held until then
            on = j < len(days)
            t["funding"] = np.bincount(j[on], f["rate"][on], len(days))
            t["member"] = inside[row, listed.index(s)] if coin and s in listed else np.full(len(days), not coin)
            tables.append(t), names.append(s)
        log.info("%d of %d instruments read", min(i + chunk, len(want)), len(want))
    out = {k: np.column_stack([t[k] for t in tables]) for k in tables[0]}
    out |= {"day": days, "name": np.array(names), "kind": np.array([kinds.get(s, "COIN") for s in names])}
    atomic_write(cache, lambda f: np.savez_compressed(f, **out))
    return out


# ---- the yardsticks


def better(a, b) -> tuple[float, float]:
    """(mean of a - b, two-sided p), days drawn in blocks of 20 or more."""
    d = np.asarray(a, float) - b
    se = float(mean_se(d, max(block_length(d), 20.0)))
    return float(d.mean()), 2 * NormalDist().cdf(-abs(d.mean() / se)) if se > 0 else 1.0


def size_of(f, year: int, slow: float) -> np.ndarray:
    """[T x N] 20% a year over the forecast volatility; `slow`: the share of the way that is gone each day."""
    want = RISK_BUDGET / np.sqrt(f * year)
    out, now = np.full(f.shape, np.nan), np.full(f.shape[1], np.nan)
    for t, w in enumerate(want):
        now = np.where(np.isfinite(now) & np.isfinite(w), now + slow * (w - now), w)
        out[t] = now
    return out


def utility(f, rv, ahead: int, cost, year: int, slow: float, times: float) -> np.ndarray:
    """[T x N] the paper's equation 19 in % of wealth a year, less the cost of moving from yesterday's position."""
    x = size_of(f, year, slow)
    risk = x * np.sqrt(ahead_of(rv, ahead) * year)  # volatility that the position then had; perfect: RISK_BUDGET
    moved = np.abs(np.diff(x, axis=0, prepend=np.nan))
    return 100 * (0.4 * risk - risk ** 2) - 100 * times * cost * year * np.nan_to_num(moved)


def book(x, side, earned, cost) -> tuple[np.ndarray, np.ndarray]:
    """([T] gross, [T] costs) of equal risk in every market with a side; `earned` [T x N]: what one unit long then makes until the next trade."""
    on = np.isfinite(x) & (side != 0) & np.isfinite(earned)
    w = np.where(on, np.nan_to_num(x) * side, 0) / np.maximum(on.sum(axis=1, keepdims=True), 1)
    got, held = np.nan_to_num(earned), np.zeros(x.shape[1])
    gross, paid = (w * got).sum(axis=1), np.zeros(len(x))
    for t in range(len(x)):
        paid[t] = np.abs(w[t] - held) @ cost
        held = w[t] * (1 + got[t]) / (1 + gross[t])
    return gross, paid


def r2(f, rv, ahead: int, on) -> float:
    """The paper's out-of-sample R2 against the mean so far, the average of the markets."""
    y, level = ahead_of(rv, ahead), so_far(rv)
    ok = on & np.isfinite(y + f + level)
    d = lambda g: np.where(ok, (np.nan_to_num(y) - np.nan_to_num(g)) ** 2, 0).sum(axis=0)  # noqa: E731
    some = ok.sum(axis=0) >= 250
    return float((1 - d(f)[some] / d(level)[some]).mean())


def judge(group: str, f: dict, rv, r, ahead: int, on, cost, year: int, sides: dict, earned, trials) -> dict:
    """One group and horizon: every forecast on the market-days where all exist."""
    rivals, y = GROUPS[group], ahead_of(rv, ahead)
    ok = on & np.isfinite(y) & np.all([np.isfinite(v) for v in f.values()], axis=0)
    rows = np.flatnonzero(ok.any(axis=1))
    mean = lambda v: np.where(ok, np.nan_to_num(v), 0).sum(axis=1)[rows] / ok.sum(axis=1)[rows]  # noqa: E731
    out, daily = {"market_days": int(ok.sum()), "days": len(rows), "markets": int(ok.any(axis=0).sum()), "ahead": ahead, "group": group}, {}
    noisy = last(r ** 2, ahead)
    noisy = np.vstack([noisy[ahead:], np.full((ahead, rv.shape[1]), np.nan)])
    for n, v in f.items():
        seen = np.where(ok, v, np.nan)
        d = {"loss": mean(qlike(y, v)), "loss_r": mean(np.nan_to_num(qlike(noisy, v)))}
        for how, slow in (("gradual", SLOW), ("full", 1.0)):
            d |= {f"{how}{t}": mean(utility(seen, rv, ahead, cost, year, slow, t)) for t in ((0, 1, 2) if how == "gradual" else (0, 1))}
        for b, side in sides.items():
            gross, paid = book(size_of(seen, year, SLOW), np.where(ok, side, 0), earned, cost)
            d |= {f"{b}{t}": (gross - t * paid)[rows] for t in (1, 2)}
        daily[n] = d
        out[n] = {k: float(v.mean()) for k, v in d.items() if k[:4] not in ("hold", "tren")}
        out[n] |= {k: float(v.mean() / v.std() * year ** 0.5) for k, v in d.items() if k[:4] in ("hold", "tren")}
        out[n]["bias"] = float(mean(y / np.where(ok, v, 1)).mean())
    for n in trials:
        for v in rivals:
            a, b = daily[n], daily[v]
            out[n][f"against {v}"] = {"loss": better(a["loss"], b["loss"]), "loss_r": better(a["loss_r"], b["loss_r"]), "utility": better(a["gradual1"], b["gradual1"]),
                                      "utility twice": better(a["gradual2"], b["gradual2"])[0], **{s: [out[n][f"{s}1"] - out[v][f"{s}1"], sharpe_diff(a[f"{s}1"], b[f"{s}1"])[1]]
                                                                                                    for s in sides}}
    for n in f:
        if n not in (*trials, *rivals):
            out[n]["hexp against it"] = {k: better(daily["hexp"][k], daily[n][k]) for k in ("loss", "gradual1")}
    return out


def perp_runs(root, out) -> list[dict]:
    d = perpetuals(root, os.path.join(out, "days.npz"))
    rv, r, days = np.where(d["rv"] > 0, d["rv"], np.nan), d["r"], d["day"]
    r = np.where(np.isfinite(rv), r, np.nan)
    coin, cost = d["kind"] == "COIN", np.full(rv.shape[1], sampled.PER_SIDE)
    earned = np.full(rv.shape, np.nan)
    earned[:-1] = d["fill"][1:] / d["fill"][:-1] - 1 - d["funding"][1:]
    year = np.zeros(rv.shape)
    price = np.cumsum(np.nan_to_num(d["r"]), axis=0)
    year[365:] = np.sign(price[365:] - price[:-365]) * np.isfinite(d["r"][:-365])
    late, found = days >= sampled.FIRST, []
    log.info("RV from 50 and 25 bars a day against 200, median: %s", [float(np.nanmedian(np.nansum(d[k], axis=0) / np.nansum(rv, axis=0))) for k in ("rv50", "rv25")])
    for ahead in (1, 7):
        f = {"hexp": forecast(rv, ahead), "global": forecast(rv, ahead, world=True), "daily": None, "har": forecast(rv, ahead, steps=True),
             "alone": forecast(rv, ahead, alone=True), "rv21": last(rv, 21), "bars100": d["bars100"], "ewma": ewma(r ** 2, 0.94 / 0.06)}
        f["daily"] = forecast(r ** 2, ahead)
        for n in ("rv21", "bars100", "ewma", "daily"):  # squared daily returns have a level of their own
            if n != "rv21":
                f[f"{n} raw"] = f[n]
            f[n] = levelled(f[n], rv, ahead, coin)
        for group, mine in (("coins", coin), ("others", ~coin)):
            on = d["member"].astype(bool) & late[:, None] & mine
            sides = {"hold": np.ones(rv.shape), "trend": year} if group == "coins" else {"hold": np.ones(rv.shape)}
            found.append(judge(group, f, rv, r, ahead, on, cost, 365, sides, earned, ("hexp", "global")))
            log.info("%s, %d days ahead: done", group, ahead)
    on = d["member"].astype(bool) & late[:, None] & coin
    table = {"static": so_far(rv), "21 daily": last(r ** 2, 21), "21-day RV": last(rv, 21), "HAR": forecast(rv, 20, steps=True), "HExp": forecast(rv, 20),
             "HExp daily": forecast(r ** 2, 20), "HExpGl": forecast(rv, 20, world=True), "HExp alone": forecast(rv, 20, alone=True)}
    norm = rv / so_far(rv)
    lags = {k: float(np.nanmean([_corr(norm[k:, j] ** 0.5, norm[:-k, j] ** 0.5) for j in np.flatnonzero(coin & (np.isfinite(rv).sum(axis=0) > 730))])) for k in (1, 20, 100)}
    found.append({"group": "the paper's Table 5 and Table 1 on coins, 20 days ahead", "r2": {k: r2(v, rv, 20, on) for k, v in table.items()}, "memory": lags})
    return found


def _corr(a, b) -> float:
    ok = np.isfinite(a + b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def market_runs(root) -> list[dict]:
    m = pf._world(root, None)
    g = pf.grid(m)
    keep = np.isin(m.kind, ("stocks", "bonds", "currencies"))
    r, cost = np.where(np.isfinite(g.x), g.x, np.nan)[:, keep], np.array([pf.COST[k] for k in m.kind[keep]]) / 1e4
    rv = r ** 2
    start = int(np.flatnonzero(np.isfinite(g.x[:, m.kind == "bonds"]).any(axis=1))[0]) + pf.LOOK
    sides = {b: pf.sides(m, g, b, ("stocks", "bonds", "currencies"))[:, keep] for b in ("hold", "trend")}
    on = (np.arange(len(r)) >= start)[:, None] & (sides["trend"] != 0)
    earned = np.full(r.shape, np.nan)
    earned[:-2] = np.nan_to_num(r)[2:]  # decided at a close, traded at the next
    found = []
    for ahead in (1, 5):
        f = {"hexp": forecast(rv, ahead), "global": forecast(rv, ahead, world=True), "har": forecast(rv, ahead, steps=True), "alone": forecast(rv, ahead, alone=True),
             "rv21": last(rv, 21), "ewma": ewma(rv, 0.94 / 0.06), "lab": ewma(rv, 60)}
        for n in ("rv21", "ewma", "lab"):
            f[f"{n} raw"] = f[n]
            f[n] = levelled(f[n], rv, ahead, np.zeros(rv.shape[1]))
        found.append(judge("markets", f, rv, r, ahead, on, cost, pf.YEAR, sides, earned, ("hexp",)))
        log.info("markets, %d days ahead: done", ahead)
    return found


def decide(found: list[dict]):
    """Holm over every comparison, and the pass rule of the module doc."""
    of = [(r, n, v) for r in found for n in ("hexp", "global") for v in GROUPS.get(r["group"], ()) if f"against {v}" in r.get(n, {})]
    for (r, n, v), p in zip(of, holm([r[n][f"against {v}"]["loss"][1] for r, n, v in of])):
        a = r[n][f"against {v}"]
        a["holm"] = float(p)
        a["ok"] = bool(a["loss"][0] < 0 and p < 0.05 and a["utility"][0] > 0 and a["utility"][1] < 0.05 and a["utility twice"] > 0)
    for r, n in {(id(r), n): (r, n) for r, n, _ in of}.values():
        r[n]["passed"] = all(r[n][f"against {v}"]["ok"] for v in GROUPS[r["group"]])


def show(found: list[dict]):
    for r in found:
        if "r2" in r:
            print(f"\n{r['group']}: R2 " + ", ".join(f"{k} {v:.1%}" for k, v in r["r2"].items()) + "; memory " + ", ".join(f"{k} days {v:.2f}" for k, v in r["memory"].items()))
            continue
        print(f"\n{r['group']}, {r['ahead']} days ahead: {r['markets']} markets, {r['days']} days, {r['market_days']} market-days")
        keys = [k for k in ("loss", "loss_r", "bias", "gradual0", "gradual1", "gradual2", "full0", "full1", "hold1", "hold2", "trend1", "trend2") if k in r["hexp"]]
        print(f"{'':12}" + "".join(f"{k:>10}" for k in keys))
        for n, v in r.items():
            if isinstance(v, dict):
                print(f"{n:12}" + "".join(f"{v[k]:>10.3f}" for k in keys) + ("  PASSED" if v.get("passed") else ""))
        for n, v in r.items():
            if isinstance(v, dict):
                for k, a in v.items():
                    if k.startswith("against"):
                        print(f"  {n} {k}: loss {a['loss'][0]:+.4f} (Holm p {a['holm']:.3f}), on squared returns {a['loss_r'][0]:+.4f} (p {a['loss_r'][1]:.3f}), utility {a['utility'][0]:+.3f} "
                              f"(p {a['utility'][1]:.3f}), at twice the costs {a['utility twice']:+.3f}; " + ", ".join(f"Sharpe {s} {a[s][0]:+.3f} (p {a[s][1]:.2f})" for s in ("hold", "trend") if s in a))
                    if k == "hexp against it":
                        print(f"  hexp against {n}: loss {a['loss'][0]:+.4f} (p {a['loss'][1]:.3f}), utility {a['gradual1'][0]:+.3f} (p {a['gradual1'][1]:.3f})")


def main():
    ap = argparse.ArgumentParser(prog="python -m research.risk_everywhere")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    background()
    os.makedirs(a.out, exist_ok=True)
    found = [*market_runs(a.root), *perp_runs(a.root, a.out)]
    decide(found)
    atomic_write(os.path.join(a.out, "result.json"), lambda f: f.write(json.dumps(found, indent=1).encode()))
    show(found)


if __name__ == "__main__":
    main()
