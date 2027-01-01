r"""Is the 12-month trend there, or is it only being long what rises? And do two thresholds save it costs? (TG-95)

    python -m research.trend_there --root E:\tgdata --coins E:\tgdata\xs\panel-2020-01-01-2026-12-15-top50-map1.npz --out E:\tgdata\xs\runs\trend-tg95

Paper 1: Huang, Li, Wang, Zhou 2020, "Time series momentum: Is it there?" (JFE 135): market by market there is little trend, the t-value of the pooled
regression is no proof, and the sign of the mean of ALL past returns (their TSH) earns what the sign of the last year earns (TSM).
Paper 2: Zakamulin, Giner 2023, "Optimal trend-following with transaction costs" (IRFA 90): with costs the best rule is a smoother one. That two
separate thresholds are best is the result of Dai, Zhang, Zhu 2010 (SIAM J. Financial Math. 1). None of the three could be opened in full (notes:
papers/notes/tg95.md), so the thresholds below come from the same idea worked out here, not from a table of theirs.

Everything runs on the bench of TG-76 (pradolab/xs/turns.py): 36 markets since 1926, 10% volatility each, the next close, costs, kinds in equal parts.

Fixed before the first run, 5 trials, on top of the 30 of TG-76:
- `history`: long or short by the sign of the mean of all past daily returns (at least 252), Paper 1's TSH.
- `own`: by the sign of the mean of the last 252 returns less the mean of all past returns (at least 504): a trend that a steady rise cannot feed.
- `band` with (enter, leave) = (0.2, -0.2), (0.4, -0.4), (0.2, 0). The score is the return of the last 252 days over its volatility, in standard
  deviations; the yardstick is long above 0 and short below. A band goes in where the score passes `enter` on that side and out where it falls to
  `leave` of that side, so -0.2 means straight from long to short, 0 means to cash first.
  0.2 is `width` at our costs (0.016 daily volatilities a side, the median market) and a trend strength of 0.35, the value in Paper 2's example.
  0.4 is what the same formula gives for costs eight times as high, or a trend an eighth as strong.
Pass: net Sharpe above that of `trend12` AND p < 5% in the Ledoit-Wolf test against it after Holm's correction for the 5. Where a rule does not know
yet, the yardstick stands in, as in TG-76.

Diagnostics, no trials: the predictive regressions, `hold`, the split of the yardstick into tilt and timing, and `no_trend`: the Sharpe ratio the
yardstick makes in histories where every market keeps its own mean and its volatility but has no trend. Added after the first run: the regressions
and `no_trend` once more for 1985-2015, the years of Paper 1, and for everything since 1985.
"""
import argparse
import json
import math
import os
from unittest.mock import patch

import numpy as np

from pradolab.backtest.compare import discoveries, sharpe_diff
from pradolab.backtest.reality import sharpe_se
from pradolab.xs import turns
from pradolab.xs.turning.__main__ import world
from research.chain_models import holm

YEAR = 252


def history(c, r) -> np.ndarray:
    out = np.full(len(r), np.nan)
    out[YEAR:] = np.sign(np.cumsum(r)[YEAR:])
    return out


def own(c, r) -> np.ndarray:
    total, n = np.r_[0.0, np.cumsum(r)], np.arange(1, len(r) + 1)
    out = np.full(len(r), np.nan)
    last = (total[YEAR:] - total[:-YEAR]) / YEAR  # of the days up to YEAR - 1, YEAR, ...
    out[2 * YEAR - 1:] = np.sign(last - total[YEAR:] / n[YEAR - 1:])[YEAR:]
    return out


def score(c, r) -> np.ndarray:
    """The last year's log return in standard deviations of a year, known at each close."""
    out = np.full(len(c), np.nan)
    out[YEAR:] = np.log(c[YEAR:] / c[:-YEAR])
    return out / (turns.volatility(r) * math.sqrt(YEAR))


def band(enter: float, leave: float):
    def fn(c, r):
        out, side = np.full(len(c), np.nan), 0.0
        for t, s in enumerate(score(c, r)):
            if math.isnan(s):
                continue
            if abs(s) > enter:
                side = math.copysign(1.0, s)
            elif side * s < leave:
                side = 0.0
            out[t] = side
        return out
    return fn


def width(cost: float, strength: float = 0.35, days: int = YEAR) -> float:
    """How far past zero the score must go before turning a position of one unit of daily volatility around pays. The score s moves like a random
    walk of variance v = 2 / days a day (one return enters, one leaves), a position earns a * s a day with a = strength / sqrt(days). What being long
    is worth over being short solves v / 2 * g'' + 2 a s = 0 with g = 2 * cost and g' = 0 at the edge, so edge^3 = 3 cost v / (2 a)."""
    return (1.5 * cost * (2 / days) / (strength / math.sqrt(days))) ** (1 / 3)


TRIALS = {"history": history, "own": own, "band 0.2/-0.2": band(0.2, -0.2), "band 0.4/-0.4": band(0.4, -0.4), "band 0.2/0": band(0.2, 0.0)}


def books(m, fns: dict) -> dict:
    """{name: (weekly returns of all markets together, {kind: weekly returns})}, the yardstick and a constant long position first."""
    fns = {"trend12": turns.trend12, "hold": lambda c, r: np.ones(len(c))} | fns
    x = {k: turns.exposures(m, turns.Method(fn)) for k, fn in fns.items()}
    return {k: turns.together(m, turns.weekly(m, [np.where(np.isfinite(a), a, b) for a, b in zip(v, x["trend12"])])) for k, v in x.items()}


def monthly(m) -> tuple[np.ndarray, np.ndarray]:
    """([T x M] log return of each calendar month, [T x M] daily volatility at its last close)."""
    month = ((m.day - 1).astype("datetime64[ms]").astype("datetime64[M]")).astype(int)  # a row is the midnight that ends its day
    month -= month[0]
    ret, vol = np.full((2, month[-1] + 1, len(m.name)), np.nan)
    for i in range(len(m.name)):
        rows = np.flatnonzero(np.isfinite(m.r[:, i]))
        at, lr = month[rows], np.log1p(m.r[rows, i])
        ret[at[0] + 1:at[-1] + 1, i] = np.bincount(at - at[0], lr)[1:]  # the first month is not whole
        vol[at, i] = turns.volatility(m.r[rows, i])  # the last row of a month is the one that stays
    return ret, vol


def pairs(u, before, sign: bool) -> tuple[np.ndarray, np.ndarray]:
    """(y, x) of the paper's regression: next month's return over the volatility known before it, and the last 12 months' return over the volatility a
    month ago, or only its sign. `u` is a month's return over `before`, the volatility at the end of the month before."""
    raw = u * before
    total = np.cumsum(np.nan_to_num(raw), axis=0)
    past = total - np.r_[np.zeros((12, raw.shape[1])), total[:-12]]
    count = np.cumsum(np.isfinite(raw), axis=0)
    past[count - np.r_[np.zeros((12, raw.shape[1])), count[:-12]] < 12] = np.nan
    x = np.sign(past) + 0 * before if sign else past / before
    return u[1:], x[:-1]


def pooled(y, x, own_mean: bool) -> tuple[float, float, float]:
    """(slope, its plain t-value, its t-value with months as clusters) of one regression for all markets, with a constant each or one for all."""
    ok = np.isfinite(y + x)
    n = ok.sum(axis=0) if own_mean else ok.sum()
    axis = 0 if own_mean else None
    y, x = (np.where(ok, v, 0.0) for v in (y, x))
    y, x = (np.where(ok, v - v.sum(axis=axis) / np.maximum(n, 1), 0.0) for v in (y, x))
    sxx = (x ** 2).sum()
    if not sxx > 1e-12:
        return math.nan, math.nan, math.nan
    b = (x * y).sum() / sxx
    e = y - b * x
    free = ok.sum() - 1 - (np.sum(n > 0) if own_mean else 1)
    return float(b), float(b / math.sqrt((e ** 2).sum() / free / sxx)), float(b * sxx / math.sqrt(((x * e).sum(axis=1) ** 2).sum()))


def tvalues(y, x, kind) -> dict:
    """{what: t-value}: the plain and the clustered one of all markets with one constant and with one each, the clustered one per kind, and each
    market's own."""
    out = {}
    for own_mean in (False, True):
        for k, t in zip(("plain", "months"), pooled(y, x, own_mean)[1:]):
            out[f"{'own means' if own_mean else 'one mean'}, {k}"] = t
    for k in dict.fromkeys(kind):
        out[f"own means, months, {k}"] = pooled(y[:, kind == k], x[:, kind == k], True)[2]
    return out | {i: pooled(y[:, [i]], x[:, [i]], True)[2] for i in range(y.shape[1])}


def regressions(m, draws: int = 1000, seed: int = 0) -> dict:
    """The regressions of the paper and what luck makes of them. In the redrawn histories nothing can be forecast: each month keeps its size and what
    the markets did together, but its deviation from each market's mean gets a random sign, one for all markets, and the 12-month returns are made anew.
    `printed` is the critical value as the tables of the paper's appendix make it: pairs (y, x) redrawn market by market with the slope left in."""
    ret, vol = monthly(m)
    before = np.r_[np.full((1, vol.shape[1]), np.nan), vol[:-1]]
    u, kind = ret / before, np.array(m.kind)
    mean, rng, out = np.nanmean(u, axis=0), np.random.default_rng(seed), {}
    signs = rng.choice([-1.0, 1.0], (draws, len(u), 1))
    for sign in (False, True):
        y, x = pairs(u, before, sign)
        seen = tvalues(y, x, kind)
        luck = [tvalues(*pairs(mean + s * (u - mean), before, sign), kind) for s in signs]
        luck = {k: np.array([v[k] for v in luck]) for k in seen}
        got = {k: {"t": t, "critical": float(np.nanquantile(luck[k], 0.975)), "luck_mean": float(np.nanmean(luck[k])), "p": p_of(t, luck[k])}
               for k, t in seen.items()}
        for own_mean, k in ((False, "one mean, plain"), (True, "own means, plain")):
            got[k]["slope"] = pooled(y, x, own_mean)[0]
            got[k]["printed"] = float(np.quantile([pooled(*again(y, x, rng), own_mean)[1] for _ in range(draws)], 0.975))
        alone = {str(name): got.pop(i) for i, name in enumerate(m.name)}
        t, p = (np.array([v[k] for v in alone.values()]) for k in ("t", "p"))
        got["alone"] = {"above_0": int((t > 0).sum()), "above_1.96": int((t > 1.96).sum()), "p_below_5": int((p < 0.05).sum()),
                        "believed": int(discoveries(p).sum()), "markets": alone}
        out["sign" if sign else "size"] = got
    return out


def again(y, x, rng) -> tuple[np.ndarray, np.ndarray]:
    """Each market's pairs drawn with replacement, whatever the others do."""
    a, b = np.full((2, *y.shape), np.nan)
    for i in range(y.shape[1]):
        rows = np.flatnonzero(np.isfinite(y[:, i] + x[:, i]))
        drawn = rng.choice(rows, len(rows))
        a[rows, i], b[rows, i] = y[drawn, i], x[drawn, i]
    return a, b


def p_of(seen: float, luck) -> float:
    """How often luck does as well; NaN draws (a market that only ever rose has no slope on the sign) are left out."""
    luck = luck[np.isfinite(luck)]
    return float((np.sum(luck >= seen) + 1) / (len(luck) + 1)) if math.isfinite(seen) else math.nan


def no_trend(m, draws: int, seed: int = 0) -> np.ndarray:
    """[draws x 2] Sharpe ratios of `trend12` and of `trend12` less `hold` in histories without a trend: the deviations of a month from each market's mean
    get one random sign for all its days and markets."""
    month = ((m.day - 1).astype("datetime64[ms]").astype("datetime64[M]")).astype(int)
    mean, rng, out = np.nanmean(m.r, axis=0), np.random.default_rng(seed), []
    for _ in range(draws):
        s = rng.choice([-1.0, 1.0], month[-1] - month[0] + 1)[month - month[0], None]
        b = books(type(m)(**{**vars(m), "r": np.maximum(mean + s * (m.r - mean), -0.95)}), {})
        out.append([turns.sharpe(b["trend12"][0]), turns.sharpe(b["trend12"][0]) - turns.sharpe(b["hold"][0])])
    return np.array(out)


def cut(m, first: int, last: int):
    """The markets in the years `first` to `last`, those with two years of days at least."""
    year = (m.day - 1).astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    rows = (year >= first) & (year <= last)
    some = np.isfinite(m.r[rows]).sum(axis=0) >= 2 * YEAR
    return type(m)(m.name[some], m.kind[some], m.day[rows], m.r[rows][:, some], m.price[rows][:, some], m.curve[rows])


def split(m) -> dict:
    """The yardstick as a tilt (each market's average position, known only afterwards) and the timing around it: both weekly and before costs."""
    x = turns.exposures(m, turns.Method(turns.trend12))
    still = [np.where(np.isfinite(v), np.nanmean(v), np.nan) for v in x]
    with patch.dict(turns.COST, dict.fromkeys(turns.COST, 0.0)):
        whole, tilt = (turns.together(m, turns.weekly(m, v)) for v in (x, still))
    got = lambda a, b: {"share_of_tilt": float(b.mean() / a.mean()), "sharpe_tilt": turns.sharpe(b), "sharpe_timing": turns.sharpe(a - b)}  # noqa: E731
    return {"all": got(whole[0], tilt[0]), **{str(k): got(*(v[np.isfinite(v)] for v in (whole[1][k], tilt[1][k]))) for k in whole[1]},
            "long_share": float(np.mean(np.concatenate([v[np.isfinite(v)] > 0 for v in x])))}


def against(a, b) -> dict:
    """The part of the weekly returns `a` that is not `b`: Sharpe ratio of the rest and its t-value."""
    beta = np.cov(a, b)[0, 1] / b.var(ddof=1)
    rest = a - beta * b
    return {"beta": float(beta), "correlation": float(np.corrcoef(a, b)[0, 1]), "sharpe": turns.sharpe(rest),
            "t": float(rest.mean() / rest.std() / sharpe_se(rest))}


def verdicts(got: dict) -> dict:
    base, out = got["trend12"][0], {}
    for k in TRIALS:
        diff, p = sharpe_diff(got[k][0], base)
        out[k] = {"sharpe": turns.sharpe(got[k][0]), "gain": diff * math.sqrt(turns.WEEKS), "p": p}
    for k, p in zip(out, holm([v["p"] for v in out.values()])):
        out[k] |= {"p_holm": float(p), "passed": bool(out[k]["gain"] > 0 and p < 0.05)}
    return out


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m research.trend_there")
    for k in ("root", "coins", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--worlds", type=int, default=300)
    a = p.parse_args()
    m = world(a.root, a.coins)
    os.makedirs(a.out, exist_ok=True)

    def keep(name, v):
        with open(os.path.join(a.out, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(v, f, indent=1)
        print(f"== {name}\n{json.dumps(v, indent=1)}", flush=True)

    got = books(m, TRIALS)
    weeks = (m.day[0] // turns.WEEK_MS + np.arange(len(got["hold"][0]))) * turns.WEEK_MS
    decade = weeks.astype("datetime64[ms]").astype("datetime64[Y]").astype(int) // 10 * 10 + 1970
    np.savez_compressed(os.path.join(a.out, "weekly.npz"), week=weeks, **{k: v[0] for k, v in got.items()})
    keep("trials", verdicts(got))
    table = {k: {"all": turns.sharpe(x), "error": sharpe_se(x) * math.sqrt(turns.WEEKS), **{str(i): turns.sharpe(v) for i, v in kinds.items()},
                 **{f"{d}s": turns.sharpe(x[decade == d]) for d in np.unique(decade)}} for k, (x, kinds) in got.items()}
    keep("sharpes", table)
    keep("decomposition", {"split": split(m), "trend12 against hold": against(got["trend12"][0], got["hold"][0]),
                           "trend12 against history": against(got["trend12"][0], got["history"][0]), "own against hold": against(got["own"][0], got["hold"][0]),
                           "trend12 over hold": sharpe_diff(got["trend12"][0], got["hold"][0]), "history over hold": sharpe_diff(got["history"][0], got["hold"][0])})
    costs = {}
    for k in (0, 1, 3):
        with patch.dict(turns.COST, {i: v * k for i, v in turns.COST.items()}):
            costs[f"{k} x costs"] = {i: turns.sharpe(v[0]) for i, v in books(m, TRIALS).items()}
    keep("costs", costs)
    for years in ((1900, 2100), (1985, 2015), (1985, 2100)):
        part, name = cut(m, *years), "all" if years[0] == 1900 else f"{years[0]}-{min(years[1], 2026)}"
        keep(f"regressions {name}", regressions(part, a.draws))
        now, luck = books(part, {}), no_trend(part, a.worlds)
        seen = [turns.sharpe(now["trend12"][0]), turns.sharpe(now["trend12"][0]) - turns.sharpe(now["hold"][0])]
        keep(f"no_trend {name}", {"markets": len(part.name), "worlds": a.worlds, **{
            k: {"seen": v, "luck_mean": float(x.mean()), "luck_95": float(np.quantile(x, 0.95)), "p": p_of(v, x)}
            for k, v, x in zip(("sharpe", "over_hold"), seen, luck.T)}})


if __name__ == "__main__":
    main()
