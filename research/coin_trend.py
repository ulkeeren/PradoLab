r"""One trend number out of 28 chart indicators: does it pick coins better than plain momentum? (TG-95)

    python -m research.coin_trend --root E:\tgdata --panel E:\tgdata\xs\panel-2020-01-01-2026-12-15-top50-map1.npz --out E:\tgdata\xs\runs\cointrend-tg95

Fieberg, Liedtke, Poddig, Walker, Zaremba 2025, "A Trend Factor for the Cross Section of Cryptocurrency Returns" (JFQA 60). Each week every indicator, as a rank from -0.5
to 0.5, gets a regression of its own on the next week's returns; its slopes of the last 52 weeks are averaged. An elastic net (half L1, penalty by the
corrected AIC) of the returns on the 28 forecasts names those that help (weight above zero), and CTREND is their plain mean. Long the best fifth, short the
worst, weekly: 3.87% a week, Sharpe 1.94, 2015-2022, before costs, filled at the very price that makes the signal, the 1% most extreme returns left out.

Ours: the 50 coins of the daily panel that could be traded at the time (xs/panel.py, delisted ones included), those of them with 10 million dollars a day or more
over the 30 days before. We have no market values: the regressions, and the `dollars` books, weigh by those dollars. A decision every 7th midnight, filled an hour
later, 7 bps a side, funding as settled, from 2021 on. Slopes come from weeks that were over at the decision.
Fixed before the first run, 4 trials, each against its twin, the same book on the plain momentum of 21 days (the paper's yardstick too):
- `ctrend equal`, `ctrend dollars`: the paper's number; every coin of a fifth alike, or by its dollars (the paper weighs by market value).
- `average equal`, `average dollars`: the mean of all 28 forecasts without the net (its equation 9): does the choice of the indicators matter?
Where the net names nothing, all 28 are averaged. At least 10 coins for a regression, 26 weeks for a forecast; a missing indicator counts as the middle.
CTREND beats momentum if the mean gain in Sharpe over the 4 pairs is above zero with p < 5% (bootstrap of blocks of 20 days) and at double costs; a single pair with
Holm's p < 5% for the 4. Apart from that, it is more than the known factors if its return after costs has an alpha over market, size and momentum
(research/coin_factors.py, before costs, as there) with a one-sided p < 5% after Holm for the 4.
Counted nowhere: `no volume` (the 17 other indicators), fills a day later, the 6 other days of the week, and the table in the paper's own way, weekly and by dollars, filled at
the close, without costs, with and without the 1% of outliers, next to the paper's Table 2 and 3.
Added after the first run, and deciding nothing: all four books on each day of the week with their alphas, a seventh of the money on each day, and what is left of the alpha
without the 5 best days and before 2026.
"""
import argparse
import json
import math
import os
from statistics import NormalDist

import numpy as np
from sklearn.linear_model import enet_path

from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import lab, ohlcv
from pradolab.xs.panel import DailyPanel
from research import coin_factors
from research.chain_models import bootstrap, holm, p_of

WEEK, WINDOW, LEAST, COINS, DOLLARS, MOMENTUM = 7, 52, 26, 10, 1e7, 21
FIRST = int(np.datetime64("2021-01-01", "ms").astype(np.int64))
PAPER = {"rsi": 3.52, "stochRSI": 1.30, "stochK": 3.96, "stochD": 2.89, "cci": 3.80, "sma_3": -0.89, "sma_5": -2.90, "sma_10": -2.37, "sma_20": -3.13, "sma_50": -2.49,
         "sma_100": -0.96, "sma_200": 0.04, "macd": 2.16, "macd_signal": 2.25, "volsma_3": -0.21, "volsma_5": -0.66, "volsma_10": -0.16, "volsma_20": -0.81,
         "volsma_50": -1.58, "volsma_100": -1.68, "volsma_200": -1.54, "volmacd": 2.01, "volmacd_signal": 0.39, "chaikin": 1.12, "boll_low": -2.08, "boll_mid": -3.50,
         "boll_high": -2.41, "boll_width": 0.67}  # Table 2: a week's return of the best less the worst fifth, in %


# --- the 28 indicators (the paper's supplement, appendix A) ------------------------------------------------------------------

def mean(x, n: int) -> np.ndarray:
    """Mean of the last n rows; up to a fifth of them may be missing."""
    lagged = lambda v: v - np.vstack([np.zeros((min(n, len(v)), v.shape[1])), v[:-n]])  # noqa: E731
    k = lagged(np.cumsum(np.isfinite(x), axis=0).astype(float))
    return np.where(k >= 0.8 * n, lagged(np.cumsum(np.nan_to_num(x), axis=0)) / np.maximum(k, 1), np.nan)


def ends(x, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(lowest, highest) of the last n rows, all of them known."""
    w = np.lib.stride_tricks.sliding_window_view(x, n, axis=0)
    head = np.full((n - 1, x.shape[1]), np.nan)
    return np.vstack([head, w.min(axis=2)]), np.vstack([head, w.max(axis=2)])


def ema(x, n: int) -> np.ndarray:
    """With the paper's weight of 1 / (1 + n) for the new value, not the usual 2 / (1 + n)."""
    out, now = np.empty(x.shape), np.full(x.shape[1], np.nan)
    for t, v in enumerate(x):
        now = np.where(np.isnan(now), v, np.where(np.isnan(v), now, now + (v - now) / (1 + n)))
        out[t] = now
    return out


def indicators(o) -> dict[str, np.ndarray]:
    high, low, p, v = (o[k] for k in ("high", "low", "close", "volume"))
    change = np.vstack([np.full(p.shape[1], np.nan), np.diff(p, axis=0)])
    up, down = (mean(np.where(np.isnan(change), np.nan, np.maximum(s * change, 0)), 14) for s in (1, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100 * up / (up + down)
        (a, b), lo, hi = ends(rsi, 14), ends(low, 14)[0], ends(high, 14)[1]
        k, typical, mid = (p - lo) / (hi - lo), (p + high + low) / 3, mean(p, 20)
        base = mean(typical, 20)
        away = np.full(p.shape, np.nan)
        away[19:] = np.abs(np.lib.stride_tricks.sliding_window_view(typical, 20, axis=0) - base[19:, :, None]).mean(axis=2)
        sd = spread(p, 20)
        macd, volmacd = ((ema(x, 12) - ema(x, 26)) / ema(x, 12) for x in (p, v))
        flow = np.where(high > low, ((p - low) - (high - p)) / (high - low), 0.0) * v
        out = {"rsi": rsi, "stochRSI": (rsi - a) / (b - a), "stochK": k, "stochD": mean(k, 3), "cci": (typical - base) / (0.015 * away),
               **{f"sma_{n}": mean(p, n) / p for n in (3, 5, 10, 20, 50, 100, 200)}, "macd": macd, "macd_signal": macd - ema(macd, 9),
               **{f"volsma_{n}": mean(v, n) / v for n in (3, 5, 10, 20, 50, 100, 200)}, "volmacd": volmacd, "volmacd_signal": volmacd - ema(volmacd, 9),
               "chaikin": mean(flow, 21) / mean(v, 21), "boll_low": (mid - 2 * sd) / p, "boll_mid": mid / p, "boll_high": (mid + 2 * sd) / p, "boll_width": 4 * sd / mid}
    return {n: np.where(np.isfinite(x) & np.isfinite(p), x, np.nan) for n, x in out.items()}


def spread(p, n: int) -> np.ndarray:
    """Standard deviation of the last n closes, all of them known."""
    return np.vstack([np.full((n - 1, p.shape[1]), np.nan), np.lib.stride_tricks.sliding_window_view(p, n, axis=0).std(axis=2)])


# --- the forecasts ------------------------------------------------------------------------------------------------------------

def slopes(Z, y, w) -> np.ndarray:
    """[J] the slope of `y` on each column of `Z` alone, weighted by `w`; NaN with fewer than COINS coins."""
    ok = np.isfinite(Z) & np.isfinite(y)[:, None]
    v, Z, y = np.where(ok, w[:, None], 0.0), np.where(ok, Z, 0.0), np.nan_to_num(y)[:, None]
    total = np.maximum(v.sum(axis=0), 1e-300)
    zc, yc = Z - (v * Z).sum(axis=0) / total, y - (v * y).sum(axis=0) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok.sum(axis=0) >= COINS, (v * zc * yc).sum(axis=0) / (v * zc ** 2).sum(axis=0), np.nan)


def named(X, y, w) -> np.ndarray:
    """[J] which columns of `X` the elastic net gives a weight above zero, at the penalty with the lowest corrected AIC. `w` sums to the number of rows."""
    X = X - np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average(X ** 2, axis=0, weights=w))
    use = sd > 1e-12
    A, b = X[:, use] / sd[use] * np.sqrt(w)[:, None], (y - np.average(y, weights=w)) * np.sqrt(w)
    n, most = len(y), np.abs(A.T @ b).max(initial=0) / len(y) / 0.5
    out = np.zeros(X.shape[1], bool)
    if not most > 0:
        return out
    coef = enet_path(A, b, l1_ratio=0.5, alphas=np.geomspace(most, most / 1000, 100))[1]
    k = (coef != 0).sum(axis=0) + 1
    aicc = n * np.log(((b[:, None] - A @ coef) ** 2).mean(axis=0)) + 2 * k + 2 * k * (k + 1) / (n - k - 1)
    out[use] = coef[:, aicc.argmin()] > 0
    return out


class Weeks:
    """What is known at every 7th midnight: the coins, their dollars, the ranks of their indicators, and the week after."""

    def __init__(self, p, o, x: dict, offset: int = 0):
        self.p, self.names = p, list(x)
        dollars = mean(np.nan_to_num(o["volume"]), 30)
        self.rows = np.arange(offset, len(p.day), WEEK)
        self.ok = p.universe[self.rows] & (np.nan_to_num(dollars[self.rows]) >= DOLLARS) & np.isfinite(p.close[self.rows])
        self.w = np.where(self.ok, dollars[self.rows], 0.0)
        self.Z = np.stack([lab.xs_rank(v[self.rows], self.ok) for v in x.values()], axis=2) - 0.5
        ahead = np.full(self.ok.shape, np.nan)
        whole = self.rows[:np.searchsorted(self.rows, len(p.day) - WEEK)]
        ahead[:len(whole)] = p.close[whole + WEEK] / p.close[whole] - 1
        self.y = np.where(self.ok, ahead, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            past = np.vstack([np.full((MOMENTUM, p.close.shape[1]), np.nan), np.log(p.close[MOMENTUM:] / p.close[:-MOMENTUM])])
        self.momentum = np.where(self.ok, past[self.rows], np.nan)
        self.slope = np.array([slopes(z, y, w) for z, y, w in zip(self.Z, self.y, self.w)])

    def forecasts(self, use=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """([W x N] CTREND, the same of all indicators, [W x J] which ones the net named); `use`: only these columns."""
        use = np.ones(len(self.names), bool) if use is None else use
        best, every, chosen = np.full(self.ok.shape, np.nan), np.full(self.ok.shape, np.nan), np.zeros((len(self.rows), len(self.names)), bool)
        for i in range(len(self.rows)):
            past = np.arange(max(i - WINDOW, 0), i)  # the week begun at i - 1 ends with the close at i
            known = np.isfinite(self.slope[past]).sum(axis=0)
            if not (self.ok[i].any() and known[use].max(initial=0) >= LEAST):
                continue
            good = use & (known >= LEAST)
            b = np.where(good, np.nansum(self.slope[past], axis=0) / np.maximum(known, 1), 0.0)
            at = [(t, np.flatnonzero(np.isfinite(self.y[t]))) for t in past]
            at = [(t, k) for t, k in at if len(k) >= COINS]
            X = np.concatenate([np.nan_to_num(self.Z[t, k]) for t, k in at]) * b
            y = np.concatenate([self.y[t, k] - np.average(self.y[t, k], weights=self.w[t, k]) for t, k in at])
            w = np.concatenate([self.w[t, k] / self.w[t, k].sum() for t, k in at])
            chosen[i] = named(X, y, w / w.mean()) & good
            part, ok = np.nan_to_num(self.Z[i]) * b, self.ok[i]
            every[i, ok] = part[ok][:, good].mean(axis=1)
            best[i, ok] = part[ok][:, chosen[i] if chosen[i].any() else good].mean(axis=1)
        return best, every, chosen

    def book(self, score, dollars: bool, late: int = 0) -> np.ndarray:
        """[T x N] weights, half long the best fifth and half short the worst, NaN between the decisions; `late`: days that the order waits."""
        out = np.full(self.p.close.shape, np.nan)
        w = lab.long_short(score, self.ok)
        if dollars:
            w = w * self.w
            for s in (1, -1):
                side = np.maximum(s * w, 0)
                w = np.where(s * w > 0, s * 0.5 * side / np.maximum(side.sum(axis=1, keepdims=True), 1e-300), w)
        rows = self.rows + late
        out[rows[rows < len(out)]] = w[rows < len(out)]
        return out

    def best_less_worst(self, score, weeks, out_of_sight=None) -> np.ndarray:
        """[weeks] the paper's own number: a dollar in the best fifth less one in the worst, by dollars, close to close, no costs."""
        ok = np.isfinite(self.y) & (True if out_of_sight is None else ~out_of_sight)
        both = np.where(ok, score, np.nan)
        w = lab.long_short(both[weeks], ok[weeks]) * self.w[weeks]
        y = np.nan_to_num(self.y[weeks])
        of = lambda s: (np.maximum(s * w, 0) * y).sum(axis=1) / np.maximum(np.maximum(s * w, 0).sum(axis=1), 1e-300)  # noqa: E731
        return of(1) - of(-1)


# --- the study ----------------------------------------------------------------------------------------------------------------

def weekly(x) -> dict:
    return {"weeks": len(x), "mean_%": float(100 * x.mean()), "t": float(x.mean() / x.std(ddof=1) * math.sqrt(len(x))), "sharpe": float(x.mean() / x.std(ddof=1) * math.sqrt(52))}


def as_printed(s: Weeks, best, first: int) -> dict:
    """The factor and its parts in the paper's own way, in the months that both have and in those after it."""
    when, out = s.p.day[s.rows], {}
    until = int(np.datetime64("2022-06-01", "ms").astype(np.int64))
    live = (s.rows >= first) & (s.rows + WEEK < len(s.p.day))
    for name, weeks in (("until May 2022", live & (when < until)), ("since June 2022", live & (when >= until))):
        y = s.y[weeks]
        lo, hi = np.nanquantile(y, [0.005, 0.995])
        wild = (s.y < lo) | (s.y > hi)
        single = {n: float(100 * s.best_less_worst(s.Z[:, :, j], weeks).mean()) for j, n in enumerate(s.names)}
        out[name] = {"ctrend": weekly(s.best_less_worst(best, weeks)), "ctrend without the outliers": weekly(s.best_less_worst(best, weeks, wild)),
                     "momentum": weekly(s.best_less_worst(s.momentum, weeks)), "momentum without the outliers": weekly(s.best_less_worst(s.momentum, weeks, wild)),
                     "indicators": single, "correlation with Table 2": float(np.corrcoef([single[n] for n in PAPER], list(PAPER.values()))[0, 1]),
                     "same sign as Table 2": int(sum(single[n] * v > 0 for n, v in PAPER.items()))}
    return out


def left(net, F) -> dict:
    return {"sharpe": lab.summary(net)["sharpe"], "alpha_t": float(coin_factors.regress(net[:, None], F)["t"][0])}


def run(root, panel: str, out: str) -> dict:
    p = DailyPanel.load(panel)
    o = ohlcv.load(root, p)
    R, x = lab.hold_returns(p), indicators(o)
    s = Weeks(p, o, x)
    best, every, chosen = s.forecasts()
    some = np.isfinite(best).any(axis=1)
    first = int(s.rows[np.flatnonzero(some & (p.day[s.rows] >= FIRST))[0]])
    quiet = np.array([not n.startswith(("vol", "chaikin")) for n in s.names])
    scores = {"ctrend": best, "average": every, "momentum": s.momentum, "no volume": s.forecasts(quiet)[0]}
    res = {f"{n} {w}{late}": lab.evaluate(p, s.book(v, w == "dollars", bool(late)), start=first, R=R)
           for n, v in scores.items() for w in ("equal", "dollars") for late in ("", ", a day later")}
    factors = {n: coin_factors.earned(p, w, first, R) for n, w in coin_factors.books(p, o["volume"]).items()}
    F = {k: np.column_stack([factors[n][k] for n in coin_factors.NAMES]) for k in ("before_costs", "net")}
    trials = [f"{n} {w}" for n in ("ctrend", "average") for w in ("equal", "dollars")]
    twins = [f"momentum {t.split()[1]}" for t in trials]
    column = lambda names, cost: np.column_stack([res[n]["net"] - cost * res[n]["fees"] for n in names])  # noqa: E731
    gain, draws = bootstrap(column(twins, 0), column(trials, 0))
    double = bootstrap(column(twins, 1), column(trials, 1))[0]
    a, cheap = (coin_factors.regress(column(trials, 0), F[k]) for k in ("before_costs", "net"))
    up = [1 - NormalDist().cdf(t) for t in a["t"]]
    pairs = {}
    for i, (t, q, alpha_p) in enumerate(zip(trials, holm(p_of(draws)), holm(up))):
        pairs[t] = {"gain": float(gain[i]), "gain_double_costs": float(double[i]), "p": float(p_of(draws)[i]), "holm": float(q),
                    "passes": bool(gain[i] > 0 and q < 0.05 and double[i] > 0), "alpha_a_year": float(a["alpha"][i]), "alpha_t": float(a["t"][i]),
                    "alpha_holm": float(alpha_p), "alpha_passes": bool(alpha_p < 0.05), "betas": dict(zip(coin_factors.NAMES, a["beta"][:, i].tolist())),
                    "r2": float(a["r2"][i]), "alpha_t_over_factors_after_costs": float(cheap["t"][i])}
    m = draws.mean(axis=1)
    whole = {"gain": float(gain.mean()), "interval": np.quantile(m, [0.025, 0.975]).tolist(), "p": float(p_of(m[:, None])[0]), "gain_double_costs": float(double.mean())}
    whole["passes"] = bool(whole["gain"] > 0 and whole["p"] < 0.05 and whole["gain_double_costs"] > 0)
    seven = {n: [] for n in [*trials, *dict.fromkeys(twins)]}
    for k in range(WEEK):
        other = Weeks(p, o, x, (int(s.rows[0]) + k) % WEEK) if k else s
        f = {**dict(zip(("ctrend", "average"), other.forecasts()[:2] if k else (best, every))), "momentum": other.momentum}
        for n, nets in seven.items():
            nets.append(lab.evaluate(p, other.book(f[n.split()[0]], n.endswith("dollars")), start=first, R=R)["net"])
    days = {n: {"each": [left(v, F["before_costs"]) for v in nets], "a seventh on each": left(np.mean(nets, axis=0), F["before_costs"])} for n, nets in seven.items()}
    now = res[trials[0]]["day"] < np.datetime64("2026-01-01", "ms").astype(np.int64)
    for t in trials:
        x1, tamed = res[t]["net"], res[t]["net"].copy()
        tamed[np.argsort(x1)[-5:]] = 0
        pairs[t] |= {"without the 5 best days": left(tamed, F["before_costs"]), "before 2026": left(x1[now], F["before_costs"][now])}
    live = some & (s.rows >= first)
    found = {"first day": str(np.datetime64(int(p.day[first]), "ms").astype("datetime64[D]")), "coins a week": float(s.ok[live].sum(axis=1).mean()),
             "trials together": whole, "pairs": pairs,
             "books": {n: {**r["metrics"], "sharpe_double_costs": lab.summary(r["net"] - r["fees"])["sharpe"], "yearly": lab.yearly(r["day"], r["net"])} for n, r in res.items()},
             "factors": {n: {"sharpe_before_costs": lab.summary(r["before_costs"])["sharpe"], "sharpe": lab.summary(r["net"])["sharpe"]} for n, r in factors.items()},
             "each day of the week": days, "as printed": as_printed(s, best, first),
             "named by the net": {"a week": float(chosen[live].sum(axis=1).mean()), "nothing": float((~chosen[live].any(axis=1)).mean()),
                                  **dict(sorted(zip(s.names, chosen[live].mean(axis=0).tolist()), key=lambda v: -v[1]))}}
    os.makedirs(out, exist_ok=True)
    atomic_write(os.path.join(out, "nets.npz"), lambda f: np.savez_compressed(f, day=res[trials[0]]["day"], **{n: r["net"] for n, r in res.items()}, factors=F["before_costs"]))
    atomic_write(os.path.join(out, "result.json"), lambda f: f.write(json.dumps(found, indent=1).encode()))
    return found


def show(found: dict):
    print(f"from {found['first day']}, {found['coins a week']:.0f} coins a week")
    for n, m in found["books"].items():
        print(f"{n:32} Sharpe {m['sharpe']:+.2f}, before costs {m['sharpe_before_costs']:+.2f}, double {m['sharpe_double_costs']:+.2f}, turnover {m['turnover_per_year']:.0f}, "
              f"drawdown {m['max_drawdown']:.0%}", " ".join(f"{v:+.2f}" for v in m["yearly"].values()))
    for k in ("trials together", "pairs", "factors", "each day of the week", "as printed", "named by the net"):
        print(f"{k}: {json.dumps(found[k])}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("root", "panel", "out"):
        a.add_argument(f"--{k}", required=True)
    a = a.parse_args()
    background()
    show(run(a.root, a.panel, a.out))


if __name__ == "__main__":
    main()
