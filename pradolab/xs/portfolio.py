"""How to split the risk over stocks, bonds, currencies, gold and coins: every rule on the same markets and costs (TG-77, TG-82).

    python -m pradolab.xs.portfolio --root E:\\tgdata --coins PANEL.npz

Two books, because a split needs something to split:
- `hold`: long only what pays its holder a premium for its risk: stocks, bonds, gold and coins. Currencies stay out: the panel
  has only their spot change, not the interest a holder earns.
- `trend`: every market, long after a year of gains and short after a year of losses (Moskowitz, Ooi & Pedersen 2012).

A rule is `fn(W) -> [N]` from a `Window` of the past in which each market is already turned the way it is held: a short bond is a
market of its own with the opposite return. So one rule serves both books, and a weight below zero goes against the book.

The calendar is that of US stocks: rows are the days they were open, a coin's return over a weekend is part of Monday's. On the
last row of a month a rule sees closes up to that row; its weights are traded at the close of the NEXT row and drift with prices
until the next month. Each book is scaled to 10% volatility a year, measured on the last 60 days of the very weights, at most
`MOST` times the capital. Returns are in excess of financing, costs are those of `turns.COST`. A market takes part once it
has `LOOK` days behind it.
"""
import argparse
import bisect
import json
import math
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property, partial

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from ..backtest.hrp import hrp, min_variance_long
from ..backtest.reality import reality_check
from . import markets as mk
from . import panel
from .alloc import erc, ivp, nco
from .turns import COST

LOOK, FAST, YEAR = 252, 60, 252
TARGET, MOST = 0.10, 5.0
PAYS = ("stocks", "bonds", "gold", "coins")


@dataclass(frozen=True)
class Window:
    r: np.ndarray  # [LOOK x N] daily returns up to the decision, turned the way each market is held
    kind: np.ndarray  # [N]
    alike: Callable = None  # () -> the Window of the days that followed a state like today's, see `states`

    @cached_property
    def vol(self) -> np.ndarray:
        """[N] volatility a day, EWMA of the squares with a centre of mass of 60 days."""
        a = (60 / 61) ** np.arange(len(self.r))[::-1]
        return np.sqrt(np.maximum(a @ self.r ** 2 / a.sum(), 1e-12))

    @cached_property
    def weeks(self) -> np.ndarray:
        """[LOOK - 4 x N] overlapping returns of five days: markets close hours apart, so correlations of single days come out
        too small."""
        z = np.cumsum(np.vstack([np.zeros(self.r.shape[1]), self.r]), axis=0)
        return z[5:] - z[:-5]

    @cached_property
    def five(self) -> np.ndarray:
        """`weeks` in units of each market's volatility."""
        x = self.weeks - self.weeks.mean(axis=0)
        return x / np.maximum(x.std(axis=0), 1e-12)

    @cached_property
    def corr(self) -> np.ndarray:
        return self.five.T @ self.five / len(self.five)

    def cov(self, corr=None) -> np.ndarray:
        return (self.corr if corr is None else corr) * np.outer(self.vol, self.vol)


@dataclass(frozen=True)
class Grid:
    """The panel on the days US stocks were open."""
    day: np.ndarray
    x: np.ndarray  # [T x M] returns between those days, NaN before a market's first
    price: np.ndarray
    ends: np.ndarray  # rows that end a month
    state: np.ndarray = None  # [T], see `states`


def grid(m) -> Grid:
    rows = np.flatnonzero(np.isfinite(m.r[:, m.name.tolist().index("US stocks")]))
    price = m.price[rows]
    month = (m.day[rows] - 1).astype("M8[ms]").astype("M8[M]").astype(int)  # a row is the midnight that ends its date
    x = np.vstack([np.full(price.shape[1], np.nan), price[1:] / price[:-1] - 1])
    return Grid(m.day[rows], x, price, np.flatnonzero(np.diff(month)), states(m, x))


def sides(m, g: Grid, book: str, kinds=tuple(COST), look: int = LOOK) -> np.ndarray:
    """[T x M] 1 or -1, the way each market is held after each close; 0: not part of the book (yet)."""
    if book == "hold":
        out = np.where(np.isin(m.kind, PAYS), 1.0, 0.0) * np.ones(g.x.shape)
    else:
        out = np.zeros(g.x.shape)
        out[YEAR:] = np.sign(np.nan_to_num(g.price[YEAR:] / g.price[:-YEAR] - 1))
    on = np.isfinite(g.x)
    seen = np.cumsum(on, axis=0)
    alive = seen - np.vstack([np.zeros((5, on.shape[1]), int), seen[:-5]]) > 0  # delisted: out within a week
    return np.where((seen >= look) & alive & np.isin(m.kind, kinds), out, 0.0)


def states(m, x) -> np.ndarray:
    """[T] four states known at each close, -1 before the first: are US stocks more volatile than at their median so far, and do
    they move with bonds? Both over `FAST` days."""
    bonds = x[:, m.kind == "bonds"]
    n = np.isfinite(bonds).sum(axis=1)
    a, b = x[:, m.name.tolist().index("US stocks")], np.where(n > 0, np.nansum(bonds, axis=1) / np.maximum(n, 1), np.nan)
    out, seen = np.full(len(a), -1), []
    for t in range(FAST, len(a)):
        u, v = a[t - FAST + 1:t + 1], b[t - FAST + 1:t + 1]
        vol = u.std()
        bisect.insort(seen, vol)
        if np.isfinite(v).all():
            out[t] = 2 * (vol > seen[len(seen) // 2]) + ((u - u.mean()) @ v > 0)
    return out


def decide(m, g: Grid, side, fn, start: int = 0, look: int = LOOK) -> tuple[np.ndarray, np.ndarray]:
    """(rows, [months x M] weights, signed and scaled): what the rule wants at the end of each month."""
    x, state = np.nan_to_num(g.x), g.state
    rows = g.ends[g.ends >= max(start, look - 1)]
    out = np.zeros((len(rows), x.shape[1]))
    for k, t in enumerate(rows):
        on = np.flatnonzero(side[t])
        if not len(on):
            continue
        s = side[t, on]
        now = Window(x[t - look + 1:t + 1, on] * s, m.kind[on])

        def alike():
            after = np.flatnonzero(state[:t] == state[t]) + 1
            after = after[np.isfinite(g.x[np.ix_(after, on)]).all(axis=1)][-look:]
            return Window(x[np.ix_(after, on)] * s, m.kind[on]) if state[t] >= 0 and len(after) >= look // 2 else now
        w = np.asarray(fn(replace(now, alike=alike)), dtype=float)
        if np.abs(w).sum() > 0:
            w = w / np.abs(w).sum()
            vol = (x[t - FAST + 1:t + 1, on] @ (w * s)).std() * math.sqrt(YEAR)
            out[k, on] = w * s * min(TARGET / max(vol, 1e-9), MOST)
    return rows, out


def trade(m, g: Grid, rows, weights) -> dict:
    """{"gross", "traded" (cost at the prices of `COST`), "borrowed" (exposure above the capital)} [T], and "turnover" a year."""
    x, cost = np.nan_to_num(g.x), np.array([COST[k] for k in m.kind]) / 1e4
    plan = dict(zip((rows + 1).tolist(), weights))  # the close after the decision
    held = np.zeros(x.shape[1])
    gross, paid, over, moved = (np.zeros(len(x)) for _ in range(4))
    for t in range(rows[0] + 1, len(x)):
        gross[t] = got = held @ x[t]
        over[t] = max(np.abs(held).sum() - 1, 0.0)
        held = held * (1 + x[t]) / (1 + got)
        if t in plan:
            move = np.abs(plan[t] - held)
            paid[t], moved[t], held = move @ cost, move.sum(), plan[t]
    return {"gross": gross, "paid": paid, "borrowed": over,
            "turnover": moved[rows[0] + 2:].sum() / ((len(x) - rows[0]) / YEAR)}


# ---- the rules: one setting each, written down before the first run (cards TG-77 and TG-82)


def _inside(w: Window, fn, across) -> np.ndarray:
    """`fn(cov)` inside each kind, `across(cov)` between the kinds' portfolios."""
    cov = w.cov()
    b = np.zeros((len(cov), len(set(w.kind))))
    for j, k in enumerate(dict.fromkeys(w.kind)):
        i = np.flatnonzero(w.kind == k)
        b[i, j] = fn(cov[np.ix_(i, i)])
    return b @ across(b.T @ cov @ b)


def _ivol(cov) -> np.ndarray:
    v = 1 / np.sqrt(np.diag(cov))
    return v / v.sum()


def _equal(cov) -> np.ndarray:
    return np.full(len(cov), 1 / len(cov))


def _toward_mean(corr, share: float = 0.5) -> np.ndarray:
    """Correlations moved halfway to their mean (Ledoit & Wolf 2004, with a fixed share)."""
    n = len(corr)
    mean = (corr.sum() - n) / max(n * (n - 1), 1)
    return (1 - share) * corr + share * (np.full((n, n), mean) + (1 - mean) * np.eye(n))


def max_diversification(w: Window) -> np.ndarray:
    return min_variance_long(w.corr) / w.vol


def markowitz(w: Window) -> np.ndarray:
    """The best past Sharpe ratio, long only: expected return = mean of the window. Here to show what sample means do."""
    cov, mu = w.cov(), w.r.mean(axis=0)
    step, x, y, k = 1 / np.linalg.eigvalsh(cov)[-1], np.zeros(len(mu)), np.zeros(len(mu)), 1.0
    for _ in range(3000):
        new = np.maximum(y - step * (cov @ y - mu), 0)
        k_new = (1 + math.sqrt(1 + 4 * k * k)) / 2
        y, x, k = new + (k - 1) / k_new * (new - x), new, k_new
    return x


def epo(share: float):
    """Pedersen, Babu & Levine 2021: the optimum when every held side is worth the same Sharpe ratio, with correlations moved
    `share` of the way to zero. 1 is inverse volatility, 0 is plain Markowitz."""
    def fn(w: Window) -> np.ndarray:
        n = len(w.kind)
        return np.linalg.solve((1 - share) * w.corr + (share + 1e-6) * np.eye(n), np.ones(n)) / w.vol
    return fn


def cvar(x, tail: float = 0.05) -> float:
    """Mean loss of the worst `tail` of the returns `x`."""
    a = np.sort(-np.asarray(x))[::-1]
    k = tail * len(a)
    return float((a[:int(k)].sum() + (k - int(k)) * a[int(k)]) / k)


def min_cvar(x, tail: float = 0.05) -> np.ndarray:
    """The long-only weights whose worst `tail` of the scenarios `x` [S x N] loses least (Rockafellar & Uryasev 2000)."""
    s, n = x.shape
    size = np.abs(x).mean()
    got = linprog(np.r_[np.zeros(n), 1, np.full(s, 1 / (tail * s))], sparse.hstack([-x / size, -np.ones((s, 1)), -sparse.eye(s)]).tocsr(), np.zeros(s),
                  [np.r_[np.ones(n), np.zeros(s + 1)]], [1], [(0, None)] * n + [(None, None)] + [(0, None)] * s, method="highs")
    return np.maximum(got.x[:n], 0)


def min_cdar(r, tail: float = 0.05) -> np.ndarray:
    """The long-only weights whose deepest `tail` of the drawdowns over the days `r` is smallest on average (Chekhlov, Uryasev &
    Zabarankin 2005; returns added up, not compounded)."""
    s, n = r.shape
    c, one, none = np.cumsum(r, axis=0) / np.abs(r).mean(), sparse.eye(s), sparse.csr_matrix((s, s))
    back = sparse.diags([np.ones(s - 1)], [-1], shape=(s, s))
    zero = np.zeros((s, 1))
    a = sparse.vstack([sparse.hstack([-c, -zero - 1, one, -one]),  # peak - wealth - alpha <= over
                       sparse.hstack([c, zero, -one, none]),  # wealth <= peak
                       sparse.hstack([np.zeros((s, n)), zero, back - one, none])]).tocsr()  # the peak never falls, and starts at 0
    got = linprog(np.r_[np.zeros(n), 1, np.zeros(s), np.full(s, 1 / (tail * s))], a, np.zeros(3 * s),
                  [np.r_[np.ones(n), np.zeros(2 * s + 1)]], [1], [(0, None)] * n + [(None, None)] + [(0, None)] * (2 * s), method="highs")
    return np.maximum(got.x[:n], 0)


def kinds_cvar(w: Window) -> np.ndarray:
    out = np.zeros(len(w.kind))
    for k in dict.fromkeys(w.kind):
        i = np.flatnonzero(w.kind == k)
        v = min_cvar(w.weeks[:, i])
        out[i] = v / max(cvar(w.weeks[:, i] @ v), 1e-6)
    return out


PLAIN = {"1/N": lambda w: _equal(w.corr), "kinds 1/N": lambda w: _inside(w, _equal, _equal), "ivol": lambda w: _ivol(w.cov()),
         "kinds ivol": lambda w: _inside(w, _ivol, _ivol)}
SHARES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
RULES = {"vt4": lambda w: _inside(w, lambda c: ivp(c ** 2), _ivol),  # 1 / variance squared inside a kind (Kirby & Ostdiek 2012)
         "erc": lambda w: erc(w.cov(), tol=1e-8),
         "kinds_erc": lambda w: _inside(w, partial(erc, tol=1e-8), partial(erc, tol=1e-8)),
         "minvar": lambda w: min_variance_long(w.cov(_toward_mean(w.corr))),
         "kinds_minvar": lambda w: _inside(w, min_variance_long, _ivol),
         "maxdiv": max_diversification, "hrp": lambda w: hrp(w.cov())[0], "nco": lambda w: nco(w.cov(), w.kind),
         "markowitz": markowitz, "epo0": epo(0.0), "epo50": epo(0.5), "epo75": epo(0.75),
         "cvar": lambda w: min_cvar(w.weeks), "kinds_cvar": kinds_cvar, "cdar": lambda w: min_cdar(w.r),
         "cvar_state": lambda w: min_cvar(w.alike().weeks), "minvar_state": lambda w: RULES["minvar"](w.alike())}
TRIALS = (*RULES, "epo_past", "brake")
BUDGET, LEAST = 0.15, 0.25  # brake: the fall from the year's peak at which the book is smallest, and that size
FIRST_CHOICE = 15 * YEAR  # epo_past: years of its own record before it chooses; half-way until then


def net(run: dict, times: float = 1.0, borrow: float = 0.0) -> np.ndarray:
    return run["gross"] - times * run["paid"] - run["borrowed"] * borrow / YEAR


def sharpe(x) -> float:
    return float(x.mean() / x.std() * math.sqrt(YEAR)) if x.std() > 0 else 0.0


def drawdown(x) -> float:
    """Deepest fall of the compounded returns, at 10% volatility."""
    c = np.cumprod(1 + x * 0.10 / math.sqrt(YEAR) / x.std())
    return float((c / np.maximum.accumulate(c)).min() - 1)


def bench(m, g: Grid, book: str, kinds, start: int, look: int = LOOK, names=None) -> dict:
    """{rule: run} with everything a run needs to be judged."""
    side = sides(m, g, book, kinds, look)
    out, tried = {}, {}
    for name, fn in {**PLAIN, **RULES}.items():
        if names is None or name in names:
            rows, w = decide(m, g, side, fn, start, look)
            out[name] = {**trade(m, g, rows, w), "weights": w, "rows": rows}
    if names is None or "epo_past" in names:
        for s in SHARES:
            rows, w = decide(m, g, side, epo(s), start, look)
            tried[s] = w, net(trade(m, g, rows, w))
        pick = np.array([[sharpe(x[rows[0] + 2:t + 1]) if t - rows[0] > FIRST_CHOICE else float(s == 0.5) for s, (_, x) in tried.items()]
                         for t in rows]).argmax(axis=1)
        w = np.array([tried[SHARES[p]][0][k] for k, p in enumerate(pick)])
        out["epo_past"] = {**trade(m, g, rows, w), "weights": w, "rows": rows, "share": np.array(SHARES)[pick]}
    if names is None or "brake" in names:
        rows, w = decide(m, g, side, PLAIN["kinds ivol"], start, look)
        c = np.cumsum(net(trade(m, g, rows, w)))
        w = w * np.array([np.clip(1 - (c[max(t - look, 0):t + 1].max() - c[t]) / BUDGET, LEAST, 1) for t in rows])[:, None]
        out["brake"] = {**trade(m, g, rows, w), "weights": w, "rows": rows}
    return out


def judge(m, g: Grid, book: str, kinds, start: int) -> list[dict]:
    """The rows of the table; the pass rule is the one of card TG-77."""
    runs = bench(m, g, book, kinds, start)
    first = next(iter(runs.values()))["rows"][0] + 2
    cut = lambda run, **k: net(run, **k)[first:]  # noqa: E731
    best = max(PLAIN, key=lambda n: sharpe(cut(runs[n])))
    unit = lambda x: x / x.std()  # equal risk  # noqa: E731
    weeks = lambda x: x[len(x) % 5:].reshape(-1, 5).sum(axis=1)  # noqa: E731
    base = unit(cut(runs[best]))
    test = reality_check(np.column_stack([weeks(unit(cut(runs[n])) - base) for n in TRIALS]))
    near = {k: bench(m, g, book, kinds, start, k) for k in (LOOK // 2, LOOK * 2)}
    table = []
    for n, run in runs.items():
        x, plain = cut(run), cut(runs[best])
        ahead = [sharpe(a) - sharpe(b) for a, b in zip(np.array_split(x, 4), np.array_split(plain, 4))]
        row = {"rule": n, "sharpe": sharpe(x), "dear": sharpe(cut(run, times=2, borrow=0.006)), "drawdown": drawdown(x),
               "exposure": float(np.abs(run["weights"]).sum(axis=1).mean()), "turnover": run["turnover"], "ahead": ahead,
               "near": [sharpe(near[k][n]["gross"][first:] - near[k][n]["paid"][first:]) for k in near], "best_plain": n == best}
        if n in TRIALS:
            row["p"] = float(test["p_adj"][TRIALS.index(n)])
            row["passed"] = bool(row["sharpe"] > sharpe(plain) and row["p"] < 0.05 and sum(a > 0 for a in ahead) >= 3
                                 and row["dear"] > sharpe(cut(runs[best], times=2, borrow=0.006)) and row["drawdown"] >= drawdown(plain)
                                 and all(a > sharpe(cut(near[k][best])) for k, a in zip(near, row["near"])))
        table.append(row)
    return table


# ---- checks against published numbers


def managed(x, month) -> tuple[np.ndarray, np.ndarray]:
    """(monthly returns, the same divided by last month's variance): Moreira & Muir 2017, as in Cederburg et al. 2020."""
    of = np.unique(month)
    r = np.array([np.prod(1 + x[month == k]) - 1 for k in of])
    v = np.array([np.sum(x[month == k] ** 2) for k in of])
    f = r[1:] / v[:-1]
    return r[1:], f * r[1:].std() / f.std()


def calm_mix(x, rows, days: int, target: float = 0.07) -> np.ndarray:
    """[T] a fixed mix with daily returns `x`, cut at each row to `target` volatility and never raised (Devanathan et al. 2026)."""
    size, out = 0.0, np.zeros(len(x))
    plan = {int(t) + 1: min(1.0, target / (x[t - days + 1:t + 1].std(ddof=1) * math.sqrt(YEAR))) for t in rows if t >= days}
    for t in range(len(x)):
        out[t] = size * x[t]
        size = plan.get(t, size)
    return out


def _world(root: str, coins: str | None):
    m = mk.load(root)
    return mk.with_coins(m, panel.DailyPanel.load(coins)) if coins else m


def _table(root, coins, *job) -> list[dict]:
    m = _world(root, coins)
    return judge(m, grid(m), *job)


def main():
    a = argparse.ArgumentParser(prog="python -m pradolab.xs.portfolio")
    a.add_argument("--root", required=True)
    a.add_argument("--coins", help="panel .npz with the coins")
    o = a.parse_args()
    m = _world(o.root, o.coins)
    g, name = grid(m), m.name.tolist()
    day = (g.day - 1).astype("M8[ms]").astype("M8[D]")
    us, bond = g.x[:, name.index("US stocks")], g.x[:, [i for i, k in enumerate(m.kind) if k == "bonds"]]
    old = day <= np.datetime64("2016-12-31")
    r, f = managed(np.nan_to_num(us[old]), day[old].astype("M8[M]"))
    y = lambda x: x.mean() / x.std() * math.sqrt(12)  # noqa: E731
    print(f"check, US stocks 1926-2016: {y(r):.2f} held, {y(f):.2f} by last month's variance (published .42 and .51)")
    start = int(np.flatnonzero(np.isfinite(bond).any(axis=1))[0]) + LOOK
    mix = 0.6 * np.nan_to_num(us) + 0.4 * np.nan_to_num(bond[:, 1])
    for label, a_, b_ in (("1962-2005", day[start], "2005-12-31"), ("2006-2026", "2006-01-01", day[-1])):
        on = (day >= np.datetime64(a_)) & (day <= np.datetime64(b_))
        print(f"60/40 {label}: {sharpe(mix[on]):.2f} held; cut to 7% volatility over " +
              ", ".join(f"{d} days {sharpe(calm_mix(mix, g.ends, d)[on]):.2f}" for d in (11, 21, 63, 126, 252)))
    late = int(np.flatnonzero(day >= np.datetime64("2021-01-31"))[0])
    out = {}
    jobs = [(book, label, kinds, s) for book in ("hold", "trend") for label, kinds, s in
            (("decides", ("stocks", "bonds", "currencies"), start), ("since 2021, all", tuple(COST), late)) if label == "decides" or o.coins]
    with ProcessPoolExecutor(3) as pool:
        tables = [pool.submit(_table, o.root, o.coins, book, kinds, s) for book, _, kinds, s in jobs]
        for (book, label, _, s), got in zip(jobs, tables):
            table = got.result()
            out[f"{book}, {label}"] = table
            print(f"\n{book}, {label}: {day[s]} to {day[-1]}\n{'rule':<14}{'Sharpe':>7}{'dear':>7}{'fall':>7}{'gross':>7}{'turnover':>9}"
                  f"{'quarters against the best plain':>34}{'126d':>7}{'504d':>7}{'p':>7}")
            for v in sorted(table, key=lambda v: -v["sharpe"]):
                print(f"{v['rule'] + (' *' if v['best_plain'] else ''):<14}{v['sharpe']:>7.2f}{v['dear']:>7.2f}{v['drawdown']:>7.0%}{v['exposure']:>7.1f}"
                      f"{v['turnover']:>9.1f}" + "".join(f"{q:>+8.2f}" for q in v["ahead"]) + "  " + "".join(f"{q:>7.2f}" for q in v["near"])
                      + (f"{v['p']:>7.2f}{'  PASSED' if v['passed'] else ''}" if "p" in v else ""))
    path = os.path.join(o.root, "xs", "portfolio.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()
