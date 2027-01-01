"""Cross-sectional research lab on the daily panel: compare instruments with each other, inside their sector or
across all, and test any strategy the same way.

Building blocks (all [T x N], row t uses data up to day[t] only):
- `signal_returns`: close-to-close returns, known at midnight; `hold_returns`: fill-to-fill, what a position earns.
- `xs_rank` / `xs_zscore`: per row, over the universe, or inside each sector when `groups` is given.
- `rolling_beta`: each symbol's beta to a market return over the last `window` days (BTC by default).
- `neutralize`: per row, the residual of a cross-sectional regression on sector dummies and beta. On returns that
  is the residual return (what is left after the market and the sector moved); on a weight vector it is the hedge:
  the book that results holds zero net dollars in every sector and zero beta.

A strategy is a function `f(panel, ctx, **params) -> weights [T x N]`: the book wanted after seeing day[t]. A row of
NaN means "no trade, let yesterday's book drift". `evaluate` turns weights into daily returns:
- the book is traded at fill time t, held to fill time t + 1;
- costs: (fee + slippage) bps on every dollar traded, weights drift with prices between trades;
- funding: a weight w pays w x the day's summed rates (a short receives them);
- symbols outside the universe get weight 0 (a dropped or delisted symbol is closed);
- on a data hole day (`panel.hole`) nothing trades: the book drifts and the move lands on the next day.
A strategy that does not trade once a day may return what `evaluate` returns instead of weights (xs/intraday.py); it
finds the first row and the costs in ctx["start"] and ctx["cost"].
`run_trials` evaluates a list of (family, params, strategy) and adds the repo's overfitting checks: the Deflated
Sharpe over every trial, PBO, CPCV of "pick the best parameters on the training rows" per family and overall, and
the bootstrap tests of `backtest/reality.py` (White's Reality Check, Hansen's SPA, Romano & Wolf's survivors).
"""
import math
from datetime import datetime, timezone

import numpy as np

from ..backtest.overfit import cpcv_select, deflate_all, pbo
from ..backtest.reality import reality_check, sharpe_se

YEAR = 365.0


def signal_returns(p) -> np.ndarray:
    """Close-to-close simple returns: r[t] = close[t] / close[t - 1] - 1 (NaN on row 0 and around gaps)."""
    c = p.close
    r = np.full(c.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = c[1:] / c[:-1] - 1
    return r


def hold_returns(p) -> np.ndarray:
    """Fill-to-fill simple returns: R[t] = fill[t + 1] / fill[t] - 1, what the book traded at fill t earns."""
    f = p.fill
    r = np.full(f.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[:-1] = f[1:] / f[:-1] - 1
    return r


def _groups(groups, n):
    return np.zeros(n, dtype=int) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]


def xs_zscore(x, mask, groups=None, min_n: int = 3) -> np.ndarray:
    """Per row: (x - mean) / sd over the masked finite cells, inside each group (NaN where a group has < min_n)."""
    x = np.asarray(x, dtype=float)
    g = _groups(groups, x.shape[1])
    out = np.full(x.shape, np.nan)
    ok_all = np.asarray(mask, dtype=bool) & np.isfinite(x)
    for k in np.unique(g):
        col = g == k
        ok = ok_all[:, col]
        v = np.where(ok, x[:, col], 0.0)
        n = ok.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = v.sum(axis=1, keepdims=True) / n
            sd = np.sqrt((np.where(ok, (v - mean) ** 2, 0.0)).sum(axis=1, keepdims=True) / n)
            z = (x[:, col] - mean) / sd
        out[:, col] = np.where(ok & (n >= min_n) & (sd > 0), z, np.nan)
    return out


def xs_rank(x, mask, groups=None) -> np.ndarray:
    """Per row: percentile rank (k - 0.5) / n in (0, 1) over the masked finite cells, inside each group."""
    x = np.asarray(x, dtype=float)
    g = _groups(groups, x.shape[1])
    out = np.full(x.shape, np.nan)
    ok_all = np.asarray(mask, dtype=bool) & np.isfinite(x)
    for t in range(len(x)):
        for k in np.unique(g[ok_all[t]]):
            idx = np.flatnonzero(ok_all[t] & (g == k))
            order = np.argsort(np.argsort(x[t, idx], kind="stable"), kind="stable")
            out[t, idx] = (order + 0.5) / len(idx)
    return out


def rolling_beta(r, m, window: int = 90, min_obs: int = 30) -> np.ndarray:
    """[T x N] OLS slope of each column of `r` on the market return `m` [T] over the last `window` rows (this one
    included), on the rows where both are finite; NaN with fewer than `min_obs` of them."""
    r = np.asarray(r, dtype=float)
    m = np.asarray(m, dtype=float)[:, None]
    ok = np.isfinite(r) & np.isfinite(m)
    terms = [ok, np.where(ok, m, 0), np.where(ok, r, 0), np.where(ok, m * m, 0), np.where(ok, m * r, 0)]

    def roll(a):
        c = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a]), axis=0)
        return c[1:] - c[np.maximum(np.arange(1, len(a) + 1) - window, 0)]

    n, sm, sr, smm, smr = (roll(np.asarray(a, dtype=float)) for a in terms)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = smm - sm * sm / n
        beta = (smr - sm * sr / n) / var
    return np.where((n >= min_obs) & (var > 0), beta, np.nan)


def neutralize(x, mask, groups=None, beta=None) -> np.ndarray:
    """Per row: the residual of x regressed (OLS, across symbols) on group dummies (an intercept when `groups` is
    None) and, if given, `beta`. The residuals sum to 0 inside every group and have zero beta exposure."""
    x = np.asarray(x, dtype=float)
    g = _groups(groups, x.shape[1])
    out = np.full(x.shape, np.nan)
    ok_all = np.asarray(mask, dtype=bool) & np.isfinite(x)
    if beta is not None:
        ok_all &= np.isfinite(beta)
    for t in range(len(x)):
        idx = np.flatnonzero(ok_all[t])
        if not len(idx):
            continue
        levels, gi = np.unique(g[idx], return_inverse=True)
        cols = [np.eye(len(levels))[gi]]
        if beta is not None:
            cols.append(beta[t, idx][:, None])
        a = np.hstack(cols)
        coef = np.linalg.lstsq(a, x[t, idx], rcond=None)[0]
        out[t, idx] = x[t, idx] - a @ coef
    return out


def long_short(score, mask, q: float = 0.2, groups=None) -> np.ndarray:
    """Per row: long the top `q` of `score`, short the bottom `q`, equal weights, gross 1, dollar-neutral. With
    `groups`, inside each group of at least 2 names (each gets an equal share of the gross): sector-neutral."""
    score = np.asarray(score, dtype=float)
    g = _groups(groups, score.shape[1])
    w = np.zeros(score.shape)
    ok_all = np.asarray(mask, dtype=bool) & np.isfinite(score)
    for t in range(len(score)):
        books = []
        for k in np.unique(g[ok_all[t]]):
            idx = np.flatnonzero(ok_all[t] & (g == k))
            if len(idx) < 2:
                continue
            o = idx[np.argsort(score[t, idx], kind="stable")]
            n = max(1, int(q * len(idx)))
            books.append((o[-n:], o[:n]))
        for top, bottom in books:
            w[t, top] += 0.5 / len(top) / len(books)
            w[t, bottom] -= 0.5 / len(bottom) / len(books)
    return w


def every(w, step: int, offset: int = 0) -> np.ndarray:
    """Trade only every `step` rows (others NaN: hold and drift)."""
    out = np.full(np.shape(w), np.nan)
    out[offset::step] = np.asarray(w)[offset::step]
    return out


def context(p, market: str = "BTCUSDT", beta_window: int = 90) -> dict:
    """What most strategies need, computed once: signal returns, the market return, betas, residual returns."""
    r = signal_returns(p)
    m = r[:, p.symbols.index(market)] if market in p.symbols else np.nanmean(np.where(p.universe, r, np.nan), axis=1)
    beta = rolling_beta(r, m, beta_window)
    return {"r": r, "market": m, "beta": beta, "resid": neutralize(r, p.universe, p.sector, beta), "R": hold_returns(p)}


def evaluate(p, weights, *, fee_bps: float = 5.0, slippage_bps: float = 2.0, start: int = 0, R=None) -> dict:
    """Daily returns of the book `weights` [T x N] from row `start` (see the module doc). Rows are holding days t ->
    t + 1, so the last row is left out. Returns per-row arrays (net, before_costs = no fees/slippage but funding,
    turnover, fees, funding, gross, net_exposure) and summary metrics. A day that loses everything ends the account:
    it counts as -100% (`metrics["ruined"]` is that day, else None) and every later day as 0.
    shortcut: an exchange liquidates earlier, at the maintenance margin; add that rule before trading near it."""
    w_in = np.asarray(weights, dtype=float)
    R = hold_returns(p) if R is None else R
    cost = (fee_bps + slippage_bps) / 1e4
    rows = range(start, len(p.day) - 1)
    out = {k: np.zeros(len(rows)) for k in ("net", "before_costs", "turnover", "fees", "funding", "gross", "net_exp")}
    held, ruined = np.zeros(w_in.shape[1]), None
    for i, t in enumerate(rows):
        row = w_in[t]
        if p.hole[t]:
            tgt = held
        else:
            tgt = np.where(p.universe[t], held if np.isnan(row).all() else np.nan_to_num(row), 0.0)
        r = np.nan_to_num(R[t])  # shortcut: a NaN holding return (a hole in the mark data) counts as 0
        traded = np.abs(tgt - held).sum()
        pnl, fund = float(tgt @ r), float(tgt @ np.nan_to_num(p.funding[t]))
        net = pnl - traded * cost - fund
        out["net"][i], out["before_costs"][i], out["turnover"][i] = net, pnl - fund, traded
        out["fees"][i], out["funding"][i] = traded * cost, fund
        out["gross"][i], out["net_exp"][i] = np.abs(tgt).sum(), tgt.sum()
        if net <= -1:
            out["net"][i], out["before_costs"][i] = -1.0, max(pnl - fund, -1.0)
            ruined = int(p.day[t])
            break
        held = tgt * (1 + r) / (1 + net)
    out["metrics"] = {**summary(out["net"], out), "ruined": ruined}
    out["day"] = p.day[start:len(p.day) - 1]
    return out


def summary(net, parts: dict | None = None) -> dict:
    """Annualised numbers of daily simple returns `net`."""
    net = np.asarray(net, dtype=float)
    if len(net) < 2:
        return {}
    eq = np.cumprod(1 + net)
    sd = net.std(ddof=1)
    m = {"days": len(net), "total_return": float(eq[-1] - 1), "cagr": float(eq[-1] ** (YEAR / len(net)) - 1)
         if eq[-1] > 0 else -1.0, "vol": float(sd * math.sqrt(YEAR)),
         "sharpe": float(net.mean() / sd * math.sqrt(YEAR)) if sd > 0 else math.nan,
         "sharpe_se": sharpe_se(net) * math.sqrt(YEAR),
         "max_drawdown": float((eq / np.maximum(np.maximum.accumulate(eq), 1.0) - 1).min())}  # the start is a peak
    if parts:
        b = parts["before_costs"]
        sb = b.std(ddof=1)
        m.update({"sharpe_before_costs": float(b.mean() / sb * math.sqrt(YEAR)) if sb > 0 else math.nan,
                  "turnover_per_year": float(parts["turnover"].mean() * YEAR),
                  "fees_per_year": float(parts["fees"].mean() * YEAR),
                  "funding_per_year": float(parts["funding"].mean() * YEAR),
                  "gross": float(parts["gross"].mean()), "net_exposure": float(parts["net_exp"].mean())})
    return m


def yearly(day, net) -> dict[str, float]:
    """Sharpe of `net` by calendar year (annualised)."""
    years = np.array([datetime.fromtimestamp(int(d) / 1000, timezone.utc).year for d in day])
    out = {}
    for y in np.unique(years):
        x = net[years == y]
        sd = x.std(ddof=1) if len(x) > 1 else 0
        out[str(y)] = float(x.mean() / sd * math.sqrt(YEAR)) if sd > 0 else math.nan
    return out


def run_trials(p, specs, *, start: int, ctx: dict | None = None, **cost) -> dict:
    """Evaluate every (family, params, strategy) in `specs` from row `start`, then the overfitting `checks`."""
    ctx = context(p) if ctx is None else ctx
    ctx.update(start=start, cost=cost)
    trials, nets, befores = [], [], []
    for family, params, fn in specs:
        res = fn(p, ctx, **params)
        res = res if isinstance(res, dict) else evaluate(p, res, start=start, R=ctx["R"], **cost)
        trials.append({"family": family, "params": params, **res["metrics"], "yearly": yearly(res["day"], res["net"])})
        nets.append(res["net"])
        befores.append(res["before_costs"])
    return checks(trials, np.column_stack(nets), np.column_stack(befores), p.day[start:len(p.day) - 1])


def checks(trials: list[dict], net, before, day, cpcv_groups: int = 6, cpcv_test: int = 2, embargo: int = 7) -> dict:
    """The report over `trials`, whose daily returns are the columns of `net` and `before` (costs): DSR over all trials
    (after costs and before; `dsr_noise`: against luck alone), PBO, per family and overall the CPCV of picking the best Sharpe on training rows
    (`embargo` rows dropped after each test group: holdings overlap a few days), and after costs the Reality Check, the
    SPA and each trial's adjusted p-value `p_adj`, against a benchmark of zero."""
    for m, d, db, dn in zip(trials, deflate_all(net), deflate_all(before), deflate_all(net, noise=True)):
        m["dsr"], m["dsr_before_costs"], m["dsr_noise"] = float(d), float(db), float(dn)
    real = reality_check(net)
    for m, p_adj in zip(trials, real.pop("p_adj")):
        m["p_adj"] = float(p_adj)
    fams = list(dict.fromkeys(m["family"] for m in trials))
    cv = {}
    for name, cols in [(f, [i for i, m in enumerate(trials) if m["family"] == f]) for f in fams] + \
            [("all", list(range(len(trials))))]:
        res = cpcv_select(net[:, cols], cpcv_groups, cpcv_test, embargo)
        sharpes = np.array([x["sharpe"] for x in res["paths"]]) * math.sqrt(YEAR)
        cv[name] = {"path_sharpes": sharpes.tolist(), "median_sharpe": float(np.median(sharpes)),
                    "share_positive": float(np.mean(sharpes > 0)),
                    "picks": [trials[cols[k]]["params"] for k in res["picks"]]}
    return {"trials": trials, "net": net, "before_costs": before, "day": day,
            "pbo": pbo(net), "pbo_before_costs": pbo(before), "cpcv": cv, "reality": real}
