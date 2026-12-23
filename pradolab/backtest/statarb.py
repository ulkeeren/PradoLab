"""Market-neutral stat-arb on the cross-sectional panel: pairs and PCA residuals, walk-forward, overfitting report.

Walk-forward: the panel is cut into rolling windows anchored at UTC midnight of its first bar, `formation_days` of
formation then `trading_days` of trading, stepping by the trading length. Everything a fold chooses (its universe,
its pairs and hedge ratios) comes from its formation rows only; signals inside the trading window use data up to the
bar they are computed on, and the multi-leg engine fills them on the next bar. Every fold starts flat: positions left
at the end of a trading window are closed when the next fold's targets take over.

Universe of a fold: symbols with a price on every formation bar whose return volatility is at least a tenth of the
median one (drops stablecoins such as USDCUSDT and halted symbols).

Pairs (Engle-Granger): in formation, OLS log p_i = alpha + beta log p_j, then an ADF test (no constant, lags by AIC
up to Schwert's maximum) on the residual against MacKinnon's 5% critical value for two variables, in both directions
(the test is asymmetric: noise in the regressor biases beta towards 0). Taking the more negative direction lets
unrelated random walks through about 8-16% of the time (simulated, depending on noise in the levels), so the gate
barely filters: the selection is effectively the top `n_pairs` by ADF statistic. Pairs with beta > 0 that pass are
ranked by it and taken greedily so that a symbol is in one pair at most. Trading: z = residual / its formation
standard deviation; open short the spread at z >= entry (long at z <= -entry), close when z gets back to `exit`, and
stop out at |z| >= stop, after which the pair stays flat until the fold ends. A spread position is $1 / (1 + beta) of
i against $beta / (1 + beta) of j, `1 / n_pairs` of the margin per pair.

PCA residuals (Avellaneda & Lee 2010) at every trading bar, over the last `window` returns: eigenvectors of the
correlation matrix give the top `k` eigenportfolios (weights v / sigma); each symbol's returns are regressed on their
returns, the residuals summed into X_t and fitted as AR(1) X_{t+1} = a + b X_t. Symbols with 0 < b < 1 and a mean
reversion time -1/ln b under half the window get the s-score (X_t - m) / sigma_eq with m = a / (1 - b) centred across
symbols and sigma_eq = sd(innovations) / sqrt(1 - b^2). Open long at s <= -entry, short at s >= entry; close a long
once s >= -exit and a short once s <= exit. Each open position is $1 of the symbol minus its factor betas times the
eigenportfolios, so the book is factor-neutral when opened; the book is scaled by 1 / (the fold's universe size, known
at its start), gross capped at 1.

Recording gaps: `returns` (the panel's log returns) is NaN on the row after a gap, since that return spans the whole
gap. Such rows never open or close a position. They are left out of the ADF regressions, volatilities and betas,
and each PCA window keeps only rows where every symbol has a return. Fills: `fill_price` is passed to the engine. The
CLI uses the panel's first trade after each close, when it comes within `--max-fill-delay` and before the next close,
so a thin symbol is not filled at a trade the decision already saw. A latency allowance is not modelled beyond that.

Weights change only when a position opens or closes. The engine then resizes every priced leg to its weight on the
same equity, so hedge ratios are exact at each change. In between, quantities are held and the ratios drift with
prices, unless `--rebalance` resizes on drift.

Every run is flat on the last row (its exits pay fees and slippage), and every metric, DSR and PBO is computed on
the same sample, the trading span.

Overfitting: every parameter combination of every strategy is one trial. The Deflated Sharpe counts all of them and
uses the variance of their Sharpe ratios; PBO runs CSCV on the trials' aligned per-bar returns (overfit.py).
After costs every Sharpe here is <= 0, which makes the DSR ~0 by construction, so the report also deflates the same
trials run without fees and slippage (funding kept): that asks whether the pre-cost gains are more than luck.
Baselines (equal weight long; equal-weight alts long against BTC short by the formation beta) are not trials. For
the BTC-hedged baseline the report compares, fold by fold, the formation beta it was hedged with to the beta realised
in the trading window: (realised - formation) x BTC return is the loss from a drifting beta, the rest is residual.
That table uses the mean of the alts' log returns (not the held basket's return, a small Jensen difference) and
leaves out moves across recording outages. `horizon_betas` measures the basket's beta to BTC over non-overlapping
buckets of 1 bar to 1 day, with standard errors, 95% intervals and a Dimson (lead/lag) beta.

python -m pradolab.backtest.statarb [all|pairs|pca] --root E:\\tgdata --start 2026-10-07 --end 2026-10-18 --top 40
"""
import argparse
import csv
import itertools
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

from .data import DAY_MS
from .engine import MARGINS, log_returns
from .multileg import backtest_legs
from .overfit import deflate_all, pbo

_EG5 = (-3.33613, -6.1101, -6.823)  # MacKinnon (2010) table 2, two variables with a constant, 5%: tau, b1, b2
PAIRS_GRID = {"entry": [1.5, 2.0, 2.5], "exit": [0.0, 0.5], "stop": [4.0], "n_pairs": [5, 10]}
PCA_GRID = {"k": [1, 3, 5], "window": [200, 400], "entry": [1.25, 2.0], "exit": [0.5]}


def eg_critical(n: int) -> float:
    """5% critical value of the Engle-Granger ADF statistic for two variables and `n` observations."""
    return _EG5[0] + _EG5[1] / n + _EG5[2] / n ** 2


def _adf_design(x, dx, lags: int):
    y = dx[lags:]
    X = np.column_stack([x[lags:-1]] + [dx[lags - i:len(dx) - i] for i in range(1, lags + 1)])
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    return y[ok], X[ok]


def _adf_fit(y, X):
    """(t statistic of the first coefficient, sum of squared residuals)."""
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ coef
    ssr = float(e @ e)
    var = ssr / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)[0, 0]
    return (float(coef[0] / math.sqrt(var)) if var > 0 else math.nan), ssr


def adf_t(x, lags: int | None = None, skip=None) -> float:
    """t statistic of gamma in dx_t = gamma x_{t-1} + sum phi_i dx_{t-i} + e (no constant: x is a residual).
    `lags` None: chosen by AIC from 0 to Schwert's maximum 12 (n/100)^(1/4) on a common sample, then refitted on
    all rows; with noise on the levels (bid-ask bounce) the differences are MA(1), and one fixed lag rejects
    unrelated random walks about 18% of the time at the 5% value instead of 5-9%. `skip[t]` (one per difference)
    leaves out every equation that uses dx_t, e.g. a difference across a gap."""
    x = np.asarray(x, dtype=float)
    dx = np.diff(x)
    if skip is not None:
        dx[np.asarray(skip, dtype=bool)] = np.nan
    if lags is None:
        top = min(int(12 * (len(x) / 100) ** 0.25), len(x) // 4)
        y, X = _adf_design(x, dx, top)
        if len(y) <= top + 2:
            return math.nan
        lags = min(range(top + 1), key=lambda p: len(y) * math.log(max(_adf_fit(y, X[:, :p + 1])[1], 1e-300)
                                                                    / len(y)) + 2 * (p + 1))
    y, X = _adf_design(x, dx, lags)
    if len(y) <= X.shape[1] + 1:
        return math.nan
    return _adf_fit(y, X)[0]


def walk_forward(t, formation_days: float = 2, trading_days: float = 1) -> list[tuple[int, int, int]]:
    """(a, b, c) row ranges: formation [a, b), trading [b, c). Anchored at the first bar's UTC midnight, so a
    shorter panel gives the same folds (the last one cut short)."""
    t = np.asarray(t)
    out = []
    day0 = int(t[0]) // DAY_MS * DAY_MS if len(t) else 0
    for k in itertools.count():
        b_ms = day0 + (formation_days + k * trading_days) * DAY_MS
        a, b, c = np.searchsorted(t, [b_ms - formation_days * DAY_MS, b_ms, b_ms + trading_days * DAY_MS])
        if b >= len(t):
            return out
        out.append((int(a), int(b), int(c)))


def _returns(logp, returns=None) -> np.ndarray:
    """The given returns (NaN rows after recording gaps), or plain log-price differences."""
    return np.diff(logp, axis=0, prepend=np.nan) if returns is None else np.asarray(returns, dtype=float)


def tradable(logp, a: int, b: int, returns=None) -> np.ndarray:
    """Columns priced on every row of [a, b) whose return volatility there is >= 1/10 of the median one."""
    ok = np.isfinite(logp[a:b]).all(axis=0)
    r = _returns(logp, returns)[a + 1:b]
    if b - a < 3 or not ok.any() or not np.isfinite(r[:, ok]).any():
        return np.zeros(logp.shape[1], dtype=bool)
    sd = np.zeros(logp.shape[1])
    with np.errstate(invalid="ignore"):
        sd[ok] = np.nanstd(r[:, ok], axis=0)
    return ok & (sd > 0.1 * np.median(sd[ok]))


def pair_candidates(logp, folds, returns=None) -> list[list[tuple]]:
    """Per fold, the cointegrated pairs of its formation window, most significant first, a symbol in one pair at
    most: (i, j, alpha, beta, sigma, adf_t) for the spread log p_i - beta log p_j - alpha."""
    out, r = [], _returns(logp, returns)
    for a, b, _ in folds:
        cols, n = np.flatnonzero(tradable(logp, a, b, r)), b - a
        gap = ~np.isfinite(r[a + 1:b])
        found = []
        for i, j in itertools.permutations(cols.tolist(), 2):  # both directions: the better one wins below
            y, x = logp[a:b, i], logp[a:b, j]
            beta = float(np.cov(x, y)[0, 1] / x.var(ddof=1))
            alpha = float(y.mean() - beta * x.mean())
            e = y - alpha - beta * x
            stat = adf_t(e, skip=gap[:, i] | gap[:, j])
            if beta > 0 and stat < eg_critical(n):
                found.append((i, j, alpha, beta, float(e.std(ddof=1)), stat))
        used, picks = set(), []
        for p in sorted(found, key=lambda p: p[5]):
            if p[0] not in used and p[1] not in used:
                used.update(p[:2])
                picks.append(p)
        out.append(picks)
    return out


def pairs_weights(logp, folds, cands, entry: float, exit: float, stop: float, n_pairs: int,
                  returns=None) -> np.ndarray:
    """[T x N] target weights of the z-score rules on each fold's first `n_pairs` candidates; nothing fires on a row
    where either leg's return is NaN (right after a recording gap)."""
    w, r = np.zeros(logp.shape), _returns(logp, returns)
    for (a, b, c), pairs in zip(folds, cands):
        for i, j, alpha, beta, sigma, _ in pairs[:n_pairs]:
            z, fresh = pair_z(logp, r, b, c, i, j, alpha, beta, sigma)
            pos = pair_positions(z, fresh, entry, exit, stop)
            w[b:c, i] += pos / n_pairs / (1 + beta)
            w[b:c, j] -= pos / n_pairs * beta / (1 + beta)
    return w


def pair_z(logp, r, b: int, c: int, i: int, j: int, alpha: float, beta: float, sigma: float):
    """(z [c - b], fresh [c - b]) of a pair on rows [b, c): its spread in formation standard deviations, and whether
    both legs have a return there (False right after a recording gap)."""
    return (logp[b:c, i] - beta * logp[b:c, j] - alpha) / sigma, np.isfinite(r[b:c, i]) & np.isfinite(r[b:c, j])


def pair_positions(z, fresh, entry: float, exit: float, stop: float) -> np.ndarray:
    """Spread position per row (+1 long i against j, -1 short, 0 flat) of the z-score rules, flat at the start; after
    a stop the pair stays flat."""
    pos, s, dead = np.zeros(len(z)), 0, False
    for k, (zk, ok) in enumerate(zip(np.asarray(z).tolist(), np.asarray(fresh).tolist())):
        if zk == zk and ok and not dead:
            if s and abs(zk) >= stop:
                s, dead = 0, True
            elif (s == 1 and zk >= -exit) or (s == -1 and zk <= exit):
                s = 0
            elif not s and entry <= abs(zk) < stop:
                s = -1 if zk > 0 else 1
        pos[k] = s
    return pos


def pca_fit(r, k: int) -> dict:
    """Avellaneda-Lee on one window of returns r [W x M]: s-scores `s` (NaN = no fast mean reversion), AR(1)
    coefficients `b`, cumulative residuals `resid` [W x M], factor betas `beta` [k x M], eigenportfolios `q` [M x k]
    and `hedge` [M x M], whose column i holds the dollars per symbol that cancel the factor exposure of $1 of i."""
    W = len(r)
    sd = r.std(axis=0, ddof=1)
    z = (r - r.mean(axis=0)) / sd
    _, vecs = np.linalg.eigh(z.T @ z / (W - 1))
    q = vecs[:, ::-1][:, :k] / sd[:, None]
    x = np.column_stack([np.ones(W), r @ q])
    coef, *_ = np.linalg.lstsq(x, r, rcond=None)
    resid = np.cumsum(r - x @ coef, axis=0)
    x0, x1 = resid[:-1], resid[1:]
    d0 = x0 - x0.mean(axis=0)
    b = (d0 * (x1 - x1.mean(axis=0))).sum(axis=0) / (d0 ** 2).sum(axis=0)
    a = x1.mean(axis=0) - b * x0.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (b > 0) & (b < 1) & (-1 / np.log(np.where((b > 0) & (b < 1), b, 0.5)) < W / 2)
        m = a / (1 - b)
        sigma = np.sqrt((x1 - a - b * x0).var(axis=0, ddof=2) / (1 - b ** 2))
    if ok.any():
        m = m - m[ok].mean()
    s = np.where(ok, (resid[-1] - m) / np.where(ok, sigma, 1.0), np.nan)
    return {"s": s, "b": b, "resid": resid, "beta": coef[1:], "q": q, "hedge": q @ coef[1:]}


def pca_scores(logp, folds, k: int, window: int, returns=None):
    """s-scores [T x N] (NaN outside trading windows and on rows without every return), hedge matrices
    [T x N x N] at every trading bar, from the complete rows among the `window` returns up to and including that bar
    (at least half of them), on the fold's universe; and each fold's universe size (known at its start)."""
    T, N = logp.shape
    s, h, sizes = np.full((T, N), np.nan), np.zeros((T, N, N)), []
    r = _returns(logp, returns)
    for a, b, c in folds:
        cols = np.flatnonzero(tradable(logp, a, b, r))
        sizes.append(len(cols))
        if len(cols) <= k + 2:
            continue
        sub = np.ix_(cols, cols)
        for t in range(max(b, window), c):
            win = r[t - window + 1:t + 1, cols]
            full = np.isfinite(win).all(axis=1)
            if full[-1] and full.sum() >= max(window // 2, k + 3):
                fit = pca_fit(win[full], k)
                s[t, cols] = fit["s"]
                h[t][sub] = fit["hedge"]
    return s, h, sizes


def pca_weights(s, h, sizes, folds, entry: float, exit: float) -> np.ndarray:
    """[T x N] target weights of the s-score rules; recomputed (with that bar's hedges) only when a position opens
    or closes. $1 per position out of the fold's universe size, so a symbol scored later never rescales earlier rows.
    A long closes once s >= -exit, a short once s <= exit (Avellaneda-Lee)."""
    w, states = np.zeros(s.shape), pca_states(s, folds, entry, exit)
    for (_, b, c), size in zip(folds, sizes):
        size = max(size, 1)
        state, row = np.zeros(s.shape[1]), np.zeros(s.shape[1])
        for t in range(b, c):
            if (states[t] != state).any():
                state = states[t]
                e = state - h[t] @ state
                row = e / max(size, np.abs(e).sum())
            w[t] = row
    return w


def pca_states(s, folds, entry: float, exit: float) -> np.ndarray:
    """[T x N] position per symbol (+1 long, -1 short, 0 flat) of the s-score rules, flat at each fold's start."""
    out = np.zeros(s.shape)
    for _, b, c in folds:
        state = np.zeros(s.shape[1])
        for t in range(b, c):
            st, fin = s[t], np.isfinite(s[t])
            new = state.copy()
            new[fin & (state == 0) & (st <= -entry)] = 1
            new[fin & (state == 0) & (st >= entry)] = -1
            new[fin & (state == 1) & (st >= -exit)] = 0
            new[fin & (state == -1) & (st <= exit)] = 0
            out[t] = state = new
    return out


def baseline_weights(logp, folds, symbols, drift: list | None = None, returns=None) -> dict:
    """Equal weight long over each fold's universe, and (with BTCUSDT) equal-weight alts long against BTC short by
    the alt basket's formation beta to BTC, gross 1. `drift` collects that hedge per fold, reported after the fact."""
    out = {"equal_weight": np.zeros(logp.shape)}
    btc = symbols.index("BTCUSDT") if "BTCUSDT" in symbols else None
    if btc is not None:
        out["btc_hedged"] = np.zeros(logp.shape)
    r_all = _returns(logp, returns)
    for a, b, c in folds:
        ok = tradable(logp, a, b, r_all)
        if ok.any():
            out["equal_weight"][b:c, ok] = 1 / ok.sum()
        if btc is not None and ok[btc] and ok.sum() > 1:
            alts = ok.copy()
            alts[btc] = False
            r = r_all[a + 1:b]
            beta = max(_beta(r[:, alts].mean(axis=1), r[:, btc]), 0.0)
            out["btc_hedged"][b:c, alts] = 1 / (1 + beta) / alts.sum()
            out["btc_hedged"][b:c, btc] = -beta / (1 + beta)
            if drift is not None:  # ex post, from the trading window: reporting only
                rt = r_all[b:c]
                basket, m = rt[:, alts].mean(axis=1), rt[:, btc]
                both = np.isfinite(basket) & np.isfinite(m)  # gap rows left out of every sum
                basket, m = float(basket[both].sum()), float(m[both].sum())
                realised = _beta(rt[:, alts].mean(axis=1), rt[:, btc])
                drift.append({"start_row": b, "beta_formation": beta, "beta_trading": realised, "btc": m,
                              "basket": basket, "hedged": basket - beta * m, "drift_part": (realised - beta) * m,
                              "residual": basket - realised * m})
    return out


def _beta(y, x) -> float:
    ok = np.isfinite(y) & np.isfinite(x)
    return float(np.cov(y[ok], x[ok])[0, 1] / x[ok].var(ddof=1)) if ok.sum() > 2 and x[ok].var() > 0 else math.nan


def _grid(grid: dict) -> list[dict]:
    return [dict(zip(grid, v)) for v in itertools.product(*grid.values())]


def run_trials(t, symbols, price, *, formation_days: float = 2, trading_days: float = 1, pairs_grid=None,
               pca_grid=None, markets=None, returns=None, fill_price=None, **cost) -> dict:
    """Every combination of `pairs_grid` and `pca_grid` walk-forward through `backtest_legs` (`cost`: its fee,
    slippage, capital, leverage, margin and rebalance options), the baselines, and the overfitting report.
    `returns`: log returns with NaN rows after recording gaps (default: price differences); `fill_price`: see
    backtest_legs."""
    symbols, price = list(symbols), np.asarray(price, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.log(price)
    r_all = _returns(logp, returns)
    folds = walk_forward(t, formation_days, trading_days)
    if not folds:
        raise ValueError("the panel is shorter than one formation window")
    start = folds[0][1]
    runs, out = [], {"folds": folds, "start_row": start}
    # every metric, DSR and PBO on the same sample: the trading span (the formation days before it are flat)
    span_t, span_price = t[start:], price[start:]
    span_fill = None if fill_price is None else np.asarray(fill_price, dtype=float)[start:]
    no_fees = {**cost, "fee_bps": 0.0, "slippage_bps": 0.0}

    def run(strategy, params, w):
        w = w[start:].copy()
        w[-2:] = 0  # flat at the end: row T-2's target fills on the last row and pays its fees and slippage
        res, gross = (backtest_legs(span_t, symbols, span_price, w, markets=markets, fill_price=span_fill, **c)
                      for c in (cost, no_fees))
        runs.append(({"strategy": strategy, "params": params, **res.metrics, "sharpe_gross": gross.metrics["sharpe"]},
                     log_returns(res.equity), log_returns(gross.equity)))

    if pairs_grid:
        cands = pair_candidates(logp, folds, r_all)
        out["pairs"] = [[(symbols[i], symbols[j], beta, stat) for i, j, _, beta, _, stat in c] for c in cands]
        for p in _grid(pairs_grid):
            run("pairs", p, pairs_weights(logp, folds, cands, **p, returns=r_all))
    if pca_grid:
        for (k, window), group in itertools.groupby(_grid(pca_grid), key=lambda p: (p["k"], p["window"])):
            s, h, sizes = pca_scores(logp, folds, k, window, r_all)
            for p in group:
                run("pca", p, pca_weights(s, h, sizes, folds, p["entry"], p["exit"]))
    n_trials = len(runs)
    out["beta_folds"] = []
    for name, w in baseline_weights(logp, folds, symbols, out["beta_folds"], r_all).items():
        run(name, {}, w)
    for f in out["beta_folds"]:
        f["day"] = datetime.fromtimestamp(int(t[f["start_row"]]) / 1000, timezone.utc).strftime("%Y-%m-%d")

    r_sym = r_all[start + 1:]  # aligned with the equity log returns
    cols = np.isfinite(r_sym).mean(axis=0) >= 0.99  # listed for (nearly) the whole span
    rows = np.isfinite(r_sym[:, cols]).all(axis=1)
    pc1 = np.full(len(r_sym), np.nan)
    if cols.sum() > 1 and rows.sum() > 2:
        pc1[rows] = _first_pc(r_sym[rows][:, cols])
    btc = r_sym[:, symbols.index("BTCUSDT")] if "BTCUSDT" in symbols else None
    day = (np.asarray(t[start + 1:]) // DAY_MS)
    down = np.zeros(len(r_sym), dtype=bool)
    if btc is not None:
        days, inv = np.unique(day, return_inverse=True)
        down = (np.bincount(inv, weights=np.nan_to_num(btc), minlength=len(days)) < 0)[inv]
        out["btc_return"] = float(np.nansum(btc))
        out["btc_down_return"] = float(np.nansum(btc[down]))
        out["down_days"] = int(len(np.unique(day[down])))
        alts = cols.copy()
        alts[symbols.index("BTCUSDT")] = False
        count = np.isfinite(r_sym[:, alts]).sum(axis=1)
        basket = np.where(count > 0, np.nansum(r_sym[:, alts], axis=1) / np.maximum(count, 1), np.nan)
        out["horizon_betas"] = horizon_betas(t[start + 1:], basket, btc)
    for m, r, _ in runs:
        m["beta_pc1"] = _beta(r, pc1)
        m["beta_btc"] = _beta(r, btc) if btc is not None else math.nan
        if btc is not None and down.any():  # falling-market days: realised beta part vs the rest
            m["down_return"] = float(r[down].sum())
            m["down_beta_btc"] = _beta(r[down], btc[down])
            m["down_market_part"] = m["down_beta_btc"] * float(np.nansum(btc[down]))
            m["down_residual"] = m["down_return"] - m["down_market_part"]
    empty = np.zeros((len(r_sym), 0))
    returns = np.column_stack([r for _, r, _ in runs[:n_trials]]) if n_trials else empty
    gross = np.column_stack([g for _, _, g in runs[:n_trials]]) if n_trials else empty
    trials = [m for m, _, _ in runs[:n_trials]]
    for m, d, dg in zip(trials, *(deflate_all(x, n_trials) for x in (returns, gross))) if n_trials else ():
        m["dsr"], m["dsr_gross"] = float(d), float(dg)
    out.update(n_trials=n_trials, trials=trials, returns=returns, returns_gross=gross,
               baselines=[m for m, _, _ in runs[n_trials:]],
               pbo=pbo(returns) if n_trials > 1 else math.nan, pbo_gross=pbo(gross) if n_trials > 1 else math.nan,
               pbo_by_strategy={s: pbo(returns[:, [m["strategy"] == s for m in trials]])
                                for s in ("pairs", "pca") if sum(m["strategy"] == s for m in trials) > 1})
    return out


def _t975(df: float) -> float:
    """97.5% quantile of Student's t with `df` degrees of freedom (Cornish-Fisher series; 4 digits from df = 5)."""
    z = 1.959963984540054
    g = [(z ** 3 + z) / 4, (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96,
         (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384,
         (79 * z ** 9 + 776 * z ** 7 + 1482 * z ** 5 - 1920 * z ** 3 - 945 * z) / 92160]
    return z + sum(gk / df ** (k + 1) for k, gk in enumerate(g))


def _ols_slope_sum(y, X) -> dict:
    """OLS of y on a constant and the columns of X: n, the sum of the slopes, its standard error and 95% interval."""
    n, k = X.shape
    if n <= k + 2:
        return {"n": n, "beta": math.nan, "se": math.nan, "lo": math.nan, "hi": math.nan}
    A = np.column_stack([np.ones(n), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    e = y - A @ coef
    cov = e @ e / (n - k - 1) * np.linalg.inv(A.T @ A)[1:, 1:]
    beta, se = float(coef[1:].sum()), float(math.sqrt(cov.sum()))
    q = _t975(n - k - 1)
    return {"n": n, "beta": beta, "se": se, "lo": beta - q * se, "hi": beta + q * se}


def horizon_betas(t, y, x, horizons=(None, 3_600_000, 4 * 3_600_000, DAY_MS), dimson_lags: int = 2) -> list[dict]:
    """OLS beta of y on x (per-bar log returns, NaN on gap rows) at each horizon: bar returns summed into
    non-overlapping UTC buckets t // H (None: every bar), a bucket holding a NaN dropped. One row per horizon: n,
    beta, standard error, 95% t interval. A last row adds the Dimson beta at the bar horizon: y_t on x_{t-L}..x_{t+L}
    with the slopes summed. It also counts co-movement that shows up a few bars apart (stale prices on a common
    clock, or a slow reaction), which a plain bar beta misses: the gap between the two is asynchrony, and a beta
    that keeps growing beyond the Dimson one is a slower, longer-horizon co-movement."""
    t, y, x = np.asarray(t), np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    bad = ~(np.isfinite(y) & np.isfinite(x))
    out = []
    for H in horizons:
        if H is None:
            yb, xb, label = y[~bad], x[~bad], "bar"
        else:
            _, inv = np.unique(t // H, return_inverse=True)
            keep = np.bincount(inv, weights=bad) == 0
            yb, xb = (np.bincount(inv, weights=np.where(bad, 0.0, v))[keep] for v in (y, x))
            label = (f"{H // DAY_MS} d" if H % DAY_MS == 0 else f"{H // 3_600_000} h" if H % 3_600_000 == 0
                     else f"{H // 60_000} min")
        out.append({"horizon": label, **_ols_slope_sum(yb, xb[:, None])})
    if dimson_lags:
        n, lags = len(y), range(-dimson_lags, dimson_lags + 1)
        X = np.full((n, len(lags)), np.nan)
        for c, lag in enumerate(lags):  # column c: x_{t+lag}
            X[max(-lag, 0):n - max(lag, 0), c] = x[max(lag, 0):n - max(-lag, 0)]
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        out.append({"horizon": f"bar, Dimson +-{dimson_lags}", **_ols_slope_sum(y[ok], X[ok])})
    return out


def _first_pc(r) -> np.ndarray:
    """Returns of the first principal component's eigenportfolio, scaled to $1 gross and long the market."""
    sd = r.std(axis=0, ddof=1)
    z = (r - r.mean(axis=0)) / sd
    q = np.linalg.eigh(z.T @ z)[1][:, -1] / sd
    q = q / np.abs(q).sum() * (1 if q.sum() >= 0 else -1)
    return r @ q


# --- CLI -----------------------------------------------------------------------------------------------------------

def _stamp(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y%m%d")


def load_days(root, exchange, start_ms: int, end_ms: int, top: int, bars_per_day: float, cache: str):
    """The panel of [start_ms, end_ms) built one UTC day at a time (cached as .npz under `cache`) and joined by
    `join_days`. The universe (top `top` by dollar volume) and the clock threshold come from the first day only,
    which is formation data for the first fold and never traded. Cached days live in `cache/<exchange>/`: two venues
    (e.g. binance_futures and binance_futures_hist) never share a day."""
    from .panel import Panel, build_panel
    cache = os.path.join(cache, exchange)
    os.makedirs(cache, exist_ok=True)
    tag = f"top{top}-bpd{bars_per_day:g}-v2"  # v2: panels with next_price / next_ts / gap
    first = os.path.join(cache, f"{_stamp(start_ms)}-{tag}.npz")
    if os.path.exists(first):
        panels = [Panel.load(first)]
    else:
        panels = [build_panel(root, exchange, None, start_ms, start_ms + DAY_MS, top, bars_per_day=bars_per_day)]
        panels[0].save(first)
    symbols, threshold = panels[0].symbols, panels[0].threshold
    print(f"universe from {_stamp(start_ms)}: {len(symbols)} symbols, ${threshold:,.0f} per bar", flush=True)
    for day in range(start_ms + DAY_MS, end_ms, DAY_MS):
        path = os.path.join(cache, f"{_stamp(day)}-{tag}-from{_stamp(start_ms)}.npz")
        p = Panel.load(path) if os.path.exists(path) else None
        if p is None or p.symbols != symbols or p.threshold != threshold:
            t0 = time.perf_counter()
            p = build_panel(root, exchange, symbols, day, min(day + DAY_MS, end_ms), threshold=threshold)
            p.save(path)
            print(f"  {_stamp(day)}: {len(p.t_close):,} bars, {int(p.gap.sum())} gap(s), "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
        panels.append(p)
    return join_days(panels)


def join_days(panels, gap_factor: float = 30.0):
    """One panel from consecutive day panels. Each day restarts previous-tick prices, so a symbol's NaNs at the start
    of a day take its previous price (missing the trades after the previous day's last close); and a day's first row
    cannot flag the gap before it, so the panel's rule (a bar more than `gap_factor` x the median bar long) is
    applied again across the whole range. A day's last rows can lack `next_price` when the next trade fell after
    midnight: those fills wait a row."""
    from .panel import Panel
    cat = lambda name: np.concatenate([getattr(p, name) for p in panels])  # noqa: E731
    t, price, gap = cat("t_close"), cat("price"), cat("gap").copy()
    rows = np.where(np.isfinite(price), np.arange(len(price))[:, None], 0)
    price = price[np.maximum.accumulate(rows, axis=0), np.arange(price.shape[1])]
    if len(t) > 1:
        dt = np.diff(t)
        gap[1:] |= dt > gap_factor * np.median(dt)
    return Panel(t, panels[0].symbols, price, cat("staleness"), cat("next_price"), cat("next_ts"), gap,
                 panels[0].threshold)


def fill_prices(panel, max_delay_ms: float) -> np.ndarray:
    """[T x N] fill price of a decision at each close: the first trade after it (`next_price`), when that trade came
    within `max_delay_ms` and no later than the next close; NaN otherwise (the engine then waits a row)."""
    t = panel.t_close.astype(float)
    limit = np.minimum(t + max_delay_ms, np.r_[t[1:], np.inf])
    with np.errstate(invalid="ignore"):
        return np.where(panel.next_ts <= limit[:, None], panel.next_price, np.nan)


def main():
    from ..replay.__main__ import parse_ts
    from .__main__ import fmt
    from .. import venues
    from .market import load_markets
    p = argparse.ArgumentParser(prog="pradolab.backtest.statarb")
    p.add_argument("which", nargs="?", default="all", choices=("all", "pairs", "pca"))
    p.add_argument("--root", required=True)
    p.add_argument("--exchange", default="binance_futures")
    p.add_argument("--start", required=True, help="UTC day; its universe and clock size are taken from this day")
    p.add_argument("--end", required=True, help="UTC time, exclusive")
    p.add_argument("--top", type=int, default=40)
    p.add_argument("--bars-per-day", type=float, default=1000.0, help="panel clock, sized on the first day")
    p.add_argument("--every", type=int, default=5, help="trade on every k-th panel bar")
    p.add_argument("--max-fill-delay", type=float, default=60.0,
                   help="seconds: a fill is the first trade after the decision's close if it comes this soon")
    p.add_argument("--formation-days", type=float, default=2.0)
    p.add_argument("--trading-days", type=float, default=1.0)
    venues.add_args(p)
    p.add_argument("--slippage-bps", type=float, default=1.0)
    p.add_argument("--leverage", type=float, default=1.0)
    p.add_argument("--margin", default="cross", choices=MARGINS)
    p.add_argument("--capital", type=float, default=10_000.0)
    p.add_argument("--no-funding", action="store_true")
    p.add_argument("--rebalance", type=float, help="also resize the legs when one drifts this far from its weight")
    p.add_argument("--out", help="result folder (default ROOT/statarb/run-START-END-WHICH)")
    p.add_argument("--cpcv", help="N,k: CPCV of picking the best trial on the training rows (overfit.cpcv_select), e.g. 9,2")
    args = p.parse_args()
    args.fee_bps = venues.taker_bps(args.exchange, args.venue) if args.fee_bps is None else args.fee_bps
    sys.stdout.reconfigure(errors="replace")

    start, end = parse_ts(args.start), parse_ts(args.end)
    start -= start % DAY_MS
    panel = load_days(args.root, args.exchange, start, end, args.top, args.bars_per_day,
                      os.path.join(args.root, "statarb", "panel")).every(args.every)
    panel = panel.without(venues.unlisted(args.root, args.exchange, args.venue, panel.symbols))
    t, symbols, price = panel.t_close, panel.symbols, panel.price
    fill = fill_prices(panel, args.max_fill_delay * 1000)
    late = np.isnan(fill[np.isfinite(price)]).mean() * 100
    print(f"{len(t):,} bars x {len(symbols)} symbols ({len(t) / ((t[-1] - t[0]) / DAY_MS):,.0f} per day), "
          f"{int(panel.gap.sum())} gap row(s); no fill within {args.max_fill_delay:g} s and before the next close on "
          f"{late:.2f}% of priced cells")
    markets = load_markets(args.root, args.exchange, symbols, int(t[0]), int(t[-1]), not args.no_funding, args.venue)
    t0 = time.perf_counter()
    rep = run_trials(t, symbols, price, returns=panel.returns, fill_price=fill,
                     formation_days=args.formation_days, trading_days=args.trading_days,
                     pairs_grid=PAIRS_GRID if args.which in ("all", "pairs") else None,
                     pca_grid=PCA_GRID if args.which in ("all", "pca") else None, markets=markets,
                     fee_bps=args.fee_bps, slippage_bps=args.slippage_bps, capital=args.capital,
                     leverage=args.leverage, margin=args.margin, rebalance=args.rebalance)
    print(f"{len(rep['folds'])} folds, trading from {datetime.fromtimestamp(t[rep['start_row']] / 1000, timezone.utc):%Y-%m-%d %H:%M}"
          f"; {rep['n_trials']} trials in {time.perf_counter() - t0:.0f} s; funding "
          f"{'included' if all(m.funding_known for m in markets.values()) else 'not available, left out'}")
    print_report(rep, fmt)
    if args.cpcv:
        rep["cpcv"] = print_cpcv(rep, *map(int, args.cpcv.split(",")))
    out = args.out or os.path.join(args.root, "statarb", f"run-{_stamp(start)}-{_stamp(end)}-{args.which}")
    save(rep, out, t, symbols, vars(args))
    print(f"\nsaved {out}")


COLS = ["total_return", "return_before_costs", "sharpe", "psr", "dsr", "sharpe_gross", "dsr_gross", "max_drawdown",
        "turnover", "fees", "funding", "gross_exposure", "beta_btc", "beta_pc1"]


def print_report(rep: dict, fmt):
    label = lambda m: m["strategy"] + " " + " ".join(f"{k}={v:g}" for k, v in m["params"].items())  # noqa: E731
    rows = sorted(rep["trials"], key=lambda m: m["sharpe"] if math.isfinite(m["sharpe"]) else -math.inf, reverse=True)
    cell = lambda c, m: fmt({"psr": "dsr", "dsr_gross": "dsr", "sharpe_gross": "sharpe"}.get(c, c), m.get(c, math.nan))  # noqa: E731 (psr: one trial, as a %)
    width = {c: max(10, len(c) + 2) for c in COLS}
    print(f"\n{'trial':<42}" + "".join(f"{c:>{width[c]}}" for c in COLS))
    for m in rows + [None] + rep["baselines"]:
        print("  ---" if m is None else f"{label(m):<42}" + "".join(f"{cell(c, m):>{width[c]}}" for c in COLS))
    stale = [m["stale_bars"] for m in rep["trials"] + rep["baselines"] if m.get("stale_bars")]
    if stale:
        print(f"warning: up to {max(stale)} bar(s) marked a held leg at an old price (stale_bars)")
    best = {s: next((m for m in rows if m["strategy"] == s), None) for s in ("pairs", "pca")}
    print(f"\noverfitting: {rep['n_trials']} trials; best DSR {fmt('dsr', max((m['dsr'] for m in rows), default=math.nan))}; "
          f"PBO {fmt('pbo', rep['pbo'])} all, " + ", ".join(f"{s} {fmt('pbo', v)}" for s, v in rep["pbo_by_strategy"].items()))
    print(f"before fees and slippage (funding kept): best Sharpe {max((m['sharpe_gross'] for m in rows), default=math.nan):.2f}, "
          f"best DSR {fmt('dsr', max((m['dsr_gross'] for m in rows), default=math.nan))}, PBO {fmt('pbo', rep['pbo_gross'])}. "
          f"After costs every Sharpe <= 0 makes DSR ~0 by construction; the pre-cost DSR is the informative one.")
    if rep.get("horizon_betas"):
        print("\nalt basket (equal weight, log returns) beta to BTC over the trading span, by horizon:")
        print(f"{'horizon':<20}{'n':>7}{'beta':>8}{'se':>8}{'95% CI':>18}")
        for h in rep["horizon_betas"]:
            ci = f"[{h['lo']:.2f}, {h['hi']:.2f}]"
            print(f"{h['horizon']:<20}{h['n']:>7}{h['beta']:>8.2f}{h['se']:>8.2f}{ci:>18}")
    if "btc_return" in rep:
        print(f"\nBTC log return {rep['btc_return'] * 100:+.2f}% over the trading span; {rep['down_days']} day(s) it "
              f"fell, {rep['btc_down_return'] * 100:+.2f}% on those days. On those days (log returns):")
        print(f"{'':<42}{'return':>15}{'beta to BTC':>15}{'beta part':>15}{'residual':>15}")
        for m in [b for b in best.values() if b] + rep["baselines"]:
            if "down_return" in m:
                print(f"{label(m):<42}{m['down_return'] * 100:>+14.2f}%{m['down_beta_btc']:>15.3f}"
                      f"{m['down_market_part'] * 100:>+14.2f}%{m['down_residual'] * 100:>+14.2f}%")
    if rep.get("beta_folds"):
        print("\nBTC-hedged baseline per trading day (log returns): hedged = basket - formation beta x BTC = "
              "drift part + residual")
        print(f"{'day':<12}{'BTC':>9}{'basket':>9}{'beta form':>11}{'beta trade':>11}{'hedged':>9}{'drift':>9}"
              f"{'residual':>10}")
        for f in rep["beta_folds"]:
            print(f"{f['day']:<12}{f['btc'] * 100:>+8.2f}%{f['basket'] * 100:>+8.2f}%{f['beta_formation']:>11.2f}"
                  f"{f['beta_trading']:>11.2f}{f['hedged'] * 100:>+8.2f}%{f['drift_part'] * 100:>+8.2f}%"
                  f"{f['residual'] * 100:>+9.2f}%")
        down = [f for f in rep["beta_folds"] if f["btc"] < 0]
        if down:
            print(f"{'BTC down':<12}{sum(f['btc'] for f in down) * 100:>+8.2f}%"
                  f"{sum(f['basket'] for f in down) * 100:>+8.2f}%{'':>22}{sum(f['hedged'] for f in down) * 100:>+8.2f}%"
                  f"{sum(f['drift_part'] for f in down) * 100:>+8.2f}%{sum(f['residual'] for f in down) * 100:>+9.2f}%")
    if rep.get("pairs"):
        top = [f"{a}/{b} {beta:.2f}" for a, b, beta, _ in rep["pairs"][0][:5]]
        print(f"\npairs of the first fold (beta): {', '.join(top) or 'none'}; per fold: "
              + " ".join(str(len(p)) for p in rep["pairs"]))


def print_cpcv(rep: dict, n_groups: int, k: int) -> dict:
    """CPCV of "pick the trial with the best Sharpe on the training rows": the out-of-sample Sharpe of each backtest
    path (per row, as the report's). Information flows forward: rows after a test group keep its positions until
    the fold ends, and the next folds choose pairs and hedges on formation days that include it. So each test group
    is followed by an embargo of formation + trading rows (mean over the folds). With 9 trading days use about 9
    groups: fewer leave some splits with no training rows."""
    from .overfit import cpcv_select
    folds = np.asarray(rep["folds"])
    embargo = int(round(np.mean(folds[:, 1] - folds[:, 0]) + np.mean(folds[:, 2] - folds[:, 1])))
    out = cpcv_select(rep["returns"], n_groups, k, embargo=embargo)
    names = [m["strategy"] + " " + " ".join(f"{a}={b:g}" for a, b in m["params"].items()) for m in rep["trials"]]
    sh = [p["sharpe"] for p in out["paths"]]
    print(f"CPCV ({n_groups} groups, {k} tested, embargo {embargo} rows = formation + trading): {len(out['picks'])} "
          f"splits, {len(sh)} paths. Out-of-sample Sharpe per row of picking the best trial: "
          f"{', '.join(f'{v:.3f}' for v in sorted(sh))}; picked: "
          + ", ".join(f"{names[i]} x{out['picks'].count(i)}" for i in sorted(set(out["picks"]))))
    return {"n_groups": n_groups, "k": k, "embargo": embargo, "sharpe": sh, "total": [p["total"] for p in out["paths"]],
            "picks": out["picks"]}


def save(rep: dict, out: str, t, symbols, args: dict):
    os.makedirs(out, exist_ok=True)
    clean = lambda v: None if isinstance(v, float) and not math.isfinite(v) else v  # noqa: E731
    rows = [{k: clean(v) for k, v in m.items()} for m in rep["trials"] + rep["baselines"]]
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"args": args, "symbols": symbols, "folds": rep["folds"], "n_trials": rep["n_trials"],
                   "pbo": clean(rep["pbo"]), "pbo_by_strategy": {k: clean(v) for k, v in rep["pbo_by_strategy"].items()},
                   "pairs": rep.get("pairs"), "trials": rows[:rep["n_trials"]], "baselines": rows[rep["n_trials"]:],
                   "beta_folds": rep.get("beta_folds"), "horizon_betas": rep.get("horizon_betas"), "cpcv": rep.get("cpcv"),
                   "pbo_gross": clean(rep["pbo_gross"]),
                   **{k: rep[k] for k in ("btc_return", "btc_down_return", "down_days") if k in rep}}, f, indent=1)
    keys = list(dict.fromkeys(k for r in rows for k in r if k != "params"))
    with open(os.path.join(out, "trials.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["params"] + keys)
        for r in rows:
            wr.writerow([json.dumps(r["params"])] + [r.get(k) for k in keys])
    np.savez_compressed(os.path.join(out, "returns.npz"), returns=rep["returns"], returns_gross=rep["returns_gross"],
                        t=np.asarray(t)[rep["start_row"] + 1:], trials=np.array([json.dumps(
                            {"strategy": m["strategy"], **m["params"]}) for m in rep["trials"]]))


if __name__ == "__main__":
    main()
