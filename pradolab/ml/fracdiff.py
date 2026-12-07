"""Fractional differencing with a fixed-width window (FFD, López de Prado, AFML ch. 5).

Prices are not stationary (their mean and spread wander), so a model fit on them learns a past that does not come
back; returns (d = 1) are stationary but have forgotten the level. Differencing by a fraction d in between keeps
much of the memory while making the series stationary:
  x~_t = sum_k w_k x_{t-k},  w_0 = 1,  w_k = -w_{k-1} (d - k + 1) / k,
i.e. 1, -d, -d(1-d)/2, ... The weights shrink slowly for small d; FFD keeps them until |w_k| falls below `thres`
(fixed window, so every value uses the same number of past prices and no future one). d = 0 returns the series,
d = 1 the first difference.

`min_d` walks d up a grid and returns the smallest d whose FFD series passes the ADF test with a constant (one lag,
as AFML snippet 5.4) at MacKinnon's 5% value; its table also gives each d's correlation with the original series,
the memory kept. Fit it on the data before the holdout (the CLI does).
"""
import math

import numpy as np

from ..backtest.statarb import _adf_design, _adf_fit

THRESHOLD = 1e-4  # weights below this are dropped: the window length follows from d
_ADF_C5 = (-2.86154, -2.8903, -4.234)  # MacKinnon (2010), one variable with a constant, 5%: tau, b1, b2


def weights(d: float, thres: float = THRESHOLD) -> np.ndarray:
    """FFD weights w_0 .. w_l, newest price first, up to the last one with |w| >= thres."""
    if not d >= 0 or not thres > 0:
        raise ValueError("need d >= 0 and thres > 0")
    w = [1.0]
    for k in range(1, 1_000_000):
        nxt = -w[-1] * (d - k + 1) / k
        if abs(nxt) < thres:
            break
        w.append(nxt)
    return np.array(w)


def ffd(x, d: float, thres: float = THRESHOLD) -> np.ndarray:
    """The series differenced by d with a fixed window: NaN until a full window, and wherever it holds a NaN."""
    x = np.asarray(x, dtype=float)
    w = weights(d, thres)
    out = np.full(len(x), np.nan)
    if len(x) >= len(w):
        out[len(w) - 1:] = np.convolve(x, w, mode="valid")  # convolve flips w: out_t = sum_k w_k x_{t-k}
    return out


def longest_run(x) -> slice:
    """The longest stretch of consecutive finite values (a gap in the data must not be bridged)."""
    ok = np.r_[False, np.isfinite(np.asarray(x, dtype=float)), False]
    edges = np.flatnonzero(np.diff(ok.astype(np.int8)))
    if not len(edges):
        return slice(0, 0)
    starts, stops = edges[::2], edges[1::2]
    k = int(np.argmax(stops - starts))
    return slice(int(starts[k]), int(stops[k]))


def adf(x, lags: int = 1) -> float:
    """ADF t statistic of gamma in dx_t = gamma x_{t-1} + sum_{i<=lags} phi_i dx_{t-i} + c + e, on the longest run
    of finite values (joining runs across a gap would fake a jump)."""
    x = np.asarray(x, dtype=float)
    x = x[longest_run(x)]
    y, X = _adf_design(x, np.diff(x), lags)
    if len(y) <= X.shape[1] + 2:
        return math.nan
    return _adf_fit(y, np.column_stack([X, np.ones(len(y))]))[0]


def critical(n: int) -> float:
    """5% critical value of the ADF statistic with a constant for n observations."""
    return _ADF_C5[0] + _ADF_C5[1] / n + _ADF_C5[2] / n ** 2


def min_d(x, thres: float = THRESHOLD, step: float = 0.05, top: float = 1.0) -> dict:
    """{"d": smallest d on the grid 0, step, .. top whose FFD passes the 5% ADF test (None: none does), "table":
    [{d, adf, critical, corr (with x), window, n}]}; stops at the first d that passes."""
    x = np.asarray(x, dtype=float)
    table = []
    for d in np.round(np.arange(0, top + step / 2, step), 10):
        f = ffd(x, d, thres)
        run = longest_run(np.where(np.isfinite(x), f, np.nan))
        n = run.stop - run.start
        stat = adf(f[run])
        corr = float(np.corrcoef(f[run], x[run])[0, 1]) if n > 2 else math.nan
        table.append({"d": float(d), "adf": stat, "critical": critical(n), "corr": corr,
                      "window": len(weights(d, thres)), "n": n})
        if stat < critical(n):
            return {"d": float(d), "table": table}
    return {"d": None, "table": table}
