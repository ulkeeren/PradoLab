"""Trend-following and mean-reversion in their textbook forms, as lab strategies f(panel, ctx, **params) -> weights.

- `tsmom`: time-series momentum (Moskowitz, Ooi & Pedersen 2012). Each coin is long if its return over the last
  `lookback` days is positive, short if negative, sized to `target_vol` (40% a year, as in the paper) by its ex-ante
  volatility: an exponentially weighted variance of daily returns with a 60-day centre of mass. The book is the
  average over the coins with a signal, so it is not dollar-neutral and its gross floats (about 0.4-0.6 here).
- `xsmom`: cross-sectional momentum (Jegadeesh & Titman 1993; Liu, Tsyvinski & Wu 2022 for crypto). Rank the coins
  on their return from `lookback` days ago to `skip` days ago, long the top fifth, short the bottom fifth, equal
  weights, rebalanced every `hold` days. `by_sector` ranks inside each sector instead (sector-neutral).
- `reversal`: short-term reversal (Lehmann 1990; Da, Liu & Schaumburg 2014 for the sector-adjusted version): the
  same book on minus the last `lookback` days' return, rebalanced daily.
- `residual_mr`: mean reversion of residuals (Avellaneda & Lee 2010, the sector-ETF version). The residual return is
  the lab's sector- and beta-neutral one. Over the last `window` days its demeaned running sum X is fitted as an
  AR(1), the discrete Ornstein-Uhlenbeck process X' = a + b X + noise. Coins with 0 < b < 1 and a mean reversion time
  -1/ln b under `max_tau` of the window get the s-score -(m - mean m) / sigma_eq, with m = a / (1 - b) and
  sigma_eq = sd(noise) / sqrt(1 - b^2) (the X of a demeaned window ends at 0). Open long at s <= -entry, short at
  s >= entry, close a long once s >= -exit and a short once s <= exit. A coin without a score that day (it left the
  universe or fails the filter) is closed: there is no signal to exit on later. Data hole days are cut out of the
  windows and change no position. The book (+1 per long, -1 per short) is then
  neutralised against the sectors and betas, which is the hedge (the paper sells the sector ETF), and scaled to
  gross 1. The half-life ln 2 / kappa is reported in days.

Every signal at row t uses closes up to day[t]; `lab.evaluate` trades it at the fill an hour later.
"""
import numpy as np

from ..backtest.statarb import pca_states
from . import lab


def _logc(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(p.close)


def _past(logc, a: int, b: int = 0) -> np.ndarray:
    """log close[t - b] - log close[t - a] (a > b), NaN where the history is short."""
    out = np.full(logc.shape, np.nan)
    if a < len(logc):
        out[a:] = logc[a - b:len(logc) - b] - logc[:len(logc) - a]
    return out


def ewma_vol(r, com: float = 60.0, min_obs: int = 30) -> np.ndarray:
    """Annualised ex-ante volatility: EWMA of squared daily returns (centre of mass `com`), known at row t."""
    r = np.asarray(r, dtype=float)
    alpha = 1 / (1 + com)
    var, n = np.full(r.shape[1], np.nan), np.zeros(r.shape[1])
    out = np.full(r.shape, np.nan)
    for t in range(len(r)):
        ok = np.isfinite(r[t])
        var = np.where(ok, np.where(np.isfinite(var), (1 - alpha) * var + alpha * r[t] ** 2, r[t] ** 2), var)
        n += ok
        out[t] = np.where(n >= min_obs, np.sqrt(var * lab.YEAR), np.nan)
    return out


def tsmom(p, ctx, lookback: int, target_vol: float = 0.40, com: float = 60.0) -> np.ndarray:
    sig = np.sign(_past(_logc(p), lookback))
    vol = ctx.get(("vol", com))
    if vol is None:
        vol = ctx[("vol", com)] = ewma_vol(ctx["r"], com)
    ok = p.universe & np.isfinite(sig) & (sig != 0) & (vol > 0)
    n = ok.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, sig * target_vol / vol / np.maximum(n, 1), 0.0)


def xsmom(p, ctx, lookback: int, skip: int = 1, hold: int = 7, by_sector: bool = False, q: float = 0.2):
    w = lab.long_short(_past(_logc(p), lookback, skip), p.universe, q, p.sector if by_sector else None)
    return lab.every(w, hold)


def reversal(p, ctx, lookback: int, by_sector: bool = False, q: float = 0.2):
    return lab.long_short(-_past(_logc(p), lookback), p.universe, q, p.sector if by_sector else None)


def ou_scores(e, mask, window: int, max_tau: float = 0.5):
    """[T x N] s-scores and half-lives (days) of the residual returns `e` (see the module doc); NaN where a coin is
    out of the mask, lacks a full window or fails the mean-reversion filter."""
    e = np.asarray(e, dtype=float)
    s, half = np.full(e.shape, np.nan), np.full(e.shape, np.nan)
    for t in range(window - 1, len(e)):
        win = e[t - window + 1:t + 1]
        idx = np.flatnonzero(mask[t] & np.isfinite(win).all(axis=0))
        if len(idx) < 2:
            continue
        x = np.cumsum(win[:, idx] - win[:, idx].mean(axis=0), axis=0)
        x0, x1 = x[:-1], x[1:]
        mx0, mx1 = x0.mean(axis=0), x1.mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = ((x0 - mx0) * (x1 - mx1)).sum(axis=0) / ((x0 - mx0) ** 2).sum(axis=0)
            a = mx1 - b * mx0
            noise = x1 - a - b * x0
            ok = (b > 0) & (b < 1) & (-1 / np.log(b) < max_tau * window)
            m = a / (1 - b)
            sig = np.sqrt(noise.var(axis=0, ddof=1) / (1 - b * b))
        ok &= sig > 0
        if not ok.any():
            continue
        k = idx[ok]
        s[t, k] = -(m[ok] - m[ok].mean()) / sig[ok]
        half[t, k] = np.log(2) / -np.log(b[ok])
    return s, half


def residual_mr(p, ctx, window: int = 60, entry: float = 1.25, exit: float = 0.5, max_tau: float = 0.5):
    key, live = ("ou", window, max_tau), ~p.hole
    if key not in ctx:
        ctx[key] = ou_scores(ctx["resid"][live], p.universe[live], window, max_tau)
    s, state = np.nan_to_num(ctx[key][0]), np.zeros(p.universe.shape)  # a score of 0 closes either side
    state[live] = pca_states(s, [(0, 0, len(s))], entry, exit)
    w = lab.neutralize(np.where(p.universe, state, np.nan), p.universe, p.sector, ctx["beta"])
    w = np.nan_to_num(w)
    gross = np.abs(w).sum(axis=1, keepdims=True)
    return np.where(gross > 1e-12, w / np.where(gross > 0, gross, 1), 0.0)


GRID = [("tsmom", {"lookback": lb}, tsmom) for lb in (30, 90, 180, 365)] + \
       [("xsmom", {"lookback": lb, "by_sector": s}, xsmom) for lb in (7, 14, 28, 56) for s in (False, True)] + \
       [("reversal", {"lookback": lb, "by_sector": s}, reversal) for lb in (1, 3, 7) for s in (False, True)] + \
       [("residual_mr", {"window": w, "entry": e}, residual_mr) for w in (60, 90) for e in (1.25, 2.0)]


def benchmarks(p, ctx) -> dict:
    """Books that are not trials: the universe equally weighted (long) and BTC alone."""
    n = p.universe.sum(axis=1, keepdims=True)
    out = {"equal_weight_long": np.where(p.universe, 1 / np.maximum(n, 1), 0.0)}
    if "BTCUSDT" in p.symbols:
        w = np.zeros(p.universe.shape)
        w[:, p.symbols.index("BTCUSDT")] = 1.0
        out["btc_long"] = w
    return out
