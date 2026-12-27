"""Is one forecast, or one strategy, better than another? The yardsticks of the fifty papers of TG-102 that the lab did not have.

- `oos_r2`: Welch & Goyal (2007), Campbell & Thompson (2007), Gu, Kelly & Xiu (2020): how much smaller the squared error is than that of
  a benchmark forecast known at the time (the mean so far, or zero for daily returns). Negative: worse than knowing nothing.
- `pinball`: the loss of a quantile forecast (what DeepAR and the Temporal Fusion Transformer are trained on). A forecast of the 5%
  quantile pays 0.95 per point when the return falls below it and 0.05 per point when it stays above.
- `qlike`: Patton (2011): the loss for variance forecasts whose ranking survives a noisy measure of the variance, such as r^2.
- `paired`: Diebold & Mariano (1995): the difference of two loss (or return) series day by day, and its t-value. Two series that share
  their good and bad days can differ provably where their separate error bars overlap.
- `sharpe_diff`: Ledoit & Wolf (2008): the same for two Sharpe ratios, with their studentized bootstrap.
- `discoveries`: Benjamini & Hochberg (1995), the idea behind Bajgrowicz & Scaillet (2012) and Harvey & Liu (2020): which of many
  p-values to believe if a share `rate` of the believed ones may be false. Between "test each at 5%" and "not one may be false".
"""
import math
from statistics import NormalDist

import numpy as np

from .reality import block_length, drawn_days, mean_se


def oos_r2(y, forecast, benchmark=0.0) -> float:
    y, f, b = np.broadcast_arrays(*(np.asarray(v, float) for v in (y, forecast, benchmark)))
    ok = np.isfinite(y + f + b)
    return 1 - ((y - f)[ok] ** 2).sum() / ((y - b)[ok] ** 2).sum()


def pinball(y, forecast, q: float) -> np.ndarray:
    d = np.asarray(y, float) - forecast
    return np.maximum(q * d, (q - 1) * d)


def qlike(variance, forecast) -> np.ndarray:
    return np.log(forecast) + np.asarray(variance, float) / forecast


def paired(a, b) -> tuple[float, float, float]:
    """(mean of a - b, t, two-sided p); the standard error is that of the stationary bootstrap, for days that depend on each other."""
    d = np.asarray(a, float) - b
    se = float(mean_se(d, block_length(d)))
    t = d.mean() / se if se > 0 else math.nan
    return float(d.mean()), float(t), 2 * NormalDist().cdf(-abs(t))


def _pull(x) -> tuple[np.ndarray, np.ndarray]:
    """Sharpe ratio over the last axis, and each day's pull on it (as in `reality.sharpe_se`)."""
    sd = x.std(axis=-1, keepdims=True)
    z = (x - x.mean(axis=-1, keepdims=True)) / sd
    sr = x.mean(axis=-1, keepdims=True) / sd
    return sr[..., 0], z - sr / 2 * (z ** 2 - 1)


def sharpe_diff(a, b, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """(Sharpe of a - Sharpe of b, per period, two-sided p). Each redrawn history measures its own standard error."""
    x = np.stack([np.asarray(a, float), np.asarray(b, float)])
    t, rng = x.shape[1], np.random.default_rng(seed)
    sr, u = _pull(x)
    block, diff = max(block_length(u[0] - u[1]), 5.0), sr[0] - sr[1]  # 5: volatility clusters even where the pulls look independent
    far = abs(diff) / mean_se(u[0] - u[1], block)
    worse = 0
    for k in range(0, n_boot, 100):
        s, v = _pull(x[:, drawn_days(t, block, min(100, n_boot - k), rng)])
        worse += int((np.abs(s[0] - s[1] - diff) >= far * mean_se(v[0] - v[1], block)).sum())
    return float(diff), (worse + 1) / (n_boot + 1)


def discoveries(p, rate: float = 0.10) -> np.ndarray:
    """[N] True for the p-values to believe."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    good = np.flatnonzero(p[order] <= rate * np.arange(1, len(p) + 1) / len(p))
    out = np.zeros(len(p), bool)
    out[order[:good[-1] + 1 if len(good) else 0]] = True
    return out
