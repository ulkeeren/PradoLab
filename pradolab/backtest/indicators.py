"""Causal indicators on numpy arrays: value i depends on x[:i+1] only, NaN until enough history exists."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _window(x, n: int, fn) -> np.ndarray:
    if n < 1:
        raise ValueError(f"window must be >= 1, got {n}")
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1:] = fn(sliding_window_view(x, n), axis=1)
    return out


def sma(x, n: int) -> np.ndarray:
    return _window(x, n, np.mean)


def rolling_std(x, n: int) -> np.ndarray:
    """Population standard deviation (the Bollinger band convention)."""
    return _window(x, n, np.std)


def rolling_max(x, n: int) -> np.ndarray:
    return _window(x, n, np.max)


def rolling_min(x, n: int) -> np.ndarray:
    return _window(x, n, np.min)


def shift(x, k: int = 1) -> np.ndarray:
    """x[i - k] at i: the value k bars ago (e.g. a channel that excludes the current bar)."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:len(x) - k]
    return out


def ema(x, n: int) -> np.ndarray:
    """Exponential MA, alpha = 2 / (n + 1), seeded with the SMA of the first n values (TA-Lib convention).

    Leading NaNs (e.g. the warm-up of another indicator) are skipped.
    """
    if n < 1:
        raise ValueError(f"window must be >= 1, got {n}")
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    valid = np.flatnonzero(~np.isnan(x))
    if len(valid) == 0 or len(x) - valid[0] < n:
        return out
    s = valid[0]
    a = 2.0 / (n + 1)
    v = x[s:s + n].mean()
    out[s + n - 1] = v
    for i in range(s + n, len(x)):
        v += a * (x[i] - v)
        out[i] = v
    return out


def rsi(x, n: int = 14) -> np.ndarray:
    """Wilder's RSI (0..100): averages seeded with the plain mean of the first n changes, then smoothed by 1/n."""
    if n < 1:
        raise ValueError(f"window must be >= 1, got {n}")
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) <= n:
        return out
    d = np.diff(x)
    up, dn = np.maximum(d, 0.0), np.maximum(-d, 0.0)
    au, ad = up[:n].mean(), dn[:n].mean()
    out[n] = _rsi(au, ad)
    for i in range(n + 1, len(x)):
        au = (au * (n - 1) + up[i - 1]) / n
        ad = (ad * (n - 1) + dn[i - 1]) / n
        out[i] = _rsi(au, ad)
    return out


def _rsi(au: float, ad: float) -> float:
    if ad == 0:
        return 50.0 if au == 0 else 100.0
    return 100.0 - 100.0 / (1.0 + au / ad)
