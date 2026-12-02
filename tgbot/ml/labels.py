"""Triple-barrier labels (López de Prado, AFML ch. 3).

From each bar's close, follow the closes of the next `max_bars` bars. The label ends at the first of three barriers:
the upper one (profit take, `pt` volatility units above the entry), the lower one (stop loss, `sl` units below) or
the vertical one (`max_bars` bars later). One volatility unit is sigma * sqrt(max_bars): the rolling per-bar
volatility at the entry scaled to the horizon, so pt = sl = 1 means "a one-sigma move before time runs out".
The label is 1 when the path went up first (the upper barrier, or a positive return at the vertical one), else 0.
Its window [t0, t1] (entry bar, touch bar) is what purged cross-validation needs.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

UPPER, LOWER, VERTICAL = 1, -1, 0


def triple_barrier(close, sigma, pt: float = 1.0, sl: float = 1.0, max_bars: int = 20):
    """(y, t1, touch, ret) per bar: label, bar index of the touch, which barrier (UPPER/LOWER/VERTICAL) and the log
    return from the entry close to the touch. Bars whose window runs past the data or whose sigma is not > 0 get
    t1 = -1 (no label)."""
    if max_bars < 1 or not (pt > 0 and sl > 0):
        raise ValueError("max_bars must be >= 1 and pt, sl > 0")
    logc = np.log(np.asarray(close, dtype=float))
    sigma = np.asarray(sigma, dtype=float)
    n = len(logc)
    y, t1, touch, ret = np.zeros(n, np.int8), np.full(n, -1, np.int64), np.zeros(n, np.int8), np.full(n, np.nan)
    m = n - max_bars  # bars with a full window ahead
    if m <= 0:
        return y, t1, touch, ret
    path = sliding_window_view(logc, max_bars + 1)[:m]
    r = path[:, 1:] - path[:, :1]  # m x max_bars: return after 1..max_bars bars
    width = sigma[:m] * np.sqrt(max_bars)
    up, dn = r >= (pt * width)[:, None], r <= -(sl * width)[:, None]
    never = max_bars  # argmax of an all-False row is 0, so mark "not hit" explicitly
    first_up = np.where(up.any(1), up.argmax(1), never)
    first_dn = np.where(dn.any(1), dn.argmax(1), never)
    j = np.minimum(np.minimum(first_up, first_dn), max_bars - 1)  # 0-based step of the touch
    rows = np.arange(m)
    hit = np.where(first_up < first_dn, UPPER, np.where(first_dn < first_up, LOWER, VERTICAL))
    valid = width > 0  # NaN (warm-up) or a flat market: no barrier to touch
    ret[:m] = np.where(valid, r[rows, j], np.nan)
    touch[:m] = np.where(valid, hit, 0)
    y[:m] = (valid & ((hit == UPPER) | ((hit == VERTICAL) & (r[rows, j] > 0)))).astype(np.int8)
    t1[:m] = np.where(valid, rows + j + 1, -1)
    return y, t1, touch, ret
