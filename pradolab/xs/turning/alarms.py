"""Alarms that add up small pieces of evidence and ring at a level set beforehand by how often they may ring falsely (TG-76).

Everything is known at the close it answers for: thresholds come from the days up to the last refit.
"""
import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..turns import Method, closes_of, volatility

BLOCK, PATHS = 20, 1000
T, HORIZON, LAGS, QUIET = 219, 20, 4, 0.177  # Astill et al.: training days, days that choose the kernel, AR lags, boundary
K, M, N = 10, 10, 2  # Whitehouse et al.: days of a start, and before and in a crash


def each(fn):
    """`fn(r, year)` for every market on its own, with the open days in its year: coins never close."""
    def run(m):
        out = np.full(m.r.shape, np.nan)
        for i, kind in enumerate(m.kind):
            rows = closes_of(m, i)[0]
            out[rows, i] = fn(m.r[rows, i], 365 if kind == "coins" else 252)
        return out
    return run


def limit(u, days: float) -> float:
    """The level that S = max(0, S + u) reaches once in `days` on average while nothing has changed: bisection on 1,000
    paths of blocks of 20 days of `u`, the evidence of quiet days."""
    start = np.random.default_rng(0).integers(0, len(u) - BLOCK + 1, (PATHS, math.ceil(3 * days / BLOCK)))
    w = np.cumsum(sliding_window_view(u, BLOCK)[start].reshape(PATHS, -1), axis=1)
    top = np.maximum.accumulate(w - np.minimum(np.minimum.accumulate(w, axis=1), 0), axis=1)
    lo, hi = 0.5, 100.0
    for _ in range(14):
        h = (lo + hi) / 2
        rang = int(np.sum(top[:, -1] >= h))  # days watched per alarm; a path without one was watched to its end
        lo, hi = (h, hi) if rang and (np.sum(top < h) + rang) / rang < days else (lo, h)
    return hi


def cusum(years: float):
    """The direction by CUSUM (Page 1954; false-alarm budget as in Shin, Ramdas & Rinaldo 2023): in a bullish state every
    loss, in a bearish one every gain counts, in units of the volatility of the day before and at most 4. At level h the state
    turns; over h / 2 the answer is neutral. h allows one false alarm in `years` years, on blocks of the days so far moved to
    a yearly Sharpe ratio of 2 (ours) in the direction of the state. Refitted yearly; no answer before the first alarm (ours)."""
    def run(r, year):
        z = np.r_[np.nan, np.clip(r[1:] / np.maximum(volatility(r)[:-1], 1e-9), -4, 4)]
        out, state, up, down = np.full(len(r), np.nan), 0, 0.0, 0.0
        for q in range(year, len(r), year):
            e = z[31:q + 1] - z[31:q + 1].mean()
            falls, gains = (limit(s * e - 2 / math.sqrt(year), years * year) for s in (-1, 1))
            for t in range(q + 1, min(q + year, len(r) - 1) + 1):
                up, down = max(0.0, up + z[t]) if state < 1 else 0.0, max(0.0, down - z[t]) if state > -1 else 0.0
                if up >= gains or down >= falls:
                    state, up, down = 1 if up >= gains else -1, 0.0, 0.0
                if state:
                    out[t] = 0 if up > gains / 2 or down > falls / 2 else state
        return out
    return each(run)


def volcusum(r, year) -> np.ndarray:
    """Half the position from the alarm that volatility has doubled until the alarm that it is back (Lyu & Lee 2026): CUSUM of
    log squared returns over a slow volatility (EWMA of 250 days, 20 days old), floored 4 under their mean. One false alarm a
    year, refitted yearly. The half, the way back (the same midpoint, seen from the other side) and leaving days without any
    move out of the mean are ours."""
    slow = np.r_[np.full(20, np.nan), volatility(r, com=250.0)[:-20]]
    z = np.abs(r) / np.maximum(slow, 1e-9)
    x = np.where(np.isfinite(slow), np.log(np.maximum(z, 1e-9) ** 2), np.nan)
    out, stress, s = np.full(len(r), np.nan), False, 0.0
    for q in range(year, len(r), year):
        seen = x[50:q + 1]
        moved = seen[z[50:q + 1] > 1e-9]
        mean, sd = moved.mean(), moved.std()
        k, v = math.log(4) / (2 * sd), (np.maximum(x, mean - 4) - mean) / sd
        rise, fall = limit(v[50:q + 1] - k, year), limit(-v[50:q + 1] - k, year)
        for t in range(q + 1, min(q + year, len(r) - 1) + 1):
            s = max(0.0, s + (k - v[t] if stress else v[t] - k))
            if s >= (fall if stress else rise):
                stress, s = not stress, 0.0
            out[t] = 0.5 if stress else 1.0
    return out


def residuals(y, t: int, end: int) -> np.ndarray:
    """What an autoregression without intercept leaves of y[t - T + 1:end]; fitted on the T days to t, order by BIC."""
    lags = np.column_stack([y[t - T + 1 - k:end - k] for k in range(1, LAGS + 1)])
    now, best, left = y[t - T + 1:end], math.inf, None
    for p in range(LAGS + 1):
        b = np.linalg.lstsq(lags[:T, :p], now[:T], rcond=None)[0] if p else np.zeros(0)
        e = now - lags[:, :p] @ b
        bic = T * math.log(max(float(np.mean(e[:T] ** 2)), 1e-30)) + p * math.log(T)
        if bic < best:
            best, left = bic, e
    return left


def spot(e) -> np.ndarray:
    """Volatility of each day from the days before it only: a Gaussian kernel over 1 to 19 of them, whichever number came
    closest to the squares of the last 20 days, today's too."""
    sq, n = e ** 2, len(e)
    var = np.full((19, n), np.nan)
    for i in range(19):
        w = np.exp(-(np.arange(1, i + 2) / (i + 2)) ** 2 / 2)
        var[i, i + 1:] = np.convolve(sq, w / w.sum())[i:n - 1]
    miss = np.cumsum(np.nan_to_num((var - sq) ** 2), axis=1)
    out = np.full(n, np.nan)
    best = np.argmin(miss[:, 19 + HORIZON:] - miss[:, 19:n - HORIZON], axis=0)
    out[19 + HORIZON:] = var[best, np.arange(19 + HORIZON, n)]
    return np.sqrt(out)


def astill(c, r) -> np.ndarray:
    """The volatility-adjusted CUSUM monitor of Astill, Harvey, Leybourne, Taylor & Zu (2023): autoregression on 219 days, then
    its errors over their spot volatility add up until they cross sqrt(t (0.177 + ln(t / 219))). Theirs waits for a rise; the
    same line below zero for falls, the state = the last alarm, and a new start on the latest 219 days after every alarm or
    219 days without one are ours."""
    y, out, state, t = np.log1p(r), np.full(len(r), np.nan), math.nan, T + LAGS - 1
    days = T + np.arange(1, T + 1)
    line = np.sqrt(days * (QUIET + np.log(days / T)))
    while t < len(r) - 1:
        e = residuals(y, t, min(t + T, len(r) - 1) + 1)
        s = np.cumsum(e[T:] / np.maximum(spot(e)[T:], 1e-6))
        over = np.flatnonzero(np.abs(s) > line[:len(s)])
        n = int(over[0]) if len(over) else len(s)
        out[t + 1:t + 1 + n] = state
        t += n
        if len(over):
            t, state = t + 1, float(np.sign(s[n]))
            out[t] = state
    return out


def rise_and_crash(y) -> tuple[np.ndarray, np.ndarray]:
    """([T] how much the last 10 changes look like the start of an explosion, [T] how much a rise of 10 days and the 2 after
    it look like a crash) for the changes `y`; NaN where nothing moved."""
    days, w = np.arange(1.0, K + 1), sliding_window_view(y, K)
    trend = np.column_stack([np.ones(K), days])
    left = w - w @ trend @ np.linalg.pinv(trend)
    level = sliding_window_view(np.r_[0.0, np.cumsum(y)[:-1]], M)
    dx, dy = level - level.mean(axis=1, keepdims=True), w - w.mean(axis=1, keepdims=True)
    after = sliding_window_view(y, N)[M:]
    with np.errstate(divide="ignore", invalid="ignore"):
        start = w @ days / np.sqrt(((days * left) ** 2).sum(axis=1))
        rest = (dy ** 2).sum(axis=1) - (dx * dy).sum(axis=1) ** 2 / (dx ** 2).sum(axis=1)
        crash = (w.sum(axis=1)[:-N] * after.sum(axis=1)) / np.sqrt(rest[:-N] * (after ** 2).sum(axis=1))
    start, crash = np.r_[np.full(K - 1, np.nan), start], np.r_[np.full(M + N - 1, np.nan), crash]
    return np.where(np.isfinite(start), start, np.nan), np.where(np.isfinite(crash), crash, np.nan)


def explosive(r, year) -> np.ndarray:
    """1 from the alarm of an explosive start until the alarm of its crash, then -1 for the 10 days after which they look for a
    new start (Whitehouse, Harvey & Leybourne 2023, 2025, the faster TR statistic); silent otherwise. An alarm is a value beyond
    all of the training days: here the last year without the last 10 days, renewed every 21 days (ours). That a crash alarm
    needs two falling days is ours: a dip that recovers gives the same sign."""
    y = np.log1p(r)
    start, crash = rise_and_crash(y)
    out, state, until = np.full(len(r), np.nan), 0, 0
    for q in range(year + K, len(r), 21):
        a, b = start[q - year:q - K + 1], crash[q - year + N:q - K + 1]
        top, low = np.nanmax(a, initial=-math.inf), np.nanmin(b, initial=math.inf)
        if not (math.isfinite(top) and math.isfinite(low)):
            top, low = math.inf, -math.inf  # a price that never moved: no alarm
        for t in range(q + 1, min(q + 21, len(r) - 1) + 1):
            if state == -1 and t >= until:
                state = 0
            if state == 0 and start[t] > top:
                state = 1
            elif state == 1 and crash[t] < low and y[t] + y[t - 1] < 0:
                state, until = -1, t + K
            out[t] = state or math.nan
    return out


METHODS = {
    "cusum1": Method(cusum(1), "Page 1954; Shin, Ramdas & Rinaldo 2023", whole=True),
    "cusum3": Method(cusum(3), "Page 1954; Shin, Ramdas & Rinaldo 2023", whole=True),
    "volcusum": Method(each(volcusum), "Lyu & Lee 2026", sizes=True, whole=True),
    "astill": Method(astill, "Astill, Harvey, Leybourne, Taylor & Zu 2023"),
    "explosive": Method(each(explosive), "Whitehouse, Harvey & Leybourne 2023, 2025", whole=True),
}
