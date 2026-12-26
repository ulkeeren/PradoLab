"""Trend rules of papers that say how to be quicker at a turn than the last twelve months alone, on closing prices (TG-76).

The monthly rules read their signal at a market's last close of a calendar month and hold it for the next. That a month is
over is decided by the calendar, never by the next row: it is over at a close after which no weekday (for coins: no day) is
left in it, or, when the market is closed on its last weekday, at the first close of the next month (ours).
"""
import itertools
import math

import numpy as np

from ..panel import DAY_MS
from ..turns import Method, closes_of, volatility


def _months(m, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(open rows, rows of the month-end closes, how many of those are known at each open row) of market i."""
    rows = closes_of(m, i)[0]
    date = m.day[rows] // DAY_MS - 1  # day[t] ends the date; date 0 is Thursday 1 January 1970
    ahead = date + 1
    if m.kind[i] != "coins":
        ahead += np.array([0, 0, 0, 0, 0, 2, 1])[(ahead + 3) % 7]
    month = lambda d: d.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)  # noqa: E731
    over = np.r_[False, np.diff(month(ahead)) > 0]
    at = np.flatnonzero(over)
    return rows, rows[np.where(month(date[at]) < month(ahead[at]), at, at - 1)], np.cumsum(over)


def _monthly(m, i: int, signal) -> np.ndarray:
    """[T] `signal(end)` -> [K], one answer for each month end `end` (rows), held on market i's open days until the next."""
    rows, end, known = _months(m, i)
    out = np.full(len(m.day), np.nan)
    if len(end):
        out[rows] = np.r_[np.nan, signal(end)][known]
    return out


def _past(price, end, n: int) -> np.ndarray:
    """[K] return over the `n` months before each month end; NaN for the first n."""
    out = np.full(len(end), np.nan)
    out[n:] = price[end[n:]] / price[end[:-n]] - 1
    return out


def _each(m, signal, kinds=None) -> np.ndarray:
    """[T x M] `_monthly` of `signal(i, end)` on every market, or only on those of `kinds`."""
    return np.column_stack([_monthly(m, i, lambda end: signal(i, end)) if kinds is None or m.kind[i] in kinds
                            else np.full(len(m.day), np.nan) for i in range(len(m.name))])


def _mixing(slow, fast, r) -> np.ndarray:
    """[K x 2] weight of the fast rule after a correction and after a rebound, estimated on the months before (Appendix C):
    first when each of the four states was followed by 12 known months, then again every 30 months."""
    out, last = np.full((len(r), 2), np.nan), None
    for k in range(len(r)):
        if last is None or k - last == 30:
            s, f, x = slow[12:k], fast[12:k], r[13:k + 1]  # the state at a month end, and the month after it
            bull, bear, down, up = (x[(s == a) & (f == b)] for a, b in ((1, 1), (-1, -1), (1, -1), (-1, 1)))
            if min(len(bull), len(bear), len(down), len(up)) >= 12:
                same = np.r_[bull, bear]
                scale = (bull.sum() - bear.sum()) / len(same) / np.mean(same ** 2)
                tilt = [-down.mean() / np.mean(down ** 2) / scale, up.mean() / np.mean(up ** 2) / scale]
                out[k], last = np.clip(0.5 * (1 + np.array(tilt)), 0, 1), k
        if last is not None:
            out[k] = out[last]
    return out


def _side(x) -> np.ndarray:
    return np.where(np.isfinite(x), np.where(x >= 0, 1.0, -1.0), np.nan)


def _average(price, end, n: int) -> np.ndarray:
    """The side of the plain average of the last n monthly returns, which is how the paper measures a trend."""
    total = np.r_[0.0, np.cumsum(_past(price, end, 1)[1:])]
    return _side(np.r_[np.full(min(n, len(end)), np.nan), total[n:] - total[:-n]])


def fastslow(m, months: int = 2) -> np.ndarray:
    """Goulding, Harvey & Mazzoleni (2023), "Breaking Bad Trends": the signs of 12 and of 2 months. Where they agree, that
    side; where not, a blend that each market's own past chose for corrections and for rebounds."""
    def signal(i, end):
        slow, fast = _average(m.price[:, i], end, 12), _average(m.price[:, i], end, months)
        a = _mixing(slow, fast, _past(m.price[:, i], end, 1))
        a = np.where(slow > 0, a[:, 0], a[:, 1])  # only matters where the signs differ
        return (1 - a) * slow + a * fast
    return _each(m, signal)


def half(m, months: int = 2) -> np.ndarray:
    """The control of `fastslow`: always half and half, so no position where the two signs differ."""
    return _each(m, lambda i, end: (_average(m.price[:, i], end, 12) + _average(m.price[:, i], end, months)) / 2)


LAGS = (1, 2, 4, 6, 8, 10, 12)
MODELS = np.array([(1,) + x for x in itertools.product((0, 1), repeat=len(LAGS)) if any(x)], dtype=float)  # [127 x 8]


def _odds(price, end) -> np.ndarray:
    """[K] chance of a gain in the month after each month end, by the logistic model with the highest weight."""
    logs, out = np.log(price[end]), np.full(len(end), np.nan)
    past = np.column_stack([np.r_[np.full(min(n, len(end)), np.nan), logs[n:] - logs[:-n]] for n in LAGS])
    past = past[12:] / np.sqrt(np.cumsum(past[12:] ** 2, axis=0) / np.arange(1, len(past[12:]) + 1)[:, None])
    beta, cov = np.zeros(MODELS.shape), np.tile(np.eye(8), (len(MODELS), 1, 1))
    weight, power = np.full(len(MODELS), 1 / len(MODELS)), 1.0
    old, new = np.array([0.98, 0.99, 1.0]), (0.99, 1.0)
    for k in range(len(past)):
        x = MODELS * np.r_[1.0, past[k]]
        line = np.einsum("ij,ij->i", x, beta)
        if k >= 36:
            out[12 + k] = 1 / (1 + math.exp(-line[np.argmax(weight ** power)]))
        if k + 1 == len(past):
            break
        won = float(logs[13 + k] >= logs[12 + k])  # the month after, seen at the next month end
        p = 1 / (1 + np.exp(-line))
        cx = np.einsum("ijk,ik->ij", cov, x)
        q = np.einsum("ij,ij->i", x, cx)[:, None] / old  # [127 x 3] x' R x with R = cov / old; H is R^-1 plus rank one
        grow = 1 + (p * (1 - p))[:, None] * q
        step = (won - p)[:, None] / grow
        after = 1 / (1 + np.exp(-(line[:, None] + step * q)))
        like = np.where(won, after, 1 - after) * np.exp(-0.5 * step ** 2 * q) / np.sqrt(grow)
        best = np.argmax(like, axis=1)
        pick, d = np.arange(len(MODELS)), old[best]
        like, grow, step = like[pick, best], grow[pick, best], step[pick, best]
        beta = beta + (step / d)[:, None] * cx
        cov = cov / d[:, None, None] - (p * (1 - p) / grow / d ** 2)[:, None, None] * cx[:, :, None] * cx[:, None, :]
        tries = [weight ** a / np.sum(weight ** a) for a in new]
        won_by = int(np.argmax([np.sum(w * like) for w in tries]))
        weight, power = tries[won_by] * like / np.sum(tries[won_by] * like), new[won_by]
    return out


def dma(m) -> np.ndarray:
    """Levy & Lopes (2021), "Trend-Following Strategies via Dynamic Momentum Learning", their dynamic model selection: each
    month 127 logistic regressions of "a gain next month" on the returns of the last 1 to 12 months, with coefficients and
    model weights that forget; the side the leading one prefers. Ours: coefficients start at 0 with covariance 1, predictors
    are divided by their root mean square so far, the first 36 forecasts are not used."""
    def signal(i, end):
        return _side(_odds(m.price[:, i], end) - 0.5)
    return _each(m, signal)


def month1(m) -> np.ndarray:
    """Sihvonen (2024), "Yield Curve Momentum": hold a Treasury after a month with a gain over bills, else hold bills."""
    def signal(i, end):
        x = _past(m.price[:, i], end, 1)
        return np.where(np.isfinite(x), (x > 0).astype(float), np.nan)
    return _each(m, signal, ("bonds",))


def crossbond(m) -> np.ndarray:
    """Pitkäjärvi, Suominen & Vaittinen (2020), "Cross-Asset Signals and Time Series Momentum", 12-month excess returns.
    Stocks: long if they and bonds rose, short if both fell. Bonds: long if they rose and stocks fell, short if they fell and
    stocks rose. Else nothing. The rule is from a secondary source. Ours: the industries and the other bonds use their own
    return next to that of the 5-year bond and of all US stocks."""
    names = m.name.tolist()
    stocks, bond = m.price[:, names.index("US stocks")], m.price[:, names.index("5-year bond")]

    def signal(i, end):
        own = _side(_past(m.price[:, i], end, 12))
        return (own + _side(_past(bond, end, 12)) if m.kind[i] == "stocks" else own - _side(_past(stocks, end, 12))) / 2
    return _each(m, signal, ("stocks", "bonds"))


def network(m) -> np.ndarray:
    """Ours, after "network momentum" (Pu, Roberts, Dong & Zohren 2023), without its learned graph: the sign of the mean
    trend (return of 252 open days over its volatility) of the OTHER markets of the kind, as of the day before."""
    trend = np.full(m.r.shape, np.nan)
    for i in range(len(m.name)):
        rows, c = closes_of(m, i)
        x = np.full(len(rows), np.nan)
        x[252:] = np.log(c[1:][252:] / c[1:][:-252]) / (volatility(m.r[rows, i])[252:] * math.sqrt(252))
        last = np.searchsorted(rows, np.arange(len(m.day)), "right") - 1  # its newest close at each row
        trend[:, i] = np.r_[np.nan, x][last + 1]
    trend, out = np.vstack([np.full(len(m.name), np.nan), trend[:-1]]), np.full(m.r.shape, np.nan)
    for i in range(len(m.name)):
        others = trend[:, (m.kind == m.kind[i]) & (np.arange(len(m.name)) != i)]
        n = np.isfinite(others).sum(axis=1)
        out[:, i] = np.where(n > 0, np.sign(np.nansum(others, axis=1)), np.nan)
    return out


METHODS = {
    "fastslow": Method(fastslow, "Goulding, Harvey & Mazzoleni 2023", whole=True),
    "half": Method(half, "the control of fastslow", whole=True),
    "dma": Method(dma, "Levy & Lopes 2021", whole=True),
    "month1": Method(month1, "Sihvonen 2024", whole=True),
    "crossbond": Method(crossbond, "Pitkäjärvi, Suominen & Vaittinen 2020", whole=True),
    "network": Method(network, "ours, after Pu et al. 2023", whole=True),
}
