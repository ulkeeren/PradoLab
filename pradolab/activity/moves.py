"""How prices move, from the fifty papers of TG-102: what the lab did not measure before.

- `leverage`: Glosten, Jagannathan & Runkle (1993): does a fall raise tomorrow's volatility more than a rise of the same size?
- `jumps`: Merton (1976) has prices that jump; Barndorff-Nielsen & Shephard (2004) measure it: products of neighbouring returns
  ("bipower variation") hardly feel a single leap, squares do. The difference is the part of the day's variance that came in leaps.
- `spillover`: Diebold & Yilmaz (2012): of the error made in forecasting market i's volatility, which share came from shocks to market j?
- `spreads`: Glosten & Milgrom (1985): what the taker pays over the mid (effective), what the price then moves against the maker (impact)
  and what the maker keeps (realized = effective - impact), in bps.
- `flow_imbalance`: Cont, Kukanov & Stoikov (2014), and Kolm, Turiel & Westray (2023): what was added at the best bid and taken from
  the best ask, minus the other way round. From snapshots twice a second it misses what came and went in between.
"""
import numpy as np


def _hac(X, y, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Least squares and t-values with Newey-West errors."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = X * (y - X @ beta)[:, None]
    s = u.T @ u
    for k in range(1, lag + 1):
        g = u[k:].T @ u[:-k]
        s += (1 - k / (lag + 1)) * (g + g.T)
    inv = np.linalg.inv(X.T @ X)
    return beta, beta / np.sqrt(np.diag(inv @ s @ inv))


def leverage(r, lag: int = 10) -> tuple[float, float]:
    """(slope, t) of tomorrow's |return| on today's return, at the same size of today's move and of the last week's and month's.
    -0.1: a day of -2% is followed by a move 0.4 points larger than a day of +2%."""
    r = np.asarray(r, float)
    a, c = np.abs(r), np.cumsum(np.r_[0, np.abs(r)])
    t = np.arange(21, len(r) - 1)
    X = np.column_stack([np.ones(len(t)), r[t], a[t], (c[t + 1] - c[t - 4]) / 5, (c[t + 1] - c[t - 21]) / 22])
    beta, tv = _hac(X, a[t + 1], lag)
    return float(beta[1]), float(tv[1])


def jumps(r, day) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(days, realized variance, its part without leaps) from the returns `r` inside the days `day`, in time order."""
    r, day = np.asarray(r, float), np.asarray(day)
    days, first, n = np.unique(day, return_index=True, return_counts=True)
    near = np.r_[0.0, np.abs(r[1:] * r[:-1])]
    near[first] = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        return days, np.add.reduceat(r * r, first), np.pi / 2 * n / (n - 1) * np.add.reduceat(near, first)


def spillover(y, lags: int = 1, horizon: int = 10) -> np.ndarray:
    """[N x N] row i: the shares of i's forecast error variance `horizon` steps ahead that come from shocks to each j; rows sum to 1.
    Generalized decomposition: the order of the columns does not matter."""
    y = np.asarray(y, float)
    t, n = y.shape
    X = np.column_stack([np.ones(t - lags)] + [y[lags - k:t - k] for k in range(1, lags + 1)])
    beta, *_ = np.linalg.lstsq(X, y[lags:], rcond=None)
    u = y[lags:] - X @ beta
    s = u.T @ u / (len(u) - X.shape[1])
    phi, move = [beta[1 + k * n:1 + (k + 1) * n].T for k in range(lags)], [np.eye(n)]
    for h in range(1, horizon):
        move.append(sum(phi[k] @ move[h - 1 - k] for k in range(min(lags, h))))
    shock = sum((m @ s) ** 2 for m in move) / np.diag(s)
    share = shock / sum(np.diag(m @ s @ m.T) for m in move)[:, None]
    return share / share.sum(1, keepdims=True)


def spreads(ts, price, qty, sell, book_ts, mid, after_ms: int = 10_000) -> tuple[float, float, float]:
    """(effective half-spread, impact, realized half-spread) in bps, weighted by the value traded."""
    i, j = np.searchsorted(book_ts, ts, "left") - 1, np.searchsorted(book_ts, np.asarray(ts) + after_ms, "right") - 1  # the last book before the trade
    ok = (i >= 0) & (np.asarray(ts) + after_ms <= book_ts[-1])
    side, w = np.where(sell, -1.0, 1.0)[ok], (np.asarray(price) * qty)[ok]
    was, later = mid[i[ok]], mid[j[ok]]
    effective, impact = (1e4 * np.average(side * (v - was) / was, weights=w) for v in (np.asarray(price)[ok], later))
    return float(effective), float(impact), float(effective - impact)


def flow_imbalance(bid, bid_qty, ask, ask_qty) -> np.ndarray:
    """[T] for each snapshot what changed since the one before; positive: buyers pressed."""
    up, down = np.diff(bid) >= 0, np.diff(bid) <= 0
    fell, rose = np.diff(ask) <= 0, np.diff(ask) >= 0
    return np.r_[0.0, up * bid_qty[1:] - down * bid_qty[:-1] - fell * ask_qty[1:] + rose * ask_qty[:-1]]
