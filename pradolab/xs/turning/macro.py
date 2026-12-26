"""Signs from the Treasury curve and from many markets at once (TG-76).

The Fed prints its curve days late, but yields can be read live: a method uses the curve of an earlier day than the close it
answers after. NaN: a market the method is not made for, or too early.
"""
import numpy as np

from ..markets import DAY_MS, zero
from ..turns import WEEK_MS, Method


def periods(m, unit: str) -> np.ndarray:
    """[T] the calendar "M"onth or "Q"uarter of the date that ends at each row."""
    date = (m.day - DAY_MS).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    return date // 3 if unit == "Q" else date


def before(at, now, x) -> np.ndarray:
    """[T] the last of `x`, known at the end of the periods `at`, from a period before `now`; NaN when there is none."""
    k = np.searchsorted(at, now)  # how many ended before
    return np.where(k > 0, np.r_[np.nan, x][k], np.nan)


def month_ends(m, years) -> tuple[np.ndarray, np.ndarray]:
    """(month, yield of `years` on its last day with a curve)."""
    rows = np.flatnonzero(np.isfinite(m.curve[:, 0]))
    month = periods(m, "M")[rows]
    last = np.r_[month[1:] != month[:-1], True]
    return month[last], zero(m.curve[rows[last]], years)


def only(m, kinds, x) -> np.ndarray:
    """[T x M] `x` in the markets of `kinds`, NaN in the others."""
    return np.where(np.isin(m.kind, kinds), x[:, None], np.nan)


def forward(m) -> np.ndarray:
    """Out of stocks while the near-term forward spread, the three-month rate six quarters ahead less that of today, was
    negative on average in one of the last four quarters. Today's rate is the curve's at three months, not the bill's (ours)."""
    rows = np.flatnonzero(np.isfinite(m.curve[:, 0]))
    c, quarter = m.curve[rows], periods(m, "Q")
    spread = 7 * zero(c, 1.75) - 6 * zero(c, 1.5) - zero(c, 0.25)
    at, group = np.unique(quarter[rows], return_inverse=True)
    mean = np.bincount(group, spread) / np.bincount(group)
    out = np.full(len(at), np.nan)
    out[3:] = np.lib.stride_tricks.sliding_window_view(mean, 4).min(axis=1) >= 0
    return only(m, ["stocks"], before(at, quarter, out))


def rate2y(m) -> np.ndarray:
    """Against the change of the two-year yield over twelve months, read at each month's end: a rise is bad for stocks, bonds
    and commodities. The paper compares currencies by the yields of both countries, and we have only one."""
    at, y = month_ends(m, 2)
    out = np.full(len(at), np.nan)
    out[12:] = -np.sign(y[12:] - y[:-12])
    return only(m, ["stocks", "bonds", "gold"], before(at, periods(m, "M"), out))


def highrate(m) -> np.ndarray:
    """Out of stocks for a month when the ten-year yield ended the last one above the 90th percentile of all month ends so
    far. The first percentile takes seven years (the paper: eight). Before August 1971 the Fed's curve is fitted to bonds of up
    to seven years, and the ten-year yield is what it says beyond them."""
    at, y = month_ends(m, 10)
    out = np.array([y[t] <= np.quantile(y[:t + 1], 0.9) if t >= 83 else np.nan for t in range(len(y))])
    return only(m, ["stocks"], before(at, periods(m, "M"), out))


def turbulence(m) -> np.ndarray:
    """Half the position in all markets in the week after a turbulent one: its returns, a number for each kind of market, are
    further from the mean of the 156 weeks before (Mahalanobis distance over the number of kinds) than three weeks in four so
    far. The paper measures against the whole history, which looks ahead; the window, the half and the kinds are ours: all US
    stocks, the 5-year bond, and the mean of the currencies, of gold and of the coins, from two of them on."""
    week = m.day // WEEK_MS
    at = np.unique(week)
    x = []
    for kind in dict.fromkeys(m.kind):
        one = {"stocks": m.name == "US stocks", "bonds": m.name == "5-year bond"}.get(kind, m.kind == kind)
        r = m.r[:, one]
        n = np.isfinite(r).sum(axis=1)
        mean = np.nansum(r, axis=1) / np.maximum(n, 1)
        x.append(np.where(np.bincount(week - at[0], n)[at - at[0]] > 0, np.bincount(week - at[0], mean)[at - at[0]], np.nan))
    x = np.column_stack(x)
    far, out = np.full((2, len(at)), np.nan)
    for t in range(156, len(at)):
        on = np.isfinite(x[t - 156:t + 1]).all(axis=0)
        if on.sum() < 2:
            continue
        past, gap = x[t - 156:t, on], x[t, on] - x[t - 156:t, on].mean(axis=0)
        far[t] = gap @ np.linalg.solve(np.cov(past.T), gap) / on.sum()
        so_far = far[:t][np.isfinite(far[:t])]
        if len(so_far) >= 52:
            out[t] = 0.5 if far[t] > np.quantile(so_far, 0.75) else 1.0
    return np.repeat(before(at, week, out)[:, None], len(m.name), axis=1)


def absorption(m) -> np.ndarray:
    """Half the position in all markets while they move as one more than usual: the share of all variance in the first fifth of
    the principal components (500 days, half-life 250) has a 15-day mean more than one standard deviation above its mean of a
    year. The paper has 51 US industries and goes from stocks to Treasuries; ours are all markets but coins with 752 days
    behind them, and the half. When a market comes or goes, the year before is worked out anew with the new set."""
    rows = np.flatnonzero((m.day // DAY_MS + 2) % 7 < 5)  # weekdays, as in markets._gold
    price = m.price[rows][:, m.kind != "coins"]
    x = np.full(price.shape, np.nan)
    x[1:] = price[1:] / price[:-1] - 1
    known = np.cumsum(np.isfinite(x), axis=0)
    live = np.zeros(x.shape, dtype=bool)
    live[751:] = known[751:] - np.r_[np.zeros((1, x.shape[1])), known[:-752]] == 752
    weight = 0.5 ** (np.arange(500)[::-1] / 250)
    weight /= weight.sum()

    def share(t, on):
        w = x[t - 499:t + 1, on]
        w = (w - weight @ w) * np.sqrt(weight)[:, None]
        cov = w.T @ w
        return np.linalg.eigvalsh(cov)[-max(1, round(on.sum() / 5)):].sum() / np.trace(cov)

    out, past = np.full(len(rows), np.nan), []
    for t in range(751, len(rows)):
        on = live[t]
        if on.sum() < 2:
            past = []
            continue
        if not past or (on != live[t - 1]).any():
            past = [share(s, on) for s in range(t - 251, t)]
        past = past[-251:] + [share(t, on)]
        out[t] = 0.5 if np.mean(past[-15:]) - np.mean(past) > np.std(past) else 1.0
    return np.repeat(before(rows, np.arange(len(m.day)) + 1, out)[:, None], len(m.name), axis=1)


METHODS = {
    "forward": Method(forward, "Engstrom & Sharpe 2018", whole=True),
    "rate2y": Method(rate2y, "Brooks 2017", whole=True),
    "highrate": Method(highrate, "Shen 2002", whole=True),
    "turbulence": Method(turbulence, "Kritzman & Li 2010", sizes=True, whole=True),
    "absorption": Method(absorption, "Kritzman, Li, Page & Rigobon 2011", sizes=True, whole=True),
}
