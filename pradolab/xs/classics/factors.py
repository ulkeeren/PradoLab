"""Factor and style investing across the coins: buy the ones with more of a trait, short the ones with less.

- `carry`: Koijen, Moskowitz, Pedersen & Vrugt, "Carry" (2018); Ilmanen, "Expected Returns" (2011). Carry is what a
  position earns if its price stays put. On a perpetual future that is the funding: the longs pay the shorts (or the
  reverse) a few times a day, so a coin's carry is minus its funding rate. Long the coins that charge least or pay you
  to hold them, short the ones that charge most, weighted by rank. `days=1` is the paper's "current carry", `days=365`
  its carry1-12 (average of a year) and `days=30` the average over one holding period. Coins on the exchange's
  default rate are ties and share the same rank. Only funding settled before the decision counts.
- `bab`: Frazzini & Pedersen, "Betting Against Beta" (2014); Pedersen, "Efficiently Inefficient" (2015). Long the
  coins with a beta below the median, short those above, weighted by the distance of the rank from the middle, then
  each side is scaled to the same beta: the book has more dollars long than short and no beta. Beta = correlation x
  sd(coin) / sd(BTC), pulled 40% of the way to 1; the correlation uses overlapping 3-day log returns. Deviations: BTC
  stands in for the market portfolio, and the correlation looks back 1 year instead of 5 (most coins are younger).
- `ivol`: Ang, Hodrick, Xing & Zhang, "The Cross-Section of Volatility and Expected Returns" (2006). The sd over the
  last month of the daily returns that the market does not explain. Long the calmest fifth, short the wildest.
  Deviations: BTC is the only factor (the paper has market, size and value), and equal weights (it weights by market
  value, which we do not have). BTC itself has no such volatility and is left out.
- `max`: Bali, Cakici & Whitelaw, "Maxing Out" (2011). Lottery tickets are overpriced: short the fifth of the coins
  with the highest single daily return of the last month, long the fifth with the lowest. The paper uses tenths; a
  tenth of our universe would be 4-5 coins.
- `illiquidity`: Amihud, "Illiquidity and stock returns" (2002). ILLIQ = the mean over a year of |daily return| /
  dollars traded: how far a dollar moves the price. Long the most illiquid fifth, short the most liquid. The paper
  runs regressions, the fifths are ours. Size by traded value is nearly the same ranking
  (rank correlation -0.89 in our universe), so it is not a rule here.
- `value`, `momentum`, `value_momentum`: De Bondt & Thaler, "Does the Stock Market Overreact?" (1985); Asness,
  Moskowitz & Pedersen, "Value and Momentum Everywhere" (2013). Coins have no book value, so cheap means fallen a
  long way, as the 2013 paper does for commodities: the log of an old average price over today's. The paper takes the
  price of 4.5-5.5 years ago, De Bondt & Thaler 3-year returns; at most 13 of our 50 coins are ever that old at once
  (24 for 3 years), so the old price is the average of 1 to 3 years ago, over at least half a year of data.
  Momentum is the return from 12 months ago to 1 month ago. The third rule holds half of each, once both exist.

Common to all: the book changes on the first day of a month (the first with data) and drifts in between, the papers'
usual rhythm (De Bondt & Thaler hold for 3 years). Dollars are balanced, betas only in `bab`. Months are 30 days and
years 365, since crypto trades every day (a stock year is about 250). A signal needs 80% of its window (Amihud asks
for 200 days of a year's 250) and the book at least MIN_NAMES coins with a signal, or it stays flat. The papers hold
$1 long and $1 short; we hold half of each per $1 of equity, the gross 1 of the lab's other long-short books: the
Sharpe is the same and every drawdown about half. That is the gross on the day of the trade: a short grows as it
loses and nothing cuts it before the next month, so one coin that goes up many times over can ruin the account.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .. import lab
from ..strategies import _logc, _past

MIN_NAMES = 10


def _mean(x, days: int, need: int | None = None) -> np.ndarray:
    """Mean of the finite cells in the last `days` rows, NaN with fewer than `need` of them (80% by default)."""
    ok = np.isfinite(x)
    total, n = (np.cumsum(np.vstack([np.zeros((1, x.shape[1])), a]), axis=0) for a in (np.where(ok, x, 0.0), ok))
    first = np.maximum(np.arange(1, len(x) + 1) - days, 0)
    n = n[1:] - n[first]
    return np.where(n >= (0.8 * days if need is None else need), (total[1:] - total[first]) / np.maximum(n, 1), np.nan)


def _sd_corr(x, m, days: int):
    """sd of each column, sd of the market on the same rows, and their correlation over the last `days` rows."""
    m = np.where(np.isfinite(x), m[:, None], np.nan)
    x = np.where(np.isfinite(m), x, np.nan)
    mx, mm = _mean(x, days), _mean(m, days)
    with np.errstate(divide="ignore", invalid="ignore"):
        sx, sm = np.sqrt(_mean(x * x, days) - mx ** 2), np.sqrt(_mean(m * m, days) - mm ** 2)
        return sx, sm, (_mean(x * m, days) - mx * mm) / (sx * sm)


def _signal(x, p) -> np.ndarray:
    """`x` inside the universe, NaN elsewhere and on rows with fewer than MIN_NAMES signals."""
    ok = p.universe & np.isfinite(x)
    return np.where(ok & (ok.sum(axis=1, keepdims=True) >= MIN_NAMES), x, np.nan)


def _rank_book(x, p) -> np.ndarray:
    """Weights in proportion to (rank - mean rank), scaled to gross 1; ties share the average of their ranks."""
    x, w = _signal(x, p), np.zeros(p.universe.shape)
    for t in np.flatnonzero(np.isfinite(x).any(axis=1)):
        idx = np.flatnonzero(np.isfinite(x[t]))
        _, inv, n = np.unique(x[t, idx], return_inverse=True, return_counts=True)
        if len(n) > 1:
            r = (np.cumsum(n) - (n - 1) / 2)[inv]
            r -= r.mean()
            w[t, idx] = r / np.abs(r).sum()
    return w


def _fifths(x, p) -> np.ndarray:
    return lab.long_short(_signal(x, p), p.universe)


def _monthly(p, w) -> np.ndarray:
    """Keep the first row of each calendar month that is not a data hole; NaN (hold) on the others."""
    live = np.flatnonzero(~p.hole)
    month = p.day[live].astype("datetime64[ms]").astype("datetime64[M]")
    first = live[np.unique(month, return_index=True)[1]]
    out = np.full(w.shape, np.nan)
    out[first] = w[first]
    return out


def carry(p, ctx, days: int):
    paid = np.full(p.funding.shape, np.nan)  # row t: the funding of the holding day that ended at t, NaN before listing
    paid[1:] = np.where(np.isfinite(p.close[:-1]), p.funding[:-1], np.nan)
    return _monthly(p, _rank_book(-np.round(_mean(paid, days), 10), p))  # rounded: equal rates must tie


def betas(ctx, days: int = 365, shrink: float = 0.6) -> np.ndarray:
    r, m = np.log1p(ctx["r"]), np.log1p(ctx["market"])
    r3, m3 = np.full(r.shape, np.nan), np.full(m.shape, np.nan)
    r3[2:], m3[2:] = r[2:] + r[1:-1] + r[:-2], m[2:] + m[1:-1] + m[:-2]
    sd, sd_m, _ = _sd_corr(r, m, days)
    return shrink * _sd_corr(r3, m3, days)[2] * sd / sd_m + (1 - shrink)


def bab(p, ctx, days: int):
    beta = betas(ctx, days)
    w = _rank_book(-beta, p)
    for side in (w > 0, w < 0):  # each side holds $0.5; divided by its average beta it holds a beta of 0.5
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(side, w / (2 * np.where(side, np.abs(w) * beta, 0.0).sum(axis=1, keepdims=True)), w)
    return _monthly(p, w)


def ivol(p, ctx, days: int):
    sd, _, corr = _sd_corr(ctx["r"], ctx["market"], days)
    left = np.sqrt(np.where(corr ** 2 < 1 - 1e-9, 1 - corr ** 2, np.nan))  # BTC against itself: no signal
    return _monthly(p, _fifths(-sd * left, p))


def max_lottery(p, ctx, days: int):
    r = ctx["r"]
    top = np.full(r.shape, np.nan)
    if len(r) >= days:
        top[days - 1:] = sliding_window_view(np.where(np.isfinite(r), r, -np.inf), days, axis=0).max(axis=-1)
    return _monthly(p, _fifths(np.where(np.isfinite(_mean(r, days)), -top, np.nan), p))


def illiquidity(p, ctx, days: int):
    return _monthly(p, _fifths(_mean(np.abs(ctx["r"]) / ctx["ohlcv"]["volume"], days), p))


def _value(p, near: int, far: int) -> np.ndarray:
    old = np.full(p.close.shape, np.nan)
    if len(old) > near:
        old[near:] = _mean(p.close, far - near + 1, need=183)[:-near]
    return _rank_book(np.log(old) - _logc(p), p)


def value(p, ctx, near: int, far: int):
    return _monthly(p, _value(p, near, far))


def momentum(p, ctx, lookback: int, skip: int):
    return _monthly(p, _rank_book(_past(_logc(p), lookback, skip), p))


def value_momentum(p, ctx, near: int, far: int, lookback: int, skip: int):
    v, m = _value(p, near, far), _rank_book(_past(_logc(p), lookback, skip), p)
    both = v.any(axis=1, keepdims=True) & m.any(axis=1, keepdims=True)
    return _monthly(p, np.where(both, (v + m) / 2, 0.0))


VALUE, MOM = {"near": 365, "far": 1095}, {"lookback": 365, "skip": 30}
GRID = [("carry", {"days": d}, carry) for d in (1, 30, 365)] + \
       [("bab", {"days": 365}, bab), ("ivol", {"days": 30}, ivol), ("max", {"days": 30}, max_lottery),
        ("illiquidity", {"days": 365}, illiquidity), ("value", VALUE, value), ("momentum", MOM, momentum),
        ("value_momentum", {**VALUE, **MOM}, value_momentum)]
