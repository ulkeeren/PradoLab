"""What to do after something unusual happened to a coin: a jump, a crash, a burst of volume, a young listing, a crowd.

"Unusual" is measured against the coin's own past: z = (today - mean) / sd over the 90 days before today.

- `abnormal_drift`: Caporale & Plastun, "Momentum effects in the cryptocurrency market after one-day abnormal returns"
  (2020; BTC, ETH and LTC 2015-2019, before costs). A daily return more than 2 sd from its mean (their choice for BTC,
  1.5 for the other two) goes on into the first half of the next day in most cases. Hold every such coin for one more
  day in the direction of its move. They leave the length of the averaging window open: 90 days are ours. We hold for
  a whole day and in both directions, although they saw a reversal after BTC's rises and ETH's falls.
- `crash_rebound`: Bremer & Sweeney, "The Reversal of Large Stock-Price Decreases" (1991): stocks that fall by 10% or
  more in a day win part of it back within about two days. Buy such a coin and hold it for two days.
- `volume_premium`: Gervais, Kaniel & Mingelgrin, "The High-Volume Return Premium" (2001). A coin whose dollar volume
  today ranks among the 5 highest of its last 50 days is bought, among the 5 lowest sold, equal dollars on both sides,
  held 20 days; no book on a day when either side is empty. The paper starts one book every 50 days; we start one
  every day and hold the average of the last 20 (Jegadeesh & Titman 1993). shortcut: every book is reset to equal
  weights daily.
- `young_short`: Ritter, "The Long-Run Performance of Initial Public Offerings" (1991): new listings lag seasoned
  stocks for three years. Short the fifth of the coins with the youngest perpetual, long the oldest fifth, reset every
  7 days as `strategies.xsmom` is. The universe asks for two full months of trading, so the first weeks of a listing
  are not here.
- `funding_extreme`: no paper, a rule traders quote. The crowd is long when yesterday's funding is above both z = 2
  and the exchange's default (0.03% a day), short when it is below z = -2 and negative (the shorts pay). A crowd
  counts for 7 days. `side=-1` bets against it and is paid for that, `side=1` goes with it and pays.
- `funding_guard`: the same crowd as a veto: `strategies.tsmom` over 30 days, without the longs in a crowd of longs
  and without the shorts in a crowd of shorts, where a squeeze would start.

Events come in clusters (a market crash hits most coins at once), so an event book gives every coin a slot of 10% of
the equity, or an equal share of it when more than ten are held: gross 1 at most, cash when nothing happens. No market
hedge.
"""
import numpy as np

from .. import lab
from ..strategies import tsmom
from .calendar import lag
from .factors import _fifths, _mean

SLOT = 0.10
DEFAULT_FUNDING = 3e-4  # a day: 0.01% every 8 hours


def zscore(x, days: int = 90) -> np.ndarray:
    """(x - mean) / sd, both over the `days` rows BEFORE each row (80% of them finite). Sd 0: +-inf."""
    past = lag(x, 1)
    mean = _mean(past, days)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (x - mean) / np.sqrt(np.maximum(_mean(past * past, days) - mean ** 2, 0))


def recent(side, hold: int) -> np.ndarray:
    """The latest non-zero side of the last `hold` rows, today included, else 0."""
    out = np.array(side, dtype=float)
    for k in range(1, hold):
        out = np.where(out == 0, np.nan_to_num(lag(side, k)), out)
    return out


def _slots(p, side) -> np.ndarray:
    side = np.where(p.universe, side, 0.0)
    return side * np.minimum(SLOT, 1 / np.maximum(np.abs(side).sum(axis=1, keepdims=True), 1))


def abnormal_drift(p, ctx, k: float = 2.0, hold: int = 1):
    z = zscore(ctx["r"])
    return _slots(p, recent(np.sign(np.nan_to_num(z)) * (np.abs(z) > k), hold))


def crash_rebound(p, ctx, fall: float = 0.10, hold: int = 2):
    return _slots(p, recent(ctx["r"] <= -fall, hold))


def volume_premium(p, ctx, window: int = 50, tail: int = 5, hold: int = 20):
    v = ctx["ohlcv"]["volume"]
    ok, rank = p.universe & np.isfinite(v), 1
    for k in range(1, window):
        past = lag(v, k)
        ok, rank = ok & np.isfinite(past), rank + (past < v)
    high, low = ok & (rank > window - tail), ok & (rank <= tail)
    n_high, n_low = (np.maximum(x.sum(axis=1, keepdims=True), 1) for x in (high, low))
    both = high.any(axis=1, keepdims=True) & low.any(axis=1, keepdims=True)
    book = np.where(both, 0.5 * high / n_high - 0.5 * low / n_low, 0.0)
    return np.where(p.universe, sum(np.nan_to_num(lag(book, k)) for k in range(hold)) / hold, 0.0)


def young_short(p, ctx, hold: int = 7):
    listed = np.isfinite(p.close)
    age = np.where(listed, np.cumsum(np.maximum.accumulate(listed, axis=0), axis=0), np.nan)
    return lab.every(_fifths(age, p), hold)


def crowd(p, k: float = 2.0, hold: int = 7) -> np.ndarray:
    """+1 where the longs are crowded, -1 where the shorts are, else 0. Row t has seen the funding up to fill[t]."""
    paid = lag(np.where(np.isfinite(p.close), p.funding, np.nan), 1)
    z = zscore(paid)
    return recent(1.0 * ((z > k) & (np.round(paid, 8) > DEFAULT_FUNDING)) - ((z < -k) & (paid < 0)), hold)


def funding_extreme(p, ctx, side: int):
    return _slots(p, side * crowd(p))


def funding_guard(p, ctx, lookback: int = 30):
    w = tsmom(p, ctx, lookback)
    return np.where(np.sign(w) == crowd(p), 0.0, w)


GRID = [("abnormal_drift", {"k": 2.0, "hold": 1}, abnormal_drift),
        ("crash_rebound", {"fall": 0.10, "hold": 2}, crash_rebound),
        ("volume_premium", {"window": 50, "tail": 5, "hold": 20}, volume_premium),
        ("young_short", {"hold": 7}, young_short),
        ("funding_extreme", {"side": -1}, funding_extreme),
        ("funding_extreme", {"side": 1}, funding_extreme),
        ("funding_guard", {"lookback": 30}, funding_guard)]
