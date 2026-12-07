"""Microstructure features per bar (López de Prado, AFML ch. 19), from the bars' prices and aggressor-side dollars.

Each is a rolling estimate over the last `w` bars, causal (row t uses bars up to t):
- roll: Roll's (1984) spread, 2 sqrt(-cov(r_t, r_{t-1})) of the bar log returns (0 when the covariance is >= 0).
  Trades bouncing between bid and ask make consecutive price changes negatively correlated.
- cs: Corwin-Schultz (2012) spread from the high-low ranges of two bars (AFML snippet 19.1, one-bar beta), mean over
  w bars: a bar's range holds volatility and the spread, two bars' range twice the volatility but the spread once.
- kyle: Kyle's lambda, the slope of the bar log return on the net aggressor dollars (buy - sell), per $1M: how far
  the price moves for each $1M of net buying.
- amihud: Amihud illiquidity, mean of |r| / dollar volume, per $1M traded.
- vpin: volume-synchronised probability of informed trading, sum |buy - sell| / sum (buy + sell) over w bars: the
  share of the volume that was one-sided. Only on dollar bars is every bar about one volume bucket, so only there
  is it VPIN; on time or tick bars it is the plain one-sided share of the window's volume.
Order flow imbalance itself is imb_1 / imb_20 (features.py: (buy - sell) / (buy + sell) over 1 and 20 bars).
"""
import numpy as np

from ..backtest.indicators import sma

NAMES = ["roll", "cs", "kyle", "amihud", "vpin"]
DOCS = {
    "roll": "Roll spread: 2 sqrt(-cov) of consecutive bar returns (bid-ask bounce), 0 if not negative",
    "cs": "Corwin-Schultz spread from two bars' high-low ranges, mean over the window",
    "kyle": "Kyle's lambda: return per $1M of net aggressor buying (slope over the window)",
    "amihud": "Amihud illiquidity: mean |return| per $1M traded over the window",
    "vpin": "VPIN: sum |buy - sell| / sum volume over the window (one-sided share of the flow)",
}


def _r(bars) -> np.ndarray:
    return np.diff(np.log(bars.close), prepend=np.nan)


def roll(bars, w: int) -> np.ndarray:
    r = _r(bars)
    x, y = r, np.r_[np.nan, r[:-1]]  # r_t and r_{t-1}
    cov = sma(x * y, w) - sma(x, w) * sma(y, w)
    return np.where(np.isfinite(cov), 2 * np.sqrt(np.maximum(-cov, 0.0)), np.nan)


def corwin_schultz(bars, w: int) -> np.ndarray:
    hl2 = np.log(bars.high / bars.low) ** 2
    beta = hl2 + np.r_[np.nan, hl2[:-1]]
    h2 = np.fmax(bars.high, np.r_[np.nan, bars.high[:-1]])
    l2 = np.fmin(bars.low, np.r_[np.nan, bars.low[:-1]])
    gamma = np.log(h2 / l2) ** 2
    gamma[0] = np.nan
    den = 3 - 2 * np.sqrt(2)
    with np.errstate(invalid="ignore"):
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / den - np.sqrt(gamma / den)
    s = np.where(np.isfinite(alpha), np.maximum(2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha)), 0.0), np.nan)
    return sma(s, w)


def kyle(bars, w: int) -> np.ndarray:
    r, f = _r(bars), bars.buy_usd - bars.sell_usd
    var = sma(f * f, w) - sma(f, w) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var > 0, (sma(r * f, w) - sma(r, w) * sma(f, w)) / var * 1e6, np.nan)


def amihud(bars, w: int) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return sma(np.abs(_r(bars)) / (bars.buy_usd + bars.sell_usd), w) * 1e6


def vpin(bars, w: int) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return sma(np.abs(bars.buy_usd - bars.sell_usd), w) / sma(bars.buy_usd + bars.sell_usd, w)


def all_features(bars, w: int) -> np.ndarray:
    """[bars x len(NAMES)] in NAMES order."""
    return np.column_stack([fn(bars, w) for fn in (roll, corwin_schultz, kyle, amihud, vpin)])
