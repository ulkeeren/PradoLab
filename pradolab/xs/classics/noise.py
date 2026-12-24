"""Perry Kaufman on which market suits which rule, and when to step out of all of them (TG-71).

Sources, all free: the first chapter of "Trading Systems and Methods" (6th edition),
https://media.wiley.com/product_data/excerpt/50/11196053/1119605350-40.pdf, and two pages of the podcast Better System
Trader about interviews with him, not his own text: https://bettersystemtrader.com/046-perry-kaufman/ and
https://bettersystemtrader.com/171-how-to-survive-market-selloffs-perry-kaufman/.

The rule under test is the plain `trend`: long above the 80-day average of closes, short below it. 046 gives 60 to 150
days as an example of a sensible range for a trend average; 80 was fixed inside it before any result was seen.
- `noise`: the chapter measures noise by the efficiency ratio (`indicators.efficiency_ratio`: the net move over the sum
  of the daily moves). Low noise, a high ratio, suits trend rules; high noise suits mean reversion; and noise is not
  volatility: a market can move a lot in a straight line. Every day the coins are ranked by their average ratio over the
  last 365 days and split in the middle. `pick` "trend" holds the trend rule in the less noisy half and nothing else;
  "switch" adds `connors_rsi2` in the noisier half: of the reversion rules in `indicators.py` it is the only one meant
  for a few days, with both entry and exit from its author. (It still wants the dip to be in a 200-day uptrend.)
- `volatility_exit`: 171 leaves a stock at 90% annualised volatility (20 days), whatever the trend says. That is an
  absolute level for stocks, and an ordinary one for an altcoin, so here it is relative: out of a coin while its 20-day
  volatility is in the top 10% of its own last 365 days, back in when it is not. That 10% is ours.
- `losing_exit`: 171 cuts the whole portfolio when it is volatile AND losing, not when it is volatile and winning; the
  only level it gives is 30% annualised (15-25% is normal for a diversified portfolio). Here: half the book while its
  20-day volatility is above 30% and its last 20 daily returns add up to a loss. Each coin is sized to 40%, so when the
  coins move together this book can pass 30% on an ordinary day; then the loss alone decides.

Not in the sources, so ours: the ratio's 10 days (the length KAMA uses; the chapter gives none), the 365 days and the
split into halves (the chapter ranks markets and draws no line), a new split every day, the way back in, the 20 days of
the loss, and the half (171 only says to deleverage or exit). `losing_exit` watches the uncut book, before trading
costs, or the cut would calm the very volatility it reads. Years have 365 days here, his 252.

Sizing, gaps, holes and the universe are those of `indicators.py`. A coin the volatility exit left keeps its share of
the book idle; `noise` "trend" averages over the less noisy half only. A coin without a year of data cannot be ranked,
so `noise` does not trade it; `volatility_exit` trades it without the exit, like the plain rule.
"""
from dataclasses import replace

import numpy as np

from ...backtest.indicators import _window, rolling_std, shift, sma
from ..lab import xs_rank
from .indicators import _book, _positions, connors_rsi2, efficiency_ratio
from .regimes import book_returns

YEAR = 365


def trend(close, n: int = 80) -> np.ndarray:
    return np.sign(close - sma(close, n))


def noise(p, ctx, pick: str):
    er = _positions(p, lambda uni, c: sma(efficiency_ratio(c), YEAR), p.close)
    rank = xs_rank(er, p.universe)  # NaN: out of the universe or no full year
    pos = np.where(rank > 0.5, _positions(p, lambda uni, c: trend(c), p.close), np.nan)
    if pick == "switch":
        noisy = rank <= 0.5  # as the universe of the reversion rule: a coin that joins this half needs a fresh entry
        pos = np.where(noisy, np.sign(connors_rsi2(replace(p, universe=noisy), ctx)), pos)
    return _book(p, ctx, pos)


def volatility_exit(p, ctx, days: int = 20, top: float = 0.10):
    def rule(uni, c):
        vol = rolling_std(c / shift(c) - 1, days)
        level = _window(vol, YEAR, lambda w, axis: np.quantile(w, 1 - top, axis=axis))
        return np.where(vol > level, 0.0, trend(c))
    return _book(p, ctx, _positions(p, rule, p.close))


def losing_exit(p, ctx, days: int = 20, limit: float = 0.30, keep: float = 0.5):
    w, live = _book(p, ctx, _positions(p, lambda uni, c: trend(c), p.close)), ~p.hole
    r = book_returns(p, ctx, w)[live]
    bad = (rolling_std(r, days) * np.sqrt(YEAR) > limit) & (sma(r, days) < 0)
    w[live] *= np.where(bad, keep, 1.0)[:, None]
    return w


GRID = [("noise", {"pick": "trend"}, noise), ("noise", {"pick": "switch"}, noise),
        ("volatility_exit", {}, volatility_exit), ("losing_exit", {}, losing_exit)]
