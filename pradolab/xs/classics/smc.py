"""The rules behind the "Smart Money Concepts" chart indicators, on daily candles (TG-62). Sibling of `popular.py`.

The vocabulary is Michael J. Huddleston's ("Inner Circle Trader", ICT, free lessons since about 2010); indicators such as
LuxAlgo's (TradingView, October 2022) made it popular. The idea of one large operator behind the price is older: the
"Composite Man" of Richard Wyckoff's course (1931), who meant it as a way of thinking, not as a person. These rules read
open, high, low and close and nothing else: they hold no information about WHO trades. Sources describe pictures, so the
exact definitions below are ours, with the indicators' default lengths (swing 50 bars, internal 5, order blocks 5).

- Swing high of length n: a day whose high is the highest of the n days before it and higher than each of the n days
  after it. So it is known n days LATE. Charts draw it back on its own day (they "repaint"); `swing_level` gives it only
  from the day that confirms it. Swing lows are the mirror image, as is everything below.
- `structure`: a close that crosses the last swing high is a bullish break, one that crosses the last swing low a bearish
  one. Long after a bullish break, short after a bearish one. A break with the trend is called BOS (break of structure),
  one against it CHoCH (change of character): the same event, two names, and no difference for the position.
- `order_block`: the last candle against the move before the close that broke the structure (for a bullish break the last
  one that closed below its open), its full high-low range. Said to be where the big buyer has orders left.
- `fair_value_gap`: three candles, the third's low above the first's high: prices only the middle one traded at. No
  minimum size (LuxAlgo's threshold is 0 in one product, automatic in another).
- `liquidity_sweep`: yesterday closed inside, today trades beyond the last swing high but closes back inside: short. Said
  to be big players filling orders with the stops behind the level. A close beyond it would have been a break.

A block or gap is a zone to wait for. Enter at the close of the first later day that trades into it, unless that close is
already through its far edge, which ends the zone. Only the latest zone of a coin counts. A sweep is entered at its own
close; its zone is the wick, the far edge the day's extreme. All three leave when a close goes through the far edge (the
"invalidation" the sources agree on) or turn with an entry on the other side; a new entry on the same side moves the exit
to the new zone. No profit target: the sources only say "the next liquidity".

The one testable claim behind it: Carol Osler, "Currency Orders and Exchange Rate Dynamics" (Journal of Finance 2003) and
"Stop-loss orders and price cascades in currency markets" (2005), with a bank's order book and minute quotes. Orders do
cluster, at ROUND NUMBERS (she did not test swing points): take-profits on the number, stops just beyond it. So price
turns AT such a level more often than elsewhere, but once THROUGH it, it runs on faster, for hours and not for days. The
second half is the opposite of `liquidity_sweep` and in the direction of `structure`, on a far shorter horizon than ours.

Sizing, gaps, holes and the universe are those of `indicators.py`: every coin a small account at 40% volatility, averaged
over the coins whose indicator is defined.
"""
import numpy as np

from ...backtest.indicators import rolling_max, shift
from .indicators import _book, _positions


def _ffill(x):
    return x[np.maximum.accumulate(np.where(np.isnan(x), 0, np.arange(len(x))))]


def swing_level(x, n: int) -> np.ndarray:
    """The last swing high of `x` that is confirmed at each row; for swing lows: -swing_level(-low, n)."""
    top = shift(x, n)
    confirmed = (top == shift(rolling_max(x, n + 1), n)) & (top > rolling_max(x, n))
    return _ffill(np.where(confirmed, top, np.nan))


def level_events(high, low, close, n: int):
    """(broken, swept, defined): days that go beyond the last swing high (+1) or low (-1) and close there, or do not."""
    top, bottom, before = swing_level(high, n), -swing_level(-low, n), shift(close)
    up, down = (before <= top) & (high > top), (before >= bottom) & (low < bottom)
    broken = (up & (close > top)) * 1 - (down & (close < bottom))
    swept = (up & (close <= top)) * 1 - (down & (close >= bottom))  # both sides on one day: 0, no view
    return broken, swept, top + bottom


def _zone_trades(uni, high, low, close, side, near, far) -> np.ndarray:
    """Position of a coin whose zones (side, near edge, far edge) appear at the close of the days with a side; see the
    module doc. `near` None: enter at once."""
    pos, s, stop, zone = np.zeros(len(close)), 0, np.nan, None
    for t, c in enumerate(close):
        if s * (c - stop) < 0:
            s = 0
        if zone:
            d, start, end = zone
            if d * (c - end) < 0:
                zone = None
            elif d * ((low if d > 0 else high)[t] - start) <= 0:
                s, stop, zone = d, end, None
        if side[t] and near is None:
            s, stop = side[t], far[t]
        elif side[t]:
            zone = side[t], near[t], far[t]
        if not uni[t]:
            s, zone = 0, None
        pos[t] = s
    return pos


def last_opposite(open_, high, low, close, side):
    """(side, near, far) of the order block of every break: the last earlier candle that closed against it."""
    near, far = np.full(len(close), np.nan), np.full(len(close), np.nan)
    for t in np.flatnonzero(side):
        k = np.flatnonzero(side[t] * (close[:t] - open_[:t]) < 0)
        if len(k):
            near[t], far[t] = (high[k[-1]], low[k[-1]]) if side[t] > 0 else (low[k[-1]], high[k[-1]])
    return np.where(np.isfinite(near), side, 0), near, far


def gaps(high, low):
    """(side, near, far) of the fair value gap that each day completes."""
    first_high, first_low = shift(high, 2), shift(low, 2)
    side = (low > first_high) * 1 - (high < first_low)
    return side, np.where(side > 0, low, high), np.where(side > 0, first_high, first_low)


def _candles(ctx):
    return tuple(ctx["ohlcv"][f] for f in ("open", "high", "low", "close"))


def structure(p, ctx, n: int):
    def rule(uni, o, h, l, c):
        broken = level_events(h, l, c, n)[0]
        return _ffill(np.where(broken, broken, np.nan))
    return _book(p, ctx, _positions(p, rule, *_candles(ctx)))


def order_block(p, ctx, n: int = 5):
    def rule(uni, o, h, l, c):
        broken, _, defined = level_events(h, l, c, n)
        return np.where(np.isfinite(defined), _zone_trades(uni, h, l, c, *last_opposite(o, h, l, c, broken)), np.nan)
    return _book(p, ctx, _positions(p, rule, *_candles(ctx)))


def fair_value_gap(p, ctx):
    return _book(p, ctx, _positions(p, lambda uni, o, h, l, c: _zone_trades(uni, h, l, c, *gaps(h, l)), *_candles(ctx)))


def liquidity_sweep(p, ctx, n: int = 5):
    def rule(uni, o, h, l, c):
        _, swept, defined = level_events(h, l, c, n)
        return np.where(np.isfinite(defined), _zone_trades(uni, h, l, c, -swept, None, np.where(swept > 0, h, l)), np.nan)
    return _book(p, ctx, _positions(p, rule, *_candles(ctx)))


GRID = [("structure", {"n": 50}, structure),
        ("structure", {"n": 5}, structure),
        ("order_block", {"n": 5}, order_block),
        ("fair_value_gap", {}, fair_value_gap),
        ("liquidity_sweep", {"n": 5}, liquidity_sweep)]
