"""Filters borrowed from signal processing, and price patterns, on daily candles (TG-66). Sibling of `popular.py`.

Filters. Each one splits the price into a trend and noise; the side is the direction of the trend's last step. On a
chart they look perfect because the middle of the line knows both sides; here every day is computed from the past
alone, so only the end of the line counts, where a filter is worst.
- `ehlers_trendline`: John Ehlers, "Cybernetic Analysis for Stocks and Futures" (2004), the instantaneous trendline. A
  two-pole filter of (high + low) / 2 with alpha 0.07 that has no lag on a straight line. Long while its trigger 2 x
  line - line 2 days ago is above the line, i.e. while the line rose over 2 days; short below. His stop-and-reverse
  after a 1.5% loss is left out.
- `dfa_switch`: detrended fluctuation analysis (Peng et al. 1994) measures the Hurst exponent. Cut the running sum of
  256 daily returns into boxes of 8, 16, 32 and 64 days, take a straight line out of each box and see how fast the
  rest grows with the box: like box ** 0.5 for a random walk, faster if moves persist. Follow the 30-day move above
  0.5, bet against it below. `regimes.vr_switch` asks the same of the moves of 8 days; this one of the scales up to
  64.
- `ssa`: singular spectrum analysis (Golyandina, Nekrutkin & Zhigljavsky 2001). The last 60 log closes less their
  mean, as a matrix of overlapping 30-day pieces; keep the 2 strongest components (a straight line needs 2) and turn
  them back into a series.
- `hp_trend`: Hodrick & Prescott (1997), refitted every day on the last 256 days, only the end used ("one-sided"). A
  cycle of `period` days keeps half its size in the middle of the sample: smoothness (period / 2 pi) ** 4, our
  derivation, with their 1600 for quarters as a check (40 quarters). 60 days here, about as slow as `ssa`.
- `analogs`: nearest neighbours, as Fernandez-Rodriguez, Sosvilla-Rivero & Andrada-Felix (2003) did for currencies.
  Every 5th day compare each coin's last 20 log closes, scaled to the same mean and size, with all 20-day paths of all
  coins so far whose next 5 days are over. The mean outcome of the 100 most similar ones (the move less the universe's
  mean, per unit of volatility) ranks the coins: long the top fifth, short the bottom fifth. The numbers 5, 100 and
  the pooling are ours, as is the wait for 1,000 paths.

Patterns. A signal opens a position that lasts a fixed number of days or until the next signal.
- `candles`: two reversals of Steve Nison, "Japanese Candlestick Charting Techniques" (1991), traded as one rule.
  Engulfing: in a downtrend a day that opens below yesterday's (black) body and closes above it: long; mirrored in an
  uptrend. A market that never closes opens where it closed, give or take a tick, so only the close is asked for.
  Hammer: in a downtrend, lower shadow at least twice the body and hardly any upper one (at most 10% of the day's
  range, ours): long; upside down in an uptrend (the shooting star): short. Trend and holding time as in Marshall,
  Young & Rose (2006, 2007): yesterday's close against its 10-day exponential average, 10 days. They found no profit
  in these patterns on US stocks.
- `narrow_range`: Toby Crabel, "Day Trading with Short Term Price Patterns and Opening Range Breakout" (1990): a quiet
  day comes before a wide one. `nr7`: the narrowest range of 7 days; `inside`: a range inside yesterday's. If the NEXT
  day closes outside that range go with it, else forget it. Out at a close beyond the other end or after 5 days (ours;
  Crabel trades intraday from the open).
- `heikin_ashi`: Dan Valcu, "Using the Heikin-Ashi Technique" (Stocks & Commodities, February 2004). Candles averaged
  with the candle before: close = (open + high + low + close) / 4, open = the middle of the last averaged body. Long
  while white, short while black. He reads the shadows as well and gives no mechanical rule.
- `keltner`: Chester Keltner, "How To Make Money in Commodities" (1960), his ten-day moving average rule. Band = the
  10-day average of (high + low + close) / 3 +- the 10-day average range. Long from a close above it until one below
  it, short from there. He used stop orders at the lines; we use the close.

Not here: Donchian channels with an ATR stop are `trend.turtle`; Ehlers' super smoother, wavelets and the l1 filter
answer the same question as the filters above and would only add trials. All but `analogs` are sized like
`indicators.py`: every coin a small account at 40% volatility, averaged over the coins with a view. Gaps, holes and
the universe as there.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ...backtest.indicators import ema, rolling_min, shift, sma
from .. import lab
from ..strategies import ewma_vol
from .indicators import _book, _hold, _positions
from .popular import _candles


# --- filters

def trendline(price, alpha: float = 0.07) -> np.ndarray:
    a, x = alpha, np.asarray(price, dtype=float)
    out = (x + 2 * shift(x) + shift(x, 2)) / 4  # his start: a plain average for 6 days
    push = (a - a * a / 4) * x + a * a / 2 * shift(x) - (a - 0.75 * a * a) * shift(x, 2)
    for i in range(6, len(x)):
        out[i] = push[i] + 2 * (1 - a) * out[i - 1] - (1 - a) ** 2 * out[i - 2]
    return out


def ehlers_trendline(p, ctx, alpha: float = 0.07):
    def rule(uni, h, l):
        line = trendline((h + l) / 2, alpha)
        return np.sign(line - shift(line, 2))
    return _book(p, ctx, _positions(p, rule, *_candles(ctx)[:2]))


def _windowed(n: int, fn):
    """A rule for `_positions`: fn(the last n log closes [days x n]) on the days in the universe."""
    def rule(uni, c):
        out, rows = np.full(len(c), np.nan), np.flatnonzero(uni[n - 1:])
        if len(rows):
            out[rows + n - 1] = fn(sliding_window_view(np.log(c), n)[rows])
        return out
    return rule


def dfa(r, boxes=(8, 16, 32, 64)) -> np.ndarray:
    """The fluctuation exponent of each row of returns; the length of a row must be a multiple of every box."""
    path = np.cumsum(r - r.mean(axis=1, keepdims=True), axis=1)
    logs = []
    for s in boxes:
        cut = path.reshape(len(r), -1, s)
        line = np.linalg.qr(np.column_stack([np.ones(s), np.arange(s)]))[0]
        rest = (cut ** 2).sum(axis=(1, 2)) - ((cut @ line) ** 2).sum(axis=(1, 2))
        logs.append(np.log(np.maximum(rest, 1e-300)) / 2)
    x = np.log(boxes) - np.log(boxes).mean()
    return x @ np.array(logs) / (x @ x)


def dfa_switch(p, ctx, window: int = 256, lookback: int = 30):
    def side(x):
        return np.sign(x[:, -1] - x[:, -1 - lookback]) * np.sign(dfa(np.diff(x)) - 0.5)
    return _book(p, ctx, _positions(p, _windowed(window + 1, side), p.close))


def ssa_step(x, components: int = 2) -> np.ndarray:
    """The last daily change of the leading components' series, for each row of x."""
    x = x - x.mean(axis=1, keepdims=True)
    pieces = sliding_window_view(x, x.shape[1] // 2, axis=1).swapaxes(1, 2)  # [rows x day in the piece x piece]
    lead = np.linalg.eigh(pieces @ pieces.swapaxes(1, 2))[1][:, :, -components:]
    a, b = (lead @ (lead.swapaxes(1, 2) @ pieces[:, :, k, None]) for k in (-2, -1))  # the last two pieces, rebuilt
    return b[:, -1, 0] - (b[:, -2, 0] + a[:, -1, 0]) / 2  # both hold yesterday, only the last one holds today


def ssa(p, ctx, window: int = 60, components: int = 2):
    return _book(p, ctx, _positions(p, _windowed(window, lambda x: np.sign(ssa_step(x, components))), p.close))


def hp_step(n: int, period: float) -> np.ndarray:
    """Weights on the last n values that give the last daily change of their Hodrick-Prescott trend."""
    bend = np.diff(np.eye(n), n=2, axis=0)
    smooth = np.linalg.inv(np.eye(n) + (period / (2 * np.pi)) ** 4 * bend.T @ bend)
    return smooth[-1] - smooth[-2]


def hp_trend(p, ctx, period: float = 60, window: int = 256):
    step = hp_step(window, period)
    return _book(p, ctx, _positions(p, _windowed(window, lambda x: np.sign(x @ step)), p.close))


def analog_scores(close, uni, vol, path: int = 20, ahead: int = 5, k: int = 100, wait: int = 1000):
    """(rows, [rows x N] mean outcome of the k most similar past paths), every `ahead` rows."""
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log(close)
    rows = np.arange(path - 1, len(x), ahead)
    shape = sliding_window_view(x, path, axis=0)[rows - path + 1]
    shape = shape - shape.mean(axis=2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        shape /= np.sqrt((shape ** 2).sum(axis=2, keepdims=True))
        then = np.full(shape.shape[:2], np.nan)
        then[:-1] = (x[rows[1:]] - x[rows[:-1]]) / vol[rows[:-1]]  # over on the next of `rows`
    ok = uni[rows] & np.isfinite(shape).all(axis=2)
    known = ok & np.isfinite(then)
    then -= np.where(known, then, 0).sum(axis=1, keepdims=True) / np.maximum(known.sum(axis=1, keepdims=True), 1)
    past, outcome, count = shape[known], then[known], known.sum(axis=1).cumsum()
    score = np.full(ok.shape, np.nan)
    for i in range(1, len(rows)):
        n = count[i - 1]
        if n >= wait and ok[i].any():
            alike = shape[i, ok[i]] @ past[:n].T
            score[i, ok[i]] = outcome[np.argpartition(-alike, k - 1, axis=1)[:, :k]].mean(axis=1)
    return rows, score


def analogs(p, ctx, path: int = 20, ahead: int = 5, k: int = 100):
    live = np.flatnonzero(~p.hole)
    rows, score = analog_scores(p.close[live], p.universe[live], ewma_vol(ctx["r"])[live], path, ahead, k)
    w = np.full(p.close.shape, np.nan)
    w[live[rows]] = lab.long_short(score, p.universe[live[rows]])
    return w


# --- patterns

def ride(signal, close, stop, uni, days: int) -> np.ndarray:
    """Hold each signal's side for `days` days, until the next signal or until a close beyond the stop of its day."""
    pos, side, left, level = np.zeros(len(close)), 0, 0, 0.0
    for i in range(len(close)):
        left -= 1
        if signal[i] and uni[i]:
            side, left, level = signal[i], days, stop[i]
        elif left <= 0 or not uni[i] or side * (close[i] - level) < 0:
            side = left = 0
        pos[i] = side
    return pos


def engulfing(open_, close):
    """(bullish, bearish): today's body has the other colour and closes beyond where yesterday's opened."""
    before_open, before_close = shift(open_), shift(close)
    return ((before_close < before_open) & (close > open_) & (close > before_open),
            (before_close > before_open) & (close < open_) & (close < before_open))


def hammer(open_, high, low, close):
    """(hammer, shooting star)"""
    size, body = high - low, np.abs(close - open_)
    lower, upper = np.minimum(open_, close) - low, high - np.maximum(open_, close)
    return ((size > 0) & (lower >= 2 * body) & (upper <= 0.1 * size),
            (size > 0) & (upper >= 2 * body) & (lower <= 0.1 * size))


def candle_signal(open_, high, low, close, trend: int = 10) -> np.ndarray:
    (bull, bear), (low_tail, high_tail) = engulfing(open_, close), hammer(open_, high, low, close)
    average = ema(close, trend)
    down, up = shift(close < average) == 1, shift(close > average) == 1
    return (down & (bull | low_tail)) * 1 - (up & (bear | high_tail)) * 1


def candles(p, ctx, days: int = 10):
    def rule(uni, o, h, l, c):
        signal = candle_signal(o, h, l, c)
        never = np.where(signal > 0, 0.0, np.inf)  # no stop: a price is never beyond these
        return np.where(np.isfinite(ema(c, 10)), ride(signal, c, never, uni, days), np.nan)
    return _book(p, ctx, _positions(p, rule, ctx["ohlcv"]["open"], *_candles(ctx)))


def break_signal(high, low, close, setup: str) -> np.ndarray:
    size, top, bottom = high - low, shift(high), shift(low)
    quiet = size <= rolling_min(size, 7) if setup == "nr7" else (high < top) & (low > bottom)
    return (shift(quiet) == 1) * ((close > top) * 1 - (close < bottom) * 1)


def narrow_range(p, ctx, setup: str, days: int = 5):
    def rule(uni, h, l, c):
        signal = break_signal(h, l, c, setup)
        other_end = np.where(signal > 0, shift(l), shift(h))
        return np.where(np.arange(len(c)) >= 7, ride(signal, c, other_end, uni, days), np.nan)
    return _book(p, ctx, _positions(p, rule, *_candles(ctx)))


def heikin_ashi_body(open_, high, low, close):
    """(open, close) of the averaged candles; the first one opens in the middle of the real body."""
    last = (open_ + high + low + close) / 4
    first = np.empty(len(close))
    first[0] = (open_[0] + close[0]) / 2
    for i in range(1, len(close)):
        first[i] = (first[i - 1] + last[i - 1]) / 2
    return first, last


def heikin_ashi(p, ctx):
    def rule(uni, *candle):
        first, last = heikin_ashi_body(*candle)
        return np.sign(last - first)
    return _book(p, ctx, _positions(p, rule, ctx["ohlcv"]["open"], *_candles(ctx)))


def keltner(p, ctx, n: int = 10):
    def rule(uni, h, l, c):
        mid, half = sma((h + l + c) / 3, n), sma(h - l, n)
        never = np.zeros(len(c), dtype=bool)
        return _hold(uni, mid, c > mid + half, c < mid - half, never, never)
    return _book(p, ctx, _positions(p, rule, *_candles(ctx)))


GRID = [("ehlers_trendline", {"alpha": 0.07}, ehlers_trendline),
        ("dfa_switch", {"window": 256, "lookback": 30}, dfa_switch),
        ("ssa", {"window": 60, "components": 2}, ssa),
        ("hp_trend", {"period": 60}, hp_trend),
        ("analogs", {"path": 20, "ahead": 5, "k": 100}, analogs)] + \
       [("candles", {"days": 10}, candles)] + \
       [("narrow_range", {"setup": s, "days": 5}, narrow_range) for s in ("nr7", "inside")] + \
       [("heikin_ashi", {}, heikin_ashi), ("keltner", {"n": 10}, keltner)]
