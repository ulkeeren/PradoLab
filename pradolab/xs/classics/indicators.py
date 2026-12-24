"""The simple indicator rules everybody quotes, by the people who published them.

- `wilder_rsi`: J. Welles Wilder, "New Concepts in Technical Trading Systems" (1978). RSI = the share of up-moves in
  the average daily move over 14 days, 0-100. Under 30 is oversold (long), over 70 overbought (short). Wilder names
  the levels but no exit, so a position is closed when the RSI is back at 50 (the rule the backtest UI has too).
  Left out: his failure swings (the RSI turns before it reaches its last extreme again, then breaks the swing between),
  which he took as a strong sign of a reversal (the RSI page of chartschool.stockcharts.com).
- `wilder_adx`: the Directional Movement system of the same book. +DI / -DI: how much of the 14-day range came from
  higher highs / lower lows; ADX: how one-sided that is, without a direction. Long while +DI > -DI, short while
  -DI > +DI, but only once ADX is above 25 (a trend) and until it is under 20 (none). Left out: his extreme point
  rule, which fills on an intraday stop at the crossing day's high or low; we only trade once a day.
- `connors_rsi2`: Larry Connors & Cesar Alvarez, "Short Term Trading Strategies That Work" (2008). Buy a sharp dip in a
  coin that is going up: close above its 200-day average and RSI(2) under 5; sell once it closes above its 5-day
  average. Mirrored for shorts (under the 200-day average, RSI(2) over 95). No stop, as in the book. Connors also names
  another exit, RSI(2) above 70 (shorts: under 30), which we do not use:
  https://tradingmarkets.com/recent/charles_kirk_qa_with_larry_connors_quantitative_trading_and_holy_grails_part_3-639806
- `bollinger_revert`: John Bollinger, "Bollinger on Bollinger Bands" (2001). Bands = 20-day average +- 2 standard
  deviations. The popular use: buy a close under the lower band, short one above the upper band, out at the average.
  Bollinger himself warns against it: touching a band is no signal, a close outside it is first a sign of continuation.
- `bollinger_squeeze`: his Method I. BandWidth (upper - lower, over the average) at its lowest in 125 days is a squeeze;
  if the close leaves the bands within 5 days of one, go with the break, until a close outside the opposite band.
- `kaufman_kama`: Perry Kaufman, "Smarter Trading" (1995), "Trading Systems and Methods". Efficiency ratio ER = the net
  move of 10 days over the sum of the daily moves (1 = a straight line, near 0 = noise). KAMA is an exponential average
  whose speed follows ER, from a 30-day one (noise) to a 2-day one (trend). Long once it is above its lowest value since
  it turned up by more than a filter, short once it is as far below its highest value since it turned down; in between
  keep the position. Filter: 0.1 standard deviations of its last 20 daily changes. This entry is second-hand:
  https://oxfordstrat.com/trading-strategies/adaptive-moving-average-1/ gives it and cites the 1995 book; the free pages
  of Kaufman we found do not. That page tries shares from 0 to 1 and picks none (we keep 0.1), and its only exit is a
  stop 6 ATR away: we have no stop and reverse on the opposite signal. Corrected in TG-71: before, the filter was held
  against KAMA's change of a single day, which misses a turn that builds up slowly.
- `appel_macd`: Gerald Appel (late 1970s). MACD = 12-day minus 26-day exponential average, signal = the 9-day average
  of that. Long while MACD is above its signal line, short while it is below. This is the popular single setting; the
  contents of Appel's own book list different settings for buying and selling, plus supplementary rules and a stop:
  https://www.informit.com/store/technical-analysis-power-tools-for-active-investors-9780131479029
- `faber_sma10`: Meb Faber, "A Quantitative Approach to Tactical Asset Allocation" (2007). Once a month: hold an asset
  if its month-end close is above the average of the last 10 month-ends, else keep that slot in cash. Every coin with
  10 month-ends gets the same slot, 1/N, as his five asset classes did. Long only, no volatility sizing. His cash earns
  the 90-day Treasury bill rate (summary of his 2013 update: https://www.cxoadvisory.com/?p=1115), ours earns nothing.

Choices shared by all but Faber, whose sources give one-asset rules and no portfolio: every coin is a small account of
its own, idle without a signal. The book is the average over the coins whose indicator is defined, each position sized
to 40% volatility like `strategies.tsmom`. That volatility is an exponential one over about 60 days; Kaufman divides by
a 20-day ATR (https://cmtassociation.org/wp-content/uploads/2024/01/0312-kaufman-1.pdf). Day counts are the published
ones: 200 or 125 stock-market days are 9.5 or 6 months there, but 6.6 or 4 months in crypto, which trades every day.
Indicators read the mark close (Wilder's DM: the traded high, low and close). They restart after a gap in a coin's
data; data hole days are cut out. A coin outside the universe is flat and needs a new entry signal when it comes back.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ...backtest.indicators import ema, rolling_max, rolling_min, rolling_std, rsi, shift, sma
from ...backtest.strategies import hold
from ..alloc import rebalance_rows
from ..strategies import ewma_vol


def wilder_average(x, n: int) -> np.ndarray:
    """Mean of the first n values, then (previous x (n - 1) + new) / n. Starts at the n-th value: n - 1 shorter."""
    if len(x) < n:
        return np.empty(0)
    out = [x[:n].mean()]
    for v in x[n:]:
        out.append((out[-1] * (n - 1) + v) / n)
    return np.array(out)


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros(len(a)), where=b > 0)


def directional(high, low, close, n: int = 14):
    """(+DI, -DI, ADX) in 0-100. A day counts for one side only: the higher high or the lower low, whichever is more."""
    up, down = np.diff(high), -np.diff(low)
    true_range = np.maximum(high[1:], close[:-1]) - np.minimum(low[1:], close[:-1])
    tr = wilder_average(true_range, n)
    plus = 100 * _ratio(wilder_average(np.where((up > down) & (up > 0), up, 0.0), n), tr)
    minus = 100 * _ratio(wilder_average(np.where((down > up) & (down > 0), down, 0.0), n), tr)
    adx = wilder_average(100 * _ratio(np.abs(plus - minus), plus + minus), n)
    return tuple(np.r_[np.full(len(high) - len(v), np.nan), v] for v in (plus, minus, adx))


def efficiency_ratio(close, n: int = 10) -> np.ndarray:
    """Kaufman's: the net move of n days over the sum of the daily moves, 0-1. High = a clean trend, low = noise."""
    out = np.full(len(close), np.nan)
    if len(close) > n:
        out[n:] = _ratio(np.abs(close[n:] - close[:-n]), sliding_window_view(np.abs(np.diff(close)), n).sum(axis=1))
    return out


def kama(close, n: int = 10, fast: int = 2, slow: int = 30) -> np.ndarray:
    """Kaufman's adaptive average, seeded with the mean of the first n closes."""
    out = np.full(len(close), np.nan)
    if len(close) <= n:
        return out
    speed = (efficiency_ratio(close, n) * (2 / (fast + 1) - 2 / (slow + 1)) + 2 / (slow + 1)) ** 2
    out[n - 1] = close[:n].mean()
    for i in range(n, len(close)):
        out[i] = out[i - 1] + speed[i] * (close[i] - out[i - 1])
    return out


def _positions(p, rule, *fields) -> np.ndarray:
    """[T x N] of `rule(in_universe, *fields)`, run on every unbroken stretch of each coin's data; NaN = no view."""
    live = ~p.hole
    uni, x = p.universe[live], [f[live] for f in fields]
    pos = np.full(uni.shape, np.nan)
    for j in np.flatnonzero(uni.any(axis=0)):
        ok = np.all([np.isfinite(f[:, j]) for f in x], axis=0)
        edges = np.flatnonzero(np.diff(np.r_[False, ok, False]))
        for a, b in zip(edges[::2], edges[1::2]):
            pos[a:b, j] = rule(uni[a:b, j], *(f[a:b, j] for f in x))
    out = np.full(p.universe.shape, np.nan)
    out[live] = pos
    return out


def _hold(uni, defined, long_entry, short_entry, long_exit, short_exit):
    pos = hold(long_entry & uni, short_entry & uni, long_exit | ~uni, short_exit | ~uni)
    return np.where(np.isfinite(defined), pos, np.nan)


def _book(p, ctx, pos, target_vol: float = 0.40) -> np.ndarray:
    key = ("vol", 60.0)  # the one strategies.tsmom keeps
    if key not in ctx:
        ctx[key] = ewma_vol(ctx["r"])
    ok = p.universe & np.isfinite(pos) & (ctx[key] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(ok, pos * target_vol / ctx[key] / np.maximum(ok.sum(axis=1, keepdims=True), 1), 0.0)
    w[p.hole] = np.nan
    return w


def wilder_rsi(p, ctx, n: int = 14, low: float = 30, high: float = 70):
    def rule(uni, c):
        r = rsi(c, n)
        return _hold(uni, r, r < low, r > high, r >= 50, r <= 50)
    return _book(p, ctx, _positions(p, rule, p.close))


def wilder_adx(p, ctx, n: int = 14, on: float = 25, off: float = 20):
    def rule(uni, h, l, c):
        plus, minus, adx = directional(h, l, c, n)
        return _hold(uni, adx, (plus > minus) & (adx > on), (minus > plus) & (adx > on),
                     (minus > plus) | (adx < off), (plus > minus) | (adx < off))
    x = ctx["ohlcv"]
    return _book(p, ctx, _positions(p, rule, x["high"], x["low"], x["close"]))


def connors_rsi2(p, ctx, trend: int = 200, entry: float = 5, exit: int = 5):
    def rule(uni, c):
        slow, fast, r = sma(c, trend), sma(c, exit), rsi(c, 2)
        return _hold(uni, slow, (c > slow) & (r < entry), (c < slow) & (r > 100 - entry), c > fast, c < fast)
    return _book(p, ctx, _positions(p, rule, p.close))


def bollinger_revert(p, ctx, n: int = 20, k: float = 2.0):
    def rule(uni, c):
        mid, half = sma(c, n), k * rolling_std(c, n)
        return _hold(uni, mid, c < mid - half, c > mid + half, c >= mid, c <= mid)
    return _book(p, ctx, _positions(p, rule, p.close))


def bollinger_squeeze(p, ctx, n: int = 20, k: float = 2.0, lookback: int = 125, within: int = 5):
    def rule(uni, c):
        mid, half = sma(c, n), k * rolling_std(c, n)
        width = 2 * half / mid
        narrowest = rolling_min(width, lookback)
        squeeze = rolling_max(width <= narrowest, within) > 0
        above, below = c > mid + half, c < mid - half
        return _hold(uni, narrowest, squeeze & above, squeeze & below, below, above)
    return _book(p, ctx, _positions(p, rule, p.close))


def _last(x, when) -> np.ndarray:
    """x on the latest row where `when` was true (NaN before the first)."""
    row = np.maximum.accumulate(np.where(when, np.arange(len(x)), -1))
    return np.where(row < 0, np.nan, x[row])


def kaufman_kama(p, ctx, n: int = 10, fast: int = 2, slow: int = 30, filter: float = 0.1):
    def rule(uni, c):
        k = kama(c, n, fast, slow)
        d = k - shift(k)
        band = filter * rolling_std(d, 20)
        never = np.zeros(len(c), dtype=bool)
        low, high = _last(k, d < 0), _last(k, d > 0)  # KAMA falls until it turns up: its last fall is the low
        return _hold(uni, band, k - low > band, high - k > band, never, never)
    return _book(p, ctx, _positions(p, rule, p.close))


def appel_macd(p, ctx, fast: int = 12, slow: int = 26, signal: int = 9):
    def rule(uni, c):
        macd = ema(c, fast) - ema(c, slow)
        return np.sign(macd - ema(macd, signal))
    return _book(p, ctx, _positions(p, rule, p.close))


def faber_sma10(p, ctx, months: int = 10):
    rows = rebalance_rows(p)  # the midnight that ends a month is the first row of the next one
    c = p.close[rows]
    avg = np.full(c.shape, np.nan)
    if len(c) >= months:
        avg[months - 1:] = sliding_window_view(c, months, axis=0).mean(axis=-1)
    slot = p.universe[rows] & np.isfinite(avg)
    w = np.full(p.close.shape, np.nan)
    w[rows] = np.where(slot & (c > avg), 1 / np.maximum(slot.sum(axis=1, keepdims=True), 1), 0.0)
    return w


GRID = [("wilder_rsi", {"n": 14, "low": 30, "high": 70}, wilder_rsi),
        ("wilder_adx", {"n": 14, "on": 25, "off": 20}, wilder_adx),
        ("connors_rsi2", {"trend": 200, "entry": 5}, connors_rsi2),
        ("bollinger_revert", {"n": 20, "k": 2.0}, bollinger_revert),
        ("bollinger_squeeze", {"n": 20, "k": 2.0, "lookback": 125}, bollinger_squeeze),
        ("kaufman_kama", {"n": 10, "fast": 2, "slow": 30}, kaufman_kama),
        ("appel_macd", {"fast": 12, "slow": 26, "signal": 9}, appel_macd),
        ("faber_sma10", {"months": 10}, faber_sma10)]
