"""The indicators every charting site offers, at the settings those sites start with (TG-61). Sibling of `indicators.py`.

- `supertrend`: Olivier Seban, "Tout le monde merite d'etre riche". Two bands, (high + low) / 2 +- 3 x the 10-day average
  true range (Wilder's average). The upper band may only fall and the lower one only rise, until a close is beyond it;
  then that band starts afresh. A close above the upper band turns the trend up, one below the lower band turns it down.
  Always long or short. The first side is the first band a close leaves; chart sites simply assume one.
- `parabolic_sar`: Wilder, "New Concepts in Technical Trading Systems" (1978). A stop that speeds up: every day it goes
  2% of the way to the best price of the trade, 2 points more after each new best price, at most 20%, and never into the
  range of the last two days. Beyond the stop the position reverses and the new stop starts at the old trade's best
  price. Wilder reverses intraday, when the stop is touched; we decide once a day, so the close has to be beyond it.
- `ichimoku`: Goichi Hosoda (1969). A line = the middle of the high-low range of the last 9 (conversion), 26 (base) or 52
  days. The cloud lies between the conversion-base average and the 52-day line, both drawn 26 days AHEAD: today's price
  is compared with the cloud computed 26 days ago (`shift`), never with today's. (Hosoda's count includes today, 25 rows;
  most software uses 26.) Long with the close above the cloud and conversion > base, short in the mirror case. Sources
  agree on no exit. Ours: a close back in the cloud, which they read as "no trend".
- `golden_cross`: long while the 50-day average is above the 200-day one, short while it is below. Market folklore; the
  academic version is Brock, Lakonishok & LeBaron, "Simple Technical Trading Rules and the Stochastic Properties of Stock
  Returns" (1992): averages of 1-5 days against 50-200 days on the Dow of 1897-1986 beat cash. Sullivan, Timmermann &
  White (1999) found that this did not repeat in 1987-1996.
- `stochastic`: George Lane (1950s). %K = where the close lies in the high-low range of 14 days (0-100), %D = its 3-day
  average. Buy when %K crosses above %D under 20, sell short when it crosses below %D over 80; no exit is given, so the
  opposite signal reverses. This is the rule everybody quotes; Lane himself traded divergences between %D and price.
- `cci`: Donald Lambert, "Commodity Channel Index" (Commodities, October 1980). The distance of the typical price
  (high + low + close) / 3 from its 20-day average, in units of 0.015 mean absolute deviations. His use is trend
  following: long while it is above +100, short while it is below -100, else out.
- `aroon`: Tushar Chande (Stocks & Commodities, September 1995). Up = 100 x (25 - days since the 25-day high) / 25, Down
  the same for the low. Long once Up is above Down, short once Down is above Up: which extreme is fresher. That is only
  the crossover: ChartSchool (the Aroon page of chartschool.stockcharts.com) also asks for Up above 50 with Down below
  50, and then for Up at 100, before it calls a new trend.

Sizing, gaps, holes and the universe are those of `indicators.py`: every coin a small account at 40% volatility, averaged
over the coins whose indicator is defined. All but `golden_cross` (mark close) read the traded high, low and close.
"""
import numpy as np

from ...backtest.indicators import _window, rolling_max, rolling_min, shift, sma
from .indicators import _book, _hold, _positions, wilder_average


def supertrend_lines(high, low, close, n: int = 10, k: float = 3.0):
    """(side, line): +1 / -1, and the band that would end this trend. NaN until a close has left a band."""
    true_range = np.maximum(high[1:], close[:-1]) - np.minimum(low[1:], close[:-1])
    half = k * wilder_average(true_range, n)
    first = len(close) - len(half)
    mid = (high + low)[first:] / 2
    side, line = np.full(len(close), np.nan), np.full(len(close), np.nan)
    s, upper, lower = np.nan, np.inf, -np.inf
    for i, up, lo in zip(range(first, len(close)), mid + half, mid - half):
        upper = up if close[i - 1] > upper else min(up, upper)
        lower = lo if close[i - 1] < lower else max(lo, lower)
        if s != 1 and close[i] > upper:  # only the band of the running trend counts: after a spike they can cross
            s = 1
        elif s != -1 and close[i] < lower:
            s = -1
        side[i], line[i] = s, {1: lower, -1: upper}.get(s, np.nan)
    return side, line


def sar_lines(high, low, close, step: float = 0.02, top: float = 0.20):
    """(side after the close, the stop that close was compared with). Both NaN on the first day."""
    side, sar = np.full(len(close), np.nan), np.full(len(close), np.nan)
    if len(close) < 2:
        return side, sar
    s = -1 if low[0] - low[1] > high[1] - high[0] else 1  # the first side: whichever way day two reached further
    best, worst = (high, low) if s == 1 else (low, high)
    stop, extreme, speed = worst[0], best[1], step
    for i in range(1, len(close)):
        sar[i] = stop
        if s * (close[i] - stop) < 0:
            s, best, worst = -s, worst, best
            stop, extreme, speed = extreme, best[i], step
        elif s * (best[i] - extreme) > 0:
            extreme, speed = best[i], min(speed + step, top)
        stop += speed * (extreme - stop)
        stop = s * min(s * stop, s * worst[i], s * worst[i - 1])
        side[i] = s
    return side, sar


def ichimoku_lines(high, low, fast: int = 9, mid: int = 26, slow: int = 52):
    """(conversion, base, cloud top, cloud bottom); the cloud of row i was computed on row i - mid."""
    conv, base, span_b = ((rolling_max(high, n) + rolling_min(low, n)) / 2 for n in (fast, mid, slow))
    a, b = shift((conv + base) / 2, mid), shift(span_b, mid)
    return conv, base, np.maximum(a, b), np.minimum(a, b)


def stochastic_lines(high, low, close, n: int = 14, d: int = 3):
    lo, hi = rolling_min(low, n), rolling_max(high, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 100 * (close - lo) / (hi - lo)
    return k, sma(k, d)


def cci_line(high, low, close, n: int = 20):
    x = (high + low + close) / 3
    dev = _window(x, n, lambda w, axis: np.abs(w - w.mean(axis=axis, keepdims=True)).mean(axis=axis))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (x - sma(x, n)) / (0.015 * dev)


def aroon_lines(high, low, n: int = 25):
    """(Up, Down); the window is today and the n days before it, the latest of equal extremes counts."""
    return tuple(100 * (n - _window(x, n + 1, lambda w, axis: w[:, ::-1].argmax(axis=axis))) / n for x in (high, -low))


def _candles(ctx):
    return tuple(ctx["ohlcv"][f] for f in ("high", "low", "close"))


def supertrend(p, ctx, n: int = 10, k: float = 3.0):
    return _book(p, ctx, _positions(p, lambda uni, h, l, c: supertrend_lines(h, l, c, n, k)[0], *_candles(ctx)))


def parabolic_sar(p, ctx, step: float = 0.02, top: float = 0.20):
    return _book(p, ctx, _positions(p, lambda uni, h, l, c: sar_lines(h, l, c, step, top)[0], *_candles(ctx)))


def ichimoku(p, ctx, fast: int = 9, mid: int = 26, slow: int = 52):
    def rule(uni, h, l, c):
        conv, base, top, bottom = ichimoku_lines(h, l, fast, mid, slow)
        return _hold(uni, top, (c > top) & (conv > base), (c < bottom) & (conv < base), c <= top, c >= bottom)
    return _book(p, ctx, _positions(p, rule, *_candles(ctx)))


def golden_cross(p, ctx, fast: int = 50, slow: int = 200):
    return _book(p, ctx, _positions(p, lambda uni, c: np.sign(sma(c, fast) - sma(c, slow)), p.close))


def stochastic(p, ctx, n: int = 14, d: int = 3, low: float = 20, high: float = 80):
    def rule(uni, h, l, c):
        k, avg = stochastic_lines(h, l, c, n, d)
        k0, avg0, never = shift(k), shift(avg), np.zeros(len(c), dtype=bool)
        return _hold(uni, avg, (k > avg) & (k0 <= avg0) & (k < low), (k < avg) & (k0 >= avg0) & (k > high), never, never)
    return _book(p, ctx, _positions(p, rule, *_candles(ctx)))


def cci(p, ctx, n: int = 20, level: float = 100):
    def rule(uni, h, l, c):
        x = cci_line(h, l, c, n)
        return np.sign(x) * (np.abs(x) > level)
    return _book(p, ctx, _positions(p, rule, *_candles(ctx)))


def aroon(p, ctx, n: int = 25):
    def rule(uni, h, l, c):
        up, down = aroon_lines(h, l, n)
        never = np.zeros(len(c), dtype=bool)
        return _hold(uni, up, up > down, down > up, never, never)
    return _book(p, ctx, _positions(p, rule, *_candles(ctx)))


GRID = [("supertrend", {"n": 10, "k": 3.0}, supertrend),
        ("parabolic_sar", {"step": 0.02, "top": 0.20}, parabolic_sar),
        ("ichimoku", {"fast": 9, "mid": 26, "slow": 52}, ichimoku),
        ("golden_cross", {"fast": 50, "slow": 200}, golden_cross),
        ("stochastic", {"n": 14, "d": 3, "low": 20, "high": 80}, stochastic),
        ("cci", {"n": 20, "level": 100}, cci),
        ("aroon", {"n": 25}, aroon)]
