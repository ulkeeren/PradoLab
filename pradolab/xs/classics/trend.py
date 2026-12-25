"""The systematic trend followers: Carver, Clenow and the Turtles, on daily crypto perps.

Robert Carver, "Systematic Trading" (2015) and "Advanced Futures Trading Strategies" (2023, strategy nine). The numbers
are those of his free code (github.com/robcarver17/pysystemtrade) and blog (qoppac.blogspot.com); what was not found
there is named below. No entries and exits, only a forecast per coin and day:
- `ewmac`: fast EMA minus slow EMA (slow = 4 x fast) of the price, over the daily volatility in price units, times a
  scalar that makes the average absolute forecast 10, capped at +-20. The speeds are averaged, multiplied by the
  forecast diversification multiplier (an average of imperfectly correlated forecasts is too small) and capped again.
  A speed that a young coin lacks is left out and the multiplier stays, as he does it. `fastest` = 2 takes all six
  speeds, 16 the three slow ones: only the trend half of the 2015 book's example system, the other half is carry
  (`carver.carver_trend_carry`).
- `breakout` (his blog, May 2016): 40 x (close - middle of the L-day range) / range, smoothed by an EMA of span L/4,
  for L = 20..320 (10 is left out for its costs), scaled, combined and capped the same way. Half of the L days and
  half of the span are enough to start. The scalars are those of the post; his config of today is 12-15% lower.
- Position: `target_vol` (20%) / volatility x forecast / 10, averaged over the coins. The volatility is 70% a 32-day
  EWMA (his code: 35 days) and 30% its own average since the listing (his code: over 10 years), from 10 returns on.
  Buffering: no trade while the position is within 10% of an average position (forecast 10) of the target, else trade
  to the edge of that band.
- Not found in a free source: the scalar 12.1 of the fastest EWMAC (his 2015 config has 10.6) and the multipliers.
- Deviations: no instrument diversification multiplier (coins move together; it only scales the book). A year has
  365 days here and about 256 in futures, so every span covers less calendar time.
- Corrected in TG-71 (older results are of the code before): `breakout` waited for the whole range and span, so young
  coins leaned to the fast speeds; the EWMA of the volatility started from the first squared return at full weight, so
  a new coin's volatility was far off for months.

Andreas Clenow (FT = https://www.followingthetrend.com, his own free site):
- `clenow_core` ("Following the Trend" 2013; rules at FT/the-trading-system/trading-system-rules/): buy a close above
  the last 50 closes if EMA 50 > EMA 100, short the mirror image, leave after a close 3 ATR from the best close since
  the entry. Size: a move of 1 ATR is 0.2% of equity. The ATR is a 100-day exponential one (his comment under the
  rules), its current value is used in the stop (my reading). He decides on daily closes, but his free pages do not
  settle whether the 50-day extreme and the peak behind the stop are closes or highs; closes here.
- `resize` = 30: the same trades, but every 30 days each open position gets the size it would have if it were opened
  that day. The book leaves this out; he calls it a key point under the rules and shows it once a month in
  FT/2014/06/is-your-risk-random/. A reset changes the size only: the stop is still counted from the best close since
  the entry (he does not say; my reading).
- `clenow_rank` ("Stocks on the Move" 2015): long only, looked at on Wednesdays. Rank by the annualised slope of a
  90-day regression of log price on time, times its R squared. Hold coins in the top fifth and above their 100-day
  average; open new ones only while the index is above its 200-day average (BTC stands in for the S&P 500). Size: 1
  ATR (20 days) is 0.1% of equity, reset every second week. Deviations: his "no 15% day in the last 90" filter is left
  out, for an altcoin such a day is routine. The slope is annualised with 365 days, his with 250; that hardly moves
  the ranking (on random walks as volatile as coins 9.9 of the top 10 stay). 90 calendar days are 31% shorter than his
  90 trading days (131 calendar days). He buys from the top of the list until the cash is gone, here every coin has
  the same priority because the cash never runs out: the top fifth of 50 coins is 10, and at an ATR of 5% of the price
  each takes 2% of equity, so the book is 80% cash; only an ATR under 1% would use it up.
- `clenow_plunger` (FT/2014/06/a-counter-trend-indicator/): the indicator says how far a trend has pulled back, the way
  from the extreme price of the last 20 days in the direction of the trend (EMA 50 against EMA 100) to the close, in
  50-day ATRs. Around 3 many trend followers are stopped out, and he calls that a good moment to enter. The article
  gives no complete rules, so the rest is `clenow_core`: enter with the trend on the day the pullback passes 3 ATR, the
  same size and the same stop. Only the entry differs, which makes the two comparable.
- Every reset trades the full difference, he leaves small ones alone (his threshold is not in the free pages). And he
  warns that a trend model on one homogeneous group has a major problem
  (FT/2014/04/trend-following-does-not-work-on-stocks/): all coins are nearly one market, so these rules lack the
  diversification they were built on.

The Turtles (Richard Dennis and William Eckhardt 1983; "The Original Turtle Trading Rules", free on their site,
https://www.tradingblox.com/originalturtles/originalturtlerules.htm; Curtis Faith, "Way of the Turtle" 2007):
- `turtle`: enter beyond the high or low of the last 20 (55) days, leave beyond the opposite 10-day (20-day) one or
  2 N from the last fill. N is the 20-day ATR with Wilder's smoothing. A unit is sized so that 1 N is 1% of equity;
  one unit is added for every half N in favour, up to `units`. At most 6 units a side among closely correlated
  markets (here: a sector) and 12 a side in all; when several signals compete, the one furthest beyond its level, in
  N, goes first (one of the ways they judged strength).
- Deviations: they traded the moment a level broke, here only the daily close counts and at most one unit is added a
  day. Their earlier units' stops rose half an N per added unit, here all move to 2 N from the last fill, which is
  tighter when a close jumps further than that. Their limit of 10 units a side among loosely correlated markets is
  left out. The rule that skips a 20-day breakout after a winning one is left out, and so is the cut in size after
  losses; size follows the equity of the day, theirs an account size set once a year.

Clenow and the Turtles trade fixed quantities, so `account` keeps a small account (quantities, equity from the closes,
before costs) and turns it into weights. A day without an order is a NaN row: the book drifts. They read the traded
candles, and a coin without a candle that day is closed; Carver's rules need closes only and read the marks.
Two rules of `account` are not in the sources: a coin that leaves the monthly universe is closed, and the weights are
scaled down when gross passes 5x equity.
"""
from itertools import repeat

import numpy as np

from ...backtest.indicators import rolling_max, rolling_min, shift, sma
from .. import lab

EWMAC_SCALAR = {2: 12.1, 4: 8.53, 8: 5.95, 16: 4.10, 32: 2.79, 64: 1.91}
BREAKOUT_SCALAR = {20: 0.791, 40: 0.817, 80: 0.837, 160: 0.841, 320: 0.834}
FDM = {3: 1.08, 5: 1.19, 6: 1.26}  # by number of speeds; the book gives it for EWMAC, breakout borrows it
CAP = 20.0
MAX_GROSS = 5.0


def _ema(x, alpha: float, min_obs: int = 1) -> np.ndarray:
    """EMA down the columns: weights (1 - alpha)^age over the values seen so far; a NaN is skipped."""
    num, den, seen = np.zeros(x.shape[1]), np.zeros(x.shape[1]), np.zeros(x.shape[1])
    out = np.full(x.shape, np.nan)
    for t in range(len(x)):
        ok = np.isfinite(x[t])
        num = np.where(ok, (1 - alpha) * num + alpha * np.nan_to_num(x[t]), num)
        den = np.where(ok, (1 - alpha) * den + alpha, den)
        seen += ok
        out[t] = np.divide(num, den, out=np.full(len(num), np.nan), where=seen >= min_obs)
    return out


def _span(x, n: float, min_obs: int = 1) -> np.ndarray:
    return _ema(x, 2 / (n + 1), min_obs)


def _cols(fn, x, n: int) -> np.ndarray:
    return np.column_stack([fn(c, n) for c in x.T])


# --- Carver ---------------------------------------------------------------------------------------------------------
def _vol(ctx) -> np.ndarray:
    """Annualised: 70% a recent EWMA, 30% its own average so far (volatility comes back to its long-run level)."""
    fast = np.sqrt(_span(ctx["r"] ** 2, 32, 10) * lab.YEAR)
    return 0.7 * fast + 0.3 * np.nancumsum(fast, axis=0) / np.maximum(np.isfinite(fast).cumsum(axis=0), 1)


def _crossover(x, sd, fast: int) -> np.ndarray:
    return (_span(x, fast) - _span(x, 4 * fast)) / sd


def _in_range(close, n: int) -> np.ndarray:
    """Where the close is in the range of the last n days (+-20 at its ends), smoothed; from half of the days on."""
    ok = np.isfinite(close)
    days = np.cumsum(ok, axis=0)
    days[n:] = days[n:] - days[:-n]
    before = np.full((n - 1, close.shape[1]), -np.inf)
    hi, lo = (s * _cols(rolling_max, np.vstack([before, np.where(ok, s * close, -np.inf)]), n)[n - 1:] for s in (1, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(ok & (days >= n / 2), 40 * (close - (hi + lo) / 2) / (hi - lo), np.nan)
    smooth = max(n // 4, 1)
    return np.where(ok, _span(raw, smooth, (smooth + 1) // 2), np.nan)


def _combine(forecasts, multiplier: float = 1.0, weights=None) -> np.ndarray:
    """The average of the capped forecasts, each [T x N], times the multiplier, capped again (one that a young coin
    lacks is left out; NaN where it has none)."""
    total = share = 0.0
    for f, k in zip(forecasts, weights or repeat(1.0)):
        ok = np.isfinite(f)
        total = total + np.where(ok, k * np.clip(f, -CAP, CAP), 0.0)
        share = share + k * ok
    f = np.divide(total, share, out=np.full(total.shape, np.nan), where=share > 0)
    return np.clip(f * multiplier, -CAP, CAP)


def _forecast_book(p, ctx, f, buffer: float, target_vol: float) -> np.ndarray:
    """The combined forecast [T x N] to a buffered book."""
    vol = _vol(ctx)
    ok = p.universe & np.isfinite(f) & (vol > 0)
    average = np.where(ok, target_vol / np.where(ok, vol, 1) / np.maximum(ok.sum(axis=1, keepdims=True), 1), 0.0)
    target, band = average * np.nan_to_num(f) / 10, buffer * average
    held, r, w = np.zeros(f.shape[1]), np.nan_to_num(ctx["r"]), np.full(f.shape, np.nan)
    for t in range(len(w)):
        held = held * (1 + r[t]) / (1 + held @ r[t])
        if not p.hole[t]:
            w[t] = held = np.clip(held, target[t] - band[t], target[t] + band[t])
    return w


def ewmac(p, ctx, fastest: int, buffer: float = 0.10, target_vol: float = 0.20) -> np.ndarray:
    sd = p.close * _vol(ctx) / np.sqrt(lab.YEAR)  # daily, in price units
    f = [k * _crossover(p.close, sd, s) for s, k in EWMAC_SCALAR.items() if s >= fastest]
    return _forecast_book(p, ctx, _combine(f, FDM[len(f)]), buffer, target_vol)


def breakout(p, ctx, buffer: float = 0.10, target_vol: float = 0.20) -> np.ndarray:
    f = _combine((k * _in_range(p.close, n) for n, k in BREAKOUT_SCALAR.items()), FDM[len(BREAKOUT_SCALAR)])
    return _forecast_book(p, ctx, f, buffer, target_vol)


# --- Clenow and the Turtles -----------------------------------------------------------------------------------------
def _true_range(x) -> np.ndarray:
    before = np.vstack([np.full((1, x["close"].shape[1]), np.nan), x["close"][:-1]])
    tr = np.fmax(x["high"], before) - np.fmin(x["low"], before)
    return np.where(np.isfinite(x["high"]), tr, np.nan)


def _beyond(close, high, low, n: int) -> np.ndarray:
    """How far the close is above the high of the n days before (> 0) or below their low (< 0); 0 in between."""
    hi = _cols(lambda c, k: shift(rolling_max(c, k)), high, n)
    lo = _cols(lambda c, k: shift(rolling_min(c, k)), low, n)
    return np.nan_to_num(np.maximum(close - hi, 0) + np.minimum(close - lo, 0))


def account(p, close, atr, enter, leave, risk: float, *, stop: float = 1e9, trail: bool = False, units: int = 1,
            per_sector: float = np.inf, per_side: float = np.inf, resize: int = 0) -> np.ndarray:
    """Trade fixed quantities and return them as weights. `enter` [T x N]: > 0 buys, < 0 shorts, the size ranks the
    signals of a day; `leave`: 1 closes longs, -1 closes shorts. A unit moves equity by `risk` when the price moves 1
    ATR. The stop is `stop` ATRs from the last fill, or with `trail` from the best close since. See the module doc for
    `units` and the limits; `resize` resets the size every so many rows, not the price the stop is counted from."""
    sector = np.unique(p.sector, return_inverse=True)[1]
    qty, count, ref, last = (np.zeros(close.shape[1]) for _ in range(4))
    gap = np.ones(close.shape[1])  # the ATR the stop is measured in
    equity, w = 1.0, np.zeros(close.shape)
    for t in range(len(close)):
        w[t] = np.nan
        if p.hole[t]:
            continue
        ok = p.universe[t] & np.isfinite(close[t]) & (atr[t] > 0)
        px = np.where(np.isfinite(close[t]), close[t], last)
        equity += qty @ (px - last)
        last, before, side = px, qty.copy(), np.sign(qty)
        if equity <= 0:  # broke: no trades, ever again
            w[t:] = 0.0
            break
        if trail:
            ref, gap = np.where(side * (px - ref) > 0, px, ref), np.where(atr[t] > 0, atr[t], gap)
        qty[~ok | (leave[t] == side) | (side * (px - ref) <= -stop * gap)] = 0.0
        side = np.sign(qty)
        count *= side != 0
        size = risk * equity / np.where(ok, atr[t], np.inf)
        if resize and t % resize == 0:
            qty = side * count * size
        ahead = (px - ref) / gap
        want = np.where(side == 0, enter[t], np.where((count < units) & (side * ahead >= 0.5), ahead, 0.0)) * ok
        for j in np.argsort(-np.abs(want), kind="stable")[:np.count_nonzero(want)]:
            s = np.sign(want[j])
            same = count * (np.sign(qty) == s)
            if same.sum() < per_side and same[sector == sector[j]].sum() < per_sector:
                qty[j] += s * size[j]
                count[j] += 1
                ref[j], gap[j] = px[j], atr[t, j]
        if (qty != before).any():
            w[t] = qty * px / equity
            w[t] *= min(1.0, MAX_GROSS / max(np.abs(w[t]).sum(), 1e-12))
    return w


def clenow_core(p, ctx, resize: int = 0) -> np.ndarray:
    x, c = ctx["ohlcv"], ctx["ohlcv"]["close"]
    trend = np.sign(_span(c, 50, 100) - _span(c, 100, 100))
    enter = _beyond(c, c, c, 50)
    return account(p, c, _span(_true_range(x), 100, 100), np.where(np.sign(enter) == trend, enter, 0.0),
                   np.full(c.shape, np.nan), 0.002, stop=3, trail=True, resize=resize)


def clenow_rank(p, ctx) -> np.ndarray:
    x, c = ctx["ohlcv"], ctx["ohlcv"]["close"]
    week = np.arange(91, len(c), 7)  # row 0 of the panel, 2020-01-01, is a Wednesday
    score, k = np.full(c.shape, np.nan), np.arange(90) - 44.5
    with np.errstate(divide="ignore", invalid="ignore"):
        for t in week:
            y = np.log(c[t - 89:t + 1])
            y = y - y.mean(axis=0)
            slope = k @ y / (k @ k)
            score[t] = np.expm1(slope * lab.YEAR) * slope ** 2 * (k @ k) / (y ** 2).sum(axis=0)
        good = c > _cols(sma, c, 100)
    good[week] &= lab.xs_rank(score[week], p.universe[week]) > 0.8
    looked = np.zeros((len(c), 1), dtype=bool)
    looked[week] = True
    btc = c[:, p.symbols.index("BTCUSDT")]
    index_up = (btc > sma(btc, 200))[:, None]
    return account(p, c, _ema(_true_range(x), 1 / 20, 20), (looked & good & index_up).astype(float),
                   (looked & ~good).astype(float), 0.001, resize=14)


def clenow_plunger(p, ctx) -> np.ndarray:
    x, c = ctx["ohlcv"], ctx["ohlcv"]["close"]
    trend, tr = np.sign(_span(c, 50, 100) - _span(c, 100, 100)), _true_range(x)
    top, bottom = _cols(rolling_max, x["high"], 20), _cols(rolling_min, x["low"], 20)
    back = np.where(trend > 0, top - c, c - bottom) / _span(tr, 50, 50)
    passed = (back > 3) & (np.vstack([np.full((1, c.shape[1]), np.nan), back[:-1]]) <= 3)
    return account(p, c, _span(tr, 100, 100), np.where(passed, trend * back, 0.0), np.full(c.shape, np.nan), 0.002,
                   stop=3, trail=True)


def turtle(p, ctx, entry: int, exit: int, units: int = 4) -> np.ndarray:
    x = ctx["ohlcv"]
    n = _ema(_true_range(x), 1 / 20, 20)
    ahead = np.nan_to_num(_beyond(x["close"], x["high"], x["low"], entry) / n)
    leave = -np.sign(_beyond(x["close"], x["high"], x["low"], exit))
    return account(p, x["close"], n, ahead, leave, 0.01, stop=2, units=units, per_sector=6, per_side=12)


GRID = [("ewmac", {"fastest": 2}, ewmac), ("ewmac", {"fastest": 16}, ewmac),
        ("ewmac", {"fastest": 2, "buffer": 0.0}, ewmac),  # what buffering saves
        ("breakout", {}, breakout),
        ("clenow_core", {}, clenow_core), ("clenow_rank", {}, clenow_rank),
        ("clenow_core", {"resize": 30}, clenow_core),  # what resetting the sizes once a month changes
        ("clenow_plunger", {}, clenow_plunger),  # the same trades entered on a pullback
        ("turtle", {"entry": 20, "exit": 10}, turtle), ("turtle", {"entry": 55, "exit": 20}, turtle),
        ("turtle", {"entry": 55, "exit": 20, "units": 1}, turtle)]  # what pyramiding adds
