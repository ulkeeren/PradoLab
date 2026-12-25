"""A book for every regime: what to hold when the market is bullish, neutral or bearish (TG-74).

The regime is always the live one of `phases.detect`, so the question of every rule here is what a trader could have made of
the state seen at that close. `by` names the detector: the seven that say bullish, neutral or bearish, two that say calm or
wild, and each coin's own stage. While a detector has no state yet the account is flat.

- `two_speed`: Goulding, Harvey & Mazzoleni, "Breaking Bad Trends" (Financial Analysts Journal 2024). Slow = the sign of the
  last 12 months, fast = the sign of the last 2. Both up long, both down short, decided once a month. Where the two
  disagree the trend is turning: the paper blends the two with estimated weights, ours stays flat. Sized like
  `strategies.tsmom`, averaged over the coins that have both signs, flat ones included.
- `donchian_ensemble`: Zarattini, Pagani & Barbon, "Catching Crypto Trends" (2025). The paper itself was not open to us: the
  rules are those of the free summary at tradingstrategy.ai/docs/learn/trend-following.html. Long only. Nine models with
  n = 5 to 360 days: in at a close that is the highest of n days, out at the first close below a stop that starts in the
  middle of the n-day range of closes and only ever moves up to the latest middle. The weight of a coin is the share of the
  nine that are in, times 25% / its volatility of 90 days (2 at most); that size stays until it is 20% off. The stop of a
  day is the one the closes before it had set (ours), and the money is divided over the whole universe, 50 coins instead
  of their 20 (ours).
- `phase_book`: a specialist per state (ours; what suits which regime is the summary of the TG-74 research): bullish
  `donchian_ensemble`, bearish the shorts of `two_speed`, neutral `funding_spread`: every week long the third of the coins
  that paid the least funding over 7 days, short the third that paid the most.
- `phase_sides`: `tsmom` 30 with its shorts left out in a bullish state and its longs in a bearish one (ours).
- `phase_switch`: `tsmom` 30 while there is a trend, `reversal` 7 in a neutral market (ours).
- `phase_coin`: Weinstein's stage of each coin on its own: long in the advance, short in the decline, else flat; sized like
  `tsmom` (ours: he picks stocks by hand, with volume and relative strength).
- `phase_size`: `tsmom` 30 at half size when the market is wild or thin (ours).
- `crash_guard`: Daniel & Moskowitz, "Momentum Crashes" (Journal of Financial Economics 2016), on `xsmom` 28. Momentum
  crashes when a market that fell a lot rebounds. Weight = c x forecast mean / forecast variance: the mean from regressing
  the book's daily return on bear x the market's variance of the last 126 days, the variance that of the book over the same
  126 days (the paper has a GARCH forecast). Fitted at each month start on the past only (90 days at least), and so is c,
  which makes the managed book as volatile as the plain one. Differences from `anomalies.momentum_dynamic`, the same idea:
  bear = BTC down over 12 months instead of 24, no short momentum (0 to 1.5 times the plain book), monthly fits.

A weekly or monthly book that a new state brings in is entered as it was last set and then left alone like the book itself.
"""
import numpy as np

from ...backtest.indicators import rolling_max, rolling_min
from .. import lab, phases
from ..strategies import _past, ewma_vol, reversal, tsmom
from .anomalies import _momentum, held
from .factors import _mean, _monthly, _signal
from .regimes import _month
from .trend import _cols

LOOKBACKS = (5, 10, 20, 30, 60, 90, 150, 250, 360)
VARIANCE = 126


def _sized(p, ctx, side) -> np.ndarray:
    """`side` [T x N] at 40% volatility per coin, averaged over the coins that have a side, 0 included; as `tsmom`."""
    if ("vol", 60.0) not in ctx:
        ctx["vol", 60.0] = ewma_vol(ctx["r"])
    vol = ctx["vol", 60.0]
    ok = p.universe & np.isfinite(side) & (vol > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, side * 0.40 / vol / np.maximum(ok.sum(axis=1, keepdims=True), 1), 0.0)


def two_speed(p, ctx) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        logc = np.log(phases.closes(p))
    slow, fast = (np.sign(_past(logc, days)) for days in (365, 60))
    return _monthly(p, _sized(p, ctx, (slow + fast) / 2 * (slow == fast)))


def channel(c, n: int) -> np.ndarray:
    """[T x N] 1 while the model of n days is in, else 0."""
    high, low = _cols(rolling_max, c, n), _cols(rolling_min, c, n)
    out, stop = np.zeros(c.shape), np.full(c.shape[1], np.nan)  # no stop: no position
    for t in range(len(c)):
        stop = np.where(c[t] < stop, np.nan, stop)
        stop = np.where(np.isfinite(stop) | (c[t] >= high[t]), np.fmax(stop, (high[t] + low[t]) / 2), np.nan)
        out[t] = np.isfinite(stop)
    return out


def steady(size, band: float = 0.20) -> np.ndarray:
    """Each column keeps its value until it is `band` or more away from it."""
    out, now = np.empty(size.shape), np.full(size.shape[1], np.nan)
    for t in range(len(size)):
        now = np.where(np.abs(size[t] - now) < band * now, now, np.where(np.isfinite(size[t]), size[t], now))
        out[t] = now
    return out


def donchian_ensemble(p, ctx) -> np.ndarray:
    if "donchian_ensemble" not in ctx:
        c, r = phases.closes(p), ctx["r"]
        with np.errstate(divide="ignore", invalid="ignore"):
            vol = np.sqrt((_mean(r ** 2, 90) - _mean(r, 90) ** 2) * lab.YEAR)
            size = steady(np.minimum(0.25 / vol, 2.0))
        inside = np.mean([channel(c, n) for n in LOOKBACKS], axis=0)
        ctx["donchian_ensemble"] = np.nan_to_num(inside * size) * p.universe / np.maximum(
            p.universe.sum(axis=1, keepdims=True), 1)
    return ctx["donchian_ensemble"]


def funding_spread(p) -> np.ndarray:
    paid = np.full(p.funding.shape, np.nan)  # row t: the funding of the holding day that ended at t, as in factors.carry
    paid[1:] = np.where(np.isfinite(p.close[:-1]), p.funding[:-1], np.nan)
    # shortcut: coins on the same rate are ranked in the panel's order; share the place as factors._rank_book if it matters
    return lab.every(lab.long_short(_signal(-np.round(_mean(paid, 7), 10), p), p.universe, 1 / 3), 7)


def _by_state(p, state, books: dict) -> np.ndarray:
    """Every day the book of that day's state. A row on which it changes sets the new book as it stands, also where that
    book itself would only hold (NaN)."""
    live = np.flatnonzero(~p.hole)  # nothing trades on a hole: a state that changes there is acted on the day after
    s, out = state[live], np.full(p.close.shape, np.nan)
    new = np.r_[True, s[1:] != s[:-1]]
    out[live[np.isnan(s)]] = 0.0
    for k, w in books.items():
        here = s == k
        out[live[here]] = np.where(new[here, None], held(p, w)[live[here]], w[live[here]])
    return out


def phase_book(p, ctx, by: str) -> np.ndarray:
    return _by_state(p, phases.detect(p, ctx, by), {1: donchian_ensemble(p, ctx), 0: funding_spread(p),
                                                    -1: np.minimum(two_speed(p, ctx), 0)})


def phase_sides(p, ctx, by: str) -> np.ndarray:
    s, w = phases.detect(p, ctx, by)[:, None], tsmom(p, ctx, lookback=30)
    return np.where(np.isfinite(s) & (np.sign(w) * s >= 0), w, 0.0)


def phase_switch(p, ctx, by: str) -> np.ndarray:
    trend = tsmom(p, ctx, lookback=30)
    return _by_state(p, phases.detect(p, ctx, by), {1: trend, 0: reversal(p, ctx, lookback=7), -1: trend})


def phase_coin(p, ctx) -> np.ndarray:
    return _sized(p, ctx, phases.detect(p, ctx, "coin"))


def phase_size(p, ctx, by: str) -> np.ndarray:
    s = phases.detect(p, ctx, by)[:, None]
    return np.where(s == 1, 1.0, np.where(s == -1, 0.5, 0.0)) * tsmom(p, ctx, lookback=30)


def crash_guard(p, ctx) -> np.ndarray:
    w, r, _ = _momentum(p, ctx, 28)
    live = np.flatnonzero(~p.hole)
    with np.errstate(divide="ignore", invalid="ignore"):
        bear = _past(np.log(phases.bitcoin(p))[:, None], 365)[live, 0] < 0
    panic = np.where(bear, _mean(ctx["market"][:, None] ** 2, VARIANCE)[live, 0], 0.0)
    r, var, x = r[live], _mean(r[:, None] ** 2, VARIANCE)[live, 0], np.column_stack([np.ones(len(live)), panic])
    month, scale = _month(p.day[live]), np.zeros(len(live))
    known = np.isfinite(var) & np.isfinite(panic) & (np.arange(len(live)) >= 365)  # before that nobody knows `bear`
    for t in np.unique(month, return_index=True)[1]:
        past = np.flatnonzero(known[:t] & np.isfinite(r[1:t + 1]))  # what was decided at row s is earned by row s + 1
        if len(past) < 90:
            continue
        earned = r[past + 1]
        line = np.linalg.lstsq(x[past], earned, rcond=None)[0]  # no bear market yet: that slope is 0
        size = np.maximum(x @ line, 0) / var
        managed = (size[past] * earned).std()
        if managed > 0:
            now = month == month[t]
            scale[now] = np.clip(size[now] * earned.std() / managed, 0, 1.5)
    out = np.full(w.shape, np.nan)
    out[live] = np.nan_to_num(scale)[:, None] * w[live]
    return out


BY = ("ret60", "stage", "market", "swing", "jump15", "jump50", "nowcast")
GRID = [("two_speed", {}, two_speed), ("donchian_ensemble", {}, donchian_ensemble)] + \
       [(f.__name__, {"by": d}, f) for f in (phase_book, phase_sides, phase_switch) for d in BY] + \
       [("phase_coin", {}, phase_coin)] + [("phase_size", {"by": d}, phase_size) for d in phases.STRESS] + \
       [("crash_guard", {}, crash_guard)]
