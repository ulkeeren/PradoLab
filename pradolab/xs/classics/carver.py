"""Robert Carver's current system on daily crypto perps: what he added to the trend rules of `trend.py`.

Source: his free code, github.com/robcarver17/pysystemtrade: the rules in systems/provided/rules, their speeds and
forecast scalars in systems/provided/rob_system/config.yaml (read in December 2026), the 2015 book's example system in
systems/provided/futures_chapter15; and his blog, qoppac.blogspot.com. "Asset class" means a coin's sector here.
Volatility, the cap of 20, the 10% buffer, the size (20% target volatility) and the average over the coins are those
of `trend.py`. A normalised return is a daily return over the volatility known the day before.

`carver_rule`, each the average of its speeds, times a multiplier:
- `assettrend`: EWMAC (`trend.ewmac`) on the sector's index, the running sum of the median normalised return of its
  coins: every coin of the sector gets the same forecast.
- `normmom`: EWMAC on the running sum of the coin's own normalised returns.
- `relmomentum`: the average daily normalised return beyond the sector's median over the last 10-80 days, smoothed by
  an EMA with a span of a quarter of that: buy what beats its sector.
- `mrinasset`: minus the same thing over 1000 days: over years the winners of a sector give it back.
- `accel`: the EWMAC forecast minus its value one fast span ago: is the trend getting stronger?
- `skew`: minus the skewness of the daily returns of 180 or 365 days (a lottery ticket is dear, a coin that crashes
  now and then is paid for it), less what is usual: the average of all coins since the start (abs) or of the sector
  today (rv). Over its own 35-day sd, then smoothed by an EMA of 45 or 90 days.
`carver_trend_carry`: chapter 15 of "Systematic Trading": EWMAC 16, 32 and 64 with the weights 0.21, 0.08 and 0.21
and carry with 0.50, multiplier 1.31, that config's own scalars. The carry of a perpetual is what a long earns from
funding in a year over the volatility a year, smoothed by an EMA with a centre of mass (not a span) of 90 days. Funding
is read as in `factors.carry`, settled before the trade: on a coin that pays every hour the last payment counted comes
with the trade itself, an hour after midnight.
`carver_system`: the ten rules of RULES, each with the same weight, shared equally by its speeds; `relcarry` is carry
less the median of the sector. Two things are his and new here:
- Speed limit: a speed whose costs would eat more than 0.13 of Sharpe ratio a year is left out for that coin and day
  (blog, November 2026; chapter 12 of the book). Costs in Sharpe ratio = trades a year x 7 bps / the coin's average
  volatility of the last year: a coin at 45% may trade 84 times, at 80% 149 times, so mostly the calm coins lose their
  fastest speeds. The trades of a speed come from random walks (tests/test_classics_carver.py; his published numbers
  for the breakouts agree), those of carry from an assumed AR(1) of the daily funding, autocorrelation 0.8.
- `attenuate`: the price rules (ATTENUATED, his list) are multiplied by 2 - 1.5 x the quantile of the coin's volatility
  over its own average among all its past days, smoothed by a 10-day EMA: trends are trusted less in wild markets.

Multipliers: 1 / sqrt(w @ H @ w), H the correlations of the forecasts, none below 0. His H comes from his backtest,
ours from the same random walks: with his weights they give 1.99 where his config has 1.88 (AEX, which uses all 40
speeds). The system keeps the multiplier of all 40 when a coin lacks some (without everything above 80 trades a year
it would be 3% lower).

Deviations: `mrinasset` starts with 500 of its 1000 days (he waits for all; most coins are younger, and his breakout
starts at half its window too). Weights are equal, his are set by hand. Left out: his floor under the 35-day sd (5%
quantile of 500 days; on random walks the forecasts correlate 0.999 with and without it), the small-sample
corrections of sd and skewness (under 3% for coins in the universe), the instrument diversification multiplier. His
volatility today is 35% slow over 20 years, and his target 25%. Days are calendar days, his are business days.
"""
import warnings

import numpy as np

from .. import lab
from .factors import _mean
from .trend import _combine, _crossover, _ema, _forecast_book, _in_range, _span, _vol

RULES = {  # {rule: {speed: (forecast scalar, trades a year in average positions)}}
    "ewmac": {4: (8.54, 73), 8: (5.95, 37), 16: (4.10, 20), 32: (2.79, 12), 64: (1.91, 9)},
    "breakout": {10: (0.603, 108), 20: (0.674, 51), 40: (0.704, 25), 80: (0.726, 13), 160: (0.739, 6), 320: (0.737, 3)},
    "assettrend": {2: (10.85, 133), 4: (7.57, 68), 8: (5.19, 35), 16: (3.55, 19), 32: (2.34, 12), 64: (1.55, 9)},
    "normmom": {2: (12.39, 146), 4: (8.61, 75), 8: (5.98, 39), 16: (4.12, 21), 32: (2.76, 13), 64: (1.87, 9)},
    "relmomentum": {10: (61.2, 99), 20: (86.5, 46), 40: (117.8, 23), 80: (159.9, 12)},
    "accel": {16: (7.82, 54), 32: (5.56, 36), 64: (3.90, 30)},
    "mrinasset": {1000: (653.3, 1)},
    "skew": {"abs180": (4.59, 6), "rv180": (5.24, 6), "abs365": (2.35, 3), "rv365": (3.00, 3)},
    "carry": {10: (27.8, 47), 30: (28.4, 27), 60: (28.4, 19), 125: (29.4, 14)},
    "relcarry": {90: (49.4, 19)}}
ATTENUATED = {"ewmac", "breakout", "assettrend", "normmom", "relmomentum", "mrinasset"}
MULTIPLIER = {"assettrend": 1.27, "normmom": 1.28, "relmomentum": 1.29, "accel": 1.37, "mrinasset": 1.0, "skew": 1.33,
              "system": 2.20}
COST, MAX_COST = 7e-4, 0.13  # of every dollar traded; Sharpe ratio a speed may cost in a year
BUFFER, TARGET_VOL = 0.10, 0.20


def _lag(x, n: int) -> np.ndarray:
    return np.vstack([np.full((min(n, len(x)), x.shape[1]), np.nan), x[:-n]])


def _sd(x) -> np.ndarray:
    """Exponentially weighted sd over 35 days, from 10 values on."""
    var = _span(x * x, 35, 10) - _span(x, 35, 10) ** 2
    return np.sqrt(np.where(var > 1e-12, var, np.nan))


def _among(p, x, average, groups) -> np.ndarray:
    """`average` over the universe coins of each group, given to every coin of the group."""
    x, g = np.where(p.universe, x, np.nan), np.unique(groups, return_inverse=True)[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a group without a coin that day is NaN
        return np.column_stack([average(x[:, g == k], axis=1) for k in range(g.max() + 1)])[:, g]


def _normalised(ctx) -> np.ndarray:
    """Daily returns in units of the volatility known the day before."""
    vol = _vol(ctx)
    return ctx["r"] / _lag(np.where(vol > 0, vol, np.nan), 1) * np.sqrt(lab.YEAR)


def _index(r) -> np.ndarray:
    return np.where(np.isfinite(r), np.nancumsum(r, axis=0), np.nan)


def _skewness(r, days: int) -> np.ndarray:
    m, m2, m3 = (_mean(r ** k, days, need=3) for k in (1, 2, 3))
    var = m2 - m * m
    return (m3 - 3 * m * m2 + 2 * m ** 3) / np.where(var > 1e-12, var, np.nan) ** 1.5


def _raw_carry(p, ctx) -> np.ndarray:
    """What a long earns from funding in a year, over the volatility."""
    paid = np.where(np.isfinite(_lag(p.close, 1)), _lag(p.funding, 1), np.nan)  # row t: settled before the fill of t
    return -paid * lab.YEAR / _vol(ctx)


# The rules: the raw forecast [T x N] of every speed, in the order of RULES

def _ewmac(p, ctx):
    sd = p.close * _vol(ctx) / np.sqrt(lab.YEAR)
    return (_crossover(p.close, sd, s) for s in RULES["ewmac"])


def _breakout(p, ctx):
    return (_in_range(p.close, n) for n in RULES["breakout"])


def _assettrend(p, ctx):
    r = _among(p, _normalised(ctx), np.nanmedian, p.sector)
    return (_crossover(_index(r), _sd(r), s) for s in RULES["assettrend"])


def _normmom(p, ctx):
    r = _normalised(ctx)
    return (_crossover(_index(r), _sd(r), s) for s in RULES["normmom"])


def _ahead(p, ctx):
    """The daily normalised return of a coin beyond the median of its sector."""
    r = _normalised(ctx)
    return np.where(np.isfinite(r), r - np.nan_to_num(_among(p, r, np.nanmedian, p.sector)), np.nan)


def _relmomentum(p, ctx):
    r = _ahead(p, ctx)
    return (_span(_mean(r, n, need=n), max(n // 4, 2)) for n in RULES["relmomentum"])


def _mrinasset(p, ctx):
    r = _ahead(p, ctx)
    return (-_span(_mean(r, n, need=n // 2), n // 4) for n in RULES["mrinasset"])


def _accel(p, ctx):
    sd = p.close * _vol(ctx) / np.sqrt(lab.YEAR)
    for s in RULES["accel"]:
        f = _crossover(p.close, sd, s)
        yield f - _lag(f, s)


def _skew(p, ctx):
    for days, smooth in ((180, 45), (365, 90)):
        x = -_skewness(ctx["r"], days)
        all_coins = _ema(_among(p, x, np.nanmean, [0] * x.shape[1]), 1 / (1 + 15 * lab.YEAR))
        for usual in (all_coins, _among(p, x, np.nanmean, p.sector)):
            yield _span((x - usual) / _sd(x - usual), smooth)


def _carry(p, ctx):
    x = _raw_carry(p, ctx)
    return (_ema(x, 1 / (1 + n)) for n in RULES["carry"])


def _relcarry(p, ctx):
    x = _ema(_raw_carry(p, ctx), 1 / 91)
    yield x - _among(p, x, np.nanmedian, p.sector)


RAW = {"ewmac": _ewmac, "breakout": _breakout, "assettrend": _assettrend, "normmom": _normmom,
       "relmomentum": _relmomentum, "accel": _accel, "mrinasset": _mrinasset, "skew": _skew, "carry": _carry,
       "relcarry": _relcarry}


def _calm(ctx) -> np.ndarray:
    """2 - 1.5 x the share of the past days on which a coin's volatility, relative to its average, was lower."""
    vol = _vol(ctx)
    x = vol / _mean(vol, 2500, need=10)
    seen, share = np.isfinite(x).cumsum(axis=0), np.zeros(x.shape)
    for t in range(len(x)):
        share[t] = (x[:t] < x[t]).sum(axis=0)
    return _span(np.where(np.isfinite(x), 2 - 1.5 * share / np.maximum(seen, 1), 1.0), 10)


def carver_rule(p, ctx, rule: str) -> np.ndarray:
    f = (scalar * x for x, (scalar, _) in zip(RAW[rule](p, ctx), RULES[rule].values()))
    return _forecast_book(p, ctx, _combine(f, MULTIPLIER[rule]), BUFFER, TARGET_VOL)


def carver_trend_carry(p, ctx) -> np.ndarray:
    sd = p.close * _vol(ctx) / np.sqrt(lab.YEAR)
    f = [k * _crossover(p.close, sd, s) for s, k in ((16, 3.75), (32, 2.65), (64, 1.87))]
    f.append(30 * _ema(_raw_carry(p, ctx), 1 / 91))
    return _forecast_book(p, ctx, _combine(f, 1.31, (0.21, 0.08, 0.21, 0.50)), BUFFER, TARGET_VOL)


def carver_system(p, ctx, attenuate: bool) -> np.ndarray:
    affordable = MAX_COST * _mean(_vol(ctx), 365, need=1) / COST  # trades a year
    calm = _calm(ctx) if attenuate else 1.0

    def speeds(rule):
        for x, (scalar, turnover) in zip(RAW[rule](p, ctx), RULES[rule].values()):
            yield np.where(turnover <= affordable, scalar * x * (calm if rule in ATTENUATED else 1.0), np.nan)

    f = _combine((_combine(speeds(rule)) for rule in RULES), MULTIPLIER["system"])
    return _forecast_book(p, ctx, f, BUFFER, TARGET_VOL)


GRID = [("carver_rule", {"rule": r}, carver_rule)
        for r in ("assettrend", "normmom", "relmomentum", "accel", "mrinasset", "skew")] + \
       [("carver_trend_carry", {}, carver_trend_carry),
        ("carver_system", {"attenuate": False}, carver_system), ("carver_system", {"attenuate": True}, carver_system)]
