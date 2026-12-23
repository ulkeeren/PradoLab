"""The cross-sectional anomalies of the stock literature, on coins: which trait of the last weeks or year ranks the
next?

Refined momentum
- `high52`: George & Hwang, "The 52-Week High and Momentum Investing" (2004). Rank on price / highest close of the last
  year; long the coins nearest to their high, short the farthest. The paper takes the top and bottom 30%.
- `residual_momentum`: Blitz, Huij & Martens, "Residual Momentum" (2011). Momentum of the part of the return that the
  market does not explain: the mean of r - beta x BTC from 12 months to 1 month ago, divided by its sd. The paper has
  three factors and fits them on 36 months; we have BTC and the 11 months themselves, so the fitted constant stays in
  the residual (without it the mean would be 0 by construction).
- `frog_in_pan`: Da, Gurun & Warachka, "Frog in the Pan" (2014). Investors miss news that comes in small pieces, so
  momentum is stronger after many small moves than after one jump. ID = sign(PRET) x (% down days - % up days) over the
  12-1 month return PRET. Winners and losers are thirds, then the half with the lowest ID of each is held (the paper:
  fifths twice).
- `momentum_vol_target`: Barroso & Santa-Clara, "Momentum Has Its Moments" (2015). A momentum book times 12% / (its own
  realised volatility over the last six months).
- `momentum_dynamic`: Daniel & Moskowitz, "Momentum Crashes" (2016). Momentum crashes when a market that fell a lot
  rebounds. Weight = c x mean / variance of the momentum book: the variance is that of the last six months, the mean
  comes from regressing its returns on I x (market variance of six months), I = 1 if the market lost over 24 months. It
  may turn negative. Everything is fitted each week on the weeks so far (26 at least), and so is c, which gives those
  weeks 12% volatility. The paper also uses a GJR-GARCH forecast and picks c on the full sample. Bitcoin's first 24
  months in the panel end in 2022: until then I = 0.
  Both overlays act on `strategies.xsmom` with a 28-day lookback: Liu, Tsyvinski & Wu, "Common Risk Factors in
  Cryptocurrency" (2022) find crypto momentum at 1 to 4 weeks only, and that book is a trial of its own to compare with.
- `trend_factor`: Han, Zhou & Zhu, "A Trend Factor" (2016). Every week the coins' last weekly returns are regressed on
  what their moving averages / price were a week before; the forecast is the mean slope of the last year times today's
  averages. Lags 3 to 200 days (the paper goes on to 1000: too long for coins) and at least 26 weekly regressions.
- `acceleration`: Gettleman & Marks, "Acceleration Strategies" (2005). The change in the 6-month return since a month
  ago.

Groups, and who follows whom
- `sector_momentum`: Moskowitz & Grinblatt, "Do Industries Explain Momentum?" (1999). Rank the sectors on their 6-month
  return, long all coins of the best 30% of sectors, short those of the worst (the paper: 3 of 20 industries).
- `factor_momentum`: Ehsani & Linnainmaa, "Factor Momentum and the Momentum Factor" (2022). Hold every factor that made
  money over the last year and the reverse of every one that lost. The factors are seven books of `factors.py`, equally
  weighted.
- `btc_lead`: the lagged market beta of Hou & Moskowitz, "Market Frictions, Price Delay" (2005). Over a year each coin's
  return is regressed on BTC's of the same day and of the day before; the second slope x today's BTC return is the
  forecast. Traded daily, since the delay is a day; the paper is weekly and uses delay as a trait, the forecast is ours.
- `sector_lead`: Lo & MacKinlay, "When Are Contrarian Profits Due to Stock Market Overreaction?" (1990); Hou, "Industry
  Information Diffusion and the Lead-Lag Effect" (2007): last week's return of an industry's big firms leads its small
  ones. Big = the 30% of a sector's coins with the most dollars traded in 30 days (no market values here). Long the
  other coins of the 30% of sectors whose leaders did best, short those of the worst.

Shape of the returns
- `skewness`: Amaya, Christoffersen, Jacobs & Vasquez, "Does Realized Skewness Predict the Cross-Section of Equity
  Returns?" (2015). sqrt(n) x sum r^3 / (sum r^2)^1.5; long the lowest. Theirs is of 5-minute returns averaged over a
  week, ours of the daily returns of 30 days. Their kurtosis was not robust and is left out.
- `downside_beta`: Ang, Chen & Xing, "Downside Risk" (2006). The beta on the days when BTC did worse than its mean of
  the year. We rank on that beta minus the plain one, the paper's relative downside beta: the plain part is `bab`
  reversed. Long the highest: they are paid for falling with the market.
- `coskewness`: Harvey & Siddique, "Conditional Skewness in Asset Pricing Tests" (2000). E[e m^2] / (sd(e) var(m)), e
  the residual on the market and m its demeaned return. Long the lowest. A year of days here, 60 months there.
- `salience`: Cosemans & Frehen, "Salience Theory and Stock Prices" (2021). A day stands out by |r - market| / (|r| +
  |market| + 0.1), the market being the coins' mean; the k-th most salient of the last 30 days weighs 0.7^k. ST =
  salience-weighted mean return - plain mean. Buyers overpay for coins with salient gains: long the lowest.

Volume
- `volume_premium`: Gervais, Kaniel & Mingelgrin, "The High-Volume Return Premium" (2001), their weekly sample. Long the
  coins whose last week had the highest volume of ten weeks, short those with the lowest, each held 4 weeks (their 20
  trading days) without a change: the book is the mean of the last four weekly books. No book in a week when a side is
  empty.
- `abnormal_turnover`: Liu, Stambaugh & Yuan, "Size and Value in China" (2019). Coins traded a day over the last month /
  over the last year. Heavy trading is optimism: long the lowest, short the highest.
- `order_flow`: Chordia & Subrahmanyam, "Order Imbalance and Individual Stock Returns" (2004). (Bought by takers - sold
  by takers) / volume; pressure goes on for a while: long the highest. They use one day, we a week.

Left out: the size factor of Liu, Tsyvinski & Wu needs market values, their volume traits rank like `illiquidity` in
`factors.py`, and their momentum is `strategies.xsmom`.

Common to all: long the top fifth, short the bottom fifth, equal weights, gross 1, rebuilt every 7 days (`btc_lead`:
every day), like `xsmom`. The papers rebalance monthly or weekly, mostly hold thirds or tenths, and often weigh by
market value. Months are 30 days and years 365, since crypto trades every day; a trait needs 80% of its window, a book
MIN_NAMES coins.
"""
import math

import numpy as np

from .. import lab
from ..strategies import _logc, _past, xsmom
from .factors import MIN_NAMES, MOM, VALUE, _fifths, _mean, bab, carry, illiquidity, ivol, max_lottery, momentum, value
from .regimes import book_returns

STEP = 7
HALF_YEAR = 182
MAX_GROSS = 5.0
LAGS = (3, 5, 10, 20, 50, 100, 200)
FACTORS = ((carry, {"days": 30}), (bab, {"days": 365}), (ivol, {"days": 30}), (max_lottery, {"days": 30}),
           (illiquidity, {"days": 365}), (value, VALUE), (momentum, MOM))


def _weekly(x, p) -> np.ndarray:
    return lab.every(_fifths(x, p), STEP)


def _lag(x, n: int) -> np.ndarray:
    return np.concatenate([np.full((min(n, len(x)), *x.shape[1:]), np.nan), x[:-n]])


def _by_week(p, x, days: int, stat, m=None) -> np.ndarray:
    """[T x N] `stat(window [days x n], m of these days)` on the trading rows, for the coins of the universe with 80% of
    the window; NaN elsewhere."""
    out = np.full(p.close.shape, np.nan)
    for t in range(0, len(x), STEP):
        if t + 1 >= days:
            w = x[t + 1 - days:t + 1]
            j = np.flatnonzero(p.universe[t] & (np.isfinite(w).sum(axis=0) >= 0.8 * days))
            if len(j):
                out[t, j] = stat(w[:, j], None if m is None else np.nan_to_num(m[t + 1 - days:t + 1]))
    return out


# --- traits of a window: r [days x n] may hold NaN (not listed yet), m [days] may not

def _line(r, m):
    """Slope of each column on m, the residuals with the constant left in, and those without it (NaN for BTC on BTC)."""
    x = np.where(np.isfinite(r), m[:, None], np.nan)
    x = x - np.nanmean(x, axis=0)
    slope = np.nansum(x * r, axis=0) / np.nansum(x * x, axis=0)
    e = r - slope * m[:, None]
    left = np.nanvar(e, axis=0) > 1e-9 * np.nanvar(r, axis=0)
    return slope, np.where(left, e, np.nan), np.where(left, e - np.nanmean(e, axis=0), np.nan)


def residual_score(r, m, skip: int = 30):
    e = _line(r[:-skip], m[:-skip])[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        n = np.isfinite(e).sum(axis=0)
        mean = np.nansum(e, axis=0) / np.where(n, n, np.nan)
        return mean / np.sqrt(np.nansum((e - mean) ** 2, axis=0) / n)


def down_minus_up(r, m=None, skip: int = 30):
    """Share of days with a loss minus the share with a gain."""
    return -np.nansum(np.sign(r[:-skip]), axis=0) / np.isfinite(r[:-skip]).sum(axis=0)


def realized_skew(r, m=None):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(np.isfinite(r).sum(axis=0)) * np.nansum(r ** 3, axis=0) / np.nansum(r ** 2, axis=0) ** 1.5


def relative_downside_beta(r, m):
    low = m < m.mean()
    return _line(r[low], m[low])[0] - _line(r, m)[0]


def coskew(r, m):
    e, m2 = _line(r, m)[2], ((m - m.mean()) ** 2)[:, None]
    ok = np.isfinite(e)
    n = np.where(ok.any(axis=0), ok.sum(axis=0), np.nan)
    return (np.nansum(e * m2, axis=0) / n) / (np.sqrt(np.nansum(e ** 2, axis=0) / n) * (ok * m2).sum(axis=0) / n)


def salience_value(r, m, theta: float = 0.1, delta: float = 0.7):
    stands_out = np.abs(r - m[:, None]) / (np.abs(r) + np.abs(m)[:, None] + theta)
    rank = np.argsort(np.argsort(-stands_out, axis=0, kind="stable"), axis=0, kind="stable")  # NaN comes last
    weight = np.where(np.isfinite(r), delta ** rank, 0.0)
    return np.nansum(weight * r, axis=0) / weight.sum(axis=0) - np.nanmean(r, axis=0)


def volume_extreme(v, m=None):
    """+1 where the last of the ten weeks has the highest volume, -1 where it has the lowest, else 0."""
    week = np.nan_to_num(v).reshape(10, -1, v.shape[1]).sum(axis=1)  # a NaN day had no trades
    return (week[-1] > week[:-1].max(axis=0)) * 1.0 - (week[-1] < week[:-1].min(axis=0))


# --- refined momentum

def high52(p, ctx, days: int):
    return _weekly(_by_week(p, p.close, days, lambda c, m: c[-1] / np.nanmax(c, axis=0)), p)


def residual_momentum(p, ctx, days: int):
    return _weekly(_by_week(p, ctx["r"], days, residual_score, ctx["market"]), p)


def continuous_book(pret, discrete, n_groups: int = 3) -> np.ndarray:
    """One row: from the best and the worst third by `pret`, the half with the lowest ID = sign(pret) x `discrete`."""
    w, ok = np.zeros(len(pret)), np.flatnonzero(np.isfinite(pret) & np.isfinite(discrete))
    if len(ok) >= MIN_NAMES:
        order, n = ok[np.argsort(pret[ok], kind="stable")], len(ok) // n_groups
        for side, j in ((0.5, order[-n:]), (-0.5, order[:n])):
            keep = j[np.argsort((np.sign(pret) * discrete)[j], kind="stable")][:max(1, n // 2)]
            w[keep] = side / len(keep)
    return w


def frog_in_pan(p, ctx, days: int):
    pret, discrete = _past(_logc(p), days, 30), _by_week(p, ctx["r"], days, down_minus_up)
    return lab.every(np.array([continuous_book(a, b) for a, b in zip(pret, discrete)]), STEP)


def held(p, w) -> np.ndarray:
    """The last book traded, on every row (its weights kept constant instead of drifting)."""
    traded = ~np.isnan(w).all(axis=1) & ~p.hole
    return np.nan_to_num(w[np.maximum.accumulate(np.where(traded, np.arange(len(w)), 0))]) * p.universe


def _momentum(p, ctx, lookback: int):
    """The momentum book, its daily returns and the mean square of the last six months of them."""
    w = xsmom(p, ctx, lookback=lookback)
    r = book_returns(p, ctx, held(p, w))
    return w, r, _mean(r[:, None] ** 2, HALF_YEAR)[:, 0]


def momentum_vol_target(p, ctx, lookback: int, target: float):
    w, _, var = _momentum(p, ctx, lookback)
    return w * np.nan_to_num(np.minimum(target / np.sqrt(var * lab.YEAR), MAX_GROSS))[:, None]


def dynamic_scale(r, var, panic, target: float, min_weeks: int = 26) -> np.ndarray:
    """[K] Daniel & Moskowitz' weight for each week, from r[k] = the book's return in the week AFTER decision k, its
    variance and the panic variable known at decision k. Only weeks that are over, r[:k], are used for week k."""
    x, scale = np.column_stack([np.ones(len(r)), panic]), np.zeros(len(r))
    for k in range(len(r)):
        past = np.flatnonzero(np.isfinite(var[:k]))
        if len(past) < min_weeks or not np.isfinite(var[k]):
            continue
        slope = np.linalg.lstsq(x[past], r[past], rcond=None)[0]  # no panic yet: that slope is 0
        sd = (x[past] @ slope / var[past] * r[past]).std()
        scale[k] = target / (sd * math.sqrt(lab.YEAR / STEP)) * (x[k] @ slope) / var[k] if sd > 0 else 0.0
    return np.clip(scale, -MAX_GROSS, MAX_GROSS)


def momentum_dynamic(p, ctx, lookback: int, target: float, bear_days: int):
    w, r, var = _momentum(p, ctx, lookback)
    level = np.cumsum(np.log1p(np.nan_to_num(ctx["market"])))
    bear = np.nan_to_num(level - _lag(level, bear_days)) < 0
    panic = np.where(bear, _mean(ctx["market"][:, None] ** 2, HALF_YEAR)[:, 0], 0.0)
    rows, total = np.arange(0, len(w), STEP), np.cumsum(np.nan_to_num(r))
    week = np.append(np.diff(total[rows]), np.nan)  # the last week is not over
    scale = np.zeros(len(w))
    scale[rows] = dynamic_scale(week, var[rows], panic[rows], target)
    return w * scale[:, None]


def trend_forecast(p, lags=LAGS, weeks: int = 52, min_weeks: int = 26) -> np.ndarray:
    ma = np.stack([_mean(p.close, n, need=n) / p.close for n in lags], axis=-1)  # [T x N x lags]
    ready = p.universe & np.isfinite(ma).all(axis=-1)
    out, slopes = np.full(p.close.shape, np.nan), []
    for t in range(STEP, len(ma), STEP):
        y = p.close[t] / p.close[t - STEP] - 1
        j = np.flatnonzero(ready[t - STEP] & np.isfinite(y))
        if len(j) >= max(MIN_NAMES, len(lags) + 2):
            x = np.column_stack([np.ones(len(j)), ma[t - STEP, j]])
            slopes.append((t, np.linalg.lstsq(x, y[j], rcond=None)[0][1:]))
        recent = [b for s, b in slopes[-weeks:] if s > t - weeks * STEP]
        if len(recent) >= min_weeks:
            out[t] = np.where(ready[t], ma[t] @ np.mean(recent, axis=0), np.nan)
    return out


def trend_factor(p, ctx, weeks: int):
    return _weekly(trend_forecast(p, weeks=weeks), p)


def acceleration(p, ctx, lookback: int, change: int):
    past = _past(_logc(p), lookback)
    return _weekly(past - _lag(past, change), p)


# --- groups, and who follows whom

def sector_book(p, score, size=None, q: float = 0.3, min_coins: int = 3) -> np.ndarray:
    """Weekly: long the coins of the best `q` of the sectors, short the worst; every sector has the same weight. A
    sector's score is the mean of its coins; with `size`, that of its largest 30%, and only the others are held."""
    w, sector = np.zeros(score.shape), np.array(p.sector)
    ok = p.universe & np.isfinite(score) & (True if size is None else np.isfinite(size))
    for t in range(0, len(w), STEP):
        groups = []
        for s in np.unique(sector[ok[t]]):
            j = np.flatnonzero(ok[t] & (sector == s))
            if len(j) < min_coins:
                continue
            lead = hold = j
            if size is not None:
                j, n = j[np.argsort(-size[t, j], kind="stable")], max(1, round(0.3 * len(j)))
                lead, hold = j[:n], j[n:]
            groups.append((score[t, lead].mean(), hold))
        groups.sort(key=lambda g: g[0])
        n = max(1, int(q * len(groups)))
        if len(groups) >= 2:
            for side, some in ((0.5, groups[-n:]), (-0.5, groups[:n])):
                for _, hold in some:
                    w[t, hold] = side / n / len(hold)
    return lab.every(w, STEP)


def sector_momentum(p, ctx, lookback: int):
    return sector_book(p, np.expm1(_past(_logc(p), lookback)))


def sector_lead(p, ctx, lookback: int):
    return sector_book(p, np.expm1(_past(_logc(p), lookback)), size=_mean(ctx["ohlcv"]["volume"], 30))


def factor_momentum(p, ctx, days: int):
    total, n = np.zeros(p.close.shape), np.zeros((len(p.day), 1))
    for fn, params in FACTORS:
        w = held(p, fn(p, ctx, **params))
        side = np.sign(_mean(book_returns(p, ctx, w)[:, None], days))
        total += np.nan_to_num(side) * w
        n += np.isfinite(side)
    return lab.every(total / np.maximum(n, 1), STEP)


def lagged_beta(r, m, days: int) -> np.ndarray:
    """[T x N] slope on yesterday's market return when today's is in the regression too."""
    m, before = np.broadcast_to(m[:, None], r.shape), np.broadcast_to(_lag(m, 1)[:, None], r.shape)
    ok = np.isfinite(r) & np.isfinite(m) & np.isfinite(before)
    y, a, b = (np.where(ok, x, np.nan) for x in (r, m, before))
    cov = lambda u, v: _mean(u * v, days) - _mean(u, days) * _mean(v, days)  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        return (cov(b, y) * cov(a, a) - cov(a, y) * cov(a, b)) / (cov(a, a) * cov(b, b) - cov(a, b) ** 2)


def btc_lead(p, ctx, days: int):
    return _fifths(lagged_beta(ctx["r"], ctx["market"], days) * ctx["market"][:, None], p)


# --- shape of the returns

def skewness(p, ctx, days: int):
    return _weekly(-_by_week(p, ctx["r"], days, realized_skew), p)


def downside_beta(p, ctx, days: int):
    return _weekly(_by_week(p, ctx["r"], days, relative_downside_beta, ctx["market"]), p)


def coskewness(p, ctx, days: int):
    return _weekly(-_by_week(p, ctx["r"], days, coskew, ctx["market"]), p)


def salience(p, ctx, days: int):
    ok = p.universe & np.isfinite(ctx["r"])
    market = np.where(ok, ctx["r"], 0.0).sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
    return _weekly(-_by_week(p, ctx["r"], days, salience_value, market), p)


# --- volume

def volume_premium(p, ctx, hold_weeks: int):
    side = _by_week(p, ctx["ohlcv"]["volume"], 10 * STEP, volume_extreme)
    up, down = side == 1, side == -1
    n_up, n_down = (x.sum(axis=1, keepdims=True) for x in (up, down))
    one = np.where((n_up > 0) & (n_down > 0), up / np.maximum(n_up, 1) / 2 - down / np.maximum(n_down, 1) / 2, 0.0)
    w = sum(np.nan_to_num(_lag(one, k * STEP)) if k else one for k in range(hold_weeks)) / hold_weeks
    return lab.every(w * p.universe, STEP)


def abnormal_turnover(p, ctx, short: int, long: int):
    coins = ctx["ohlcv"]["volume"] / ctx["ohlcv"]["close"]
    return _weekly(-_mean(coins, short) / _mean(coins, long), p)


def order_flow(p, ctx, days: int):
    x = ctx["ohlcv"]
    return _weekly(2 * _mean(x["taker_buy"], days) / _mean(x["volume"], days) - 1, p)


GRID = [("high52", {"days": 365}, high52),
        ("residual_momentum", {"days": 365}, residual_momentum),
        ("frog_in_pan", {"days": 365}, frog_in_pan),
        ("momentum_vol_target", {"lookback": 28, "target": 0.12}, momentum_vol_target),
        ("momentum_dynamic", {"lookback": 28, "target": 0.12, "bear_days": 730}, momentum_dynamic),
        ("trend_factor", {"weeks": 52}, trend_factor),
        ("acceleration", {"lookback": 182, "change": 30}, acceleration),
        ("sector_momentum", {"lookback": 182}, sector_momentum),
        ("factor_momentum", {"days": 365}, factor_momentum),
        ("btc_lead", {"days": 365}, btc_lead),
        ("sector_lead", {"lookback": 7}, sector_lead),
        ("skewness", {"days": 30}, skewness),
        ("downside_beta", {"days": 365}, downside_beta),
        ("coskewness", {"days": 365}, coskewness),
        ("salience", {"days": 30}, salience),
        ("volume_premium", {"hold_weeks": 4}, volume_premium),
        ("abnormal_turnover", {"short": 30, "long": 365}, abnormal_turnover),
        ("order_flow", {"days": 7}, order_flow)]
