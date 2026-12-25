"""Formulaic price-volume alphas and how professionals combine them.

Signals: seven of the "101 Formulaic Alphas" (Zura Kakushadze, Wilmott Magazine 2016, arXiv 1601.00991): short formulas
WorldQuant traded in production, each a weak forecast of the next day (or few) of every stock against the others.
"Finding Alphas" (Igor Tulchinsky et al., 2015) is the same firm's book on finding many of them. In my words:
- #6   price-volume divergence: minus the 10-day correlation of a coin's open with its volume. A price that rises
       while the volume shrinks is bought, a rise on growing volume is sold.
- #12  one-day reversal, confirmed by volume: fade today's move if volume rose, follow it if volume fell.
- #19  one-week reversal, larger for past winners: minus the sign of the 7-day move x (1 + rank of the 250-day return).
- #31  slow reversal: rank of the linearly decayed 10-day average of (minus the rank of the 10-day move), plus the rank
       of minus the 3-day move, plus the sign of the 12-day correlation of the usual (20-day) volume with the low.
- #35  sell-off with a crowd: volume high against its own last 32 days, the price low against 16 days, the return low
       against 32 days.
- #82  minus the smaller of (a) the rank of the 14-day decayed average of daily moves of the open, (b) the 13-day
       time-series rank of the decayed 17-day correlation of the open with volume in excess of the sector's.
- #101 one-day momentum: close - open as a share of the day's range.
Chosen before any result, for seven different mechanisms among the formulas that are delay-1 (row t's data, traded
after it), need no vwap (we have none), and still mean something here: a formula that ranks price levels (#3, #4, #13)
needs thousands of stocks between $5 and $500, while fifty coins from $0.00001 to $100,000 never swap ranks in ten
days. I also left out those with ts_argmax, whose direction (days ago or days since the start) the paper leaves open.

Deviations. (1) delta(price, d) in #12, #31 and #82 is the return over d days, not a dollar difference: BTC's
difference is a billion times that of a cheap coin. (2) `volume` is in USDT (the paper: shares). (3) #101 drops the
+0.001 in the divisor, a guard for dollar prices. (4) The industry of #82 is our sector map. (5) Day counts are the
published ones, but 250 days are a trading year for stocks and eight months for coins that trade every day. A coin's
open is its last close, so #101 is just the day's return over the range here: stocks also have the overnight gap.
(6) #12 is a return, and `book` multiplies every score by the coin's volatility, so until TG-71 it was sized by
volatility twice and tilted to the wildest coins. Now it is divided by the volatility before it is standardised. The
other six are ranks, signs, correlations or a share of the day's range: they have no unit, nothing to divide. This
changed the trials 12, equal and ic; their old results stay in the older run reports.

From signal to position: the paper has no rule, so this is Richard Grinold and Ronald Kahn, "Active Portfolio
Management" (1999; Grinold's article is of 1994). Checked against what Kahn published for free: "The Future of
Investment Management" (CFA Institute Research Foundation 2018, pp. 45-52 and 55-56,
https://rpc.cfainstitute.org/-/media/documents/book/rf-publication/2018/future-of-investment-management-kahn.pdf);
only the trim at 3 is not in it. A signal is only a score: standardise it across the coins each day (mean 0, sd 1;
trimmed at 3, their rule for extreme alphas). The forecast return of coin j is
    alpha_j = volatility_j x IC x score_j,
with IC, the information coefficient, the correlation between scores and what followed (returns / volatility). The
best portfolio for the risk it takes, when the coins' own risks are independent, holds (alpha_j - c) / volatility_j^2:
inverse-volatility sizing of the score, with one c that makes longs equal shorts. Gross is 1, traded every day. We use
total, not residual volatility: the book is dollar-neutral, not beta-neutral. Their fundamental law says what to expect:
IR = IC x sqrt(breadth), with breadth the independent bets a year. Where we differ:
- Gross is always 1. Theirs grows with the IC: a weak forecast gets a small book, here only the split changes.
- Breadth is counted as 365 x coins, as if every score were new each day. Kahn's (eq. 4.22) is coins x the rate at which
  the information turns over, -365 x ln(persistence) a year: far less for a slow score. `table` reports the persistence.
- No transfer coefficient (eq. 4.20), the correlation of the book held with the ideal one. The law also takes the IC as
  constant but for sampling error, a daily sd of 1 / sqrt(coins). It usually varies more, so `table` puts mean IC / sd
  of the IC next to the law: Edward Qian and Ronald Hua, "Active Risk and Information Ratio" (Journal of Investment
  Management 2004, https://www.panagora.com/assets/JOIM-Active-Risk-and-Information-Ratio.pdf).
- The book trades all the way to the ideal one every day, whatever that costs, and a score that fades in a day counts
  as much as one that lasts a month. `blend` corrects both, on slower signals.

Combined books ("mega-alphas"): the scores are added up, then sized once, so that opposite trades cancel before they
cost anything. `equal` adds them equally; `ic` weighs each with its mean daily IC so far (an expanding mean of days
already over, at least 60; a negative one makes the formula bet against the alpha).
shortcut: this ignores that the alphas overlap; `blend` also uses the correlation between the scores.

`table` reports IC, persistence, turnover and the break-even cost per side, and measures what netting saves. Data hole
days are cut out of every window. A window with a missing day gives no signal.
"""
import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .. import lab
from ..strategies import ewma_vol

TRIM = 3.0
MIN_IC_DAYS = 60


# The paper's operators. Rows are days, oldest first; every window ends at (and includes) its own row.

def windows(x, d: int) -> np.ndarray:
    """[T x N x d] view of the last d values, oldest first; NaN where the history is shorter."""
    x = np.asarray(x, dtype=float)
    return sliding_window_view(np.vstack([np.full((d - 1, x.shape[1]), np.nan), x]), d, axis=0)


def mean(x, d: int) -> np.ndarray:
    return windows(x, d).mean(axis=-1)


def delay(x, d: int) -> np.ndarray:
    out = np.full(x.shape, np.nan)
    out[d:] = x[:-d]
    return out


def change(price, d: int) -> np.ndarray:
    """The paper's delta(price, d), as a return (deviation 1)."""
    return price / delay(price, d) - 1


def covariance(x, y, d: int) -> np.ndarray:
    return mean(x * y, d) - mean(x, d) * mean(y, d)


def correlation(x, y, d: int) -> np.ndarray:
    """NaN where x or y is constant over the window (up to rounding)."""
    vx, vy = covariance(x, x, d), covariance(y, y, d)
    ok = (vx > 1e-12 * mean(x * x, d)) & (vy > 1e-12 * mean(y * y, d))
    return np.where(ok, covariance(x, y, d) / np.sqrt(np.where(ok, vx * vy, 1.0)), np.nan)


def decay_linear(x, d: int) -> np.ndarray:
    """Weighted mean of the last d days: weight d today, d - 1 yesterday, ..., 1."""
    return windows(x, d) @ (np.arange(1, d + 1) / (d * (d + 1) / 2))


def ts_rank(x, d: int) -> np.ndarray:
    """Percentile of today's value among its own last d days: (k - 0.5) / d, ties share the middle."""
    w, last = windows(x, d), np.asarray(x, dtype=float)[:, :, None]
    r = ((w < last).sum(axis=-1) + (w <= last).sum(axis=-1)) / (2 * d)
    return np.where(np.isnan(w).any(axis=-1), np.nan, r)


def rank(x, mask) -> np.ndarray:
    """Percentile of each coin among the coins that day, like `lab.xs_rank`, but ties share the middle (ranks of ranks
    and signs tie often, and column order must not decide)."""
    out = np.full(x.shape, np.nan)
    for t, ok in enumerate(mask & np.isfinite(x)):
        v = x[t, ok]
        s = np.sort(v)
        out[t, ok] = (np.searchsorted(s, v, "left") + np.searchsorted(s, v, "right")) / (2 * max(len(v), 1))
    return out


# The alphas: f(x) -> [T x N], x = the candle fields, the daily returns `ret`, their volatility `vol`, the universe
# `mask` and the `sector`s.

def alpha6(x):
    return -correlation(x["open"], x["volume"], 10)


def alpha12(x):  # over the volatility: `book` multiplies by it
    return -np.sign(x["volume"] - delay(x["volume"], 1)) * x["ret"] / x["vol"]


def alpha19(x):  # the paper's (close - delay(close, 7)) + delta(close, 7) is twice the same number
    return -np.sign(change(x["close"], 7)) * (1 + rank(mean(x["ret"], 250), x["mask"]))


def alpha31(x):  # rank(rank(rank(.))) = rank(.) and sign(scale(.)) = sign(.)
    slow = decay_linear(-rank(change(x["close"], 10), x["mask"]), 10)
    return (rank(slow, x["mask"]) + rank(-change(x["close"], 3), x["mask"])
            + np.sign(correlation(mean(x["volume"], 20), x["low"], 12)))


def alpha35(x):
    return (ts_rank(x["volume"], 32) * (1 - ts_rank(x["close"] + x["high"] - x["low"], 16))
            * (1 - ts_rank(x["ret"], 32)))


def alpha82(x):  # the paper's fractional day counts are rounded down, as it says
    excess = lab.neutralize(x["volume"], x["mask"], x["sector"])
    return -np.minimum(rank(decay_linear(change(x["open"], 1), 14), x["mask"]),
                       ts_rank(decay_linear(correlation(excess, x["open"], 17), 6), 13))


def alpha101(x):
    return (x["close"] - x["open"]) / (x["high"] - x["low"])


ALPHAS = {6: alpha6, 12: alpha12, 19: alpha19, 31: alpha31, 35: alpha35, 82: alpha82, 101: alpha101}


# Grinold and Kahn: from scores to a book.

def ic(score, outcome) -> np.ndarray:
    """[T] correlation, across the coins of each day, between the scores and the outcomes; NaN without 3 coins."""
    ok = np.isfinite(score) & np.isfinite(outcome)
    z = lab.xs_zscore(score, ok) * lab.xs_zscore(outcome, ok)
    n = np.isfinite(z).sum(axis=1)
    return np.where(n > 0, np.nansum(z, axis=1) / np.maximum(n, 1), np.nan)


def so_far(daily) -> np.ndarray:
    """[T] mean of the finite values up to each row; 0 before `MIN_IC_DAYS` of them."""
    n = np.cumsum(np.isfinite(daily))
    return np.where(n >= MIN_IC_DAYS, np.nancumsum(daily) / np.maximum(n, 1), 0.0)


def past_ic(score, ret, vol, days: int = 1) -> np.ndarray:
    """[T] mean of the ICs known at each row: score of day s against the return to day s + `days`, s + `days` <= t; 0
    before `MIN_IC_DAYS` of them. A coin that is delisted on the way earns nothing more."""
    ahead = windows(np.nan_to_num(ret), days).sum(axis=-1)[days:]
    ahead = np.where(np.isfinite(ret[1:len(ret) - days + 1]), ahead, np.nan)
    return np.r_[np.zeros(days), so_far(ic(score[:-days], ahead / vol[:-days]))]


def persistence(score) -> np.ndarray:
    """[T] slope of today's scores on yesterday's, over all coins and days up to each row (Kahn's eq. 4.21: 1 minus the
    share of the information that is lost in a day)."""
    now, before = score[1:], score[:-1]
    ok = np.isfinite(now) & np.isfinite(before)
    xy, xx = (np.cumsum(np.where(ok, v * before, 0.0).sum(axis=1)) for v in (now, before))
    return np.r_[np.nan, np.divide(xy, xx, out=np.full(len(xx), np.nan), where=xx > 0)]


def book(score, vol, mask) -> np.ndarray:
    """The dollar-neutral mean-variance weights of alpha = vol x score with independent risks, scaled to gross 1."""
    ok = mask & np.isfinite(score) & (vol > 0)
    a, b = (np.where(ok, v, 0.0) for v in (score / vol, vol ** -2.0))
    w = a - b * a.sum(axis=1, keepdims=True) / b.sum(axis=1, keepdims=True)
    gross = np.abs(w).sum(axis=1, keepdims=True)
    return np.where(gross > 1e-12, w / np.where(gross > 0, gross, 1), 0.0)


def _data(p, ctx) -> dict:
    """Everything the module needs, computed once, without the hole days: scores of every alpha and the two sums."""
    if "alphas" not in ctx:
        live = ~p.hole
        x = {f: v[live] for f, v in ctx["ohlcv"].items()}
        ret, vol = ctx["r"][live], ewma_vol(ctx["r"])[live]
        x |= {"ret": change(x["close"], 1), "vol": vol, "mask": p.universe[live], "sector": p.sector}
        s = {k: np.clip(lab.xs_zscore(f(x), x["mask"]), -TRIM, TRIM) for k, f in ALPHAS.items()}
        known = np.any([np.isfinite(v) for v in s.values()], axis=0)
        total = lambda c: np.where(known, sum(c[k] * np.nan_to_num(s[k]) for k in s), np.nan)  # noqa: E731
        ics = {k: past_ic(s[k], ret, vol)[:, None] for k in s}
        ctx["alphas"] = {"live": live, "vol": vol, "ic": ics,
                         "score": {**s, "equal": total(dict.fromkeys(s, 1.0)), "ic": total(ics)}}
    return ctx["alphas"]


def trade(p, ctx, alpha) -> np.ndarray:
    """The book of one alpha (its number in the paper) or of a sum of all seven ("equal" or "ic")."""
    with np.errstate(divide="ignore", invalid="ignore"):
        d = _data(p, ctx)
        w = np.zeros(p.close.shape)
        w[d["live"]] = book(d["score"][alpha], d["vol"], p.universe[d["live"]])
    return w


GRID = [("alpha101", {"alpha": k}, trade) for k in ALPHAS] + \
       [("mega_alpha", {"alpha": k}, trade) for k in ("equal", "ic")]


def table(p, ctx, start: int = 0, **cost) -> dict:
    """Per trial from row `start`: mean daily IC against what the book could earn (fill to fill) and its t-statistic,
    turnover per day, the break-even cost in bps per side (profit after funding / dollars traded), the Sharpe before
    costs, the one the fundamental law predicts (`law_sharpe`) and mean IC / sd of the IC for a year (`ic_sharpe`), the
    share of a score that is left after a day (`persistence`) and the days until half of it is gone. `separate`: the
    seven alphas in seven accounts of equal size; `netted`: the same positions summed in one account, which earns the
    same before costs but trades only the differences. `correlation`: the mean pairwise correlation of the seven books'
    returns before costs."""
    bps = lambda pnl, traded: float(pnl.sum() / traded.sum() * 1e4)  # noqa: E731
    run = lambda w: lab.evaluate(p, w, start=start, R=ctx["R"], **cost)  # noqa: E731
    rows, res, w = {}, {}, {}
    for _, params, fn in GRID:
        k = params["alpha"]
        w[k] = fn(p, ctx, **params)
        res[k] = r = run(w[k])
        d = _data(p, ctx)
        keep = np.flatnonzero(d["live"]) >= start
        s = d["score"][k][keep]
        with np.errstate(divide="ignore", invalid="ignore"):
            daily = ic(s, (ctx["R"][d["live"]] / d["vol"])[keep])
        daily = daily[np.isfinite(daily)]
        breadth = lab.YEAR * np.isfinite(s).sum(axis=1).mean()
        left = float(persistence(s)[-1])
        rows[k] = {"ic": float(daily.mean()), "t": float(daily.mean() / daily.std(ddof=1) * math.sqrt(len(daily))),
                   "turnover_per_day": float(r["turnover"].mean()),
                   "break_even_bps": bps(r["before_costs"], r["turnover"]),
                   "sharpe": r["metrics"]["sharpe"], "sharpe_before_costs": r["metrics"]["sharpe_before_costs"],
                   "law_sharpe": float(daily.mean() * math.sqrt(breadth)),
                   "ic_sharpe": float(daily.mean() / daily.std(ddof=1) * math.sqrt(lab.YEAR)),
                   "persistence": left, "half_life_days": math.log(0.5) / math.log(left) if 0 < left < 1 else math.nan}
    apart = {f: np.mean([res[k][f] for k in ALPHAS], axis=0) for f in ("before_costs", "turnover")}
    netted = run(np.mean([w[k] for k in ALPHAS], axis=0))
    corr = np.corrcoef([res[k]["before_costs"] for k in ALPHAS])
    return {"rows": rows, "correlation": float(corr[np.triu_indices(len(corr), 1)].mean()),
            **{name: {"turnover_per_day": float(r["turnover"].mean()),
                      "break_even_bps": bps(r["before_costs"], r["turnover"])}
               for name, r in (("separate", apart), ("netted", netted))}}
