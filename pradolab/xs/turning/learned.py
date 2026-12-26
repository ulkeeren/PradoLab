"""Models that learn a market's phases from labels set afterwards, and say for tomorrow how likely the bullish one is (TG-76).

The trap of all of them: a label looks back. A model that is fitted before a row may only be taught what the closes before
that row had settled. So each fit makes its labels anew from the closes before it, and never sees a later one. Fits happen on
the first open day of a half-year or a year. XGBoost on two threads, with a fixed seed: the same data give the same trees.

`shu_ml`: Shu, Yu & Mulvey, "Dynamic Asset Allocation with Asset-Specific Regime Forecasts" (2024). A jump model splits the
last 11 years of ONE market into a bullish and a bearish state, XGBoost at its default settings learns tomorrow's state from
the market's own returns, Treasury yields and US stocks, twice a year; bullish above 0.5. The penalty for a change of state and
the smoothing of the probability are those with the best net Sharpe ratio of holding the market or cash in the 5 years before.
Ours: short in the bearish state instead of cash; both choices at each fit, from 4 penalties and their 4 half-lives, a penalty
of 10 and 4 days until a year of forecasts exists; a first fit after 750 days, because our coins have no 16 years; own
features clipped at 3 standard deviations for the labels; 5 starts of the jump model; the volatility of US stocks in the
place of the VIX; the 5-year Treasury as "the bond"; the other markets' numbers a day late; currencies labelled without the
downside deviations, as the paper does for bonds and gold. Before August 1971 the 10-year yield is the curve drawn on beyond
its last bond.
`shu_ml_own`: the same without the yields and US stocks, to see what other markets add.

`pooled` (ours; learning from many markets at once: Wood, Kessler, Roberts & Zohren, "Few-Shot Learning Patterns in Financial
Time-Series for Trend-Following Strategies", 2023): ONE model for all markets, fitted each January on every fifth day of all
the years before. Label: the sign of the phase that the next day belonged to (phases.swings), only of phases whose END was
confirmed by then, with thresholds from the volatility up to then. Every kind of market weighs the same. The answer is
2p - 1, so an unsure model holds little.
`pooled_own`: one model for each kind of market, without the columns about other markets.
"""
import math
from itertools import accumulate
from types import SimpleNamespace

import numpy as np

from .. import phases
from ..classics.factors import _mean, _sd_corr
from ..classics.trend import _ema
from ..markets import YEAR_MS, phases_of, zero
from ..panel import DAY_MS
from ..turns import Method, closes_of, volatility

PENALTIES, HALF_LIVES, PLAIN = (3.0, 10.0, 30.0, 100.0), (0, 2, 4, 8), 2 * 4 + 1  # PLAIN: 4 days, penalty 10
WARM, FIRST, COST = 60, 750, 5e-4
KINDS = ("stocks", "bonds", "currencies", "gold", "coins")
TREES = {"grow_policy": "lossguide", "max_leaves": 15, "max_depth": 0, "eta": 0.03, "colsample_bytree": 0.5,
         "min_child_weight": 25}  # about 100 of our rows in a leaf, 500 days


# --- shared ----------------------------------------------------------------------------------------------------------

def _fits(day, months: int) -> list[int]:
    """The first row of each new half-year (6 months) or year (12) of the calendar."""
    part = (day // DAY_MS - 1).astype("datetime64[D]").astype("datetime64[M]").astype(int) // months
    return (np.flatnonzero(np.diff(part)) + 1).tolist()


def _learn(X, y, new, rounds: int = 100, weight=None, **settings) -> np.ndarray:
    """The probability of y = 1 for the rows `new`; the only answer if `y` has only one."""
    if y.min() == y.max():
        return np.full(len(new), float(y[0]))
    import xgboost as xgb
    model = xgb.train({"objective": "binary:logistic", "tree_method": "hist", "seed": 7, "nthread": 2, **settings},
                      xgb.DMatrix(X, y, weight=weight), rounds)
    return model.predict(xgb.DMatrix(new))


def _yesterday(x) -> np.ndarray:
    """[T x K] the last known value of each column on the row before."""
    at = np.maximum.accumulate(np.where(np.isfinite(x), np.arange(len(x))[:, None], 0), axis=0)
    return np.vstack([np.full((1, x.shape[1]), np.nan), np.take_along_axis(x, at, axis=0)[:-1]])


def _decay(x, half_life: float) -> np.ndarray:
    return _ema(x, 1 - 0.5 ** (1 / half_life))


# --- Shu, Yu & Mulvey ------------------------------------------------------------------------------------------------

def _own(r) -> np.ndarray:
    """[n x 8] log downside deviation (half-lives 5 and 21), mean return and Sortino ratio (5, 10 and 21)."""
    parts = [_decay(np.column_stack([r, np.minimum(r, 0) ** 2]), h) for h in (5, 10, 21)]
    mean = np.column_stack([p[:, 0] for p in parts])
    down = np.maximum(np.sqrt(np.column_stack([p[:, 1] for p in parts])), 1e-6)
    return np.column_stack([np.log(down[:, [0, 2]]), mean, mean / down])


def _around(m) -> np.ndarray:
    """[T x 5] change of the 2-year yield (half-life 21), slope from 2 to 10 years (10) and its change (21), log change of the
    volatility of US stocks (63), correlation of US stocks and the 5-year bond over a year; as known a row before."""
    out, names = np.full((len(m.day), 5), np.nan), m.name.tolist()
    step = lambda x: np.diff(x, prepend=np.nan)  # noqa: E731
    at = np.flatnonzero(np.isfinite(m.curve[:, 0]))
    two, slope = zero(m.curve[at], 2), zero(m.curve[at], 10) - zero(m.curve[at], 2)
    out[at, 0] = _decay(step(two)[:, None], 21)[:, 0]
    out[at, 1] = _decay(slope[:, None], 10)[:, 0]
    out[at, 2] = _decay(step(slope)[:, None], 21)[:, 0]
    stocks, bond = m.r[:, names.index("US stocks")], m.r[:, names.index("5-year bond")]
    at = np.flatnonzero(np.isfinite(stocks))
    out[at, 3] = _decay(step(np.log(volatility(stocks[at], com=10)))[:, None], 63)[:, 0]
    at = np.flatnonzero(np.isfinite(stocks) & np.isfinite(bond))
    out[at, 4] = _sd_corr(bond[at, None], stocks[at], 252)[2][:, 0]
    return _yesterday(out)


def _states(X, penalty: float, starts: int = 5) -> np.ndarray:
    """[n] 0 or 1, what phases.fit_jumps finds for two states. `v`, how much worse state 0 is than state 1 at each row, is all
    that two states need, so this is ten times as fast; where |v| passes the penalty, the state is settled."""
    rng, best, least, rows = np.random.default_rng(0), None, math.inf, np.arange(len(X))
    for _ in range(starts):
        a = X[rng.integers(len(X))]
        d = ((X - a) ** 2).sum(axis=1)
        centres, cost, path = np.stack([a, X[rng.choice(len(X), p=d / d.sum())]]), math.inf, None
        while True:
            loss = phases._loss(X, centres)
            v = np.array(list(accumulate((loss[:, 0] - loss[:, 1]).tolist(),
                                         lambda d, x: (penalty if d > penalty else -penalty if d < -penalty else d) + x)))
            sure = np.flatnonzero(np.r_[np.abs(v[:-1]) > penalty, True])
            new = (v[sure] > 0)[np.searchsorted(sure, rows)].astype(int)
            now = loss[rows, new].sum() + penalty * np.count_nonzero(np.diff(new))
            if cost - now <= 1e-8:
                break
            cost, path = now, new
            centres = np.array([X[path == j].mean(axis=0) if (path == j).any() else centres[j] for j in (0, 1)])
        if cost < least:
            best, least = path, cost
    return best


def _forecasts(F, X, r, day, fits) -> np.ndarray:
    """[n x penalties] the probability that the next day is bullish; `F` makes the labels, `X` learns them."""
    out = np.full((len(r), len(PENALTIES)), np.nan)
    for a, b in zip(fits, fits[1:] + [len(r)]):
        first = max(WARM, int(np.searchsorted(day, day[a] - 11 * YEAR_MS)))
        past, earned = F[first:a], r[first:a]
        z = np.clip((past - past.mean(axis=0)) / past.std(axis=0), -3, 3)
        for k, penalty in enumerate(PENALTIES):
            state = _states(z, penalty)
            bull = (state == (earned[state == 1].sum() > earned[state == 0].sum())).astype(float)
            out[a:b, k] = _learn(X[first:a - 1], bull[1:], X[a:b])
    return out


def _shu(m, others: bool) -> np.ndarray:
    out, around = np.full(m.r.shape, np.nan), _around(m) if others else None
    for i, kind in enumerate(m.kind):
        rows = np.flatnonzero(np.isfinite(m.r[:, i]))
        r, day = m.r[rows, i], m.day[rows]
        fits = [a for a in _fits(day, 6) if a >= WARM + FIRST]
        if not fits:
            continue
        own = _own(r)
        p = _forecasts(own if kind in ("stocks", "coins") else own[:, 2:],
                       np.column_stack([own, around[rows]]) if others else own, r, day, fits)
        bull = np.column_stack([(_decay(p, h) if h else p) > 0.5 for h in HALF_LIVES])  # [n x half-lives * penalties]
        held = np.vstack([np.zeros((2, bull.shape[1])), bull[:-2]])  # close t decides, close t + 1 trades
        net = held * r[:, None] - COST * np.abs(np.diff(held, axis=0, prepend=0.0))
        for a, b in zip(fits, fits[1:] + [len(r)]):
            past = net[max(fits[0] + 2, int(np.searchsorted(day, day[a] - 5 * YEAR_MS))):a]
            pick = PLAIN
            if len(past) >= 252:
                sd = past.std(axis=0)
                pick = int(np.argmax(np.where(sd > 0, past.mean(axis=0) / np.maximum(sd, 1e-12), 0.0)))
            out[rows[a:b], i] = 2.0 * bull[a:b, pick] - 1
    return out


# --- one model for many markets --------------------------------------------------------------------------------------

def _alarm(x, k: float, limit: float) -> np.ndarray:
    """A two-sided CUSUM: the state (1 or -1) times how far it is from being given up, 1 to 0."""
    state, s, out = 1, 0.0, []
    for v in np.nan_to_num(x).tolist():
        s = max(0.0, s - state * v - k)
        if s >= limit:
            state, s = -state, 0.0
        out.append(state * (1 - s / limit))
    return np.array(out)


def _seen(m) -> tuple[np.ndarray, np.ndarray]:
    """([T x M x 13], [T x M x 6]) what the closes of each market say, and what the other markets say.
    Own: returns over 1, 5, 10, 21, 63, 126 and 252 days over their volatility of 63 days; volatility of 10 days over 63 and
    of 21 over 252; distance from the high of 252 days, days since then; CUSUM of the scaled returns (limit 8.6, one false
    alarm a year) and of their log size against a slow volatility (0.31 and 4.0, the same; for normal returns, ours).
    Others: share of the markets of its kind above their 100-day mean; the mean 21-day return of each OTHER kind, a day late."""
    t, n = m.r.shape
    own, others = np.full((t, n, 13), np.nan, np.float32), np.full((t, n, 6), np.nan, np.float32)
    above, month = np.full((t, n), np.nan), np.full((t, len(KINDS)), np.nan)
    mean = lambda x, days: _mean(x[:, None], days, days)[:, 0]  # noqa: E731
    for i in range(n):
        rows, c = closes_of(m, i)
        r, x, seen = m.r[rows, i], np.log(c), np.full((len(rows), 13), np.nan)
        sd = {d: np.maximum(np.sqrt(mean(r ** 2, d)), 1e-6) for d in (10, 21, 63, 252)}
        for k, d in enumerate((1, 5, 10, 21, 63, 126, 252)):
            seen[d - 1:, k] = (x[d:] - x[:-d]) / (sd[63][d - 1:] * math.sqrt(d))
        seen[:, 7], seen[:, 8] = sd[10] / sd[63], sd[21] / sd[252]
        if len(rows) >= 252:
            last = np.lib.stride_tricks.sliding_window_view(x[1:], 252)[:, ::-1]
            seen[251:, 9], seen[251:, 10] = (last[:, 0] - last.max(axis=1)) / sd[63][251:], last.argmax(axis=1)
        seen[:, 11] = _alarm(np.clip(r / np.r_[np.nan, volatility(r)[:-1]], -4, 4), 0.0, 8.6)
        slow = np.r_[np.full(20, np.nan), volatility(r, com=250)[:-20]]
        size = np.log(np.maximum((r / slow) ** 2, 1e-12))
        seen[:, 12] = _alarm((np.maximum(size, -5.27) + 1.27) / 2.22, 0.31, 4.0)
        own[rows, i], above[rows, i] = seen, np.where(np.isfinite(mean(c[1:], 100)), c[1:] > mean(c[1:], 100), np.nan)

    def middle(x):
        some = np.isfinite(x).sum(axis=1)
        return np.where(some > 0, np.nansum(x, axis=1) / np.maximum(some, 1), np.nan)

    for k, kind in enumerate(KINDS):
        same = m.kind == kind
        month[:, k] = middle(own[:, same, 3].astype(float))
        others[:, same, 0] = middle(above[:, same])[:, None]
    others[:, :, 1:] = _yesterday(month)[:, None]
    for k, kind in enumerate(KINDS):
        others[:, m.kind == kind, 1 + k] = np.nan
    return own, others


def _taught(m, start: int) -> np.ndarray:
    """[start x M] the phase that the day after each close belonged to, as far as the closes before row `start` had settled it:
    the last phase of each market is left out, because its end had not been confirmed."""
    y = np.full((start, len(m.name)), np.nan)
    old = np.flatnonzero(np.isfinite(m.r[:start]).sum(axis=0) >= 252)
    past = SimpleNamespace(name=m.name[old], kind=m.kind[old], r=m.r[:start, old])
    if "US stocks" not in past.name:  # the thresholds of all markets are measured against it
        return y
    for i, (j, up, down) in enumerate(zip(old, *phases_of(past))):
        rows, c = closes_of(past, i)
        dated = phases.swings(c, up, down)[1]
        run = phases.episodes(dated)
        dated[run == run.max()] = np.nan
        y[rows[:-1], j] = dated[2:]  # c starts one close before rows
    return y


def _pooled(m, others: bool) -> np.ndarray:
    own, more = _seen(m)
    X, ready = np.concatenate([own, more], axis=2) if others else own, np.isfinite(own[:, :, 6])  # a year of returns
    out, fits, fifth = np.full(m.r.shape, np.nan), _fits(m.day, 12), (m.day // DAY_MS) % 5 == 0
    groups = [np.arange(len(m.name))] if others else [np.flatnonzero(m.kind == k) for k in dict.fromkeys(m.kind)]
    for a, b in zip(fits, fits[1:] + [len(m.day)]):
        y = _taught(m, a)
        ended = np.array([1 + np.count_nonzero(np.diff(v[np.isfinite(v)])) if np.isfinite(v).any() else 0 for v in y.T])
        for g in groups:
            t, j = np.nonzero(fifth[:a, None] & ready[:a, g] & np.isfinite(y[:, g]))
            new, i = np.nonzero(ready[a:b, g])
            if ended[g].sum() < 4 or len(np.unique(y[t, g[j]])) < 2 or not len(new):  # too few phases to learn from (ours)
                continue
            kind, n = np.unique(m.kind[g[j]], return_inverse=True, return_counts=True)[1:]
            p = _learn(X[t, g[j]], (y[t, g[j]] > 0).astype(float), X[a + new, g[i]], 500,
                       len(t) / (len(n) * n[kind]), **TREES)
            out[a + new, g[i]] = 2.0 * p - 1
    return out


SHU, POOL = "Shu, Yu & Mulvey 2024", "ours, after Wood, Kessler, Roberts & Zohren 2023"
METHODS = {
    "shu_ml": Method(lambda m: _shu(m, True), SHU, whole=True),
    "shu_ml_own": Method(lambda m: _shu(m, False), SHU + ", own returns only", whole=True),
    "pooled": Method(lambda m: _pooled(m, True), POOL, whole=True),
    "pooled_own": Method(lambda m: _pooled(m, False), POOL + ", own closes only", whole=True),
}
