"""The strategy of strategies: the books of eleven rules of this lab are the assets, and a rule splits the capital.

COMPONENTS holds one rule per family, at its author's (or the function's default) settings: trend per coin, across
coins, breakout, moving averages, Supertrend, Ichimoku, one-day reversal, residual reversion, carry, low beta and low
volatility. The list was fixed before the first run and NOT by past Sharpe: picking the winners of a backtest and then
backtesting their mix is look-ahead. Losers are in it on purpose. What is left of that problem: tsmom's 30 days was
already known to be the best of its four lookbacks on these same years.

How capital moves, for every rule alike:
- Once a month (alloc.rebalance_rows) a rule reads the daily returns of the last LOOKBACK = 180 days, as alloc.py
  does, and sets each strategy's share of the capital. In between every strategy keeps its own money: its share drifts
  with what it earns. One that loses everything stays empty until the next month.
- A strategy's return is what `lab.evaluate` gives it alone, after its own fees, slippage and funding. The holding day
  that starts at fill[s] ends at fill[s + 1], and the decision of row t has only seen fill[:t], so s <= t - 2. A
  strategy joins once it has traded for LOOKBACK days, and an account that went broke starts again the next day.
- The books are added up, share by share, and only the sum is traded: a long of one strategy and a short of another
  cancel before any cost is charged. Gross is cut to 5 where it would be above.

The rules (x = the 180 days of returns, sd and covariance from x; shares add up to 1 unless said otherwise):
- `mix_equal`: 1/N of the capital (DeMiguel, Garlappi & Uppal 2009 found it hard to beat).
- `mix_inverse_vol`: share ~ 1 / sd. The next ones start from it, so that no strategy counts more for being wilder.
- `mix_equal_risk`: every strategy adds the same share of the mix's variance (Maillard, Roncalli & Teiletche 2010).
  Five trend rules that move together then get less than five times the money of one.
- `mix_hrp`: Hierarchical Risk Parity (López de Prado 2016).
- `mix_min_corr`: the most diversified portfolio (Choueifaty & Coignard 2008): minimum variance on the correlation
  matrix, then over sd.
- `mix_hedge`: Hedge, multiplicative weights (Freund & Schapire 1997). A strategy's daily loss is its return in sd,
  cut at +-3 and mapped to 1..0; its weight is exp(-eta x summed loss), then over sd. eta = sqrt(8 ln N / days), the
  rate of the standard regret bound (Cesa-Bianchi & Lugosi 2006); with a window instead of all the past it can also
  forget.
- `mix_best`: performance chasing: everything on the strategy with the best Sharpe ratio of the window.
- `mix_vol_target`: inverse vol, scaled to 12% volatility a year by the mix's last 6 months (Barroso & Santa-Clara,
  "Momentum Has Its Moments" 2015). Shares can add up to more than 1.
- `mix_equity_curve`: inverse vol, but a strategy whose own equity curve is not above its average over the window sits
  out, its share in cash. Traders' lore without one author; they check it daily or per trade, here monthly like the
  rest.
- `mix_half_kelly`: half of the shares that maximise a @ mean - a @ cov @ a / 2 with a >= 0 (Thorp 2006; no shorts,
  since a strategy sold short still pays its costs), scaled down if they add up to more than 1.
"""
from functools import partial

import numpy as np

from ...backtest.hrp import _live, hrp, min_variance_long
from .. import lab
from ..alloc import erc, rebalance_rows
from ..strategies import residual_mr, reversal, tsmom, xsmom
from .factors import bab, carry, ivol
from .popular import ichimoku, supertrend
from .trend import ewmac, turtle

LOOKBACK = 180
MAX_GROSS = 5.0
COMPONENTS = {"tsmom": partial(tsmom, lookback=30), "xsmom": partial(xsmom, lookback=28),
              "turtle": partial(turtle, entry=55, exit=20), "ewmac": partial(ewmac, fastest=2),
              "supertrend": supertrend, "ichimoku": ichimoku, "reversal": partial(reversal, lookback=1, by_sector=True),
              "residual_mr": partial(residual_mr, window=60), "carry": partial(carry, days=1),
              "bab": partial(bab, days=365), "ivol": partial(ivol, days=30)}


def held(target, r, universe, hole) -> np.ndarray:
    """What an account that follows `target` holds after each decision, in weights: a NaN row is yesterday's book,
    moved by the closes' returns `r`; a book that lost everything is empty until the next target."""
    out, h = np.zeros(target.shape), np.zeros(target.shape[1])
    for t in range(len(out)):
        equity = 1 + h @ r[t]
        h = h * (1 + r[t]) / equity if equity > 0 else np.zeros(len(h))
        if not hole[t]:
            h = np.where(universe[t], h if np.isnan(target[t]).all() else np.nan_to_num(target[t]), 0.0)
        out[t] = h
    return out


def known_returns(p, ctx, w) -> np.ndarray:
    """[T] row t: the net return of the last holding day that is over when day[t] is decided (see the module doc)."""
    days = len(p.day) - 1
    net, start = np.zeros(days), 0
    while start < days:
        res = lab.evaluate(p, w, start=start, R=ctx["R"], **ctx.get("cost", {}))
        net[start:], broke = res["net"], res["metrics"]["ruined"]
        start = days if broke is None else int(np.searchsorted(p.day, broke)) + 1
    traded = np.nan_to_num(w).any(axis=1)
    net[:np.argmax(traded) if traded.any() else days] = np.nan  # not a strategy yet
    return np.r_[np.full(2, np.nan), net[:-1]]


def components(p, ctx):
    """([T x K x N] books held, [T x K] what they made from close to close, [T x K] `known_returns`)."""
    if "components" not in ctx:
        r, targets = np.nan_to_num(ctx["r"]), [fn(p, ctx) for fn in COMPONENTS.values()]
        books = np.stack([held(w, r, p.universe, p.hole) for w in targets], axis=1)
        made = np.zeros(books.shape[:2])
        made[1:] = np.einsum("tkn,tn->tk", books[:-1], r[1:])
        ctx["components"] = books, made, np.column_stack([known_returns(p, ctx, w) for w in targets])
    return ctx["components"]


def shares(p, ctx, rule, lookback: int = LOOKBACK) -> np.ndarray:
    """[T x K] each strategy's share of the capital after each decision."""
    _, made, known = components(p, ctx)
    s = np.full(known.shape, np.nan)
    for t in rebalance_rows(p):
        x, s[t] = known[max(t + 1 - lookback, 0):t + 1], 0.0
        k = np.flatnonzero(np.isfinite(x).all(axis=0) & (len(x) == lookback))
        if len(k) > 1:
            k = k[_live(x[:, k])]
            s[t, k] = rule(x[:, k])
    return held(s, np.maximum(made, -1.0), np.ones(s.shape, dtype=bool), np.zeros(len(s), dtype=bool))


def combine(p, ctx, rule, lookback: int = LOOKBACK) -> np.ndarray:
    w = np.einsum("tk,tkn->tn", shares(p, ctx, rule, lookback), components(p, ctx)[0])
    w *= np.minimum(1.0, MAX_GROSS / np.maximum(np.abs(w).sum(axis=1, keepdims=True), 1e-12))
    return np.where(p.hole[:, None], np.nan, w)


# The rules: x [days x K] past returns -> [K] shares

def _cov(x):
    return np.cov(x, rowvar=False)


def _one(w):
    return w / w.sum()


def equal(x):
    return np.full(x.shape[1], 1 / x.shape[1])


def inverse_vol(x):
    return _one(1 / x.std(axis=0))


def equal_risk(x):
    return erc(_cov(x))


def hrp_tree(x):
    return hrp(_cov(x))[0]


def min_corr(x):
    return _one(min_variance_long(np.corrcoef(x, rowvar=False)) / x.std(axis=0))


def hedge(x):
    loss = 0.5 - np.clip(x / x.std(axis=0), -3, 3) / 6
    eta = np.sqrt(8 * np.log(x.shape[1]) / len(x))
    return _one(np.exp(-eta * loss.sum(axis=0)) / x.std(axis=0))


def best(x):
    return np.eye(x.shape[1])[np.argmax(x.mean(axis=0) / x.std(axis=0))]


def vol_target(x, target: float = 0.12):
    a = inverse_vol(x)
    return a * target / np.sqrt(lab.YEAR * np.mean((x @ a) ** 2))


def equity_curve(x):
    curve = np.cumsum(x, axis=0)
    return inverse_vol(x) * (curve[-1] > curve.mean(axis=0))


def half_kelly(x):
    cov, mean, a = _cov(x), x.mean(axis=0), np.zeros(x.shape[1])
    for _ in range(1000):  # coordinate by coordinate: each share is optimal given the others
        before = a.copy()
        for i in range(len(a)):
            a[i] = max(a[i] + (mean[i] - cov[i] @ a) / cov[i, i], 0.0)
        if np.abs(a - before).max() < 1e-10:
            break
    return a / max(2.0, a.sum())


GRID = [(f"mix_{name}", {"lookback": LOOKBACK}, partial(combine, rule=rule)) for name, rule in (
    ("equal", equal), ("inverse_vol", inverse_vol), ("equal_risk", equal_risk), ("hrp", hrp_tree),
    ("min_corr", min_corr), ("hedge", hedge), ("best", best), ("vol_target", vol_target),
    ("equity_curve", equity_curve), ("half_kelly", half_kelly))]
