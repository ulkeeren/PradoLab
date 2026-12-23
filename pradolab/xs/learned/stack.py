"""Stacking: a model over the existing rules that learns when to believe which (Wolpert, "Stacked generalization",
Neural Networks 1992; Breiman, "Stacked regressions", Machine Learning 1996). It sees no price, only what the rules
want.

- Inputs: the vote of each rule in `RULES` on each coin and day, +1 long, -1 short, 0 no position; between two
  rebalances a rule keeps its vote. One rule per family, always the first trial in that family's GRID, so that no
  parameter is picked by its past result. Left out: rules on BTC alone or on pairs, sums of
  other rules, and `residual_mr`, whose hedge gives every coin a sign that is no opinion.
- `cross` asks which coin: the target is the rank of the coin's next `H` = 7 days among the day's universe, the book is
  dollar-neutral with weights linear in the rank of the prediction (votes tie often, and equal predictions get equal
  weights). `direction` asks up or down: the target is the next 7 days' return over the coin's volatility, cut at +-3;
  the book is long or short each coin by the sign of the prediction, at 40% volatility per coin like `tsmom`.
- Both hold the average of the last 7 daily books, so each day's forecast is held as long as it was made for (the
  overlapping portfolios of Jegadeesh & Titman, Journal of Finance 1993) and no weekday is special.
- `xgb` can learn "believe A only while B agrees", `ridge` one weight per rule, `average` counts the votes and learns
  nothing. The plain average is the one to beat: weights estimated on little data are often worse than equal ones (the
  "forecast combination puzzle"; Smith & Wallis, Oxford Bulletin of Economics and Statistics 2009).
"""
import math

import numpy as np

from .. import classics, lab, strategies
from ..classics.alphas import ic
from ..classics.alphas import rank as xs_rank
from ..classics.factors import _mean
from ..classics.indicators import _book
from . import core
from .meta import held

H = 7
RULES = ("tsmom", "ewmac", "turtle", "supertrend", "ichimoku", "golden_cross",  # trend
         "wilder_adx", "kaufman_kama", "appel_macd", "structure", "fair_value_gap", "bollinger_squeeze",  # breaks
         "wilder_rsi", "connors_rsi2", "bollinger_revert", "stochastic", "halflife",  # against the last move
         "xsmom", "reversal", "carry", "bab", "ivol", "value", "illiquidity")  # one coin against another


def votes(p, ctx) -> np.ndarray:
    """[T x N x rules] what each rule wants at day[t]: 1, 0 or -1."""
    if "votes" not in ctx:
        first = {}
        for family, params, fn in strategies.GRID + classics.grid():
            first.setdefault(family, (params, fn))
        out = np.empty((*p.universe.shape, len(RULES)), dtype=np.float32)
        for i, name in enumerate(RULES):
            params, fn = first[name]
            out[:, :, i] = np.sign(held(p, ctx, fn(p, ctx, **params)))
        ctx["votes"] = out
    return ctx["votes"]


def target(p, ctx, book: str) -> np.ndarray:
    y = core.outcome(p, H)
    if book == "cross":
        return xs_rank(y, p.universe) - 0.5
    _book(p, ctx, y)  # fills ctx["vol", 60.0]
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.clip(y / (ctx["vol", 60.0] * np.sqrt(H / lab.YEAR)), -3, 3)
    return np.where(p.universe, y, np.nan)


def naive():
    return lambda X, y, day: lambda q: np.full(len(q), y.mean())


MODELS = {"xgb": core.booster, "ridge": core.ridge, "naive": naive}


def score(p, ctx, model: str, book: str) -> np.ndarray:
    """[T x N] the model's out-of-sample forecast, or the average vote."""
    if model == "average":
        return np.where(p.universe, votes(p, ctx).mean(axis=2), np.nan)
    key = ("stack", model, book)
    if key not in ctx:
        ctx[key] = core.walk_forward(votes(p, ctx), target(p, ctx, book), p.universe, H, MODELS[model]())
    return ctx[key]


def stack(p, ctx, model: str, book: str) -> np.ndarray:
    s = score(p, ctx, model, book)
    if book == "cross":
        w = np.nan_to_num(xs_rank(s, p.universe) - 0.5)
        w /= np.maximum(np.abs(w).sum(axis=1, keepdims=True), 1e-12)
    else:
        w = _book(p, ctx, np.sign(s))
    w[p.hole] = np.nan
    w = _mean(w, H, 1)  # the last 7 books, a data hole day is not one
    w[p.hole] = np.nan
    return w


GRID = [("stack", {"model": m, "book": b}, stack) for b in ("cross", "direction") for m in ("xgb", "ridge", "average")]


def table(p, ctx, start: int) -> list[dict]:
    """Per trial from row `start`: the mean daily rank correlation of forecast and outcome across the coins (`ic`), its
    t-value (outcomes of 7 days overlap, so only one day in 7 counts), and `r2` against forecasting the past mean."""
    out = []
    for _, params, _ in GRID:
        s, y = score(p, ctx, **params), target(p, ctx, params["book"])
        daily = ic(xs_rank(s, p.universe), xs_rank(y, p.universe & np.isfinite(s)))[start:]
        daily = daily[np.isfinite(daily)]
        ok = np.isfinite(s) & np.isfinite(y)
        ok[:start] = False
        miss = lambda f: ((y[ok] - f[ok]) ** 2).sum()  # noqa: E731
        out.append({**params, "ic": daily.mean(), "t": daily.mean() / daily.std(ddof=1) * math.sqrt(len(daily) / H),
                    "r2": math.nan if params["model"] == "average" else
                    1 - miss(s) / miss(score(p, ctx, "naive", params["book"]))})
    return out
