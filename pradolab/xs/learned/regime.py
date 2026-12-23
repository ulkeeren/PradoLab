"""When to follow the trend: switch between trend following, reversal and cash on the state of the whole market alone.

Two books that exist: the 30-day trend rule (`tsmom`) and weekly reversal (`reversal`, 7 days, as Lehmann 1990). For each, a
model predicts from `core.market_features` (Bitcoin's moves and volatility, breadth, dispersion, funding...) whether the book
earns more than it costs over the next 10 days. Every day a tenth of the money is given for ten days to the book with the higher
probability, if that is above 1/2; else it stays in cash. So a decision lives as long as its forecast, and no single start
day matters.
- `xgb`: boosted trees, `core.booster` unchanged, i.e. least squares on the 0/1 outcome, which estimates its probability. With
  the logistic objective its min_child_weight of 100 would mean 400 days a leaf, more than the first models have.
- `logistic`: the linear twin on the same inputs.
- `trailing`: no model: the book with the higher net return over its last 60 complete days, if that is positive.
Always being in the trend book is `tsmom` 30 itself, a trial of `strategies.py`.

Expect little: 2,173 days are about 217 outcomes of 10 days that do not overlap, and a model is first fitted on about 25.
What a book earned: row t of `lab.evaluate` ends at fill t + 1, an hour after day[t + 1]. At day[T] the last complete row is
therefore T - 2; `walk_forward` and `trailing` stop there.
"""
import numpy as np

from .. import lab
from ..classics.factors import _mean
from ..strategies import reversal, tsmom
from . import core
from .risk import constant, logistic, scores, top_features, traced

H, LOOKBACK = 10, 60
BOOKS = ("trend", "reversal")


def books(p, ctx) -> dict:
    """{name: (weights, c)} with c[t] = the net return of the rows before t, summed: rows a to b - 1 made c[b] - c[a]."""
    if "regime_books" not in ctx:
        out = {}
        for name, w in zip(BOOKS, (tsmom(p, ctx, 30), reversal(p, ctx, 7))):
            net = lab.evaluate(p, w, R=ctx["R"], **ctx.get("cost", {}))["net"]
            out[name] = w, np.concatenate([[0.0], np.cumsum(net)])
        ctx["regime_books"] = out
    return ctx["regime_books"]


def earns(w, c, h: int = H) -> np.ndarray:
    """[T] 1 if the book makes money after costs in the rows t to t + h - 1, else 0; NaN without a book or an end."""
    out = np.full(len(w), np.nan)
    out[:-h] = np.where(np.abs(w[:-h]).sum(axis=1) > 0, c[h:] - c[:-h] > 0, np.nan)
    return out


def trailing(c, days: int = LOOKBACK) -> np.ndarray:
    """[T] what the last `days` rows complete at day[t] made: rows t - days - 1 to t - 2."""
    out = np.full(len(c), np.nan)
    out[days + 1:] = c[days:-1] - c[:-days - 1]
    return out


def probability(p, ctx, book: str, by: str) -> np.ndarray:
    """[T] out-of-sample probability that `book` earns over the next H days."""
    key = "regime", book, by
    if key not in ctx:
        X = np.column_stack(list(core.market_features(p, ctx).values()))[:, None, :].astype(np.float32)
        fit = {"xgb": traced(ctx, key, core.booster()), "logistic": logistic(), "base": constant}[by]
        y = earns(*books(p, ctx)[book])[:, None]
        ctx[key] = core.walk_forward(X, y, np.ones(y.shape, bool), H, fit, min_rows=200)[:, 0]  # a row is a day here
    return ctx[key]


def switch(p, ctx, by: str) -> np.ndarray:
    held = books(p, ctx)
    edge = np.column_stack([trailing(held[b][1]) if by == "trailing" else probability(p, ctx, b, by) - 0.5 for b in BOOKS])
    edge = np.nan_to_num(edge)  # no forecast yet: cash
    chosen = (edge > 0) & (np.arange(len(BOOKS)) == edge.argmax(axis=1)[:, None])
    ctx["regime_share", by] = share = _mean(chosen.astype(float), H, 1)
    return sum(share[:, k, None] * held[b][0] for k, b in enumerate(BOOKS))


GRID = [("regime", {"by": b}, switch) for b in ("xgb", "logistic", "trailing")]


def skill(p, ctx, start: int = 0) -> dict:
    """AUC and log loss of each forecast from row `start`, next to the base rate so far, and the money each book got."""
    live, out = np.arange(len(p.day)) >= start, {}
    for b in BOOKS:
        w, c = books(p, ctx)[b]
        y, base = np.where(live, earns(w, c), np.nan), probability(p, ctx, b, "base")
        for by in ("xgb", "logistic"):
            out[b, by] = scores(probability(p, ctx, b, by), y, base)
        out[b, "trailing"] = {"auc": scores(trailing(c), y, base)["auc"]}
        out[b, "features"] = top_features(ctx, ("regime", b, "xgb"), list(core.market_features(p, ctx)))
    out["independent"] = int(live.sum() - 1) // H
    for by in ("xgb", "logistic", "trailing"):
        switch(p, ctx, by)
        out["share", by] = dict(zip(BOOKS, ctx["regime_share", by][start:].mean(axis=0).round(3).tolist()))
    return out
