"""Features, targets and walk-forward training of the learned strategies.

What may be known when: the decision of row t is taken at day[t] and filled an hour later.
- Features of row t use closes and candles up to day[t], and the funding paid on the holding day before (`p.funding[t - 1]`).
- The h-day outcome of row s runs from fill s to fill s + h, an hour after day[s + h]. A model trained at day[T] may
  therefore learn from the rows s <= T - h - 1 only: `walk_forward` drops the rest (López de Prado's purging, AFML ch. 7).
- The model is refitted every `every` rows on all rows before (an expanding window) and predicts the rows until the next
  refit, so every prediction is out of sample. Refit rows are counted from the panel's first row: a longer panel does not
  change an old prediction.
- What is not out of sample is the human: whoever chose these features has read what worked in 2021-2026.

Settings follow Gu, Kelly & Xiu, "Empirical Asset Pricing via Machine Learning" (RFS 2020): shallow trees, a low learning rate,
cross-sectional ranks as inputs, refits far apart. They tune on a validation sample; here one setting is fixed for all.
"""
import functools
import hashlib
import os
import sys

import numpy as np

from ..classics.alphas import delay
from ..classics.alphas import rank as xs_rank  # ties share a rank: half the coins often pay the same funding
from ..classics.factors import _mean

FIRST = 365  # rows of history before the first model
EVERY = 91  # rows between refits
XGB = {"objective": "reg:squarederror", "eta": 0.05, "max_depth": 4, "min_child_weight": 100, "subsample": 0.7,
       "colsample_bytree": 0.5, "lambda": 1.0, "tree_method": "hist", "seed": 7, "nthread": 2}
ROUNDS = 200
LIVE = None  # deskrun.py sets both: predict only the last LIVE rows, with the same models as ever (None: all rows), and keep
KEEP = None  # every fitted model in the folder KEEP (None: nowhere)


def extreme(x, days: int, fn=np.fmax) -> np.ndarray:
    """[T x N] largest (np.fmax) or smallest (np.fmin) finite value of the last `days` rows, this one included."""
    out, span = np.array(x, dtype=float), 1
    while span < days:  # doubling: the window of 2s rows is the best of two windows of s rows
        step = min(span, days - span)
        out[step:] = fn(out[step:], out[:-step].copy())
        span += step
    return out


def coin_features(p, ctx) -> dict[str, np.ndarray]:
    """{name: [T x N]} what is known about each coin at day[t], in natural units."""
    if "coin_features" in ctx:
        return ctx["coin_features"]
    x, r, e = ctx["ohlcv"], ctx["r"], ctx["resid"]
    with np.errstate(divide="ignore", invalid="ignore"):
        logc, lr = np.log(p.close), np.log1p(r)
        vol = np.sqrt(_mean(lr ** 2, 30, 20))
        dollar, funding = np.log(x["volume"]), delay(p.funding, 1)
        f = {f"ret_{d}": logc - delay(logc, d) for d in (1, 3, 7, 14, 30, 60, 90, 180)}
        f |= {f"resid_{d}": _mean(e, d, max(1, d * 2 // 3)) * d for d in (3, 7, 30)}
        f |= {"vol_7": np.sqrt(_mean(lr ** 2, 7, 5)), "vol_30": vol, "vol_90": np.sqrt(_mean(lr ** 2, 90, 60)),
              "range_7": _mean(np.log(x["high"] / x["low"]), 7, 5), "ivol_30": np.sqrt(_mean(e ** 2, 30, 20)),
              "beta": ctx["beta"], "max_30": extreme(r, 30), "min_30": extreme(r, 30, np.fmin),
              "skew_30": _mean(lr ** 3, 30, 20) / vol ** 3,
              "from_high_90": logc - extreme(logc, 90), "from_low_90": logc - extreme(logc, 90, np.fmin),
              "from_high_365": logc - extreme(logc, 365), "ma_20": logc - _mean(logc, 20), "ma_100": logc - _mean(logc, 100),
              "volume_30": _mean(dollar, 30, 20), "volume_rel": _mean(dollar, 3) - _mean(dollar, 60, 30),
              "trade_size": dollar - np.log(x["trades"]), "illiquidity": np.log(_mean(np.abs(r) / x["volume"], 30, 20)),
              "taker_1": x["taker_buy"] / x["volume"] - 0.5, "taker_7": _mean(x["taker_buy"] / x["volume"], 7, 5) - 0.5,
              "funding_1": funding, "funding_7": _mean(funding, 7), "funding_30": _mean(funding, 30, 20),
              "age": np.log1p(np.cumsum(np.isfinite(p.close), axis=0))}
    f["vol_ratio"] = f["vol_7"] / f["vol_90"]
    ctx["coin_features"] = f = {k: np.where(np.isfinite(v), v, np.nan).astype(np.float32) for k, v in f.items()}
    return f


def market_features(p, ctx) -> dict[str, np.ndarray]:
    """{name: [T]} the state of the whole market at day[t]."""
    f, u = coin_features(p, ctx), p.universe
    b = p.symbols.index("BTCUSDT") if "BTCUSDT" in p.symbols else 0

    def over(x, fn):  # across the day's universe
        out = np.full(len(x), np.nan)
        for t in range(len(x)):
            v = x[t, u[t] & np.isfinite(x[t])]
            if len(v) >= 5:
                out[t] = fn(v)
        return out

    return {"btc_ret_7": f["ret_7"][:, b], "btc_ret_30": f["ret_30"][:, b], "btc_ret_90": f["ret_90"][:, b],
            "btc_vol_7": f["vol_7"][:, b], "btc_vol_30": f["vol_30"][:, b], "btc_from_high": f["from_high_365"][:, b],
            "breadth": over(f["ma_20"], lambda v: np.mean(v > 0)), "dispersion": over(f["ret_7"], np.std),
            "alt_ret_7": over(f["ret_7"], np.median), "alt_vol_30": over(f["vol_30"], np.median),
            "funding_mean": over(f["funding_7"], np.mean),
            "weekday": ((p.day // 86_400_000 + 3) % 7).astype(float)}  # 0 = Monday


def matrix(p, ctx, ranks: bool = True, market: bool = False, names=None) -> tuple[np.ndarray, list[str]]:
    """([T x N x F] float32, feature names). `ranks`: each coin feature as its rank among the day's universe, -0.5 to 0.5, so a
    model compares coins and cannot tell the years apart; else natural units. `market` adds the market's state."""
    key = ("matrix", ranks, market, tuple(names or ()))
    if key not in ctx:
        f = coin_features(p, ctx)
        f = {k: f[k] for k in names or f}
        f |= market_features(p, ctx) if market else {}
        X = np.empty((*p.universe.shape, len(f)), dtype=np.float32)
        for i, v in enumerate(f.values()):
            X[:, :, i] = v[:, None] if v.ndim == 1 else xs_rank(v, p.universe) - 0.5 if ranks else v
        ctx[key] = X, list(f)
    return ctx[key]


def outcome(p, h: int = 1, funding: bool = True) -> np.ndarray:
    """[T x N] what $1 long earns from fill t to fill t + h, funding paid included (NaN for the last h rows)."""
    out = np.full(p.fill.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:-h] = p.fill[h:] / p.fill[:-h] - 1
    if funding:
        c = np.cumsum(np.vstack([np.zeros((1, p.funding.shape[1])), np.nan_to_num(p.funding)]), axis=0)
        out[:-h] -= (c[h:] - c[:-h])[:-1]
    return out


def walk_forward(X, y, mask, h: int, fit, *, first: int = FIRST, every: int = EVERY, window: int | None = None,
                 min_rows: int = 500, y_mask=None) -> np.ndarray:
    """[T x N] out-of-sample predictions on the cells of `mask` from row `first` on (NaN elsewhere).

    X [T x N x F], y [T x N] the outcome that is complete `h` rows later (finite only where it is usable). At each refit row
    T, `fit(X_train, y_train, day)` gets the cells with a finite y in the rows s <= T - h - 1 (of the last `window` rows if
    given; `day` = the row of each cell, ascending) and returns a function X -> predictions. `y_mask` trains on other cells
    than are predicted, e.g. only on the days a rule traded."""
    learn = np.isfinite(y) & (mask if y_mask is None else y_mask)
    out = np.full(np.shape(y), np.nan)
    for start in range(first, len(y), every):
        if LIVE is not None and start + every <= len(y) - LIVE:
            continue
        lo = 0 if window is None else max(0, start - h - window)
        day, coin = np.nonzero(learn[lo:max(start - h, 0)])
        if len(day) < min_rows:
            continue
        day += lo
        model = _fitted(fit, X[day, coin], y[day, coin], day)
        t, j = np.nonzero(mask[start:start + every])
        if len(t):
            out[t + start, j] = model(X[t + start, j])
    return out


@functools.lru_cache
def _source(module: str) -> str:
    with open(sys.modules[module].__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _settings(fit):
    """What decides a fit besides its data: the source it is written in and all it closes over (but a ctx, which `risk.traced`
    only writes to)."""
    if not hasattr(fit, "__code__"):
        return repr(fit)
    cells = zip(fit.__code__.co_freevars, fit.__closure__ or ())
    return fit.__qualname__, _source(fit.__module__), [(k, _settings(c.cell_contents)) for k, c in cells if k != "ctx"]


def _fitted(fit, X, y, day):
    """fit(X, y, day), or the model kept in KEEP from the very same rows and settings."""
    if KEEP is None:
        return fit(X, y, day)
    import cloudpickle  # the models are closures; comes with joblib

    from ...record.store import atomic_write
    key = hashlib.sha256(repr((_settings(fit), _source(__name__), XGB, X.shape, X.dtype)).encode())
    for a in (X, y, day):
        key.update(np.ascontiguousarray(a))
    path = os.path.join(KEEP, key.hexdigest()[:32] + ".pkl")
    if os.path.exists(path):
        os.utime(path)  # deskrun.py drops what nobody asked for in a month
        with open(path, "rb") as f:
            return cloudpickle.load(f)
    model = fit(X, y, day)
    atomic_write(path, lambda f: f.write(cloudpickle.dumps(model)))
    return model


def booster(params: dict | None = None, rounds: int = ROUNDS, by_day: bool = False, weight=None):
    """A `fit` for walk_forward: XGBoost with the fixed settings above, `params` on top. `by_day`: the coins of one day form a
    group (the ranking objectives need it). `weight(X, y, day) -> weights`, per day for `by_day`."""
    def fit(X, y, day):
        import xgboost as xgb
        d = xgb.DMatrix(X, y, nthread=XGB["nthread"], qid=day if by_day else None,
                        weight=None if weight is None else weight(X, y, day))
        b = xgb.train({**XGB, **(params or {})}, d, rounds)
        return lambda q: b.predict(xgb.DMatrix(q, nthread=XGB["nthread"]))
    return fit


def ridge(strength: float = 1.0):
    """The linear model to beat, on the same inputs: least squares on standardised features with an L2 penalty of `strength`
    times the number of rows / 100. A missing feature counts as average."""
    def fit(X, y, day):
        X = X.astype(float)
        mean, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        scale = lambda q: np.nan_to_num((q - mean) / np.where(sd > 0, sd, 1.0))  # noqa: E731
        Z, target = scale(X), y - y.mean()
        coef = np.linalg.solve(Z.T @ Z + strength * len(Z) / 100 * np.eye(Z.shape[1]), Z.T @ target)
        return lambda q: y.mean() + scale(q.astype(float)) @ coef
    return fit
