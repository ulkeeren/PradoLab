"""Forecasts of risk, not of direction, in the service of rules that already exist. Volatility clusters, so this is where a
model has the best chance; whether better sizes also make a better book is what the trials ask.

- `trend_vol`: the 30-day trend rule (`strategies.tsmom`, 40% a coin), then the whole book scaled to 20% a year, both with the
  same volatility forecast. `ewma` is the lab's 60-day one; `har` the heterogeneous autoregressive model of Corsi ("A Simple
  Approximate Long-Memory Model of Realized Volatility", Journal of Financial Econometrics 2009): least squares on the
  volatility of the last day, week and month; `xgb` boosted trees on those three, every coin feature and the market's state.
  Target: the log volatility of the next 5 days by the range estimator of Parkinson ("The Extreme Value Method for Estimating
  the Variance of the Rate of Return", Journal of Business 1980): a day's variance is ln(high / low)^2 / (4 ln 2). A constant
  known at the time turns that into close-to-close volatility (`_annual`). The book's volatility: the last 90 days
  replayed with today's weights, each coin's returns rescaled to today's forecast (the idea of Hull & White's
  "volatility updating", Journal of Risk 1998). The book is levered twice at most.
  Deviations: Corsi has one market and intraday data, here all coins share one regression on daily ranges, in logs; his week
  and month are 5 and 22 trading days, here 7 and 30.
- `guard`: a classifier for "this coin rises (falls) by more than 30% in the next week". The tenth of the universe most likely
  to rise may not be held short, the tenth most likely to fall not long; such a position goes to cash until the warning ends.
  Laid over three rules: 30-day trend, 28-day cross-sectional momentum, and the Turtles 55/20 with one unit (the variant
  that did not go broke, so there is something to compare). `vol` is the guard without a model: hold neither side of the
  tenth with the highest 30-day volatility. The same tenth for all three, so none wins by trading less.
- `quantile`: the 5%, 50% and 95% quantiles of each coin's next week, funding paid. Position = median / (95% - 5%), gross 1,
  weekly. Quantile regression: Koenker & Bassett ("Regression Quantiles", Econometrica 1978). `line` is the linear one,
  solved as in Hunter & Lange ("Quantile Regression via an MM Algorithm", 2000), `xgb` the boosted one. The medians decide the
  direction and nothing balances the book: it may be short the whole market.

Ours, fixed before the first run: 5 days, 20% and 2x for the book, 30% and a tenth for the guard. The trees use `core.XGB` as it is;
for a classifier its min_child_weight counts p(1 - p), so a leaf holds about 100 of the rare events, not 100 rows.
All models see natural units, not ranks: "more than 30%" is not a comparison between coins.
"""
import numpy as np

from .. import lab
from ..classics.alphas import ic
from ..classics.factors import _mean
from ..classics.trend import turtle
from ..strategies import ewma_vol, tsmom, xsmom
from . import core

H_VOL, WEEK = 5, 7
HAR = {"log_rv_1": 1, "log_rv_7": 7, "log_rv_30": 30}
TAUS = (0.05, 0.5, 0.95)
RULES = {"trend": lambda p, ctx: tsmom(p, ctx, 30), "xsmom": lambda p, ctx: xsmom(p, ctx, 28),
         "turtle": lambda p, ctx: turtle(p, ctx, 55, 20, 1)}


# --- models: the linear twins core.py does not have, and what the trees looked at

def _scaler(X):
    X = X.astype(float)
    mean, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
    return lambda q: np.nan_to_num((q - mean) / np.where(sd > 0, sd, 1.0))


def logistic(strength: float = 1.0):
    """A `fit` for walk_forward: logistic regression with the scaling and the penalty of `core.ridge`; -> probabilities."""
    def fit(X, y, day):
        from sklearn.linear_model import LogisticRegression
        if y.min() == y.max():  # the event has not happened yet: nothing to fit
            return lambda q: np.full(len(q), y[0])
        scale = _scaler(X)
        m = LogisticRegression(C=100 / (strength * len(y)), max_iter=1000).fit(scale(X), y)
        return lambda q: m.predict_proba(scale(q))[:, 1]
    return fit


def quantile_line(tau: float, strength: float = 1.0, rounds: int = 50, eps: float = 1e-4):
    """A `fit`: the line that leaves a share `tau` of the outcomes below it. Each round solves the least squares problem that
    touches the check loss from above at the current residuals r, with weights 1 / (eps + |r|)."""
    def fit(X, y, day):
        scale = _scaler(X)
        Z = np.column_stack([np.ones(len(y)), scale(X)])
        b = np.zeros(Z.shape[1])
        b[0] = np.quantile(y, tau)
        for _ in range(rounds):
            v = 1 / (eps + np.abs(y - Z @ b))
            pen = np.full(len(b), strength * v.sum() / 100)
            pen[0] = 0.0  # the intercept is free
            b = np.linalg.solve((Z * v[:, None]).T @ Z + np.diag(pen), Z.T @ (v * y + 2 * tau - 1))
        return lambda q: b[0] + scale(q) @ b[1:]
    return fit


def traced(ctx, key, fit):
    """`fit` for a booster that also keeps each refit's gain per feature in ctx[("gain", key)], for `top_features`."""
    def run(X, y, day):
        model = fit(X, y, day)
        b = next(c.cell_contents for c in model.__closure__ if hasattr(c.cell_contents, "get_score"))
        gain = b.get_score(importance_type="total_gain")
        ctx.setdefault(("gain", key), []).append([gain.get(f"f{i}", 0.0) for i in range(X.shape[1])])
        return model
    return run


def inputs(p, ctx):
    """([T x N x F], names): the coin features in natural units, the market's state, and the three HAR volatilities last."""
    if "risk_inputs" not in ctx:
        core.coin_features(p, ctx)
        X, names = core.matrix(p, {**ctx}, ranks=False, market=True)  # a copy of ctx: keep one 200 MB matrix, not two
        var = parkinson(ctx["ohlcv"])
        har = np.stack([log_vol(var, d) for d in HAR.values()], axis=2).astype(np.float32)
        ctx["risk_inputs"] = np.concatenate([X, har], axis=2), [*names, *HAR]
    return ctx["risk_inputs"]


def _predict(p, ctx, key, y, h: int, fit, har: bool = False) -> np.ndarray:
    if key not in ctx:
        X = inputs(p, ctx)[0]
        ctx[key] = core.walk_forward(X[:, :, -len(HAR):] if har else X, y, p.universe, h, fit)
    return ctx[key]


# --- volatility

def parkinson(x) -> np.ndarray:
    """[T x N] variance of the day that ended at day[t], from its range."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(x["high"] / x["low"]) ** 2 / (4 * np.log(2))


def log_vol(var, days: int) -> np.ndarray:
    """Log of the daily volatility over the last `days` rows of daily variances (60% of them at least)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        v = 0.5 * np.log(_mean(var, days, max(1, int(0.6 * days))))
    return np.where(np.isfinite(v), v, np.nan)


def next_vol(p, ctx) -> np.ndarray:
    """The target: row t is the log volatility of the candles that end at day[t + 1] ... day[t + H_VOL]."""
    y = np.full(p.close.shape, np.nan)
    y[:-H_VOL] = log_vol(parkinson(ctx["ohlcv"]), H_VOL)[H_VOL:]
    return y


def log_forecast(p, ctx, by: str) -> np.ndarray:
    """[T x N] out-of-sample log volatility of the next H_VOL days. `line`: the ridge on the inputs of the trees."""
    fit = {"har": core.ridge(0.0), "line": core.ridge(), "xgb": traced(ctx, "vol", core.booster())}[by]
    return _predict(p, ctx, ("risk_vol", by), next_vol(p, ctx), H_VOL, fit, har=by == "har")


def _annual(v, lr) -> np.ndarray:
    """Annual close-to-close volatility from the daily forecasts `v`: times the constant that would have made the mean of
    (next day's log return / forecast)^2 one, over every coin and day up to day[t]."""
    z2 = np.full(v.shape, np.nan)
    z2[1:] = (lr[1:] / v[:-1]) ** 2
    n = np.cumsum(np.isfinite(z2).sum(axis=1))
    k = np.where(n > 0, np.cumsum(np.nansum(z2, axis=1)) / np.maximum(n, 1), 1.0)
    return v * np.sqrt(k * lab.YEAR)[:, None]


def forecast(p, ctx, by: str) -> np.ndarray:
    """[T x N] annual volatility expected at day[t]."""
    if by == "ewma":
        return ewma_vol(ctx["r"])
    return _annual(np.exp(log_forecast(p, ctx, by)), np.log1p(ctx["r"]))


def book_vol(w, vol, lr, days: int = 90) -> np.ndarray:
    """[T] the annual volatility expected of the book w[t]: what it would have earned on each of the last `days` days, had
    every coin been as volatile then as `vol[t]` says it is now. shortcut: a coin's missing days count as calm, which
    understates a book of new listings; use pairwise correlations if such books matter."""
    out = np.zeros(len(w))
    for t in np.flatnonzero(np.abs(w).sum(axis=1) > 0):
        j = np.flatnonzero(w[t])
        z = lr[max(t - days + 1, 0):t + 1, j]
        sd = np.sqrt(np.nanmean(z ** 2, axis=0))
        out[t] = np.sqrt(np.mean((np.nan_to_num(z / np.where(sd > 0, sd, 1.0)) @ (w[t, j] * vol[t, j])) ** 2))
    return out


def trend_vol(p, ctx, by: str, target: float = 0.20, cap: float = 2.0) -> np.ndarray:
    vol = forecast(p, ctx, by)
    w = tsmom(p, {("vol", 60.0): vol}, 30)  # tsmom takes its volatility from there
    s = book_vol(w, vol, np.log1p(ctx["r"]))
    return w * np.where(s > 0, np.minimum(target / np.where(s > 0, s, 1.0), cap), 0.0)[:, None]


# --- the tail guard

def tail(p, ctx, side: str, by: str, move: float) -> np.ndarray:
    """[T x N] out-of-sample probability that a coin rises (`up`) or falls (`down`) by more than `move` in the next week."""
    y = core.outcome(p, WEEK, funding=False)
    event = np.where(np.isfinite(y), (y > move) if side == "up" else (y < -move), np.nan)
    fit = {"logistic": logistic(), "xgb": traced(ctx, side, core.booster({"objective": "binary:logistic"}))}[by]
    return _predict(p, ctx, ("tail", side, by, move), event, WEEK, fit)


def at_risk(p, ctx, side: str, by: str, move: float, share: float) -> np.ndarray:
    """[T x N] bool: the `share` of the day's universe most at risk. A data hole keeps the warnings of the day before."""
    score = core.coin_features(p, ctx)["vol_30"] if by == "vol" else tail(p, ctx, side, by, move)
    flag = core.xs_rank(score, p.universe) > 1 - share
    for t in np.flatnonzero(p.hole[1:]) + 1:
        flag[t] = flag[t - 1]
    return flag


def drifted(w, r, hole) -> tuple[np.ndarray, np.ndarray]:
    """The book of every day, with the days without a trade (rows of NaN, data holes) filled in by the moves up to day[t],
    and the rows where the rule itself trades."""
    trades, out, r = ~np.isnan(w).all(axis=1) & ~hole, np.zeros(w.shape), np.nan_to_num(r)
    for t in range(len(w)):
        out[t] = np.nan_to_num(w[t]) if trades[t] else out[t - 1] * (1 + r[t]) / (1 + out[t - 1] @ r[t])
    return out, trades


def guard(p, ctx, rule: str, by: str, move: float = 0.30, share: float = 0.1) -> np.ndarray:
    if ("guard", rule) not in ctx:
        ctx["guard", rule] = drifted(RULES[rule](p, ctx), ctx["r"], p.hole)
    w, trades = ctx["guard", rule]
    up, down = (at_risk(p, ctx, side, by, move, share) for side in ("up", "down"))
    drop = np.where(w < 0, up, down)
    trades = trades.copy()
    trades[1:] |= ((drop[1:] != drop[:-1]) & (w[1:] != 0)).any(axis=1)  # else the book drifts like the rule's own
    return np.where(trades[:, None], np.where(drop, 0.0, w), np.nan)


# --- quantiles

def quantiles(p, ctx, by: str) -> np.ndarray:
    """[3 x T x N] the TAUS quantiles of the next week's return after funding, sorted: separate models may cross."""
    y = core.outcome(p, WEEK)
    fit = {"line": quantile_line, "xgb": lambda a: traced(ctx, f"q{a}", core.booster({"objective": "reg:quantileerror",
                                                                                     "quantile_alpha": a}))}[by]
    return np.sort([_predict(p, ctx, ("quantile", a, by), y, WEEK, fit(a)) for a in TAUS], axis=0)


def quantile(p, ctx, by: str) -> np.ndarray:
    lo, mid, hi = quantiles(p, ctx, by)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(hi > lo, mid / (hi - lo), 0.0)
    return lab.every(x / np.maximum(np.abs(x).sum(axis=1, keepdims=True), 1e-12), WEEK)


GRID = [("trend_vol", {"by": b}, trend_vol) for b in ("ewma", "har", "xgb")] + \
       [("guard", {"rule": r, "by": b}, guard) for r in RULES for b in ("vol", "logistic", "xgb")] + \
       [("quantile", {"by": b}, quantile) for b in ("line", "xgb")]


# --- how good the forecasts are, whatever the books earn

def t_value(x, h: int = 1) -> float:
    """t-value of the mean of a daily series whose outcomes overlap over `h` days: only every h-th day counts as new."""
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x) / h))


def scores(prob, event, base) -> dict:
    """AUC, and the mean log loss next to that of the forecast `base`, over the cells where all are finite."""
    from sklearn.metrics import log_loss, roc_auc_score
    ok = np.isfinite(prob) & np.isfinite(event) & np.isfinite(base)
    q, e, b = prob[ok], event[ok], base[ok]
    loss = lambda x: float(log_loss(e, np.clip(x, 1e-6, 1 - 1e-6)))  # noqa: E731
    return {"rate": float(e.mean()), "auc": float(roc_auc_score(e, q)), "log_loss": loss(q), "log_loss_base": loss(b)}


def top_features(ctx, key, names, k: int = 5) -> list[tuple]:
    """[(feature, mean share of the refit's gain, refits with it in the top k, refits)], largest first."""
    g = np.array(ctx["gain", key])
    g = g[g.sum(axis=1) > 0]  # a model that found nothing to split on
    share = g / g.sum(axis=1, keepdims=True)
    top = (np.argsort(np.argsort(-share, axis=1), axis=1) < k).sum(axis=0)
    return [(names[i], round(float(share[:, i].mean()), 3), int(top[i]), len(g)) for i in np.argsort(-share.mean(axis=0))[:k]]


def constant(X, y, day):
    """The base rate so far, as a `fit`."""
    return lambda q: np.full(len(q), y.mean())


def skill(p, ctx, start: int = 0, move: float = 0.30, share: float = 0.1) -> dict:
    """Out-of-sample skill from row `start`: volatility against a line through the EWMA, the tails against the base rate and
    against 30-day volatility, the quantiles against those of all past weeks."""
    names, out, u = inputs(p, ctx)[1], {}, p.universe
    live = np.arange(len(p.day))[:, None] >= start

    y = np.where(live, next_vol(p, ctx), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(forecast(p, ctx, "ewma"))[:, :, None]
    naive = core.walk_forward(logs, next_vol(p, ctx), u, H_VOL, core.ridge(0.0))
    mean = core.walk_forward(logs, next_vol(p, ctx), u, H_VOL, constant)
    ok = np.isfinite(y) & np.isfinite(naive)
    for name, f in {"ewma": naive, **{b: log_forecast(p, ctx, b) for b in ("har", "line", "xgb")}}.items():
        better = np.nanmean(np.where(ok, (y - naive) ** 2 - (y - f) ** 2, np.nan)[ok.any(axis=1)], axis=1)
        daily = ic(core.xs_rank(f, ok), core.xs_rank(y, ok))
        sse = ((y - f)[ok] ** 2).sum()
        out["vol", name] = {"r2_mean": float(1 - sse / ((y - mean)[ok] ** 2).sum()),
                            "r2_ewma": float(1 - sse / ((y - naive)[ok] ** 2).sum()),
                            "t_ewma": t_value(better, H_VOL) if name != "ewma" else 0.0,
                            "ic": float(np.nanmean(daily)), "ic_t": t_value(daily, H_VOL)}
    out["vol", "features"] = top_features(ctx, "vol", names)

    week = core.outcome(p, WEEK, funding=False)
    for side in ("up", "down"):
        event = np.where(np.isfinite(week), (week > move) if side == "up" else (week < -move), np.nan)
        base = core.walk_forward(logs, event, u, WEEK, constant)
        cells = live & np.isfinite(event) & np.isfinite(base)
        event = np.where(cells, event, np.nan)
        for by in ("vol", "logistic", "xgb"):
            flag = at_risk(p, ctx, side, by, move, share) & cells
            hit = (event[flag] == 1).sum()
            row = {"precision": float(hit / flag.sum()), "recall": float(hit / np.nansum(event))}
            prob = core.coin_features(p, ctx)["vol_30"] if by == "vol" else tail(p, ctx, side, by, move)
            row |= scores(prob, event, base)
            if by == "vol":
                del row["log_loss"]  # not a probability
            out[side, by] = row
        out[side, "features"] = top_features(ctx, side, names)

    ret = np.where(live, core.outcome(p, WEEK), np.nan)
    pin = lambda q, a: np.where(ret > q, a * (ret - q), (a - 1) * (ret - q))  # noqa: E731  the check loss
    past = [core.walk_forward(logs, core.outcome(p, WEEK), u, WEEK, lambda X, y, day, a=a: lambda q: np.full(
        len(q), np.quantile(y, a))) for a in TAUS]
    for by in ("line", "xgb"):
        q = quantiles(p, ctx, by)
        ok = np.isfinite(ret) & np.isfinite(q[1])
        daily = ic(core.xs_rank(q[1], ok), core.xs_rank(ret, ok))
        out["quantile", by] = {"below": [float((ret < x)[ok].mean()) for x in q],
                               "loss_vs_past": [float(pin(x, a)[ok].mean() / pin(b, a)[ok].mean())
                                                for x, b, a in zip(q, past, TAUS)],
                               "ic_median": float(np.nanmean(daily)), "ic_t": t_value(daily, WEEK)}
    out["quantile", "features"] = {a: top_features(ctx, f"q{a}", names) for a in TAUS}
    return out
