"""HAR forecasts (Corsi 2009): tomorrow looks like a mix of today, this week and this month.

Activity and volatility have long memory: a busy hour is followed by busy hours, a calm week by calm weeks. HAR
captures that with three averages of the past at three horizons and one least-squares regression, no fancy fitting:

    y[t+1] = b0 + b1 * y[t] + b2 * mean(y[t-5..t]) + b3 * mean(y[t-23..t]) (+ season[t+1])

Two uses here, both on logs (counts and variances are skewed; logs make the errors symmetric):
- next-hour activity: y = log trades per hour; horizons 1, 6 and 24 hours; `season` is the hour-of-week mean of y
  estimated on the training hours only. This is "can we see a busy hour coming one hour ahead".
- daily volatility: y = log realized variance (sum of squared 5-minute log returns of one symbol in a UTC day);
  horizons 1, 5 and 22 days, the original HAR-RV.

Out of sample: fit on the first `train` share, then walk forward through the rest: every `refit` steps the
coefficients are fitted again on everything before (an expanding window), so a forecast only ever uses the past. Rivals: naive (y[t+1] = y[t]) and, for hours, the seasonal profile alone.
Scores: R^2 of log forecasts against the test mean, and for hours the hit rate on the busiest 5% of test hours
(of the hours the model ranks in its top 5%, how many really were).
"""
import numpy as np


def _lags(y, horizons):
    """Columns mean(y[t-h+1..t]) for each h; NaN until enough history or when any value in the window is NaN."""
    n = len(y)
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(y))])
    bad = np.concatenate([[0], np.cumsum(~np.isfinite(y))])
    cols = []
    for h in horizons:
        c = np.full(n, np.nan)
        t = np.arange(h - 1, n)
        ok = bad[t + 1] - bad[t + 1 - h] == 0
        c[t[ok]] = (cs[t + 1] - cs[t + 1 - h])[ok] / h
        cols.append(c)
    return np.column_stack(cols)


def fit_predict(y, horizons, train=0.7, season=None, refit=None):
    """HAR on series y (NaN = missing). season: optional array aligned with y (value for the target time).
    Returns forecasts for every t+1 (NaN where inputs are missing), coefficients and the train/test split index."""
    X = _lags(y, horizons)[:-1]
    target = y[1:]
    cols = [np.ones(len(X)), *X.T]
    if season is not None:
        cols.append(season[1:])
    A = np.column_stack(cols)
    ok = np.isfinite(A).all(1) & np.isfinite(target)
    split = int(len(target) * train)
    tr = ok & (np.arange(len(target)) < split)
    if tr.sum() < A.shape[1] * 5:
        raise ValueError(f"too little history: {tr.sum()} usable training rows")
    beta, *_ = np.linalg.lstsq(A[tr], target[tr], rcond=None)
    pred = np.full(len(target), np.nan)
    pred[ok] = A[ok] @ beta
    if refit:  # expanding-window refits through the test part
        idx = np.arange(len(target))
        for a in range(split, len(target), refit):
            past = ok & (idx < a)
            b, *_ = np.linalg.lstsq(A[past], target[past], rcond=None)
            cur = ok & (idx >= a) & (idx < a + refit)
            pred[cur] = A[cur] @ b
        beta = b
    return {"pred": pred, "target": target, "beta": beta, "split": split, "ok": ok}


def r2(pred, target, mask):
    m = mask & np.isfinite(pred) & np.isfinite(target)
    if m.sum() < 3:
        return float("nan")
    e = target[m] - pred[m]
    return float(1 - (e @ e) / ((target[m] - target[m].mean()) @ (target[m] - target[m].mean())))


def top_hit_rate(pred, target, mask, q=0.95):
    """Of the test points the forecast puts in its top (1-q), the share that really are in the target's top (1-q)."""
    m = mask & np.isfinite(pred) & np.isfinite(target)
    if m.sum() < 20:
        return float("nan")
    p, t = pred[m], target[m]
    hot_p = p >= np.quantile(p, q)
    hot_t = t >= np.quantile(t, q)
    return float((hot_p & hot_t).sum() / max(hot_p.sum(), 1))


def hourly_activity(counts_per_hour, hour_of_week, train=0.7):
    """Next-hour log trade count: HAR(1, 6, 24) + hour-of-week season vs naive and season alone."""
    y = np.log(counts_per_hour)
    split = int((len(y) - 1) * train)
    season = np.full(len(y), np.nan)
    for k in range(168):  # the season uses training hours only
        tr = (hour_of_week == k) & (np.arange(len(y)) < split) & np.isfinite(y)
        if tr.any():
            season[hour_of_week == k] = y[tr].mean()
    out = {}
    for name, s in (("har", None), ("har_season", season)):
        f = fit_predict(y, (1, 6, 24), train, s, refit=24)
        test = np.arange(len(f["target"])) >= f["split"]
        out[name] = {"r2": r2(f["pred"], f["target"], test), "hit5": top_hit_rate(f["pred"], f["target"], test),
                     "beta": f["beta"].tolist()}
        out["_last"] = f
    f = out.pop("_last")
    test = np.arange(len(f["target"])) >= f["split"]
    naive = y[:-1]
    out["naive"] = {"r2": r2(naive, f["target"], test), "hit5": top_hit_rate(naive, f["target"], test)}
    out["season"] = {"r2": r2(season[1:], f["target"], test), "hit5": top_hit_rate(season[1:], f["target"], test)}
    out["series"] = {"target": f["target"], "pred": f["pred"], "naive": naive, "split": f["split"]}
    return out


def realized_variance(last, per_day=288):
    """Daily realized variance from a 5-minute last-price grid (per_day points a day): sum of squared log returns;
    NaN for days with under 90% of their returns."""
    r = np.diff(np.log(last))
    r = np.concatenate([[np.nan], r]).reshape(-1, per_day)
    ok = np.isfinite(r).sum(1) >= 0.9 * per_day
    rv = np.nansum(r * r, 1) * per_day / np.maximum(np.isfinite(r).sum(1), 1)  # scale up for the few missing
    rv[~ok] = np.nan
    return rv


def daily_volatility(rv, train=0.7):
    """HAR-RV(1, 5, 22) on log RV vs naive."""
    y = np.log(rv)
    f = fit_predict(y, (1, 5, 22), train, refit=1)
    test = np.arange(len(f["target"])) >= f["split"]
    return {"har": {"r2": r2(f["pred"], f["target"], test), "beta": f["beta"].tolist()},
            "naive": {"r2": r2(y[:-1], f["target"], test)},
            "n_test": int((test & f["ok"]).sum()),
            "series": {"target": f["target"], "pred": f["pred"], "split": f["split"]}}


def last_per_block(last, block):
    """Last finite value in each block of `block` minutes (NaN if none)."""
    b = last[: len(last) // block * block].reshape(-1, block)
    idx = block - 1 - np.argmax(np.isfinite(b)[:, ::-1], axis=1)
    v = b[np.arange(len(b)), idx]
    v[~np.isfinite(b).any(1)] = np.nan
    return v
