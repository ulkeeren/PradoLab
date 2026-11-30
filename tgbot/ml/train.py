"""One training run: samples -> purged k-fold (out-of-fold predictions, per-fold scores, importance) -> final model
on all development samples -> holdout -> strategy check with costs -> MLflow (tracking.py).

Every fold scores the boosted model against two baselines fit on the same training samples: the majority class
(the training base rate as a constant probability) and a logistic regression. Importance is out of sample: mean
|TreeSHAP| and permutation importance (log-loss increase when one feature column is shuffled) on each test block,
gain from the fold's trees; all averaged over the folds. CV scores (cv_*) are means over the folds, which is also
what an Optuna study minimises. The holdout is touched once, by the final model.
"""
import math
import time

import numpy as np

from ..backtest.engine import backtest, log_returns
from ..backtest.overfit import moments
from . import config, dataset, models, tracking

BASELINES = ("logistic", "majority")
SCORES = ("logloss", "auc", "brier", "accuracy")
STRATEGY_METRICS = ("total_return", "return_before_costs", "benchmark_return", "max_drawdown", "sharpe", "trades",
                    "exposure", "fees", "slippage", "funding")
CHART_POINTS = 1500


def _logloss(y, p) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def importance(model, X, y, rng, repeats: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """(mean |SHAP| per feature, permutation importance per feature) on test samples."""
    shap = np.abs(model.contribs(X)[:, :-1]).mean(axis=0)
    base = _logloss(y, model.predict(X))
    perm = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        Xp = X.copy()
        for _ in range(repeats):
            Xp[:, j] = rng.permutation(X[:, j])
            perm[j] += (_logloss(y, model.predict(Xp)) - base) / repeats
    return shap, perm


def calibration(y, p, bins: int = 10) -> list[dict]:
    """Mean prediction vs observed share of 1s per probability bin (a calibrated model sits on the diagonal)."""
    k = np.clip((p * bins).astype(int), 0, bins - 1)
    return [{"p": float(p[k == b].mean()), "freq": float(y[k == b].mean()), "n": int((k == b).sum())}
            for b in range(bins) if (k == b).any()]


def confusion(y, p) -> list[list[int]]:
    """[[true 0 predicted 0, true 0 predicted 1], [true 1 predicted 0, true 1 predicted 1]] at p > 0.5."""
    hat = p > 0.5
    return [[int((~hat & (y == 0)).sum()), int((hat & (y == 0)).sum())],
            [int((~hat & (y == 1)).sum()), int((hat & (y == 1)).sum())]]


def signal(p, band: float) -> np.ndarray:
    return np.where(p > 0.5 + band, 1.0, np.where(p < 0.5 - band, -1.0, 0.0))


def strategy_check(bars, ds, idx, p, cfg, market=None) -> dict:
    """Backtest of the predictions on the bars they span: long/short/flat by the band, filled at the next bar's open
    with fees, slippage and (with a Market) funding. `returns` = per-bar log returns of the equity."""
    bar = ds.t0[idx]
    a, b = int(bar[0]), int(bar[-1]) + 1
    pos = np.zeros(b - a)
    pos[bar - a] = signal(p, cfg["band"])
    seg = bars[a:b]
    res = backtest(seg, pos, fee_bps=cfg["fee_bps"], slippage_bps=cfg["slippage_bps"], market=market)
    r = log_returns(res.equity)
    sr, skew, kurt = moments(r)
    keep = np.unique(np.r_[np.arange(0, len(seg), max(1, math.ceil(len(seg) / CHART_POINTS))), len(seg) - 1])
    return {"metrics": res.metrics, "sr": sr, "skew": skew, "kurt": kurt, "t": len(r), "returns": r,
            "chart": {"t": seg.t_close[keep], "equity": res.equity[keep], "benchmark": res.benchmark[keep]}}


def flat_scores(scores: dict, prefix: str) -> dict:
    """{"model": {...}, "logistic": {...}} -> {prefix_logloss, prefix_logloss_logistic, ...}."""
    return {f"{prefix}_{s}{'' if name == 'model' else '_' + name}": v[s] for name, v in scores.items() for s in SCORES}


def flat_strategy(s: dict, seg: str) -> dict:
    m = s["metrics"]
    return {**{f"{seg}_{k.replace('total_', '')}": m[k] for k in STRATEGY_METRICS},
            **{f"{seg}_{k}": s[k] for k in ("sr", "skew", "kurt", "t")}, f"{seg}_psr": m["dsr"]}


def fold_metrics(f: dict) -> dict:
    return {**flat_scores(f["scores"], "fold"), "fold_trees": f["trees"]}


def cross_validate(ds, sp, cfg, progress=None, report=None, explain: bool = True) -> dict:
    """Out-of-fold predictions of the model and the baselines on the development samples, per-fold scores and their
    means. `report(k, folds so far)` runs after each fold (an Optuna trial prunes there); `explain` adds importance."""
    progress = progress or (lambda msg, frac: None)
    X, y, n = ds.X, ds.y, len(ds)
    p = {k: np.full(n, np.nan) for k in ("model", *BASELINES)}
    fold_of = np.zeros(n, dtype=np.int64)
    rng = np.random.default_rng(cfg["seed"])
    folds, curves, shap, gain, perm = [], [], [], [], []
    for k, (tr, te) in enumerate(sp.folds):
        progress(f"fold {k + 1}/{len(sp.folds)}: {cfg['model']} + baselines", 0.1 + 0.7 * k / len(sp.folds))
        fit_i, val_i = dataset.inner_split(tr, ds.t0, ds.t1)
        m = models.fit(cfg["model"], X[fit_i], y[fit_i], X[val_i], y[val_i], cfg, ds.names)
        p["model"][te] = m.predict(X[te])
        p["logistic"][te] = models.logistic(X[tr], y[tr], X[te])
        p["majority"][te] = y[tr].mean()
        fold_of[te] = k + 1
        curves.append(m.curve)
        folds.append({"fold": k + 1, "train": len(tr), "fit": len(fit_i), "valid": len(val_i), "test": len(te),
                      "trees": m.curve["trees"], "scores": {name: models.scores(y[te], v[te]) for name, v in p.items()}})
        if explain:
            s, q = importance(m, X[te], y[te], rng)
            g = m.gain()
            shap.append(s)
            perm.append(q)
            gain.append(g / g.sum() if g.sum() > 0 else g)
        if report is not None:
            report(k, folds)
    cv = {name: {s: float(np.mean([f["scores"][name][s] if f["scores"][name][s] is not None else np.nan
                                   for f in folds])) for s in SCORES} for name in p}
    imp = {"features": ds.names, "shap": np.mean(shap, axis=0), "gain": np.mean(gain, axis=0),
           "permutation": np.mean(perm, axis=0)} if explain else None
    return {"p": p, "fold_of": fold_of, "folds": folds, "curves": curves, "cv": cv, "importance": imp}


def run(bars, cfg: dict, root, data: dict | None = None, market=None, progress=None, run_id: str | None = None,
        study: dict | None = None) -> dict:
    """Train, evaluate and log one config (`cfg` from config.resolve) as a new MLflow train run; returns what
    tracking.load gives. A study passes its parent `run_id` and `study` metrics (trial counts, DSR over all trials,
    PBO), which replace the experiment-wide deflation of train runs."""
    models.require()
    progress = progress or (lambda msg, frac: None)
    t_start = time.perf_counter()
    kind = cfg["model"]
    progress("labelling", 0.05)
    ds = dataset.build(bars, **cfg)
    sp = dataset.split(ds.t0, ds.t1, cfg["folds"], cfg["embargo"])
    if run_id is None:
        run_id = tracking.start_run(root, cfg["experiment"], f"{kind} {bars.symbol} {bars.kind}", "train",
                                    params=config.for_model(cfg),
                                    tags=tracking.data_tags(bars, data, kind))
    try:
        cv = cross_validate(ds, sp, cfg, progress)
        X, y, p = ds.X, ds.y, cv["p"]
        progress("final model on all development samples", 0.82)
        fit_i, val_i = dataset.inner_split(sp.dev, ds.t0, ds.t1)
        final = models.fit(kind, X[fit_i], y[fit_i], X[val_i], y[val_i], cfg, ds.names)
        dev, h = sp.dev, sp.holdout
        p["model"][h] = final.predict(X[h])
        p["logistic"][h] = models.logistic(X[dev], y[dev], X[h])
        p["majority"][h] = y[dev].mean()

        progress("strategy check: backtest with costs", 0.9)
        strat = {seg: strategy_check(bars, ds, idx, p["model"][idx], cfg, market)
                 for seg, idx in (("dev", dev), ("holdout", h))}
        holdout = {name: models.scores(y[h], v[h]) for name, v in p.items()}
        summary = dataset.summary(ds, sp, bars)
        details = {
            "created": int(time.time() * 1000), "model": kind, "features": ds.names,
            "data": {**(data or {}), "symbol": bars.symbol, "kind": bars.kind, "threshold": bars.threshold,
                     "bars": len(bars), "start": int(bars.t_open[0]), "end": int(bars.t_close[-1])},
            "dataset": summary, "cv": cv["cv"], "oof": {name: models.scores(y[dev], v[dev]) for name, v in p.items()},
            "holdout": holdout, "final": {"trees": final.curve["trees"], "fit": len(fit_i), "valid": len(val_i)},
            "folds": cv["folds"], "curves": [*cv["curves"], final.curve],
            "calibration": {"oof": calibration(y[dev], p["model"][dev]), "holdout": calibration(y[h], p["model"][h])},
            "confusion": {"oof": confusion(y[dev], p["model"][dev]), "holdout": confusion(y[h], p["model"][h])},
            "equity": {seg: s["chart"] for seg, s in strat.items()},
            "versions": tracking.versions(), "git": tracking.git_commit(),
            "seconds": round(time.perf_counter() - t_start, 1),
        }
        progress("logging to MLflow", 0.95)
        for f in cv["folds"]:
            tracking.log(root, run_id, metrics=fold_metrics(f), step=f["fold"])
        tracking.log(root, run_id, metrics={
            **flat_scores(cv["cv"], "cv"), **flat_scores(holdout, "holdout"),
            **{k: v for seg, s in strat.items() for k, v in flat_strategy(s, seg).items()},
            "samples": len(ds), "dev": len(dev), "holdout": len(h), "trees": final.curve["trees"],
            "seconds": details["seconds"]},
            series={"curve_train_logloss": final.curve["train"], "curve_valid_logloss": final.curve["valid"]})
        rows = np.r_[dev, h]
        tracking.log_table(root, run_id, "oof.parquet", {
            "bar": ds.t0[rows], "t_close": bars.t_close[ds.t0[rows]], "t1_bar": ds.t1[rows], "y": y[rows],
            "touch": ds.touch[rows], "ret": ds.ret[rows], "fold": cv["fold_of"][rows],
            "holdout": np.r_[np.zeros(len(dev), bool), np.ones(len(h), bool)], **{f"p_{k}": v[rows] for k, v in p.items()}})
        tracking.log_json(root, run_id, "config.json", cfg)
        tracking.log_json(root, run_id, "importance.json", cv["importance"])
        tracking.log_json(root, run_id, "backtest.json", {seg: {k: v for k, v in s.items() if k not in ("chart", "returns")}
                                                          for seg, s in strat.items()})
        tracking.log_json(root, run_id, "details.json", details)
        if study is not None:
            tracking.log(root, run_id, metrics={**study, "holdout_dsr": strat["holdout"]["metrics"]["dsr"]})
        else:  # DSR as of now (the experiment's train runs so far); reads recompute it as more runs are added
            row = next(r for r in tracking.list_runs(root, cfg["experiment"]) if r["id"] == run_id)
            tracking.log(root, run_id, metrics={k: row[k] for k in ("dev_dsr", "holdout_dsr", "dsr_trials")})
        tracking.log_model(root, run_id, final)
        tracking.end_run(root, run_id)
    except BaseException:
        tracking.end_run(root, run_id, "FAILED")
        raise
    return tracking.load(root, run_id)
