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
from ..backtest.overfit import cpcv, deflated_sharpe, moments, pbo
from . import config, dataset, events, models, tracking, weights

BASELINES = ("logistic", "majority")
SCORES = ("logloss", "auc", "brier", "accuracy")
STRATEGY_METRICS = ("total_return", "return_before_costs", "benchmark_return", "max_drawdown", "sharpe", "trades",
                    "exposure", "fees", "slippage", "funding")
CHART_POINTS = 1500


def _logloss(y, p, w=None) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    w = None if w is None or not np.sum(w) > 0 else w
    return float(-np.average(y * np.log(p) + (1 - y) * np.log(1 - p), weights=w))


def fit_weights(ds, idx, cfg, key, draw: bool = True):
    """Training weights of the samples `idx` (time-ordered), or None when unweighted. The weighting's base weights
    (uniqueness, return attribution, ones for none; for seqboot the copies a sequential bootstrap of them draws,
    per instrument, with its own generator seeded by (seed, *key)), times the time decay over these samples, scaled
    to mean 1 here: no sample outside the training set shapes them. draw=False (an early-stopping block) uses
    uniqueness instead of a bootstrap."""
    mode, decay = cfg.get("weights", "none"), cfg.get("decay", 1.0)
    if mode == "none" and decay == 1:
        return None
    if mode == "seqboot" and draw:
        rng = np.random.default_rng([cfg["seed"], *key])
        group = None if ds.group is None else ds.group[idx]
        base = np.bincount(weights.sequential_bootstrap(ds.t0[idx], ds.t1[idx], rng=rng, group=group),
                           minlength=len(idx)).astype(float)
    elif mode == "none":
        base = np.ones(len(idx))
    else:
        base = (ds.u if mode == "seqboot" else ds.w)[idx]
    w = base * weights.time_decay(ds.u[idx], decay)
    return w * len(w) / w.sum() if w.sum() > 0 else None


def _scores(y, p, idx, ds) -> tuple[dict, dict]:
    """The two yardsticks every run is scored on, whatever its training weights: unweighted, and by uniqueness."""
    return {k: models.scores(y[idx], v[idx]) for k, v in p.items()}, \
        {k: models.scores(y[idx], v[idx], None if ds.u is None else ds.u[idx]) for k, v in p.items()}


def _base_rate(y, w):
    return float(np.average(y, weights=w)) if w is not None and w.sum() > 0 else float(y.mean())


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
    with fees, slippage and (with a Market) funding. Sampling every bar re-decides on every bar; with event sampling
    each event's bet is held until its barrier touch, overlapping bets averaged. `returns` = per-bar log returns of
    the equity, `t` their bars' close times."""
    bar = ds.t0[idx]
    if cfg.get("sampling", "every") == "every":
        a, b = int(bar[0]), int(bar[-1]) + 1
        pos = np.zeros(b - a)
        pos[bar - a] = signal(p, cfg["band"])
    else:
        a, b = int(bar[0]), int(max(bar[-1], ds.t1[idx].max())) + 1
        pos = events.average_active(b - a, 1, bar - a, ds.t1[idx] - a, np.zeros(len(idx), np.int64),
                                    signal(p, cfg["band"]))[:, 0]
    seg = bars[a:b]
    res = backtest(seg, pos, fee_bps=cfg["fee_bps"], slippage_bps=cfg["slippage_bps"], market=market)
    r = log_returns(res.equity)
    sr, skew, kurt = moments(r)
    keep = np.unique(np.r_[np.arange(0, len(seg), max(1, math.ceil(len(seg) / CHART_POINTS))), len(seg) - 1])
    return {"metrics": res.metrics, "sr": sr, "skew": skew, "kurt": kurt, "t": len(r), "returns": r,
            "times": seg.t_close[1:],
            "chart": {"t": seg.t_close[keep], "equity": res.equity[keep], "benchmark": res.benchmark[keep]}}


def flat_scores(scores: dict, prefix: str, tag: str = "") -> dict:
    """{"model": {...}, "logistic": {...}} -> {prefix_logloss<tag>, prefix_logloss<tag>_logistic, ...}; tag "_u" for
    the scores by uniqueness."""
    return {f"{prefix}_{s}{tag}{'' if name == 'model' else '_' + name}": v[s] for name, v in scores.items()
            for s in SCORES}


def flat_strategy(s: dict, seg: str) -> dict:
    m = s["metrics"]
    return {**{f"{seg}_{k.replace('total_', '')}": m[k] for k in STRATEGY_METRICS},
            **{f"{seg}_{k}": s[k] for k in ("sr", "skew", "kurt", "t")}, f"{seg}_psr": m["dsr"]}


def fold_metrics(f: dict) -> dict:
    return {**flat_scores(f["scores"], "fold"), **flat_scores(f["scores_u"], "fold", "_u"), "fold_trees": f["trees"]}


def cross_validate(ds, sp, cfg, progress=None, report=None, explain: bool = True) -> dict:
    """Out-of-fold predictions of the model and the baselines on the development samples, per-fold scores and their
    means. `report(k, folds so far)` runs after each fold (an Optuna trial prunes there); `explain` adds importance."""
    progress = progress or (lambda msg, frac: None)
    X, y, n = ds.X, ds.y, len(ds)
    p = {k: np.full(n, np.nan) for k in ("model", *BASELINES)}
    fold_of = np.zeros(n, dtype=np.int64)
    rng = np.random.default_rng(cfg["seed"])  # permutation importance only: the weights have their own generators
    folds, curves, shap, gain, perm = [], [], [], [], []
    for k, (tr, te) in enumerate(sp.folds):
        progress(f"fold {k + 1}/{len(sp.folds)}: {cfg['model']} + baselines", 0.1 + 0.7 * k / len(sp.folds))
        fit_i, val_i = dataset.inner_split(tr, ds.t0, ds.t1)
        m = models.fit(cfg["model"], X[fit_i], y[fit_i], X[val_i], y[val_i], cfg, ds.names,
                       fit_weights(ds, fit_i, cfg, (k, 0)), fit_weights(ds, val_i, cfg, (k, 1), draw=False))
        p["model"][te] = m.predict(X[te])
        w_tr = fit_weights(ds, tr, cfg, (k, 2))
        p["logistic"][te] = models.logistic(X[tr], y[tr], X[te], w_tr)
        p["majority"][te] = _base_rate(y[tr], w_tr)
        fold_of[te] = k + 1
        curves.append(m.curve)
        folds.append({"fold": k + 1, "train": len(tr), "fit": len(fit_i), "valid": len(val_i), "test": len(te),
                      "trees": m.curve["trees"], **dict(zip(("scores", "scores_u"), _scores(y, p, te, ds)))})
        if explain:
            s, q = importance(m, X[te], y[te], rng)
            g = m.gain()
            shap.append(s)
            perm.append(q)
            gain.append(g / g.sum() if g.sum() > 0 else g)
        if report is not None:
            report(k, folds)
    mean = lambda key: {name: {s: float(np.mean([f[key][name][s] if f[key][name][s] is not None else np.nan  # noqa: E731
                                                for f in folds])) for s in SCORES} for name in p}
    imp = {"features": ds.names, "shap": np.mean(shap, axis=0), "gain": np.mean(gain, axis=0),
           "permutation": np.mean(perm, axis=0)} if explain else None
    return {"p": p, "fold_of": fold_of, "folds": folds, "curves": curves, "cv": mean("scores"), "cv_u": mean("scores_u"),
            "importance": imp}


def cpcv_paths(bars, ds, sp, cfg, market=None, progress=None, tries: int = 1) -> dict:
    """CPCV on the development samples (overfit.cpcv: cpcv_groups groups, cpcv_k test groups, the run's embargo): a
    model per split trained on its purged and embargoed samples, then per backtest path its out-of-sample log loss
    and AUC (unweighted) and its strategy's Sharpe after costs, with its Deflated Sharpe for `tries` settings
    tried on these samples (a study's trials: then the paths are not out of sample of that choice).
    Returns {n_groups, k, splits, after_selection, selected_from, paths: [...]}."""
    progress = progress or (lambda msg, frac: None)
    dev, X, y = sp.dev, ds.X, ds.y
    cv = cpcv(ds.t0[dev], ds.t1[dev], cfg["cpcv_groups"], cfg["cpcv_k"], cfg["embargo"])
    preds = []
    for s, (tr, te) in enumerate(cv["splits"]):
        progress(f"CPCV split {s + 1}/{len(cv['splits'])}", 0.6 + 0.2 * s / len(cv["splits"]))
        tr, te = dev[tr], dev[te]
        fit_i, val_i = dataset.inner_split(tr, ds.t0, ds.t1)
        m = models.fit(cfg["model"], X[fit_i], y[fit_i], X[val_i], y[val_i], cfg, ds.names,
                       fit_weights(ds, fit_i, cfg, (1000 + s, 0)), fit_weights(ds, val_i, cfg, (1000 + s, 1), draw=False))
        p = np.full(len(ds), np.nan)
        p[te] = m.predict(X[te])
        preds.append(p)
    paths = []
    for row in cv["paths"]:
        p = np.full(len(ds), np.nan)
        for g, s in enumerate(row):
            idx = dev[cv["groups"][g]]
            p[idx] = preds[s][idx]
        sc = models.scores(y[dev], p[dev])
        st = strategy_check(bars, ds, dev, p[dev], cfg, market)
        paths.append({"logloss": sc["logloss"], "auc": sc["auc"], "sharpe": st["metrics"]["sharpe"], "sr": st["sr"],
                      "dsr": deflated_sharpe(st["returns"], tries),
                      "return": st["metrics"]["total_return"], "return_before_costs": st["metrics"]["return_before_costs"]})
    return {"n_groups": cfg["cpcv_groups"], "k": cfg["cpcv_k"], "splits": len(cv["splits"]), "paths": paths,
            "after_selection": tries > 1, "selected_from": tries}


def cpcv_metrics(c: dict) -> dict:
    sh = np.array([x["sharpe"] for x in c["paths"]], dtype=float)
    return {"cpcv_paths": len(sh), "cpcv_sharpe_mean": float(np.nanmean(sh)), "cpcv_sharpe_std": float(np.nanstd(sh)),
            "cpcv_sharpe_min": float(np.nanmin(sh)), "cpcv_sharpe_max": float(np.nanmax(sh)),
            "cpcv_logloss_mean": float(np.mean([x["logloss"] for x in c["paths"]]))}


def run(bars, cfg: dict, root, data: dict | None = None, market=None, progress=None, run_id: str | None = None,
        study: dict | None = None) -> dict:
    """Train, evaluate and log one config (`cfg` from config.resolve) as a new MLflow train run; returns what
    tracking.load gives. A study passes its parent `run_id` and `study` metrics (trial counts, best value, PBO)."""
    models.require()
    progress = progress or (lambda msg, frac: None)
    t_start = time.perf_counter()
    kind = cfg["model"]
    progress("labelling", 0.05)
    ds, sp = dataset.prepare(bars, cfg)
    if run_id is None:
        run_id = tracking.start_run(root, cfg["experiment"], f"{kind} {bars.symbol} {bars.kind}", "train",
                                    params=config.for_model(cfg),
                                    tags={**tracking.data_tags(bars, data, kind), "holdout_looks": 1})
    try:
        cv = cross_validate(ds, sp, cfg, progress)
        X, y, p = ds.X, ds.y, cv["p"]
        progress("final model on all development samples", 0.82)
        fit_i, val_i = dataset.inner_split(sp.dev, ds.t0, ds.t1)
        k = len(sp.folds)  # the final model's generators come after the folds'
        final = models.fit(kind, X[fit_i], y[fit_i], X[val_i], y[val_i], cfg, ds.names,
                           fit_weights(ds, fit_i, cfg, (k, 0)), fit_weights(ds, val_i, cfg, (k, 1), draw=False))
        dev, h = sp.dev, sp.holdout
        p["model"][h] = final.predict(X[h])
        w_dev = fit_weights(ds, dev, cfg, (k, 2))
        p["logistic"][h] = models.logistic(X[dev], y[dev], X[h], w_dev)
        p["majority"][h] = _base_rate(y[dev], w_dev)

        progress("strategy check: backtest with costs", 0.9)
        strat = {seg: strategy_check(bars, ds, idx, p["model"][idx], cfg, market)
                 for seg, idx in (("dev", dev), ("holdout", h))}
        holdout, holdout_u = _scores(y, p, h, ds)
        tries = int((study or {}).get("n_trials", 1) + (study or {}).get("pruned", 0))
        cp = cpcv_paths(bars, ds, sp, cfg, market, progress, tries) if cfg.get("cpcv_groups") else None
        summary = dataset.summary(ds, sp, bars)
        details = {
            "created": int(time.time() * 1000), "model": kind, "features": ds.names,
            "data": {**(data or {}), "symbol": bars.symbol, "kind": bars.kind, "threshold": bars.threshold,
                     "bars": len(bars), "start": int(bars.t_open[0]), "end": int(bars.t_close[-1])},
            "dataset": summary, "cv": cv["cv"], "cv_u": cv["cv_u"], **dict(zip(("oof", "oof_u"), _scores(y, p, dev, ds))), "holdout_u": holdout_u,
            "holdout": holdout, "final": {"trees": final.curve["trees"], "fit": len(fit_i), "valid": len(val_i)},
            "folds": cv["folds"], "curves": [*cv["curves"], final.curve],
            "calibration": {"oof": calibration(y[dev], p["model"][dev]), "holdout": calibration(y[h], p["model"][h])},
            "confusion": {"oof": confusion(y[dev], p["model"][dev]), "holdout": confusion(y[h], p["model"][h])},
            "equity": {seg: s["chart"] for seg, s in strat.items()},
            "versions": tracking.versions(), "git": tracking.git_commit(),
            "seconds": round(time.perf_counter() - t_start, 1), "cpcv": cp,
        }
        progress("logging to MLflow", 0.95)
        for f in cv["folds"]:
            tracking.log(root, run_id, metrics=fold_metrics(f), step=f["fold"])
        tracking.log(root, run_id, metrics={
            **flat_scores(cv["cv"], "cv"), **flat_scores(holdout, "holdout"),
            **flat_scores(cv["cv_u"], "cv", "_u"), **flat_scores(holdout_u, "holdout", "_u"),
            **{k: v for seg, s in strat.items() for k, v in flat_strategy(s, seg).items()},
            **weights.stats(w_dev if w_dev is not None else np.ones(len(dev)), ds.u[dev] if ds.u is not None else []),
            **(cpcv_metrics(cp) if cp else {}),
            "samples": len(ds), "dev": len(dev), "holdout": len(h), "trees": final.curve["trees"],
            "seconds": details["seconds"]},
            series={"curve_train_logloss": final.curve["train"], "curve_valid_logloss": final.curve["valid"]})
        rows = np.r_[dev, h]
        tracking.log_table(root, run_id, "returns.parquet", {"t": strat["dev"]["times"],  # for log_pbo
                                                             "log_return": strat["dev"]["returns"]})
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
            tracking.log(root, run_id, metrics=study)
        # DSR as of now, over every try and holdout look on these data so far; reads recompute it as more are added
        row = next(r for r in tracking.list_runs(root) if r["id"] == run_id)
        tracking.log(root, run_id, metrics={k: row[k] for k in ("dev_dsr", "holdout_dsr", "dsr_trials", "holdout_looks")})
        tracking.log_model(root, run_id, final)
        tracking.end_run(root, run_id)
    except BaseException:
        tracking.end_run(root, run_id, "FAILED")
        raise
    return tracking.load(root, run_id)


def log_pbo(root, run_ids: list) -> float:
    """PBO across train runs on the same data (e.g. one command's models x weightings x samplings) from their
    out-of-fold strategy returns on the bars they all span (event-sampled runs start and end on other bars); logged
    as `pbo` on each run. Returns it (NaN with fewer than two runs)."""
    tables = [tracking.load_table(root, r, "returns.parquet") for r in run_ids]
    if all("t" in x for x in tables):
        common = tables[0]["t"]
        for x in tables[1:]:
            common = np.intersect1d(common, x["t"])
        cols = [x["log_return"][np.isin(x["t"], common)] for x in tables]
    else:  # runs from before the close times were kept
        cols = [x["log_return"] for x in tables]
    n = min(map(len, cols), default=0)
    value = pbo(np.column_stack([c[:n] for c in cols])) if len(cols) > 1 and n else math.nan
    for r in run_ids:
        tracking.log(root, r, metrics={"pbo": value})
    return value


def log_common(root, run_ids: list, bars_kept) -> dict:
    """Score train runs on the same samples: the bars in `bars_kept` (e.g. the CUSUM events) that every run
    predicted, out of fold and on the holdout; logged as common_logloss / common_logloss_majority / common_auc /
    common_n and holdout_common_* on each run, so runs with different samplings compare on one yardstick."""
    tables = {r: tracking.load_table(root, r, "oof.parquet") for r in run_ids}
    out = {r: {} for r in run_ids}
    for seg, hold in (("dev", False), ("holdout", True)):
        common = set(np.asarray(bars_kept).tolist())
        for x in tables.values():
            common &= set(x["bar"][x["holdout"] == hold].tolist())
        keep = np.array(sorted(common), dtype=np.int64)
        for r, x in tables.items():
            m = (x["holdout"] == hold) & np.isin(x["bar"], keep)
            sm, sb = models.scores(x["y"][m], x["p_model"][m]), models.scores(x["y"][m], x["p_majority"][m])
            out[r][seg] = {"model": sm["logloss"], "majority": sb["logloss"], "auc": sm["auc"], "n": int(m.sum())}
            pre = "common" if seg == "dev" else "holdout_common"
            tracking.log(root, r, metrics={f"{pre}_logloss": sm["logloss"], f"{pre}_logloss_majority": sb["logloss"],
                                           f"{pre}_auc": sm["auc"], f"{pre}_n": int(m.sum())})
    return out
