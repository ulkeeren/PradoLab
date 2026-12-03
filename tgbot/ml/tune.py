"""Hyperparameter search with Optuna, tracked in MLflow.

A study proposes settings (trials) with TPE (a model of which regions gave low loss so far) and minimises the mean
purged-CV log loss over the development samples. The holdout is never touched during the search. After each fold a
trial reports its running mean; MedianPruner stops a trial whose running mean is worse than the median of the
earlier trials at the same fold (after STARTUP_TRIALS complete trials, from the second fold on). The study lives in
<root>/ml/optuna.db: running the same study name again resumes it.

In MLflow the study is a parent run in an experiment of the same name; every trial is a nested run with its params,
per-fold scores, CV means, the out-of-fold backtest and its per-bar returns. When the search stops, the best trial's
settings are evaluated once like a train run (final model, holdout, model logged) on the parent run, which also gets
the honest-deflation numbers: the Deflated Sharpe counting every try on the same data, pruned trials included
(tracking.deflate: dev_dsr, dsr_trials), and the Probability of Backtest Overfitting across the trials' out-of-fold
returns (pbo). A session that completes no new trial does not evaluate again, so the holdout is not looked at again;
each evaluation is counted (holdout_looks) and deflates the holdout's DSR.
"""
import hashlib
import math
import re
import time
import warnings
from pathlib import Path

import numpy as np

from ..backtest.overfit import pbo
from . import config, dataset, models, tracking, train

# The search space: (name, low, high, log scale, integer). Learning rate and the regularisation strengths span
# orders of magnitude, so they are searched on a log scale; the rest of the model settings (n_estimators,
# early_stopping_rounds, seed) and all label / validation / strategy settings stay fixed for the whole study.
SPACE = {
    "xgboost": (
        ("learning_rate", 0.005, 0.3, True, False),
        ("max_depth", 2, 6, False, True),
        ("min_child_weight", 1.0, 300.0, True, False),
        ("subsample", 0.5, 1.0, False, False),
        ("colsample", 0.5, 1.0, False, False),
        ("reg_alpha", 1e-3, 10.0, True, False),
        ("reg_lambda", 1e-3, 100.0, True, False),
    ),
    "lightgbm": (
        ("learning_rate", 0.005, 0.3, True, False),
        ("num_leaves", 3, 63, True, True),
        ("min_data_in_leaf", 20, 2000, True, True),
        ("subsample", 0.5, 1.0, False, False),
        ("colsample", 0.5, 1.0, False, False),
        ("reg_alpha", 1e-3, 10.0, True, False),
        ("reg_lambda", 1e-3, 100.0, True, False),
    ),
}
STARTUP_TRIALS = 5  # trials that always run to the end, so the pruner has a median to compare with
WARMUP_FOLDS = 1  # no pruning on the first fold: one block says little
NAME = re.compile(r"^[0-9A-Za-z_.-]{1,80}$")
CODE = [Path(__file__).with_name(f) for f in ("features.py", "labels.py", "dataset.py", "weights.py", "events.py",
                                              "fracdiff.py", "micro.py")]  # what defines the samples and their weights


def code_hash() -> str:
    """Hash of the code that turns bars into samples (line endings normalised): a resumed study must use the same."""
    h = hashlib.sha256()
    for path in CODE:
        h.update(Path(path).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def suggest(trial, model: str) -> dict:
    return {name: trial.suggest_int(name, lo, hi, log=log) if is_int else trial.suggest_float(name, lo, hi, log=log)
            for name, lo, hi, log, is_int in SPACE[model]}


def space_meta() -> dict:
    return {m: [{"name": n, "low": lo, "high": hi, "log": log, "int": i, "doc": config.BY_NAME[n].doc}
                for n, lo, hi, log, i in space] for m, space in SPACE.items()}


def _fingerprint(bars, cfg) -> dict:
    """What a resumed study must share with its earlier trials: the data and every setting that is not searched."""
    searched = {n for n, *_ in SPACE[cfg["model"]]}
    fixed = {p.name: cfg[p.name] for p in config.PARAMS if p.name not in searched and cfg["model"] in p.models}
    return {"model": cfg["model"], **fixed, "weights": cfg.get("weights", "none"), "sampling": cfg.get("sampling", "every"),
            "symbol": bars.symbol, "kind": bars.kind, "threshold": bars.threshold,
            "bars": len(bars), "start": int(bars.t_open[0]), "end": int(bars.t_close[-1]),
            "holdout_from": cfg.get("holdout_from"), "code": code_hash()}


def run_study(bars, cfg: dict, root, study_name: str | None = None, n_trials: int | None = 20,
              timeout: float | None = None, data: dict | None = None, market=None, progress=None, stop=None) -> dict:
    """Run (or resume) a study; returns the parent run as tracking.load gives it. `timeout` in seconds; `stop` is a
    threading.Event that ends the search after the running trial."""
    models.require()
    import optuna
    progress = progress or (lambda msg, frac, info=None: None)
    name = study_name or f"{cfg['experiment']}-{cfg['model']}"
    if not NAME.match(name):
        raise ValueError(f"bad study name {name!r}: letters, digits, . _ - only")
    if not (n_trials or timeout or stop):
        raise ValueError("give a number of trials or a timeout")
    cfg = {**cfg, "experiment": name}  # one MLflow experiment per study
    ds, sp = dataset.prepare(bars, cfg)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tracking.ml_dir(root).mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)  # heartbeats are marked experimental
        storage = optuna.storages.RDBStorage(tracking.optuna_uri(root), heartbeat_interval=tracking.HEARTBEAT_S,
                                             grace_period=tracking.GRACE_S)  # a killed process's trial can be failed
    study = optuna.create_study(
        study_name=name, storage=storage, direction="minimize", load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=STARTUP_TRIALS, n_warmup_steps=WARMUP_FOLDS))
    # seeded per session: the same seed on resume would replay the first session's random startup draws
    study.sampler = optuna.samplers.TPESampler(seed=cfg["seed"] + len(study.trials))
    fp = _fingerprint(bars, cfg)
    old = study.user_attrs.get("fingerprint")
    if old is not None and old != fp:
        diff = sorted(k for k in fp if old.get(k) != fp[k])
        raise ValueError(f"study {name!r} was run with other data or settings ({', '.join(diff)}): pick another name")
    parent = study.user_attrs.get("mlflow_run_id")
    if parent is None:
        searched = {n for n, *_ in SPACE[cfg["model"]]}
        parent = tracking.start_run(root, name, name, "study",
                                    params={k: v for k, v in config.for_model(cfg).items() if k not in searched},
                                    tags={**tracking.data_tags(bars, data, cfg["model"]), "study": name})
        study.set_user_attr("fingerprint", fp)
        study.set_user_attr("mlflow_run_id", parent)
    else:
        tracking.client(root).update_run(parent, "RUNNING")

    def objective(trial):
        params = suggest(trial, cfg["model"])
        tcfg = {**cfg, **params}
        run = tracking.start_run(root, name, f"trial {trial.number}", "trial", parent=parent, params=params,
                                 tags={"trial": trial.number, "model": cfg["model"]})
        trial.set_user_attr("mlflow_run_id", run)

        def report(k, folds):
            loss = float(np.mean([f["scores"]["model"]["logloss"] for f in folds]))
            tracking.log(root, run, metrics={**train.fold_metrics(folds[-1]), "running_cv_logloss": loss}, step=k + 1)
            trial.report(loss, k)
            if trial.should_prune():
                raise optuna.TrialPruned(f"fold {k + 1}: mean log loss {loss:.4f} is worse than the median")

        try:
            cv = train.cross_validate(ds, sp, tcfg, report=report, explain=False)
            s = train.strategy_check(bars, ds, sp.dev, cv["p"]["model"][sp.dev], tcfg, market)
        except optuna.TrialPruned:
            tracking.log(root, run, tags={"pruned": "true"})
            tracking.end_run(root, run, "KILLED")
            raise
        except BaseException:
            tracking.end_run(root, run, "FAILED")
            raise
        tracking.log(root, run, metrics={**train.flat_scores(cv["cv"], "cv"), **train.flat_scores(cv["cv_u"], "cv", "_u"),
                                         **train.flat_strategy(s, "dev")})
        tracking.log_table(root, run, "returns.parquet", {"log_return": s["returns"]})
        tracking.log_table(root, run, "oof.parquet", {"bar": ds.t0[sp.dev], "y": ds.y[sp.dev],
                                                      "fold": cv["fold_of"][sp.dev], "p_model": cv["p"]["model"][sp.dev]})
        tracking.end_run(root, run)
        return cv["cv"]["model"]["logloss"]

    started, t0 = len(study.trials), time.time()

    def after(st, trial):
        states = [t.state for t in st.trials]
        done = states.count(optuna.trial.TrialState.COMPLETE)
        pruned = states.count(optuna.trial.TrialState.PRUNED)
        best = st.best_value if done else None
        frac = (len(st.trials) - started) / n_trials if n_trials else (time.time() - t0) / timeout if timeout else 0
        progress(f"trial {trial.number} {trial.state.name.lower()}: {done} complete, {pruned} pruned, best CV log loss "
                 f"{'-' if best is None else f'{best:.5f}'}", 0.9 * min(frac, 1.0),
                 {"trials": len(st.trials), "complete": done, "pruned": pruned, "best": best})
        if stop is not None and stop.is_set():
            st.stop()

    complete = lambda: sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)  # noqa: E731
    done_before = complete()
    progress(f"study {name}: {started} earlier trial(s)", 0.0, {"trials": started})
    if stop is None or not stop.is_set():
        study.optimize(objective, n_trials=n_trials, timeout=timeout, callbacks=[after], gc_after_trial=False)
    if complete() == done_before:  # nothing new to evaluate: do not look at the holdout again
        try:
            out = tracking.load(root, parent)
        except ValueError:
            tracking.end_run(root, parent, "KILLED")
            raise ValueError(f"study {name!r}: no trial completed, nothing to evaluate yet") from None
        tracking.end_run(root, parent)
        return out
    return finish(study, bars, cfg, root, data, market, progress)


def finish(study, bars, cfg, root, data=None, market=None, progress=None) -> dict:
    """PBO across the completed trials, then one evaluation of the best settings on the parent run (a holdout look).
    The parent's DSR comes from tracking.deflate: every try on these data, this study's pruned trials included."""
    import optuna
    progress = progress or (lambda msg, frac, info=None: None)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        raise ValueError("no trial completed")
    best = study.best_trial
    # shortcut: holds every completed trial's per-bar returns (8 bytes x bars x trials, ~4 MB for 30 trials on 16k
    # bars); subsample the bars or stream the columns when studies reach thousands of trials
    returns = np.column_stack([tracking.load_table(root, t.user_attrs["mlflow_run_id"], "returns.parquet")["log_return"]
                               for t in complete])
    stats = {"n_trials": len(complete), "pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
             "best_trial": best.number, "best_value": best.value, "pbo": pbo(returns)}
    parent = study.user_attrs["mlflow_run_id"]
    looks = int(tracking.client(root).get_run(parent).data.tags.get("holdout_looks", 0)) + 1
    tracking.log(root, parent, tags={**{f"best.{k}": v for k, v in best.params.items()}, "holdout_looks": looks})
    progress(f"best trial {best.number} (CV log loss {best.value:.5f}): final model and holdout", 0.92)
    out = train.run(bars, {**cfg, **best.params}, root, data, market,
                    lambda msg, frac: progress(f"best settings: {msg}", 0.92 + 0.08 * frac), run_id=parent,
                    study={k: v for k, v in stats.items() if v is not None and math.isfinite(v)})
    return out
