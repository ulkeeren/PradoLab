"""Experiment tracking in MLflow: the one place runs are stored.

Store: SQLite at <root>/ml/mlflow.db, artifacts under <root>/ml/mlartifacts/<experiment>/. An MLflow experiment
groups the runs of one topic (default SYMBOL-bars) or of one Optuna study. Runs are tagged by `run_type`:
- train: one model with one config, fully evaluated (CV, final model, holdout, backtest);
- study: an Optuna study's parent run; when the search ends it holds the best settings' full evaluation;
- trial: one Optuna trial, nested under its study (CV only).
Everything is logged explicitly (no autolog): params = the config; tags = data range, bars, git commit, package
versions; metrics = per-fold scores (step = fold), their means (cv_*), holdout scores, backtest results and the final
model's learning curve (step = boosting round); artifacts = config.json, importance.json, backtest.json, details.json
(what the UI draws), oof.parquet; the model through mlflow.xgboost (JSON) / mlflow.lightgbm (text), never pickle.
The Deflated Sharpe of train runs is recomputed on every read: the train runs of an experiment are its trials.
"""
import math
import os
import platform
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..backtest.overfit import expected_max_sharpe, psr

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")  # no tqdm bars on every artifact read
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # MLflow prints an editor hint on every import otherwise

RUN_ID = re.compile(r"^[0-9a-f]{32}$")
PACKAGES = ("numpy", "pyarrow", "xgboost", "lightgbm", "scikit-learn", "mlflow", "optuna")
REPO = Path(__file__).resolve().parents[2]
SEGMENTS = ("dev", "holdout")
MLFLOW_PORT, DASHBOARD_PORT = 5000, 8080
TABLE = ("samples", "cv_logloss", "cv_logloss_majority", "cv_logloss_logistic", "cv_auc", "cv_auc_logistic",
         "holdout_logloss", "holdout_logloss_majority", "holdout_auc", "dev_return", "dev_sharpe", "dev_dsr",
         "holdout_return", "holdout_sharpe", "holdout_dsr", "dsr_trials", "pbo", "n_trials", "pruned", "best_value",
         "trees")


def ml_dir(root) -> Path:
    return Path(root).resolve() / "ml"


def tracking_uri(root) -> str:
    return "sqlite:///" + (ml_dir(root) / "mlflow.db").as_posix()


def artifact_root(root) -> Path:
    return ml_dir(root) / "mlartifacts"


def optuna_uri(root) -> str:
    return "sqlite:///" + (ml_dir(root) / "optuna.db").as_posix()


def client(root):
    """MlflowClient on the root's store; also points the fluent API (log_model, register_model) at it."""
    import mlflow
    ml_dir(root).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri(root))
    return mlflow.MlflowClient()


def experiment_id(c, root, name: str) -> str:
    exp = c.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    slug = re.sub(r"[^0-9A-Za-z_-]+", "-", name).strip("-") or "experiment"
    return c.create_experiment(name, artifact_location=(artifact_root(root) / slug).as_uri())


def versions() -> dict:
    out = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def git_commit() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=10).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD") or None,
                "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def data_tags(bars, data: dict | None, model: str) -> dict:
    iso = lambda ms: datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    git = git_commit()
    return {"model": model, "symbol": bars.symbol, "bar_kind": bars.kind, "bar_threshold": f"{bars.threshold:.10g}",
            "bars": len(bars), "data_start": iso(int(bars.t_open[0])), "data_end": iso(int(bars.t_close[-1])),
            "exchange": (data or {}).get("exchange", ""), "git_commit": git["commit"] or "", "git_dirty": git["dirty"],
            **{f"version.{k}": v for k, v in versions().items() if v}}


# --- writing ---------------------------------------------------------------------------------------------------------

def start_run(root, experiment: str, name: str, run_type: str, parent: str | None = None, params: dict | None = None,
              tags: dict | None = None) -> str:
    c = client(root)
    tags = {"run_type": run_type, **(tags or {}), **({"mlflow.parentRunId": parent} if parent else {})}
    run_id = c.create_run(experiment_id(c, root, experiment), run_name=name,
                          tags={k: str(v) for k, v in tags.items()}).info.run_id
    if params:
        log(root, run_id, params=params)
    return run_id


def log(root, run_id: str, params: dict | None = None, metrics: dict | None = None, tags: dict | None = None,
        step: int = 0, series: dict | None = None):
    """Params, tags and metrics in batches; `series` = {name: values} logged with step = 1, 2, ... (e.g. rounds).
    None and non-finite values are skipped."""
    from mlflow.entities import Metric, Param, RunTag
    ts = int(time.time() * 1000)
    ok = lambda v: v is not None and math.isfinite(float(v))  # noqa: E731
    ms = [Metric(k, float(v), ts, step) for k, v in (metrics or {}).items() if ok(v)]
    for k, values in (series or {}).items():
        ms += [Metric(k, float(v), ts, i + 1) for i, v in enumerate(values) if ok(v)]
    ps = [Param(k, str(v)) for k, v in (params or {}).items()]
    tg = [RunTag(k, str(v)) for k, v in (tags or {}).items()]
    c = client(root)
    for i in range(0, max(len(ms), 1), 1000):  # MLflow takes at most 1000 metrics per batch
        c.log_batch(run_id, metrics=ms[i:i + 1000], params=ps if i == 0 else [], tags=tg if i == 0 else [])


def log_json(root, run_id: str, name: str, obj):
    from ..ui.server import jsonable  # lazy: the UI server imports this module
    client(root).log_dict(run_id, jsonable(obj), name)


def log_table(root, run_id: str, name: str, cols: dict):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / name
        pq.write_table(pa.table(cols), path)
        client(root).log_artifact(run_id, str(path))


def log_model(root, run_id: str, model) -> str:
    """The final model in its library's native format; returns its models:/ URI (also tagged as model_uri)."""
    import mlflow
    client(root)
    pins = [f"{model.kind}=={metadata.version(model.kind)}"]  # skips MLflow's slow requirement inference
    with mlflow.start_run(run_id=run_id, nested=True):  # the flavours log into the active run
        if model.kind == "xgboost":
            info = mlflow.xgboost.log_model(model.booster, name="model", model_format="json", pip_requirements=pins)
        else:
            info = mlflow.lightgbm.log_model(model.booster, name="model", pip_requirements=pins)
    log(root, run_id, tags={"model_uri": info.model_uri})
    return info.model_uri


def end_run(root, run_id: str, status: str = "FINISHED"):
    client(root).set_terminated(run_id, status)


def register(root, run_id: str, name: str | None = None, alias: str = "champion") -> dict:
    """Register the run's model in the Model Registry as a new version of `name` and point `alias` at it."""
    import mlflow
    run = _run(root, run_id)
    uri = run.data.tags.get("model_uri")
    if not uri:
        raise ValueError(f"run {run_id} has no model (trial runs keep none)")
    if not re.fullmatch(r"[0-9A-Za-z_][0-9A-Za-z_.-]{0,99}", alias):
        raise ValueError(f"bad alias {alias!r}")
    name = (name or "").strip() or re.sub(r"[^0-9A-Za-z_.-]+", "-", f"tgbot-{run.data.tags.get('symbol')}-"
                                         f"{run.data.tags.get('bar_kind')}-{run.data.tags.get('model')}")
    mv = mlflow.register_model(uri, name)
    c = client(root)
    c.set_registered_model_alias(name, alias, mv.version)
    log(root, run_id, tags={"registered_as": f"{name} v{mv.version} @{alias}"})
    return {"name": name, "version": int(mv.version), "alias": alias, "uri": f"models:/{name}@{alias}"}


# --- reading ---------------------------------------------------------------------------------------------------------

def _run(root, run_id):
    from mlflow.exceptions import MlflowException
    if not isinstance(run_id, str) or not RUN_ID.match(run_id):
        raise ValueError(f"bad run id {run_id!r}")
    try:
        return client(root).get_run(run_id)
    except MlflowException:
        raise ValueError(f"no run {run_id!r} in {tracking_uri(root)}") from None


def _row(r, experiments: dict) -> dict:
    m, t = r.data.metrics, r.data.tags
    return {"id": r.info.run_id, "name": r.info.run_name, "experiment": experiments[r.info.experiment_id],
            "status": r.info.status, "start": r.info.start_time, "run_type": t.get("run_type"), "model": t.get("model"),
            "symbol": t.get("symbol"), "kind": t.get("bar_kind"), "registered": t.get("registered_as"),
            **{k: m.get(k) for k in TABLE},
            "moments": {seg: {k: m.get(f"{seg}_{k}") for k in ("sr", "skew", "kurt", "t")} for seg in SEGMENTS}}


def list_runs(root, experiment: str | None = None) -> list[dict]:
    """Train and study runs (not trials), oldest first, as flat rows with the current Deflated Sharpe."""
    c = client(root)
    exps = {e.experiment_id: e.name for e in c.search_experiments()}
    ids = [i for i, n in exps.items() if experiment is None or n == experiment]
    if not ids:
        return []
    runs = c.search_runs(ids, filter_string="tags.run_type != 'trial'", order_by=["attributes.start_time ASC"],
                         max_results=5000)
    rows = [_row(r, exps) for r in runs]
    deflate(rows)
    return rows


def deflate(rows: list[dict]):
    """dev_dsr / holdout_dsr / dsr_trials of train runs: P(true Sharpe > the best Sharpe as many zero-edge runs as
    their experiment holds would show by luck). Study runs keep what the study logged (its trials are the count)."""
    groups = {}
    for r in rows:
        if r["run_type"] == "train" and r["status"] != "FAILED":  # a crashed run produced no result to pick
            groups.setdefault(r["experiment"], []).append(r)
    for group in groups.values():
        for seg in SEGMENTS:
            stats = [r["moments"][seg] for r in group]
            srs = [s["sr"] for s in stats if s["sr"] is not None and math.isfinite(s["sr"])]
            var = float(np.var(srs, ddof=1)) if len(srs) > 1 else None
            for r, s in zip(group, stats):
                d = math.nan
                if s["sr"] is not None and s["t"] and s["t"] > 1:
                    d = psr(s["sr"], int(s["t"]), s["skew"], s["kurt"],
                            expected_max_sharpe(len(group), var if var else 1 / (s["t"] - 1)))
                r[f"{seg}_dsr"] = d if math.isfinite(d) else None
        for r in group:
            r["dsr_trials"] = len(group)


def load(root, run_id: str) -> dict:
    """Everything the UI shows for one train or study run."""
    import mlflow
    run = _run(root, run_id)
    if run.data.tags.get("run_type") == "trial":
        raise ValueError("trial runs keep only CV metrics: open them in the MLflow UI")
    base = run.info.artifact_uri
    try:
        out = {name: mlflow.artifacts.load_dict(f"{base}/{name}.json")
               for name in ("details", "config", "importance", "backtest")}
    except Exception:
        raise ValueError(f"run {run_id} has no results yet (still running or failed)") from None
    exp = client(root).get_experiment(run.info.experiment_id).name
    row = next(r for r in list_runs(root, exp) if r["id"] == run_id)
    strategy = out["backtest"]
    for seg in SEGMENTS:
        strategy[seg]["dsr"] = row[f"{seg}_dsr"]
    return {**out["details"], "config": out["config"], "importance": out["importance"], "strategy": strategy,
            "id": run_id, "name": run.info.run_name, "experiment": exp, "run_type": row["run_type"],
            "trials": row["dsr_trials"], "study": {k: row[k] for k in ("n_trials", "pruned", "best_value", "pbo")},
            "dev_psr": run.data.metrics.get("dev_psr"), "registered": row["registered"],
            "model_uri": run.data.tags.get("model_uri")}


def load_table(root, run_id: str, name: str) -> dict:
    import mlflow
    with tempfile.TemporaryDirectory() as d:
        path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name, dst_path=d)
        t = pq.read_table(path)
    return {c: t[c].to_numpy() for c in t.column_names}


def load_model(root, uri: str):
    """A logged or registered model (runs:/, models:/name@alias, models:/m-...) as a models.Model."""
    import mlflow
    from .models import Model
    client(root)
    flavors = mlflow.models.get_model_info(uri).flavors
    if "xgboost" in flavors:
        b = mlflow.xgboost.load_model(uri)
        return Model("xgboost", b, b.feature_names)
    b = mlflow.lightgbm.load_model(uri)
    return Model("lightgbm", b, b.feature_name())
