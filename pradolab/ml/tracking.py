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
The Deflated Sharpe is recomputed on every read over every model tried on the same data (data fingerprint: symbol,
bars, range, holdout start, label settings), whatever the experiment is called: train runs plus study trials, pruned
ones included. The holdout's DSR counts every look at that holdout (each train run and each study evaluation).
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
STALE_S = 3600  # a RUNNING run with no activity for this long was left behind by a killed process
HEARTBEAT_S, GRACE_S = 60, 180  # Optuna trial heartbeat: a trial silent for GRACE_S is dead
FINGERPRINT = (("tags", "symbol"), ("tags", "bar_kind"), ("tags", "bar_threshold"), ("tags", "data_start"),
               ("tags", "data_end"), ("params", "holdout_from"), ("params", "pt"), ("params", "sl"),
               ("params", "max_bars"), ("params", "vol_span"))
TABLE = ("samples", "cv_logloss", "cv_logloss_majority", "cv_logloss_logistic", "cv_auc", "cv_auc_logistic",
         "cv_logloss_u", "cv_logloss_u_majority", "holdout_logloss_u", "holdout_logloss_u_majority", "weight_ess",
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


def iso(ms) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def holdout_key(symbol, kind, threshold: str, start: str, end: str, holdout_from) -> str:
    """The bars and the holdout window a run scores (threshold as in data_tags, start/end as iso()). Classifier and
    meta-labeling runs with the same key look at the same holdout, so their looks are counted together."""
    return "|".join(str(x) for x in (symbol, kind, threshold, start, end, holdout_from))


def data_tags(bars, data: dict | None, model: str) -> dict:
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
    from mlflow.exceptions import MlflowException
    run = _run(root, run_id)
    uri = run.data.tags.get("model_uri")
    if not uri:
        raise ValueError(f"run {run_id} has no model (trial runs keep none)")
    if name is not None and not isinstance(name, str):
        raise ValueError(f"the model name must be text, got {name!r}")
    t = run.data.tags
    name = (name or "").strip() or f"pradolab-{t.get('symbol')}-{t.get('bar_kind')}-{t.get('model')}"
    for what, v in (("model name", name), ("alias", alias)):
        if not isinstance(v, str) or not re.fullmatch(r"[0-9A-Za-z_][0-9A-Za-z_.-]{0,99}", v):
            raise ValueError(f"bad {what} {v!r}: letters, digits, . _ - only")
    try:
        mv = mlflow.register_model(uri, name)
        client(root).set_registered_model_alias(name, alias, mv.version)
    except MlflowException as e:
        raise ValueError(f"registry: {e.message}") from None
    return {"name": name, "version": int(mv.version), "alias": alias, "uri": f"models:/{name}@{alias}"}


def fail_stale(root, idle_s: float = STALE_S, grace_s: float = GRACE_S):
    """Mark what a killed process left running as FAILED: MLflow runs with no activity for idle_s (a study's activity
    is its newest trial) and Optuna trials whose heartbeat stopped grace_s ago. Safe next to a live process."""
    import warnings
    import optuna
    c = client(root)
    ids = [e.experiment_id for e in c.search_experiments()]
    now = time.time() * 1000
    for r in c.search_runs(ids, "attributes.status = 'RUNNING'", max_results=50000) if ids else []:
        last = r.info.start_time
        if r.data.tags.get("run_type") == "study":
            kids = c.search_runs([r.info.experiment_id], f"tags.mlflow.parentRunId = '{r.info.run_id}'",
                                 order_by=["attributes.start_time DESC"], max_results=1)
            last = max([last, *(k.info.start_time for k in kids)])
        if now - last > idle_s * 1000:
            c.set_terminated(r.info.run_id, "FAILED")
    if (ml_dir(root) / "optuna.db").exists():
        storage = optuna.storages.RDBStorage(optuna_uri(root), heartbeat_interval=HEARTBEAT_S, grace_period=grace_s)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name in optuna.study.get_all_study_names(storage):
                # optuna.storages.fail_stale_trials skips a loaded study (its cached storage hides the heartbeat),
                # so ask the RDB storage for the trials whose heartbeat is older than grace_s directly
                for trial_id in storage._get_stale_trial_ids(storage.get_study_id_from_name(name)):
                    storage.set_trial_state_values(trial_id, optuna.trial.TrialState.FAIL)


# --- reading ---------------------------------------------------------------------------------------------------------

def _run(root, run_id):
    from mlflow.exceptions import MlflowException
    if not isinstance(run_id, str) or not RUN_ID.match(run_id):
        raise ValueError(f"bad run id {run_id!r}")
    try:
        return client(root).get_run(run_id)
    except MlflowException:
        raise ValueError(f"no run {run_id!r} in {tracking_uri(root)}") from None


def _registered(c) -> dict:
    """{run_id: "name v2 @champion; name v1"} from the Model Registry as it is now (aliases move between versions)."""
    aliases = {}
    for m in c.search_registered_models(max_results=1000):
        for alias, version in m.aliases.items():
            aliases.setdefault((m.name, str(version)), []).append(alias)
    out = {}
    for v in sorted(c.search_model_versions(), key=lambda v: (v.name, -int(v.version))):
        tags = "".join(f" @{a}" for a in sorted(aliases.get((v.name, str(v.version)), [])))
        out.setdefault(v.run_id, []).append(f"{v.name} v{v.version}{tags}")
    return {k: "; ".join(v) for k, v in out.items()}


def _row(r, experiments: dict, registered: dict) -> dict:
    m, t = r.data.metrics, r.data.tags
    src = {"tags": t, "params": r.data.params}
    run_type = t.get("run_type")
    return {"id": r.info.run_id, "name": r.info.run_name, "experiment": experiments[r.info.experiment_id],
            "status": r.info.status, "start": r.info.start_time, "run_type": run_type, "model": t.get("model"),
            "symbol": t.get("symbol"), "kind": t.get("bar_kind"), "registered": registered.get(r.info.run_id),
            "parent": t.get("mlflow.parentRunId"), "fp": "|".join(str(src[a].get(k)) for a, k in FINGERPRINT),
            "hk": t.get("holdout_key") or holdout_key(t.get("symbol"), t.get("bar_kind"), t.get("bar_threshold"),
                                                      t.get("data_start"), t.get("data_end"),
                                                      r.data.params.get("holdout_from")),
            "looks": int(t.get("holdout_looks", 1)), "holdout_looks": None,
            **{k: m.get(k) for k in TABLE},
            "moments": {seg: {k: m.get(f"{seg}_{k}") for k in ("sr", "skew", "kurt", "t")} for seg in SEGMENTS}}


def list_runs(root, experiment: str | None = None) -> list[dict]:
    """Train and study runs (not trials), oldest first, as flat rows with the current Deflated Sharpe. Deflation
    looks at every run, so it does not depend on the experiment filter or on experiment names."""
    c = client(root)
    exps = {e.experiment_id: e.name for e in c.search_experiments()}
    if not exps:
        return []
    # shortcut: one page of up to 50,000 runs (trials included); page through search_runs beyond that
    runs = c.search_runs(list(exps), order_by=["attributes.start_time ASC"], max_results=50000)
    registered = _registered(c)
    rows = [_row(r, exps, registered) for r in runs]
    fp = {r["id"]: r["fp"] for r in rows}
    for r in rows:
        if r["run_type"] == "trial":  # trials carry only their searched params: they share the study's data
            r["fp"] = fp.get(r["parent"], r["fp"])
    deflate(rows)
    return [r for r in rows if r["run_type"] in ("train", "study")  # trials and meta-labeling runs (meta.py) are listed elsewhere
            and (experiment is None or r["experiment"] == experiment)]


def _dsr(m: dict, n: int, srs: list = ()) -> float | None:
    """Without `srs` against the best of n tries that differ by luck alone (see overfit.deflate_all)."""
    if m["sr"] is None or not m["t"] or m["t"] < 2 or not math.isfinite(m["sr"]):
        return None
    var = float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0
    d = psr(m["sr"], int(m["t"]), m["skew"], m["kurt"], expected_max_sharpe(n, var or 1 / (m["t"] - 1)))
    return d if math.isfinite(d) else None


def deflate(rows: list[dict]):
    """Per data fingerprint: dev_dsr / dsr_trials of train and study runs = P(true Sharpe > the best Sharpe as many
    zero-edge tries as were made on these data would show by luck), counting train runs and study trials (pruned
    ones too: they were tried) but not study runs (they re-run their best trial); the Sharpe variance is that of the
    finished tries. holdout_dsr / holdout_looks count every look at the same holdout (holdout key: the bars and the
    window, whatever the labels): one per train run, `looks` per study, one per meta-labeling trial (meta.py).
    Failed runs produced nothing to pick and are left out."""
    groups, seen = {}, {}
    for r in rows:
        if r["status"] != "FAILED":
            groups.setdefault(r["fp"], []).append(r)
            hk = r.get("hk") or r["fp"]
            if r["run_type"] in ("train", "study", "meta_trial"):
                seen[hk] = seen.get(hk, 0) + (1 if r["run_type"] == "meta_trial" else r["looks"])
    for group in groups.values():
        tried = [r for r in group if r["run_type"] in ("train", "trial")]
        looked = [r for r in group if r["run_type"] in ("train", "study")]
        srs = lambda rs, seg: [r["moments"][seg]["sr"] for r in rs  # noqa: E731
                               if r["moments"][seg]["sr"] is not None and math.isfinite(r["moments"][seg]["sr"])]
        dev_srs, hold_srs = srs(tried, "dev"), srs(looked, "holdout")
        for r in looked:
            looks = seen[r.get("hk") or r["fp"]]
            r["dsr_trials"], r["holdout_looks"] = len(tried), looks
            r["dev_dsr"] = _dsr(r["moments"]["dev"], len(tried), dev_srs)
            r["holdout_dsr"] = _dsr(r["moments"]["holdout"], looks, hold_srs)
            r["dev_dsr_noise"], r["holdout_dsr_noise"] = _dsr(r["moments"]["dev"], len(tried)), _dsr(r["moments"]["holdout"], looks)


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
    row = next(r for r in list_runs(root) if r["id"] == run_id)
    strategy = out["backtest"]
    for seg in SEGMENTS:
        strategy[seg]["dsr"] = row[f"{seg}_dsr"]
    return {**out["details"], "config": out["config"], "importance": out["importance"], "strategy": strategy,
            "id": run_id, "name": run.info.run_name, "experiment": row["experiment"], "run_type": row["run_type"],
            "trials": row["dsr_trials"], "holdout_looks": row["holdout_looks"],
            "study": {k: row[k] for k in ("n_trials", "pruned", "best_value", "pbo")},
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
