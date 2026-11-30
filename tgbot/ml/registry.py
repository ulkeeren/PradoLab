"""Run registry: one folder per training run under <root>/ml/runs/<run_id>/.

- run.json: settings, data range, scores, strategy metrics, package versions, git commit (what `runs` lists)
- details.json: per-fold scores, learning curves, feature importance, calibration, confusion, equity curves
- oof.parquet: one row per sample: out-of-fold (development) or final-model (holdout) predictions with the label
- model.json (XGBoost) or model.txt (LightGBM): the final model in its library's own format

run.json is written last, so a folder without it (a crash while saving) is not listed. The Deflated Sharpe is not
stored: it is recomputed on every read from the runs of the same experiment, so it falls as more runs are tried.
"""
import json
import math
import os
import platform
import re
import secrets
import subprocess
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..backtest.overfit import expected_max_sharpe, psr

RUN_ID = re.compile(r"^[0-9A-Za-z_-]{1,80}$")
PACKAGES = ("numpy", "pyarrow", "xgboost", "lightgbm", "scikit-learn")
REPO = Path(__file__).resolve().parents[2]
SHORT = {"xgboost": "xgb", "lightgbm": "lgb"}
SEGMENTS = ("dev", "holdout")


def runs_dir(root) -> Path:
    return Path(root) / "ml" / "runs"


def new_id(model: str) -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{SHORT.get(model, model)}-{secrets.token_hex(2)}"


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


def _write_json(path: Path, obj):
    from ..ui.server import jsonable  # lazy: the UI server imports this module
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(jsonable(obj), f, allow_nan=False, indent=1)
    os.replace(tmp, path)


def save(root, run: dict, details: dict, model, oof: dict) -> Path:
    d = runs_dir(root) / run["id"]
    d.mkdir(parents=True)
    run["model_file"] = model.save(str(d))
    pq.write_table(pa.table(oof), d / "oof.parquet")
    _write_json(d / "details.json", details)
    _write_json(d / "run.json", run)
    return d


def _dir(root, run_id: str) -> Path:
    if not isinstance(run_id, str) or not RUN_ID.match(run_id):
        raise ValueError(f"bad run id {run_id!r}")
    d = runs_dir(root) / run_id
    if not (d / "run.json").exists():
        raise ValueError(f"no run {run_id!r} under {runs_dir(root)}")
    return d


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_runs(root, experiment: str | None = None) -> list[dict]:
    """run.json of every run, oldest first, with the Deflated Sharpe of their experiment."""
    base = runs_dir(root)
    runs = [_read(p) for p in sorted(base.glob("*/run.json"))] if base.exists() else []
    deflate(runs)
    return [r for r in runs if experiment is None or r["experiment"] == experiment]


def load(root, run_id: str) -> dict:
    """run.json + details.json of one run, with the current Deflated Sharpe."""
    d = _dir(root, run_id)
    run = next(r for r in list_runs(root, _read(d / "run.json")["experiment"]) if r["id"] == run_id)
    return {**run, **_read(d / "details.json")}


def load_model(root, run_id: str):
    from .models import Model
    d = _dir(root, run_id)
    return Model.load(d / _read(d / "run.json")["model_file"])


def load_oof(root, run_id: str) -> dict:
    t = pq.read_table(_dir(root, run_id) / "oof.parquet")
    return {c: t[c].to_numpy() for c in t.column_names}


def deflate(runs: list[dict]):
    """Set strategy[seg]["dsr"] and "trials" on each run: P(true Sharpe > the best Sharpe that as many zero-edge
    runs as its experiment holds would show by luck), with the variance of their Sharpe ratios."""
    groups = {}
    for r in runs:
        groups.setdefault(r["experiment"], []).append(r)
    for group in groups.values():
        for seg in SEGMENTS:
            stats = [r["strategy"][seg] for r in group]
            srs = [s["sr"] for s in stats if s["sr"] is not None and math.isfinite(s["sr"])]
            var = float(np.var(srs, ddof=1)) if len(srs) > 1 else None
            for s in stats:
                ok = s["sr"] is not None and s["t"] > 1
                sr0 = expected_max_sharpe(len(group), var if var else 1 / max(s["t"] - 1, 1))
                d = psr(s["sr"], s["t"], s["skew"], s["kurt"], sr0) if ok else math.nan
                s["dsr"] = d if math.isfinite(d) else None
        for r in group:
            r["trials"] = len(group)
