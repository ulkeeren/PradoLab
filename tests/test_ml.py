import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace

import numpy as np
import pytest

from pradolab.backtest.data import Bars
from pradolab.ml import config, dataset, tracking
from pradolab.ml.features import LOOKBACK, NAMES, features
from pradolab.ml.jobs import Jobs
from pradolab.ml.labels import LOWER, UPPER, VERTICAL, triple_barrier
from pradolab.ml.models import missing
from pradolab.record.store import compact_hour
from pradolab.record.wal import HOUR_MS, WalWriter
from pradolab.ui.server import Api, make_server

ML = not missing()
needs_ml = pytest.mark.skipif(not ML, reason="ML packages not installed (requirements-ml.txt)")
FAST = {"n_estimators": 200, "early_stopping_rounds": 20, "folds": 3, "embargo": 20, "max_bars": 3,
        "learning_rate": 0.1}
SYN = {"symbol": "SYN", "kind": "time"}


def synthetic_bars(n=3000, signal=0.0, seed=0) -> Bars:
    """1-minute bars whose aggressor imbalance s[i] moves the next bar's return by signal * sigma * s[i]."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(-1, 1, n)
    sigma = 0.001
    r = sigma * rng.normal(size=n)
    r[1:] += signal * sigma * s[:-1]
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100.0, c[:-1]]
    wick = 1 + sigma * rng.uniform(0, 0.5, n)
    t = 1_700_000_000_000 + np.arange(n, dtype=np.int64) * 60_000
    usd = 1e6 * np.exp(rng.normal(0, 0.3, n))
    buy, sell = usd * (1 + s) / 2, usd * (1 - s) / 2
    return Bars("SYN", "time", 60, t, t + 59_999, o, np.maximum(o, c) * wick, np.minimum(o, c) / wick, c,
                rng.integers(50, 500, n), buy / c, sell / c, buy, sell)


# --- features and labels (numpy only) -------------------------------------------------------------------------------

def test_features_are_causal():
    bars = synthetic_bars(800, seed=1)
    full = features(bars)
    assert full.shape == (800, len(NAMES)) and np.isfinite(full[LOOKBACK:]).all()
    rng = np.random.default_rng(2)
    for k in (150, 401, 799):
        np.testing.assert_allclose(features(bars[:k]), full[:k], rtol=1e-12, atol=1e-15, equal_nan=True)
        future = {f: getattr(bars, f).copy() for f in ("open", "high", "low", "close", "buy_usd", "sell_usd")}
        for v in future.values():  # rewrite every bar after k-1
            v[k:] *= rng.uniform(0.5, 1.5, len(v) - k)
        t_close = bars.t_close.copy()
        t_close[k:] += 7_777
        changed = features(replace(bars, t_close=t_close, n_trades=np.r_[bars.n_trades[:k], bars.n_trades[k:] * 3],
                                   **future))
        np.testing.assert_allclose(changed[:k], full[:k], rtol=1e-12, atol=1e-15, equal_nan=True)


def test_triple_barrier_on_hand_made_paths():
    up = np.exp(np.r_[0, 0.004, 0.011, 0.02, 0.02, 0.02, 0.02])  # +1.1% after 2 bars
    sigma = np.full(len(up), 0.005)  # width = 0.005 * sqrt(4) = 1%
    y, t1, touch, ret = triple_barrier(up, sigma, pt=1, sl=1, max_bars=4)
    assert (y[0], t1[0], touch[0]) == (1, 2, UPPER) and ret[0] == pytest.approx(0.011)
    assert t1[3:].tolist() == [-1] * 4  # window runs past the data: no label

    down = 1 / up
    y, t1, touch, _ = triple_barrier(down, sigma, pt=1, sl=1, max_bars=4)
    assert (y[0], t1[0], touch[0]) == (0, 2, LOWER)
    y, t1, touch, _ = triple_barrier(down, sigma, pt=1, sl=3, max_bars=4)  # wide stop: never hit
    assert (y[0], t1[0], touch[0]) == (0, 4, VERTICAL)

    flat_up = np.exp(np.r_[0, 0.001, -0.002, 0.003, 0.002, 0.0])  # stays inside +-1%, ends up at bar 4
    y, t1, touch, ret = triple_barrier(flat_up, np.full(6, 0.005), max_bars=4)
    assert (y[0], t1[0], touch[0]) == (1, 4, VERTICAL) and ret[0] == pytest.approx(0.002)
    assert triple_barrier(up, np.r_[np.nan, sigma[1:]], max_bars=4)[1][0] == -1  # no volatility yet: no label


def test_dataset_splits_never_leak():
    bars = synthetic_bars(3000, seed=3)
    ds = dataset.build(bars, max_bars=10, vol_span=30)
    assert len(ds) == 3000 - LOOKBACK - 10 and np.all(ds.t1 > ds.t0) and np.all(ds.t1 - ds.t0 <= 10)
    sp = dataset.split(ds.t0, ds.t1, folds=4, embargo=15)
    hold0 = ds.t0[sp.holdout[0]]
    assert len(sp.holdout) == len(ds) - int(len(ds) * 0.8) and np.all(ds.t1[sp.dev] < hold0)
    assert np.array_equal(np.sort(np.concatenate([te for _, te in sp.folds])), sp.dev)  # every dev sample once
    for tr, te in sp.folds:
        lo, hi = ds.t0[te].min(), ds.t1[te].max()
        overlap = (ds.t0[tr] <= hi) & (ds.t1[tr] >= lo)
        assert not overlap.any()
        after = ds.t0[tr][ds.t0[tr] > hi]
        assert after.size == 0 or after.min() > hi + 15  # embargo
        fit, val = dataset.inner_split(tr, ds.t0, ds.t1)
        assert np.all(ds.t1[fit] < ds.t0[val].min()) and len(val) == round(len(tr) * 0.15)
    s = dataset.summary(ds, sp, bars)
    assert s["samples"] == len(ds) and s["dev"] + s["holdout"] + s["purged"] == len(ds)
    assert sum(s["touch"].values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        dataset.split(ds.t0[:50], ds.t1[:50], folds=5)


def test_config_validates_and_documents_every_param():
    cfg = config.resolve({"symbol": "btcusdt", "kind": "tick", "max_depth": "4", "learning_rate": ""})
    assert cfg["max_depth"] == 4 and cfg["learning_rate"] == 0.05 and cfg["experiment"] == "BTCUSDT-tick"
    for bad in ({"model": "svm"}, {"max_depth": "2.5"}, {"subsample": 0}, {"pt": "x"}):
        with pytest.raises(ValueError):
            config.resolve(bad)
    assert all(m["doc"] for m in config.meta())


def test_job_runner_reports_progress_and_errors():
    jobs = Jobs()
    gate = threading.Event()

    def slow(progress, stop):
        progress("halfway", 0.5, {"trials": 3})
        gate.wait(5)
        return 42

    def until_stopped(progress, stop):
        stop.wait(5)
        return stop.is_set()

    deadline = time.time() + 5

    def finish(jid):
        while jobs.active() and time.time() < deadline:
            time.sleep(0.01)
        return jobs.get(jid)

    a = jobs.submit(slow)
    while jobs.get(a)["message"] != "halfway" and time.time() < deadline:
        time.sleep(0.01)
    assert jobs.get(a)["state"] == "running" and jobs.get(a)["progress"] == 0.5 and jobs.get(a)["info"] == {"trials": 3}
    gate.set()
    assert finish(a)["state"] == "done" and jobs.get(a)["result"] == 42
    b = jobs.submit(lambda progress, stop: 1 / 0)
    assert finish(b)["state"] == "error" and "ZeroDivisionError" in jobs.get(b)["error"]
    c = jobs.submit(until_stopped)
    assert jobs.stop(c)["stopping"] and finish(c)["result"] is True
    with pytest.raises(ValueError):
        jobs.get("nope")


# --- training (needs the ML packages) -------------------------------------------------------------------------------

@needs_ml
@pytest.mark.parametrize("model", ["xgboost", "lightgbm"])
def test_models_find_a_planted_signal_and_not_noise(tmp_path, model):
    from pradolab.ml import train
    signal = train.run(synthetic_bars(signal=1.5, seed=4), config.resolve({**FAST, **SYN, "model": model}), tmp_path)
    assert signal["oof"]["model"]["auc"] > 0.62 and signal["holdout"]["model"]["auc"] > 0.62
    assert signal["oof"]["model"]["logloss"] < signal["oof"]["majority"]["logloss"] - 0.02
    assert max(range(len(NAMES)), key=lambda i: signal["importance"]["shap"][i]) == NAMES.index("imb_1")
    assert NAMES[int(np.argmax(signal["importance"]["permutation"]))] == "imb_1"

    noise = train.run(synthetic_bars(signal=0.0, seed=5), config.resolve({**FAST, **SYN, "model": model}), tmp_path)
    assert abs(noise["oof"]["model"]["auc"] - 0.5) < 0.04
    assert noise["oof"]["model"]["logloss"] > noise["oof"]["majority"]["logloss"] - 0.005
    assert noise["trials"] == 2 and signal["experiment"] == noise["experiment"] == "SYN-time"


@needs_ml
@pytest.mark.parametrize("model", ["xgboost", "lightgbm"])
def test_logged_and_registered_model_gives_identical_predictions(tmp_path, model):
    from pradolab.ml import train
    bars = synthetic_bars(2500, signal=1.0, seed=6)
    cfg = config.resolve({**FAST, **SYN, "model": model, "seed": 7})
    out = train.run(bars, cfg, tmp_path)
    oof = tracking.load_table(tmp_path, out["id"], "oof.parquet")
    ds = dataset.build(bars, **cfg)
    rows = np.searchsorted(ds.t0, oof["bar"][oof["holdout"]])
    expected = oof["p_model"][oof["holdout"]]
    np.testing.assert_array_equal(tracking.load_model(tmp_path, out["model_uri"]).predict(ds.X[rows]), expected)
    reg = tracking.register(tmp_path, out["id"], alias="champion")
    assert reg["uri"] == f"models:/pradolab-SYN-time-{model}@champion" and reg["version"] == 1
    np.testing.assert_array_equal(tracking.load_model(tmp_path, reg["uri"]).predict(ds.X[rows]), expected)
    assert tracking.load(tmp_path, out["id"])["registered"] == f"pradolab-SYN-time-{model} v1 @champion"

    again = train.run(bars, cfg, tmp_path)  # fixed seeds: the same run again
    np.testing.assert_array_equal(tracking.load_table(tmp_path, again["id"], "oof.parquet")["p_model"], oof["p_model"])
    c = tracking.client(tmp_path)
    assert {a.path for a in c.list_artifacts(out["id"])} >= {"config.json", "importance.json", "backtest.json",
                                                              "details.json", "oof.parquet"}
    run = c.get_run(out["id"])
    assert run.data.params["learning_rate"] == "0.1" and run.data.tags["symbol"] == "SYN" and run.data.tags["git_commit"]
    assert ("num_leaves" in run.data.params) == (model == "lightgbm")  # only the run's own library's settings
    assert run.data.tags[f"version.{model}"] and [m.step for m in c.get_metric_history(out["id"], "fold_logloss")] == [1, 2, 3]
    assert len(c.get_metric_history(out["id"], "curve_valid_logloss")) == out["final"]["trees"] + FAST["early_stopping_rounds"]
    runs = tracking.list_runs(tmp_path)
    assert [r["id"] for r in runs] == [out["id"], again["id"]] and runs[0]["dsr_trials"] == 2


@needs_ml
def test_study_prunes_logs_nested_trials_resumes_and_deflates(tmp_path):
    import optuna
    from pradolab.ml import tune
    bars = synthetic_bars(signal=1.5, seed=4)
    cfg = config.resolve({**FAST, **SYN, "model": "xgboost"})
    tracking.ml_dir(tmp_path).mkdir(parents=True)
    pre = optuna.create_study(study_name="s", storage=tracking.optuna_uri(tmp_path), direction="minimize")
    good = {"max_depth": 3, "min_child_weight": 10.0, "subsample": 0.8, "colsample": 0.8, "reg_alpha": 0.001,
            "reg_lambda": 1.0}
    for lr in (0.05, 0.08, 0.1, 0.15, 0.2):
        pre.enqueue_trial({**good, "learning_rate": lr})
    pre.enqueue_trial({"learning_rate": 0.005, "max_depth": 2, "min_child_weight": 300.0, "subsample": 0.5,
                       "colsample": 0.5, "reg_alpha": 10.0, "reg_lambda": 100.0})  # barely learns: pruned
    seen = []
    out = tune.run_study(bars, cfg, tmp_path, "s", n_trials=6, progress=lambda m, f, info=None: seen.append(info))
    study = optuna.load_study(study_name="s", storage=tracking.optuna_uri(tmp_path))
    states = [t.state for t in study.trials]
    assert states == [optuna.trial.TrialState.COMPLETE] * 5 + [optuna.trial.TrialState.PRUNED]
    assert out["run_type"] == "study" and out["experiment"] == "s" and out["study"]["pruned"] == 1
    assert out["trials"] == 6 and out["study"]["n_trials"] == 5  # DSR counts every trial, the pruned one too
    assert out["strategy"]["dev"]["dsr"] <= out["dev_psr"] and 0 <= out["study"]["pbo"] <= 1
    assert out["config"]["learning_rate"] == study.best_params["learning_rate"] and out["model_uri"]
    last = [i for i in seen if i][-1]  # the final evaluation reports without trial counts
    assert last["complete"] == 5 and last["pruned"] == 1

    c = tracking.client(tmp_path)
    kids = lambda: c.search_runs([c.get_experiment_by_name("s").experiment_id],  # noqa: E731
                                 filter_string=f"tags.mlflow.parentRunId = '{out['id']}'")
    assert sorted(r.info.status for r in kids()) == ["FINISHED"] * 5 + ["KILLED"]
    again = tune.run_study(bars, cfg, tmp_path, "s", n_trials=2)  # resumes from the storage
    assert again["id"] == out["id"] and len(kids()) == 8 and len(optuna.load_study(
        study_name="s", storage=tracking.optuna_uri(tmp_path)).trials) == 8
    assert [r["run_type"] for r in tracking.list_runs(tmp_path)] == ["study"]  # trials stay nested
    with pytest.raises(ValueError, match="other data or settings"):
        tune.run_study(bars, {**cfg, "max_bars": 4}, tmp_path, "s", n_trials=1)


# --- API ------------------------------------------------------------------------------------------------------------

def record(root, n=6000):
    rng = np.random.default_rng(8)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    t0 = 1_700_000_000_000 // HOUR_MS * HOUR_MS
    WalWriter(root, "testex", fsync=False).write(
        [("BTCUSDT", i, float(p), 1.0, i * 10, i * 10, t0 + i * 500, bool(rng.integers(2))) for i, p in enumerate(prices)])
    compact_hour(root, "testex", t0)


def test_ml_api(tmp_path):
    record(tmp_path)
    api = Api(tmp_path)
    meta = api.ml_meta()
    assert meta["missing"] == missing() and [f[0] for f in meta["features"]] == NAMES and meta["params"]
    req = {"exchange": "testex", "symbol": "BTCUSDT", "kind": "tick", "size_mode": "threshold", "size": 2, **FAST}
    ds = api.ml_dataset(req)
    json.dumps(ds, allow_nan=False)
    assert ds["dataset"]["bars"] == 3000 and ds["dataset"]["samples"] == 3000 - LOOKBACK - 3
    with pytest.raises(ValueError):
        api.ml_dataset({**req, "max_bars": 0})
    with pytest.raises(ValueError):
        api.ml_run("../../etc")
    assert api.ml_runs() == {"runs": []}

    server = make_server(tmp_path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    post = lambda path, body: urllib.request.Request(base + path, json.dumps(body).encode(), method="POST",  # noqa: E731
                                                     headers={"Content-Type": "application/json"})
    try:
        assert b"ml.js" in urllib.request.urlopen(base + "/").read()
        assert json.load(urllib.request.urlopen(base + "/api/ml/meta"))["features"]
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/ml/run?id=nope")
        assert e.value.code == 400
        if not ML:
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(post("/api/ml/train", req))
            assert e.value.code == 400 and ".venv" in json.load(e.value)["error"]
            return
        job = json.load(urllib.request.urlopen(post("/api/ml/train", req)))["job"]
        deadline = time.time() + 120
        while True:
            state = json.load(urllib.request.urlopen(f"{base}/api/ml/job?id={job}"))
            assert time.time() < deadline
            if state["state"] not in ("queued", "running"):
                break
            assert json.load(urllib.request.urlopen(base + "/api/meta"))["exchanges"]  # the server keeps answering
            time.sleep(0.2)
        assert state["state"] == "done", state["error"]
        runs = json.load(urllib.request.urlopen(base + "/api/ml/runs"))["runs"]
        assert [r["id"] for r in runs] == [state["result"]]
        run = json.load(urllib.request.urlopen(f"{base}/api/ml/run?id={state['result']}"))
        assert len(run["curves"]) == FAST["folds"] + 1 and run["equity"]["holdout"]["equity"]
        assert set(run["importance"]) == {"features", "shap", "gain", "permutation"} and run["trials"] == 1
        job = json.load(urllib.request.urlopen(post("/api/ml/tune", {**req, "study": "api", "n_trials": 2})))["job"]
        while (state := json.load(urllib.request.urlopen(f"{base}/api/ml/job?id={job}")))["state"] in ("queued", "running"):
            assert time.time() < deadline
            time.sleep(0.2)
        assert state["state"] == "done", state["error"]
        assert state["info"]["trials"] == 2
        study = json.load(urllib.request.urlopen(f"{base}/api/ml/run?id={state['result']}"))
        assert study["run_type"] == "study" and study["trials"] == 3  # same data: the train run + 2 trials
        reg = json.load(urllib.request.urlopen(post("/api/ml/register", {"run_id": state["result"], "alias": "champion"})))
        assert reg["alias"] == "champion" and reg["version"] == 1
    finally:
        server.shutdown()
        server.server_close()
