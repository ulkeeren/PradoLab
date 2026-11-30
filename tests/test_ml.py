import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace

import numpy as np
import pytest

from tgbot.backtest.data import Bars
from tgbot.ml import config, dataset, registry
from tgbot.ml.features import LOOKBACK, NAMES, features
from tgbot.ml.jobs import Jobs
from tgbot.ml.labels import LOWER, UPPER, VERTICAL, triple_barrier
from tgbot.ml.models import missing
from tgbot.record.store import compact_hour
from tgbot.record.wal import HOUR_MS, WalWriter
from tgbot.ui.server import Api, make_server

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

    def slow(progress):
        progress("halfway", 0.5)
        gate.wait(5)
        return 42

    a = jobs.submit(slow)
    b = jobs.submit(lambda progress: 1 / 0)
    deadline = time.time() + 5
    while jobs.get(a)["message"] != "halfway" and time.time() < deadline:
        time.sleep(0.01)
    assert jobs.get(a)["state"] == "running" and jobs.get(a)["progress"] == 0.5
    assert jobs.get(b)["state"] == "queued"  # one job at a time
    gate.set()
    while jobs.get(b)["state"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.01)
    assert jobs.get(a)["state"] == "done" and jobs.get(a)["result"] == 42
    assert jobs.get(b)["state"] == "error" and "ZeroDivisionError" in jobs.get(b)["error"] and not jobs.active()
    with pytest.raises(ValueError):
        jobs.get("nope")


# --- training (needs the ML packages) -------------------------------------------------------------------------------

@needs_ml
@pytest.mark.parametrize("model", ["xgboost", "lightgbm"])
def test_models_find_a_planted_signal_and_not_noise(tmp_path, model):
    from tgbot.ml import train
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
def test_saved_model_gives_identical_predictions(tmp_path, model):
    from tgbot.ml import train
    bars = synthetic_bars(2500, signal=1.0, seed=6)
    cfg = config.resolve({**FAST, **SYN, "model": model, "seed": 7})
    out = train.run(bars, cfg, tmp_path)
    oof = registry.load_oof(tmp_path, out["id"])
    ds = dataset.build(bars, **cfg)
    rows = np.searchsorted(ds.t0, oof["bar"][oof["holdout"]])
    loaded = registry.load_model(tmp_path, out["id"])
    np.testing.assert_array_equal(loaded.predict(ds.X[rows]), oof["p_model"][oof["holdout"]])
    again = train.run(bars, cfg, tmp_path)  # fixed seeds: the same run again
    np.testing.assert_array_equal(registry.load_oof(tmp_path, again["id"])["p_model"], oof["p_model"])
    files = sorted(p.name for p in (tmp_path / "ml" / "runs" / out["id"]).iterdir())
    assert files == sorted(["run.json", "details.json", "oof.parquet", registry.load(tmp_path, out["id"])["model_file"]])
    assert out["versions"][model] and out["git"]["commit"]
    runs = registry.list_runs(tmp_path)
    assert [r["id"] for r in runs] == sorted([out["id"], again["id"]]) and runs[0]["trials"] == 2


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
    post = lambda path, body: urllib.request.Request(base + path, json.dumps(body).encode(), method="POST")  # noqa: E731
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
        assert set(run["importance"]) == {"shap", "gain", "permutation"} and run["trials"] == 1
    finally:
        server.shutdown()
        server.server_close()
