"""Regression tests for the TG-17 + TG-19 review findings (one block per finding)."""
import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

from pradolab.backtest.data import Bars, activity, suggest_threshold
from pradolab.backtest.overfit import expected_max_sharpe, psr
from pradolab.ml import config, dataset, tracking
from pradolab.ml.jobs import Jobs
from pradolab.ml.models import missing
from pradolab.record.store import compact_hour
from pradolab.record.wal import HOUR_MS, WalWriter
from pradolab.ui.server import Api, make_server
from test_ml import FAST, SYN, synthetic_bars

needs_ml = pytest.mark.skipif(bool(missing()), reason="ML packages not installed (requirements-ml.txt)")
EX = "testex"
T0 = 1_700_000_000_000 // HOUR_MS * HOUR_MS
CUT = T0 + int(HOUR_MS * (1 - config.HOLDOUT))  # the requested range is the recorded hour


def record_busier_holdout(root):
    """One hour of trades: 1 per second before the holdout cut, 3 per second after it."""
    ts = np.r_[np.arange(T0, CUT, 1000), np.arange(CUT, T0 + HOUR_MS, 333)]
    rng = np.random.default_rng(1)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, len(ts))))
    WalWriter(root, EX, fsync=False).write([("BTCUSDT", i, float(p), 1.0, i, i, int(t), bool(rng.integers(2)))
                                            for i, (t, p) in enumerate(zip(ts, prices))])
    compact_hour(root, EX, T0)


# --- 1. bar size and holdout from the time before the holdout; embargo covers vol_span -----------------------------

def test_bars_per_day_threshold_ignores_the_holdout_and_the_holdout_is_by_time(tmp_path):
    record_busier_holdout(tmp_path)
    bpd = 8640.0
    expected = suggest_threshold("tick", activity(tmp_path, EX, "BTCUSDT", T0, CUT), bpd)
    assert expected != pytest.approx(suggest_threshold("tick", activity(tmp_path, EX, "BTCUSDT"), bpd))

    req = {"exchange": EX, "symbol": "BTCUSDT", "kind": "tick", "size_mode": "bars_per_day", "size": bpd, **FAST}
    out = Api(tmp_path).ml_dataset(req)
    assert out["info"]["threshold"] == pytest.approx(expected)
    d = out["dataset"]
    assert d["dev_range"][1] < CUT <= d["holdout_range"][0]  # the holdout starts at the time cut, not at 80% of samples

    from pradolab.ml.__main__ import load
    args = argparse.Namespace(root=tmp_path, exchange=EX, symbol="BTCUSDT", start=None, end=None, bars="tick",
                              threshold=None, bars_per_day=bpd)
    bars, info = load(args)
    assert bars.threshold == pytest.approx(expected) and info["holdout_from"] == CUT


def test_default_embargo_covers_the_feature_and_volatility_windows():
    assert config.resolve({})["embargo"] == 100
    assert config.resolve({"vol_span": 300})["embargo"] == 300
    assert config.resolve({"vol_span": 300, "embargo": 20})["embargo"] == 20  # an explicit choice stays


# --- 2. DSR: pruned trials count; grouping by data fingerprint, not experiment name ------------------------------

def _row(run_type, fp, sr, status="FINISHED", hsr=None, looks=1):
    m = lambda s: {"sr": s, "skew": 0.0, "kurt": 3.0, "t": None if s is None else 1000}  # noqa: E731
    return {"run_type": run_type, "status": status, "fp": fp, "looks": looks,
            "moments": {"dev": m(sr), "holdout": m(hsr)}}


def test_deflation_groups_by_data_fingerprint_and_counts_every_trial():
    a1 = _row("train", "A", 0.02, hsr=0.01)
    a2 = _row("train", "A", 0.03, hsr=0.0)  # another experiment name, same data: same group
    a3 = _row("train", "A", None, status="FAILED")
    s = _row("study", "A", 0.025, hsr=0.015, looks=2)
    t1, t2 = _row("trial", "A", 0.025), _row("trial", "A", 0.01)
    t3, t4 = _row("trial", "A", None, status="KILLED"), _row("trial", "A", None, status="FAILED")
    b1 = _row("train", "B", 0.02, hsr=0.02)
    rows = [a1, a2, a3, s, t1, t2, t3, t4, b1]
    tracking.deflate(rows)
    var = np.var([0.02, 0.03, 0.025, 0.01], ddof=1)  # train runs + completed trials (the study repeats its best)
    for r, sr in ((a1, 0.02), (a2, 0.03), (s, 0.025)):
        assert r["dsr_trials"] == 5  # 2 train runs + 2 completed + 1 pruned trial
        assert r["dev_dsr"] == pytest.approx(psr(sr, 1000, 0.0, 3.0, expected_max_sharpe(5, var)))
    hvar = np.var([0.01, 0.0, 0.015], ddof=1)
    assert a1["holdout_looks"] == 4  # a1 + a2 + the study's two looks
    assert a1["holdout_dsr"] == pytest.approx(psr(0.01, 1000, 0.0, 3.0, expected_max_sharpe(4, hvar)))
    assert b1["dsr_trials"] == 1 and b1["holdout_looks"] == 1
    assert b1["dev_dsr"] == pytest.approx(psr(0.02, 1000, 0.0, 3.0))


# --- 3 + 5 + 6. studies: no TPE replay on resume, pruned trials counted, holdout scored only after new trials --------

@needs_ml
def test_resumed_study_samples_new_params_and_skips_the_holdout_without_new_trials(tmp_path):
    from pradolab.ml import tune
    bars = synthetic_bars(signal=1.5, seed=4)
    cfg = config.resolve({**FAST, **SYN, "model": "xgboost"})
    first = tune.run_study(bars, cfg, tmp_path, "r", n_trials=2)
    second = tune.run_study(bars, cfg, tmp_path, "r", n_trials=2)
    import optuna
    trials = optuna.load_study(study_name="r", storage=tracking.optuna_uri(tmp_path)).trials
    assert [t.params for t in trials[2:]] != [t.params for t in trials[:2]]  # TPE startup not replayed
    assert second["id"] == first["id"] and second["holdout_looks"] == 2
    c = tracking.client(tmp_path)
    looked = len(c.get_metric_history(first["id"], "holdout_logloss"))
    third = tune.run_study(bars, cfg, tmp_path, "r", n_trials=None, timeout=1e-9)  # no new trial
    assert len(c.get_metric_history(first["id"], "holdout_logloss")) == looked and third["holdout_looks"] == 2
    best = trials[int(np.argmin([t.value for t in trials]))].user_attrs["mlflow_run_id"]
    assert third["strategy"]["dev"]["sr"] == pytest.approx(c.get_run(best).data.metrics["dev_sr"])  # the best column


# --- 4. the UI server refuses other hosts, origins and non-JSON posts ---------------------------------------------

def test_server_checks_host_origin_and_content_type(tmp_path):
    server = make_server(tmp_path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"

    def code(path, body=None, **headers):
        req = urllib.request.Request(base + path, None if body is None else json.dumps(body).encode(), headers=headers,
                                     method="GET" if body is None else "POST")
        try:
            return urllib.request.urlopen(req).status
        except urllib.error.HTTPError as e:
            return e.code
    try:
        assert code("/api/meta") == 200 and code("/api/meta", Host=f"localhost:{port}") == 200
        assert code("/api/meta", Host="evil.example") == 403  # DNS rebinding
        assert code("/api/ml/stop", {"job": "x"}, **{"Content-Type": "text/plain"}) == 403  # a form post from any page
        assert code("/api/ml/stop", {"job": "x"}, **{"Content-Type": "application/json", "Origin": "http://evil.example"}) == 403
        assert code("/api/ml/stop", {"job": "x"}, **{"Content-Type": "application/json",
                                                     "Origin": f"http://localhost:{port}"}) == 400  # allowed, no such job
    finally:
        server.shutdown()
        server.server_close()


# --- 6 + 7. jobs: one at a time, stop before start, train jobs cannot be stopped; stale runs fail -----------------

def test_jobs_reject_a_second_job_and_skip_a_stopped_queued_one():
    jobs = Jobs()
    gate = threading.Event()
    a = jobs.submit(lambda progress, stop: gate.wait(5), kind="tune")
    with pytest.raises(ValueError, match="already"):
        jobs.submit(lambda progress, stop: 1, kind="tune")
    gate.set()
    deadline = time.time() + 5
    while jobs.active() and time.time() < deadline:
        time.sleep(0.01)
    assert jobs.get(a)["state"] == "done"

    ran = []
    with jobs._one_at_a_time:  # hold the runner so the job stays queued
        b = jobs.submit(lambda progress, stop: ran.append(1), kind="tune")
        jobs.stop(b)
    while jobs.active() and time.time() < deadline:
        time.sleep(0.01)
    assert jobs.get(b)["state"] == "stopped" and not ran


def test_only_studies_can_be_stopped(tmp_path):
    api = Api(tmp_path)
    gate = threading.Event()
    jid = api.jobs.submit(lambda progress, stop: gate.wait(5), kind="train")
    try:
        with pytest.raises(ValueError, match="study"):
            api.ml_stop({"job": jid})
    finally:
        gate.set()


@needs_ml
def test_stale_running_runs_and_trials_are_failed(tmp_path):
    import optuna
    c = tracking.client(tmp_path)
    eid = tracking.experiment_id(c, tmp_path, "x")
    old = c.create_run(eid, start_time=int(time.time() * 1000) - 2 * 3_600_000, tags={"run_type": "train"}).info.run_id
    fresh = c.create_run(eid, tags={"run_type": "train"}).info.run_id
    storage = optuna.storages.RDBStorage(tracking.optuna_uri(tmp_path), heartbeat_interval=1, grace_period=1)
    study = optuna.create_study(study_name="s", storage=storage)
    trial = study.ask()
    storage.record_heartbeat(trial._trial_id)
    time.sleep(2.5)  # grace 1 s, and SQLite's current time has 1 s resolution
    tracking.fail_stale(tmp_path, idle_s=3600, grace_s=1)
    assert c.get_run(old).info.status == "FAILED" and c.get_run(fresh).info.status == "RUNNING"
    assert optuna.load_study(study_name="s", storage=tracking.optuna_uri(tmp_path)).trials[0].state.name == "FAIL"


# --- 8. a study refuses to resume on changed feature / label / split code -----------------------------------------

def test_study_fingerprint_includes_the_sample_code(tmp_path, monkeypatch):
    from pradolab.ml import tune
    bars = synthetic_bars(600)
    cfg = config.resolve({**FAST, **SYN})
    assert tune._fingerprint(bars, cfg)["code"] == tune.code_hash()
    f = tmp_path / "features.py"
    f.write_text("a = 1\n")
    monkeypatch.setattr(tune, "CODE", [f])
    before = tune._fingerprint(bars, cfg)["code"]
    f.write_text("a = 2\n")
    assert tune._fingerprint(bars, cfg)["code"] != before


# --- 9. registry labels follow the alias; bad names are client errors ----------------------------------------------

@needs_ml
def test_registry_label_follows_the_alias_and_bad_names_are_rejected(tmp_path):
    from pradolab.ml import train
    cfg = config.resolve({**FAST, **SYN, "model": "lightgbm"})
    a = train.run(synthetic_bars(2000, signal=1.0, seed=1), cfg, tmp_path)
    b = train.run(synthetic_bars(2000, signal=1.0, seed=2), cfg, tmp_path)
    tracking.register(tmp_path, a["id"], "m", "champion")
    tracking.register(tmp_path, b["id"], "m", "champion")
    assert tracking.load(tmp_path, a["id"])["registered"] == "m v1"
    assert tracking.load(tmp_path, b["id"])["registered"] == "m v2 @champion"
    for name in (123, "bad/name?"):
        with pytest.raises(ValueError):
            tracking.register(tmp_path, a["id"], name, "champion")


# --- 10. strategy check: a prediction at bar i's close is held from bar i+1's open ----------------------------------

def test_strategy_check_fills_the_signal_at_the_next_open():
    from pradolab.ml.train import strategy_check
    n = 10
    close = np.full(n, 100.0)
    close[5:] = 110.0  # the only move: inside bar 5 (open 100 -> close 110)
    open_ = np.r_[100.0, close[:-1]]
    t = np.arange(n, dtype=np.int64) * 60_000
    z = np.zeros(n)
    bars = Bars("X", "time", 60, t, t + 59_999, open_, np.maximum(open_, close), np.minimum(open_, close), close,
                np.ones(n, dtype=np.int64), z, z, z, z)
    ds = SimpleNamespace(t0=np.arange(1, n))
    cfg = {"band": 0.05, "fee_bps": 0.0, "slippage_bps": 0.0}
    p = np.full(n - 1, 0.5)
    p[3] = 0.9  # sample at bar 4: long from bar 5's open, flat again from bar 6's open
    got = strategy_check(bars, ds, np.arange(n - 1), p, cfg)["metrics"]["total_return"]
    assert got == pytest.approx(0.10)
    p = np.full(n - 1, 0.5)
    p[4] = 0.9  # sample at bar 5: decided after the move, so it earns nothing
    assert strategy_check(bars, ds, np.arange(n - 1), p, cfg)["metrics"]["total_return"] == pytest.approx(0.0)
