import math
from dataclasses import replace

import numpy as np
import pytest
from test_ml import FAST, ML, needs_ml, synthetic_bars

from pradolab.backtest.data import DAY_MS
from pradolab.backtest.statarb import walk_forward
from pradolab.ml import config, dataset, meta
from pradolab.ml.labels import LOWER, UPPER, VERTICAL


# --- bet sizing, averaging, labels (numpy only) ---------------------------------------------------------------------

def test_bet_size_is_zero_at_one_half_monotone_and_bounded():
    p = np.linspace(0, 1, 1001)
    m = meta.bet_size(p)
    assert meta.bet_size(0.5) == 0
    assert np.all(np.diff(m) >= 0) and np.all(np.diff(m[50:951]) > 0) and np.all(np.abs(m) <= 1)  # flat at the ends
    assert m[0] == pytest.approx(-1) and m[-1] == pytest.approx(1)
    assert meta.bet_size(0.55) < 2 * (0.55 - 0.5)  # gentler than the straight line 2p - 1 near a coin flip ...
    assert meta.bet_size(0.9) - meta.bet_size(0.85) > 1.5 * (meta.bet_size(0.55) - meta.bet_size(0.5))  # ... steepest ~0.9
    assert meta.bet_size(0.999) - meta.bet_size(0.99) < 1e-3  # ... and flat near 1
    np.testing.assert_allclose(meta.bet_size(1 - p), -m, atol=1e-12)  # symmetric
    d = meta.bet_size(p, step=0.25)
    assert set(np.round(d, 9)) <= {-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1} and np.all(np.diff(d) >= 0)


def test_average_active_bets():
    x = meta.average_active(10, 2, t0=[1, 2, 3, 7], t1=[4, 6, 5, 9], inst=[0, 0, 1, 0], signal=[1, -0.5, 1, 0])
    np.testing.assert_allclose(x[:, 0], [0, 1, 0.25, 0.25, -0.5, -0.5, 0, 0, 0, 0])  # the size-0 bet is not active
    np.testing.assert_allclose(x[:, 1], [0, 0, 0, 1, 1, 0, 0, 0, 0, 0])


def test_sizes_are_rounded_after_averaging_the_active_bets():
    # AFML ch. 10: average the active bets, then discretise. Rounding each bet first would turn the 0.1 bet into an
    # inactive 0 and leave the 0.3 bet alone at 0.5.
    x = meta.average_active(4, 1, t0=[0, 0], t1=[3, 3], inst=[0, 0], signal=[0.3, 0.1], step=0.5)
    np.testing.assert_allclose(x[:, 0], [0, 0, 0, 0])  # mean 0.2 rounds to 0
    x = meta.average_active(4, 1, t0=[0, 0], t1=[3, 3], inst=[0, 0], signal=[0.4, 0.3], step=0.5)
    np.testing.assert_allclose(x[:, 0], [0.5, 0.5, 0.5, 0])


def labels(path, side, pt=1.0, sl=1.0, cost=0.0, end=None, rule="take"):
    v = np.asarray(path, dtype=float)[:, None]
    y, t1, touch, ret = meta.side_labels(v, [0], [0], [side], [len(v) - 1 if end is None else end], [0.01], pt, sl, 4,
                                         [cost], rule)
    return int(y[0]), int(t1[0]), int(touch[0]), float(ret[0])


def test_labels_follow_the_side_of_the_bet():
    up = [100, 101, 102, 103, 104, 105]  # width 0.01 x sqrt(4) = 2%: +2.96% on row 3
    assert labels(up, +1)[:3] == (1, 3, UPPER) and labels(up, +1)[3] == pytest.approx(math.log(1.03))
    assert labels(up, -1)[:3] == (0, 3, LOWER)  # the same path stops a short out
    assert labels(up, -1, sl=2)[:3] == (0, 4, VERTICAL)  # a wider stop is not reached in 4 rows
    down = [100 * 100 / x for x in up]
    assert labels(down, -1)[:3] == (1, 3, UPPER)  # a short's profit take is below the entry
    assert labels(down, +1)[:3] == (0, 3, LOWER)
    y, t1, touch, ret = labels(up, +1, cost=0.05)  # profit take hit, but not after costs
    assert (y, touch) == (0, UPPER) and ret == pytest.approx(math.log(1.03) - 0.05)
    assert labels(up, +1, end=2)[:3] == (0, 2, VERTICAL)  # the bet's window ends early (end of its fold)
    assert labels(up, +1, end=2, rule="profit")[:3] == (1, 2, VERTICAL)  # AFML 3.7: in profit when time ran out
    assert labels(up, -1, sl=2, rule="profit")[:3] == (0, 4, VERTICAL)  # a losing short stays a 0
    with pytest.raises(ValueError):
        labels(up, +1, rule="nope")
    assert labels(up, +1, end=0)[1] == -1  # no row ahead: no label


# --- primaries: bets and causal features ----------------------------------------------------------------------------

def rewrite_after(bars, k, seed=3):
    rng = np.random.default_rng(seed)
    cols = {f: getattr(bars, f).copy() for f in ("open", "high", "low", "close", "buy_usd", "sell_usd")}
    for v in cols.values():
        v[k:] *= rng.uniform(0.7, 1.3, len(v) - k)
    return replace(bars, **cols)


def test_rule_primary_bets_start_where_the_position_changes_and_features_are_causal():
    bars = synthetic_bars(2500, seed=4)
    pr = meta.rule_primary(bars, "zscore", {"n": 30, "entry": 1.5})
    pos = meta.STRATEGIES["zscore"].run(bars, pr.params).position
    assert len(pr.t0) > 20 and np.all(pos[pr.t0] == pr.side) and np.all(pos[pr.t0 - 1] != pr.side)
    assert pr.X.shape == (len(pr.t0), len(pr.names)) and "state_z_30" in pr.names and pr.names[-2:] == ["side", "since"]
    k = 1500
    other = meta.rule_primary(rewrite_after(bars, k), "zscore", {"n": 30, "entry": 1.5})
    n = int((pr.t0 < k).sum())
    np.testing.assert_array_equal(other.t0[:n], pr.t0[:n])
    np.testing.assert_allclose(other.X[:n], pr.X[:n], rtol=1e-12, equal_nan=True)


def synthetic_panel(days=4, n=6, seed=7, scale=1.0):
    """Minute rows: a common factor plus mean-reverting residuals; symbol 1 = symbol 0 times a stationary spread."""
    rng = np.random.default_rng(seed)
    rows = days * 1440
    t = 1_760_054_400_000 + np.arange(rows, dtype=np.int64) * 60_000 + 59_999  # starts at a UTC midnight
    assert t[0] // DAY_MS * DAY_MS == t[0] - 59_999
    f = np.cumsum(rng.normal(0, 1e-3, rows))
    ou = np.zeros((rows, n))
    for i in range(1, rows):
        ou[i] = 0.97 * ou[i - 1] + rng.normal(0, 1.5e-3, n)
    logp = np.log(np.linspace(10, 60, n)) + f[:, None] * np.linspace(0.8, 1.2, n) + ou * scale
    logp[:, 1] = logp[:, 0] + 0.2 + ou[:, 1] * scale
    price = np.exp(logp)
    return meta.PanelData(t, [f"S{i}" for i in range(n)], price, np.diff(logp, axis=0, prepend=np.nan), None, {},
                          walk_forward(t, 2, 1))


@pytest.mark.parametrize("kind", ["pairs", "pca"])
def test_panel_primaries_bet_on_etf_series_with_causal_features(kind):
    pd = synthetic_panel()
    params = {"entry": 1.5, "n_pairs": 2} if kind == "pairs" else {"window": 200}
    cfg = config.resolve({})
    pr = meta.make_primary(kind, params, cfg, panel=pd)
    assert len(pr.t0) >= 20 and set(np.unique(pr.side)) <= {-1, 1}
    assert np.all(np.diff(pr.t0) >= 0) and np.all(pr.end >= pr.t0) and np.all(pr.t0 >= pd.folds[0][1])
    assert np.isfinite(pr.value[pr.t0, pr.inst]).all() and pr.X.shape == (len(pr.t0), len(pr.names))
    if kind == "pairs":  # re-set to 1/(1+b) : b/(1+b) at each entry, as TG-8 sizes it
        np.testing.assert_allclose(pr.gross[pr.t0, pr.inst], 1.0)
    else:
        assert np.all(pr.gross[pr.t0, pr.inst] >= 0.99)  # $1 of the symbol plus its hedge, set at the entry
    k = pd.folds[-1][1] + 300  # inside the last trading day: formation choices stay the same
    price = pd.price.copy()
    price[k:] *= np.exp(np.random.default_rng(1).normal(0, 0.01, price[k:].shape))
    other = meta.make_primary(kind, params, cfg, panel=meta.PanelData(
        pd.t, pd.symbols, price, np.diff(np.log(price), axis=0, prepend=np.nan), None, {}, pd.folds))
    n = int((pr.t0 < k).sum())
    for a in ("t0", "inst", "side"):
        np.testing.assert_array_equal(getattr(other, a)[:n], getattr(pr, a)[:n])
    np.testing.assert_allclose(other.X[:n], pr.X[:n], rtol=1e-9, equal_nan=True)
    x = np.zeros(pr.value.shape)
    x[pr.t0[0]:pr.t0[0] + 20, pr.inst[0]] = pr.side[0]
    eq = pr.run(x, 0, len(pd.t), True)
    assert eq[0] == 1 and np.isfinite(eq).all() and eq[pr.t0[0] + 25] != 1


def test_parse_primary():
    assert meta.parse_primary("sma_cross:fast=10,slow=30") == ("sma_cross", {"fast": 10.0, "slow": 30.0})
    assert meta.parse_primary("pca") == ("pca", {})
    for bad in ("zscore:n", "zscore:n=x"):
        with pytest.raises(ValueError):
            meta.parse_primary(bad)
    with pytest.raises(ValueError):
        meta.make_primary("pca", {"bogus": 1}, config.resolve({}), panel=synthetic_panel(days=3))


def test_fingerprint_is_the_data_only():
    data = {"source": "bars", "exchange": "ex", "symbol": "SYN", "kind": "time", "threshold": 60.0, "start": 0,
            "end": 10 * DAY_MS}
    cfg = {**config.resolve({}), "holdout_from": 8 * DAY_MS, "label_rule": "take"}
    fp = meta.fingerprint(data, cfg)
    for change in ({"pt": 2.0}, {"sl": 3.0}, {"max_bars": 50}, {"vol_span": 20}, {"label_rule": "profit"},
                   {"fee_bps": 0.0}, {"slippage_bps": 0.0}, {"model": "lightgbm"}, {"step": 0.25}):
        assert meta.fingerprint(data, {**cfg, **change}) == fp, change  # choices on the same data: one family
    assert meta.fingerprint(data, {**cfg, "holdout_from": 7 * DAY_MS}) != fp
    assert meta.fingerprint({**data, "exchange": "other"}, cfg) != fp
    assert meta.fingerprint({**data, "threshold": 30.0}, cfg) != fp


@pytest.mark.parametrize("kind,params", [
    ("pairs", {"n_pairs": 0}), ("pairs", {"n_pairs": -1}), ("pairs", {"n_pairs": 2.5}), ("pairs", {"entry": -1}),
    ("pairs", {"exit": 2.5}), ("pairs", {"stop": 1.0}), ("pca", {"k": 0}), ("pca", {"window": 5}),
    ("pca", {"entry": 0}), ("pca", {"exit": -0.5}), ("pca", {"k": 6})])
def test_panel_parameters_are_range_checked(kind, params):
    with pytest.raises(ValueError):
        meta.make_primary(kind, params, config.resolve({}), panel=synthetic_panel(days=3))


def test_panel_size_is_capped(monkeypatch):
    pd = synthetic_panel(days=3)
    monkeypatch.setattr(meta, "MAX_CELLS", len(pd.t) * len(pd.symbols) ** 2 - 1)
    with pytest.raises(ValueError, match="too large"):
        meta.make_primary("pca", {"window": 200}, config.resolve({}), panel=pd)


# --- the meta model (needs the ML packages) -------------------------------------------------------------------------

def events(n=2000, seed=0, informative=True):
    """Bets of a primary that is right 40% of the time; with `informative`, feature 0 tells which 40%."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] > np.quantile(X[:, 0], 0.6)).astype(np.int64) if informative else (rng.random(n) < 0.4).astype(np.int64)
    flip = rng.random(n) < 0.05
    y[flip] = 1 - y[flip]
    t0 = np.arange(n, dtype=np.int64) * 3
    ds = dataset.Dataset(X, y, t0, t0 + 2, np.zeros(n, np.int8), np.zeros(n), int(t0[-1]) + 3, ["f0", "f1", "f2", "f3"])
    return ds, dataset.split(ds.t0, ds.t1, 3, 10, int(n * 0.8))


@needs_ml
def test_meta_raises_precision_and_keeps_most_of_the_recall():
    ds, sp = events()
    p = meta.predict(ds, sp, config.resolve(FAST))["p"]
    for idx in (sp.dev, sp.holdout):
        y = ds.y[idx]
        primary, filtered = meta.classify(y, np.ones(len(idx), bool)), meta.classify(y, p[idx] > 0.5)
        assert 0.35 < primary["precision"] < 0.45 and primary["recall"] == 1
        assert filtered["precision"] > 0.8 and filtered["recall"] > 0.75 and filtered["f1"] > primary["f1"] + 0.2


@needs_ml
def test_the_holdout_bets_never_reach_the_model():
    ds, sp = events(800)
    cfg = config.resolve(FAST)
    a = meta.predict(ds, sp, cfg)["p"]
    y = ds.y.copy()
    y[sp.holdout] = 1 - y[sp.holdout]  # only the holdout labels change: no model may have trained on them
    b = meta.predict(replace(ds, y=y), sp, cfg)["p"]
    np.testing.assert_array_equal(a[sp.dev], b[sp.dev])
    np.testing.assert_array_equal(a[sp.holdout], b[sp.holdout])


@needs_ml
def test_on_noise_meta_shows_no_edge_after_deflation_and_runs_are_logged(tmp_path):
    from pradolab.ml import tracking
    bars = synthetic_bars(6000, seed=11)
    cfg = {**config.resolve({**FAST, "max_bars": 10}), "step": 0.1}
    cfg["holdout_from"] = int(bars.t_close[int(len(bars) * 0.8)])
    data = {"source": "bars", "exchange": "ex", "symbol": "SYN", "kind": "time", "threshold": 60.0,
            "start": int(bars.t_open[0]), "end": int(bars.t_close[-1])}
    prims = [meta.rule_primary(bars, "sma_cross", {"fast": 10, "slow": 30}),
             meta.rule_primary(bars, "zscore", {"n": 50, "entry": 1.5})]
    out = meta.run(prims, cfg, tmp_path, data)
    assert out["n_trials"] == 6 == len(out["trials"]) == out["dsr_trials"] and not out["skipped"]
    for t in out["trials"]:
        for seg in meta.SEGMENTS:
            assert t[f"{seg}_dsr"] is None or t[f"{seg}_dsr"] < 0.95, t  # no edge survives counting 6 trials
            assert t[f"{seg}_dsr_gross"] is None or t[f"{seg}_dsr_gross"] < 0.95, t
    p = out["primaries"][0]
    assert p["segments"]["dev"]["primary"]["recall"] == 1 and sum(map(sum, p["confusion"]["dev"]["meta"])) == p["dev"]
    assert len(p["sizes"]["holdout"]) == 10 and set(p["equity"]["dev"]) == {"t", *meta.VARIANTS}
    assert 0 <= out["pbo_dev"] <= 1
    assert [r["id"] for r in meta.list_runs(tmp_path)] == [out["id"]]
    assert tracking.list_runs(tmp_path) == []  # the classifier's run table stays as it was
    again = meta.run(prims[:1], {**cfg, "label_rule": "profit", "max_bars": 15}, tmp_path, data)
    assert again["dsr_trials"] == 9 and meta.load(tmp_path, out["id"])["dsr_trials"] == 9  # across runs and labels
    from pradolab.ml import train
    train.run(bars, cfg, tmp_path, {"exchange": "ex"})  # the classifier scores the same holdout once more
    assert meta.load(tmp_path, out["id"])["holdout_looks"] == 10  # 9 meta trials + 1 classifier run
    assert tracking.list_runs(tmp_path)[0]["holdout_looks"] == 10  # and the classifier counts the meta trials


@needs_ml
def test_pca_primary_end_to_end_on_a_synthetic_panel():
    pd = synthetic_panel(days=5)
    cfg = {**config.resolve({**FAST, "max_bars": 15, "fee_bps": 0, "slippage_bps": 0, "weights": "uniqueness"}),
           "step": 0.0}
    pr = meta.make_primary("pca", {"window": 200}, cfg, panel=pd)
    res = meta.evaluate(pr, cfg, int(pd.t[int(len(pd.t) * 0.85)]))
    assert res["name"].endswith("w=uniqueness") and 0 < res["weight_mean_uniqueness"] < 1  # per instrument
    assert res["weight_ess"] < res["labelled"]
    assert res["dev"] > 100 and res["holdout_bets"] > 20
    s = res["segments"]["dev"]
    assert s["primary"]["bets"] == res["dev"] and s["filter"]["bets"] <= res["dev"]
    assert all(math.isfinite(s[v]["total_return"]) for v in meta.VARIANTS)
    assert len(res["returns"]["dev"]["primary"]) == len(res["returns"]["dev"]["sized"])
    assert ML


# --- UI API ---------------------------------------------------------------------------------------------------------

def test_metalabel_api_validates_and_runs_a_job(tmp_path):
    import json
    import time

    from test_ml import record

    from pradolab.ui.server import Api
    record(tmp_path, n=12000)
    api = Api(tmp_path)
    req = {"exchange": "testex", "symbol": "BTCUSDT", "kind": "tick", "size_mode": "threshold", "size": 2, **FAST,
           "max_bars": 10, "family": "rule", "strategy": "sma_cross", "params": {"fast": 5, "slow": 20}}
    for bad in ({"family": "nope"}, {"strategy": "nope"}, {"params": {"fast": "x"}}, {"step": 1.5},
                {"family": "pca", "start": None}, {"family": "pca", "params": {"bogus": 1}, "start": 0, "end": DAY_MS}):
        with pytest.raises(ValueError):
            api.ml_metalabel({**req, **bad})
    with pytest.raises(ValueError):
        api.ml_metalabel_run("../x")
    if not ML:
        with pytest.raises(ValueError, match="venv"):
            api.ml_metalabel(req)
        assert api.ml_metalabel_runs() == {"runs": []}
        return
    job = api.ml_metalabel(req)["job"]
    deadline = time.time() + 120
    while (state := api.ml_job(job))["state"] in ("queued", "running"):
        assert time.time() < deadline
        time.sleep(0.2)
    assert state["state"] == "done", state["error"]
    runs = api.ml_metalabel_runs()["runs"]
    assert [r["id"] for r in runs] == [state["result"]] and runs[0]["n_trials"] == 3
    out = api.ml_metalabel_run(state["result"])
    json.dumps(out, allow_nan=False)
    assert out["primaries"][0]["name"] == "sma_cross fast=5 slow=20" and len(out["trials"]) == 3
    assert api.ml_runs() == {"runs": []}  # not in the classifier's table
