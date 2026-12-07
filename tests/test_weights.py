from dataclasses import replace

import numpy as np
import pytest
from test_ml import FAST, needs_ml, synthetic_bars

from pradolab.ml import config, dataset, train, weights


# --- AFML ch. 4 on hand-made label windows (numpy only) --------------------------------------------------------------
# A label decided at the close of bar t0 and ended at the close of t1 is built from the returns of bars t0+1 .. t1.

def test_concurrency_counts_the_labels_open_on_each_bar():
    c = weights.concurrency([0, 1, 4], [3, 2, 6], 8)
    np.testing.assert_array_equal(c, [0, 1, 2, 1, 0, 1, 1, 0])


def test_non_overlapping_labels_get_equal_weights():
    t0 = np.arange(0, 50, 5)
    t1 = t0 + 5  # back to back, never sharing a bar
    np.testing.assert_allclose(weights.uniqueness(t0, t1), 1.0)
    np.testing.assert_allclose(weights.sample_weights(t0, t1, mode="uniqueness"), 1.0)


def test_fully_overlapping_labels_get_low_weights():
    t0 = np.r_[np.zeros(4, int), 10]
    t1 = np.r_[np.full(4, 5), 15]  # four labels on the same bars, one alone
    u = weights.uniqueness(t0, t1)
    np.testing.assert_allclose(u, [0.25, 0.25, 0.25, 0.25, 1.0])
    w = weights.sample_weights(t0, t1, mode="uniqueness")
    assert w.mean() == pytest.approx(1.0) and w[0] == pytest.approx(w[4] / 4)


def test_uniqueness_of_a_partial_overlap_by_hand():
    # bars 1-3 for label A, bars 3-4 for label B: bar 3 is shared (concurrency 2)
    u = weights.uniqueness([0, 2], [3, 4])
    np.testing.assert_allclose(u, [(1 + 1 + 0.5) / 3, (0.5 + 1) / 2])


def test_return_attribution_shares_each_bar_return_among_the_open_labels():
    r = np.array([np.nan, 0.01, -0.02, 0.03, 0.01])
    w = weights.attribution([0, 2], [3, 4], r)
    np.testing.assert_allclose(w, [abs(0.01 - 0.02 + 0.03 / 2), abs(0.03 / 2 + 0.01)])
    sw = weights.sample_weights([0, 2], [3, 4], r, mode="return")
    np.testing.assert_allclose(sw, w / w.mean())


def test_time_decay_keeps_the_newest_at_one_and_the_oldest_at_the_floor():
    u = np.full(10, 0.5)
    np.testing.assert_allclose(weights.time_decay(u, 1.0), 1.0)  # no decay
    d = weights.time_decay(u, 0.2)
    assert d[-1] == pytest.approx(1.0) and np.all(np.diff(d) > 0) and d[0] == pytest.approx(0.2 + 0.8 / 10)
    d = weights.time_decay(u, -0.5)  # the oldest half gets no weight
    assert np.all(d[:5] == 0) and np.all(d[5:] > 0) and d[-1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        weights.time_decay(u, 1.5)


def test_sequential_bootstrap_draws_more_unique_samples_than_a_plain_bootstrap():
    # AFML 4.5.3's Monte Carlo: 10 labels of 1-5 bars on 100 bars, a bootstrap of 10 draws, many repetitions. A plain
    # bootstrap often draws a label twice (two copies of one move); the sequential one avoids that.
    seq, plain = [], []
    for k in range(300):
        r = np.random.default_rng(k)
        t0 = np.sort(r.integers(0, 100, 10))
        t1 = t0 + r.integers(1, 6, 10)
        seq.append(weights.bootstrap_uniqueness(t0, t1, weights.sequential_bootstrap(t0, t1, rng=r)))
        plain.append(weights.bootstrap_uniqueness(t0, t1, r.integers(0, 10, 10)))
    assert np.mean(seq) > np.mean(plain) + 0.05 and np.median(seq) > np.median(plain)
    idx = weights.sequential_bootstrap(t0, t1, 50, rng=np.random.default_rng(1))
    assert len(idx) == 50 and idx.min() >= 0 and idx.max() < len(t0)


def test_sequential_bootstrap_spreads_the_draws_over_unique_samples():
    # 20 identical windows and 20 separate ones: the first draw of a crowded window makes the others less likely
    t0 = np.r_[np.zeros(20, int), np.arange(100, 300, 10)]
    t1 = t0 + 5
    idx = weights.sequential_bootstrap(t0, t1, 400, rng=np.random.default_rng(2))
    assert np.mean(idx < 20) < 0.3  # a plain bootstrap gives the crowded group half the draws


def test_groups_do_not_dilute_each_other():
    # two instruments with the same windows: different price paths, so each keeps uniqueness 1
    np.testing.assert_allclose(weights.uniqueness([0, 0], [5, 5], group=[0, 1]), 1.0)
    np.testing.assert_allclose(weights.uniqueness([0, 0], [5, 5]), 0.5)


def test_config_takes_the_weight_mode_and_decay():
    assert config.resolve({})["weights"] == "none" and config.resolve({})["decay"] == 1.0
    assert config.resolve({"weights": "seqboot", "decay": 0.5})["weights"] == "seqboot"
    for bad in ({"weights": "nope"}, {"decay": 2}):
        with pytest.raises(ValueError):
            config.resolve(bad)


def test_dataset_carries_uniqueness_groups_and_base_weights():
    bars = synthetic_bars(1500, seed=3)
    none = dataset.build(bars, **config.resolve({"max_bars": 10}))
    assert none.w is None and none.u is not None and none.group is None
    ds = dataset.build(bars, **config.resolve({"max_bars": 10, "weights": "return"}))
    r = np.r_[np.nan, np.diff(np.log(bars.close))]
    np.testing.assert_allclose(ds.w, weights.attribution(ds.t0, ds.t1, r))  # decay and scale come per training set
    np.testing.assert_allclose(ds.u, weights.uniqueness(ds.t0, ds.t1))


def _prepared(mode, decay=1.0, scale_holdout=1.0, n=3000):
    bars = synthetic_bars(n, seed=8)
    if scale_holdout != 1:  # a more volatile holdout: rewrite the closes after the holdout starts
        k = int(n * 0.8)
        c = bars.close.copy()
        c[k:] = c[k] * np.exp(np.cumsum(np.diff(np.log(bars.close[k - 1:])) * scale_holdout))
        bars = replace(bars, close=c)
    cfg = config.resolve({**FAST, "max_bars": 10, "weights": mode, "decay": decay, "folds": 5, "embargo": 5})
    ds, sp = dataset.prepare(bars, cfg)
    return ds, sp, cfg


def test_training_weights_are_scaled_and_decayed_within_each_training_set():
    ds, sp, cfg = _prepared("return")
    w = train.fit_weights(ds, sp.dev, cfg, (0, 0))
    assert w.mean() == pytest.approx(1.0)
    for tr, _ in sp.folds:  # mean 1 in every training set, so min_child_weight keeps its meaning
        assert train.fit_weights(ds, tr, cfg, (0, 0)).mean() == pytest.approx(1.0)
    ds2, sp2, _ = _prepared("return", scale_holdout=3.0)  # the holdout's returns never reach development weights
    np.testing.assert_allclose(train.fit_weights(ds2, sp2.dev, cfg, (0, 0)), w)
    ds, sp, cfg = _prepared("none", decay=-0.5)
    w = train.fit_weights(ds, sp.dev, cfg, (0, 0))
    assert np.mean(w == 0) == pytest.approx(0.5, abs=0.05)  # the oldest half of what this model trains on


def test_unweighted_runs_have_no_training_weights():
    ds, sp, cfg = _prepared("none")
    assert train.fit_weights(ds, sp.dev, cfg, (0, 0)) is None


def test_seqboot_draws_per_instrument():
    # two instruments with the same windows: their bets do not share a price path
    t0 = np.r_[np.arange(0, 200, 10), np.arange(0, 200, 10)]
    t1, g = t0 + 10, np.r_[np.zeros(20, int), np.ones(20, int)]
    plain = np.mean([weights.bootstrap_uniqueness(t0, t1, weights.sequential_bootstrap(
        t0, t1, rng=np.random.default_rng(k)), g) for k in range(10)])
    grouped = np.mean([weights.bootstrap_uniqueness(t0, t1, weights.sequential_bootstrap(
        t0, t1, rng=np.random.default_rng(k), group=g), g) for k in range(10)])
    assert grouped > plain
    ds = dataset.Dataset(np.zeros((40, 1)), np.zeros(40, np.int64), t0, t1, np.zeros(40, np.int8), np.zeros(40), 220,
                         ["x"])
    ds = dataset.weigh(ds, None, "seqboot", group=g)
    cfg = {**config.resolve({"weights": "seqboot"}), "seed": 3}
    idx = np.arange(40)
    want = np.bincount(weights.sequential_bootstrap(t0, t1, rng=np.random.default_rng([3, 2, 0]), group=g), minlength=40)
    np.testing.assert_allclose(train.fit_weights(ds, idx, cfg, (2, 0)), want * 40 / want.sum())


def test_infinite_and_grouped_returns_in_attribution():
    r = np.array([np.nan, 0.01, np.inf, 0.02, -np.inf, 0.01])  # a value of 0 in a series gives log returns of -inf
    w = weights.attribution([0, 2, 3], [2, 4, 5], r)
    assert np.isfinite(w).all() and w.max() < 1
    cols = np.zeros((6, 8))
    cols[1:, 3], cols[1:, 7] = 0.01, -0.02  # instruments 3 and 7: each label uses its own column
    np.testing.assert_allclose(weights.attribution([0, 0], [2, 2], cols, group=[3, 7]), [0.02, 0.04])


def test_tune_resume_check_covers_the_weights_code():
    from pradolab.ml import tune
    assert "weights.py" in [p.name for p in tune.CODE]


def test_cli_weightings():
    from types import SimpleNamespace

    from pradolab.ml.__main__ import weightings
    assert weightings(SimpleNamespace(weights="none, uniqueness,seqboot", cmd="train")) == ["none", "uniqueness", "seqboot"]
    assert weightings(SimpleNamespace(weights="", cmd="meta")) == ["none"]
    for bad in (SimpleNamespace(weights="none,bogus", cmd="train"), SimpleNamespace(weights="none,return", cmd="tune")):
        with pytest.raises(SystemExit):
            weightings(bad)


# --- weighted training and scoring (needs the ML packages) ----------------------------------------------------------

@needs_ml
def test_scores_are_weighted():
    from sklearn.metrics import log_loss, roc_auc_score
    from pradolab.ml import models
    rng = np.random.default_rng(4)
    y, p, w = rng.integers(0, 2, 200), rng.uniform(0.05, 0.95, 200), rng.uniform(0.1, 2, 200)
    s = models.scores(y, p, w)
    assert s["logloss"] == pytest.approx(log_loss(y, p, sample_weight=w))
    assert s["auc"] == pytest.approx(roc_auc_score(y, p, sample_weight=w))
    assert s["accuracy"] == pytest.approx(np.average((p > 0.5) == y, weights=w))
    assert models.scores(y, p)["logloss"] == pytest.approx(log_loss(y, p))


@needs_ml
@pytest.mark.parametrize("mode", ["uniqueness", "return", "seqboot"])
def test_weighted_cross_validation_runs_and_differs_from_unweighted(mode):
    from pradolab.ml import train
    bars = synthetic_bars(signal=1.5, seed=5)  # the planted signal of test_ml, 3-bar labels: uniqueness ~1/3
    base = dict(FAST)
    out = {}
    for m in ("none", mode):
        cfg = config.resolve({**base, "weights": m})
        ds, sp = dataset.prepare(bars, cfg)
        out[m] = train.cross_validate(ds, sp, cfg, explain=False)
    a, b = out["none"]["p"]["model"], out[mode]["p"]["model"]
    dev = np.isfinite(a)
    assert np.isfinite(b[dev]).all() and not np.allclose(a[dev], b[dev])
    assert out["none"]["cv"]["model"]["auc"] > 0.6 and out[mode]["cv"]["model"]["auc"] > 0.6  # still finds it


@needs_ml
@pytest.mark.parametrize("mode,decay", [("none", -0.2), ("uniqueness", -0.5), ("seqboot", 0.3)])
def test_time_decay_trains_and_scores_end_to_end(mode, decay):
    ds, sp, cfg = _prepared(mode, decay)  # 5 folds: the oldest share of the data falls in fold 1's test block
    out = train.cross_validate(ds, sp, cfg, explain=True)
    assert np.isfinite(out["cv"]["model"]["logloss"]) and np.isfinite(out["cv_u"]["model"]["logloss"])


@needs_ml
def test_zero_weights_score_as_unweighted():
    from pradolab.ml import models
    y, p = np.array([0, 1, 1, 0]), np.array([0.2, 0.7, 0.6, 0.4])
    assert models.scores(y, p, np.zeros(4)) == models.scores(y, p)
    assert train._logloss(y, p, np.zeros(4)) == pytest.approx(train._logloss(y, p))


@needs_ml
@pytest.mark.parametrize("mode", ["none", "uniqueness", "seqboot"])
def test_every_run_is_scored_on_the_same_two_yardsticks(mode):
    from pradolab.ml import models
    ds, sp, cfg = _prepared(mode)
    out = train.cross_validate(ds, sp, cfg, explain=False)
    for f, (_, te) in zip(out["folds"], sp.folds):
        p = out["p"]["model"][te]
        assert f["scores"]["model"] == models.scores(ds.y[te], p)  # unweighted, whatever the training weights
        assert f["scores_u"]["model"] == models.scores(ds.y[te], p, ds.u[te])  # by uniqueness
    assert set(out["cv_u"]) == set(out["cv"])


@needs_ml
def test_seqboot_does_not_depend_on_explain():
    ds, sp, cfg = _prepared("seqboot")
    a = train.cross_validate(ds, sp, cfg, explain=False)["p"]["model"]
    b = train.cross_validate(ds, sp, cfg, explain=True)["p"]["model"]
    np.testing.assert_array_equal(a, b)  # an Optuna trial (no importance) equals the train run that repeats it


@needs_ml
def test_train_runs_log_both_yardsticks_and_the_cli_pbo(tmp_path, monkeypatch):
    import sys

    from test_ml import record

    from pradolab.ml import tracking
    from pradolab.ml.__main__ import main
    record(tmp_path, n=6000)
    args = ["pradolab.ml", "train", "--root", str(tmp_path), "--exchange", "testex", "--symbol", "BTCUSDT", "--bars",
            "tick", "--threshold", "2", "--weights", "none,uniqueness", "-s", "decay=0.8",
            *[x for k, v in {**FAST, "max_bars": 5}.items() for x in ("-s", f"{k}={v}")]]
    monkeypatch.setattr(sys, "argv", args)
    main()
    rows = tracking.list_runs(tmp_path)
    assert len(rows) == 2 and rows[0]["pbo"] == rows[1]["pbo"] and 0 <= rows[0]["pbo"] <= 1
    c = tracking.client(tmp_path)
    for row in rows:
        run = c.get_run(row["id"])
        m = run.data.metrics
        for k in ("cv_logloss", "cv_logloss_u", "cv_logloss_u_majority", "holdout_logloss_u", "weight_mean_uniqueness"):
            assert k in m, (run.data.params["weights"], k)
        assert run.data.params["decay"] == "0.8" and m["weight_ess"] <= m["dev"]
    assert {c.get_run(r["id"]).data.params["weights"] for r in rows} == {"none", "uniqueness"}
    assert rows[0]["dsr_trials"] == 2  # one family of trials


@needs_ml
def test_meta_runs_several_weightings_as_trials(tmp_path):
    from test_meta import synthetic_panel

    from pradolab.ml import meta
    pd = synthetic_panel(days=5)
    cfg = {**config.resolve({**FAST, "max_bars": 15}), "step": 0.0, "holdout_from": int(pd.t[int(len(pd.t) * 0.85)])}
    pr = meta.make_primary("pca", {"window": 200}, cfg, panel=pd)
    out = meta.run([pr], cfg, tmp_path, {"source": "panel", "exchange": "ex", "top": 6, "bars_per_day": 1, "every": 1,
                                         "start": int(pd.t[0]), "end": int(pd.t[-1])}, weightings=["none", "uniqueness"])
    assert out["n_trials"] == 6 and [p["weights"] for p in out["primaries"]] == ["none", "uniqueness"]
    assert out["primaries"][1]["name"].endswith("w=uniqueness") and "cv_u" in out["primaries"][1]


def test_meta_weighs_bets_per_instrument(monkeypatch):
    from test_meta import synthetic_panel

    from pradolab.ml import meta
    seen = {}

    class Stop(Exception):
        pass

    def spy(ds, r, mode="none", decay=1.0, group=None):
        seen.update(group=group, r=r)
        raise Stop

    monkeypatch.setattr(meta.dataset, "weigh", spy)
    pd = synthetic_panel(days=4)
    cfg = config.resolve({"weights": "uniqueness"})
    pr = meta.make_primary("pca", {"window": 200}, cfg, panel=pd)
    with pytest.raises(Stop):
        meta.evaluate(pr, cfg, int(pd.t[-300]))
    assert seen["group"] is not None and len(np.unique(seen["group"])) > 1 and seen["r"].shape == pr.value.shape
