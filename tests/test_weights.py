import numpy as np
import pytest
from test_ml import FAST, needs_ml, synthetic_bars

from tgbot.ml import config, dataset, weights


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


def test_dataset_carries_scoring_weights():
    bars = synthetic_bars(1500, seed=3)
    none = dataset.build(bars, **config.resolve({"max_bars": 10}))
    assert none.w is None
    ds = dataset.build(bars, **config.resolve({"max_bars": 10, "weights": "uniqueness", "decay": 0.5}))
    assert ds.w.shape == ds.y.shape and ds.w.mean() == pytest.approx(1.0) and ds.decay[-1] == pytest.approx(1.0)
    np.testing.assert_allclose(ds.w, weights.sample_weights(ds.t0, ds.t1, mode="uniqueness", decay=0.5))


# --- weighted training and scoring (needs the ML packages) ----------------------------------------------------------

@needs_ml
def test_scores_are_weighted():
    from sklearn.metrics import log_loss, roc_auc_score
    from tgbot.ml import models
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
    from tgbot.ml import train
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
def test_train_run_logs_the_weights_and_cli_pbo(tmp_path):
    from tgbot.ml import tracking, train
    bars = synthetic_bars(2500, seed=6)
    cfg = config.resolve({**FAST, "max_bars": 10, "weights": "uniqueness", "decay": 0.8})
    r = train.run(bars, cfg, tmp_path, {"exchange": "ex"})
    run = tracking.client(tmp_path).get_run(r["id"])
    assert run.data.params["weights"] == "uniqueness" and run.data.params["decay"] == "0.8"
    assert 0 < run.data.metrics["weight_mean_uniqueness"] < 1 and run.data.metrics["weight_ess"] < r["dataset"]["samples"]
    assert len(tracking.load_table(tmp_path, r["id"], "returns.parquet")["log_return"]) > 100
    r0 = train.run(bars, {**cfg, "weights": "none", "decay": 1.0}, tmp_path, {"exchange": "ex"})
    value = train.log_pbo(tmp_path, [r["id"], r0["id"]])  # the CLI does this across the runs of one command
    assert 0 <= value <= 1
    rows = {x["id"]: x for x in tracking.list_runs(tmp_path)}
    assert rows[r["id"]]["pbo"] == pytest.approx(value) and rows[r0["id"]]["dsr_trials"] == 2  # one family of trials
