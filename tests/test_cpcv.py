from math import comb

import numpy as np
import pytest
from test_ml import FAST, needs_ml, synthetic_bars

from pradolab.backtest.overfit import cpcv, cpcv_select, purged_kfold
from pradolab.ml import config, dataset


def windows(n=600, h=5):
    t0 = np.arange(n)
    return t0, t0 + h


# --- the splits and the paths (numpy only) ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_groups,k", [(6, 2), (5, 1), (8, 3), (10, 2), (4, 3)])
def test_number_of_splits_and_paths_match_the_formula(n_groups, k):
    out = cpcv(*windows(), n_groups, k)
    assert len(out["splits"]) == comb(n_groups, k)
    assert out["paths"].shape == (comb(n_groups - 1, k - 1), n_groups)  # = k / N x C(N, k)


@pytest.mark.parametrize("n_groups,k", [(6, 2), (7, 3), (5, 4)])
def test_every_observation_is_tested_exactly_once_per_path(n_groups, k):
    t0, t1 = windows(301)
    out = cpcv(t0, t1, n_groups, k)
    for row in out["paths"]:
        tested = np.zeros(len(t0), int)
        for g, s in enumerate(row):
            train, test = out["splits"][s]
            assert set(out["groups"][g]) <= set(test)  # the split chosen for group g tests g
            tested[out["groups"][g]] += 1
        assert np.all(tested == 1)
    for g in range(n_groups):  # every split testing g is used by exactly one path
        assert sorted(out["paths"][:, g]) == [s for s, c in enumerate(out["combos"]) if g in c]


def test_training_samples_are_purged_and_embargoed_around_every_test_group():
    t0, t1 = windows(600, h=7)
    emb = 12
    out = cpcv(t0, t1, 6, 2, embargo=emb)
    for (train, test), combo in zip(out["splits"], out["combos"]):
        assert not set(train) & set(test)
        for g in combo:
            start, end = t0[out["groups"][g][0]], t1[out["groups"][g]].max()
            overlap = (t1[train] >= start) & (t0[train] <= end)
            embargoed = (t0[train] > end) & (t0[train] <= end + emb)
            assert not overlap.any() and not embargoed.any()
        kept = np.setdiff1d(np.arange(len(t0)), test)
        far = [i for i in kept if all(t1[i] < t0[out["groups"][g][0]] or t0[i] > t1[out["groups"][g]].max() + emb
                                       for g in combo)]
        assert set(far) == set(train)  # nothing else is dropped


def test_one_test_group_is_purged_k_fold():
    t0, t1 = windows(500, h=4)
    out = cpcv(t0, t1, 5, 1, embargo=3)
    for (train, test), (tr, te) in zip(out["splits"], purged_kfold(t0, t1, 5, 3)):
        np.testing.assert_array_equal(test, te)
        np.testing.assert_array_equal(train, tr)


def test_bad_settings_are_refused():
    for n_groups, k in ((6, 0), (6, 6), (1, 1), (700, 2)):
        with pytest.raises(ValueError):
            cpcv(*windows(), n_groups, k)
    with pytest.raises(ValueError):
        config.resolve({"cpcv_groups": 6, "cpcv_k": 6})
    for n_groups, k in ((30, 15), (12, 6), (10, 4)):  # 155M, 924 and 210 splits: refused before anything is built
        with pytest.raises(ValueError, match="splits"):
            config.resolve({"cpcv_groups": n_groups, "cpcv_k": k})
        with pytest.raises(ValueError, match="splits"):
            cpcv(np.arange(1000), np.arange(1000), n_groups, k)
    assert config.resolve({"cpcv_groups": 9, "cpcv_k": 2})["cpcv_k"] == 2  # 36 splits
    assert config.resolve({})["cpcv_groups"] == 0  # off by default


def test_selecting_the_best_trial_on_each_split_gives_a_sharpe_per_path():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, (3000, 8))
    r[:, 3] += 0.003  # one trial has a real edge
    out = cpcv_select(r, 6, 2, embargo=10)
    assert len(out["paths"]) == 5 and out["picks"].count(3) == 15  # it wins every training set
    assert all(p["sharpe"] > 0 for p in out["paths"]) and len(out["paths"][0]["returns"]) == 3000
    noise = cpcv_select(rng.normal(0, 0.01, (3000, 8)), 6, 2, embargo=10)
    assert abs(np.mean([p["sharpe"] for p in noise["paths"]])) < abs(np.mean([p["sharpe"] for p in out["paths"]]))


# --- in ML training ----------------------------------------------------------------------------------------------------

@needs_ml
def test_cpcv_paths_in_a_training_run(tmp_path):
    from pradolab.ml import tracking, train
    bars = synthetic_bars(3000, signal=1.5, seed=7)
    cfg = config.resolve({**FAST, "cpcv_groups": 6, "cpcv_k": 2})
    ds, sp = dataset.prepare(bars, cfg)
    out = train.cpcv_paths(bars, ds, sp, cfg)
    assert out["splits"] == 15 and len(out["paths"]) == 5
    assert all(p["auc"] > 0.55 for p in out["paths"])  # the planted signal shows on every path
    r = train.run(bars, cfg, tmp_path, {"exchange": "ex"})
    assert len(r["cpcv"]["paths"]) == 5
    m = tracking.client(tmp_path).get_run(r["id"]).data.metrics
    assert m["cpcv_paths"] == 5 and m["cpcv_sharpe_min"] <= m["cpcv_sharpe_mean"] <= m["cpcv_sharpe_max"]


def test_selection_cpcv_purges_by_the_span_of_each_row():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, (1200, 4))
    span0, span1 = np.arange(1200) // 100 * 100 - 100, np.arange(1200) // 100 * 100 + 99  # a block and the one before
    out = cpcv_select(r, 6, 2, t0=span0, t1=span1)
    cv = cpcv(span0, span1, 6, 2)
    for (train, test), combo in zip(cv["splits"], cv["combos"]):
        for g in combo:  # no training row's span touches a test group's
            lo, hi = span0[cv["groups"][g][0]], span1[cv["groups"][g]].max()
            assert not np.any((span1[train] >= lo) & (span0[train] <= hi))
    assert len(out["paths"]) == 5


def test_statarb_cpcv_report():
    from pradolab.backtest.statarb import print_cpcv
    rng = np.random.default_rng(2)
    rep = {"returns": rng.normal(0, 0.01, (900, 3)), "start_row": 199,
           "folds": [(i * 100, i * 100 + 200, i * 100 + 300) for i in range(9)],  # 2 formation + 1 trading block
           "trials": [{"strategy": "pca", "params": {"k": k}} for k in (1, 2, 3)]}
    out = print_cpcv(rep, 9, 2)
    assert len(out["sharpe"]) == 8 and len(out["picks"]) == 36 and out["n_groups"] == 9
    assert out["embargo"] == 300  # formation + trading rows after each test group


@needs_ml
def test_cpcv_after_a_study_is_marked_as_selected_on_the_same_data(tmp_path):
    from pradolab.ml import tracking, tune
    bars = synthetic_bars(3000, signal=1.5, seed=8)
    cfg = config.resolve({**FAST, "cpcv_groups": 4, "cpcv_k": 1, "symbol": "SYN", "kind": "time"})
    tracking.ml_dir(tmp_path).mkdir(parents=True)
    out = tune.run_study(bars, cfg, tmp_path, "cp", 2)
    assert out["cpcv"]["after_selection"] is True and out["cpcv"]["selected_from"] == 2
    assert all(p["dsr"] is not None for p in out["cpcv"]["paths"])  # deflated by the tries made on these data
