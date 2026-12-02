from math import comb

import numpy as np
import pytest
from test_ml import FAST, needs_ml, synthetic_bars

from tgbot.backtest.overfit import cpcv, cpcv_select, purged_kfold
from tgbot.ml import config, dataset


def windows(n=600, h=5):
    t0 = np.arange(n)
    return t0, t0 + h


# --- the splits and the paths (numpy only) ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_groups,k", [(6, 2), (5, 1), (8, 3), (10, 2), (4, 3)])
def test_number_of_splits_and_paths_match_the_formula(n_groups, k):
    out = cpcv(*windows(), n_groups, k)
    assert len(out["splits"]) == comb(n_groups, k)
    assert out["paths"].shape == (comb(n_groups - 1, k - 1), n_groups)  # = k / N x C(N, k)
    assert comb(6, 2) == 15 and comb(5, 1) == 5  # N = 6, k = 2: 15 splits, 5 paths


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
    from tgbot.ml import tracking, train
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
