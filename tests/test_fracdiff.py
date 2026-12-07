import numpy as np
import pytest
from test_ml import FAST, needs_ml, synthetic_bars

from pradolab.ml import config, dataset, fracdiff
from pradolab.ml.features import NAMES, features


def walk(n=3000, seed=0):
    return np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n))


# --- the weights and the fixed-width window (numpy only) -------------------------------------------------------------

def test_weights_follow_the_books_recursion():
    # w_0 = 1, w_k = -w_{k-1} (d - k + 1) / k   (AFML snippet 5.1); for d = 0.5: 1, -1/2, -1/8, -1/16, -5/128
    w = fracdiff.weights(0.5, 1e-3)
    np.testing.assert_allclose(w[:5], [1, -0.5, -0.125, -0.0625, -0.0390625])
    assert abs(w[-1]) >= 1e-3 > abs(-w[-1] * (0.5 - len(w) + 1) / len(w))  # cut at the first |w| below the threshold
    for d in (0.1, 0.37, 0.8, 1.6):
        w = fracdiff.weights(d, 1e-5)
        k = np.arange(1, len(w))
        np.testing.assert_allclose(w[1:], np.cumprod((k - 1 - d) / k), rtol=1e-10)  # = prod (i - d) / (i + 1)


def test_d_zero_keeps_the_series_and_d_one_is_the_first_difference():
    x = walk(200)
    np.testing.assert_array_equal(fracdiff.ffd(x, 0.0), x)
    one = fracdiff.ffd(x, 1.0)
    assert np.isnan(one[0]) and len(fracdiff.weights(1.0)) == 2
    np.testing.assert_allclose(one[1:], np.diff(x), atol=1e-15)


def test_ffd_has_a_fixed_window_and_no_look_ahead():
    x = walk(2000, 1)
    w = fracdiff.weights(0.4, 1e-4)
    out = fracdiff.ffd(x, 0.4, 1e-4)
    assert np.isnan(out[:len(w) - 1]).all() and np.isfinite(out[len(w) - 1:]).all()
    t = 1500
    assert out[t] == pytest.approx(w @ x[t - np.arange(len(w))])  # x_t - 0.4 x_{t-1} - ...
    for k in (800, 1999):
        y = x.copy()
        y[k:] += 5.0
        np.testing.assert_array_equal(fracdiff.ffd(y, 0.4, 1e-4)[:k], out[:k])


def test_adf_with_a_constant_separates_stationary_from_random_walks():
    rng = np.random.default_rng(2)
    ar = np.zeros(3000)
    for t in range(1, 3000):
        ar[t] = 0.5 * ar[t - 1] + rng.normal()
    assert fracdiff.adf(ar + 100) < fracdiff.critical(3000) - 10  # a level far from 0: the constant matters
    rejects = [fracdiff.adf(walk(1000, s) + 50) < fracdiff.critical(1000) for s in range(40)]
    assert sum(rejects) <= 6  # about 5% of random walks pass at the 5% value
    assert fracdiff.critical(1000) == pytest.approx(-2.86154 - 2.8903 / 1000 - 4.234 / 1000 ** 2)


def test_min_d_is_the_smallest_on_the_grid_that_passes():
    x = walk(4000, 3) + 10
    out = fracdiff.min_d(x, thres=1e-4, step=0.05)
    rows = {round(r["d"], 2): r for r in out["table"]}
    d = out["d"]
    assert 0 < d <= 1 and rows[round(d, 2)]["adf"] < rows[round(d, 2)]["critical"]
    assert all(r["adf"] >= r["critical"] for r in out["table"] if r["d"] < d - 1e-9)  # nothing smaller passes
    corr = [r["corr"] for r in out["table"]]
    assert corr[0] == pytest.approx(1.0) and corr[-1] < corr[0]  # memory fades as d grows
    stationary = np.random.default_rng(4).normal(size=3000) + 5
    assert fracdiff.min_d(stationary)["d"] == 0


# --- as a feature ------------------------------------------------------------------------------------------------------

def test_ffd_feature_is_causal_and_widens_the_default_embargo():
    bars = synthetic_bars(3000, seed=5)
    X = features(bars, ffd_d=0.4)
    assert X.shape[1] == len(NAMES) + 1 and features(bars).shape[1] == len(NAMES)
    np.testing.assert_allclose(X[:, -1], fracdiff.ffd(np.log(bars.close), 0.4), equal_nan=True)
    cfg = config.resolve({"ffd_d": 0.4})
    assert cfg["embargo"] == max(100, len(fracdiff.weights(0.4)) - 1) > 100  # its window reaches that far back
    assert config.resolve({"ffd_d": 0.4, "embargo": 20})["embargo"] == 20 and config.resolve({})["embargo"] == 100
    ds = dataset.build(bars, **config.resolve({"max_bars": 10, "ffd_d": 0.4}))
    assert ds.names[-1] == "ffd" and np.isfinite(ds.X).all()
    with pytest.raises(ValueError):
        config.resolve({"ffd_d": -0.1})


@needs_ml
def test_training_with_the_ffd_feature():
    from pradolab.ml import train
    bars = synthetic_bars(3000, signal=1.5, seed=6)
    cfg = config.resolve({**FAST, "ffd_d": 0.5})
    ds, sp = dataset.prepare(bars, cfg)
    out = train.cross_validate(ds, sp, cfg, explain=True)
    assert "ffd" in out["importance"]["features"] and out["cv"]["model"]["auc"] > 0.6


def test_adf_uses_the_longest_finite_run_instead_of_joining_across_gaps():
    x = walk(3000, 7) + 10
    gapped = x.copy()
    gapped[1000:1050] = np.nan  # an outage: the FFD series is NaN there and for a window after it
    f = fracdiff.ffd(gapped, 0.3)
    run = fracdiff.longest_run(f)
    assert run.stop - run.start == np.isfinite(f[1050:]).sum() and np.isfinite(f[run]).all()
    assert fracdiff.adf(f) == fracdiff.adf(f[run])  # no fake jump where the two pieces would meet
    out = fracdiff.min_d(gapped, step=0.1)
    assert all(r["n"] == fracdiff.longest_run(fracdiff.ffd(gapped, r["d"])).stop
               - fracdiff.longest_run(fracdiff.ffd(gapped, r["d"])).start for r in out["table"])
