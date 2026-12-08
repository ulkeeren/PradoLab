import math

import numpy as np
import pytest

from pradolab.activity import acd, hawkes

MU, ALPHA, BETA = 0.5, 0.8, 1.2  # branching 2/3, long-run rate 1.5 / s


@pytest.fixture(scope="module")
def burst():
    return hawkes.simulate(MU, ALPHA, BETA, 13_500.0, np.random.default_rng(1))  # ~20k events


# --- the vectorised recursion -----------------------------------------------------------------------------------------

def naive_A(s, w=None):
    w = np.ones(len(s)) if w is None else w
    return np.array([sum(w[j] * math.exp(-(s[i] - s[j])) for j in range(i)) for i in range(len(s))])


def test_decay_sums_match_the_double_loop_across_chunk_rebases():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 50, 300))
    for beta in (0.05, 1.2, 40.0):  # 40 / s over 50 s: exponents far past exp overflow without the log-sum-exp
        want = naive_A(beta * t)
        for chunk in (7, 64, hawkes.CHUNK):
            np.testing.assert_allclose(hawkes.decay_sums(beta * t, chunk=chunk), want, rtol=1e-9, atol=1e-300)
    w = rng.exponential(1.0, 300)
    np.testing.assert_allclose(hawkes.decay_sums(t, np.log(w), chunk=13), naive_A(t, w), rtol=1e-9)


def test_intensity_and_likelihood_match_the_definition():
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(0, 20, 80))
    grid = np.r_[t[:5], np.linspace(-1, 21, 50)]
    want = [MU + ALPHA * sum(math.exp(-BETA * (g - ti)) for ti in t if ti < g) for g in grid]
    np.testing.assert_allclose(hawkes.intensity(t, MU, ALPHA, BETA, grid), want, rtol=1e-9)
    lam = [MU + ALPHA * sum(math.exp(-BETA * (t[i] - t[j])) for j in range(i)) for i in range(len(t))]
    comp = MU * 21 + ALPHA / BETA * sum(1 - math.exp(-BETA * (21 - ti)) for ti in t)
    assert hawkes.log_likelihood(t, MU, ALPHA, BETA, 0.0, 21.0) == pytest.approx(np.log(lam).sum() - comp, rel=1e-10)
    res = hawkes.compensator_residuals(t, MU, ALPHA, BETA, 0.0)
    comp_t = MU * t[-1] + ALPHA / BETA * sum(1 - math.exp(-BETA * (t[-1] - ti)) for ti in t)
    assert res.sum() == pytest.approx(comp_t, rel=1e-10)  # increments add up to Lambda(t_n)


# --- Hawkes fit --------------------------------------------------------------------------------------------------------

def test_fit_recovers_a_known_hawkes(burst):
    f = hawkes.fit(burst, 0.0, 13_500.0)
    assert 18_000 < f["n_events"] < 22_000
    assert abs(f["branching"] - ALPHA / BETA) < 0.05
    assert abs(f["beta"] / BETA - 1) < 0.2
    assert f["half_life_s"] == pytest.approx(math.log(2) / f["beta"])
    assert f["loglik"] == pytest.approx(hawkes.log_likelihood(burst, f["mu"], f["alpha"], f["beta"], 0.0, 13_500.0))


def test_poisson_has_no_branching():
    t = np.cumsum(np.random.default_rng(3).exponential(1 / 1.5, 20_000))
    f = hawkes.fit(t, 0.0, t[-1])
    assert f["branching"] < 0.05
    assert f["mu"] == pytest.approx(1.5, rel=0.05)


def test_time_rescaling_tells_the_right_model_from_poisson(burst):
    ks_true = hawkes.ks_exp1(hawkes.compensator_residuals(burst, MU, ALPHA, BETA, 0.0))
    ks_pois = hawkes.ks_exp1(hawkes.compensator_residuals(burst, len(burst) / 13_500.0, 0.0, BETA, 0.0))
    assert ks_true < 0.015 and ks_pois > 0.05
    assert hawkes.ks_exp1(np.random.default_rng(4).exponential(1.0, 20_000)) < 0.015


def test_jitter_keeps_order_and_stays_inside_the_millisecond():
    rng = np.random.default_rng(5)
    ms = 1_765_000_000_000 + np.sort(rng.integers(0, 2_000, 5_000))  # many ties
    s = hawkes.jitter_ms(ms, rng)
    assert np.all(np.diff(s) >= 0) and len(np.unique(s)) > 4_900
    off = s * 1000 - ms  # ms is sorted, and jitter never crosses a millisecond, so the pairing is kept
    assert off.min() >= -1e-3 and off.max() < 1 + 1e-3


# --- ACD ---------------------------------------------------------------------------------------------------------------

def test_acd_psi_matches_the_recursion():
    x = np.random.default_rng(6).exponential(2.0, 500)
    psi = acd._psi(x, 0.3, 0.1, 0.85, 2.0)
    want = [2.0]
    for i in range(1, 500):
        want.append(0.3 + 0.1 * x[i - 1] + 0.85 * want[-1])
    np.testing.assert_allclose(psi, want, rtol=1e-9)


def test_acd_recovers_known_parameters():
    x = acd.simulate(0.05, 0.1, 0.85, 50_000, np.random.default_rng(7))
    f = acd.fit(np.r_[x, 0.0])  # the zero gap is dropped
    assert f["n"] == 50_000
    assert abs(f["a"] - 0.1) < 0.05 and abs(f["b"] - 0.85) < 0.05
    assert f["persistence"] == pytest.approx(f["a"] + f["b"])
    assert f["omega"] / (1 - f["persistence"]) == pytest.approx(x.mean(), rel=0.1)
    g = acd.fit(x * 3.0, scale=np.full(len(x), 3.0))  # dividing by the clock profile undoes it
    assert g["a"] == pytest.approx(f["a"], abs=1e-6) and g["b"] == pytest.approx(f["b"], abs=1e-6)
