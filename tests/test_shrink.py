"""backtest.shrink against the authors' own numbers and a world whose covariance is known; research.covariances by hand."""
import numpy as np
from sklearn.covariance import ledoit_wolf

from pradolab.backtest.shrink import qis
from research.covariances import follow, rules

X = np.array([[1, 2, 0], [0, 1, 1], [2, 0, 1], [-1, -1, 0], [0, -2, -1], [1, 0, -2]], float)


def test_the_authors_numbers():  # github.com/pald22/covShrinkage, QIS.py, run on X
    np.testing.assert_allclose(qis(X), [[1.46051, 0.02378, 0.176984], [0.02378, 1.653107, 0.12035], [0.176984, 0.12035, 1.35305]], atol=1e-6)
    np.testing.assert_allclose(qis(X[:3]), [[0.503346, 0.093955, 0.251288], [0.093955, 0.754634, 0.429006], [0.251288, 0.429006, 1.075354]], atol=1e-6)


def test_the_portfolio_is_calmer_when_the_truth_is_known():
    rng, risk = np.random.default_rng(1), {"sample": [], "linear": [], "qis": []}
    p = 80
    q = np.linalg.qr(rng.normal(size=(p, p)))[0]
    truth = (q * np.repeat([1.0, 3.0, 10.0], [16, 32, 32])) @ q.T
    root = np.linalg.cholesky(truth)
    for n in (120, 40):  # more days than instruments, and fewer
        for _ in range(5):
            x = rng.normal(size=(n, p)) @ root.T
            for name, s in (("sample", np.cov(x.T)), ("linear", ledoit_wolf(x)[0]), ("qis", qis(x))):
                w = np.linalg.pinv(s, hermitian=True).sum(axis=1)
                w /= w.sum()
                risk[name].append(w @ truth @ w)
            assert np.linalg.eigvalsh(qis(x))[0] > 0
            assert abs(np.trace(qis(x)) / np.trace(np.cov(x.T)) - 1) < 1e-9  # only spread anew, the sum stays
        assert max(np.mean(risk[k][-5:]) for k in ("qis", "linear")) < np.mean(risk["sample"][-5:])
    assert np.mean(risk["qis"][:5]) < np.mean(risk["linear"][:5])  # with 120 days; with 40 for 80 instruments it is no better than linear


def test_weights():
    x = np.random.default_rng(0).normal(size=(60, 5)) * [1, 1, 2, 2, 4]
    for name, w in rules(x).items():
        assert abs(w.sum() - 1) < 1e-6, name
        assert name.startswith("long-short") or w.min() >= 0, name
    assert rules(x)["long qis"][0] > rules(x)["long qis"][4]


def test_a_portfolio_by_hand():
    r = np.array([[np.nan, np.nan], [0.5, 0.5], [0.5, 0.5], [0.1, 0.0], [0.0, 0.2]])
    funding = np.array([[9, 9], [9, 9], [0.01, 0.0], [0.0, 0.02], [9, 9]], float)
    x = follow(r, funding, {1: np.array([0.5, 0.5])}, np.array([0.001, 0.001]))  # decided at row 1, traded at row 2: earns from row 3
    b = 0.5 / 1.05  # the second one's share after the first gained 10%
    np.testing.assert_allclose(x["before"], [0.05 - 0.005, 0.2 * b - 0.02 * b])
    np.testing.assert_allclose(x["net"], x["before"])  # the entry was paid at row 2, before the first day that counts
    assert abs(x["traded"] - 1 / 2) < 1e-12
    y = follow(r, funding, {1: np.array([1.0, 0.0]), 2: np.array([0.0, 1.0])}, np.array([0.001, 0.001]))
    np.testing.assert_allclose(y["net"] - y["before"], [-0.002, 0])  # out of one and into the other
