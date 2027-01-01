"""research/coin_factors.py: the factors' books, the alpha beside them, and IPCA on data whose factors are known."""
from types import SimpleNamespace

import numpy as np

from research import coin_factors as C


def test_the_books_hold_the_right_thirds_and_know_nothing_of_tomorrow():
    rng, T, N = np.random.default_rng(0), 120, 20
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (T, N)), axis=0))
    dollars = np.exp(rng.normal(0, 0.1, (T, N)) + np.linspace(0, 5, N))  # the last coins trade most
    p = SimpleNamespace(day=np.arange(T), close=close, universe=np.ones((T, N), bool))
    w = C.books(p, dollars)
    t = 105
    assert np.isclose(w["market"][t].sum(), 1) and w["market"][t].argmax() == N - 1
    assert (w["size"][t][:6] > 0).all() and (w["size"][t][-6:] < 0).all() and abs(w["size"][t].sum()) < 1e-12 and np.isnan(w["size"][t + 1]).all()
    won = close[t] / close[t - 21]
    assert set(np.flatnonzero(w["momentum"][t] > 0)) == set(np.argsort(won)[-6:])
    p.close, later = close.copy(), dollars.copy()
    p.close[t + 1:], later[t + 1:] = 1, 1
    again = C.books(p, later)
    assert all(np.array_equal(again[n][:t + 1], w[n][:t + 1], equal_nan=True) for n in C.NAMES)


def test_a_factor_outlives_a_loser_that_triples():
    T, close = 40, np.ones((40, 2))
    close[20:, 1] = 3.5  # the short side
    p = SimpleNamespace(day=np.arange(T), close=close, fill=close, universe=np.ones((T, 2), bool), hole=np.zeros(T, bool), funding=np.zeros((T, 2)))
    w = C.lab.every(np.tile([1.0, -1.0], (T, 1)), C.WEEK)
    r = C.earned(p, w, 0, C.lab.hold_returns(p))
    assert np.isclose(r["before_costs"][19], -2.5) and len(r["net"]) == T - 1 and r["net"][0] < 0 == r["before_costs"][0]


def test_alpha_is_what_the_factors_leave_over():
    rng = np.random.default_rng(1)
    F = rng.normal(0.001, 0.02, (4000, 3))
    Y = np.column_stack([F @ [1, 0.5, 0], F @ [0, 0, 1] + 0.002]) + rng.normal(0, 0.01, (4000, 2))
    r = C.regress(Y, F)
    assert abs(r["t"][0]) < 3 < r["t"][1] and np.allclose(r["beta"][:, 0], [1, 0.5, 0], atol=0.03) and np.isclose(r["alpha"][1], 0.73, atol=0.15)
    # the error is that of least squares where the days do not depend on each other
    X = np.column_stack([np.ones(4000), F])
    e = Y[:, 1] - X @ np.linalg.lstsq(X, Y[:, 1], rcond=None)[0]
    plain = e.std() * np.sqrt(np.linalg.inv(X.T @ X)[0, 0])
    assert np.isclose(r["alpha"][1] / C.lab.YEAR / r["t"][1], plain, rtol=0.1)


def test_ipca_finds_the_planted_factors():
    rng, L, k = np.random.default_rng(2), 6, 2
    G = np.linalg.qr(rng.normal(size=(L, k)))[0]
    A = rng.normal(size=L) * 0.004
    A -= G @ (G.T @ A)
    Z = [rng.uniform(-0.5, 0.5, (50, L)) for _ in range(300)]
    f = rng.normal([0.02, -0.01], 0.05, (300, k))
    for alpha in (False, True):
        r = [z @ (G @ v + alpha * A) + rng.normal(0, 0.02, 50) for z, v in zip(Z, f)]
        got, mean = C.ipca(Z, r, k, alpha)
        true = G @ f.mean(axis=0) + alpha * A
        assert np.abs(got[:, :k] @ got[:, :k].T - G @ G.T).max() < 0.05
        assert np.allclose(got @ mean, true, atol=0.002)
