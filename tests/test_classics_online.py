"""Online portfolio selection (pradolab/xs/classics/online.py) against small cases worked out by hand (TG-66)."""
import numpy as np
import pytest

from pradolab.xs.classics import online as o
from test_classics import context, market

RULES = (o.eg, o.ftl, o.ons, o.anticor, o.pamr, o.olmar)
GRID2 = np.column_stack([np.linspace(0, 1, 100_001), 1 - np.linspace(0, 1, 100_001)])  # every mix of two coins


def relatives(t, n, seed=0):
    return np.exp(np.random.default_rng(seed).normal(0, 0.05, (t, n)))


@pytest.mark.parametrize("rule", RULES)
def test_every_portfolio_is_long_only_and_starts_from_equal_weights(rule):
    x = relatives(90, 5)
    b = rule(x, 20)
    assert b.shape == (70, 5) and np.allclose(b[0], 0.2)
    assert b.min() >= -1e-12 and np.allclose(b.sum(axis=1), 1)
    assert np.allclose(rule(x[:60], 20), b[:40])  # row t does not know the days after it


def test_eg_by_hand():
    b = o.eg(np.array([[1, 1], [1.1, 0.9]]), 0)[1]  # growth of 1/N: 1.0
    up, down = np.exp(0.05 * 1.1), np.exp(0.05 * 0.9)
    assert np.allclose(b, [up / (up + down), down / (up + down)])


def test_ftl_is_the_mix_that_grew_most_so_far():
    x = np.array([[1, 1], [2, 0.5], [0.5, 2.0], [1.3, 1.0]])
    b = o.ftl(x, 0)
    for t in (1, 2, 3):
        growth = np.log(GRID2 @ x[1:t + 1].T).sum(axis=1)
        assert np.allclose(b[t], GRID2[growth.argmax()], atol=2e-5)
    assert np.allclose(b[1], [1, 0]) and np.allclose(b[2], [0.5, 0.5])  # doubling and halving: half of each


@pytest.mark.parametrize("delta,winner", [(1, True), (1 / 8, False)])  # the theorem's, the experiments'
def test_ons_is_the_projection_in_the_norm_of_the_curvature(delta, winner):
    x = np.array([[1, 1], [1.5, 0.8], [1.4, 0.9]])
    b, a, g = np.array([0.5, 0.5]), np.eye(2), np.zeros(2)
    for r, got in zip(x[1:], o.ons(x, 0, delta=delta)[1:]):
        d = r / (b @ r)
        a, g = a + np.outer(d, d), g + d
        z = GRID2 - 2 * delta * np.linalg.inv(a) @ g
        b = GRID2[np.einsum("ij,jk,ik->i", z, a, z).argmin()]
        assert np.allclose(got, b, atol=2e-5)
    assert (b[0] > 0.5) == winner


def test_anticor_moves_money_by_hand():
    # window one: coin 0 goes up, coin 1 down; window two: both up, coin 0 more. cor(i, j) of i then with j now is 1 for
    # i = 0 and -1 for i = 1. Coin 0 claims 1 on itself and 1 + |cor(1, 1)| = 2 on coin 1: two thirds of it move
    one, two = np.array([[0, 1], [1, 0.0]]), np.array([[2, 0], [3, 1.0]])
    assert np.allclose(o._transfer(np.array([0.6, 0.4]), one, two), [0.2, 0.8])


def test_anticor_is_left_alone_until_two_windows_are_full():
    x = relatives(3, 4)  # the shortest pair of windows needs 4 days: until then every account just holds
    held = np.cumprod(x[1:], axis=0)
    assert np.allclose(o.anticor(x, 0)[1:], held / held.sum(axis=1, keepdims=True))


def test_pamr_moves_just_far_enough_and_the_default_goes_all_in():
    x = np.array([[1, 1], [1.1, 0.9]])
    b = o.pamr(x, 0, eps=0.99)[1]
    assert b @ x[1] == pytest.approx(0.99) and np.allclose(b, [0.45, 0.55])
    assert np.allclose(o.pamr(x, 0, eps=1.01)[1], [0.5, 0.5])  # growth 1.0 is not above it: passive
    assert np.allclose(o.pamr(x, 0)[1], [0, 1])  # the day's loser gets everything


def test_olmar_expects_the_average_price():
    price = np.array([[10, 10], [10, 10], [11, 9.0]])
    x = np.vstack([np.ones(2), price[1:] / price[:-1]])
    hope = price.mean(axis=0) / price[-1]
    b = o.olmar(x, 1, eps=1.03, w=3)[1]
    assert b @ hope == pytest.approx(1.03) and b[1] > b[0]
    assert np.allclose(o.olmar(x, 1, w=3)[1], [0, 1])


def test_the_list_is_the_most_traded_of_january_and_a_coin_that_leaves_is_sold():
    p, x = market()
    x["volume"][:] = np.arange(1, 13) * 1e6
    x["volume"][200:] = np.arange(12, 0, -1) * 1e6  # 1971 starts on row 365: another ranking
    ctx = context(p, x)
    (_, first), (rows, second) = o.lists(p, ctx)
    assert set(first) == set(range(12)) - {0, 3} and set(second) == set(range(10))
    assert p.day[rows[0]] == 365 * 86_400_000
    w = o._trade(p, ctx, o.eg, eta=0.05)
    assert (w[rows][:, [10, 11]] == 0).all() and np.allclose(w[rows].sum(axis=1), 1) and np.isnan(w[500]).all()
    assert (w[400:460, 6] == 0).all() and (w[470:499, 6] > 0).all()
    for rule in (o.pamr, o.olmar):  # all in on one coin a day: when that one has left, the rest get the money
        w = o._trade(p, ctx, rule)[rows]
        assert np.allclose(w.sum(axis=1), 1) and np.median(w.max(axis=1)) > 0.9
