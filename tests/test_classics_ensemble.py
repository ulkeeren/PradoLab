"""The strategy of strategies (pradolab/xs/classics/ensemble.py): what a decision may know, netting, rules (TG-66)."""
import copy

import numpy as np
import pytest

from pradolab.xs import lab
from pradolab.xs.alloc import rebalance_rows
from pradolab.xs.classics import ensemble as e
from test_classics import context, cut, market


@pytest.fixture(scope="module")
def full():
    p, x = market()
    ctx = context(p, x)
    e.components(p, ctx)
    return p, x, ctx


def fresh(p, x, **changes):
    q = copy.deepcopy(p)
    for name, (rows, value) in changes.items():
        getattr(q, name)[rows] = value
    return q, context(q, x)


def test_held_drifts_drops_and_survives_a_hole():
    nan = np.nan
    target = np.array([[0.5, -0.5], [nan, nan], [nan, nan], [nan, nan], [0.2, 0.2]])
    r = np.array([[0, 0], [0.1, 0.0], [0, 0], [0, 0], [0, 0]])
    uni = np.array([[1, 1], [1, 1], [0, 0], [1, 0], [1, 1]], dtype=bool)
    h = e.held(target, r, uni, np.array([0, 0, 1, 0, 0], dtype=bool))
    moved = np.array([0.55, -0.5]) / 1.05  # equity grew by 5%
    assert np.allclose(h, [[0.5, -0.5], moved, moved, [moved[0], 0], [0.2, 0.2]])


def test_a_held_book_that_loses_everything_waits_for_the_next_target():
    target = np.array([[-1.0], [np.nan], [np.nan], [-0.5]])
    assert np.allclose(e.held(target, np.array([[0], [1.5], [-0.5], [0]]), np.ones((4, 1), bool), np.zeros(4, bool)),
                       [[-1], [0], [0], [-0.5]])


def test_a_decision_knows_net_returns_up_to_the_fill_before_it(full):
    p, x, ctx = full
    w = e.COMPONENTS["tsmom"](p, ctx)
    known, net = e.known_returns(p, ctx, w), lab.evaluate(p, w)["net"]
    first = int(np.argmax(np.abs(w).sum(axis=1) > 0))
    assert np.isnan(known[:first + 2]).all() and np.allclose(known[first + 2:], net[first:-1])
    t = 400
    tilt = 1 + np.arange(12) / 100
    late, seen = fresh(p, x, fill=(t, p.fill[t] * tilt)), fresh(p, x, fill=(t - 1, p.fill[t - 1] * tilt))
    assert np.array_equal(e.known_returns(*late, w)[:t + 1], known[:t + 1], equal_nan=True)  # fill[t] is in the future
    assert e.known_returns(*seen, w)[t] != known[t]  # fill[t - 1] is not
    dear = e.known_returns(p, {**ctx, "cost": {"fee_bps": 50.0, "slippage_bps": 0.0}}, w)
    assert np.nansum(dear) < np.nansum(known)


def test_the_split_on_a_rebalance_day_ignores_that_days_fill_and_funding(full):
    p, x, ctx = full
    t = [i for i in rebalance_rows(p) if i > 400][2]
    w = e.combine(p, ctx, e.hedge)
    q, late = fresh(p, x, fill=(slice(t, None), 1.0), funding=(slice(t, None), 0.5))
    assert np.allclose(e.combine(q, late, e.hedge)[:t + 1], w[:t + 1], rtol=1e-9, equal_nan=True)
    q, seen = fresh(p, x, funding=(t - 2, 0.01 * np.arange(12)))
    assert not np.allclose(e.combine(q, seen, e.hedge)[t], w[t])


def test_a_broke_account_starts_again():
    p, _ = cut(*market(), 60)
    p.fill[:], p.hole[:], p.universe[:], p.funding[:] = 100.0, False, True, 0.0
    p.fill[30:, 1] = 250.0
    w = np.zeros(p.close.shape)
    w[:, 1] = -1.0  # the short loses 150% on the holding day of row 29
    w[35:, 1], w[35:, 2] = 0.0, 1.0
    p.fill[41:, 2] = 110.0
    known = e.known_returns(p, {"R": lab.hold_returns(p), "cost": {"fee_bps": 0.0, "slippage_bps": 0.0}}, w)
    assert known[31] == -1 and known[42] == pytest.approx(0.1) and np.count_nonzero(np.nan_to_num(known)) == 2


def test_opposite_books_cancel_before_costs(monkeypatch):
    p, x = market()
    btc = np.zeros(p.close.shape)
    btc[:, 0] = np.where(np.arange(len(btc)) % 2, 1.0, 0.5)
    monkeypatch.setattr(e, "COMPONENTS", {"long": lambda p, ctx: btc, "short": lambda p, ctx: -btc})
    ctx = context(p, x)
    w = e.combine(p, ctx, e.equal)
    month = [i for i in rebalance_rows(p) if i > e.LOOKBACK][0]
    assert np.allclose(np.nan_to_num(w[month]), 0) and np.allclose(e.shares(p, ctx, e.equal)[month], 0.5)
    res = lab.evaluate(p, w, start=month)
    assert res["turnover"][0] == pytest.approx(0) and lab.evaluate(p, btc, start=month)["turnover"].mean() > 0.4


def test_shares_wait_for_a_full_record_and_drift_with_what_each_strategy_earns(full):
    p, _, ctx = full
    s, (_, made, known) = e.shares(p, ctx, e.equal), e.components(p, ctx)
    months = rebalance_rows(p)
    t = [i for i in months if i > 400][0]
    ready = np.isfinite(known[t + 1 - e.LOOKBACK:t + 1]).all(axis=0)
    assert (s[:e.LOOKBACK] == 0).all() and np.allclose(s[t], ready / ready.sum())
    assert np.allclose(s[t + 1], s[t] * (1 + made[t + 1]) / (1 + s[t] @ made[t + 1]))
    young = [i for i in months if e.LOOKBACK < i and not np.isfinite(known[i + 1 - e.LOOKBACK]).all()]
    assert young and all((s[i][~np.isfinite(known[i + 1 - e.LOOKBACK])] == 0).all() for i in young)


# --- the rules on returns whose answer is known

def returns(n=180, seed=1):
    rng = np.random.default_rng(seed)
    trend = rng.normal(0, 1, (n, 1))
    x = np.hstack([trend + rng.normal(0, 0.3, (n, 3)), rng.normal(0, 1, (n, 2))])
    return x * [0.01, 0.02, 0.01, 0.01, 0.03] + 1e-3


def test_the_shares_of_every_rule_are_positive_and_add_up():
    for name, _, fn in e.GRID:
        a = fn.keywords["rule"](returns())
        assert len(a) == 5 and a.min() >= 0 and (a.sum() <= 1 + 1e-9 or name == "mix_vol_target"), name
        assert name in ("mix_vol_target", "mix_equity_curve", "mix_half_kelly") or a.sum() == pytest.approx(1), name


def test_inverse_vol_and_equal_risk():
    x = returns()
    assert np.ptp(e.inverse_vol(x) * x.std(axis=0)) < 1e-12
    a, cov = e.equal_risk(x), np.cov(x, rowvar=False)
    assert np.allclose(a * (cov @ a) / (a @ cov @ a), 0.2)
    assert (a * x.std(axis=0))[:3].max() < (a * x.std(axis=0))[3:].min()  # the three alike share one bet's risk


def test_min_corr_has_the_highest_diversification_ratio():
    x = returns()
    sd, cov = x.std(axis=0), np.cov(x, rowvar=False, ddof=0)
    ratio = lambda a: a @ sd / np.sqrt(a @ cov @ a)  # noqa: E731
    others = np.random.default_rng(2).dirichlet(np.ones(5), 5000)
    assert ratio(e.min_corr(x)) >= max(map(ratio, others)) and ratio(e.min_corr(x)) > ratio(e.inverse_vol(x))


def test_hedge_by_hand():
    a = np.tile([0.01, -0.01], 90)
    x = np.column_stack([a, a + 0.002])  # same sd, 0.01; the second makes 0.2 sd a day more, so 0.2 / 6 less loss
    eta = np.sqrt(8 * np.log(2) / 180)
    assert np.divide(*e.hedge(x)[::-1]) == pytest.approx(np.exp(eta * 180 * 0.2 / 6))


def test_best_vol_target_and_equity_curve():
    x = returns()
    x[:, 3] += 0.01
    assert e.best(x).tolist() == [0, 0, 0, 1, 0]
    assert np.sqrt(365 * np.mean((x @ e.vol_target(x)) ** 2)) == pytest.approx(0.12)
    x[:, 3] = np.r_[np.full(100, 0.01), np.full(80, -0.01)] + 1e-3 * x[:, 0]  # ends at 20 steps up, average above 40
    a = e.equity_curve(x)
    assert a[3] == 0 and a.sum() < 1
    x[:, 3] *= -1
    assert e.equity_curve(x)[3] > 0


def test_half_kelly():
    x = np.random.default_rng(3).normal(0, 0.05, (180, 3))
    x += [0.0005, 0.0008, -0.01] - x.mean(axis=0)
    a = e.half_kelly(x)
    inside = np.linalg.solve(np.cov(x[:, :2], rowvar=False), x[:, :2].mean(axis=0)) / 2
    assert a[2] == 0 and np.allclose(a[:2], inside) and 0 < a.sum() < 1
    assert e.half_kelly(x + [0.05, 0.05, 0]).sum() == pytest.approx(1)  # too good: no borrowing
    assert (e.half_kelly(x - 0.01) == 0).all()  # no edge, no bet
