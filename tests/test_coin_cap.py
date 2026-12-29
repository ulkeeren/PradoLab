"""research/coin_cap.py: the limited books are the lab's own until a coin passes its limit."""
from types import SimpleNamespace

import numpy as np
import pytest

from pradolab.xs import lab
from research import coin_cap as C


def market(days=60, coins=6, seed=0):
    r = np.random.default_rng(seed)
    p = SimpleNamespace(day=np.arange(days) * 86_400_000, universe=np.ones((days, coins), bool), hole=np.zeros(days, bool),
                        funding=r.normal(0, 1e-4, (days, coins)))
    p.hole[20], p.universe[40:, 5] = True, False
    return p, r.normal(0, 0.05, (days, coins)), lab.every(np.sign(r.normal(size=(days, coins))) / coins, 7)


def test_without_a_limit_nothing_changes():
    p, R, w = market()
    b = C.limited(p, w, R, 0)
    a, c = (lab.evaluate(p, x, R=R, **C.COST) for x in (w, b))
    assert np.allclose(a["net"], c["net"], atol=1e-12) and np.allclose(a["fees"], c["fees"], atol=1e-12)


def test_a_share_is_cut_back_and_only_on_the_side_asked_for():
    p, R, w = market()
    R[10:15, 0], R[10:15, 1] = 0.5, 0.5
    w[7] = [0.15, -0.15, 0, 0, 0, 0]
    both, short = C.limited(p, w, R, 0, long=0.2, short=0.2), C.limited(p, w, R, 0, short=0.2)
    assert np.abs(both).max() <= 0.2 and both[12, 0] == 0.2 and both[12, 1] == -0.2
    assert short.min() >= -0.2 and short[13, 0] > 0.2


def test_a_coin_that_cost_too_much_stays_out_until_the_rule_turns():
    p, R, w = market(days=40)
    p.hole[:], p.funding[:], R[:] = False, 0, 0
    w = np.full((40, 6), np.nan)
    w[0] = w[10] = w[20] = [-0.3, 0.3, 0, 0, 0, 0]
    w[30] = [0.3, 0.3, 0, 0, 0, 0]
    R[3, 0] = 0.2  # costs 6% of the equity
    b = C.limited(p, w, R, 0, loss=0.05)
    assert b[3, 0] < 0 and (b[4:30, 0] == 0).all() and b[30, 0] == pytest.approx(0.3)
    assert (b[:30, 1] > 0).all()


def test_the_verdict_needs_both_halves():
    r = np.random.default_rng(1)
    day = np.arange(np.datetime64("2022-01-01"), np.datetime64("2026-01-01")).astype("datetime64[ms]").astype(np.int64)
    base = r.normal(0, 0.01, (4, len(day), 1))
    nets = np.repeat(base, 1 + len(C.RULES), axis=2)
    nets[:, :, 1] += 0.001
    nets[:, day < np.datetime64("2024-01-01", "ms").astype(np.int64), 2] -= 0.001
    nets[:, day >= np.datetime64("2024-01-01", "ms").astype(np.int64), 2] += 0.003
    rows = C.judge(nets, day)
    assert rows[0]["passes"] and rows[0]["p"] < 0.01 and not rows[1]["passes"] and not rows[2]["passes"]
