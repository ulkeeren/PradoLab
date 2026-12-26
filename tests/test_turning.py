"""Every method of pradolab/xs/turning: answers in range, and never from the future (TG-76)."""
from types import SimpleNamespace

import numpy as np
import pytest

from pradolab.xs import turning, turns

DAY = 86_400_000


def world(t=2600, seed=1):
    """A stock market, a bond, two currencies (weekdays) and a coin (every day), with phases that last about a year."""
    rng = np.random.default_rng(seed)
    sign = np.where((np.arange(t)[:, None] + 130 * np.arange(5)) // 340 % 2 == 0, 1.0, -1.0)
    r = 0.0009 * sign + rng.standard_t(5, (t, 5)) * np.array([0.007, 0.003, 0.004, 0.005, 0.025]) * np.where(sign < 0, 1.4, 1.0)
    r[np.arange(t) % 7 >= 5, :4] = np.nan
    r[0] = np.nan
    price = np.cumprod(1 + np.nan_to_num(r), axis=0)
    walk = np.cumsum(rng.normal(0, 0.05, (t, 2)), axis=0)
    curve = np.column_stack([4 + walk[:, 0], walk[:, 1], np.full(t, -1.0), np.zeros(t), np.full(t, 1.5), np.ones(t)])
    curve[np.arange(t) % 7 >= 5] = np.nan
    return SimpleNamespace(name=np.array(["US stocks", "5-year bond", "EUR", "JPY", "BTCUSDT"]),
                           kind=np.array(["stocks", "bonds", "currencies", "currencies", "coins"]),
                           day=np.arange(t) * DAY + 12_000 * DAY, r=r, price=price, curve=curve)


def upto(m, k):
    return SimpleNamespace(name=m.name, kind=m.kind, day=m.day[:k], r=m.r[:k], price=m.price[:k], curve=m.curve[:k])


@pytest.mark.parametrize("name", turning.methods())
def test_a_method_answers_in_range_and_never_from_the_future(name):
    method = turning.methods()[name]
    m = world()
    full = turns.exposures(m, method)
    assert any(np.isfinite(x).any() for x in full) and method.source
    for x in full:
        seen = x[np.isfinite(x)]
        assert np.all(seen <= 1) and np.all(seen >= (0 if method.sizes else -1))
    for k in (1701, 2203):  # not on a refit date by chance: two cuts
        for a, b in zip(turns.exposures(upto(m, k), method), full):
            assert np.allclose(a, b[:len(a)], equal_nan=True, atol=1e-9)
