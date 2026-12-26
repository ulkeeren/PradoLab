import math

import numpy as np

from pradolab.xs import carry


def flat(level, slope, n):
    """n equal days of a curve that rises from `level` (percent) by `slope` in all, one hump of decay 2 years."""
    return np.tile([level + slope, -slope, 0.0, 0.0, 2.0, 1.0], (n, 1))


def test_a_curve_that_stays_pays_exactly_its_carry_and_the_books_are_balanced():
    curve, ends = flat(2.0, 3.0, 200), np.arange(9, 200, 10)
    bill = np.full(len(ends), 0.001)
    x = carry.book(curve, bill, ends)
    y, z = carry.YEARS, lambda n: carry.mk.zero(curve[:1], n)[0]
    c = np.array([math.exp(n * z(n) - (n - 1 / 12) * z(n - 1 / 12)) - 1.001 for n in y]) / y
    assert np.allclose(x, carry.ranks(6) @ np.sort(c)) and x[0] > 0
    assert math.isclose(carry.ranks(5)[3:].sum(), 1) and math.isclose(carry.ranks(5).sum(), 0, abs_tol=1e-12)
    dear = carry.book(curve, bill, ends, cost_bp=10)
    assert dear[0] < x[0] and np.allclose(dear[1:], x[1:])  # set once, never traded again


def test_the_signal_knows_nothing_of_the_days_after_it():
    rng = np.random.default_rng(0)
    curve = flat(3.0, 1.0, 300) + np.column_stack([np.cumsum(rng.normal(0, 0.05, (300, 4)), axis=0), np.zeros((300, 2))])
    ends, bill = np.arange(9, 300, 10), np.full(30, 0.002)
    changed = curve.copy()
    changed[ends[20] + 1:, :4] += 1.0
    for smooth, lag in ((1, 0), (12, 0), (1, 5)):
        a, b = (carry.book(v, bill, ends, smooth, lag) for v in (curve, changed))
        assert np.allclose(a[:20], b[:20]) and not np.allclose(a[20:], b[20:])
