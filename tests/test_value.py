import struct
from dataclasses import replace

import numpy as np
import pytest

from pradolab.xs import markets as mk
from pradolab.xs import portfolio as pf
from pradolab.xs import value

DAY = 86_400_000
FX = ("EUR", "JPY", "GBP", "CHF", "AUD", "CAD")
LAGS = {"real": 2, "cpi": 1, "ebp": 2, "epu": 1, "gpr": 1}


def world(years=14, seed=0):
    """Weekdays of stocks, two bonds, gold and six currencies, and made-up facts about them, all since 1970."""
    rng = np.random.default_rng(seed)
    day = np.arange(1, years * 365) * DAY
    day = day[(day // DAY + 2) % 7 < 5]
    name = np.array(["US stocks", "2-year bond", "10-year bond", "Gold", *FX])
    kind = np.array(["stocks", "bonds", "bonds", "gold"] + ["currencies"] * len(FX))
    r = rng.normal(0.0001, 0.006, (len(day), len(name)))
    r[0] = np.nan
    price = np.cumprod(1 + np.nan_to_num(r), axis=0)
    curve = np.column_stack([4 + np.cumsum(rng.normal(0, 0.05, len(day))), *np.zeros((3, len(day))), *np.ones((2, len(day)))])
    month = np.arange(-80, years * 12)
    walk = lambda n, size: 100 * np.exp(np.cumsum(rng.normal(0, size, n)))  # noqa: E731
    steps = np.arange(-400, years * 365, 30) * DAY
    facts = value.Facts({c: (steps, rng.normal(4, 2, len(steps))) for c in ("USD", *FX)}, {c: (month, walk(len(month), 0.02)) for c in FX},
                        (month, walk(len(month), 0.004)), *((month, rng.normal(0, 1, len(month))) for _ in range(3)),
                        (steps, walk(len(steps), 0.05)))
    return mk.Markets(name, kind, day, r, price, curve), facts


def weights(m, f):
    m = value.honest(m, f.rate)
    g = pf.grid(m)
    return (g, *value.books(m, g, f))


def test_nothing_unpublished_is_used():
    m, f = world()
    g, rows, before = weights(m, f)
    assert set(before) == {"fx_carry", "fx_value", "fx_cvm", "fx_ratechange", "fx_commodity", "bond_value", "ebp", "epu", "gpr", "gpr_gold", "all"}
    k = len(rows) - 6
    now, month = g.day[rows[k]], (g.day[rows[k]] - 1).astype("M8[ms]").astype("M8[M]").astype(int)
    rng = np.random.default_rng(9)

    def other(series, last):
        """The series with everything after `last` replaced."""
        at, v = series
        return at, np.where(at > last, np.abs(v) * rng.uniform(0.2, 5, len(v)) + 0.1, v)

    def scrambled(more):
        late = {n: ({c: other(s, month - lag + more) for c, s in f.real.items()} if n == "real" else other(getattr(f, n), month - lag + more))
                for n, lag in LAGS.items()}
        return replace(f, rate={c: other(s, now - DAY + more * 60 * DAY) for c, s in f.rate.items()},
                       commodity=other(f.commodity, now - 7 * DAY + more * 60 * DAY), **late)

    after = m.day > now
    r = np.where(after[:, None], m.r * 3 + 0.001, m.r)
    m2 = replace(m, r=r, price=np.cumprod(1 + np.nan_to_num(r), axis=0), curve=np.where(after[:, None], m.curve + 5, m.curve))
    for name, w in weights(m2, scrambled(0))[2].items():
        assert np.allclose(w[:k + 1], before[name][:k + 1], atol=1e-12), name
        assert not np.allclose(w[k + 1:], before[name][k + 1:]), name
    moved = weights(m, scrambled(-1 * 6))[2]  # the test can see: older facts do matter
    assert all(not np.allclose(moved[n][:k + 1], before[n][:k + 1]) for n in before)


def test_books_are_long_and_short_and_have_the_risk_asked_for():
    m, f = world()
    g, rows, w = weights(m, f)
    for n in ("fx_carry", "fx_value", "fx_cvm", "fx_ratechange", "fx_commodity"):
        assert np.abs(w[n]).any() and np.allclose(w[n].sum(axis=1), 0, atol=1e-12), n
    k, x = -1, np.nan_to_num(g.x)
    past = x[rows[k] - pf.FAST + 1:rows[k] + 1]
    for n in w:
        full = np.isclose(np.abs(w[n][k]).sum(), pf.MOST)
        assert full or (past @ w[n][k]).std() * np.sqrt(pf.YEAR) == pytest.approx(pf.TARGET), n
    assert set(np.flatnonzero(w["gpr_gold"][k])) == {0, 3}
    rate = [f.rate[c][1][np.searchsorted(f.rate[c][0], g.day[rows[k]] - DAY, "right") - 1] for c in FX]
    assert np.argmax(rate) == np.argmax(w["fx_carry"][k][4:]) and np.argmin(rate) == np.argmin(w["fx_carry"][k][4:])


def test_a_currency_earns_the_difference_in_interest():
    m, f = world(years=3)
    m = replace(m, r=np.where(np.isfinite(m.r), 0.0, np.nan), price=np.ones_like(m.price))
    flat = {c: (np.array([0]), np.array([5.0 if c == "AUD" else 2.0])) for c in ("USD", *FX)}
    flat["CAD"] = (np.array([400 * DAY]), np.array([2.0]))
    made = value.honest(m, flat)
    a, c = (m.name.tolist().index(k) for k in ("AUD", "CAD"))
    years = (m.day[-1] - m.day[0]) / DAY / 365
    assert np.nansum(np.log1p(made.r[:, a])) == pytest.approx(0.03 * years)
    assert not np.isfinite(made.r[m.day < 400 * DAY, c]).any() and np.allclose(made.r[m.day > 405 * DAY, c], 0)
    assert np.array_equal(made.r[:, :4], m.r[:, :4], equal_nan=True)


def test_known_waits_and_gives_up_on_a_dead_series():
    s = (np.array([0, 1, 3]), np.array([10.0, 11.0, 13.0]))
    assert value.known(s, [1, 2, 3, 4, 6, 7], 1).tolist()[:5] == [10, 11, 11, 13, 13] and np.isnan(value.known(s, [0, 7], 1)).all()
    assert value.high(np.array([np.nan, 1, 2, 0, 5]), 3).tolist() == [0, 0, 0, -1, 1]


def test_reads_the_numbers_of_an_old_excel_file():
    cell = lambda kind, *v: struct.pack("<HH", kind, struct.calcsize("<HHHd")) + struct.pack("<HHHd", *v)  # noqa: E731
    book = cell(0x0203, 1, 2, 0, 230.5) + cell(0x027E, 1, 2, 0, 9.0) + cell(0x0203, 1, 3, 0, 7.0) + cell(0x0203, 2, 2, 0, 115.25)
    assert value._column(book, 2) == {1: 230.5, 2: 115.25}
