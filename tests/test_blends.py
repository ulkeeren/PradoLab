from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pradolab.xs import blends as b
from pradolab.xs import markets as mk
from pradolab.xs import portfolio as pf
from pradolab.xs import value
from test_value import DAY, FX, LAGS, world as small

EXTRA = {"Manufacturing": "stocks", "Consumer": "stocks", "Health": "stocks", "5-year bond": "bonds", "30-year bond": "bonds", "AAA": "coins", "BBB": "coins", "CCC": "coins"}


def world(seed=0):
    m, f = small()
    rng = np.random.default_rng(seed)
    r = np.column_stack([m.r, rng.normal(0.0002, 0.01, (len(m.day), len(EXTRA)))])
    r[0] = np.nan
    m = replace(m, name=np.r_[m.name, list(EXTRA)], kind=np.r_[m.kind, list(EXTRA.values())], r=r, price=np.cumprod(1 + np.nan_to_num(r), axis=0))
    month = np.arange(-80, 14 * 12)
    walk = lambda: 100 * np.exp(np.cumsum(rng.normal(0.003, 0.004, len(month))))  # noqa: E731
    f.real["USD"] = (month, walk())
    day = np.arange(1, 14 * 365 + 1) * DAY
    coins = SimpleNamespace(symbols=["AAA", "BBB", "CCC"], day=day, funding=rng.normal(0, 1e-4, (len(day), 3)))
    return m, f, b.More({c: (month, walk()) for c in ("USD", *FX)}, (month, rng.normal(1, 1, len(month))), f.epu, f.gpr, coins)


def run(m, f, more, model=False):
    m = value.honest(m, f.rate)
    w = b.World(m, pf.grid(m), f, more)
    return w, *b.books(w, model)


def test_nothing_unpublished_is_used():
    m, f, more = world()
    w, before, parts, _ = run(m, f, more)
    assert len(before) == 10 and all(np.abs(x).any() for x in before.values()), [k for k, x in before.items() if not x.any()]
    k = len(w.rows) - 8
    now, month, rng = w.now[k], w.month[k], np.random.default_rng(9)

    def other(series, last):
        at, x = series
        return at, np.where(at > last, np.abs(x) * rng.uniform(0.2, 5, len(x)) + 0.1, x)

    late = {n: {c: other(s, month - lag) for c, s in f.real.items()} if n == "real" else other(getattr(f, n), month - lag) for n, lag in LAGS.items()}
    f2 = replace(f, rate={c: other(s, now - DAY) for c, s in f.rate.items()}, commodity=other(f.commodity, now - 7 * DAY), **late)
    fund = np.where(more.coins.day[:, None] >= now, more.coins.funding * -7 + 0.001, more.coins.funding)
    lag = {"USD": 1, "AUD": 4, "NZD": 4}
    more2 = replace(more, cpi={c: other(s, month - lag.get(c, 2)) for c, s in more.cpi.items()}, jobs=other(more.jobs, month - 1),
                    coins=SimpleNamespace(**{**vars(more.coins), "funding": fund}))
    after = m.day > now
    r = np.where(after[:, None], m.r * 3 + 0.001, m.r)
    m2 = replace(m, r=r, price=np.cumprod(1 + np.nan_to_num(r), axis=0), curve=np.where(after[:, None], m.curve + 5 * rng.normal(0, 1, (len(m.day), 1)), m.curve))
    _, changed, parts2, _ = run(m2, f2, more2)
    for n, x in before.items():
        assert np.allclose(changed[n][:k + 1], x[:k + 1], atol=1e-10), n
        assert not np.allclose(changed[n][k + 1:], x[k + 1:]), n
        for q, y in parts[n].items():
            assert np.allclose(parts2[n][q][:k + 1], y[:k + 1], atol=1e-10), (n, q)


def test_the_model_learns_only_from_finished_months(monkeypatch):
    m, f, more = world()
    w = run(m, f, more)[0]
    x, y, names = b.table(w, b.carry(w), b.votes(w), b.stock_votes(w))
    assert x.shape == (*y.shape, len(names)) and len(set(names)) == len(names)
    seen = []

    def fit(x, y, new):
        seen.append(len(y))
        return np.full(len(new), y.mean())
    monkeypatch.setattr(b, "FROM", 1976)
    a = b.forecast(w, x, y, fit)
    start = int(np.argmax(w.month // 12 == 1980 - 1970))
    y2 = y.copy()
    y2[start - 1:] = 99.0  # the outcome of December ends in January, after the first forecast of the year
    c = b.forecast(w, x, y2, fit)
    on = w.month // 12 <= 1980 - 1970
    assert np.allclose(a[on], c[on], equal_nan=True) and not np.allclose(a[~on], c[~on], equal_nan=True) and seen == sorted(seen[:len(seen) // 2]) * 2
    k, j = start, 0
    p = w.g.price
    want = (p[w.rows[k + 1] + 1, j] / p[w.rows[k] + 1, j] - 1) / w.vol[k, j] / 21 ** 0.5
    assert y[k, j] == pytest.approx(np.clip(want, -4, 4))


def test_votes_and_agreement():
    nan = np.nan
    got = b.agree(np.array([2.0, -1, 3, nan]), np.array([0.1, -5, -1, 1]))
    assert got[:3].tolist() == [1, -1, 0] and np.isnan(got[3])
    assert np.allclose(b.ordered(np.array([[5.0, 1, 3, nan], [1, 2, nan, nan]])), [[0.5, -0.5, 0, 0], [0, 0, 0, 0]])
    m, f, more = world()
    w, out, parts, bench = run(m, f, more)
    us = w.name.index("US stocks")
    assert (out["stock_votes"][:, us] <= bench["stock_votes"][:, us] + 1e-12).all() and not np.delete(out["stock_votes"], us, axis=1).any()
    assert set(np.unique(b.brake(w))) <= {0, 0.5, 1}
    n = w.kind == "coins"
    assert not out["coins_calm"][:, ~n].any() and not out["coins_world"][:, ~n].any()
    assert (np.abs(out["trend_carry"]) > 0).sum() < (np.abs(parts["trend_carry"]["trend"]) > 0).sum()
    assert mk.DAY_MS == DAY


def test_a_short_that_rises_does_not_grow():
    m, f, more = world()
    w, out, parts, bench = run(m, f, more)
    rows, x = b.steady(w.g, w.rows, out["trend_carry"])
    assert np.diff(rows).max() <= 5 and set(w.rows) <= set(rows)
    k = np.searchsorted(w.rows, rows, "right") - 1
    assert np.array_equal(x, out["trend_carry"][k])
    j = w.name.index("AAA")
    price = w.g.x.copy()
    price[:, :] = 0.0
    price[w.rows[60] + 2:w.rows[60] + 17, j] = 0.1  # fourfold in fifteen days
    g = replace(w.g, x=price)
    short = np.zeros(out["trend_carry"].shape)
    short[60, j] = -0.1
    once, often = (pf.trade(w.m, g, *a)["gross"].min() for a in ((w.rows, short), b.steady(g, w.rows, short)))
    assert often > -0.0165 and once < -0.05
    table, net = b.judge(w, out, parts, bench, np.nan_to_num(w.g.x[:, 0]))
    assert [t["strategy"] for t in table] == list(out) and net.shape == (len(w.g.day), 10) and all(0 <= t["p"] <= 1 for t in table)


def test_short_or_ruined_trials_do_not_decide_the_luck_test():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (4000, 4))
    x[:, 0] += 0.12
    x[:3800, 3] = 0
    x[3900, 3] = -400
    p = b.luck(x)
    assert p[0] < 0.01 and p[1:].min() > 0.05
    assert np.array_equal(b.tame(x)[:, 1], x[:, 1]) and b.tame(x)[3900, 3] > -20
    lucky = [b.luck(np.random.default_rng(s).normal(0, 1, (1500, 6)) * (np.arange(1500)[:, None] >= [0, 0, 0, 0, 1350, 1350])).min() < 0.05 for s in range(40)]
    assert sum(lucky) <= 6  # trials without any edge pass about once in twenty
