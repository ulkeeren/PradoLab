import math
from types import SimpleNamespace

import numpy as np
import pytest

from pradolab.xs import portfolio as pf

DAY = 86_400_000


def world(t=640, seed=0):
    """Six markets of three kinds, open on every day; one starts late."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 0.006, (t, 1))
    r = common * [1, 1, 0.3, 0.2, 0, 0] + rng.normal(0.0002, 1, (t, 6)) * [0.01, 0.012, 0.004, 0.006, 0.005, 0.007]
    r[:200, 5] = np.nan
    price = np.where(np.isfinite(r), np.exp(np.cumsum(np.log1p(np.nan_to_num(r)), axis=0)), np.nan)
    return SimpleNamespace(r=r, price=price, day=np.arange(1, t + 1) * DAY, name=np.array(["US stocks", "Tech", "2y", "10y", "EUR", "JPY"]),
                           kind=np.array(["stocks", "stocks", "bonds", "bonds", "currencies", "currencies"]))


def window(n=5, seed=1, kinds=("a", "a", "b", "b", "b")):
    rng = np.random.default_rng(seed)
    return pf.Window(rng.normal(0, 0.01, (252, n)) * np.arange(1, n + 1) + rng.normal(0, 0.01, (252, 1)), np.array(kinds))


def test_rules_agree_where_theory_says_so():
    w = window()
    iv = 1 / w.vol / (1 / w.vol).sum()
    assert np.allclose(pf.PLAIN["ivol"](w), iv)
    full = pf.epo(1.0)(w)
    assert np.allclose(full / full.sum(), iv)  # correlations ignored
    cov = w.cov()
    x, y = pf.epo(0.0)(w), np.linalg.solve(cov, w.vol)
    assert np.allclose(x / x.sum(), y / y.sum(), atol=1e-4)
    e = pf.RULES["erc"](w)
    assert np.ptp(e * (cov @ e)) < 1e-6 * (e @ cov @ e)
    k = pf.PLAIN["kinds ivol"](w)
    risk = [math.sqrt(k[i] @ cov[np.ix_(i, i)] @ k[i]) for i in (np.arange(2), np.arange(2, 5))]
    assert risk[0] == pytest.approx(risk[1])
    d = pf.max_diversification(w)
    ratio = lambda v: (v @ w.vol) / math.sqrt(v @ cov @ v)  # noqa: E731
    assert all(ratio(d) >= ratio(fn(w)) - 1e-9 for n, fn in {**pf.PLAIN, **pf.RULES}.items() if not n.startswith("epo") and not n.endswith("_state"))
    x, mu = pf.markowitz(w), w.r.mean(axis=0)
    assert (x >= 0).all() and all((x @ mu) / math.sqrt(x @ cov @ x) >= (v @ mu) / math.sqrt(v @ cov @ v) - 1e-9 for v in np.eye(5))


def test_least_tail_loss_and_least_drawdown():
    w = window(3, 4, ("a", "a", "b"))
    fall = lambda v: pf.cvar(np.cumsum(w.r @ v) - np.maximum.accumulate(np.r_[0, np.cumsum(w.r @ v)])[1:])  # noqa: E731
    for v, loss in ((pf.min_cvar(w.weeks), lambda v: pf.cvar(w.weeks @ v)), (pf.min_cdar(w.r), fall)):
        assert v.sum() == pytest.approx(1) and (v >= 0).all()
        others = np.random.default_rng(0).dirichlet(np.ones(3), 3000)
        near = np.maximum(v + np.random.default_rng(1).normal(0, 0.01, (300, 3)), 0)
        assert loss(v) <= min(map(loss, [*others, *(near / near.sum(axis=1, keepdims=True))])) + 1e-9
    assert pf.cvar(np.r_[-10, -5, np.zeros(28)]) == pytest.approx((10 + 0.5 * 5) / 1.5)  # 5% of 30 days: one and a half


def test_states_and_the_days_that_followed_them():
    m = world()
    g = pf.grid(m)
    state = g.state
    assert (state[:pf.FAST] == -1).all() and set(state[pf.FAST:]) <= {0, 1, 2, 3}
    side, seen = pf.sides(m, g, "hold"), []
    rows, _ = pf.decide(m, g, side, lambda w: seen.append((w.r, w.alike().r)) or np.ones(len(w.kind)))
    t, (last, alike) = rows[-1], seen[-1]
    on, days = side[t] != 0, [k + 1 for k in range(t) if state[k] == state[t]]
    days = [k for k in days if np.isfinite(g.x[k, on]).all()][-252:]
    assert np.allclose(alike, g.x[days][:, on] if len(days) >= 126 else last)
    assert any(a.shape != b.shape or not np.allclose(a, b) for a, b in seen)


def test_the_brake_only_makes_the_book_smaller():
    m = world(900, 2)
    runs = pf.bench(m, pf.grid(m), "hold", ("stocks", "bonds"), 252, names=("kinds ivol", "brake"))
    ratio = np.abs(runs["brake"]["weights"]).sum(axis=1) / np.abs(runs["kinds ivol"]["weights"]).sum(axis=1)
    assert ratio.min() >= pf.LEAST and ratio.max() <= 1 and ratio.min() < 0.95 and ratio[0] == 1


def test_trading_by_hand():
    m = SimpleNamespace(kind=np.array(["stocks", "coins"]))
    x = np.array([[np.nan, np.nan], [0.5, 0.5], [0.1, 0.0], [0.0, -0.2], [0.0, 0.0]])
    g = pf.Grid(np.arange(5) * DAY, x, None, np.array([0]))
    run = pf.trade(m, g, np.array([0]), np.array([[1.0, 1.0]]))
    assert run["paid"].tolist() == pytest.approx([0, 9e-4, 0, 0, 0])  # decided on row 0, traded at the close of row 1
    assert run["gross"].tolist() == pytest.approx([0, 0, 0.1, 1 / 1.1 * -0.2, 0])
    assert run["borrowed"].tolist() == pytest.approx([0, 0, 1, 1.1 / 1.1 + 1 / 1.1 - 1, (1 + 0.8 / 1.1) / (1 - 0.2 / 1.1) - 1])


def test_no_rule_sees_tomorrow_and_every_book_has_the_wanted_size():
    m = world()
    g = pf.grid(m)
    later = SimpleNamespace(**vars(m))
    cut = int(g.ends[15])
    later.r, later.price = m.r.copy(), m.price.copy()
    later.price[cut + 1:] = later.price[cut + 1:] * np.exp(np.cumsum(np.random.default_rng(5).normal(0, 0.05, later.price[cut + 1:].shape), axis=0))
    h = pf.grid(later)
    for book in ("hold", "trend"):
        a, b = (pf.bench(v, u, book, ("stocks", "bonds", "currencies"), 252) for v, u in ((m, g), (later, h)))
        assert set(a) == {*pf.PLAIN, *pf.TRIALS}
        for name in a:
            n = int((a[name]["rows"] <= cut).sum())
            assert n > 3 and np.allclose(a[name]["weights"][:n], b[name]["weights"][:n]), name
            assert not np.allclose(a[name]["weights"][n:], b[name]["weights"][n:]), name
        w = a["ivol"]["weights"][-1]
        assert (g.x[-60 - (len(g.x) - 1 - a["ivol"]["rows"][-1]):][:60] @ w).std() * math.sqrt(252) == pytest.approx(0.10) or np.abs(w).sum() == pytest.approx(5)
        if book == "hold":
            assert not a["ivol"]["weights"][:, 4:].any()  # currencies pay nothing for being held
        else:
            assert not a["ivol"]["weights"][a["ivol"]["rows"] < 451, 5].any()  # a market needs a year of its own


def long_world(t=2600, seed=0, lean=0.0, calm=0.0):
    """`world` for years: volatility comes in waves (`calm`), and what rose over a year goes on rising (`lean`)."""
    m, rng = world(t, seed), np.random.default_rng(seed + 9)
    wave = np.zeros((t, 6))
    for k in range(1, t):
        wave[k] = 0.98 * wave[k - 1] + calm * rng.normal(0, 1, 6)
    r = rng.normal(0, 1, (t, 6)) * 0.01 * np.exp(wave)
    for k in range(252, t):
        r[k] += lean * np.sign(r[k - 252:k].sum(axis=0)) * 0.01
    m.r, m.price = r, np.exp(np.cumsum(np.log1p(r), axis=0))
    return m


def seen(m, book="hold", kinds=("stocks", "bonds")):
    g = pf.grid(m)
    side = pf.sides(m, g, book, kinds)
    rows = g.ends[g.ends >= 252]
    return g, pf.months(m, g, side, rows)


def test_learning_rules_know_only_months_that_are_over(monkeypatch):
    monkeypatch.setattr(pf, "FIRST_FIT", 24)
    m = long_world(1500, 1, 0.1, 0.1)
    cut = int(pf.grid(m).ends[45])
    later = SimpleNamespace(**vars(m))
    later.price = m.price.copy()
    later.price[cut + 1:] *= np.exp(np.cumsum(np.random.default_rng(5).normal(0, 0.05, later.price[cut + 1:].shape), axis=0))
    for book in ("hold", "trend"):
        a, b = (pf.bench(v, pf.grid(v), book, ("stocks", "bonds", "currencies"), 252, names=(*pf.LEARN, "ivol")) for v in (m, later))
        for name in pf.LEARN:
            n = int((a[name]["rows"] <= cut).sum())
            assert n > 30 and np.allclose(a[name]["weights"][:n], b[name]["weights"][:n]), name
            assert not np.allclose(a[name]["weights"][n:], b[name]["weights"][n:]), name
            assert not np.allclose(a[name]["weights"][28:n], a["ivol"]["weights"][28:n]), name


def test_the_forecast_is_better_than_yesterday_and_the_policy_finds_what_pays(monkeypatch):
    monkeypatch.setattr(pf, "FIRST_FIT", 36)
    _, p = seen(long_world(2600, 2, 0.0, 0.12))
    said, miss = pf.forecasts(p), {"har": [], "plain": []}
    for k in range(pf.FIRST_FORECAST, len(said) - 1):
        on = p.side[k] != 0
        for name, v in (("har", said[k]), ("plain", p.windows[k].vol)):
            miss[name].append(np.abs(np.log(v / p.then[k, on])))
    assert np.mean(miss["har"]) < 0.95 * np.mean(miss["plain"])
    m = long_world(2600, 3, 0.15)
    g, p = seen(m)
    theta = pf.minimize(pf.regret, np.zeros(4), (p, len(p.windows) - 1), method="Nelder-Mead").x
    assert theta[0] > 0.3 and pf.regret(theta, p, len(p.windows) - 1) < pf.regret(np.zeros(4), p, len(p.windows) - 1)
    runs = pf.bench(m, g, "hold", ("stocks", "bonds"), 252, names=("ivol", "learned"))
    assert pf.sharpe(pf.net(runs["learned"])[1100:]) > pf.sharpe(pf.net(runs["ivol"])[1100:])


def test_what_the_policy_learns_from_is_what_trading_gives():
    m = long_world(2600, 4, 0.1, 0.05)
    g, p = seen(m, "trend", ("stocks", "bonds", "currencies"))
    rows, theta, n = g.ends[g.ends >= 252], np.array([0.5, -0.3, 0.2, 0.1]), len(p.windows) - 1
    w = pf.policy(theta, p, slice(None))
    w = np.array([pf.scaled(g.x[t - 59:t + 1], a * s) for t, a, s in zip(rows, w, p.side)])
    day = pf.net(pf.trade(m, g, rows, w))
    month = np.array([np.prod(1 + day[a + 2:b + 2]) - 1 for a, b in zip(rows[:-1], rows[1:])])
    assert -pf.regret(theta, p, n) == pytest.approx(12 * (month.mean() - 2.5 * month.var()), abs=0.01)  # it leaves out the drift


def test_a_delisted_market_leaves_the_book():
    m = world()
    m.r[500:, 1], m.price[500:, 1] = np.nan, np.nan
    side = pf.sides(m, pf.grid(m), "hold")
    assert side[503, 1] == 1 and not side[505:, 1].any() and side[505:, 0].all()


def test_the_table_judges_against_the_best_plain_rule():
    m = world(720, 3)
    rows = pf.judge(m, pf.grid(m), "trend", ("stocks", "bonds", "currencies"), 252)
    assert len(rows) == 26 and sum(v["best_plain"] for v in rows) == 1
    best = next(v for v in rows if v["best_plain"])
    assert best["ahead"] == [0, 0, 0, 0] and best["sharpe"] == max(v["sharpe"] for v in rows if "p" not in v)
    assert not any(v.get("passed") for v in rows)
