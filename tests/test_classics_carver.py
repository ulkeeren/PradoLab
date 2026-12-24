"""Carver's current rules (pradolab/xs/classics/carver.py) on small cases worked out by hand, and the simulation behind
the turnovers and multipliers it stores (TG-71)."""
import numpy as np
import pytest

from pradolab.xs import lab
from pradolab.xs.classics import carver as c
from pradolab.xs.classics import trend
from pradolab.xs.panel import DailyPanel

DAY = 86_400_000


def panel(close, sector=None, funding=0.0):
    close = np.asarray(close, dtype=float)
    t, n = close.shape
    return DailyPanel(np.arange(t, dtype=np.int64) * DAY, [f"S{j}USDT" for j in range(n)], sector or ["A"] * n, close,
                      close, np.ones((t, n), bool), np.full((t, n), funding), np.ones((t, n), bool),
                      np.zeros(t, bool), {})


def moves(size, days: int):
    """Closes that go up and down by `size` (one per coin), and their returns."""
    r = np.where(np.arange(days)[:, None] % 2, 1, -1) * np.asarray(size, dtype=float)
    r[0] = np.nan
    return np.cumprod(1 + np.nan_to_num(r), axis=0), {"r": r}


def last(p, ctx, rule):
    return np.array([f[-1] for f in c.RAW[rule](p, ctx)])


def random_walks(seed: int, days: int = 3000, coins: int = 20):
    """Fat-tailed random walks, half of whose variance is common, in 4 sectors. Daily funding is an AR(1) with an
    autocorrelation of 0.8: an assumption, prices say nothing about it."""
    rng = np.random.default_rng(seed)
    r = 0.04 / 2 * (rng.standard_t(4, (days, 1)) + rng.standard_t(4, (days, coins)))
    noise, paid = rng.normal(0, 6e-4, (days, coins)), np.zeros((days, coins))
    for t in range(1, days):
        paid[t] = 0.8 * paid[t - 1] + noise[t]
    p = panel(100 * np.exp(np.cumsum(r - r.var() / 2, axis=0)), [str(j % 4) for j in range(coins)])
    p.funding = paid
    return p


def simulate(seeds):
    """{(rule, speed): turnover} as he measures it: the yearly sum of the capped forecast's daily changes, over 10; and
    the multipliers 1 / sqrt(w @ H @ w), with H the correlations of the forecasts, none below 0. Carry is scaled to an
    average size of 10 first: the level of the simulated funding is arbitrary."""
    seen = {}
    for seed in seeds:
        p = random_walks(seed)
        ctx = {"r": lab.signal_returns(p)}
        for rule, speeds in c.RULES.items():
            for (speed, (scalar, _)), f in zip(speeds.items(), c.RAW[rule](p, ctx)):
                f = scalar * f[1300:]  # by then the 1000-day rule is on its way too
                f = f * 10 / np.abs(f).mean() if "carry" in rule else f
                seen.setdefault((rule, speed), []).append(np.clip(f, -trend.CAP, trend.CAP))
    turnover = {k: np.mean([np.abs(np.diff(f, axis=0)).mean() for f in v]) / 10 * lab.YEAR for k, v in seen.items()}
    H = np.maximum(np.corrcoef([np.concatenate(v).ravel() for v in seen.values()]), 0)
    of = np.array([rule for rule, _ in seen])
    w = {rule: (of == rule) / (of == rule).sum() for rule in c.RULES}
    w["system"] = np.mean(list(w.values()), axis=0)
    return turnover, {k: 1 / np.sqrt(v @ H @ v) for k, v in w.items()}


def test_the_stored_turnovers_and_multipliers_are_those_of_random_walks():
    turnover, multiplier = simulate([100])
    stored = {(rule, s): v[1] for rule, speeds in c.RULES.items() for s, v in speeds.items()}
    assert turnover == pytest.approx(stored, rel=0.2, abs=1)
    assert {k: multiplier[k] for k in c.MULTIPLIER} == pytest.approx(c.MULTIPLIER, rel=0.05)
    # his own backtest (blog, May 2016), years of 256 days, scalars 1.19 times today's
    his = {10: 88.9, 20: 41.3, 40: 20.1, 80: 9.8, 160: 4.6, 320: 2.1}
    assert {n: turnover["breakout", n] for n in his} == pytest.approx(
        {n: x * 365 / 256 / 1.19 for n, x in his.items()}, rel=0.2, abs=1)


def test_the_sector_average_counts_only_coins_in_the_universe():
    p = panel(np.ones((1, 5)), ["A", "A", "A", "B", "A"])
    p.universe[0, 4] = False
    assert c._among(p, np.array([[1.0, 2, 6, 7, 1000]]), np.nanmedian, p.sector).tolist() == [[2, 2, 2, 7, 2]]


def test_a_return_is_measured_in_the_volatility_of_the_day_before():
    close, ctx = moves([0.01], 100)
    ctx["r"][-1] = 0.05
    assert c._normalised(ctx)[-1, 0] == pytest.approx(5)  # a 5% day after days of 1%


def test_relative_rules_compare_with_the_median_of_the_sector(monkeypatch):
    beat = np.tile([3.0, 1, 0, 5], (600, 1))  # normalised returns a day; the median of sector A is 1
    monkeypatch.setattr(c, "_normalised", lambda ctx: beat)
    p = panel(np.ones((600, 4)), ["A", "A", "A", "B"])
    for f in c.RAW["relmomentum"](p, {}):
        assert np.isnan(f[8]).all() and f[-1] == pytest.approx([2, 0, -1, 0])
    f = next(iter(c.RAW["mrinasset"](p, {})))
    assert np.isnan(f[498]).all() and f[499] == pytest.approx([-2, 0, 1, 0])  # half of the 1000 days


def test_the_sector_trend_is_one_forecast_that_a_coin_outside_the_universe_cannot_move():
    rng = np.random.default_rng(4)
    r = rng.normal(0, 0.03, (300, 4)) + [0.01, 0.01, 0.01, -0.03]
    p = panel(np.cumprod(1 + r, axis=0))
    p.universe[:, 3] = False
    f = last(p, {"r": r}, "assettrend")
    assert (f > 0).all() and (f == f[:, :1]).all()
    r[:, 3] *= 2
    assert (last(p, {"r": r}, "assettrend") == f).all()


def test_acceleration_is_positive_while_a_trend_builds_up_and_gone_when_it_is_steady():
    jitter = np.where(np.arange(800) % 2, 0.01, -0.01)
    p = panel(1000 + np.cumsum(np.r_[np.zeros(300), np.ones(500)] + jitter)[:, None])
    f = next(iter(c.RAW["accel"](p, {"r": np.full((800, 1), 0.01)})))[:, 0]
    assert f[290] == pytest.approx(0, abs=1e-3) and f[310] > 0.3 and f[-1] < f[310] / 10


def test_skewness_by_hand():
    s = c._skewness(np.array([[0.0], [0], [3]]), 3)  # mean 1, variance 2, third moment (-1 - 1 + 8) / 3
    assert np.isnan(s[1, 0]) and s[2, 0] == pytest.approx(2 / 2 ** 1.5)


def test_skew_buys_the_coin_that_crashes_and_sells_the_lottery_ticket():
    rng = np.random.default_rng(5)
    r = rng.normal(0, 0.02, (700, 2))
    r[20::50] = [-0.2, 0.2]
    assert (last(panel(np.cumprod(1 + r, axis=0)), {"r": r}, "skew") * [1, -1] > 0).all()


def test_carry_is_minus_the_funding_that_was_settled_over_the_volatility():
    close, ctx = moves([0.01], 200)
    p = panel(close, funding=0.0002)
    p.funding[-1] = 9.0  # paid after the decision
    assert np.isnan(c._raw_carry(p, ctx)[0, 0])
    want = -0.0002 * 365 / (0.01 * np.sqrt(365))
    assert c._raw_carry(p, ctx)[-1, 0] == pytest.approx(want)
    assert last(p, ctx, "carry")[:, 0] == pytest.approx([want] * 4)
    assert last(p, ctx, "relcarry") == pytest.approx(0)  # alone in its sector


def test_trend_and_carry_weigh_half_each(monkeypatch):
    monkeypatch.setattr(c, "BUFFER", 0.0)
    _, ctx = moves([0.01], 600)
    w = c.carver_trend_carry(panel(np.ones((600, 1)), funding=-0.0002), ctx)[-1, 0]  # flat, and funding pays the long
    vol = 0.01 * np.sqrt(365)
    assert w == pytest.approx(0.20 / vol * 1.31 * 0.5 * 30 * 0.0002 * 365 / vol / 10)


def test_the_speed_limit_takes_the_fast_speeds_from_the_calm_coin(monkeypatch):
    close, ctx = moves(np.array([0.20, 0.90]) / np.sqrt(365), 100)  # may trade 37 and 167 times a year
    ones = np.ones(close.shape)
    monkeypatch.setattr(c, "RULES", {"accel": {1: (10, 100), 2: (-5, 30)}})
    monkeypatch.setattr(c, "RAW", {"accel": lambda p, ctx: (ones, ones)})
    monkeypatch.setitem(c.MULTIPLIER, "system", 1.0)
    monkeypatch.setattr(c, "BUFFER", 0.0)
    w = c.carver_system(panel(close), ctx, attenuate=False)[-1]
    assert w == pytest.approx([0.20 / 0.20 / 2 * -0.5, 0.20 / 0.90 / 2 * 0.25])  # forecasts -5 and (10 - 5) / 2


def test_attenuation_halves_trends_in_a_storm_and_doubles_them_in_a_calm():
    calm, wild = (moves([s], 300)[1]["r"][1:] for s in (0.01, 0.05))
    assert c._calm({"r": np.vstack([calm, wild[:30]])})[-1, 0] == pytest.approx(0.5, abs=0.02)
    assert c._calm({"r": np.vstack([wild, calm[:60]])})[-1, 0] == pytest.approx(2.0, abs=0.02)
