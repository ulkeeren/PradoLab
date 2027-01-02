"""research/risk_everywhere.py: the forecast knows only the past, serves markets of any size alike, and sees volatility that is there."""
import numpy as np

from research import risk_everywhere as R


def world(days: int = 1200, markets: int = 6, seed: int = 0, vary: bool = True):
    """(variance that rules each day, RV measured from 50 small returns, the day's return); every market at a level of its own."""
    rng = np.random.default_rng(seed)
    h = np.zeros((days, markets))
    for t in range(1, days):
        h[t] = 0.97 * h[t - 1] + 0.2 * rng.normal(size=markets) * vary
    true = np.exp(h) * np.geomspace(1e-6, 1e-2, markets)
    small = rng.normal(size=(days, markets, 50)) * np.sqrt(true / 50)[..., None]
    return true, (small ** 2).sum(axis=-1), small.sum(axis=-1)


def test_the_forecast_knows_only_the_past_and_has_no_units():
    _, rv, _ = world()
    for ahead, kind in ((1, {}), (7, {"world": True}), (7, {"alone": True}), (1, {"steps": True})):
        f = R.forecast(rv, ahead, **kind)
        late = rv.copy()
        late[800:] *= 9
        assert np.isnan(f[:R.LEAST - 1]).all() and np.isfinite(f[400:]).all() and (f[400:] > 0).all()
        assert np.allclose(R.forecast(late, ahead, **kind)[:800], f[:800], equal_nan=True)
        assert np.allclose(R.forecast(rv * 100, ahead, **kind), f * 100, equal_nan=True)


def test_it_finds_volatility_that_moves_and_believes_the_mean_where_it_does_not():
    true, rv, r = world()
    y, late = R.ahead_of(true, 1), slice(600, 1199)
    loss = lambda f: float((np.log(f) + y / f)[late].mean())  # noqa: E731
    small, big = loss(R.forecast(rv, 1)), loss(R.forecast(r ** 2, 1))
    assert small < big < loss(R.so_far(rv)) and small < loss(R.last(rv, 21))
    true, rv, _ = world(vary=False)
    assert np.abs(R.forecast(rv, 7)[late] / true[late] - 1).max() < 0.1


def test_a_market_that_starts_late_or_pauses_does_not_disturb_the_others():
    _, rv, _ = world()
    rv[:900, 0], rv[500:520, 1] = np.nan, np.nan
    f = R.forecast(rv, 1)
    assert np.isnan(f[:900 + R.LEAST - 1, 0]).all() and np.isfinite(f[1100:]).all()
    assert np.allclose(R.last(rv, 5)[524:526, 1], [rv[520:525, 1].mean(), rv[521:526, 1].mean()]) and np.isnan(R.last(rv, 5)[523, 1])


def test_a_rival_is_brought_to_the_right_level_by_what_was_known():
    true, rv, _ = world(4000, vary=False)
    group = np.array([0, 0, 0, 1, 1, 1])
    f = R.levelled(true * np.where(group, 3.0, 0.2), rv, 7, group)
    assert np.allclose(f[2000:] / true[2000:], 1, atol=0.03) and np.isnan(f[:R.LEAST + 6]).all()
    young = np.where(np.arange(4000)[:, None] < 3, 1e-9, 1.0) * true  # its first days say next to nothing
    assert np.allclose(R.levelled(young, rv, 7, group)[2000:] / true[2000:], 1, atol=0.03)


def test_the_utility_is_four_percent_with_a_perfect_forecast_and_costs_come_off():
    _, rv, _ = world(vary=False)
    rv[:] = rv[0]
    cost = np.full(6, 1e-3)
    u = R.utility(rv, rv, 1, cost, 365, 1.0, 1)
    assert np.allclose(u[:-1], 4)  # the position never moves
    assert np.nanmax(R.utility(rv * 4, rv, 1, cost, 365, 1.0, 1)) < 3.1 and np.nanmax(R.utility(rv / 4, rv, 1, cost, 365, 1.0, 1)) < 0.1
    f = rv * np.where(np.arange(len(rv)) % 2, 1.0, 1.21)[:, None]
    gone = R.utility(f, rv, 1, cost, 365, 1.0, 0) - R.utility(f, rv, 1, cost, 365, 1.0, 1)
    x = R.size_of(f, 365, 1.0)
    assert np.allclose(gone[1:-1], 100 * 1e-3 * 365 * np.abs(np.diff(x, axis=0))[:-1])
    half = R.size_of(f, 365, 0.5)
    assert np.allclose(half[1], (x[0] + x[1]) / 2)


def test_the_book_pays_for_what_it_trades():
    earned = np.array([[0.1, 0.0], [0.0, 0.0], [0.0, 0.0]])
    x, side = np.ones((3, 2)), np.ones((3, 2))
    gross, paid = R.book(x, side, earned, np.array([0.01, 0.01]))
    drifted = np.array([0.55, 0.5]) / 1.05
    assert np.allclose(gross, [0.05, 0, 0]) and np.allclose(paid, [0.01, 0.01 * np.abs(0.5 - drifted).sum(), 0])


def test_a_day_is_what_its_bars_say_and_the_fill_is_the_next_bar():
    day = R.DAY_MS
    days = np.arange(1, 6) * day
    at = np.concatenate([np.arange(1, 201) * day // 200 + k * day for k in range(4)])
    close = np.exp(np.cumsum(np.random.default_rng(1).normal(0, 1e-3, 800)))
    x = {"t_open": at - 1, "t_close": at, "open": close, "high": close, "low": close, "close": close, "usd": close * 0 + 1, "buy": close * 0, "n": at * 0 + 1}
    t, step = R.day_table(x, days, True), np.diff(np.log(close))
    assert np.isnan(t["rv"][0]) and np.isclose(t["rv"][1], (step[199:399] ** 2).sum()) and np.isclose(t["r"][1], step[199:399].sum())
    assert np.isnan(t["rv"][4]) and t["fill"][1] == close[400] and np.isclose(t["rv25"][1], (np.diff(np.log(close[7::8]))[24:49] ** 2).sum())
    assert np.isnan(t["bars100"][3])  # 99 returns of 100


def test_only_a_forecast_that_is_better_in_every_way_passes():
    def found(loss, p, utility, pu, twice):
        a = {"loss": (loss, p), "utility": (utility, pu), "utility twice": twice}
        return [{"group": "markets", "hexp": {"against ewma": dict(a), "against lab": dict(a)}}]
    for args, good in (((-0.1, 0.001, 0.1, 0.01, 0.05), True), ((-0.1, 0.03, 0.1, 0.01, 0.05), False), ((0.1, 0.001, 0.1, 0.01, 0.05), False),
                       ((-0.1, 0.001, 0.1, 0.2, 0.05), False), ((-0.1, 0.001, 0.1, 0.01, -0.05), False)):
        r = found(*args)
        R.decide(r)
        assert r[0]["hexp"]["passed"] is good
