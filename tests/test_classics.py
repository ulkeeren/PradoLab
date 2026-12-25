"""Checks every classic strategy must pass, whatever its author (TG-59). New modules are picked up by themselves."""
import numpy as np
import pytest

from pradolab.xs import classics, lab, ohlcv
from pradolab.xs.panel import DailyPanel

DAY = 86_400_000
SECTORS = ["A", "A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C"]


def market(t=700, seed=3):
    """A random market with a common factor, coins that list late or leave for a while, funding and candles."""
    n = len(SECTORS)
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.025, (t, 1)) * rng.uniform(0.5, 1.5, n) + rng.normal(0, 0.03, (t, n))
    close = 100 * np.exp(np.cumsum(r, axis=0))
    open_ = np.vstack([close[:1], close[:-1]])
    spread = np.exp(np.abs(rng.normal(0, 0.01, (t, n))))
    volume = np.exp(rng.normal(17, 1, (t, n)))
    x = {"open": open_, "high": np.maximum(open_, close) * spread, "low": np.minimum(open_, close) / spread,
         "close": close, "volume": volume, "trades": volume / 500, "taker_buy": volume * rng.uniform(0.4, 0.6, (t, n))}
    uni = np.ones((t, n), dtype=bool)
    uni[:260, 3] = uni[400:460, 6] = uni[600:, 9] = False
    for f in x.values():
        f[:200, 3] = np.nan
    price = close.copy()
    price[:200, 3] = np.nan
    fill = price * np.exp(rng.normal(0, 0.002, (t, n)))
    hole = np.zeros(t, dtype=bool)
    hole[500], uni[500] = True, False
    return DailyPanel(np.arange(t, dtype=np.int64) * DAY, ["BTCUSDT"] + [f"S{j}USDT" for j in range(1, n)], SECTORS,
                      price, fill, np.isfinite(price), rng.normal(1e-4, 3e-4, (t, n)), uni, hole, {}), x


def cut(p, x, k):
    q = DailyPanel(p.day[:k], p.symbols, p.sector, *(a[:k].copy() for a in (p.close, p.fill, p.fresh, p.funding,
                                                                            p.universe, p.hole)), {})
    return q, {f: v[:k].copy() for f, v in x.items()}


def context(p, x):
    return {**lab.context(p), "ohlcv": x}


@pytest.fixture(scope="module")
def full():
    p, x = market()
    return p, x, context(p, x)


@pytest.mark.parametrize("family,params,fn", [pytest.param(*t, id=f"{t[0]}-{i}") for i, t in enumerate(classics.grid())])
def test_a_classic_uses_only_the_past_and_returns_a_tradable_book(full, family, params, fn):
    if "nowcast" in params.values():
        pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
    p, x, ctx = full
    w = fn(p, ctx, **params)
    assert w.shape == p.close.shape and not np.isinf(w).any()
    book = np.nan_to_num(w[~np.isnan(w).all(axis=1)])
    assert 0 < np.abs(book).sum(axis=1).max() <= 5, "never trades, or more than 5x gross"
    for k in (640, 641):  # the last row must not know tomorrow: its own funding, fill and every later candle
        q, y = cut(p, x, k)
        q.funding[-1], q.fill[-1] = 9.0, np.nan  # row t's funding and fill happen after the decision at day[t]
        assert np.allclose(fn(q, context(q, y), **params), w[:k], rtol=1e-9, atol=1e-12, equal_nan=True), k


def test_the_grid_has_no_duplicates():
    names = [(f, tuple(sorted(p.items()))) for f, p, _ in classics.grid()]
    assert len(names) == len(set(names))


def test_ohlcv_rows_are_the_candle_that_ended_at_that_midnight(tmp_path):
    day = np.arange(100, 104, dtype=np.int64) * DAY
    calls = []

    def get(url):
        calls.append(url)
        k = lambda d, v: [d * DAY, "1", "3", "0.5", str(d), "7", (d + 1) * DAY - 1, str(v), 4, "3", "2", "0"]  # noqa: E731
        return [k(99, 10), k(100, 10), k(101, 0), k(102, 10)]  # day 101 did not trade

    p = DailyPanel(day, ["BTCUSDT"], ["A"], *[np.ones((4, 1))] * 4, np.ones((4, 1), bool), np.zeros(4, bool), {})
    (tmp_path / "xs").mkdir()
    x = ohlcv.load(str(tmp_path), p, get)
    assert x["close"][:, 0].tolist()[:2] == [99, 100] and np.isnan(x["close"][2, 0]) and x["close"][3, 0] == 102
    again = ohlcv.load(str(tmp_path), p, get)  # from the cache
    assert len(calls) == 1 and np.array_equal(again["volume"], x["volume"], equal_nan=True)
