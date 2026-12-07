import math
from dataclasses import replace

import numpy as np
import pytest
from test_ml import FAST, needs_ml, synthetic_bars

from pradolab.backtest.data import Bars
from pradolab.ml import config, dataset, micro
from pradolab.ml.features import NAMES, feature_names, features


def bars_of(close, high=None, low=None, buy=None, sell=None):
    close = np.asarray(close, dtype=float)
    n = len(close)
    high = close if high is None else np.asarray(high, dtype=float)
    low = close if low is None else np.asarray(low, dtype=float)
    buy = np.full(n, 5e5) if buy is None else np.asarray(buy, dtype=float)
    sell = np.full(n, 5e5) if sell is None else np.asarray(sell, dtype=float)
    t = np.arange(n, dtype=np.int64) * 60_000
    return Bars("X", "time", 60, t, t + 59_999, close, high, low, close, np.full(n, 10), buy / close, sell / close,
                buy, sell)


# --- hand-computed examples (numpy only) -----------------------------------------------------------------------------

def test_roll_spread_by_hand_and_from_a_random_bid_ask_bounce():
    c = np.array([100.0, 100.5, 99.8, 100.4, 99.9, 100.6])
    r = np.diff(np.log(c))  # r_1 .. r_5; pairs (r_t, r_{t-1}) for t = 2 .. 5 with a window of 4
    x, y = r[1:], r[:-1]
    cov = np.mean(x * y) - x.mean() * y.mean()
    assert micro.roll(bars_of(c), 4)[-1] == pytest.approx(2 * math.sqrt(-cov))
    # Roll's model: a fixed price of 100, each trade at the bid 99.5 or the ask 100.5 at random: spread 1%
    side = np.random.default_rng(0).choice([-1, 1], 4000)
    assert micro.roll(bars_of(100 + 0.5 * side), 3000)[-1] == pytest.approx(0.01, rel=0.1)
    assert micro.roll(bars_of(100 * np.exp(np.cumsum(np.full(40, 0.001)))), 10)[-1] < 1e-6  # no bounce, no spread
    r = np.zeros(400)
    noise = np.random.default_rng(1).normal(0, 0.001, 400)
    for t in range(1, 400):  # momentum: consecutive returns positively correlated, so the covariance clip gives 0
        r[t] = 0.9 * r[t - 1] + noise[t]
    out = micro.roll(bars_of(100 * np.exp(np.cumsum(r))), 100)
    assert np.all(out[200:] == 0)


def test_corwin_schultz_by_hand():
    h, lo = np.array([101.0, 102.0]), np.array([99.0, 100.0])
    beta = math.log(101 / 99) ** 2 + math.log(102 / 100) ** 2
    gamma = math.log(102 / 99) ** 2
    den = 3 - 2 * math.sqrt(2)
    alpha = (math.sqrt(2 * beta) - math.sqrt(beta)) / den - math.sqrt(gamma / den)
    s = max(2 * (math.exp(alpha) - 1) / (1 + math.exp(alpha)), 0.0)
    out = micro.corwin_schultz(bars_of([100.0, 101.0], h, lo), 1)
    assert np.isnan(out[0]) and out[1] == pytest.approx(s, abs=1e-12)
    wide = micro.corwin_schultz(bars_of([100.0] * 4, [100.5] * 4, [99.5] * 4), 1)  # same range every bar: a spread
    assert wide[-1] > 0


def test_kyle_lambda_is_the_price_impact_of_net_buying():
    rng = np.random.default_rng(0)
    flow = rng.normal(0, 1e6, 200)  # net buying in dollars per bar
    r = 3e-9 * flow  # each $1M of net buying moves the price by 0.3%
    c = 100 * np.exp(np.cumsum(r))
    b = bars_of(c, buy=1e7 + flow / 2, sell=1e7 - flow / 2)
    out = micro.kyle(b, 50)
    assert out[-1] == pytest.approx(3e-9 * 1e6, rel=1e-6)  # return per $1M of net buying


def test_amihud_and_vpin_by_hand():
    c = np.array([100.0, 101.0, 98.98])
    b = bars_of(c, buy=[6e5, 3e5, 5e5], sell=[4e5, 7e5, 5e5])  # dollar volume 1M per bar
    r = np.diff(np.log(c))
    out = micro.amihud(b, 2)
    assert out[-1] == pytest.approx((abs(r[0]) / 1e6 + abs(r[1]) / 1e6) / 2 * 1e6)
    assert micro.vpin(b, 3)[-1] == pytest.approx((2e5 + 4e5 + 0) / 3e6)  # sum |buy - sell| / sum volume
    assert micro.vpin(b, 3)[1] != micro.vpin(b, 3)[1]  # NaN until the window is full


def test_micro_features_are_causal():
    bars = synthetic_bars(800, seed=2)
    full = micro.all_features(bars, 30)
    for k in (200, 650):
        cols = {f: getattr(bars, f).copy() for f in ("open", "high", "low", "close", "buy_usd", "sell_usd")}
        for v in cols.values():
            v[k:] *= np.random.default_rng(k).uniform(0.6, 1.4, len(v) - k)
        np.testing.assert_allclose(micro.all_features(replace(bars, **cols), 30)[:k], full[:k], equal_nan=True)


def test_feature_set_and_config():
    bars = synthetic_bars(500, seed=3)
    assert features(bars).shape[1] == len(NAMES)  # off by default
    X = features(bars, micro_window=30)
    assert feature_names(micro_window=30) == [*NAMES, *micro.NAMES] and X.shape[1] == len(NAMES) + len(micro.NAMES)
    assert micro.NAMES == ["roll", "cs", "kyle", "amihud", "vpin"]
    with pytest.raises(ValueError):
        config.resolve({"micro_window": 101})  # longer than the 100-bar warm-up the embargo assumes
    ds = dataset.build(bars, **config.resolve({"max_bars": 5, "micro_window": 30}))
    assert ds.names[-5:] == micro.NAMES and np.isfinite(ds.X).all()


@needs_ml
def test_training_runs_with_real_microstructure_columns():
    from pradolab.ml import train
    bars = synthetic_bars(3000, signal=1.5, seed=4)
    cfg = config.resolve({**FAST, "micro_window": 20})
    ds, sp = dataset.prepare(bars, cfg)
    cols = ds.X[:, [ds.names.index(n) for n in micro.NAMES]]
    assert np.isfinite(cols).all() and np.all(cols.std(axis=0) > 0)  # real, varying columns, not filler
    out = train.cross_validate(ds, sp, cfg, explain=True)
    assert set(micro.NAMES) <= set(out["importance"]["features"])


def test_all_ml_wave_options_work_together():
    bars = synthetic_bars(3000, seed=9)
    cfg = config.resolve({"max_bars": 5, "ffd_d": 0.4, "micro_window": 30, "sampling": "cusum_vol", "cusum_k": 1.5,
                          "cpcv_groups": 6, "cpcv_k": 2})
    ds = dataset.build(bars, **cfg)
    assert ds.names == [*NAMES, "ffd", *micro.NAMES] == feature_names(0.4, 30) and np.isfinite(ds.X).all()
    assert ds.sampling == "cusum_vol" and 0 < len(ds) < 3000 and cfg["embargo"] > 100
    with pytest.raises(ValueError):
        config.resolve({"cpcv_groups": 12, "cpcv_k": 6, "micro_window": 30})
