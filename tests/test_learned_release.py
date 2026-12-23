"""The pooled release model (TG-67): what it is shown, what it learned from, what it trades."""
import importlib.util

import numpy as np
import pytest
from test_classics import context, market

from pradolab.xs import release
from pradolab.xs.learned import core
from pradolab.xs.learned import release as learned
from pradolab.xs.panel import DAY_MS
from pradolab.xs.release import AFTER, AT, COINS, LAGS, Releases

boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")
R = 130


@pytest.fixture(scope="module")
def world():
    p, x = market()
    return p, context(p, x)


def releases(p, seed=0, tail=None, drift=None):
    """R random releases, five days apart; `tail` redraws everything of the releases from that one on."""
    rng, new = np.random.default_rng(seed), np.random.default_rng(99)

    def draw(*shape, scale=0.01):
        out = rng.normal(0, scale, (R, *shape))
        if tail is not None:
            out[tail:] = new.normal(0, scale, (R - tail, *shape))
        return out

    row = 40 + 5 * np.arange(R)
    kinds = [("CPI",), ("NFP",), ("PCE", "GDP"), ("FOMC",)]
    z = draw(scale=1.0)
    info = [{"kinds": list(kinds[i % 4]), "z": {"cpi_mm": v, "core_cpi_mm": -v} if i % 4 == 0 else {},
             "rate_change": None, "surprise": {"cpi_mm": v / 10} if i % 4 == 0 else {}, "score": v}
            for i, v in enumerate(z)]
    quote = 100 * np.exp(np.cumsum(draw(COINS, len(AT), 3), axis=2))
    if drift is not None:  # the hour after the entry follows the score
        quote[:, :, AT.index(60_300 + 3_600_000)] = quote[:, :, AT.index(60_300)] * np.exp(drift * z)[:, None, None]
    quote[..., 1:] = quote[..., :1]  # no spread
    return Releases(p.day[row] + 13 * 3_600_000, info, np.array([p.symbols[:COINS]] * R), row, quote,
                    np.abs(draw(COINS, len(LAGS), 2)), 100 * np.exp(draw(COINS, AFTER + 1)), draw(COINS, 4), draw(2, 3))


@pytest.mark.parametrize("lag", LAGS)
def test_the_inputs_are_known_at_the_decision(world, lag):
    p, ctx = world
    x = releases(p)
    X, names = learned.matrix(x, p, ctx, lag)
    assert X.shape == (R, COINS, len(names)) and len(set(names)) == len(names)
    empty = [n for i, n in enumerate(names) if not np.isfinite(X[:, :, i]).any()]
    assert sorted(empty) == sorted(["rate_change"] + [f"{a}_{b}" for a in ("z", "surprise") for b in
                                    ("pce_mm", "core_pce_mm", "payrolls", "unemployment", "gdp")]
                                   + ["surprise_core_cpi_mm"])
    later = [i for i, t in enumerate(AT) if t > lag * 1000 - release.ORDER_MS]
    x.quote[:, :, later] = 7.0
    x.opens[:, :, lag // 60 + 1:] = 7.0
    x.flow[:, :, LAGS.index(lag) + 1:] = 7.0
    assert np.array_equal(learned.matrix(x, p, ctx, lag)[0], X, equal_nan=True)


def test_the_daily_inputs_are_those_of_the_midnight_before(world):
    p, ctx = world
    x = releases(p)
    X, names = learned.matrix(x, p, ctx, 60)
    t = x.row[80]
    assert x.ts[80] - p.day[t] < DAY_MS
    assert X[80, 4, names.index("ret_30")] == pytest.approx(np.log(p.close[t, 4] / p.close[t - 30, 4]), rel=1e-4)
    assert X[80, 4, names.index("funding_1")] == pytest.approx(p.funding[t - 1, 4], rel=1e-4)


def test_without_the_number_the_model_cannot_see_it(world):
    p, ctx = world
    x = releases(p)
    X, names = learned.matrix(x, p, ctx, 60, number=False)
    assert not [n for n in names if n[:2] == "z_" or n.startswith("surprise") or n in ("score", "agree", "rate_change")]
    for e in x.info:
        e["score"], e["z"], e["surprise"], e["rate_change"] = 9.0, {"cpi_mm": 9.0}, {"cpi_mm": 9.0}, 9.0
    assert np.array_equal(learned.matrix(x, p, ctx, 60, number=False)[0], X, equal_nan=True)


def test_headline_and_core_agree_or_not():
    said = lambda **z: learned.number_features(  # noqa: E731
        {"z": z, "surprise": {}, "score": 0.0, "rate_change": -0.25})
    assert said(cpi_mm=1.0, core_cpi_mm=-2.0)["agree"] == -1 and said(pce_mm=-1.0, core_pce_mm=-2.0)["agree"] == 1
    assert np.isnan(said(payrolls=1.0)["agree"]) and said()["rate_change"] == -0.25


MODELS = ["ridge", pytest.param("xgb", marks=boosted)]


@pytest.mark.parametrize("model", MODELS)
def test_a_forecast_does_not_change_when_later_releases_do(world, model):
    p, ctx = world
    k = learned.FIRST + 2 * learned.EVERY + 5
    a, b = (learned.forecasts(p, {**ctx, "release": releases(p, tail=t)}, model, 60, True) for t in (None, k))
    assert np.isnan(a[:learned.FIRST]).all() and np.isfinite(a[learned.FIRST:]).all()
    assert np.array_equal(a[:k], b[:k], equal_nan=True) and not np.array_equal(a[k:], b[k:])


@pytest.mark.parametrize("model", MODELS)
def test_the_model_finds_a_real_reaction_and_trades_it(world, model):
    p, ctx = world
    ctx = {**ctx, "release": releases(p, drift=0.01), "start": 0, "cost": {}}
    r = learned.trade(p, ctx, model, 60, True)
    assert r["metrics"]["net_bps"] > 0 and r["metrics"]["win_rate"] > 0.6 and r["gross"].max() <= 1
    guess, y = ctx[("release_forecast", model, 60, True)]
    ok = np.isfinite(guess)
    assert np.corrcoef(guess[ok], y[ok])[0, 1] > 0.5


def test_only_a_forecast_above_the_costs_is_traded():
    assert [learned.decide(g, 0.0014) for g in (0.002, 0.001, -0.002, np.nan)] == [1, 0, -1, 0]


def test_core_is_used_as_it_is():
    assert (core.XGB["max_depth"], core.ROUNDS) == (4, 200)
