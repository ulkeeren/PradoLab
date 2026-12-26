"""How much for each sector (combos/sizing.py, TG-81), and its controls."""
import importlib.util
import json
from collections import ChainMap

import numpy as np
import pytest
from test_classics import cut, market
from test_combos import ready, small  # noqa: F401  (small: the shared small settings)

from pradolab.backtest.hrp import hrp
from pradolab.xs import alloc, lab, strategies
from pradolab.xs.learned import combos, core
from pradolab.xs.learned.combos import sizing, sizing_controls

pytestmark = pytest.mark.skipif(not all(importlib.util.find_spec(k) for k in ("xgboost", "sklearn")),
                                reason="needs requirements-ml.txt")


def made(p, x, **more):
    ctx = ready(p, x, **more)
    score = np.random.default_rng(4).normal(size=(700, 12))[:len(p.day)]
    ctx["sizing", "score"] = np.where(p.universe, score, np.nan)
    ctx["sizing", "interest"] = x["volume"] * 3
    return ctx


@pytest.fixture(scope="module")
def full():
    p, x = market()
    p.symbols[1] = "ETHUSDT"
    return p, x, made(p, x)


def test_the_grid_is_fixed_and_the_controls_are_no_trials():
    labels = [json.dumps([f, sorted(q.items())]) for job in sizing.GRID + sizing_controls.GRID for f, q, _ in job]
    assert len(labels) == len(set(labels)) == 110 + 160 and sum(len(j) for j in sizing.GRID) == 5 * (6 + 4 * 2 * 2)
    assert "sizing_controls" not in combos.MODULES and all(f == "control_sizing" for j in sizing_controls.GRID for f, _, _ in j)


def test_every_sector_has_a_book_of_its_own(full):
    p, _, ctx = full
    m = sizing._member(p)
    assert sizing._names(p) == ["A", "B", "C"] and m.sum() == 12
    t = 620
    for kind in sizing.KINDS:
        w = sizing.book(p, ctx, kind)
        gross, net = np.abs(w[t]) @ m, w[t] @ m
        if kind == "long":
            assert gross == pytest.approx(net) and gross == pytest.approx([1, 1, 1])
        elif kind == "trend":
            alone = p.columns(np.array(p.sector) == "B")
            want = strategies.tsmom(alone, {"r": ctx["r"][:, 4:8]}, 30)
            assert np.allclose(w[t, 4:8], want[t])
        else:
            assert net == pytest.approx([0, 0, 0], abs=1e-12) and gross.max() <= 1 + 1e-9
            assert gross == pytest.approx([1, 1, 1]) or kind == "ml"


def test_what_a_stream_made_and_makes(full):
    p, _, ctx = full
    s, m = sizing.streams(p, ctx, "long"), sizing._member(p)
    w, t = s["w"][0], 610
    assert s["known"][t] == pytest.approx((w[t - 1] * (np.nan_to_num(ctx["r"][t]) - p.funding[t - 1])) @ m)
    assert s["next"][t] == pytest.approx((w[t] * (np.nan_to_num(ctx["R"][t]) - p.funding[t])) @ m)
    assert s["on"][t].all() and not s["on"][80].any()
    alone = np.zeros(p.close.shape)
    alone[:, :4] = w[:, :4]
    r = lab.evaluate(p, alone, start=400, fee_bps=0, slippage_bps=0)
    assert r["net"][t - 400] == pytest.approx(s["next"][t, 0])
    assert sizing.streams(p, ctx, "every")["on"].shape == (700, 12)


def test_the_rules_split_by_the_past_at_the_same_expected_risk(full):
    p, _, ctx = full
    t = [w for w in sizing.weeks(p, ctx) if w > 610][0]
    at, cov, risk = sizing.moments(p, ctx, "long")[t]
    assert at.tolist() == [0, 1, 2] and alloc.risk_contributions(risk, cov) == pytest.approx([1 / 3] * 3)
    a = {s: sizing.split(p, ctx, "long", s) for s in sizing.RULES}
    for s, x in a.items():
        if s != "momentum":
            assert np.sqrt(x[t] @ cov @ x[t] * 365) == pytest.approx(sizing.TARGET)
        assert np.allclose(x[t], x[t + 6]) and not np.allclose(x[t], x[t + 7])
    unit = {s: x[t] / x[t].sum() for s, x in a.items()}
    assert unit["equal"] == pytest.approx([1 / 3] * 3) and unit["equal_risk"] == pytest.approx(risk)
    assert unit["inverse_vol"] * np.sqrt(np.diag(cov)) == pytest.approx([unit["inverse_vol"][0] * np.sqrt(cov[0, 0])] * 3)
    assert unit["hrp"] == pytest.approx(hrp(cov)[0])
    v = {s: u @ cov @ u for s, u in unit.items() if s != "momentum"}
    assert v["min_variance"] <= min(v.values()) * 1.02
    won = np.nan_to_num(sizing.streams(p, ctx, "long")["known"])[t - 27:t + 1].sum(axis=0) > 0
    assert np.allclose(a["momentum"][t], a["equal_risk"][t] * won)


def test_a_forecast_becomes_a_split_within_limits(full):
    p, _, ctx = full
    t = [w for w in sizing.weeks(p, ctx) if w > 610][0]
    at, cov, risk = sizing.moments(p, ctx, "long")[t]
    own = ChainMap({}, ctx)

    def said(use, guess):
        own["sizing", "forecast", "long", sizing.USES[use], 7, "xgb", None] = np.broadcast_to(guess, (700, 3))
        return sizing.split(p, own, "long", use, "xgb", 7)[t]
    x = said("tilt_ratio", [0.1, -3.0, 9.0])
    want = risk * np.array([1, 1 / 3, 5 / 3])
    assert x / x.sum() == pytest.approx(want / want.sum())
    flat, rough = said("vol", [0.0, 0, 0]), said("vol", [0.0, 0, np.log(3)])
    assert flat == pytest.approx(sizing.split(p, ctx, "long", "equal_risk")[t])
    assert rough[2] / rough.sum() < 0.6 * flat[2] / flat.sum()
    assert said("vol_all", [np.log(2)] * 3) == pytest.approx(flat / 2)
    assert np.array_equal(said("tilt_odds", [np.nan, 0, 0]), sizing.split(p, ctx, "long", "equal_risk")[t])


def test_what_is_forecast(full):
    p, _, ctx = full
    s, vol, t = sizing.streams(p, ctx, "trend"), sizing.features(p, ctx, "trend")[1], 610
    x = s["next"][t:t + 7]
    ratio, odds, v = (sizing.target(p, ctx, "trend", a, 7) for a in ("ratio", "odds", "vol"))
    assert ratio[t] == pytest.approx(np.clip(x.sum(axis=0) / (vol[t] * np.sqrt(7)), -3, 3))
    assert odds[t].tolist() == (ratio[t] > ratio[t].mean()).tolist()
    assert v[t] == pytest.approx(np.log(np.sqrt((x ** 2).mean(axis=0)) / vol[t]))
    assert np.isnan(ratio[-7:]).all() and np.isfinite(ratio[-8]).all()


@pytest.mark.parametrize("books,size,model,days", [("long", "vol_all", "xgb", 7), ("trend", "tilt_ratio", "line", 28),
                                                   ("ml", "min_variance", None, None), ("every", "tilt_odds", "xgb", 7),
                                                   ("reversal", "momentum", None, None)])
def test_a_trial_uses_only_the_past(full, books, size, model, days, monkeypatch):
    monkeypatch.setattr(core, "ROUNDS", 20)
    p, x, ctx = full
    a = sizing.weights(p, ChainMap({}, ctx), books, size, model, days)
    k = [w for w in sizing.weeks(p, ctx) if w > core.FIRST + sizing.regimes.daily.EVERY][0] + 1
    q, y = cut(p, x, k)
    q.funding[-1], q.fill[-1] = 9.0, np.nan
    b = sizing.weights(q, made(q, y, known=k - 1, days=len(p.day)), books, size, model, days)
    assert np.abs(b[-1]).sum() > 0 and np.allclose(a[400:k], b[400:], atol=1e-3)
    if model:
        assert not np.allclose(a, sizing.weights(p, ctx, books, "equal_risk"), atol=1e-3)


def test_a_random_map_keeps_the_sizes_and_nothing_else(full):
    p, _, ctx = full
    q = sizing.dealt(p, 3)
    assert sorted(q.sector) == sorted(p.sector) != q.sector != p.sector and q.close is p.close
    own = ChainMap({}, ctx)
    a = sizing.trial(p, own, "long", "equal_risk", seed=3)
    assert a["metrics"]["sharpe"] != sizing.trial(p, own, "long", "equal_risk")["metrics"]["sharpe"]
    assert a["metrics"]["gross"] < sizing.MOST + 0.2


def test_pairs_are_the_same_books():
    trials = [{"family": f, "params": q} for job in sizing.GRID for f, q, _ in job]
    got = sizing.pairs(trials)
    assert len(got) == 21 and all(len(v) == 5 for v in got.values())
    assert all(trials[i]["params"]["books"] == trials[j]["params"]["books"] and trials[j]["params"]["size"] == "equal_risk"
               for v in got.values() for i, j in v)
