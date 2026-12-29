"""research/chain_models.py: the chain's numbers reach a bar only once they are known, and only the bars of its own coins."""
import json

import numpy as np
import pytest

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
from pradolab.backtest.data import DAY_MS, HOUR_MS
from pradolab.xs import chain
from research import chain_models as C
from test_sampled import D0, world


def blocks(days: int, seed: int = 0) -> dict:
    r = np.random.default_rng(seed)
    x = {"day": D0 // DAY_MS - 200 + np.arange(days), "blocks": np.full(days, 100), "txs": r.uniform(1e5, 2e5, days), "used": r.uniform(1, 2, days) * 1e9,
         "room": np.full(days, 4e9), "burned": r.uniform(1, 2, days) * 1e18}
    return x


def test_a_day_is_known_only_after_its_end(monkeypatch):
    x = blocks(400)
    monkeypatch.setattr(chain, "days", lambda root, name: x)
    when, t = C.table("", "eth")
    assert (when == (x["day"] + 1) * DAY_MS + 5 * HOUR_MS).all()
    i = 250
    assert t[i, 0] == pytest.approx(np.log(x["txs"][i] / x["txs"][i - 29:i + 1].mean()))
    assert t[i, 1] == pytest.approx(np.log(x["txs"][i - 6:i + 1].mean() / x["txs"][i - 89:i + 1].mean()))
    later = {k: v.copy() for k, v in x.items()}
    later["txs"][i + 1:] *= 9  # what comes later changes nothing before
    monkeypatch.setattr(chain, "days", lambda root, name: later)
    assert np.array_equal(C.table("", "eth")[1][:i + 1], t[:i + 1], equal_nan=True)
    assert np.isnan(t[:, C.NAMES.index("moved_7")]).all() and np.isnan(t[:29, 0]).all()


def test_bars_get_their_own_chain_and_controls_another_time():
    n, day = 900, D0 // DAY_MS
    when = (day + np.arange(n) + 1) * DAY_MS + 5 * HOUR_MS
    x = np.repeat(np.arange(n, dtype=float)[:, None], len(C.NAMES), axis=1)
    at = np.array([(day + 500) * DAY_MS + 4 * HOUR_MS, (day + 500) * DAY_MS + 5 * HOUR_MS, (day + n + 40) * DAY_MS])
    w = type("W", (), {"day": (day + np.arange(n + 60)) * DAY_MS, "mark": np.ones((n + 60, 2))})
    rows = type("R", (), {"at": np.r_[at, at], "of": {0: slice(0, 3), 1: slice(3, 6)}, "world": w})
    got = C.chain_inputs(rows, {"eth": (when, x)}, {0: "eth"})
    assert got[:2, 0].tolist() == [498, 499] and np.isnan(got[2]).all()  # five hours after midnight; too old
    assert np.isnan(got[3:]).all()  # a coin of no chain
    assert got[1, -1] == -499  # the price did not move
    turned = C.chain_inputs(rows, {"eth": (when, x)}, {0: "eth"}, np.random.default_rng(0))
    assert 365 <= abs(turned[1, 0] - 499) and turned[1, 0] - turned[0, 0] == 1


def test_a_chain_that_leads_the_price_is_found(tmp_path, monkeypatch):
    world(tmp_path, monkeypatch, days=300)
    names = ["BTCUSDT", "C00USDT", "C01USDT"]
    monkeypatch.setattr(C, "CHAINS", {"one": "eth"})
    real = C.sampled.World(str(tmp_path), names)
    when = (D0 // DAY_MS + np.arange(-600, 340) + 1) * DAY_MS + 5 * HOUR_MS

    def told(ahead):  # the chain knows the move of the coming day, or nothing
        x = np.random.default_rng(1).normal(size=(len(when), len(C.NAMES)))
        if ahead:
            t = np.clip(np.searchsorted(real.day, when), 0, len(real.day) - 2)
            x[:, 0] = np.nan_to_num(np.log(real.mark[t + 1, 0] / real.mark[t, 0]) / 0.02)
        return lambda root, name: (when, x)
    monkeypatch.setattr(C.sampled, "FIRST", D0 + 150 * DAY_MS)
    monkeypatch.setattr(C.sampled, "EVERY", 50 * DAY_MS)
    monkeypatch.setitem(C.sampled.core.XGB, "min_child_weight", 5)
    got = {}
    for ahead in (True, False):
        monkeypatch.setattr(C, "table", told(ahead))
        C.run(str(tmp_path), str(tmp_path / f"out{ahead}"), ["three"], "cpu", symbols=names, horizons=(25,), controls=2)
        got[ahead] = json.loads((tmp_path / f"out{ahead}" / "trials.json").read_text())
    assert [t["inputs"] for t in got[True]] == ["plain", "chain"] * 2
    for pair in (1, 3):  # the trees and the line
        assert got[True][pair]["gain_auc"] > got[False][pair]["gain_auc"] + 0.01


def test_holm_and_the_bootstrap():
    assert C.holm(np.array([0.01, 0.04, 0.03])).tolist() == pytest.approx([0.03, 0.06, 0.06])
    r = np.random.default_rng(0)
    a = r.normal(0, 0.01, (2000, 2))
    gain, draws = C.bootstrap(a, a + np.array([0.0, 0.002]))
    assert gain[0] == 0 and gain[1] > 2 and C.p_of(draws).tolist() == [1, 1 / C.DRAWS]
    assert C.p_of(np.full((50, 1), np.nan)).tolist() == [1]  # no trade, no proof
