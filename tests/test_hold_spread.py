"""research/hold_spread.py: in on a strong forecast only, out on a weak one, and what is strong is known from the past."""
import json

import numpy as np
import pytest

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
from pradolab.backtest.data import DAY_MS
from research import hold_spread as H
from test_sampled import D0, world


def rows_of(f, share=None):
    """One instrument, a row every 6 hours, its price 100 + the number of the row."""
    n = len(f)
    w = type("W", (), {"day": D0 + np.arange(n) * DAY_MS, "share": np.full((n, 1), 0.5) if share is None else share})
    at = D0 + np.arange(n) * DAY_MS // 4
    return type("R", (), {"at": at, "j": np.zeros(n, int), "ok": np.isfinite(f), "of": {0: slice(0, n)}, "world": w, "filled": at + 1,
                          "price": 100.0 + np.arange(n)})


def spans(b) -> list:
    return [(int(a - 100), int(z - 100), int(s)) for a, z, s in zip(b["p_in"], b["p_out"], b["side"])]


def test_in_when_strong_and_out_when_weak(monkeypatch):
    monkeypatch.setattr(H.sampled, "FIRST", D0)
    f = np.array([0.1, 0.5, 0.3, 0.2, 0.05, 0.3, 0.5, -0.6, -0.2, 0.0, 0.5, 0.5, np.nan, 0.2, 0.6, 0.6])
    enter = np.where(np.abs(f) > 0.4, np.sign(f), 0.0)
    rows, least = rows_of(f), np.full(len(f), 0.1)
    b = H.held(rows, enter, f, least)
    # 0.3 alone does not open anything; the strong short closes the long and opens at once; an unknown forecast closes; the last row too
    assert spans(b) == [(1, 4, 1), (6, 7, 1), (7, 9, -1), (10, 12, 1), (14, 15, 1)]
    assert (b["w"] == 0.5).all() and (b["fees"] == 2 * H.sampled.PER_SIDE).all()
    assert spans(H.held(rows, enter, f, np.full(len(f), 0.4)))[0] == (1, 2, 1)  # one threshold: out at once
    assert spans(H.held(rows, enter, f, np.zeros(len(f))))[:2] == [(1, 7, 1), (7, 10, -1)]  # until the forecast changes sides
    share = np.full((len(f), 1), 0.5)
    share[1:] = 0  # out of the universe after a day: out, and nothing new
    assert spans(H.held(rows_of(f, share), enter, f, np.zeros(len(f)))) == [(1, 4, 1)]


def test_what_is_strong_is_known_from_the_past():
    n = 4 * 200
    f = np.random.default_rng(0).uniform(-1, 1, n)
    rows = rows_of(f)
    a = H.levels(rows, f, np.ones(n, bool), [0.1, 0.2, 0.5])
    assert np.isnan(a[:H.MIN_DAYS]).all() and np.isfinite(a[H.MIN_DAYS:200]).all()
    d = 150
    assert a[d, 0] == np.quantile(np.abs(f[4 * (d - H.WINDOW):4 * d]), 0.8)  # the strongest 10% of each side are 20% of all
    assert a[d, 0] == pytest.approx(0.8, abs=0.06) and a[d, 1] == pytest.approx(0.6, abs=0.06) and a[d, 2] == 0
    f[4 * d:] *= 9  # what comes later changes nothing before
    assert np.array_equal(H.levels(rows, f, np.ones(n, bool), [0.1, 0.2, 0.5])[:d + 1], a[:d + 1], equal_nan=True)


def test_the_study_trains_once_and_judges_both_books(tmp_path, monkeypatch):
    world(tmp_path, monkeypatch, signal=1.0)
    monkeypatch.setattr(H.sampled, "EVERY", 60 * DAY_MS)
    monkeypatch.setitem(H.sampled.core.XGB, "min_child_weight", 5)
    go = lambda out: H.run(str(tmp_path), str(tmp_path / out), str(tmp_path / "cache"), "cpu", horizons=(25,))  # noqa: E731
    got = go("one")
    assert set(got) == {"coins", "other markets"} and {"all", "passes", *H.SPREADS} == set(got["coins"])
    trials = json.loads((tmp_path / "one" / "trials.json").read_text())
    assert len(trials) == 2 * 2 * 6 and sum("gain" in t for t in trials) == 12
    coins = {t["rule"]: t for t in trials if t["book"] == "coins" and t["model"] == "line"}
    assert all(t["sharpe"] > 1 for t in coins.values())  # a signal that is there is found by every rule
    assert coins["10/10"]["turnover_per_year"] > coins["10/20"]["turnover_per_year"] > coins["10/50"]["turnover_per_year"] > 0
    assert coins["10/50"]["days_held"] > coins["10/20"]["days_held"] and coins["10/50"]["gross"] > coins["10/20"]["gross"]
    with np.load(tmp_path / "one" / "nets.npz") as z:
        assert z["coins|25|line|today|day"][0] == H.sampled.FIRST + (H.MIN_DAYS + 1) * DAY_MS  # all rules from the same day on
        assert np.allclose(z["coins|25|line|10/20|net"], z["coins|25|line|10/20|before_costs"] - z["coins|25|line|10/20|fees"])
    monkeypatch.setattr(H.sampled, "walk", None)  # the second time the forecasts come from the folder
    assert go("two") == got
