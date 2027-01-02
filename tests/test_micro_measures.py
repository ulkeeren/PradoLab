"""research/micro_measures.py: the measures are the paper's, nothing looks ahead, and noise alone makes "signs" that can be forecast."""
import json

import numpy as np
import pytest

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
pytest.importorskip("sklearn")
import test_sampled as S
from scipy import stats

from pradolab.xs import dollar
from research import micro_measures as M


def bars(n=1200, seed=0):
    return dollar.merge(S.fine(seed, n * 4 // dollar.PER_DAY + 1), 4)


def test_measures_and_statistics_are_those_of_the_window_and_know_nothing_later():
    b, w, t = bars(), 50, 700
    r = np.diff(np.log(b["close"]))[t - w:t]  # the returns of bars t - w + 1 .. t
    before, flow, usd = np.diff(np.log(b["close"]))[t - w - 1:t - 1], (2 * b["buy"] - b["usd"])[t - w + 1:t + 1], b["usd"][t - w + 1:t + 1]
    m, s = M.measures(b, w), M.statistics(b, w)
    assert np.isclose(m["roll"][t], 2 * np.sqrt(abs(np.cov(r, before, bias=True)[0, 1]))) and np.isclose(m["roll_impact"][t], m["roll"][t] / b["usd"][t])
    assert np.isclose(m["kyle"][t], r.sum() / flow.sum()) and np.isclose(m["amihud"][t], np.mean(abs(r) / usd)) and np.isclose(m["vpin"][t], np.mean(abs(flow) / usd))
    assert np.isclose(s["kurtosis"][t], stats.kurtosis(r, fisher=False)) and np.isclose(s["skewness"][t], abs(stats.skew(r)))
    assert np.isclose(s["jarque_bera"][t], stats.jarque_bera(r).statistic) and s["volatility"][t] > 0 and (s["spread"][w + 1:] >= 0).all()
    later = {k: np.r_[v[:t + 1], v[t + 1:] * 1.5] for k, v in b.items()}
    for old, new in ((m, M.measures(later, w)), (s, M.statistics(later, w))):
        for k in old:
            a, c = old[k][w + 2:t + 1], new[k][w + 2:t + 1]
            assert np.allclose(a / a[-1], c / c[-1])  # one scale for the whole series


def test_no_row_near_the_test_stretch_teaches():
    at = np.arange(0, 20000, 25)
    seen = np.zeros(len(at), int)
    for learn, test in M.folds(at, 300):
        seen[test] += 1
        assert min(abs(at[learn][:, None] - at[test][None]).min(axis=1)) > 300
    assert (seen == 1).all()


def test_in_pure_noise_the_level_alone_forecasts_the_sign_and_the_measures_add_nothing():
    b = bars(30000)
    w, v = 50, M.statistics(b, 50)["kurtosis"]
    later, at = np.r_[v[M.AHEAD:], np.full(M.AHEAD, np.nan)], np.arange(100, 29000, 25)
    X = np.column_stack([*M.measures(b, w).values(), np.random.default_rng(1).normal(size=len(v))])
    got = {m: r.mean() for m, r in M.signs_of(X[at], v[at], later[at], at, w, np.random.default_rng(0))["right"].items()}
    assert got["falls"] > 0.7 and got["level"] > 0.7 and abs(got["both"] - got["level"]) < 0.02 and got["both"] < got["falls"] + 0.01
    assert got["measures"] < got["level"] - 0.03


def test_the_next_day_is_what_comes_after_the_bar(tmp_path, monkeypatch):
    w, x = S.world(tmp_path, monkeypatch)
    rows = M.day_rows(w)
    j, s = next(iter(rows.of.items()))
    f, i = x[w.names[j]], 6000
    a = np.searchsorted(f["t_close"], rows.at[s][i], "right") - 1
    move = np.diff(np.log(f["close"]))[a:a + M.DAY * 8]
    assert np.isclose(rows.y[s][i] * rows.sigma2[s][i], (move ** 2).sum()) and rows.end[s][i] == f["t_close"][a + M.DAY * 8]
    assert not rows.ok[s][-M.DAY:].any() and np.isfinite(rows.X[s][i]).all()


def test_noise_passes_nowhere_and_the_parts_run(tmp_path, monkeypatch):
    S.world(tmp_path, monkeypatch)
    monkeypatch.setattr(M, "MIN_DAYS", 100)
    coins, others = M.largest(str(tmp_path))
    assert set(coins) == set(S.COINS) and others == ["XAUUSDT"]
    groups = {"coins": coins, "others": others}
    found = M.day(str(tmp_path), str(tmp_path), groups)
    assert len(found) == 4 and not any(r["passes"] for r in found)
    M.show_day(found)
    got = M.trade(str(tmp_path), str(tmp_path), groups)
    assert len(got["trials"]) == 8 and not got["result"]["coins"]["passes"]
    M.show_trade(got)
    found = M.signs(str(tmp_path), str(tmp_path), {"coins": ["C01USDT"]})
    assert len(found) == 12 and len(json.loads((tmp_path / "signs.json").read_text())) == 12
    assert min(v for r in found for v in r["mdi"].values()) > 0.05  # in sample every measure gets its share, as in the paper; also those of 1e-10
    M.show_signs(found)
