"""research/worst_day.py: the day ahead is the one a trade would see, and only a real hint beats the line."""
import numpy as np
import pytest

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
import test_sampled as S
from pradolab.xs import dollar
from research import worst_day as W

PLAIN = S.fine


def told(seed: int, days: int = S.DAYS, signal: float = 0.0) -> dict:
    """Ten days wild, ten days calm; with `signal` the buyers' share says two days ahead which."""
    x = PLAIN(seed, days)
    n, r = len(x["close"]), np.random.default_rng(seed + 50)
    wild = np.repeat(r.random(n // 2000 + 2) < 0.5, 2000)
    close = 100 * np.exp(np.cumsum(r.normal(0, 1, n) * np.where(wild[:n], 4e-3, 1e-3)))
    start = np.r_[100, close[:-1]]
    share = 0.5 + 0.2 * np.where(wild[2 * dollar.PER_DAY:][:n], 1, -1) * (signal > 0) + r.normal(0, 0.05, n)
    return x | {"open": start, "close": close, "high": np.maximum(start, close) * 1.0002, "low": np.minimum(start, close) * 0.9998, "buy": x["usd"] * share}


def test_the_day_ahead_is_what_a_trade_would_see_and_ends_before_it_teaches(tmp_path, monkeypatch):
    w, x = S.world(tmp_path, monkeypatch)
    rows = W.sampled.Rows(w, "dollar", horizon=W.AHEAD)
    W.ahead(rows)
    for j, s in list(rows.of.items())[:3]:
        f, k = x[w.names[j]], np.flatnonzero(rows.ok[s])[7]
        step = dollar.PER_DAY // W.sampled.PER_DAY
        assert k > 0 and np.isnan(rows.z[s][-W.AHEAD:]).all() and not rows.ok[s][-W.AHEAD:].any()
        a = np.searchsorted(f["t_close"], rows.at[s][k], "right")
        b = a + W.AHEAD * step
        assert np.isclose(rows.z[s][k] * rows.unit[s][k], np.log(f["close"][b] / f["close"][a])) and rows.end[s][k] == f["t_close"][b]


def test_it_beats_the_line_only_where_something_tells_the_size_of_the_days_to_come(tmp_path, monkeypatch):
    found = {}
    for name, signal in (("noise", 0.0), ("told", 1.0)):
        monkeypatch.setattr(S, "fine", (lambda seed, days, _: told(seed, days, 1.0)) if signal else PLAIN)
        S.world(tmp_path / name, monkeypatch)
        found[name] = W.run(str(tmp_path / name), str(tmp_path / name / "out"), "cpu")
    assert all(0.03 < r[m]["beyond"] < 0.08 for r in found["noise"] for m in ("normal", "scaled", "all") if r["group"] == "coins")
    assert not any(r[m]["passes"] for r in found["noise"] for m in ("vol", "all"))
    for r in found["told"]:
        if r["group"] == "coins":
            assert r["all"]["passes"] and r["all"]["gain"] > 0.05 and r["all"]["loss"] < r["vol"]["loss"]
    W.show(found["told"])
