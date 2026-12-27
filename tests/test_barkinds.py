"""Other kinds and sizes of bars out of the same fine bars (TG-90)."""
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
from pradolab.backtest.data import DAY_MS
from pradolab.backtest.indicators import rolling_std, sma
from pradolab.ml.labels import triple_barrier
from pradolab.xs import barkinds as K
from pradolab.xs import dollar
from pradolab.xs import sampled as B

D0, GRID = int(np.datetime64("2023-01-01", "ms").astype(np.int64)), dollar.GRIDS["fine"]
NEW = [*K.KINDS[2:], *K.SIZES[1:]]


def fine(seed: int, days: int, lean: float = 0.1) -> dict:
    """Fine bars of equal dollars whose buyers' share wanders; days differ in their number of trades."""
    r, n = np.random.default_rng(seed), days * GRID
    t = D0 + np.repeat(np.arange(days), GRID) * DAY_MS + np.sort(r.integers(0, DAY_MS, (days, GRID)), axis=1).ravel()
    close = 100 * np.exp(np.cumsum(r.normal(0, 1e-3, n)))
    start, usd = np.r_[100, close[:-1]], r.uniform(0.9e4, 1.1e4, n)
    part, trades = np.clip(0.5 + lean * r.normal(0, 1, n), 0, 1), r.poisson(np.repeat(r.uniform(20, 80, days), GRID)) + 1
    return {"t_open": np.r_[D0, t[:-1]], "t_close": t, "open": start, "high": np.maximum(start, close) * 1.0001, "low": np.minimum(start, close) * 0.9999,
            "close": close, "usd": usd, "buy": usd * part, "n": trades, "n_buy": r.binomial(trades, part)}


def by_hand(x: dict, kind: str, first=None) -> list[int]:
    """The last fine bar of each bar: the rules of dollar.informed once more, one fine bar after the other. `first`: the bars of the first cut."""
    unit, _, rule = kind.partition("_")
    move = np.log(x["close"] / np.r_[x["open"][0], x["close"][:-1]])
    whole = {"tick": x["n"], "volume": x["usd"] / x["close"], "dollar": x["usd"], "price": 0 * move}[unit].astype(float)
    buy = {"tick": x["n_buy"], "volume": x["buy"] / x["close"], "dollar": x["buy"], "price": move / 2}[unit].astype(float)
    day, k = (x["t_close"] - D0) // DAY_MS, GRID // 25
    pieces = [(day[a + k - 1], whole[a:a + k].sum(), buy[a:a + k].sum()) for a in range(0, len(day) - k + 1, k)]
    out, up, down, done, way = [], 0.0, 0.0, 0.0, [0.0]
    for d in range(day[-1] + 1):
        if d < dollar.MIN_DAYS:
            continue
        before = range(max(d - dollar.DAYS, 0), d)
        w, b = (np.array([p[i] for p in pieces if p[0] in before]) for i in (1, 2))
        size = {"": sum(whole[day == e].sum() for e in before) / len(before) / 25, "imbalance": np.sqrt(np.mean((2 * b - w) ** 2)),
                "run": np.mean(np.maximum(b, w - b))}["imbalance" if rule in ("range", "cusum") else rule]
        counts = [] if first is None else [c for c in (sum(day[i] == e for i in first) for e in before) if c]
        if len(counts) >= dollar.MIN_DAYS:
            size *= np.mean(counts) / 25 if rule == "run" else np.sqrt(np.mean(counts) / 25)
        for i in np.flatnonzero(day == d):
            if rule in ("range", "cusum"):  # the way since the last bar's close, each day in that day's steps
                way.append(way[-1] + move[i] / size)
                if (abs(way[-1]) if rule == "range" else max(way[-1] - min(way), max(way) - way[-1])) >= 1:
                    out.append(i)
                    way = [0.0]
                continue
            if not rule:
                was, done = done, done + whole[i] / size
                close = int(done) > int(was)
            else:
                up, down = up + buy[i] / size, down + (whole[i] - buy[i]) / size
                close = abs(up - down) >= 1 if rule == "imbalance" else max(up, down) >= 1
            if close:
                out.append(i)
                up = down = 0.0
    return out


@pytest.mark.parametrize("kind", dollar.INFORMED)
def test_other_bars_close_where_their_rule_says(kind):
    x = fine(1, 40)
    got, last = dollar.informed(x, kind, GRID), by_hand(x, kind)
    last = by_hand(x, kind, last) if "_" in kind else last
    np.testing.assert_array_equal(got["t_close"], x["t_close"][last])
    assert got["usd"][1:] == pytest.approx([x["usd"][a + 1:b + 1].sum() for a, b in zip(last[:-1], last[1:])])
    assert 15 < len(last) / 35 < 35  # a random flow: about 25 a day
    later = {c: v.copy() for c, v in x.items()}
    k = x["t_close"] >= D0 + 30 * DAY_MS
    later["buy"][k], later["n_buy"][k], later["n"][k], later["usd"][k] = later["usd"][k] * 3, later["n"][k] * 5, later["n"][k] * 5, later["usd"][k] * 3
    a = dollar.informed(later, kind, GRID)["t_close"]
    np.testing.assert_array_equal(a[a < D0 + 30 * DAY_MS], got["t_close"][got["t_close"] < D0 + 30 * DAY_MS])  # knows no later day


def test_long_windows_and_blocks_are_the_plain_ones():
    r = np.r_[np.nan, np.random.default_rng(0).normal(0, 1e-3, 30_000)]
    close = 100 * np.exp(np.cumsum(np.nan_to_num(r)))
    for n in (100, 2000):
        np.testing.assert_allclose(B.std_of(r, n), rolling_std(r, n), rtol=1e-9)
        np.testing.assert_allclose(B.mean_of(r, n), sma(r, n), atol=1e-15)
    np.testing.assert_array_equal(B.blocks(lambda s: rolling_std(r[s], 100), len(r), 100, 7000), rolling_std(r, 100))
    assert np.isnan(B.mean_of(r[:50], 2000)).all()
    sigma = B.std_of(r, 2000)
    y, t1, _, ret = triple_barrier(close, np.where(sigma > 0, sigma, np.nan), max_bars=500)  # 4,000 rows a block
    for got, want in zip(B.barriers(close, sigma, 500), (y, t1, ret)):
        np.testing.assert_array_equal(got, want)


def store(root, days, change=None):
    os.makedirs(root / "xs")
    names = ["BTCUSDT", "AUSDT", "XAUUSDT"]
    for folder in ("fine", "dollar"):
        os.makedirs(root / "bars" / folder / dollar.HISTORY)
        with pq.ParquetWriter(root / "bars" / folder / dollar.HISTORY / "2023-01.parquet", dollar.SCHEMA) as w:
            for i, s in enumerate(sorted(names)):
                x = fine(i, days)
                if change is not None:
                    k = x["t_close"] >= change
                    for c in ("open", "high", "low", "close"):
                        x[c][k] *= 1 + 0.3 * np.sin(np.arange(k.sum()) / 50)
                    x["buy"][k] *= 0.1
                x["usd"], x["buy"] = x["usd"] * (i + 1), x["buy"] * (i + 1)
                w.write_table(pa.table({"symbol": [s] * len(x["close"]), **x}, schema=dollar.SCHEMA))
    (root / "bars" / "dollar" / "kinds.json").write_text(json.dumps({"XAUUSDT": "COMMODITY"}))
    np.savez(root / "xs" / "panel-x-top50.npz", day=D0 + np.arange(days) * DAY_MS, symbols=np.array(names[:2]), universe=np.ones((days, 2), bool))


def test_no_kind_or_size_knows_what_comes_later(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "FIRST", D0 + 30 * DAY_MS)
    cut, worlds = D0 + 60 * DAY_MS, []
    for name, change in (("a", None), ("b", cut)):
        store(tmp_path / name, 75, change)
        worlds.append(B.World(tmp_path / name, folder="fine"))
    for p in NEW:
        a, b = (B.Rows(w, p["bars"], p["per_day"], p["horizon"]) for w in worlds)
        i, j = a.at < cut, b.at < cut
        assert i.sum() > 3 * 30 * p["per_day"] and (a.at[i] == b.at[j]).all()
        np.testing.assert_array_equal(a.X[i], b.X[j])
        known = a.ok[i] & (a.end[i] < cut)
        assert known.sum() > 1000
        np.testing.assert_array_equal(a.y[i][known], b.y[j][known])
        bars = np.bincount((a.at[a.j == 0] - D0) // DAY_MS)[10:-1]
        assert bars.mean() == pytest.approx(p["per_day"], rel=0.35), p
        assert ("long_ret_20" in a.names) == (p["per_day"] > 25)


def test_a_study_goes_on_where_it_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "FIRST", D0 + 40 * DAY_MS)
    monkeypatch.setattr(K, "COINS", 1)
    store(tmp_path, 60)
    assert K.largest(tmp_path) == ["BTCUSDT", "XAUUSDT"]
    todo, out = [K.SIZES[0], K.KINDS[1], K.SIZES[1]], tmp_path / "out"
    K.run(tmp_path, out, todo[:1])
    first = (out / "nets.npz").stat().st_mtime_ns
    assert len(K.run(tmp_path, out, todo[:1])["trials"]) == 1 and (out / "nets.npz").stat().st_mtime_ns == first
    got = K.run(tmp_path, out, todo)
    assert [t["params"] for t in got["trials"]] == todo and got["trials"][2]["rows"] > 3 * got["trials"][0]["rows"]
    with np.load(out / "nets.npz") as z:
        assert set(z) == {"day", *(f"{i}|{b}|{k}" for i in range(3) for b in ("coins", "other markets") for k in ("net", "before_costs"))}
        assert all(len(z[k]) == len(z["day"]) for k in z)
    assert all(0.4 < t["skill"]["auc"] < 0.6 for t in got["trials"])
