"""The models on dollar bars and on hourly bars of the same trades (TG-85)."""
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
from pradolab.backtest.data import DAY_MS, HOUR_MS
from pradolab.xs import dollar
from pradolab.xs import sampled as B

D0, DAYS = int(np.datetime64("2023-01-01", "ms").astype(np.int64)), 330
COINS = ["BTCUSDT", *(f"C{i:02d}USDT" for i in range(11))]
NAMES = [*COINS, "XAUUSDT"]


MAPS = {"crypto": {**{f"C{i:02d}": "even" if i % 2 == 0 else "odd" for i in range(11)}, "BTC": "alone"}, "tradfi": {"XAU": "metal"},
        "chains": {"BTC": "one", "C00": "one", "C01": "one"}}


def fine(seed: int, days: int = DAYS, signal: float = 0.0) -> dict:
    """Fine bars with a wild and a quiet half of each day. With `signal` the buyers' share leads the next bars' moves."""
    r, n = np.random.default_rng(seed), days * dollar.PER_DAY
    when = np.sort(np.where(r.random(n) < 0.7, r.uniform(0.5, 1, n), r.uniform(0, 0.5, n)) + np.repeat(np.arange(days), dollar.PER_DAY))
    t = D0 + (np.sort(when) * DAY_MS).astype(np.int64)
    lean = np.repeat(r.normal(0, 1, n // 100 + 1), 100)[:n]  # lasts half a day
    move = r.normal(0, 2e-3, n) + signal * np.r_[np.zeros(8), lean[:-8]] * 2e-3
    close = 100 * np.exp(np.cumsum(move))
    start = np.r_[100, close[:-1]]
    usd = np.full(n, 1e4)
    return {"t_open": np.r_[t[0] - 1000, t[:-1] + 1], "t_close": t, "open": start, "high": np.maximum(start, close) * 1.0002,
            "low": np.minimum(start, close) * 0.9998, "close": close, "usd": usd, "buy": usd * (0.5 + 0.1 * np.clip(lean, -3, 3)),
            "n": np.full(n, 50), "n_buy": np.full(n, 25)}


def world(root, monkeypatch, signal=0.0, days=DAYS):
    monkeypatch.setattr(B.sectors, "load", lambda name: {"excluded": [], "asset": MAPS[name]})
    monkeypatch.setattr(B, "FIRST", D0 + 200 * DAY_MS)
    folder = root / "bars" / "dollar" / dollar.HISTORY
    os.makedirs(folder)
    os.makedirs(root / "xs")
    x = {s: fine(i, days, signal) for i, s in enumerate(NAMES)}
    with pq.ParquetWriter(folder / "2023-01.parquet", dollar.SCHEMA) as w:
        for s in sorted(x):
            w.write_table(pa.table({"symbol": [s] * len(x[s]["close"]), **x[s]}, schema=dollar.SCHEMA))
    (root / "bars" / "dollar" / "kinds.json").write_text(json.dumps({"XAUUSDT": "COMMODITY"}))
    day = D0 + np.arange(days) * DAY_MS
    inside = np.ones((days, len(COINS)), bool)
    inside[250:, 3] = False
    np.savez(root / "xs" / "panel-x-top50.npz", day=day, symbols=np.array(COINS), universe=inside)
    return B.World(root), x


def test_a_forecast_knows_nothing_of_what_comes_later(tmp_path, monkeypatch):
    """All prices after a day change: every input, label known by then, forecast, bet and daily return before it stays."""
    a, cut = {}, D0 + 280 * DAY_MS
    for later in (False, True):
        root = tmp_path / str(later)
        w, _ = world(root, monkeypatch)
        if later:
            load = dollar.load

            def changed(root, symbols=None, **kw):
                out = load(root, symbols, **kw)
                for x in out.values():
                    k = x["t_close"] >= cut
                    for c in ("open", "high", "low", "close"):
                        x[c][k] = x[c][k] * (1 + 0.3 * np.sin(np.arange(k.sum())))
                    x["buy"][k] *= 0.1
                return out
            monkeypatch.setattr(dollar, "load", changed)
            w = B.World(root)
        for kind in B.KINDS:
            rows = B.Rows(w, kind)
            before = rows.at < cut
            p = B.walk(rows, rows.y, rows.ok, B.line, rows.columns(True))
            book = B.daily(w, B.bets(rows, B.direction(rows, p)), w.coin)
            cross = B.Cross(rows)
            q = B.walk(type("R", (), {"X": cross.X, "w": cross.w, "at": cross.at_row, "end": cross.end}), np.nan_to_num(cross.y),
                       np.isfinite(cross.y), B.line, cross.columns(True))
            group = B.Rows(B.Families(w, "sector"), kind)
            a.setdefault(f"family {kind}", []).append((group.X[group.at < cut], group.y[group.end < cut], *[np.zeros(9)] * 2, []))
            known = rows.end < cut
            safe = before & (known | ~rows.ok)
            a.setdefault(kind, []).append((rows.X[before], rows.y[known & before], np.where(safe, p, np.nan)[before], q[cross.end < cut],
                                           [book[k][book["day"] < cut - 3 * DAY_MS] for k in ("fees", "net")]))
    for kind, (one, two) in a.items():
        np.testing.assert_array_equal(one[0], two[0])
        np.testing.assert_array_equal(one[1], two[1])
        assert len(one[0]) > 100
        both = np.isfinite(one[2]) & np.isfinite(two[2])
        assert both.sum() > 1000 if kind in ("dollar", "time") else both.any()
        np.testing.assert_array_equal(one[2][both], two[2][both])
        np.testing.assert_array_equal(one[3], two[3])
        for x, y in zip(one[4], two[4]):
            np.testing.assert_allclose(x, y, atol=1e-12)


def test_a_planted_signal_is_found_and_noise_is_not(tmp_path, monkeypatch):
    for signal, good in ((0.15, True), (0.0, False)):
        w, _ = world(tmp_path / str(signal), monkeypatch, signal)
        rows = B.Rows(w, "dollar")
        p = B.walk(rows, rows.y, rows.ok, B.booster("cpu"), rows.columns(False))
        auc, book = B.skill(rows, p)["auc"], B.daily(w, B.bets(rows, B.direction(rows, p)), w.coin)
        assert (auc > 0.55) == good and (auc > 0.45), auc
        if good:
            assert book["before_costs"].mean() / book["before_costs"].std() * 365 ** 0.5 > 2


def test_the_daily_returns_are_those_of_the_bets_one_by_one(tmp_path, monkeypatch):
    w, x = world(tmp_path, monkeypatch)
    w.funding = {"C01USDT": {"ts": D0 + np.arange(0, DAYS * 3) * 8 * HOUR_MS, "rate": np.full(DAYS * 3, 1e-4)}}
    rows = B.Rows(w, "time")
    side = np.where(np.random.default_rng(0).random(len(rows.at)) < 0.02, 1.0, 0.0) * np.where(rows.j % 2, 1, -1)
    b = B.bets(rows, side)
    got = B.daily(w, b, w.coin)
    gain = fees = paid = 0.0
    for j, a, z, pa_, pz, s, size, fee in zip(*(b[k] for k in ("j", "in", "out", "p_in", "p_out", "side", "w", "fees"))):
        if not w.coin[j] or z >= w.day[-1]:
            continue
        assert pa_ == x[w.names[j]]["close"][np.flatnonzero(x[w.names[j]]["t_close"] == a)[-1]] and z > a
        m = w.day[(w.day > a) & (w.day < z)]
        path = np.r_[pa_, w.mark[np.searchsorted(w.day, m), j], pz]
        gain, fees = gain + s * size * (path[1:] / path[:-1] - 1).sum(), fees + fee * size
        if w.names[j] == "C01USDT":
            t = w.funding["C01USDT"]["ts"]
            paid -= s * size * 1e-4 * ((t > a) & (t <= z)).sum()
    np.testing.assert_allclose([got["funding"].sum(), got["fees"].sum()], [paid, fees], rtol=0.05)
    np.testing.assert_allclose(got["before_costs"].sum() - got["funding"].sum(), gain, atol=5e-3)


def test_no_label_reaches_over_a_day_that_the_store_does_not_have(tmp_path, monkeypatch):
    w, x = world(tmp_path, monkeypatch)
    for s in ("C01USDT", "XAUUSDT"):  # gold may stand still for a weekend
        t = x[s]["t_close"]
        keep = (t < D0 + 220 * DAY_MS) | (t >= D0 + 222 * DAY_MS)
        x[s] = {k: v[keep] for k, v in x[s].items()}
    monkeypatch.setattr(w, "chunks", lambda names: ((s, x[s]) for s in names))
    for kind in ("dollar", "time"):
        rows, gap = B.Rows(w, kind), D0 + 221 * DAY_MS
        for s, over in (("C01USDT", False), ("C02USDT", True), ("XAUUSDT", True)):
            k = rows.of[w.names.index(s)]
            crosses = (rows.at[k] < gap) & (rows.end[k] > gap) & (rows.t1[k] >= 0)
            assert crosses.any() and rows.ok[k][crosses].any() == over
            assert rows.ok[k][rows.at[k] > gap + DAY_MS].any()


def test_who_is_held(tmp_path, monkeypatch):
    w, _ = world(tmp_path, monkeypatch)
    d = lambda k: int(np.searchsorted(w.day, D0 + k * DAY_MS))  # noqa: E731
    gold, gone = w.names.index("XAUUSDT"), w.names.index("C02USDT")
    assert not w.coin[gold] and w.share[d(260), gold] == B.CAP
    assert w.share[d(249), gone] > 0 and w.share[d(251), gone] == 0
    assert w.share[:, w.coin].sum(axis=1).max() <= 1 + 1e-12 and w.share.max() <= B.CAP
    assert not w.member[d(300):, :].all(axis=1).any()


def test_bars_of_both_kinds_hold_the_same_dollars(tmp_path, monkeypatch):
    _, x = world(tmp_path, monkeypatch)
    x = x["BTCUSDT"]
    (a, at), (b, bt) = B.bars_of(x, "dollar"), B.bars_of(x, "time")
    assert a["usd"].sum() == pytest.approx(x["usd"].sum()) and b["usd"].sum() == pytest.approx(x["usd"].sum())
    assert len(at) == DAYS * 25 and (bt % HOUR_MS == 0).all() and (bt >= b["t_close"]).all()
    wild = lambda t: ((t - D0) % DAY_MS >= DAY_MS // 2).mean()  # noqa: E731
    assert wild(at) > 0.65 and wild(bt - 1) == pytest.approx(0.5, abs=0.01)


def test_a_family_is_the_index_of_its_members(tmp_path, monkeypatch):
    w, x = world(tmp_path, monkeypatch)
    assert B.family_map(w, "chain") == {"one": [w.names.index(s) for s in ("BTCUSDT", "C00USDT", "C01USDT")]}
    assert set(B.family_map(w, "sector")) == {"even", "odd"}  # a family of one is none
    f = B.Families(w, "chain")
    got, js = f.fine["family one"], f.members[0]
    assert len(got["close"]) == pytest.approx((DAYS - 155) * dollar.PER_DAY, rel=0.01)  # volatility needs 10 days, the size 5
    a, b = got["t_close"][500], got["t_close"][900]
    log, usd = 0.0, 0.0
    for j in js:
        m = x[w.names[j]]
        r, d = np.diff(np.log(m["close"]), prepend=0.0), np.searchsorted(w.day, m["t_close"], "right") - 1
        k = np.flatnonzero((m["t_close"] > a) & (m["t_close"] <= b))
        log, usd = log + (r[k] * w.share[d[k], j] / w.share[d[k]][:, js].sum(axis=1)).sum(), usd + m["usd"][k].sum()
    assert np.log(got["close"][900] / got["close"][500]) == pytest.approx(log, abs=1e-9)
    assert got["usd"][501:901].sum() == pytest.approx(usd)
    assert (got["high"] >= got["close"]).all() and (got["low"] <= got["open"]).all()


def test_a_call_on_a_family_is_traded_in_its_members(tmp_path, monkeypatch):
    w, x = world(tmp_path, monkeypatch)
    group = B.Rows(B.Families(w, "sector"), "time")
    even = group.world.names.index("family even")  # its C02USDT leaves the universe on day 250
    side = np.where((group.j == even) & (group.at < D0 + 260 * DAY_MS), 1.0, 0.0)
    b = B.member_bets(group, side)
    assert {w.names[j] for j in b["j"]} == {f"C{i:02d}USDT" for i in (0, 2, 4, 6, 8, 10)}
    for j in set(b["j"]):
        k = np.flatnonzero(b["j"] == j)
        m, (t, z) = x[w.names[j]], (b["in"][k], b["out"][k])
        assert (t[1:] == z[:-1]).all() and np.isin(t, m["t_close"]).all()  # one long position, never closed between the bets
        assert b["fees"][k].sum() == pytest.approx(2 * B.PER_SIDE)  # so it pays for one way in and one way out
        assert (z[-1] < D0 + 253 * DAY_MS) == (w.names[j] == "C02USDT")
        assert t[0] > group.at[(side > 0) & group.ok & (group.at >= B.FIRST)][0]


def test_the_table_for_colab_holds_the_labelled_rows(tmp_path, monkeypatch):
    from research import colab_trial
    w, _ = world(tmp_path, monkeypatch, days=120)
    monkeypatch.setattr(colab_trial, "START", "2023-01")
    colab_trial.main(str(tmp_path), str(tmp_path / "out" / "t.parquet"))
    t, rows = pq.read_table(tmp_path / "out" / "t.parquet"), B.Rows(w, "dollar")
    assert len(t) == rows.ok.sum() and (t["end"].to_numpy() > t["at"].to_numpy()).all() and set(t["up"].to_pylist()) == {0, 1}
    for s in ("BTCUSDT", "XAUUSDT"):
        mine, k = np.array(t["symbol"].to_pylist()) == s, np.flatnonzero(rows.ok & (rows.j == w.names.index(s)))
        assert (t["at"].to_numpy()[mine] == rows.at[k]).all()
        assert np.array_equal(t["ret_5"].to_numpy()[mine], rows.X[k, rows.names.index("ret_5")], equal_nan=True)
