"""research/last_half_hour.py: the calendar is New York's, a trade is filled after its signal, and only a real last half hour earns."""
import datetime
import json

import numpy as np

from pradolab.xs import dollar
from research import last_half_hour as L

D = datetime.date


def test_new_york_is_shut_and_shuts_early_on_the_right_days():
    off, early = L.shut(2026)
    assert off == {D(2026, 1, 1), D(2026, 1, 19), D(2026, 2, 16), D(2026, 4, 3), D(2026, 5, 25), D(2026, 6, 19), D(2026, 7, 3), D(2026, 9, 7), D(2026, 11, 26), D(2026, 12, 25)}
    assert early == {D(2026, 11, 27), D(2026, 12, 24)}
    assert {D(2021, 12, 24), D(2021, 7, 5), D(2021, 4, 2)} <= L.shut(2021)[0] and D(2021, 6, 18) not in L.shut(2021)[0]
    assert D(2022, 1, 3) not in L.shut(2022)[0] and {D(2022, 6, 20), D(2022, 12, 26)} <= L.shut(2022)[0] and D(2024, 7, 3) in L.shut(2024)[1]
    summer, winter = L.at([D(2026, 7, 1), D(2026, 12, 1)], 16, 0) // L.HOUR_MS % 24
    assert (summer, winter) == (20, 21) and L.month_end("2026-12") == "2026-12-31" and L.month_end("2027-02") == "2027-02-28"


def test_a_trade_is_filled_after_its_signal_and_a_stale_price_is_none():
    close = np.array([100, 200]) * L.HOUR_MS
    t = np.concatenate([c + np.array([-31, -29, -1, 2]) * 60_000 for c in close])
    x = {"t": t, "p": np.array([10.0, 11, 12, 13, 20, 22, 24, 26])}
    h = L.half_hour(x, close)
    assert np.isnan(h["rod"][0]) and np.isclose(h["rod"][1], 20 / 12 - 1)  # known 30 minutes before, against the close known yesterday
    assert np.isclose(h["lh"][1], 24 / 20 - 1) and np.isclose(h["made"][1], 26 / 22 - 1) and h["tb"][1] == close[1] + 120_000
    assert np.isnan(L.half_hour({"t": t[:4], "p": x["p"][:4]}, close)["rod"]).all()


def test_reversal_holds_two_days_and_pays_only_changes():
    lh = np.array([[0.01], [0.01], [0.01], [-0.01], [-0.01], [-0.01]])
    h = {"lh": lh, "exit": 100 * np.ones((6, 1))}
    t = L.reversal(h, np.zeros((6, 1)), np.ones((6, 1), bool))
    assert t["days"] == 5 and np.isclose(t["gross_bps"], 0) and np.isclose(-t["net_bps"], 1e4 * L.PER_SIDE * (0.5 + 0.5 + 0 + 1 + 1) / 5)


def test_slope_is_least_squares_and_days_are_clusters():
    r = np.random.default_rng(0)
    x = np.repeat(r.normal(size=(500, 1)), 10, axis=1)
    noise = r.normal(size=(500, 1))
    b, t, _ = L.slope(x, 0.1 * x + noise)
    u = x[:, 0] - x[:, 0].mean()
    alone = (u * (0.1 * x + noise)[:, 0]).sum() / (u * u).sum()
    assert np.isclose(b, alone) and abs(t - b / (noise.std() / np.sqrt((u * u).sum()))) < 0.4  # ten copies of a market are one market


def world(root, monkeypatch, strength):
    days = [D(2026, 1, 1) + datetime.timedelta(i) for i in range(150)]
    start, n = int(L.at(days[:1], 0, 0)[0]), 150 * 24 * 12
    t = start + np.arange(1, n + 1) * 300_000
    out = {}
    for k, s in enumerate(("AAAUSDT", "BBBUSDT")):
        r = np.random.default_rng(k).normal(0, 1e-3, n)
        for close in L.at(L.trading_days("2026-01-02", "2026-05-20"), 16, 0):
            i = np.searchsorted(t, close)
            r[i - 4:i + 2] += strength * np.sign(r[i - 280:i - 6].sum()) / 6
        out[s] = {"t_close": t, "close": 100 * np.exp(np.cumsum(r))}
    monkeypatch.setattr(dollar, "load", lambda root, symbols, folder="dollar": {s: out[s] for s in symbols if s in out and folder == "dollar"})
    monkeypatch.setattr(L, "load_funding", lambda *a: {})


def test_the_whole_run_from_the_files_on_disk(tmp_path, monkeypatch):
    world(tmp_path, monkeypatch, 0.0)
    folder = tmp_path / "bars" / "dollar" / dollar.TRADFI
    folder.mkdir(parents=True)
    (folder / "2026-05.parquet").touch()
    (folder.parent / "kinds.json").write_text(json.dumps({"AAAUSDT": "EQUITY", "BBBUSDT": "COIN"}))
    monkeypatch.setattr(dollar, "names", lambda root, exchange: {"AAAUSDT", "BBBUSDT"})
    monkeypatch.setattr(L, "CLOSE", {"BBBUSDT": (13, 30)})
    monkeypatch.setattr(L, "FIRST", dict.fromkeys(L.FIRST, "2026-01-02"))
    monkeypatch.setattr(L, "members", lambda root, symbols, days: np.ones((len(days), len(symbols)), bool))
    found = L.run(str(tmp_path), str(tmp_path), ["BBBUSDT"])
    assert [(r["group"], r["symbols"]) for r in found] == [("commodities", ["BBBUSDT"]), ("stocks", ["AAAUSDT"]), ("coins", ["BBBUSDT"])]
    assert not any(r[k]["passes"] for r in found for k in ("momentum", "reversal"))
    L.show(found)


def test_only_a_real_last_half_hour_earns(tmp_path, monkeypatch):
    for strength, good in ((0.0, False), (0.01, True)):
        world(tmp_path, monkeypatch, strength)
        r = L.study(str(tmp_path), "stocks", ["AAAUSDT", "BBBUSDT"], "2026-05-28")
        assert r["instruments"] == 2 and (r["momentum"]["net_bps"] > 0 and r["momentum"]["p"] < 1e-3) == good
        best = max(r["by_clock"], key=lambda c: c["bps"])
        assert (best["close"] == "16:00") == good
        r["momentum"] |= {"p_holm": 1.0, "passes": False}
        r["reversal"] |= {"p_holm": 1.0, "passes": False}
        L.show([json.loads(json.dumps(r))])
