"""The three parts of a coin's day and the forecast at an opening (TG-65)."""
import importlib.util

import numpy as np
import pytest
from test_classics import DAY, cut, market

from pradolab.xs import intraday, lab
from pradolab.xs.learned import core, sessions
from pradolab.xs.panel import DailyPanel

MIN = 60_000
boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")
ms = lambda s: int(np.datetime64(s, "ms").astype(np.int64))  # noqa: E731


def test_the_parts_of_a_day_follow_daylight_saving():
    hours = lambda s: ((sessions.bounds([ms(s)])[0] - ms(s) + DAY) / 3_600_000).tolist()  # noqa: E731
    assert hours("2024-01-11") == [0, 8, 14.5, 24]  # the row of the 11th is the day of the 10th
    assert hours("2024-07-11") == [0, 7, 13.5, 24]
    assert hours("2024-03-16") == [0, 8, 13.5, 24]  # New York has changed its clock, London not yet


def test_split_adds_up_and_measures_each_part():
    day = np.array([ms("2024-01-11"), ms("2024-01-12"), ms("2024-01-13")])
    ts = np.arange(day[0] - DAY - MIN, day[2], MIN)
    minute = (ts - (day[0] - DAY)) // MIN
    step = np.where((minute >= 480) & (minute < 870), 2e-3, 1e-3) * (-1.0) ** minute  # London is twice as busy
    close = 100 * np.exp(np.cumsum(step + (minute == 1000) * 0.05))
    keep = ~((minute >= 1440 + 870) & (minute < 1440 + 1700))  # most of the second day's New York hours are missing
    ret, vol = sessions.split(ts[keep], close[keep], sessions.bounds(day))
    at = lambda t: np.log(close[ts == t - MIN][0])  # noqa: E731
    assert ret[:, 0].sum() == pytest.approx(at(day[0]) - at(day[0] - DAY))
    assert ret[2, 0] == pytest.approx(0.05, abs=0.003)
    assert vol[0, 0] == pytest.approx(1e-3) and vol[1, 0] == pytest.approx(2e-3)
    assert np.isnan(vol[2, 1]) and np.isfinite(vol[0, 1])


def test_load_reads_once_and_keeps_the_symbols_apart(tmp_path, monkeypatch):
    day = np.array([ms("2024-01-11"), ms("2024-01-12")])
    ts = np.arange(day[0] - DAY - MIN, day[1], MIN)
    reads = []

    def read(root, s):
        reads.append(s)
        return None if s == "NONE" else (ts, np.exp(np.arange(len(ts)) * (1e-5 if s == "A" else -1e-5)))

    monkeypatch.setattr(sessions, "read_mark", read)
    def panel(names):
        return DailyPanel(day, names, ["A"] * len(names), *[np.ones((2, len(names)))] * 5, np.zeros(2, bool))

    x = sessions.load(None, panel(["A", "B", "NONE"]), str(tmp_path / "s.npz"))
    assert x["ret"][0, 0, 0] == pytest.approx(480e-5, rel=1e-3) and np.isnan(x["ret"][:, :, 2]).all()
    again = sessions.load(None, panel(["B"]), str(tmp_path / "s.npz"))
    assert reads == ["A", "B", "NONE"] and np.array_equal(again["ret"][:, :, 0], x["ret"][:, :, 1])


def test_time_to_and_since_an_event():
    to, since = sessions._known([100, 200], np.array([50, 100, 150, 20_000]))
    week = sessions.WEEK
    assert to.tolist() == [50, 0, 50, week] and since.tolist() == [week, week, 50, week]


def minutes(days=480, seed=2, edge=0.0):
    """BTC and ETH minutes; with `edge`, New York's return repeats the sign of the hour before its opening."""
    rng = np.random.default_rng(seed)
    p, _ = cut(*market(), days)
    n, bars = days * 1440, {}
    day = p.day = p.day + ms("2021-01-01")
    x = intraday.Minutes(day, {}, [(int(d) + 48_600_000, "CPI") for d in day[10::30]])
    for s in intraday.SYMBOLS:
        step = rng.normal(0, 5e-4, n)
        for d in x.weekdays if edge else ():
            a, b = (x.at(d, "newyork", c) for c in intraday.SESSIONS["newyork"])
            step[a:b] += edge * np.sign(step[a - 60:a].sum()) / (b - a)
        close = 100 * np.exp(np.cumsum(step))
        open_ = np.r_[100.0, close[:-1]]
        bars[s] = {"open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close), "close": close}
        settled = np.arange(day[0], day[-1] + DAY, 8 * 3_600_000)
        x.funding[s] = {"ts": settled, "rate": rng.normal(1e-4, 1e-4, len(settled))}
    x.bars = bars
    return p, x


def test_the_state_at_an_opening_holds_only_what_came_before():
    p, x = minutes(60)
    s = sessions.state(p, x)
    t, k = 40, 4  # BTC at New York's opening, a weekday
    a, b, m = s["a"][t, 2], s["b"][t, 2], x.bars["BTCUSDT"]
    got = dict(zip(s["names"], s["X"][t, k]))
    assert s["mask"][t, k] and got["in_newyork"] == 1 and got["is_eth"] == 0
    assert got["ret_1h"] == pytest.approx(np.log(m["close"][a - 1] / m["close"][a - 61]), abs=1e-6)
    london = x.at(int(p.day[t]), "london", (8, 0))  # still open: its return so far
    assert got["london_ret"] == pytest.approx(np.log(m["close"][a - 1] / m["close"][london - 1]), abs=1e-6)
    u, v = s["a"][t - 1, 2], s["b"][t - 1, 2]  # yesterday's
    assert got["newyork_ret"] == pytest.approx(np.log(m["close"][v - 1] / m["close"][u - 1]), abs=1e-6)
    assert got["from_low"] == pytest.approx(np.log(m["close"][a - 1] / m["low"][a - 1440:a].min()), abs=1e-6)
    rates = x.funding["BTCUSDT"]
    assert got["funding"] == pytest.approx(rates["rate"][rates["ts"] < x.t0 + a * MIN][-1])
    assert s["y"][t, k] == pytest.approx(m["open"][b] / m["open"][a] - 1)
    for bar in x.bars.values():  # everything from the opening on is unknown
        for v in bar.values():
            v[a:] = 9e9
    for f in x.funding.values():
        f["rate"][f["ts"] >= x.t0 + a * MIN] = 9
    after = sessions.state(p, x)["X"]
    assert np.array_equal(after[:t + 1], s["X"][:t + 1], equal_nan=True)


@pytest.mark.parametrize("model", ["line", pytest.param("boost", marks=boosted)])
def test_a_forecast_does_not_change_when_the_future_does(model):
    p, x = minutes(edge=0.02)
    before = sessions.forecast(p, lab.context(p) | {"intraday": x, "start": 366, "cost": {}}, model)
    t = core.FIRST + 60  # models before and after it
    a = x.at(int(p.day[t]), "newyork", (8, 0))
    for bar in x.bars.values():
        for v in bar.values():
            v[a:] *= 1 + np.random.default_rng(1).normal(0, 0.05, len(v) - a)
    after = sessions.forecast(p, lab.context(p) | {"intraday": x, "start": 366, "cost": {}}, model)
    assert np.isfinite(before[t - 30:t]).any() and np.array_equal(before[:t], after[:t], equal_nan=True)
    assert not np.array_equal(before[t:], after[t:], equal_nan=True)


def test_a_planted_edge_is_found_traded_and_priced():
    p, x = minutes(edge=0.02)
    ctx = lab.context(p) | {"intraday": x, "start": 366, "cost": {}}
    res = sessions.session_open(p, ctx, "line")
    guess, y = ctx["session_open", "line"], ctx["session_state"]["y"]
    assert np.isnan(guess[:core.FIRST]).all() and res["metrics"]["sharpe"] > 3
    ok = np.isfinite(guess[:, 4])
    assert np.corrcoef(guess[ok, 4], y[ok, 4])[0, 1] > 0.5
    assert res["gross"].max() <= 1 and len(res["net"]) == len(p.day) - 1 - 366
    tr = res["trades"]
    assert (np.diff(tr[:, 0]) >= 0).all() and res["net"].sum() == pytest.approx(tr[:, 3].sum() / 6, rel=0.02)


def test_without_minutes_the_book_stays_flat():
    p, _ = market()
    res = sessions.session_open(p, lab.context(p), "line")
    assert not res["net"].any() and not res["turnover"].any()
