"""Intraday engine and rules (TG-61) on made-up minutes where the right answer is known by hand."""
import math

import numpy as np
import pytest

from pradolab.xs import intraday, lab
from pradolab.xs.intraday import DAY, GRIDS, Minutes, Order, evaluate, fill
from pradolab.xs.panel import DAY_MS, DailyPanel

MIN = 60_000
D0 = 1_704_067_200_000  # Monday 2024-01-01 00:00 UTC
H = 60
TRIALS = [t for g in GRIDS.values() for t in g]


def day(s):
    return int(np.datetime64(s, "ms").astype(np.int64))


def candles(n, price=100.0):
    return {c: np.full(n, price) for c in ("open", "high", "low", "close")}


def put(m, i, o, h, l, c):
    m["open"][i], m["high"][i], m["low"][i], m["close"][i] = o, h, l, c


def world(days=10, d0=D0, bars=None, events=(), funding=None, hole=()):
    """Flat 100 candles for both coins unless `bars` says otherwise, one panel row per day."""
    d = d0 + np.arange(days, dtype=np.int64) * DAY_MS
    one = np.ones((days, 2))
    p = DailyPanel(d, list(intraday.SYMBOLS), ["A", "A"], one, one, one > 0, one * 0, one > 0,
                   np.isin(np.arange(days), hole), {"lag_min": 60})
    x = Minutes(d, {s: candles(days * DAY) for s in intraday.SYMBOLS} | (bars or {}), events, funding)
    return p, {"intraday": x, "start": 0, "cost": {}}


# --- the clock -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("date,london,newyork", [
    ("2024-01-10", "08:00", "14:30"),  # winter everywhere
    ("2024-03-08", "08:00", "14:30"),
    ("2024-03-11", "08:00", "13:30"),  # the US has changed its clocks, the UK not yet
    ("2024-03-29", "08:00", "13:30"),
    ("2024-04-01", "07:00", "13:30"),  # summer everywhere
    ("2024-10-25", "07:00", "13:30"),
    ("2024-10-28", "08:00", "13:30"),  # the UK is back to winter, the US not yet
    ("2024-11-04", "08:00", "14:30"),
])
def test_opens_follow_each_citys_daylight_saving(date, london, newyork):
    hhmm = lambda city: str(np.datetime64(intraday.to_utc(day(date), city, intraday.SESSIONS[city][0]), "ms"))[11:16]  # noqa: E731
    assert (hhmm("london"), hhmm("newyork"), hhmm("hongkong")) == (london, newyork, "01:30")


def test_uk_clocks_change_at_one_in_the_night():
    at = lambda d, h: str(np.datetime64(intraday.to_utc(day(d), "london", (h, 0)), "ms"))[11:16]  # noqa: E731
    assert (at("2024-03-31", 0), at("2024-03-31", 8), at("2024-10-27", 0), at("2024-10-27", 8)) == \
        ("00:00", "07:00", "23:00", "08:00")


# --- fills ---------------------------------------------------------------------------------------------------------

def test_a_market_order_goes_in_and_out_at_the_minutes_opens():
    m = candles(20)
    put(m, 3, 101, 101, 101, 101)
    put(m, 9, 104, 104, 104, 104)
    assert fill(m, Order(3, 9, 1)) == (3, 101, 9, 104, 1)
    assert fill(m, Order(3, 9, -1)) == (3, 101, 9, 104, -1)


def test_a_stop_fills_at_its_level_or_at_a_worse_open_when_the_minute_gaps_through_it():
    m = candles(20)
    put(m, 6, 100, 100.5, 97, 99)
    assert fill(m, Order(3, 9, 1, lo=98))[2:4] == (6, 98)
    put(m, 6, 96, 99, 95, 99)  # opens under the stop
    assert fill(m, Order(3, 9, 1, lo=98))[2:4] == (6, 96)
    put(m, 6, 105, 106, 104, 105)
    assert fill(m, Order(3, 9, -1, hi=102))[2:4] == (6, 105)


def test_the_target_fills_at_its_level_and_the_stop_wins_a_shared_minute():
    m = candles(20)
    put(m, 6, 100, 104, 99, 103)  # risk 2, target 1.5 x 2 above the entry
    assert fill(m, Order(3, 9, 1, lo=98, reward=1.5))[2:4] == (6, 103)
    put(m, 6, 100, 104, 97, 103)
    assert fill(m, Order(3, 9, 1, lo=98, reward=1.5))[2:4] == (6, 98)
    put(m, 6, 100, 101, 96, 97)  # a short: risk 2, target 97
    assert fill(m, Order(3, 9, -1, hi=102, reward=1.5))[2:4] == (6, 97)


def test_a_two_sided_order_takes_the_first_side_touched_and_stops_at_the_other():
    m = candles(20)
    od = Order(3, 12, None, lo=99, hi=101)
    assert fill(m, od) is None  # neither side is touched
    put(m, 5, 100, 102, 100, 102)
    assert fill(m, od) == (5, 101, 12, 100, 1)
    put(m, 5, 103, 104, 103, 104)  # opens above the buy stop: the gap is paid
    assert fill(m, od)[:2] == (5, 103)
    put(m, 7, 100, 100, 98, 98)
    assert fill(m, od)[2:4] == (7, 99)
    put(m, 5, 100.2, 102, 98, 100)  # both sides in one minute: the whole range is lost at once
    assert fill(m, od) == (5, 101, 5, 99, 1)
    put(m, 5, 99.8, 102, 98, 100)
    assert fill(m, od) == (5, 99, 5, 101, -1)


def test_a_missing_minute_cancels_the_order():
    m = candles(20)
    m["low"][7] = np.nan
    assert fill(m, Order(3, 9, 1)) is None and fill(m, Order(3, 7, 1)) is not None


# --- booking -------------------------------------------------------------------------------------------------------

def test_costs_funding_and_the_row_of_a_trade():
    m = candles(10 * DAY)
    a = 2 * DAY + 7 * H
    m["open"][a + 2 * H] = 102  # out at 09:00, 2% up
    f = {"ts": np.array([a * MIN + D0 + 5, (a + H) * MIN + D0 + 5]), "rate": np.array([0.5, 0.001])}
    p, ctx = world(bars={"BTCUSDT": m}, funding={"BTCUSDT": f})
    r = evaluate(p, ctx, {"BTCUSDT": [Order(a, a + 2 * H, 1)]}, fee_bps=5, slippage_bps=2)
    # half the equity earns 2%, pays 0.1% funding (not the settlement at the entry itself) and 7 bps on 0.5 and 0.51
    assert np.flatnonzero(r["net"]).tolist() == [2]
    assert r["before_costs"][2] == pytest.approx(0.01 - 0.0005)
    assert r["fees"][2] == pytest.approx(1.01 * 0.0007) and r["turnover"][2] == pytest.approx(1.01)
    assert r["net"][2] == pytest.approx(0.01 - 0.0005 - 1.01 * 0.0007)
    assert r["gross"][2] == pytest.approx(0.5 * 2 / 24)
    k = r["metrics"]
    assert (k["gross_bps"], k["funding_bps"], k["breakeven_bps"]) == pytest.approx((200, 10, 95))
    assert k["win_rate"] == 1 and k["trades_per_year"] == pytest.approx(365 / 9)
    short = evaluate(p, ctx, {"BTCUSDT": [Order(a, a + 2 * H, -1)]}, fee_bps=0, slippage_bps=0)
    assert short["net"][2] == pytest.approx(-0.01 + 0.0005)  # a short receives the funding


def test_a_position_held_over_a_row_end_is_split_at_its_mark():
    m = candles(10 * DAY)
    a, edge, b = 1 * DAY + 18 * H, 2 * DAY + 1 * H, 2 * DAY + 17 * H  # 18:00, the 01:00 row end, 17:00 the next day
    m["open"][edge], m["open"][b] = 110, 99
    p, ctx = world(bars={"ETHUSDT": m})
    r = evaluate(p, ctx, {"ETHUSDT": [Order(a, b, 1)]}, fee_bps=0, slippage_bps=0)
    assert r["net"][[1, 2]] == pytest.approx([0.05, 0.5 * (99 / 110 - 1)])
    assert r["turnover"][[1, 2]] == pytest.approx([0.5, 0.45]) and len(r["trades"]) == 1
    assert r["metrics"]["gross_bps"] == pytest.approx(-100)


def test_rows_before_the_start_after_the_end_and_holes_do_not_trade():
    p, ctx = world(hole=[4])
    noon = [Order(d * DAY + 12 * H, d * DAY + 13 * H, 1) for d in range(10)]
    r = evaluate(p, {**ctx, "start": 2}, {"BTCUSDT": noon})
    assert (np.flatnonzero(r["turnover"]) + 2).tolist() == [2, 3, 5, 6, 7, 8]
    assert len(r["net"]) == 7 and r["day"][0] == p.day[2]


def test_two_positions_at_once_in_one_coin_are_refused():
    p, ctx = world()
    with pytest.raises(ValueError, match="two positions"):
        evaluate(p, ctx, {"BTCUSDT": [Order(DAY, DAY + 9, 1), Order(DAY + 5, DAY + 19, 1)]})


# --- the rules -----------------------------------------------------------------------------------------------------

def test_opening_range_by_hand():
    m = candles(10 * DAY)
    a = DAY + 14 * H + 30  # Tuesday 2 January, New York 09:30
    put(m, a, 100, 100.6, 99.5, 100.2)
    put(m, a + 4, 100.2, 101, 100.2, 100.8)  # the first five minutes: 100 -> 100.8, range 99.5 to 101
    put(m, a + 5, 100.9, 100.9, 100.9, 100.9)
    p, ctx = world(bars={"BTCUSDT": m})
    x = ctx["intraday"]
    assert intraday.opening_range(m, x, "newyork") == [Order(a + 5, a + 390, 1, 99.5, 101, 10)]
    assert intraday.opening_range(m, x, "london") == []  # every other first candle closes where it opened
    m["high"][a + 60] = 115  # risk 100.9 - 99.5 = 1.4, so the target is 100.9 + 14 = 114.9
    assert fill(m, Order(a + 5, a + 390, 1, 99.5, 101, 10))[2:4] == (a + 60, pytest.approx(114.9))


def test_london_breakout_waits_for_a_fifteen_minute_close():
    m = candles(10 * DAY)
    a = DAY
    m["high"][a + 100], m["low"][a + 200] = 101, 99
    m["high"][a + 7 * H + 20] = 105  # a wick: no trade
    m["close"][a + 7 * H + 29] = 101.5  # the candle of 07:15 closes above the night's range
    p, ctx = world(bars={"BTCUSDT": m})
    assert intraday.london_breakout(m, ctx["intraday"]) == [Order(a + 7 * H + 30, a + 12 * H, 1, 99, 101, 1.5)]
    m["close"][a + 7 * H + 29], m["close"][a + 10 * H + 14] = 100, 90  # 10:15 is too late
    assert intraday.london_breakout(m, ctx["intraday"]) == []


def test_intraday_momentum_looks_back_to_fridays_close_on_monday():
    m = candles(10 * DAY)
    fri, mon = 4 * DAY, 7 * DAY
    m["close"][fri + 21 * H - 1] = 90  # 16:00 New York in winter is 21:00 UTC
    m["close"][mon + 15 * H - 1] = 95
    p, ctx = world(bars={"BTCUSDT": m})
    got = intraday.intraday_momentum(m, ctx["intraday"])
    assert got == [Order(mon + 20 * H + 30, mon + 21 * H, 1)]  # up from 90 to 95; no other day moved


def test_pre_fomc_trades_scheduled_decisions_only():
    decision, emergency = D0 + 3 * DAY_MS + 19 * H * MIN, D0 + 6 * DAY_MS + 15 * H * MIN  # 14:00 and 10:00 New York
    p, ctx = world(events=[(decision, "FOMC"), (emergency, "FOMC"), (decision, "CPI")])
    e = 3 * DAY + 19 * H
    assert intraday.pre_fomc(None, ctx["intraday"]) == [Order(e - DAY, e - 15, 1)]


def test_news_rules_by_hand():
    e = 2 * DAY + 13 * H + 30
    m = candles(10 * DAY)
    m["close"][e + 4] = 100.5  # up in the first five minutes
    m["low"][e - 30], m["high"][e - 1], m["high"][e - 31] = 99.8, 100.3, 109
    p, ctx = world(bars={"BTCUSDT": m}, events=[(D0 + e * MIN, "CPI"), (D0 + e * MIN, "NFP"), (D0 + DAY_MS, "ECB")])
    x = ctx["intraday"]
    assert intraday.news_move(m, x, 1) == [Order(e + 5, e + 60, 1)]
    assert intraday.news_move(m, x, -1) == [Order(e + 5, e + 60, -1)]
    assert intraday.news_breakout(m, x) == [Order(e, e + 60, None, 99.8, 100.3)]


# --- no look-ahead, and the lab ------------------------------------------------------------------------------------

def noisy(seed=1, days=45, d0=day("2024-03-01")):
    """Random candles over both clock changes of March, with releases, for both coins."""
    rng = np.random.default_rng(seed)
    bars = {}
    for s in intraday.SYMBOLS:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 8e-4, days * DAY)))
        o = np.r_[100, c[:-1]]
        w = np.exp(np.abs(rng.normal(0, 4e-4, (2, days * DAY))))
        bars[s] = {"open": o, "high": np.maximum(o, c) * w[0], "low": np.minimum(o, c) / w[1], "close": c}
    events = [(day("2024-03-08T13:30"), "NFP"), (day("2024-03-12T12:30"), "CPI"), (day("2024-03-20T18:00"), "FOMC"),
              (day("2024-04-05T12:30"), "NFP"), (day("2024-04-10T12:30"), "CPI")]
    f = {"ts": d0 + np.arange(days * 3) * DAY_MS // 3 + 4, "rate": rng.normal(1e-4, 2e-4, days * 3)}
    return world(days, d0, bars, events, {s: f for s in intraday.SYMBOLS})


@pytest.mark.parametrize("family,params,fn", [pytest.param(*t, id=t[0] + "".join(t[1].values())) for t in TRIALS])
def test_a_trade_does_not_change_when_everything_after_its_decision_does(monkeypatch, family, params, fn):
    p, ctx = noisy()
    seen = []
    monkeypatch.setattr(intraday, "evaluate", lambda p, ctx, orders, **cost: seen.append(orders))
    fn(p, ctx, **params)
    orders = seen.pop()
    x = ctx["intraday"]
    assert sum(map(len, orders.values())) >= 1
    for s, todo in orders.items():
        for od in todo[:: max(1, len(todo) // 12)]:
            for junk in (np.nan, 500.0):
                bars = {**x.bars, s: {c: np.r_[v[:od.start], np.full(len(v) - od.start, junk)] for c, v in x.bars[s].items()}}
                fn(p, {**ctx, "intraday": Minutes(x.day, bars, [(t, k) for t, k in x.events], x.funding)}, **params)
                assert [q for q in seen.pop()[s] if q.start <= od.start] == [q for q in todo if q.start <= od.start]


@pytest.mark.parametrize("family,params,fn", [pytest.param(*t, id=t[0] + "".join(t[1].values())) for t in TRIALS])
def test_a_rows_result_only_needs_that_rows_minutes(family, params, fn):
    p, ctx = noisy()
    x, full = ctx["intraday"], fn(p, ctx, **params)
    k = 25
    cut = k * DAY + H  # the end of row k - 1
    bars = {s: {c: np.r_[v[:cut + 1], np.full(len(v) - cut - 1, 777.0)] for c, v in b.items()} for s, b in x.bars.items()}
    part = fn(p, {**ctx, "intraday": Minutes(x.day, bars, x.events, x.funding)}, **params)
    assert np.array_equal(full["net"][:k], part["net"][:k])
    assert full["gross"].max() <= 1 and np.abs(full["net"]).sum() > 0


def test_the_lab_ranks_a_self_evaluated_trial_next_to_a_daily_one():
    p, ctx = noisy()
    ctx |= {"R": np.zeros((len(p.day), 2))}
    daily = ("flat", {}, lambda p, ctx: np.full((len(p.day), 2), 0.5))
    family, params, fn = TRIALS[2]
    rep = lab.run_trials(p, [daily, (family, params, fn)], start=3, ctx=ctx, fee_bps=1, slippage_bps=0)
    alone = fn(p, ctx, **params)
    assert np.array_equal(rep["net"][:, 1], alone["net"]) and rep["net"].shape == (len(p.day) - 4, 2)
    assert alone["fees"].sum() == pytest.approx(alone["turnover"].sum() * 1e-4)  # the run's own costs
    assert rep["trials"][1]["gross_bps"] == alone["metrics"]["gross_bps"] and "gross_bps" not in rep["trials"][0]
    assert math.isfinite(rep["trials"][1]["p_adj"])
