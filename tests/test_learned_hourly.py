"""Boosted trees on the hour (TG-65): the grid, the trade rules and the booking on numbers worked out by hand, and every
trial with the future cut off (the shared test skips strategies that return their own daily results)."""
import importlib.util
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_classics import context, market

from pradolab.record import futures, metrics
from pradolab.xs.learned import core, hourly
from pradolab.xs.panel import DAY_MS, EXCHANGE, DailyPanel

MIN, HOUR = 60_000, 3_600_000
D0 = 1_704_067_200_000  # Monday 2024-01-01 00:00 UTC
NAMES = [*hourly.SYMBOLS, *(f"S{j}USDT" for j in range(10))]
FIRST, EVERY, DAYS = 40, 10, 75


def write(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)


def store_marks(root, symbol, ts, close, high=None, low=None):
    write(root / "futures" / f"exchange={EXCHANGE}" / "mark_1m" / f"{symbol}.parquet", ts=ts, open=close,
          high=close if high is None else high, low=close if low is None else low, close=close)


def grid_panel(price, funding=None, hole=None, universe=None):
    """A panel on the hourly grid whose close and fill are `price`."""
    price = np.asarray(price, dtype=float)
    yes = np.ones(price.shape, dtype=bool)
    return DailyPanel(D0 + HOUR + np.arange(len(price)) * HOUR, NAMES[:price.shape[1]], [""] * price.shape[1],
                      price, price, yes, np.zeros(price.shape) if funding is None else funding,
                      yes if universe is None else universe, np.zeros(len(price), bool) if hole is None else hole, {})


def daily_panel(days, n=2):
    one = np.ones((days, n))
    return DailyPanel(D0 + np.arange(days) * DAY_MS, NAMES[:n], ["A"] * n, one, one, one > 0, one * 0, one > 0,
                      np.zeros(days, bool), {"lag_min": 60})


# --- the grid and the features --------------------------------------------------------------------------------------

def test_a_row_holds_what_ended_by_the_hour_and_its_fill_five_minutes_later(tmp_path):
    ts = D0 + np.arange(2 * 1440) * MIN
    close, high, low = np.full(len(ts), 100.0), np.full(len(ts), 100.0), np.full(len(ts), 100.0)
    h = 8 * 60  # minute index of 08:00
    close[h - 1], close[h + 4], close[h + 5] = 101, 105, 999  # the candle of 07:59 ends at 08:00
    high[h - 60], high[h], low[h - 1], low[h - 61] = 110, 120, 90, 80  # 07:00 to 07:59 belong to the row
    store_marks(tmp_path, "BTCUSDT", ts, close, high, low)
    futures.store_funding(tmp_path, EXCHANGE, [("BTCUSDT", D0 + 8 * HOUR + 3, 0.01, 100.0)])
    P, bars = hourly.load(tmp_path, daily_panel(2, 1), ["BTCUSDT"], 1)
    k = 7  # the grid starts at 01:00
    assert P.day[k] == D0 + 8 * HOUR and len(P.day) == 25
    assert (P.close[k, 0], P.fill[k, 0], bars["high"][k, 0], bars["low"][k, 0]) == (101, 105, 110, 90)
    assert bars["var"][k, 0] == pytest.approx(math.log(1.01) ** 2)
    assert np.flatnonzero(P.funding[:, 0]).tolist() == [k - 1]  # paid by who holds from 07:05 to 08:05
    assert P.fresh.all() and not P.hole.any()


def test_a_missing_hour_is_a_hole_and_its_price_is_carried(tmp_path):
    ts = D0 + np.arange(2 * 1440) * MIN
    gone = (ts >= D0 + 8 * HOUR) & (ts < D0 + 10 * HOUR)
    for s in NAMES[:2]:
        keep = ~gone if s == "BTCUSDT" else gone | ~gone
        store_marks(tmp_path, s, ts[keep], 100.0 + np.arange(len(ts))[keep])
    P, bars = hourly.load(tmp_path, daily_panel(2), NAMES[:2], 1)
    assert np.flatnonzero(P.hole).tolist() == [8, 9]  # at 08:05 the mark of 08:00 is still good
    assert P.fill[8, 0] == 100 + 8 * 60 - 1 and np.isnan(bars["high"][[8, 9], 0]).all()


def test_positioning_uses_the_snapshot_of_the_hour_but_taker_rows_that_are_over(tmp_path):
    ts = D0 + np.arange(4 * 288) * 5 * MIN
    k = 2 * 288  # the row of 2024-01-03 00:00
    v = {c: np.full(len(ts), 2.0) for c in metrics.COLUMNS.values()}
    v["oi"][k:], v["oi"][k + 1:] = 4.0, 100.0
    v["taker_ratio"][k - 12:k], v["taker_ratio"][k:] = math.e, 1000.0  # the last hour's twelve rows, then the future
    for s in hourly.SYMBOLS:
        write(tmp_path / "futures" / f"exchange={EXCHANGE}" / "metrics" / f"{s}.parquet", ts=ts, **v)
    grid = D0 + np.arange(1, 49) * HOUR
    f = dict(hourly.positioning_features(tmp_path, grid))
    assert f["oi_1"][-1] == pytest.approx([math.log(2)] * 2) and f["oi_24"][-2] == pytest.approx([0, 0])
    assert f["taker_1"][-1] == pytest.approx([1, 1])
    assert f["taker_4"][-1] == pytest.approx([(1 + 3 * math.log(2)) / 4] * 2)
    assert f["all_accounts_24"][-1] == pytest.approx([0, 0])


def test_price_features_by_hand():
    n = 24 * 40
    close = np.full((n, 1), 100.0)
    close[-1] = 104
    bars = {"high": close * 1.02, "low": close / 1.02, "var": np.full((n, 1), 1e-4)}
    funding = np.full((n, 1), 1e-5)
    funding[-1] = 9  # paid after the decision
    P = grid_panel(close, funding=funding)
    sigma = hourly.volatility(bars, 1)
    assert sigma[-1, 0] == pytest.approx(0.01)
    f = {k: v[-1, 0] for k, v in hourly.price_features(P, bars, sigma, 1)}
    move, wide = math.log(1.04), 2 * math.log(1.02) + math.log(1.04)
    assert (f["ret_1"], f["ret_24"]) == pytest.approx((move / 0.01, move / 0.01 / math.sqrt(24)))
    assert f["range_24"] == pytest.approx(wide / 0.01 / math.sqrt(24))
    assert f["place_24"] == pytest.approx((wide - math.log(1.02)) / wide)
    assert f["ma_24"] == pytest.approx(move * 23 / 24 / 0.01 / math.sqrt(24))
    assert (f["vol_1"], f["vol_24"], f["funding_24"]) == pytest.approx((0, 0, 24e-5), abs=1e-12)


def test_an_outcome_that_begins_or_ends_in_a_hole_is_not_learned():
    ctx, one = {}, np.ones((10, 2))
    P = grid_panel(one, hole=np.arange(10) == 5)
    hourly.forecast(ctx, ("x",), P, one[:, :, None], one, one > 0, 2, None)
    assert np.flatnonzero(np.isnan(ctx["hourly", "x"][1][:, 0])).tolist() == [3, 5, 8, 9]


# --- the trade rules ------------------------------------------------------------------------------------------------

def test_a_direction_is_followed_only_beyond_the_round_trip_cost_and_then_kept():
    move = np.array([np.nan, 0.0013, 0.0015, 0.0, np.nan, -0.0013, -0.0015, 0.0013])[:, None]
    assert hourly.follow(move)[:, 0].tolist() == [0, 0, 1, 1, 1, 1, -1, -1]


def test_a_barrier_trade_ends_at_a_barrier_or_when_its_time_is_up():
    price = np.array([100, 100, 101, 103, 100, 100, 100, 100, 100, 98])[:, None]
    move = np.array([0, 0.01, 0, 0, -0.01, 0, 0, 0, 0.0001, 0.01])[:, None]
    hole = np.zeros(10, bool)
    side = hourly.barriers(grid_panel(price, hole=hole), move, np.full((10, 1), 0.02), 3)
    # long at 1, out at 3 (+3% > 2%); short at 4, out at 7 after three hours; long again at 9
    assert side[:, 0].tolist() == [0, 1, 1, 0, -1, -1, -1, 0, 0, 1]
    move[3] = 0.01  # the same view when the barrier is hit: no trade, a new entry at 103, and the stop at 4
    move[4] = 0
    hole[2] = True  # nothing is decided in a hole
    side = hourly.barriers(grid_panel(price, hole=hole), move, np.full((10, 1), 0.02), 3)
    assert side[[1, 3, 4, 5], 0].tolist() == [1, 1, 0, 0]


def test_a_held_coin_is_replaced_only_by_one_that_pays_the_switch():
    move = np.array([[5, 1, 0, -1, -5], [5, 5.0013, 0, -1, -5], [0, 0.0013, 0, -1, -5], [0, 0.0015, 0, -1, -5],
                     [0, 0, 0, -1, -1.0015]], dtype=float)
    uni = np.ones((5, 5), bool)
    uni[4, 1] = False  # the coin held long leaves the universe
    w = hourly.ranked(grid_panel(np.ones((5, 5)), universe=uni), move)
    assert [(int(r.argmax()), int(r.argmin())) for r in w] == [(0, 4), (0, 4), (0, 4), (1, 4), (2, 4)]
    assert np.abs(w).sum(axis=1).tolist() == [1] * 5


def test_hours_are_booked_on_the_labs_days_with_costs_funding_and_drift():
    p, n = daily_panel(4), 3 * 24 + 1
    price, funding, w = np.full((n, 2), 100.0), np.zeros((n, 2)), np.zeros((n, 2))
    a = 24 + 3  # 04:00 on the second day
    price[a + 1, 0], price[a + 2:, 0] = 110, 99
    funding[a, 0] = 0.002
    w[a:a + 2, 0] = 0.5
    r = hourly.book(p, {"start": 1, "cost": {"fee_bps": 5, "slippage_bps": 2}}, grid_panel(price, funding=funding), w)
    # of an equity of 1: buy 0.5, worth 0.55 and then 0.495, pay 0.001 funding, 7 bps on 0.5 and 7 bps on 0.495
    assert np.flatnonzero(r["net"]).tolist() == [0] and len(r["net"]) == 2 and r["day"].tolist() == p.day[1:3].tolist()
    assert r["net"][0] == pytest.approx(-0.005 - 0.001 - 0.995 * 0.0007)
    after = 1 + 0.05 - 0.001 - 0.5 * 0.0007  # equity when the hour of the purchase is over
    assert r["turnover"][0] == pytest.approx(0.5 + 0.495 / (after - 0.055)) and r["funding"][0] == pytest.approx(0.001)
    assert r["fees"][0] == pytest.approx(r["turnover"][0] * 0.0007)
    assert r["gross"][0] == pytest.approx((0.5 + 0.55 / after) / 24) and r["metrics"]["days"] == 2
    assert r["metrics"]["turnover_per_year"] == pytest.approx(r["turnover"][0] / 2 * 365)


def test_a_change_wanted_during_a_hole_is_made_after_it():
    n = 2 * 24 + 1
    w, hole = np.zeros((n, 2)), np.zeros(n, bool)
    w[5:, 0], hole[4:8] = 0.5, True
    r = hourly.book(daily_panel(3), {"start": 0, "cost": {}}, grid_panel(np.full((n, 2), 100.0), hole=hole), w)
    assert r["turnover"][0] == pytest.approx(0.5) and r["gross"][0] == pytest.approx(0.5 * 16 / 24, rel=1e-3)


# --- no look-ahead --------------------------------------------------------------------------------------------------

def world(root, days=None):
    """Random minutes, funding and positioning data of 12 coins, and the lab's panel. With `days`, only what is known at
    the full hour of that panel's last grid row: 01:00 on its last day."""
    rng = np.random.default_rng(5)
    n = DAYS * 1440
    ts = D0 + np.arange(n) * MIN
    now = D0 + (DAYS if days is None else days - 1) * DAY_MS + (HOUR if days else 0)
    gap = (ts >= D0 + 50 * DAY_MS) & (ts < D0 + 51 * DAY_MS)  # no marks for a day, for any coin
    keep = (ts < now) & ~gap
    common, day = rng.normal(0, 5e-4, n), D0 + np.arange(DAYS) * DAY_MS
    marks, rows = [], []
    for s in NAMES:
        c = 100 * np.exp(np.cumsum(common + rng.normal(0, 6e-4, n)))
        wick = np.exp(np.abs(rng.normal(0, 3e-4, (2, n))))
        store_marks(root, s, ts[keep], c[keep], (c * wick[0])[keep], (c / wick[1])[keep])
        marks.append(c)
        rates = rng.normal(1e-4, 2e-4, DAYS * 3)
        rows += [(s, int(D0 + i * 8 * HOUR + 4), float(r), 100.0) for i, r in enumerate(rates)]
    futures.store_funding(root, EXCHANGE, [r for r in rows if r[1] < now + 5 * MIN])
    t5 = D0 + np.arange(DAYS * 288) * 5 * MIN
    for s in hourly.SYMBOLS:
        v = {c: np.exp(rng.normal(0, 0.2, len(t5))) for c in metrics.COLUMNS.values()}
        v["taker_ratio"][t5 == now] = 1e6  # this row is not complete before 5 minutes later
        write(root / "futures" / f"exchange={EXCHANGE}" / "metrics" / f"{s}.parquet",
              **{c: x[t5 <= now] for c, x in {"ts": t5, **v}.items()})
    c = np.column_stack(marks)
    close = np.vstack([np.full(len(NAMES), 100.0), c[np.arange(1, DAYS) * 1440 - 1]])
    fill, uni = c[np.arange(DAYS) * 1440 + 59], np.ones(close.shape, bool)
    uni[45:55, 3], uni[CUT:, 5] = False, False
    hole = np.isin(np.arange(DAYS), (50, 51))
    parts = close, fill, uni | True, np.zeros(close.shape), uni & ~hole[:, None], hole
    p = DailyPanel(day[:days], NAMES, ["A"] * len(NAMES), *(x[:days] for x in parts), {"lag_min": 60})
    return p, {"root": str(root), "start": 41, "cost": {"fee_bps": 5, "slippage_bps": 2}}


CUT = FIRST + 2 * EVERY + 1  # days: the last grid row is a refit, so learning from an incomplete outcome would show


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    return world(tmp_path_factory.mktemp("full")), world(tmp_path_factory.mktemp("cut"), CUT)


def installed(params):
    need = {"xgb": "xgboost", "logistic": "sklearn"}.get(params["model"])
    return pytest.mark.skipif(bool(need) and importlib.util.find_spec(need) is None, reason="needs requirements-ml.txt")


@pytest.mark.parametrize("family,params,fn", [
    pytest.param(*t, id=f"{t[0]}-{'-'.join(map(str, t[1].values()))}", marks=installed(t[1])) for t in hourly.GRID])
def test_a_forecast_and_a_day_do_not_change_when_the_future_is_cut_off(worlds, monkeypatch, family, params, fn):
    monkeypatch.setattr(core, "FIRST", FIRST)
    monkeypatch.setattr(core, "EVERY", EVERY)
    (p, ctx), (q, known) = worlds
    before = set(ctx)
    full, cut = fn(p, ctx, **params), fn(q, known, **params)
    key, = (k for k in set(ctx) - before if k[1] not in ("coins", "universe"))
    a, b = ctx[key][0], known[key][0]
    rows = len(b)
    assert rows == (CUT - 1) * (len(a) - 1) // (DAYS - 1) + 1 and np.isfinite(b[-1]).any()
    assert np.allclose(a[:rows], b, rtol=1e-9, atol=1e-12, equal_nan=True)
    assert np.nanstd(b) > 0
    days = len(cut["net"]) - 1  # the last day ends at a fill 5 minutes after the cut
    for k in ("net", "before_costs", "turnover", "funding", "gross"):
        assert np.allclose(full[k][:days], cut[k][:days], rtol=1e-9, atol=1e-12), k
    assert len(full["net"]) == DAYS - 1 - ctx["start"] and full["gross"].max() < 2  # 1, and what a held book drifts to


def test_a_market_without_minutes_stays_flat():
    p, x = market()
    for _, params, fn in hourly.GRID:
        r = fn(p, {**context(p, x), "start": 400, "cost": {}}, **params)
        assert len(r["net"]) == len(p.day) - 401 and not r["net"].any() and not r["turnover"].any()


def test_the_data_folder_comes_from_the_context_or_the_command_line(monkeypatch):
    monkeypatch.setattr("sys.argv", ["pradolab.xs", "learned", "--root", "E:/data", "--only", "hourly"])
    assert hourly.data_root({}) == "E:/data" and hourly.data_root({"root": "x"}) == "x"
