"""The rules on a release's number (TG-67): decisions by hand, prices from trades, booking, and no look-ahead."""
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pradolab.macro import expect, store
from pradolab.macro.sources import et_ms, row
from pradolab.record.futures import mark_path
from pradolab.record.store import segment_path, write_segment
from pradolab.record.wal import HOUR_MS, hour_start
from pradolab.xs import release
from pradolab.xs.panel import DAY_MS, EXCHANGE, DailyPanel
from pradolab.xs.release import AT, Releases, quotes

MIN = 60_000
nan = math.nan


# --- decisions ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("score,move,plain,confirmed,fade", [
    (1.0, -0.01, -1, -1, 0),  # hawkish, and the price has fallen
    (1.5, 0.01, -1, 0, 0),  # hawkish, but it rose
    (-2.0, 0.01, 1, 1, 0),
    (-2.0, 0.0, 1, 0, 0),
    (0.7, 0.01, 0, 0, 0),  # neither large nor small
    (0.4, 0.01, 0, 0, -1),
    (-0.4, -0.01, 0, 0, 1),
    (nan, 0.01, 0, 0, 0),  # nothing to compare the number with
    (0.0, nan, 0, 0, 0),
])
def test_the_rules_by_hand(score, move, plain, confirmed, fade):
    assert (release.surprise(score, move), release.surprise_confirmed(score, move),
            release.small_surprise_fade(score, move)) == (plain, confirmed, fade)


def test_a_book_splits_the_equity():
    assert release.book(release.small_surprise_fade, 0.1, [0.01, -0.01]) == [-0.5, 0.5]


# --- prices ---------------------------------------------------------------------------------------------------------

def trades(rows):
    ts, px, sell = zip(*rows)
    return {"ts": np.array(ts), "price": np.array(px, float), "qty": np.ones(len(ts)), "is_sell": np.array(sell)}


def test_quotes_are_the_last_price_and_the_worst_one_of_the_next_second():
    c = trades([(1000, 100, False), (1999, 101, True), (2000, 102, False), (2500, 104, False), (2600, 99, True),
                (2900, 98, True), (3001, 110, False), (3002, 90, True)])
    assert quotes(c, [2000]).tolist() == [[101, 104, 98]]
    assert quotes(c, [2601]).tolist() == [[99, 110, 90]]  # both sides trade up to 3601
    assert quotes(c, [3002]).tolist()[0][:1] == [110] and np.isnan(quotes(c, [3002])[0, 1])  # nobody buys any more
    far = trades([(0, 100, False), (100_000, 105, False), (130_000, 103, True), (130_900, 102, True),
                  (131_500, 90, True)])
    assert np.isnan(quotes(far, [90_000])[0, 0])  # the last price is too old
    assert quotes(far, [99_000])[0, 1:].tolist() == [105, 103]  # the first seller comes 31 s later: only that trade


def one(price_in=100.0, price_out=102.0, coins=("BTCUSDT", "ETHUSDT"), ts=5 * DAY_MS + 13 * HOUR_MS, lag=60, hold=60,
        **kw):
    """One release whose trades were priced at the entry and the exit: buyers pay 0.1% and sellers get 0.05% less."""
    q = np.full((1, 2, len(AT), 3), nan)
    first = lag * 1000 + release.ORDER_MS
    q[0, :, AT.index(first)] = price_in, price_in * 1.001, price_in * 0.9995
    q[0, :, AT.index(first + hold * MIN)] = price_out, price_out * 1.001, price_out * 0.9995
    opens = np.full((1, 2, release.AFTER + 1), 100.0)
    return Releases(np.array([ts]), [{"score": 2.0, "kinds": ["CPI"], "z": {}, "surprise": {}, "rate_change": None}],
                    np.array([coins]), np.array([5]), q, np.zeros((1, 2, 2, 2)), opens, np.zeros((1, 2, 4)),
                    np.zeros((1, 2, 3)), **kw)


def panel(days=10, symbols=("BTCUSDT", "ETHUSDT"), hole=()):
    x = np.ones((days, len(symbols)))
    return DailyPanel(np.arange(days, dtype=np.int64) * DAY_MS, list(symbols), ["A"] * len(symbols), x, x, x > 0, x * 0,
                      x > 0, np.isin(np.arange(days), hole), {"lag_min": 60})


def booked(x, w, start=0, **cost):
    return release.evaluate(panel(), {"release": x, "start": start}, np.array([w]), 60, 60, **cost)


def test_a_long_by_hand():
    x = one(funding={"BTCUSDT": {"ts": np.array([5 * DAY_MS + 13 * HOUR_MS + 60_300, 5 * DAY_MS + 14 * HOUR_MS]),
                                 "rate": np.array([0.5, 0.0004])}})  # the first settles as we enter: not ours
    r = booked(x, [0.5, 0], fee_bps=5, slippage_bps=2)
    assert np.flatnonzero(r["net"]).tolist() == [5]
    fee = 0.0005 * 2.02
    slip = 0.001 + 0.0005 * 1.02  # what buyers paid at the entry, what sellers lost at the exit
    assert r["before_costs"][5] == pytest.approx(0.5 * (0.02 - 0.0004))
    assert r["net"][5] == pytest.approx(0.5 * (0.02 - 0.0004 - fee - slip))
    m = r["metrics"]
    assert (m["gross_bps"], m["funding_bps"], m["releases"], m["trades"], m["on_marks"]) == \
        (pytest.approx(200), pytest.approx(4), 1, 1, 0)
    assert m["slippage_bps"] == pytest.approx(7.5) and r["turnover"][5] == pytest.approx(1.01)
    assert r["gross"][5] == pytest.approx(0.5 / 24) and r["net_exp"][5] == r["gross"][5]


def test_a_short_pays_its_own_side_and_at_least_the_flat_slippage():
    r = booked(one(), [0, -1], fee_bps=0, slippage_bps=6)
    # sold 5 bps under the last price, so the flat 6 count; bought back 10 bps above it
    assert r["net"][5] == pytest.approx(-0.02 - 0.0006 - 0.001 * 1.02)


def test_a_coin_without_trades_is_priced_at_the_next_full_minutes_mark():
    x = one()
    x.quote[0, 0, 0] = 1.0  # a price at the release alone does not make the trade real
    x.quote[0, 0, 1:] = nan
    x.opens[0, 0, 1], x.opens[0, 0, 2], x.opens[0, 0, 62] = 100.5, 101, 103.02
    r = booked(x, [1, 0], fee_bps=5, slippage_bps=2)  # known at 60.3 s: in at minute 2, out at minute 62
    assert r["before_costs"][5] == pytest.approx(0.02) and r["fees"][5] == pytest.approx(0.0007 * 2.02)
    assert r["metrics"]["on_marks"] == 1
    assert x.move(60)[0, 0] == pytest.approx(0.005) and np.isnan(x.move(5)[0, 0])  # minutes do not show 5 s


def test_nothing_is_booked_before_the_start_or_after_the_last_row():
    assert not booked(one(), [1, 0], start=6)["turnover"].any()
    assert not booked(one(ts=9 * DAY_MS + 13 * HOUR_MS), [1, 0])["turnover"].any()
    assert booked(one(ts=5 * DAY_MS + HOUR_MS), [1, 0])["turnover"].nonzero()[0].tolist() == [5]


def test_the_standard_error_counts_releases_not_coins():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    m, se = release.mean_se(x, np.arange(200))
    assert (m, se) == (pytest.approx(x.mean()), pytest.approx(x.std(ddof=1) / 200 ** 0.5))
    assert release.mean_se(np.repeat(x, 5), np.repeat(np.arange(200), 5)) == (pytest.approx(m), pytest.approx(se))


def test_the_pool_is_ranked_on_the_volume_known_that_morning():
    names = ["AUSDT", "BTCUSDT", "CUSDT", "ETHUSDT"] + [f"X{i}USDT" for i in range(12)]
    p = panel(60, names, hole=[50])
    v = np.tile(np.arange(len(names), 0, -1.0), (60, 1))
    v[41:, 15] = 1e9  # traded only after the first release
    p.universe[50] = False
    p.universe[:, 2] = False
    coins, rows = release.pool(p, v, np.array([40 * DAY_MS + 5, 50 * DAY_MS + 5]))
    assert rows.tolist() == [40, 50]
    assert coins[0].tolist() == ["BTCUSDT", "ETHUSDT", "AUSDT"] + [f"X{i}USDT" for i in range(7)]
    assert coins[1].tolist() == ["BTCUSDT", "ETHUSDT", "X11USDT", "AUSDT"] + [f"X{i}USDT" for i in range(6)]


# --- the whole way from stored files ----------------------------------------------------------------------------------

D0 = et_ms(2024, 1, 1, 0, 0) - 5 * HOUR_MS
CPI = et_ms(2024, 2, 13)


def build(root, after=None):
    """Two coins with a trade a second around one CPI release; `after`: from this many ms after it, prices take off."""
    ts = np.arange(CPI - 5 * MIN, CPI + 70 * MIN, 1000) + 7
    rng = np.random.default_rng(3)
    hours = {}
    for s in ("BTCUSDT", "ETHUSDT"):
        px = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, len(ts))))
        px[ts >= CPI] *= 0.99
        if after is not None:
            px[ts >= CPI + after] *= np.linspace(1.5, 3, (ts >= CPI + after).sum())
        for i, (t, x) in enumerate(zip(ts.tolist(), px.tolist())):
            hours.setdefault(hour_start(t), []).append((s, i, x, 1.0 + i % 7, i, i, t, bool(i % 2)))
        minute = np.arange(CPI - 2 * DAY_MS, CPI + 90 * MIN, MIN)
        mark = 100 + np.sin(np.arange(len(minute)))
        if after is not None:
            mark[minute >= CPI + after] *= 3
        path = mark_path(root, EXCHANGE, s)
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"ts": minute, "open": mark}), path)
    for h, rows in hours.items():
        write_segment(rows, segment_path(root, release.TRADES, h))
    if store.load(root):
        return
    past = [row(f"us-cpi_mm-{i}", "CPI", "US", f"CPI m/m ({m} 2023)", et_ms(2023, i + 2, 10), actual=0.3, unit="% m/m")
            for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct".split())]
    past += [row("us-cpi_mm-x", "CPI", "US", "CPI m/m (Nov 2023)", et_ms(2023, 12, 12), actual=0.3, unit="% m/m"),
             row("us-cpi_mm-y", "CPI", "US", "CPI m/m (Dec 2023)", et_ms(2024, 1, 11) - DAY_MS * 20, actual=0.3,
                 unit="% m/m"),
             row("us-cpi_mm-z", "CPI", "US", "CPI m/m (Jan 2024)", CPI, actual=0.6, unit="% m/m")]
    store.save(root, "events", store.finish(past), store.EVENTS)
    months = [f"2023-{m:02d}" for m in range(1, 13)] + ["2024-01"]
    store.save(root, "nowcast", [{"series": "cpi_mm", "month": m, "date": "2023-01-01", "value": 0.2} for m in months],
               expect.NOWCAST)


def world():
    p = panel(60)
    p.day += D0
    return p, {"ohlcv": {"volume": np.ones((60, 2))}, "start": 0, "cost": {}}


def test_from_the_stored_trades_to_a_booked_short(tmp_path, monkeypatch):
    build(tmp_path)
    p, ctx = world()
    ctx["root"] = tmp_path
    r = release.GRID[2][2](p, ctx, lag=60, hold=5)
    x = ctx["release"]
    assert x.info[0]["score"] == pytest.approx(0.4 / 0.14826) and x.coins[0].tolist()[:3] == ["BTCUSDT", "ETHUSDT", ""]
    assert x.move(60)[0, 0] == pytest.approx(-0.01, abs=3e-3) and x.past[0, 0, 0] != 0
    m = r["metrics"]
    assert (m["trades"], m["releases"], m["on_marks"]) == (2, 1, 0) and r["net_exp"].sum() < 0
    at = lambda ms: pq.read_table(segment_path(tmp_path, release.TRADES, hour_start(ms)), filters=[  # noqa: E731
        ("symbol", "=", "BTCUSDT"), ("ts", "<", ms)])["price"].to_pylist()[-1]
    assert r["trades"]["gross"][0] == pytest.approx(1 - at(CPI + 360_300) / at(CPI + 60_300))
    monkeypatch.setattr(release, "_read_trades", None)  # a second load must not read the trades again
    again = release.load(tmp_path, p, ctx["ohlcv"]["volume"])
    assert all(np.array_equal(getattr(again, k), getattr(x, k), equal_nan=True)
               for k in ("quote", "flow", "opens", "past"))


@pytest.mark.parametrize("lag", release.LAGS)
def test_a_decision_does_not_know_what_happens_after_it(tmp_path, lag):
    seen = []
    for name, after in (("a", None), ("b", lag * 1000 - release.ORDER_MS)):
        build(tmp_path / name, after)
        p, ctx = world()
        x = release.load(tmp_path / name, p, ctx["ohlcv"]["volume"])
        i = release.LAGS.index(lag)
        seen.append((x.score(), x.move(lag)[:, :2], x.flow[:, :2, i], x.past[:, :2], x.trip(lag, 5)["ret"][:, :2]))
    for a, b in zip(seen[0][:4], seen[1][:4]):
        assert np.isfinite(a).all() and np.array_equal(a, b)
    assert (seen[1][4] > seen[0][4] + 0.05).all()  # the outcome does change


def test_every_trial_is_in_the_grid_once():
    names = [(f, tuple(p.items())) for f, p, _ in release.GRID]
    assert len(names) == len(set(names)) == 8
