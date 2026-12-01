import itertools
import json
import math
import threading
import urllib.request

import numpy as np
import pytest

from tgbot.backtest.panel import Panel, build_panel, corr
from tgbot.record.store import compact_hour
from tgbot.record.wal import HOUR_MS, WalWriter
from tgbot.ui.server import Api, make_server

EX = "testex"
T0 = 1_700_000_000_000 // HOUR_MS * HOUR_MS


def trade(sym, agg, ts, price, usd):
    """A trade worth `usd` dollars (qty = usd / price), in the WAL row shape."""
    return (sym, agg, float(price), usd / price, agg * 10, agg * 10, int(ts), False)


def write(tmp_path, rows, compact=()):
    WalWriter(tmp_path, EX, fsync=False).write(rows)
    for h in compact:
        compact_hour(tmp_path, EX, h)


# --- the clock and previous-tick prices ----------------------------------------------------------------------------

def test_clock_crossing_previous_tick_nan_and_staleness(tmp_path):
    a = [(0, 1), (10, 2), (20, 3), (30, 4), (40, 5)]  # (ms after T0, price), $100 each
    rows = [trade("AAA", i, T0 + t, p, 100) for i, (t, p) in enumerate(a)]
    rows.append(trade("AAA", 5, T0 + 50, 6, 1000))  # crosses several multiples in one ms: still one bar
    rows += [trade("BBB", 0, T0 + 20, 50, 100), trade("BBB", 1, T0 + 35, 60, 60),
             trade("BBB", 2, T0 + 51, 999, 1)]  # after the last close: must not show up anywhere
    write(tmp_path, rows)
    # cumulative $ by ms: 100, 200, 400, 500, 560, 660, 1660; /150 crosses 1 at 10, 2 at 20, 3 at 30, 4 at 40, 11 at 50
    p = build_panel(tmp_path, EX, ["aaa", "BBB"], threshold=150)
    assert p.symbols == ["AAA", "BBB"] and p.threshold == 150
    assert (p.t_close - T0).tolist() == [10, 20, 30, 40, 50]
    np.testing.assert_array_equal(p.price[:, 0], [2, 3, 4, 5, 6])
    np.testing.assert_array_equal(p.price[:, 1], [np.nan, 50, 50, 60, 60])  # 60 at 35 is not seen at the close at 30
    np.testing.assert_array_equal(p.staleness[:, 0], [0, 0, 0, 0, 0])
    np.testing.assert_array_equal(p.staleness[:, 1], [np.nan, 0, 10, 5, 15])
    r = p.returns
    assert r.shape == (5, 2) and np.isnan(r[0]).all() and np.isnan(r[1, 1])
    assert r[1, 0] == pytest.approx(math.log(3 / 2)) and r[2, 1] == 0 and r[3, 1] == pytest.approx(math.log(60 / 50))


def random_trades(seed=7, hours=2):
    rng = np.random.default_rng(seed)
    rows = []
    for k, sym in enumerate(["AAA", "BBB", "CCC"]):
        n = 400 * (3 - k)  # AAA most active, CCC least
        ts = np.sort(rng.integers(T0, T0 + hours * HOUR_MS, n))
        price = 10 * (k + 1) * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        rows += [trade(sym, i, t, p, float(rng.uniform(50, 150))) for i, (t, p) in enumerate(zip(ts, price))]
    return rows


def reference(rows, symbols, threshold):
    """Plain-loop version of the clock: close at the end of each ms in which the cumulative $ crosses a multiple."""
    rows = sorted(rows, key=lambda r: (r[6], r[0], r[1]))
    closes, acc, k = [], 0.0, 0
    for ts, grp in itertools.groupby((r for r in rows if r[0] in symbols), key=lambda r: r[6]):
        acc += sum(r[2] * r[3] for r in grp)
        if math.floor(acc / threshold) > k:
            k = math.floor(acc / threshold)
            closes.append(ts)
    price = np.full((len(closes), len(symbols)), np.nan)
    for j, s in enumerate(symbols):
        mine = sorted((r[6], r[1], r[2]) for r in rows if r[0] == s)
        for i, t in enumerate(closes):
            seen = [p for ts, _, p in mine if ts <= t]
            if seen:
                price[i, j] = seen[-1]
    return np.array(closes), price


def test_matches_a_plain_loop_across_hours_segment_and_wal(tmp_path):
    rows = random_trades()
    write(tmp_path, rows, compact=[T0])  # hour 0 from a segment, hour 1 from the WAL; the clock carries over
    p = build_panel(tmp_path, EX, ["CCC", "AAA"], threshold=2_000)
    closes, price = reference(rows, ["CCC", "AAA"], 2_000)
    assert len(p.t_close) == len(closes) > 50
    np.testing.assert_array_equal(p.t_close, closes)
    np.testing.assert_array_equal(p.price, price)


def test_no_look_ahead_a_shorter_range_is_a_prefix(tmp_path):
    write(tmp_path, random_trades())
    full = build_panel(tmp_path, EX, ["AAA", "BBB", "CCC"], threshold=3_000)
    for end in (T0 + HOUR_MS // 3, T0 + HOUR_MS + 1234):
        part = build_panel(tmp_path, EX, ["AAA", "BBB", "CCC"], end_ms=end, threshold=3_000)
        n = len(part.t_close)
        assert 10 < n < len(full.t_close) and part.t_close[-1] < end
        np.testing.assert_array_equal(part.price, full.price[:n])
        np.testing.assert_array_equal(part.staleness, full.staleness[:n])


def test_top_n_bars_per_day_and_coarser_clock(tmp_path):
    rows = random_trades()
    write(tmp_path, rows)
    p = build_panel(tmp_path, EX, top=2, bars_per_day=24 * 30)
    usd = {s: sum(r[2] * r[3] for r in rows if r[0] == s) for s in ("AAA", "BBB")}
    assert p.symbols == ["AAA", "BBB"]  # the two biggest by dollar volume, biggest first
    assert p.threshold == pytest.approx(sum(usd.values()) / (2 / 24) / (24 * 30))
    assert abs(len(p.t_close) - 60) <= 1  # 2 hours at 30 bars per hour
    coarse = build_panel(tmp_path, EX, ["AAA", "BBB"], threshold=3 * p.threshold)
    np.testing.assert_array_equal(p.every(3).t_close, coarse.t_close)
    np.testing.assert_array_equal(p.every(3).price, coarse.price)
    with pytest.raises(ValueError):
        build_panel(tmp_path, EX, ["AAA"])  # neither threshold nor bars per day


def test_save_and_load_round_trip(tmp_path):
    write(tmp_path, random_trades())
    p = build_panel(tmp_path, EX, ["AAA", "BBB"], threshold=5_000)
    p.save(tmp_path / "out" / "p.npz")
    q = Panel.load(tmp_path / "out" / "p.npz")
    assert q.symbols == p.symbols and q.threshold == p.threshold
    for name in ("t_close", "price", "staleness"):
        np.testing.assert_array_equal(getattr(q, name), getattr(p, name))


# --- correlation and the Epps effect -------------------------------------------------------------------------------

def test_corr_is_pairwise_complete():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 3))
    x[:, 1] += x[:, 0]
    np.testing.assert_allclose(corr(x), np.corrcoef(x.T), atol=1e-12)
    x[:50, 2] = np.nan  # listed late: its pairs use the rows where both exist
    c = corr(x)
    assert c[0, 2] == pytest.approx(np.corrcoef(x[50:, 0], x[50:, 2])[0, 1])
    assert c[0, 1] == pytest.approx(np.corrcoef(x[:, 0], x[:, 1])[0, 1]) and np.diag(c).tolist() == [1, 1, 1]
    assert np.isnan(corr(np.c_[x[:, 0], np.zeros(200)])[0, 1])  # a column that never moves has no correlation


def correlated_walks(seed, rho, steps, dt_ms=500, sigma=1e-3):
    """Two latent log-price paths on a dt grid with correlated increments."""
    rng = np.random.default_rng(seed)
    z1, z2 = rng.normal(size=(2, steps))
    a = np.cumsum(sigma * z1)
    b = np.cumsum(sigma * (rho * z1 + math.sqrt(1 - rho ** 2) * z2))
    return T0 + np.arange(steps) * dt_ms, 100 * np.exp(a), 50 * np.exp(b)


def test_correlated_walks_on_the_common_clock(tmp_path):
    rho, steps = 0.6, 4 * 7200  # 4 hours of 500 ms steps
    ts, a, b = correlated_walks(3, rho, steps)
    rows = [trade("AAA", i // 2, ts[i], a[i], 1000) for i in range(0, steps, 2)]  # on even steps
    rows += [trade("BBB", i // 2, ts[i], b[i], 1000) for i in range(1, steps, 2)]  # on odd steps, 500 ms later
    write(tmp_path, rows, compact=[T0, T0 + HOUR_MS, T0 + 2 * HOUR_MS])
    p = build_panel(tmp_path, EX, ["AAA", "BBB"], threshold=60_000)  # about one bar per 30 s
    assert abs(len(p.t_close) - 480) <= 2 and np.nanmedian(p.staleness) <= 1000
    assert corr(p.returns)[0, 1] == pytest.approx(rho, abs=0.08)


def test_epps_effect_stale_prices_shrink_correlation(tmp_path):
    rho, steps = 0.9, 4 * 7200
    ts, a, b = correlated_walks(4, rho, steps)
    rng = np.random.default_rng(5)
    slow = [i for i in range(1, steps, 2) if rng.random() < 1 / 30]  # BBB: about every 30 s
    rows = [trade("AAA", i // 2, ts[i], a[i], 1000) for i in range(0, steps, 2)]
    rows += [trade("BBB", k, ts[i], b[i], 10) for k, i in enumerate(slow)]
    write(tmp_path, rows)
    p = build_panel(tmp_path, EX, ["AAA", "BBB"], threshold=990)  # a bar per AAA trade ($1000): one per second
    fine, coarse = corr(p.returns)[0, 1], corr(p.every(300).returns)[0, 1]  # every 300 bars: 5 minutes
    assert np.nanmedian(p.staleness[:, 1]) > 15_000  # BBB's price is tens of seconds old at a typical close
    assert fine < 0.1 < 0.6 < coarse < 1  # same latent correlation, very different measured ones


# --- UI ------------------------------------------------------------------------------------------------------------

def test_api_correlation_view_and_page(tmp_path):
    write(tmp_path, random_trades(), compact=[T0, T0 + HOUR_MS])
    api = Api(tmp_path)
    req = {"exchange": EX, "start": T0, "end": T0 + 2 * HOUR_MS, "top": 3, "size_mode": "bars_per_day",
           "size": 24 * 40, "coarse": 4}
    out = api.correlation(req)
    json.dumps(out, allow_nan=False)
    assert out["symbols"] == ["AAA", "BBB", "CCC"] and len(out["corr"]) == 3 and len(out["corr_coarse"]) == 3
    assert out["corr"][0][0] == 1 and out["info"]["bars"] > 50 and out["info"]["coarse"] == 4
    assert len(out["staleness_s"]) == 3 and out["info"]["median_staleness_s"] > 0
    assert api.correlation(req)["info"]["cached"]
    for bad in ({"top": 1}, {"end": None}, {"coarse": 1}):
        with pytest.raises(ValueError):
            api.correlation({**req, **bad})

    server = make_server(tmp_path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/panel.html").read()
        assert b"panel.js" in page and b"Epps" in page
        assert b"/api/correlation" in urllib.request.urlopen(base + "/panel.js").read()
        post = urllib.request.Request(base + "/api/correlation", json.dumps(req).encode(), method="POST")
        assert json.load(urllib.request.urlopen(post))["symbols"] == ["AAA", "BBB", "CCC"]
    finally:
        server.shutdown()
        server.server_close()
