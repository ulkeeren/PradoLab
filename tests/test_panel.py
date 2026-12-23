import itertools
import json
import math
import sys
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pytest

from pradolab.backtest import panel as panel_mod
from pradolab.backtest.data import DAY_MS
from pradolab.backtest.panel import Panel, build_panel, corr
from pradolab.record.store import compact_hour
from pradolab.record.wal import HOUR_MS, WalWriter
from pradolab.ui import correlation as correlation_mod
from pradolab.ui.server import Api, make_server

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
    # the first trade strictly after each close: where a decision taken at the close could fill at the earliest
    np.testing.assert_array_equal(p.next_price[:, 0], [3, 4, 5, 6, np.nan])
    np.testing.assert_array_equal(p.next_price[:, 1], [50, 60, 60, 999, 999])
    np.testing.assert_array_equal(p.next_ts[:, 1] - T0, [20, 35, 35, 51, 51])
    assert not p.gap.any()
    assert len(build_panel(tmp_path, EX, ["AAA", "BBB"], threshold=150, max_bars=5).t_close) == 5
    with pytest.raises(ValueError, match="bars"):
        build_panel(tmp_path, EX, ["AAA", "BBB"], threshold=150, max_bars=4)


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
    price, stale, nxt, nxt_ts = (np.full((len(closes), len(symbols)), np.nan) for _ in range(4))
    for j, s in enumerate(symbols):
        mine = sorted((r[6], r[1], r[2]) for r in rows if r[0] == s)
        for i, t in enumerate(closes):
            seen = [(ts, p) for ts, _, p in mine if ts <= t]
            if seen:
                stale[i, j], price[i, j] = t - seen[-1][0], seen[-1][1]
            later = [(ts, p) for ts, _, p in mine if ts > t]
            if later:
                nxt_ts[i, j], nxt[i, j] = later[0]
    return np.array(closes), price, stale, nxt, nxt_ts


@pytest.mark.parametrize("start", [None, T0 + 17 * 60_000 + 123])  # a start inside the first hour
def test_matches_a_plain_loop_across_hours_segment_and_wal(tmp_path, start):
    rows = random_trades()
    write(tmp_path, rows, compact=[T0])  # hour 0 from a segment, hour 1 from the WAL; the clock carries over
    p = build_panel(tmp_path, EX, ["CCC", "AAA"], start_ms=start, threshold=2_000)
    closes, price, stale, nxt, nxt_ts = reference([r for r in rows if r[6] >= (start or 0)], ["CCC", "AAA"], 2_000)
    assert len(p.t_close) == len(closes) > 40
    np.testing.assert_array_equal(p.t_close, closes)
    np.testing.assert_array_equal(p.price, price)
    np.testing.assert_array_equal(p.staleness, stale)  # rows in hour 1 still see hour-0 trades
    np.testing.assert_array_equal(p.next_price, nxt)
    np.testing.assert_array_equal(p.next_ts, nxt_ts)


def test_next_trade_waits_across_hours(tmp_path):
    rows = [trade("AAA", i, T0 + i * 60_000, 100 + i, 1000) for i in range(180)]  # every minute for 3 hours
    rows += [trade("BBB", 0, T0 + 5_000, 7, 1), trade("BBB", 1, T0 + 2 * HOUR_MS + 30_000, 8, 1)]  # silent in hour 1
    write(tmp_path, rows, compact=[T0])
    p = build_panel(tmp_path, EX, ["AAA", "BBB"], threshold=1000)
    assert p.t_close[0] == T0 and p.next_price[0, 1] == 7  # closed before BBB's first trade
    waiting = (p.t_close > T0 + 5_000) & (p.t_close < T0 + 2 * HOUR_MS + 30_000)  # through the silent hour 1
    assert waiting.sum() > 100 and (p.next_price[waiting, 1] == 8).all()
    assert (p.next_ts[waiting, 1] == T0 + 2 * HOUR_MS + 30_000).all()
    assert np.isnan(p.next_price[p.t_close >= T0 + 2 * HOUR_MS + 30_000, 1]).all()


@pytest.mark.parametrize("start", [None, T0 + 1_000_003])
def test_no_look_ahead_a_shorter_range_is_a_prefix(tmp_path, start):
    write(tmp_path, random_trades())
    full = build_panel(tmp_path, EX, ["AAA", "BBB", "CCC"], start_ms=start, threshold=2_000)
    for end in (T0 + HOUR_MS // 2, T0 + HOUR_MS + 1234):
        part = build_panel(tmp_path, EX, ["AAA", "BBB", "CCC"], start_ms=start, end_ms=end, threshold=2_000)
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
    for k in (0, -1):  # every(-1) would reverse time
        with pytest.raises(ValueError):
            p.every(k)


def steady(sym, hours, every_ms, usd=1000, seed=0, skip=()):
    """A random walk trading every `every_ms` in the given hours, except inside the `skip` (start, end) windows."""
    ts = [T0 + h * HOUR_MS + k for h in hours for k in range(0, HOUR_MS, every_ms)]
    ts = [t for t in ts if not any(a <= t < b for a, b in skip)]
    price = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 1e-3, len(ts))))
    return [trade(sym, i, t, p, usd) for i, (t, p) in enumerate(zip(ts, price))]


def test_returns_spanning_a_missing_hour_are_nan(tmp_path):
    hours = (0, 1, 3, 4)  # the recorder was down for hour 2: no segment, no WAL
    write(tmp_path, steady("AAA", hours, 10_000, seed=1) + steady("BBB", hours, 10_000, seed=2))
    p = build_panel(tmp_path, EX, ["AAA", "BBB"], threshold=240_000)  # about 3 bars per hour, 20 min each
    after = int(np.searchsorted(p.t_close, T0 + 3 * HOUR_MS))  # the first bar after the outage: 80 min long
    assert 10 <= len(p.t_close) and np.flatnonzero(p.gap).tolist() == [after]
    r = p.returns
    assert np.isnan(r[after]).all() and np.isfinite(r[1:after]).all() and np.isfinite(r[after + 1:]).all()
    c = p.every(2)  # a coarse bar whose span holds the gap is NaN too
    assert np.flatnonzero(c.gap).tolist() == [after // 2] and np.isnan(c.returns[after // 2]).all()


def test_returns_spanning_an_outage_inside_an_hour_are_nan(tmp_path):
    hole = (T0 + 20 * 60_000, T0 + 50 * 60_000)
    write(tmp_path, steady("AAA", (0, 1), 1000, skip=[hole]))
    p = build_panel(tmp_path, EX, ["AAA"], threshold=10_000)  # about 10 s per bar
    assert np.flatnonzero(p.gap).tolist() == [int(np.searchsorted(p.t_close, hole[1]))]
    assert np.isfinite(p.returns[1:]).sum() == len(p.t_close) - 2


def test_save_and_load_round_trip(tmp_path):
    write(tmp_path, random_trades())
    p = build_panel(tmp_path, EX, ["AAA", "BBB"], threshold=5_000)
    path = p.save(tmp_path / "out" / "p")  # .npz is added, and the path says so
    assert path.endswith("p.npz")
    q = Panel.load(path)
    assert q.symbols == p.symbols and q.threshold == p.threshold
    for name in ("t_close", "price", "staleness", "next_price", "next_ts", "gap"):
        np.testing.assert_array_equal(getattr(q, name), getattr(p, name))


def test_cli_rejects_a_zero_threshold_and_prints_the_saved_path(tmp_path, monkeypatch, capsys):
    write(tmp_path, random_trades())
    start = datetime.fromtimestamp(T0 / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M")
    args = ["pradolab.backtest.panel", "--root", str(tmp_path), "--exchange", EX, "--start", start, "--top", "2"]
    monkeypatch.setattr(sys, "argv", args + ["--threshold", "0"])
    with pytest.raises(SystemExit):
        panel_mod.main()
    monkeypatch.setattr(sys, "argv", args + ["--threshold", "5000", "--save", str(tmp_path / "x")])
    panel_mod.main()
    out = capsys.readouterr().out
    assert f"saved {tmp_path / 'x.npz'}" in out and (tmp_path / "x.npz").exists()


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


def test_corr_needs_enough_rows_and_complete_rows_give_a_psd_matrix():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(300, 3))
    x[5:, 2] = np.nan  # only 5 rows overlap: too few for a number
    assert np.isnan(corr(x)[0, 2]) and np.isfinite(corr(x, min_obs=3)[0, 2]) and np.isfinite(corr(x)[0, 1])
    y = rng.normal(size=(40, 3))
    y[:20, 0], y[20:, 1] = np.nan, np.nan  # pairwise blocks that cannot come from one covariance
    y[:20, 1], y[20:, 0] = y[:20, 2], -y[20:, 2]
    assert np.linalg.eigvalsh(np.nan_to_num(corr(y, min_obs=2))).min() < -0.1  # pairwise is not PSD
    z = rng.normal(size=(200, 4))
    z[:30, 3] = np.nan
    c = corr(z, complete=True)  # PCA: only rows where every column exists
    np.testing.assert_allclose(c, np.corrcoef(z[30:].T), atol=1e-12)
    assert np.linalg.eigvalsh(c).min() > -1e-12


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
           "size": 24 * 40, "coarse": 2}
    out = api.correlation(req)
    json.dumps(out, allow_nan=False)
    assert out["symbols"] == ["AAA", "BBB", "CCC"] and len(out["corr"]) == 3 and len(out["corr_coarse"]) == 3
    assert out["corr"][0][0] == 1 and out["info"]["bars"] > 50 and out["info"]["coarse"] == 2
    assert len(out["staleness_s"]) == 3 and out["info"]["median_staleness_s"] > 0
    assert api.correlation(req)["info"]["cached"]
    for bad in ({"top": 1}, {"end": None}, {"coarse": 1}):
        with pytest.raises(ValueError):
            api.correlation({**req, **bad})
    thr = api.correlation({**req, "size_mode": "threshold", "size": 2_000})
    ref = build_panel(tmp_path, EX, ["AAA", "BBB", "CCC"], T0, T0 + 2 * HOUR_MS, threshold=2_000)
    assert thr["info"]["bars"] == len(ref.t_close) > 100

    server = make_server(tmp_path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/panel.html").read()
        assert b"panel.js" in page and b"Epps" in page
        js = urllib.request.urlopen(base + "/panel.js").read()
        assert b"fetch('api/correlation'" in js and b"'Content-Type': 'application/json'" in js
        post = urllib.request.Request(base + "/api/correlation", json.dumps(req).encode(), method="POST",
                                      headers={"Content-Type": "application/json"})  # the server refuses non-JSON POSTs
        assert json.load(urllib.request.urlopen(post))["symbols"] == ["AAA", "BBB", "CCC"]
        huge = json.dumps(req).replace(f'"start": {T0}', '"start": 1e400').encode()  # json reads it as inf
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(base + "/api/correlation", huge, method="POST",
                                                          headers={"Content-Type": "application/json"}))
        assert e.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_api_correlation_bounds(tmp_path, monkeypatch):
    write(tmp_path, random_trades(), compact=[T0])
    api = Api(tmp_path)
    req = {"exchange": EX, "start": T0, "end": T0 + 2 * HOUR_MS, "top": 3, "size_mode": "threshold", "size": 2_000,
           "coarse": 4}
    assert api.correlation(req)["info"]["bars"] >= 120  # valid as it stands
    bad = [{"end": T0 + 32 * DAY_MS}, {"end": T0}, {"size": "nan"}, {"size": "inf"}, {"start": float("inf")},
           {"coarse": 10_000}, {"size_mode": "bars_per_day", "size": 1e12}]
    for b in bad:
        with pytest.raises(ValueError):
            api.correlation({**req, **b})
    monkeypatch.setattr(correlation_mod, "MAX_CELLS", 3 * 20)  # 20 bars of 3 symbols; this range makes about 120
    with pytest.raises(ValueError, match="bars"):
        api.correlation(req)


def test_api_correlation_builds_one_panel_at_a_time(tmp_path, monkeypatch):
    write(tmp_path, random_trades(), compact=[T0, T0 + HOUR_MS])
    calls, entered = [], threading.Event()

    def slow_build(*a, **kw):
        calls.append(1)
        entered.set()
        threading.Event().wait(0.3)
        return build_panel(*a, **kw)

    monkeypatch.setattr(correlation_mod, "build_panel", slow_build)
    api = Api(tmp_path)
    req = {"exchange": EX, "start": T0, "end": T0 + 2 * HOUR_MS, "top": 3, "size_mode": "threshold", "size": 2_000,
           "coarse": 4}
    out = []
    first = threading.Thread(target=lambda: out.append(api.correlation(req)))
    first.start()
    entered.wait(5)
    second = api.correlation(req)  # waits for the first build, then reads it from the cache
    first.join()
    assert len(calls) == 1 and second["info"]["cached"] and second["symbols"] == out[0]["symbols"]
