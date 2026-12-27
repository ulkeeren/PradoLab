"""Dollar bars out of stored trades (TG-85)."""
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pradolab.backtest.data import DAY_MS, HOUR_MS
from pradolab.record.store import segment_path
from pradolab.xs import dollar as D
from pradolab.xs import ohlcv

D0 = int(np.datetime64("2026-01-26", "ms").astype(np.int64))


def store(root, exchange, symbol_trades):
    """{symbol: (ts, price, qty, is_sell)} into the recorder's layout."""
    rows = [(s, i, p, q, i, i, t, m) for s, x in symbol_trades.items() for i, (t, p, q, m) in enumerate(zip(*(v.tolist() for v in x)))]
    for h in sorted({r[6] // HOUR_MS for r in rows}):
        path = segment_path(root, exchange, h * HOUR_MS)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        some = [r for r in rows if r[6] // HOUR_MS == h]
        pq.write_table(pa.table({n: [r[k] for r in some] for k, n in enumerate(
            ("symbol", "agg_id", "price", "qty", "first_id", "last_id", "ts", "is_sell"))}), path)


def trades(seed, days, n, scale=1.0):
    r = np.random.default_rng(seed)
    ts = np.sort(D0 + r.integers(0, days * DAY_MS, n))
    return ts, 100 * np.exp(np.cumsum(r.normal(0, 1e-3, n))), scale * r.exponential(1, n), r.random(n) < 0.5


def candles(x):
    """`ohlcv.fetch` out of the stored trades: row t is the day that ended at midnight t."""
    def fetch(symbol, day):
        ts, price, qty, _ = x[symbol]
        out = np.full((len(day), len(ohlcv.FIELDS)), np.nan)
        for i, d in enumerate(day):
            k = (ts >= d - DAY_MS) & (ts < d)
            if k.any():
                out[i, list(ohlcv.FIELDS).index("volume")] = price[k] @ qty[k]
        return out
    return fetch


def by_hand(x, size):
    """One trade after the other: the bar closes with the trade that fills it; months are cut."""
    out, bar, done, month = [], None, 0.0, None
    for t, p, q, sell in zip(*(v.tolist() for v in x)):
        m = np.datetime64(t, "ms").astype("datetime64[M]")
        z = size[(t - D0) // DAY_MS]
        if m != month:
            out += [bar] if bar else []
            bar, done, month = None, 0.0, m
        if np.isnan(z):
            continue
        if bar is None:
            bar = [t, t, p, p, p, p, 0.0, 0.0, 0, 0]
        bar = [bar[0], t, bar[2], max(bar[3], p), min(bar[4], p), p, bar[6] + p * q, bar[7] + (0 if sell else p * q), bar[8] + 1, bar[9] + (not sell)]
        before, done = done, done + p * q / z
        if int(done) > int(before):
            out.append(bar)
            bar = None
    return out + ([bar] if bar else [])


def test_bars_are_those_of_a_loop_over_the_trades(tmp_path):
    """Over hours, days with another size, a month's end and trades bigger than a bar."""
    days, x = 12, {"AUSDT": trades(1, 12, 9000), "BUSDT": trades(2, 12, 700, 50.0)}
    store(tmp_path, D.LIVE, {**x, "BTCUSDC": trades(3, 12, 50)})
    D.build(str(tmp_path), 1, candles(x))
    got, end = D.load(str(tmp_path)), D0 + (days - 1) * DAY_MS  # the recorder's last day is not over
    assert set(got) == set(x)
    for s, (ts, price, qty, sell) in x.items():
        daily = np.bincount((ts - D0) // DAY_MS, price * qty)
        size = np.array([daily[max(0, d - D.DAYS):d].mean() if d >= D.MIN_DAYS else np.nan for d in range(days)]) / D.PER_DAY
        k = ts < end
        want = by_hand((ts[k], price[k], qty[k], sell[k]), size)
        assert len(want) > 300 and got[s]["t_open"][0] >= D0 + D.MIN_DAYS * DAY_MS
        np.testing.assert_allclose(np.column_stack([got[s][c] for c in D.FIELDS]), np.array(want), rtol=1e-9)


def test_the_size_of_a_day_knows_only_the_days_before():
    v = np.r_[np.nan, 0, np.arange(1.0, 50)]
    size = D.usual(v)
    assert np.isnan(size[:7]).all() and size[7] == 3 and size[50] == np.arange(19.0, 49).mean()
    later = v.copy()
    later[20:] = 1e9
    np.testing.assert_array_equal(D.usual(later)[:21], size[:21])


def test_the_history_goes_on_with_the_recorder_and_bars_merge(tmp_path):
    a, b = trades(1, 10, 4000), trades(1, 14, 9000)
    os.makedirs(tmp_path / "xs")
    days = D0 + np.arange(1, 11) * DAY_MS
    np.savez(tmp_path / "xs" / "ohlcv-2026-01-27-2026-02-05.npz", symbols=np.array(["AUSDT"]), volume=np.full((len(days), 1), 1e5))
    store(tmp_path, D.HISTORY, {"AUSDT": a}), store(tmp_path, D.LIVE, {"AUSDT": b})
    D.build(str(tmp_path), 1, candles({"AUSDT": b}))
    x = D.load(str(tmp_path))["AUSDT"]
    assert (np.diff(x["t_open"]) > 0).all() and (x["t_open"][1:] >= x["t_close"][:-1]).all()
    assert x["t_open"][0] >= D0 + D.MIN_DAYS * DAY_MS and x["t_close"][-1] > D0 + 12 * DAY_MS
    y, n = D.merge(x, 8), len(x["close"]) // 8
    assert len(y["close"]) == n and np.isclose(y["usd"][0], x["usd"][:8].sum()) and y["high"][-1] == x["high"][8 * n - 8:8 * n].max()
    assert (y["open"] == x["open"][:8 * n:8]).all() and (y["close"] == x["close"][7:8 * n:8]).all()


def test_an_unsorted_hour_is_sorted(tmp_path):
    x = trades(4, 1, 500)
    x[0][:] = np.sort(x[0] % HOUR_MS) + D0
    store(tmp_path, D.LIVE, {"BUSDT": x, "AUSDT": x})
    path = segment_path(tmp_path, D.LIVE, D0)
    want = D.hour_trades(tmp_path, D.LIVE, D0, None, None, None, D.LoadStats(), D.COLUMNS)
    t = pq.read_table(path)
    pq.write_table(t.take(np.random.default_rng(0).permutation(len(t))), path)
    got = D.hour_trades(tmp_path, D.LIVE, D0, None, None, None, D.LoadStats(), D.COLUMNS)
    assert set(got) == set(want) == {"AUSDT", "BUSDT"}
    for s in got:
        for c in D.COLUMNS:
            np.testing.assert_array_equal(got[s][c], want[s][c])
        np.testing.assert_array_equal(got[s]["ts"], x[0])


def test_stocks_have_a_history_of_their_own_beside_the_coins(tmp_path):
    x, later = {"AUSDT": trades(1, 40, 30_000), "BUSDT": trades(2, 40, 30_000)}, {"BUSDT": trades(3, 45, 30_000)}
    apart, together = tmp_path / "apart", tmp_path / "together"
    for root in (apart, together):  # the lab's candles know neither: both are asked for
        os.makedirs(root / "xs")
        np.savez(root / "xs" / "ohlcv-2026-01-27-2026-02-05.npz", symbols=np.array(["CUSDT"]), volume=np.ones((10, 1)))
    store(together, D.HISTORY, x)
    store(apart, D.HISTORY, {"AUSDT": x["AUSDT"]}), store(apart, D.TRADFI, {"BUSDT": x["BUSDT"]})
    for root in (apart, together):
        D.build(str(root), 1, candles(x))
    assert D.names(apart, D.HISTORY) == {"AUSDT"} and D.names(apart, D.TRADFI) == {"BUSDT"}
    a, b = D.load(apart), D.load(together)
    for s in x:
        assert len(b[s]["close"]) > 5000
        for c in D.FIELDS:
            np.testing.assert_array_equal(a[s][c], b[s][c])
    store(apart, D.LIVE, later)  # the recorder goes on where the published trades end
    D.build(str(apart), 1, candles(later))
    t, end = D.load(apart)["BUSDT"]["t_open"], b["BUSDT"]["t_close"][-1]
    assert (np.diff(t) > 0).all() and (t <= end).sum() == len(b["BUSDT"]["t_open"]) and t[-1] > D0 + 41 * DAY_MS
