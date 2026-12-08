import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pradolab.activity import data, har, profile

DAY_MS = 86_400_000
T0 = 1_796_256_000_000  # 2026-12-03 00:00 UTC


def calm_grid(days=10, seed=0):
    rng = np.random.default_rng(seed)
    return rng.poisson(1000, days * profile.DAY).astype(float)


def test_a_planted_funding_spike_shows_in_the_event_study_and_not_in_the_control():
    g = calm_grid()
    for d in range(10):
        for h in (0, 8, 16):
            c = d * profile.DAY + h * 60
            if c < len(g):
                g[c:c + 3] *= 4  # three busy minutes right after each settlement
    rel = profile.relative(g)
    off, f, n = profile.event_study(rel, T0, (0, 8, 16))
    _, c, _ = profile.event_study(rel, T0, (4, 12, 20))
    assert n >= 25
    assert f[off == 0][0] > 3.5 and abs(c[off == 0][0] - 1) < 0.1
    assert abs(f[off == -10][0] - 1) < 0.1


def test_bursts_merge_consecutive_hot_minutes_and_measure_the_move():
    g = calm_grid(2)
    i = 1000
    g[i:i + 4] = 6000
    px = np.full(len(g), 100.0)
    px[i + 3:] = 98.0
    eps, _ = profile.bursts(g, T0, k=3, window=360, prices=px)
    assert len(eps) == 1
    e = eps[0]
    assert e["start"] == T0 + i * 60_000 and e["minutes"] == 4 and abs(e["move_pct"] + 2) < 1e-9
    assert profile.start_minute_histogram(eps)[i % 60] == 1


def test_a_gap_in_the_recording_is_missing_not_zero():
    minute = T0 + np.array([0, 1, 3]) * 60_000
    t0, g = profile.grid(minute, np.array([5, 6, 7]))
    assert t0 == T0 and len(g) == profile.DAY and g[0] == 5 and np.isnan(g[2])


def test_weekly_profile_starts_on_monday():
    rel = np.ones(14 * profile.DAY)
    t0 = T0  # a Thursday
    rel[: profile.DAY] = 2.0  # Thursday's hours
    w = profile.weekly(rel, t0)
    assert w[3 * 24] == 1.5 and w[0] == 1.0  # Thursday 00 UTC averages the 2.0 week and the 1.0 week


def test_har_recovers_a_known_autoregression_and_beats_naive():
    rng = np.random.default_rng(1)
    y = np.zeros(4000)
    for t in range(24, len(y) - 1):
        y[t + 1] = 0.3 + 0.4 * y[t] + 0.3 * y[t - 5:t + 1].mean() + 0.2 * y[t - 23:t + 1].mean() + rng.normal(0, 0.2)
    f = har.fit_predict(y, (1, 6, 24))
    assert np.allclose(f["beta"][1:], [0.4, 0.3, 0.2], atol=0.08)
    test = np.arange(len(f["target"])) >= f["split"]
    assert har.r2(f["pred"], f["target"], test) > har.r2(y[:-1], f["target"], test)


def test_har_skips_rows_with_missing_history():
    y = np.random.default_rng(2).normal(size=500)
    y[100] = np.nan
    f = har.fit_predict(y, (1, 5, 22))
    assert not f["ok"][100:122].any() and f["ok"][122]


def test_realized_variance_sums_squared_returns_per_day():
    r = np.tile([0.01, -0.01], 288)  # two days of alternating 1% moves
    last = 100 * np.exp(np.concatenate([[0.0], np.cumsum(r)]))[:-1]
    rv = har.realized_variance(last)
    assert len(rv) == 2 and abs(rv[1] - 288 * 1e-4) < 1e-9


def test_last_per_block_takes_the_last_finite_value():
    v = np.array([1, 2, np.nan, np.nan, np.nan, np.nan, 5, np.nan, 7, np.nan])
    out = har.last_per_block(v, 5)
    assert out[0] == 2 and out[1] == 7


def test_hour_minutes_counts_all_and_symbols_and_keeps_the_last_price(tmp_path):
    h0 = T0 + 5 * 3_600_000
    t = pa.table({"symbol": ["BTCUSDT", "ETHUSDT", "BTCUSDT", "BTCUSDT"], "agg_id": [1, 2, 3, 4],
                  "price": [100.0, 10.0, 102.0, 101.0], "qty": [1.0, 2.0, 1.0, 1.0], "first_id": [1, 2, 3, 4],
                  "last_id": [1, 2, 3, 4], "ts": [h0 + 61_000, h0 + 1_000, h0 + 59_000, h0 + 30_000],
                  "is_sell": [False] * 4})
    p = tmp_path / "part-0.parquet"
    pq.write_table(t, p)
    m = data.hour_minutes(str(p), symbols=("BTCUSDT",))
    allk = m["symbol"] == "ALL"
    assert m["trades"][allk].tolist() == [3, 1] and m["usd"][allk][0] == 100 + 20 + 102 + 101 - 100
    b = m["symbol"] == "BTCUSDT"
    assert m["minute"][b].tolist() == [h0, h0 + 60_000] and m["last"][b].tolist() == [102.0, 100.0]


def test_multi_scale_hawkes_finds_the_branching_on_the_right_scale():
    from pradolab.activity import hawkes
    T = 15000.0
    t = hawkes.simulate(0.5, 0.8, 1.2, T, np.random.default_rng(3))
    f = hawkes.fit_multi(t, 0, T)
    assert abs(f["branching"] - 2 / 3) < 0.05
    assert max(range(len(f["betas"])), key=lambda k: f["branching_by_scale"][k]) == f["betas"].index(1.0)
    r = hawkes.compensator_residuals_multi(t, f["mu"], f["alphas"], f["betas"], 0)
    assert hawkes.ks_exp1(r) < 0.02


def test_walk_forward_har_only_uses_the_past():
    y = np.random.default_rng(4).normal(size=300)
    a = har.fit_predict(y, (1, 5, 22), refit=1)
    y2 = y.copy()
    y2[250:] += 100  # changing the future must not change earlier forecasts
    b = har.fit_predict(y2, (1, 5, 22), refit=1)
    assert np.allclose(a["pred"][:249], b["pred"][:249], equal_nan=True)
