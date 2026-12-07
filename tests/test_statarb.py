import math

import numpy as np
import pytest

from pradolab.backtest.multileg import backtest_legs
from pradolab.backtest.overfit import deflate_all, deflated_sharpe
from pradolab.backtest.panel import Panel
from pradolab.backtest.statarb import (
    _t975, adf_t, eg_critical, fill_prices, horizon_betas, join_days, load_days, pair_candidates, pairs_weights, pca_fit, pca_scores, pca_weights, run_trials, walk_forward,
)

DAY = 86_400_000
PER_DAY = 100
DT = DAY // PER_DAY


def clock(n):
    return np.arange(n, dtype=np.int64) * DT + DT - 1


def ou(rng, n, b, sigma):
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = b * x[i - 1] + rng.normal(0, sigma)
    return x


def coint_panel(seed=1, n=500, n_sym=5):
    """Random walks, except symbol 1 = 0.7 + 1.2 * symbol 0 + a fast mean-reverting spread (log prices)."""
    rng = np.random.default_rng(seed)
    logp = np.log(100) + np.cumsum(rng.normal(0, 0.01, (n, n_sym)), axis=0)
    logp[:, 1] = 0.7 + 1.2 * logp[:, 0] + ou(rng, n, 0.8, 0.01)
    return logp


def factor_panel(seed=2, n=800, n_sym=20, b=0.9):
    """Returns of a 2-factor model whose residuals are increments of OU processes (the planted mean reversion)."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0, [0.01, 0.005], (n, 2))
    load = np.column_stack([rng.uniform(0.5, 1.5, n_sym), rng.normal(0, 1, n_sym)])
    x = np.column_stack([ou(rng, n, b, 0.003) for _ in range(n_sym)])
    r = f @ load.T + np.diff(x, axis=0, prepend=0.0)
    return np.log(100) + np.cumsum(r, axis=0), x, f


def test_adf_rejects_stationary_and_has_the_right_size_on_unrelated_walks():
    rng = np.random.default_rng(0)
    assert adf_t(ou(rng, 400, 0.8, 1.0)) < eg_critical(400) - 2
    rejected = 0
    for _ in range(300):  # Engle-Granger on two independent random walks: about 5% at the 5% critical value
        y, x = np.cumsum(rng.normal(size=(2, 300)), axis=1)
        e = y - np.polyval(np.polyfit(x, y, 1), x)
        rejected += adf_t(e) < eg_critical(300)
    assert 0.01 <= rejected / 300 <= 0.10


def test_walk_forward_windows_are_contiguous_and_formation_comes_first():
    t = clock(550)
    folds = walk_forward(t, formation_days=2, trading_days=1)
    assert folds == [(0, 200, 300), (100, 300, 400), (200, 400, 500), (300, 500, 550)]
    assert walk_forward(t[:420], 2, 1) == [(0, 200, 300), (100, 300, 400), (200, 400, 420)]  # a prefix: same folds


def test_cointegrated_pair_is_found_and_traded_profitably_before_costs():
    logp = coint_panel()
    t = clock(len(logp))
    folds = walk_forward(t, 2, 1)
    cands = pair_candidates(logp, folds)
    for fold in cands:
        i, j, _, beta, _, tstat = fold[0]
        assert (i, j) == (0, 1) or (i, j) == (1, 0)
        assert tstat < eg_critical(200)
    betas = [f[0][3] if f[0][:2] == (1, 0) else 1 / f[0][3] for f in cands]
    assert np.mean(betas) == pytest.approx(1.2, rel=0.1)  # one fold's 200 bars are noisier than that
    w = pairs_weights(logp, folds, cands, entry=1.5, exit=0.0, stop=4.0, n_pairs=1)
    assert not w[:200].any() and np.abs(w).sum(axis=1).max() <= 1 + 1e-12
    assert (np.diff(w[:, 0]) != 0).sum() >= 10  # it trades
    res = backtest_legs(t, [f"S{k}" for k in range(5)], np.exp(logp), w, fee_bps=0, slippage_bps=0)
    assert res.metrics["total_return"] > 0.01
    assert np.sign(w[:, 0]).tolist() == (-np.sign(w[:, 1])).tolist()  # always one leg long, one short
    i, j, _, beta, _, _ = cands[0][0]  # first fold: $1 of i against $beta of j
    held = np.flatnonzero(w[200:300, i]) + 200
    np.testing.assert_allclose(w[held, j] / w[held, i], -beta)


def test_pca_recovers_the_planted_residual_mean_reversion():
    logp, x, _ = factor_panel()
    r = np.diff(logp, axis=0)[-300:]
    fit = pca_fit(r, k=2)
    true = x[-300:] - x[-300:].mean(axis=0)
    est = fit["resid"] - fit["resid"].mean(axis=0)
    corr = [np.corrcoef(est[:, i], true[:, i])[0, 1] for i in range(r.shape[1])]
    assert np.median(corr) > 0.9
    assert 0.8 < np.median(fit["b"]) < 0.97
    assert np.isfinite(fit["s"]).mean() > 0.8


def test_pca_strategy_is_factor_neutral_and_profitable_before_costs():
    logp, _, f = factor_panel(n=1000)
    t = clock(len(logp))
    folds = walk_forward(t, 3, 1)
    s, h, sizes = pca_scores(logp, folds, k=2, window=300)
    w = pca_weights(s, h, sizes, folds, entry=1.25, exit=0.5)
    assert not w[:300].any() and np.abs(w).sum(axis=1).max() <= 1 + 1e-9
    res = backtest_legs(t, [f"S{k}" for k in range(20)], np.exp(logp), w, fee_bps=0, slippage_bps=0)
    assert res.metrics["total_return"] > 0.005
    port = np.diff(np.log(res.equity))[300:]
    market = f[301:, 0]
    assert abs(np.cov(port, market)[0, 1] / market.var()) < 0.02  # long-only would be ~0.3 at this gross


def test_trading_window_data_never_changes_formation_choices():
    logp = coint_panel(seed=3)
    t = clock(len(logp))
    folds = walk_forward(t, 2, 1)
    m = 230  # inside the first trading window
    other = logp.copy()
    other[m:] += np.random.default_rng(9).normal(0, 0.05, other[m:].shape).cumsum(axis=0)
    ca, cb = pair_candidates(logp, folds), pair_candidates(other, folds)
    assert ca[0] == cb[0]
    for wa, wb in [(pairs_weights(logp, folds, ca, 2.0, 0.0, 4.0, 2), pairs_weights(other, folds, cb, 2.0, 0.0, 4.0, 2)),
                   (pca_weights(*pca_scores(logp, folds, 2, 150), folds, 1.25, 0.5),
                    pca_weights(*pca_scores(other, folds, 2, 150), folds, 1.25, 0.5))]:
        np.testing.assert_array_equal(wa[:m], wb[:m])


def test_random_walks_show_no_edge_after_deflation():
    rng = np.random.default_rng(11)
    logp = np.log(100) + np.cumsum(rng.normal(0, 0.01, (700, 8)), axis=0)
    rep = run_trials(clock(700), [f"S{k}" for k in range(8)], np.exp(logp), formation_days=2, trading_days=1,
                     pairs_grid={"entry": [1.5, 2.0], "exit": [0.0], "stop": [4.0], "n_pairs": [1, 3]},
                     pca_grid={"k": [1, 2], "window": [150], "entry": [1.25, 2.0], "exit": [0.5]},
                     fee_bps=0, slippage_bps=0)
    naive = max(deflated_sharpe(r) for r in rep["returns"].T)  # each trial judged alone
    assert naive > 0.95 and max(tr["dsr"] for tr in rep["trials"]) < 0.95  # the best looks real until deflated


def test_every_combination_counts_as_a_trial():
    logp = coint_panel(seed=5, n=400)
    grids = dict(pairs_grid={"entry": [1.5, 2.0, 2.5], "exit": [0.0], "stop": [4.0], "n_pairs": [1]},
                 pca_grid={"k": [1], "window": [100, 150], "entry": [1.25], "exit": [0.5]})
    rep = run_trials(clock(400), [f"S{k}" for k in range(5)], np.exp(logp), **grids)
    assert rep["n_trials"] == len(rep["trials"]) == 5 and rep["returns"].shape[1] == 5
    assert [tr["strategy"] for tr in rep["trials"]] == ["pairs"] * 3 + ["pca"] * 2
    np.testing.assert_allclose([tr["dsr"] for tr in rep["trials"]], deflate_all(rep["returns"], 5))
    np.testing.assert_allclose([tr["dsr_gross"] for tr in rep["trials"]], deflate_all(rep["returns_gross"], 5))
    start = rep["start_row"]  # every metric on the trading span, the sample DSR and PBO use
    assert [tr["bars"] for tr in rep["trials"]] == [400 - start] * 5
    np.testing.assert_allclose([tr["psr"] for tr in rep["trials"]],
                               [deflated_sharpe(r) for r in rep["returns"].T])
    assert {b["strategy"] for b in rep["baselines"]} == {"equal_weight"}  # no BTCUSDT here: no BTC hedge
    assert 0 <= rep["pbo"] <= 1


def test_btc_hedged_baseline_reports_beta_drift_per_fold():
    """Alts load 1.0 on BTC in formation and 1.5 in the trading windows: the hedge (formation beta) is short by 0.5,
    and that part of the hedged return is (realised - formation) x BTC."""
    rng = np.random.default_rng(6)
    n = 500
    btc = rng.normal(0, 0.01, n)
    load = np.where(np.arange(n) % PER_DAY < 50, 1.0, 1.5)  # first half of every day 1.0, second half 1.5
    load[:200] = 1.0
    r = np.column_stack([btc] + [load * btc + rng.normal(0, 0.002, n) for _ in range(3)])
    logp = np.log(100) + np.cumsum(r, axis=0)
    rep = run_trials(clock(n), ["BTCUSDT", "A", "B", "C"], np.exp(logp), formation_days=2, trading_days=1,
                     pairs_grid={"entry": [2.0], "exit": [0.0], "stop": [4.0], "n_pairs": [1]})
    assert {b["strategy"] for b in rep["baselines"]} == {"equal_weight", "btc_hedged"}
    first = rep["beta_folds"][0]
    assert len(rep["beta_folds"]) == 3 and first["beta_formation"] == pytest.approx(1.0, abs=0.05)
    assert first["beta_trading"] == pytest.approx(1.25, abs=0.1)
    for f in rep["beta_folds"]:
        assert f["hedged"] == pytest.approx(f["drift_part"] + f["residual"])
        assert f["drift_part"] == pytest.approx((f["beta_trading"] - f["beta_formation"]) * f["btc"])


def gap_returns(logp, rows):
    """Log returns with the panel's convention: NaN on the first row and on the rows right after a recording gap."""
    r = np.diff(logp, axis=0, prepend=np.nan)
    r[rows] = np.nan
    return r


def test_gap_rows_never_open_or_close_a_position():
    """The spread jumps far past the entry band across a recording gap (row 250). That return is NaN, so nothing
    fires on that row; the next row, a real one at the same level, may."""
    logp = coint_panel(seed=7)
    logp[250:, 1] += 0.2  # far beyond any band for the pair (0, 1)
    t = clock(len(logp))
    folds = walk_forward(t, 2, 1)
    r = gap_returns(logp, [250])
    cands = pair_candidates(logp, folds, returns=r)
    w = pairs_weights(logp, folds, cands, entry=2.0, exit=0.0, stop=40.0, n_pairs=1, returns=r)
    assert w[250].tolist() == w[249].tolist() and w[251].tolist() != w[250].tolist()
    s, h, _ = pca_scores(logp, folds, 2, 150, returns=r)
    assert np.isnan(s[250]).all() and np.isfinite(s[251]).any()


def test_pca_fits_complete_rows_only_and_leaves_out_late_listings():
    logp, _, _ = factor_panel(n=600)
    logp[:250, 3] = np.nan  # listed during the formation window of the first fold
    t = clock(len(logp))
    folds = walk_forward(t, 3, 1)
    r = gap_returns(logp, [320, 321])
    s, _, sizes = pca_scores(logp, folds, 2, 200, returns=r)
    assert np.isnan(s[300:400, 3]).all() and sizes[0] == 19  # not in the first fold's universe
    cols = [k for k in range(20) if k != 3]
    win = r[330 - 199:331][:, cols]
    np.testing.assert_allclose(s[330, cols], pca_fit(win[np.isfinite(win).all(axis=1)], 2)["s"], equal_nan=True)


def day_panel(t, price, next_price=None, next_ts=None, gap=None):
    price = np.asarray(price, dtype=float)
    nan = np.full(price.shape, np.nan)
    return Panel(np.asarray(t, dtype=np.int64), ["A", "B"], price, nan.copy(),
                 nan.copy() if next_price is None else np.asarray(next_price, dtype=float),
                 nan.copy() if next_ts is None else np.asarray(next_ts, dtype=float),
                 np.zeros(len(t), dtype=bool) if gap is None else np.asarray(gap), 1.0)


def test_join_days_carries_prices_over_midnight_and_flags_gaps_there():
    """Each day's panel restarts previous-tick prices, and its first row has no row before it to flag a gap."""
    nan = math.nan
    d0 = day_panel([10, 20, 30], [[1, nan], [2, 5], [3, 6]], gap=[False, False, True])
    d1 = day_panel([40, 50], [[nan, 7], [4, 8]])  # A has not traded yet when the new day's first bar closes
    d2 = day_panel([9_000, 9_010], [[5, 9], [6, 9]])  # a recording outage across the day boundary
    p = join_days([d0, d1, d2], gap_factor=30)
    np.testing.assert_array_equal(p.price, [[1, nan], [2, 5], [3, 6], [3, 7], [4, 8], [5, 9], [6, 9]])
    assert p.gap.tolist() == [False, False, True, False, False, True, False]
    assert np.isnan(p.returns[5]).all() and np.isfinite(p.returns[4]).all()


def test_fill_prices_need_a_trade_soon_after_the_close_and_before_the_next_one():
    p = day_panel([0, 100, 200], [[1, 1]] * 3, next_price=[[1.1, 1.2], [2.1, 2.2], [3.1, 3.2]],
                  next_ts=[[50, 150], [250, 130], [260, math.nan]])
    np.testing.assert_array_equal(fill_prices(p, max_delay_ms=100), [[1.1, math.nan],   # B: after the max delay
                                                                     [math.nan, 2.2],   # A: after the next close
                                                                     [3.1, math.nan]])  # B: no trade after the close


def test_pca_sizing_does_not_look_at_later_rows():
    """Two symbols that first get an s-score late in the fold must not shrink a position opened earlier: the scale
    is the fold's universe, known when the fold starts."""
    n, folds = 30, [(0, 5, 30)]
    s = np.full((n, 4), np.nan)
    s[5:, 0] = -2.0  # symbol 0 goes long at row 5
    late = s.copy()
    late[18:, 2:] = 0.0  # symbols 2 and 3 scored from row 18, inside the band
    h = np.zeros((n, 4, 4))
    w = pca_weights(s, h, [4], folds, 1.25, 0.5)
    np.testing.assert_array_equal(pca_weights(late, h, [4], folds, 1.25, 0.5), w)
    assert w[5, 0] == 0.25  # $1 out of a 4-symbol universe


def test_pca_exit_is_one_sided():
    """A long closes once s is back above -exit, it does not wait for |s| <= exit while s runs the other way."""
    s = np.array([[-1.4], [1.0], [2.5], [2.5]])
    w = pca_weights(s, np.zeros((4, 1, 1)), [1], [(0, 0, 4)], 1.25, 0.5)
    assert w[:, 0].tolist() == [1, 0, -1, -1]


def test_adf_lags_by_aic_keep_the_size_with_level_noise():
    """Noise on the price levels (bid-ask bounce) makes the differences MA(1); one fixed lag then rejects unrelated
    walks about 18% of the time at the 5% value. Lags chosen by AIC up to Schwert's maximum stay near 5-9%."""
    rng = np.random.default_rng(10)
    rejected = 0
    for _ in range(300):
        y, x = np.cumsum(rng.normal(size=(2, 300)), axis=1) + rng.normal(0, 1.0, (2, 300))
        e = y - np.polyval(np.polyfit(x, y, 1), x)
        rejected += adf_t(e) < eg_critical(300)
    assert rejected / 300 <= 0.12


def test_adf_skip_leaves_out_the_equations_that_use_a_skipped_difference():
    rng = np.random.default_rng(11)
    x = ou(rng, 200, 0.7, 1.0)
    skip = np.zeros(199, dtype=bool)
    skip[100] = True
    dx = np.diff(x)
    y, X = dx[1:], np.column_stack([x[1:-1], dx[:-1]])
    keep = ~(skip[1:] | skip[:-1])  # equation m uses dx[m + 1] and dx[m]
    coef, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
    e = y[keep] - X[keep] @ coef
    se = np.sqrt(e @ e / (keep.sum() - 2) * np.linalg.inv(X[keep].T @ X[keep])[0, 0])
    assert adf_t(x, lags=1, skip=skip) == pytest.approx(coef[0] / se)
    assert adf_t(x, lags=1, skip=np.zeros(199, dtype=bool)) == pytest.approx(adf_t(x, lags=1))


def test_positions_are_closed_at_the_end_and_pay_for_it():
    logp = coint_panel(seed=5, n=400)
    rep = run_trials(clock(400), [f"S{k}" for k in range(5)], np.exp(logp), fee_bps=10, slippage_bps=0,
                     pairs_grid={"entry": [1.5], "exit": [0.0], "stop": [4.0], "n_pairs": [1]})
    ew = next(b for b in rep["baselines"] if b["strategy"] == "equal_weight")
    assert ew["turnover"] > 1.5 and ew["fees"] > 15  # in and out: about 2x capital traded, 2 x 0.1% of it paid


def test_run_trials_passes_fill_price_to_the_engine():
    logp = coint_panel(seed=5, n=400)
    rep = run_trials(clock(400), [f"S{k}" for k in range(5)], np.exp(logp), fill_price=np.full(logp.shape, np.nan),
                     pairs_grid={"entry": [1.5], "exit": [0.0], "stop": [4.0], "n_pairs": [1]})
    assert all(m["turnover"] == 0 for m in rep["trials"] + rep["baselines"])  # no fill price: nothing fills


def test_horizon_betas_separate_a_lagged_response_and_drop_gap_buckets():
    """y follows x with half of the response one bar late: the bar beta is 1, the Dimson beta and the 50-bar beta
    about 1.5. A gap row drops its bucket at every horizon."""
    rng = np.random.default_rng(12)
    n = 5000
    x = rng.normal(0, 0.01, n)
    y = x + 0.5 * np.r_[0.0, x[:-1]] + rng.normal(0, 0.005, n)
    y[7] = np.nan
    bar, h10, h50, dim = horizon_betas(clock(n), y, x, (None, 10 * DT, 50 * DT), dimson_lags=2)
    assert (h10["horizon"], h50["horizon"], dim["horizon"]) == ("144 min", "12 h", "bar, Dimson +-2")
    assert bar["n"] == n - 1 and h10["n"] == n // 10 - 1 and h50["n"] == n // 50 - 1
    assert bar["lo"] < 1.0 < bar["hi"] and dim["lo"] < 1.5 < dim["hi"] and bar["hi"] < dim["lo"]
    assert h50["beta"] == pytest.approx(1.49, abs=0.1) and h50["se"] > dim["se"]
    assert _t975(7) == pytest.approx(2.3646, abs=1e-3) and _t975(1000) == pytest.approx(1.9623, abs=1e-3)


def test_load_days_takes_universe_and_clock_from_day_0_and_rebuilds_stale_cache(tmp_path, monkeypatch):
    import pradolab.backtest.panel as panel_mod
    calls = []

    def fake_build(root, exchange, symbols=None, start_ms=None, end_ms=None, top=50, threshold=None,
                   bars_per_day=None, **_):
        calls.append((symbols, start_ms, end_ms, top, threshold, bars_per_day))
        syms = symbols or ["AAA", "BBB"]
        t = np.array([start_ms + 1, start_ms + 2], dtype=np.int64)
        return Panel(t, list(syms), np.ones((2, 2)), np.zeros((2, 2)), np.ones((2, 2)), np.zeros((2, 2)),
                     np.zeros(2, dtype=bool), threshold or 123.0)

    monkeypatch.setattr(panel_mod, "build_panel", fake_build)
    d0 = 20 * DAY
    p = load_days(tmp_path, "ex", d0, d0 + 3 * DAY, 2, 10.0, str(tmp_path / "cache"))
    assert calls == [(None, d0, d0 + DAY, 2, None, 10.0), (["AAA", "BBB"], d0 + DAY, d0 + 2 * DAY, 50, 123.0, None),
                     (["AAA", "BBB"], d0 + 2 * DAY, d0 + 3 * DAY, 50, 123.0, None)]
    assert p.symbols == ["AAA", "BBB"] and len(p.t_close) == 6
    calls.clear()
    load_days(tmp_path, "ex", d0, d0 + 3 * DAY, 2, 10.0, str(tmp_path / "cache"))
    assert calls == []  # all cached
    assert not list((tmp_path / "cache").glob("*.npz"))  # one folder per exchange: venues never share cached days
    day1 = next((tmp_path / "cache" / "ex").glob("*from*"))
    Panel(np.array([1, 2]), ["AAA", "CCC"], np.ones((2, 2)), np.zeros((2, 2)), np.ones((2, 2)), np.zeros((2, 2)),
          np.zeros(2, dtype=bool), 123.0).save(day1)  # a cached day of another universe
    load_days(tmp_path, "ex", d0, d0 + 3 * DAY, 2, 10.0, str(tmp_path / "cache"))
    assert len(calls) == 1 and calls[0][0] == ["AAA", "BBB"]  # only that day is rebuilt
