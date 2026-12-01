import math

import numpy as np
import pytest

from tgbot.backtest.multileg import backtest_legs
from tgbot.backtest.overfit import deflate_all, deflated_sharpe
from tgbot.backtest.panel import Panel
from tgbot.backtest.statarb import (
    adf_t, eg_critical, fill_prices, join_days, pair_candidates, pairs_weights, pca_fit, pca_scores, pca_weights, run_trials, walk_forward,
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
    s, h = pca_scores(logp, folds, k=2, window=300)
    w = pca_weights(s, h, folds, entry=1.25, exit=0.5)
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
    s, h = pca_scores(logp, folds, 2, 150, returns=r)
    assert np.isnan(s[250]).all() and np.isfinite(s[251]).any()


def test_pca_fits_complete_rows_only_and_leaves_out_late_listings():
    logp, _, _ = factor_panel(n=600)
    logp[:250, 3] = np.nan  # listed during the formation window of the first fold
    t = clock(len(logp))
    folds = walk_forward(t, 3, 1)
    r = gap_returns(logp, [320, 321])
    s, _ = pca_scores(logp, folds, 2, 200, returns=r)
    assert np.isnan(s[300:400, 3]).all()  # not in the first fold's universe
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
