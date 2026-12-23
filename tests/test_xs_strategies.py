import numpy as np
import pytest

from pradolab.xs import lab
from pradolab.xs import strategies as st
from pradolab.xs.panel import DailyPanel

DAY = 86_400_000


def panel(price, sector, universe=None):
    price = np.asarray(price, dtype=float)
    t, n = price.shape
    uni = np.ones((t, n), dtype=bool) if universe is None else universe
    return DailyPanel(np.arange(t, dtype=np.int64) * DAY, ["BTCUSDT"] + [f"S{j}USDT" for j in range(1, n)],
                      list(sector), price, price, np.ones((t, n), dtype=bool), np.zeros((t, n)), uni,
                      np.zeros(t, dtype=bool), {})


def walks(t=220, n=8, seed=0, vol=0.03):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(0, vol, (t, n)), axis=0))


SECTORS = ["A", "A", "A", "B", "B", "B", "C", "C"]


def test_every_strategy_uses_only_the_past():
    p = panel(walks(), SECTORS)
    cut = 180
    q = DailyPanel(p.day[:cut], p.symbols, p.sector, p.close[:cut], p.fill[:cut], p.fresh[:cut], p.funding[:cut],
                   p.universe[:cut], p.hole[:cut], {})
    full, short = lab.context(p, beta_window=40), lab.context(q, beta_window=40)
    for family, params, fn in st.GRID:
        a, b = fn(p, full, **params)[:cut], fn(q, short, **params)
        assert np.array_equal(a, b, equal_nan=True), (family, params)


def test_tsmom_sign_and_vol_target():
    t = 120
    up = 100 * np.exp(np.cumsum(np.r_[0, np.tile([0.03, -0.01], (t - 1) // 2 + 1)[:t - 1]]))  # drifts up
    down = up[::-1].copy()
    p = panel(np.column_stack([up, down, up]), ["A", "A", "B"])
    ctx = lab.context(p)
    w = st.tsmom(p, ctx, lookback=30)
    vol = st.ewma_vol(ctx["r"])
    assert w[-1, 0] > 0 and w[-1, 1] < 0
    assert w[-1, 0] == pytest.approx(0.40 / vol[-1, 0] / 3)  # 40% target over the coin's vol, averaged over 3


def test_xsmom_and_reversal_pick_the_right_ends():
    t = 40
    trend = np.array([0.01, 0.005, 0.0, -0.005, -0.01, 0.002, -0.002, 0.004])
    price = 100 * np.exp(np.outer(np.arange(t), trend))
    p = panel(price, SECTORS)
    ctx = lab.context(p)
    w = st.xsmom(p, ctx, lookback=14, hold=1)
    assert w[-1, 0] > 0 and w[-1, 4] < 0 and w[-1].sum() == pytest.approx(0)
    assert np.isnan(st.xsmom(p, ctx, lookback=14, hold=7)[-2]).all() or np.isnan(st.xsmom(p, ctx, 14)[-1]).all()
    r = st.reversal(p, ctx, lookback=3)
    assert r[-1, 0] < 0 and r[-1, 4] > 0
    s = st.reversal(p, ctx, lookback=3, by_sector=True)
    for g in "ABC":  # sector-neutral: zero net in every sector
        assert s[-1, [k for k, x in enumerate(SECTORS) if x == g]].sum() == pytest.approx(0)


def test_ou_fit_recovers_the_half_life_and_trades_the_dislocation():
    rng = np.random.default_rng(4)
    b, t, window = 0.8, 400, 120
    x = np.zeros((t, 4))
    for k in range(1, t):
        x[k] = b * x[k - 1] + rng.normal(0, 0.01, 4)
    e = np.vstack([np.full((1, 4), np.nan), np.diff(x, axis=0)])
    s, half = st.ou_scores(e, np.ones_like(e, dtype=bool), window)
    assert np.nanmedian(half) == pytest.approx(np.log(2) / -np.log(b), rel=0.35)  # 3.1 days
    # push coin 0 down at the end (8 sd of a day): its s-score falls (towards a buy) and is the lowest; the shock
    # is also part of the fit (noise up, b nearer 1), so the score moves less than the shock
    e2 = e.copy()
    e2[-1, 0] -= 0.08
    s2, _ = st.ou_scores(e2, np.ones_like(e, dtype=bool), window)
    assert s2[-1, 0] < s[-1, 0] - 1 and s2[-1, 0] == np.nanmin(s2[-1])


def test_residual_mr_book_is_sector_and_beta_neutral():
    p = panel(walks(t=200, seed=5, vol=0.04), SECTORS)
    ctx = lab.context(p, beta_window=40)
    w = st.residual_mr(p, ctx, window=60, entry=1.0)
    rows = np.flatnonzero(np.abs(w).sum(axis=1) > 0)
    assert len(rows) > 10
    for t in rows:
        assert np.abs(w[t]).sum() == pytest.approx(1)
        assert w[t] @ ctx["beta"][t] == pytest.approx(0, abs=1e-9)
        for g in "ABC":
            assert w[t, [k for k, x in enumerate(SECTORS) if x == g]].sum() == pytest.approx(0, abs=1e-9)


def test_residual_mr_closes_a_coin_without_a_score_and_sees_through_a_hole():
    p = panel(walks(t=260, seed=5, vol=0.04), SECTORS)
    ctx = lab.context(p, beta_window=40)
    held = np.flatnonzero(st.residual_mr(p, ctx, window=60, entry=1.0)[150])[0]
    p.universe[151:153, held] = False  # leaves for two days: no full window, so no score, for the next 60
    ctx = lab.context(p, beta_window=40)
    states = []
    orig, st.lab.neutralize = st.lab.neutralize, lambda x, *a, **k: states.append(x) or orig(x, *a, **k)
    try:
        st.residual_mr(p, ctx, window=60, entry=1.0)
    finally:
        st.lab.neutralize = orig
    assert np.nansum(np.abs(states[0][153:211, held])) == 0  # it used to come back still long or short

    p = panel(walks(t=260, seed=5, vol=0.04), SECTORS)
    p.hole[150], p.universe[150] = True, False
    w = st.residual_mr(p, lab.context(p, beta_window=40), window=60, entry=1.0)
    assert (np.abs(w[151:200]).sum(axis=1) > 0).any()  # it used to be blind for a whole window after the hole
