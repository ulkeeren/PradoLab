"""Rules of pradolab/xs/classics/regimes.py on data where the right answer is known (TG-59)."""
import numpy as np
import pytest

from pradolab.xs import lab
from pradolab.xs.classics import regimes as g
from pradolab.xs.panel import DAY_MS, DailyPanel


def panel(r, start="2020-12-31"):
    """One coin, BTC, with daily returns `r` (r[0] unused), no funding, always tradable."""
    r = np.asarray(r, dtype=float)[:, None]
    close = 100 * np.cumprod(1 + np.vstack([[[0.0]], r[1:]]), axis=0)
    day = int(np.datetime64(start, "ms").astype(np.int64)) + np.arange(len(r), dtype=np.int64) * DAY_MS
    ones = np.ones(r.shape, dtype=bool)
    p = DailyPanel(day, ["BTCUSDT"], ["A"], close, close, ones, np.zeros(r.shape), ones.copy(),
                   np.zeros(len(r), dtype=bool), {})
    return p, lab.context(p)


def chain(n, stay, seed=0):
    rng = np.random.default_rng(seed)
    s = [0]
    for u in rng.random(n - 1):
        s.append(s[-1] if u < stay[s[-1]] else 1 - s[-1])
    return np.array(s), rng


def test_transitions_counted_by_hand():
    # 0 0 0 1 1 0: from 0 -> 0, 0, 1; from 1 -> 1, 0
    a = g.count_transitions([0, 0, 0, 1, 1, 0])
    assert np.allclose(a, [[2 / 3, 1 / 3], [1 / 2, 1 / 2]]) and np.allclose(a.sum(axis=1), 1)


def test_one_step_of_the_filter_by_hand():
    # both states equally likely in the long run, the first return fits state 1 exp(0.5) times better:
    # state 0 is N(0, 1), state 1 is N(1, 1), x = 1 -> densities ratio 1 : exp(0.5)
    now, ahead, _ = g.hamilton_filter(np.array([1.0, 1.0]), ((0.9, 0.9), np.array([0.0, 1.0]), np.array([1.0, 1.0])))
    first = np.exp(0.5) / (1 + np.exp(0.5))
    assert ahead[0] == pytest.approx(0.5) and now[0] == pytest.approx(first)
    assert ahead[1] == pytest.approx(0.9 * first + 0.1 * (1 - first))  # stay in 1, or come from 0


def test_baum_welch_finds_the_hidden_chain():
    s, rng = chain(4000, (0.98, 0.95))
    x = np.where(s == 0, rng.normal(0.002, 0.01, 4000), rng.normal(-0.004, 0.04, 4000))
    th = (stay0, stay1), mu, var = g.baum_welch(x)
    assert stay0 == pytest.approx(0.98, abs=0.01) and stay1 == pytest.approx(0.95, abs=0.02)
    assert np.allclose(np.sqrt(var), [0.01, 0.04], rtol=0.1) and np.allclose(mu, [0.002, -0.004], atol=0.003)
    true = (0.98, 0.95), np.array([0.002, -0.004]), np.array([0.01, 0.04]) ** 2
    right = [((np.array(g.hamilton_filter(x, k)[0]) > 0.5) == s).mean() for k in (th, true)]
    assert right[1] > 0.9 and right[0] > right[1] - 0.01  # as good as knowing the true parameters


def test_hmm_leaves_the_market_in_the_wild_state():
    s, rng = chain(1200, (0.98, 0.95), seed=1)
    p, ctx = panel(np.where(s == 0, rng.normal(0.004, 0.01, 1200), rng.normal(-0.01, 0.05, 1200)))
    w = g.hmm(p, ctx, "calm")[400:, 0]
    assert w[s[400:] == 0].mean() > 0.9 and w[s[400:] == 1].mean() < 0.2
    assert (g.hmm(p, ctx, "calm")[:365] == 0).all()  # no model before a year of returns


def test_variance_ratio_against_known_processes():
    rng = np.random.default_rng(4)
    e = rng.normal(0, 1, (20000, 3))
    vol = np.exp(np.sin(np.arange(20000) / 50))[:, None]  # a random walk with changing volatility is still one
    x = e * vol
    trend = x[1:] + 0.5 * x[:-1]  # MA(1): rho(1) = 0.5 / 1.25 = 0.4, so VR(2) = 1 + rho(1) = 1.4
    back = x[1:] - 0.5 * x[:-1]
    assert np.allclose(g.variance_ratio(x, 2)[0], 1, atol=0.05)
    assert np.allclose(g.variance_ratio(trend, 2)[0], 1.4, atol=0.05) and (g.variance_ratio(trend, 2)[1] > 10).all()
    assert np.allclose(g.variance_ratio(back, 2)[0], 0.6, atol=0.05) and (g.variance_ratio(back, 2)[1] < -10).all()


def test_the_robust_z_rejects_a_random_walk_about_one_time_in_twenty():
    rng = np.random.default_rng(5)
    vol = np.exp(np.sin(np.arange(g.WINDOW) / 20))[:, None]
    z = g.variance_ratio(rng.normal(0, 0.03, (g.WINDOW, 4000)) * vol, g.Q)[1]
    assert 0.03 < (np.abs(z) > 1.96).mean() < 0.08


def test_vr_switch_follows_a_trending_coin_and_fades_a_reversing_one():
    e = np.random.default_rng(6).normal(0, 0.02, 900)
    for rho, side in ((0.5, 1), (-0.5, -1)):
        r = e.copy()
        for t in range(1, 900):
            r[t] += rho * r[t - 1]
        p, ctx = panel(r)
        w, trend = g.vr_switch(p, ctx, 1.96)[:, 0], g.bases(p, ctx)["trend8"][:, 0]
        assert (w[:365] == 0).all() and np.allclose(w[400:], side * trend[400:]) and np.abs(w[400:]).min() > 0
        assert np.sign(trend[-1]) == np.sign(np.log(p.close[-1, 0] / p.close[-9, 0]))


def test_vol_managed_scales_by_last_months_variance():
    # even months swing by 1% a day, odd months by 2%: variance is 4 times higher after an odd month
    month = g._month(np.datetime64("2020-12-31", "ms").astype(np.int64) + np.arange(-1, 599) * DAY_MS)
    swing = np.where(month % 2 == 0, 0.01, 0.02) * np.where(np.arange(600) % 2 == 0, 1, -1)
    p, ctx = panel(swing)
    w, dec = g.vol_managed(p, ctx, "equal_weight", cap=100)[:, 0], g._month(p.day)
    one = {m: w[dec == m] for m in np.unique(dec)[-2:]}
    a, b = (one[m] for m in sorted(one, key=lambda m: m % 2))  # a: an even month, which follows an odd (wild) one
    assert np.ptp(a) == np.ptp(b) == 0 and b[0] / a[0] == pytest.approx(4, rel=0.15)  # c moves a little
    assert g.vol_managed(p, ctx, "equal_weight", cap=0.5).max() == 0.5


def test_kelly_is_mean_over_variance_halved_and_capped():
    r = np.tile([0.06, -0.05], 400)  # mean 0.5%, sd 5.5% a day: f = 0.005 / 0.055^2 = 1.65
    p, ctx = panel(r)
    full, half = g.kelly(p, ctx, 1.0)[-1, 0], g.kelly(p, ctx, 0.5)[-1, 0]
    assert full == pytest.approx(0.005 / 0.055 ** 2, rel=0.05) and half == pytest.approx(full / 2)
    assert (g.kelly(p, ctx, 1.0)[:180] == 0).all() and g.kelly(p, ctx, 5.0).max() == 3.0
    assert (g.kelly(*panel(-r), 1.0) == 0).all()  # no edge, no bet


def test_book_returns_pay_funding_and_step_over_a_hole():
    p, ctx = panel([0, 0.10, 0.0, 0.21, 0.05])
    p.hole[2], p.universe[2] = True, False
    p.funding[:, 0] = [0.01, 0.02, 0.03, 0.04, 9.0]
    e = g.book_returns(p, ctx, np.where(p.universe, 1.0, 0.0))
    # row 3 carries the book of row 1 over the hole: the 21% move minus the funding of rows 1 and 2
    assert np.isnan(e[[0, 2]]).all() and np.allclose(e[[1, 3, 4]], [0.10 - 0.01, 0.21 - 0.05, 0.05 - 0.04])
