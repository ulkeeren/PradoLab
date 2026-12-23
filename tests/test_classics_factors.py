"""The factor rules on small markets where the right book is known by hand."""
import numpy as np
import pytest

from pradolab.xs import lab
from pradolab.xs.classics import factors as f
from pradolab.xs.panel import DailyPanel

DAY = 86_400_000
N = 11  # BTC and ten coins


def panel(r, funding=None):
    """A market from simple daily returns [T x N], starting on 2020-01-01."""
    r = np.asarray(r, dtype=float)
    close = 100 * np.cumprod(1 + r, axis=0)
    start = int(np.datetime64("2020-01-01", "ms").astype(np.int64))
    p = DailyPanel(start + np.arange(len(r), dtype=np.int64) * DAY, ["BTCUSDT"] + [f"S{j}USDT" for j in range(1, N)],
                   ["A"] * N, close, close, np.ones(r.shape, bool), np.zeros(r.shape) if funding is None else funding,
                   np.ones(r.shape, bool), np.zeros(len(r), bool), {})
    return p, lab.context(p)


def noise(t, seed=0):
    return np.random.default_rng(seed).normal(0, 0.02, (t, N))


def last(w):
    """The last book that was traded."""
    return w[~np.isnan(w).all(axis=1)][-1]


def test_rank_weights_by_hand_and_ties_share_a_rank():
    p, _ = panel(noise(2))
    w = f._rank_book(np.array([np.arange(N), [5] * 9 + [1, 9]], dtype=float), p)
    assert w[0] == pytest.approx((np.arange(N) - 5) / 30)  # distances 5+4+3+2+1 on each side
    assert w[1] == pytest.approx([0] * 9 + [-0.5, 0.5])  # nine equal signals sit in the middle: no position
    p.universe[:, :2] = False
    assert not f._rank_book(np.tile(np.arange(N, dtype=float), (2, 1)), p).any()  # nine coins are too few


def test_the_book_changes_on_the_first_day_of_a_month_that_has_data():
    p, _ = panel(noise(70))
    p.hole[31] = True  # 1 February
    w = f._monthly(p, np.ones((70, N)))
    assert np.flatnonzero(~np.isnan(w).all(axis=1)).tolist() == [0, 32, 60]  # 1 Jan, 2 Feb, 1 Mar


def test_carry_buys_the_coin_that_pays_and_ignores_the_funding_still_to_come():
    fund = np.full((61, N), 0.0003)
    fund[:, 1], fund[:, 2] = -0.001, 0.002  # holding S1 long earns 0.1% a day, S2 costs 0.2%
    fund[60] = -fund[60]  # settles after the decision of row 60
    p, ctx = panel(noise(61), fund)
    w = f.carry(p, ctx, days=30)[60]
    assert w[1] == pytest.approx(0.5) and w[2] == pytest.approx(-0.5) and not np.delete(w, [1, 2]).any()
    assert -w @ fund[59] == pytest.approx(0.5 * 0.001 + 0.5 * 0.002)  # both sides collect


def test_bab_holds_no_beta_and_more_dollars_long():
    b = np.linspace(0.5, 1.5, N)
    b[0] = 1.0
    p, ctx = panel(0.01 * np.random.default_rng(1).choice([-1, 1], (400, 1)) * b)
    beta = f.betas(ctx)[-1]
    assert beta == pytest.approx(0.6 * b + 0.4, abs=0.01)  # 40% of the way to 1: 0.5 becomes 0.7
    w = f.bab(p, ctx, days=365)
    t = np.flatnonzero(~np.isnan(w).all(axis=1))[-1]
    w, beta = w[t], f.betas(ctx)[t]
    assert w[w > 0] @ beta[w > 0] == pytest.approx(0.5) and w @ beta == pytest.approx(0)
    assert w[1] > 0 > w[-1] and w.sum() > 0


def test_ivol_and_max_short_the_wild_coin_and_the_lottery_ticket():
    x = noise(61)
    calm = x[:, :1] + x * np.linspace(0.1, 1, N)  # own noise grows with the column
    p, ctx = panel(calm)
    w = last(f.ivol(p, ctx, days=30))
    assert w[0] == 0 and w[1] == pytest.approx(0.25) and w[-1] == pytest.approx(-0.25)
    flat = np.tile([[0.01], [-0.01]], (31, N))[:61] * np.linspace(1, 2, N)
    flat[45, 3] = 0.40  # one jump inside the last 30 days
    p, ctx = panel(flat)
    w = last(f.max_lottery(p, ctx, days=30))
    assert w[3] == pytest.approx(-0.25) and w[0] == pytest.approx(0.25)


def test_illiquidity_is_the_return_per_dollar_traded():
    r = np.tile([[0.02], [-0.02]], (200, N))
    p, ctx = panel(r)
    ctx["ohlcv"] = {"volume": np.tile(1e6 * 2.0 ** np.arange(N), (400, 1))}
    assert f._mean(np.abs(ctx["r"]) / ctx["ohlcv"]["volume"], 365)[-1, 1] == pytest.approx(0.02 / 2e6)
    w = last(f.illiquidity(p, ctx, days=365))
    assert w[:2] == pytest.approx([0.25, 0.25]) and w[-2:] == pytest.approx([-0.25, -0.25])


def test_value_buys_what_fell_momentum_what_rose_and_the_mix_waits_for_both():
    r = np.tile(np.linspace(-0.004, 0.004, N), (800, 1))  # steady trends: the losers of 3 years also lost last year
    p, ctx = panel(r)
    v, m = f.value(p, ctx, **f.VALUE), f.momentum(p, ctx, **f.MOM)
    assert last(v) == pytest.approx(-last(m)) and last(m)[-1] == pytest.approx(5 / 30)
    assert not last(f.value_momentum(p, ctx, **f.VALUE, **f.MOM)).any()  # here they cancel exactly
    p, ctx = panel(noise(800))
    v, m, both = (np.nan_to_num(fn(p, ctx, **k)) for fn, k in
                  ((f.value, f.VALUE), (f.momentum, f.MOM), (f.value_momentum, {**f.VALUE, **f.MOM})))
    start = 547  # 1 July 2021: a year plus half a year of prices (momentum alone trades earlier)
    assert m[:start].any() and not both[:start].any() and both[start].any()
    assert both[start:] == pytest.approx((v + m)[start:] / 2)
