"""The blend of slow signals (Kahn 2018; Garleanu & Pedersen 2009) on numbers checked by hand."""
import numpy as np
import pytest

from pradolab.xs import lab, strategies
from pradolab.xs.classics import anomalies as an
from pradolab.xs.classics import blend as b
from pradolab.xs.classics import factors as f
from pradolab.xs.classics.alphas import book
from test_classics import context, market


@pytest.fixture(scope="module")
def full():
    p, x = market()
    return p, x, context(p, x)


def test_the_signals_rank_the_coins_like_the_rules_they_come_from():
    p, x = market()
    p.universe[500], p.hole[:] = p.universe[499], False  # no day is cut out here
    ctx = context(p, x)
    vol = strategies.ewma_vol(ctx["r"])
    paid = np.full(p.close.shape, np.nan)
    paid[1:] = np.where(np.isfinite(p.close[:-1]), p.funding[:-1], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = b.signals(p.close, paid, x, ctx["r"], ctx["market"], vol)
    fifths = lambda k, scale=1.0: f._fifths(s[k] * scale, p)  # noqa: E731
    weekly, monthly = lambda w: lab.every(w, 7), lambda w: f._monthly(p, w)  # noqa: E731
    same = [(strategies.reversal(p, ctx, 7), lab.long_short(s["reversal"] * vol, p.universe)),
            (strategies.xsmom(p, ctx, 28), weekly(lab.long_short(s["momentum"] * vol, p.universe))),
            (f.carry(p, ctx, 30), monthly(f._rank_book(np.round(s["carry"] * vol, 10), p))),
            (f.ivol(p, ctx, 30), monthly(fifths("ivol"))),
            (f.illiquidity(p, ctx, 365), monthly(fifths("illiquidity"))),
            (an.skewness(p, ctx, 30), weekly(fifths("skewness"))),
            (an.high52(p, ctx, 365), weekly(fifths("high52", vol))),
            (an.abnormal_turnover(p, ctx, 30, 365), weekly(fifths("turnover"))),
            (an.order_flow(p, ctx, 7), weekly(fifths("order_flow")))]
    assert len(same) == len(b.HORIZON) == len(s)
    for i, (theirs, ours) in enumerate(same):  # from row 400 on, where every coin has a volatility
        assert np.nansum(np.abs(theirs[400:])) > 0 and np.allclose(theirs[400:], ours[400:], equal_nan=True), i


def test_overlapping_signals_share_their_weight():
    score = [np.array([[1.0, 0, -1, 0]]), np.array([[0, 1.0, 0, -1]]), np.array([[1.0, -1, -1, 1]])]
    p = type("P", (), {"close": np.ones((1, 4))})
    d = {"live": np.array([True]), "mask": np.ones((1, 4), bool), "vol": np.ones((1, 4)), "score": score,
         "ic": np.array([[0.03, 0.03, 0.02]]), "corr": np.array([[[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1.0]]])}
    # C^-1 IC: 0.03 / 1.5 = 0.02 for the two that overlap, 0.02 for the third
    a, c, e = score
    assert np.allclose(b.blend(p, {"blend": d}, "cov"), book(a + c + e, d["vol"], d["mask"]))
    assert np.allclose(b.blend(p, {"blend": d}, "ic"), book(3 * a + 3 * c + 2 * e, d["vol"], d["mask"]))


def test_moments_by_hand():
    one = np.ones((1, 1, 1))
    # all the way every day: gain = variance = w^2, and the trade is the change of the signal, 2 (1 - 0.9) w^2
    assert np.allclose(np.ravel(b.moments(np.array([[0.1]]), one, np.array([[0.9]]), 1.0)), [0.01, 0.01, 0.002])
    # half of the way, a signal that is new every day: it counts half; y = y'/2 + s/4: V = (1/16) / (1 - 1/4) = 1/12
    gain, var, trade = b.moments(np.array([[1.0]]), one, np.array([[0.0]]), 0.5)
    assert np.allclose([gain[0], var[0]], [1 / 4, 1 / 12]) and np.isclose(trade[0], (1 / 4 + 1 / 12) / 4)
    assert np.isclose(b.shrinkage(0.25, 0.9), 1 / (1 + 0.1 * 0.75 / 0.25))  # eq. 18


@pytest.mark.parametrize("c", [0.5, 5, 50])
def test_a_quadratic_cost_gives_back_garleanu_and_pedersens_speed(c):
    weight, left = np.array([[0.02, 0.01, 0.015]]), np.array([[0.95, 0.8, 0.6]])
    corr = np.array([[[1, 0.4, -0.2], [0.4, 1, 0.1], [-0.2, 0.1, 1]]])
    rates = np.arange(1, 1001) / 1000

    def utility(k):
        gain, var, trade = b.moments(weight, corr, left, k)
        return (gain - var / 2 - c * trade / 2)[0]

    root = (np.sqrt(1 + 4 * c) - 1) / (2 * c)  # c k^2 + k = 1, their eq. 15 without discounting
    assert abs(rates[np.argmax([utility(k) for k in rates])] - root) <= 0.001


def test_speed_falls_with_the_cost_and_a_free_trade_goes_all_the_way():
    n = 5
    weight, corr = np.full((n, 1), 0.03), np.ones((n, 1, 1))
    k = b.speed(weight, corr, np.full((n, 1), 0.95), np.array([0, 0.005, 0.02, 0.05, 0.2]))
    assert k[0] == 1 and (np.diff(k) < 0).all()
    # a cost known by hand: at k = 1 the book pays 0.02 x sqrt(2 / pi x 0.1) x 0.03 of its gain of 0.0009
    gain, _, trade = b.moments(weight[:1], corr[:1], np.array([[0.95]]), 1.0)
    assert np.isclose(0.02 * np.sqrt(2 / np.pi * trade[0]) / gain[0], 0.02 * 0.2523 / 0.03, rtol=1e-3)


def test_walk_goes_part_of_the_way_from_where_prices_left_the_book():
    target = np.array([[0.5, -0.5]] * 3)
    w = b.walk(target, np.array([0.5, 0.5, 0.5]), np.array([[0, 0], [0.1, -0.1], [0, 0]]),
               np.array([[True, True], [True, True], [True, False]]))
    up, down = 0.25 * 1.1 / 1.05, -0.25 * 0.9 / 1.05  # the book earned 5%
    assert np.allclose(w[:2], [[0.25, -0.25], [(up + 0.5) / 2, (down - 0.5) / 2]])
    assert np.allclose(w[2], [(w[1, 0] + 0.5) / 2, -0.25])  # the coin that left was closed before the step


def test_carry_is_credited_with_the_funding_it_earns():
    p, x = market()
    p.funding[:] = np.linspace(-0.02, 0.02, p.funding.shape[1])  # 2% a day, paid by the last coin and to the first
    ctx = context(p, x)
    b.blend(p, ctx, "ic")
    assert ctx["blend"]["ic"][-1, list(b.HORIZON).index("carry")] * np.sqrt(30) > 0.5


def test_the_books_are_neutral_and_the_slow_one_trades_less(full):
    p, _, ctx = full
    w = {h: b.blend(p, ctx, h)[300:] for h in ("ic", "cov", "slow")}
    live = ~p.hole[300:]
    for h in ("ic", "cov"):
        assert np.allclose(np.abs(w[h][live]).sum(axis=1), 1) and np.allclose(w[h][live].sum(axis=1), 0)
    assert all(np.isnan(v[~live]).all() and np.isfinite(v[live]).all() for v in w.values())
    traded = {h: lab.evaluate(p, b.blend(p, ctx, h), start=300, R=ctx["R"])["metrics"] for h in ("cov", "slow")}
    per_dollar = [m["turnover_per_year"] / m["gross"] for m in (traded["cov"], traded["slow"])]
    assert per_dollar[1] < 0.7 * per_dollar[0]
