"""The blocks of outside features, their timing, and the numbers of the ablation (TG-65)."""
import importlib.util
import math

import numpy as np
import pytest
from test_classics import DAY, context, cut, market

from pradolab.xs import outside
from pradolab.xs.learned import context as cx
from pradolab.xs.learned import core

date = lambda i: str(np.datetime64(int(i) * DAY, "ms").astype("datetime64[D]"))  # noqa: E731
boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")


def world(t, known=None, seed=5):
    """Outside data for the panel of `market`, whose coins are renamed to BTC, ETH and ten without a chain. From the day
    `known` on, everything that is not published by then is nonsense."""
    rng = np.random.default_rng(seed)

    def series(lag=2):
        v = np.exp(np.cumsum(rng.normal(0, 0.02, t)))
        return {date(i): float(x) if known is None or i + lag <= known else 1e6 for i, x in enumerate(v)}

    releases = [(outside.DAY_MS * d + 48_600_000, k) for d in range(9, t + 40, 30) for k in ("CPI", "NFP")]
    releases += [(cx.intraday.to_utc(d * DAY, "newyork", (14, 0)), "FOMC") for d in range(20, t + 40, 45)]
    out = {"stablecoins": {"USD": series()}, "tvl": {"Ethereum": series()},
           "views": {title: series() for title in ("Bitcoin", "Ethereum", "Cryptocurrency")},
           "macro": {s: series(outside.LAG.get(s, 2)) for s in outside.MACRO}}
    sessions = {k: np.random.default_rng(9).normal(0.01, 0.003, (3, t, 12)).astype(np.float32) for k in ("ret", "vol")}
    return {"outside": out | {"releases": sorted(releases)}, "sessions": sessions}


@pytest.fixture(scope="module")
def full():
    p, x = market()
    p.symbols[1] = "ETHUSDT"
    return p, x, context(p, x) | world(len(p.day))


@pytest.mark.parametrize("name", list(cx.BLOCKS))
def test_no_block_knows_the_future(full, name):
    p, x, ctx = full
    X, names = cx.table(p, ctx, name)
    assert X.shape == (*cx.slots(p)[1].shape, len(names)) and len(set(names)) == len(names)
    assert all(np.isfinite(X[600, :, i]).any() for i in range(len(names))), "a feature that is never there"
    q, y = cut(p, x, 640)
    q.funding[-1], q.fill[-1] = 9.0, np.nan
    later = context(q, y) | world(len(p.day), known=639)
    later["sessions"] = {k: v[:, :640] for k, v in ctx["sessions"].items()}
    assert np.allclose(cx.table(q, later, name)[0], X[:640], rtol=1e-4, atol=1e-5, equal_nan=True)


def test_slots_hold_the_universe_in_order(full):
    p, _, _ = full
    col, mask = cx.slots(p)
    for t in (0, 100, 450, 500, 650):
        assert col[t, mask[t]].tolist() == np.flatnonzero(p.universe[t]).tolist()


def test_sector_shares_by_hand(full):
    p, x, ctx = full
    f, m = cx.sectors(p, ctx)
    t, g = 620, np.array(p.sector)  # S9 (sector C) is out of the universe
    dollars = np.where(p.universe[t], x["volume"][t - 6:t + 1].mean(axis=0), 0)
    before = np.where(p.universe[t], x["volume"][t - 13:t - 6].mean(axis=0), 0)  # the same coins a week earlier
    c, total = dollars[g == "C"].sum(), dollars.sum()
    assert f["sector_share"][t, 8] == pytest.approx(math.log(c / total))
    assert f["sector_share_7"][t, 8] == pytest.approx(math.log(c / total / (before[g == "C"].sum() / before.sum())))
    assert f["share_of_sector"][t, 8] == pytest.approx(math.log(dollars[8] / c))
    assert np.isnan(f["share_of_sector"][t, 9])
    assert f["sector_hhi"][t, 8] == pytest.approx(((dollars[g == "C"] / c) ** 2).sum())
    assert m["sectors_hhi"][t] == pytest.approx(sum((dollars[g == s].sum() / total) ** 2 for s in "ABC"))
    assert m["btc_share"][t] == pytest.approx(math.log(dollars[0] / total))
    assert f["sector_ret_1"][t, 0] == pytest.approx(math.log1p(ctx["r"][t, :4].mean()))
    rose = p.close[t, [8, 10, 11]] > p.close[t - 7, [8, 10, 11]]
    assert f["sector_breadth"][t, 11] == pytest.approx(rose.mean())


def test_growth_and_release_days_by_hand(full):
    p, _, ctx = full
    f, m = cx.money(p, ctx)
    eth = ctx["outside"]["tvl"]["Ethereum"]
    grown = math.log(eth[date(598)] / eth[date(568)])  # row 600 knows day 598
    assert f["tvl_30"][600, 1] == pytest.approx(grown) and np.isnan(f["tvl_30"][:, 2:]).all()
    assert f["tvl_flow_30"][600, 1] == pytest.approx(grown - math.log(p.close[598, 1] / p.close[568, 1]), rel=1e-4)
    m = cx.macro(p, ctx)[1]
    cpi = [t for t, k in ctx["outside"]["releases"] if k == "CPI"]
    after, before = min(t for t in cpi if t > p.day[600]), max(t for t in cpi if t <= p.day[600])
    assert m["to_CPI"][600] == pytest.approx((after - p.day[600]) / DAY)
    assert m["since_CPI"][600] == pytest.approx((p.day[600] - before) / DAY)
    assert m["to_FOMC"].max() == 30 and m["to_FOMC"].min() >= 0
    x = {s: [ctx["outside"]["macro"][s][date(i)] for i in (598, 568)] for s in ("us2y", "us10y", "real10y")}
    assert m["curve"][600] == pytest.approx(x["us10y"][0] - x["us2y"][0])
    assert m["inflation_30"][600] == pytest.approx(x["us10y"][0] - x["real10y"][0] - x["us10y"][1] + x["real10y"][1])


def test_an_emergency_fed_cut_is_not_a_scheduled_release():
    ms = lambda s: int(np.datetime64(s, "ms").astype(np.int64))  # noqa: E731
    assert cx._scheduled(ms("2024-01-31T19:00")) and cx._scheduled(ms("2024-07-31T18:00"))
    assert not cx._scheduled(ms("2020-03-03T15:00"))


def test_without_outside_data_a_block_is_left_out(full):
    p, x, ctx = full
    bare = context(p, x)
    assert cx.table(p, bare, "money") is None and cx.table(p, bare, "sessions") is None
    assert np.array_equal(cx.book(p, bare, "line", "macro"), cx.book(p, bare, "line", "none"))
    fred = ctx["outside"] | {"macro": {"DGS2": {}, "DGS10": {}, "VIXCLS": {}}}  # a file stored before TG-73
    assert cx.macro(p, ctx | {"outside": fred}) is None
    assert not np.array_equal(cx.book(p, ctx, "line", "macro"), cx.book(p, ctx, "line", "none"))
    assert len(cx.inputs(p, ctx, "all")[1]) == sum(len(cx.table(p, ctx, n)[1]) for n in ("core", *cx.BLOCKS))


def test_the_book_is_neutral_and_renews_a_seventh_a_day(full):
    p, _, ctx = full
    w = cx.book(p, ctx, "line", "sectors")
    assert (w[:core.FIRST] == 0).all() and np.abs(w).sum(axis=1).max() <= 1 + 1e-9
    assert np.allclose(w.sum(axis=1), 0)
    assert np.abs(np.diff(w[core.FIRST + 7:500], axis=0)).sum(axis=1).max() <= 2 / 7 + 1e-9  # day 500 is a hole
    assert np.abs(w[500]).sum() > 0.5


def test_daily_ic_is_the_rank_correlation():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(3, 12))
    ic = cx.daily_ic(np.stack([y[0] ** 3, -y[1], np.full(12, np.nan)]), y)
    assert ic[0] == pytest.approx(1) and ic[1] == pytest.approx(-1) and np.isnan(ic[2])
    a, b = rng.normal(size=(1, 12)), rng.normal(size=(1, 12))
    rank = lambda v: np.argsort(np.argsort(v))  # noqa: E731
    assert cx.daily_ic(a, b)[0] == pytest.approx(np.corrcoef(rank(a[0]), rank(b[0]))[0, 1])


def test_paired_errors_cancel_what_both_series_share():
    rng = np.random.default_rng(1)
    shared, own = rng.normal(0, 1, 3000), rng.normal(0, 0.05, (2, 3000))
    diff, se, p = cx.paired(shared + own[0] + 0.02, shared + own[1], lambda m, s: m)
    assert diff == pytest.approx((own[0] - own[1]).mean() + 0.02)
    assert se == pytest.approx(0.05 * math.sqrt(2 / 3000), rel=0.25) and p < 0.01
    x = shared + 0.05
    ratio = lambda v: v.mean() / v.std() * math.sqrt(365)  # noqa: E731
    assert cx.paired(x, shared, cx.sharpe)[0] == pytest.approx(ratio(x) - ratio(shared))


@boosted
def test_a_planted_signal_shows_up_in_the_ablation(full):
    p, x, _ = full
    ctx = context(p, x) | world(len(p.day)) | {"start": 366}
    truth = np.nan_to_num(core.outcome(p, 7))
    ctx["sessions"]["ret"][0] = truth  # a block that knows the next week
    specs = [t for t in cx.GRID if t[1]["add"] in ("none", "sessions", "attention")]
    rep = cx.lab.run_trials(p, specs, start=366, ctx=ctx)
    rows = {(r["model"], r["add"]): r for r in cx.ablation(p, ctx, rep["trials"], rep["net"])}
    for model in cx.MODELS:
        d, se, pv = rows[model, "sessions"]["d_ic"]
        assert d > 0.3 and pv < 0.01 and rows[model, "sessions"]["d_sharpe"][0] > 2
        assert abs(rows[model, "attention"]["d_ic"][0]) < 0.1 and "d_ic" not in rows[model, "none"]
