import numpy as np
import pytest

from pradolab.backtest.engine import Market
from pradolab.backtest.multileg import backtest_legs
from pradolab.record.futures import store_funding, store_mark
from pradolab.xs import lab
from pradolab.xs import sectors as sec
from pradolab.xs.panel import DailyPanel, build, monthly_universe

DAY = 86_400_000
MIN = 60_000
D0 = 1_704_067_200_000  # 2024-01-01 00:00 UTC


def make_panel(fill, close=None, funding=None, universe=None, sector=None, hole=None):
    fill = np.asarray(fill, dtype=float)
    t, n = fill.shape
    return DailyPanel(D0 + np.arange(t, dtype=np.int64) * DAY, [f"S{j}USDT" for j in range(n)],
                      sector or ["L1"] * n, fill if close is None else np.asarray(close, dtype=float), fill,
                      np.ones((t, n), dtype=bool), np.zeros((t, n)) if funding is None else np.asarray(funding),
                      np.ones((t, n), dtype=bool) if universe is None else np.asarray(universe),
                      np.zeros(t, dtype=bool) if hole is None else np.asarray(hole), {})


# --- sector map ----------------------------------------------------------------------------------------------------

def test_crypto_map_loads_and_maps_symbols():
    m = sec.load()
    assert m["version"] >= 1 and {"TradFi", "Index", "Stable"} == set(m["excluded"])
    assert sec.sector_of(["BTCUSDT", "ETHUSDT", "1000PEPEUSDT", "LINKUSDC", "NOPEUSDT"], m) == \
        ["Currency", "L1", "Meme", "Infra", sec.OTHER]
    assert sec.instrument_id("1000PEPEUSDT") == "1000PEPE" and sec.instrument_id("AAPL") == "AAPL"


def test_map_refuses_an_id_listed_twice(tmp_path):
    f = tmp_path / "x.toml"
    f.write_text('version = 1\nexcluded = []\n[sectors]\nA = ["X"]\nB = ["Y", "X"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="listed twice"):
        sec.load(path=str(f))


# --- universe and panel --------------------------------------------------------------------------------------------

def test_monthly_universe_uses_only_past_months():
    inv = {"AUSDT": {"2023-10": 5, "2023-11": 5, "2023-12": 5, "2024-01": 1},
           "BUSDT": {"2023-10": 9, "2023-11": 9, "2023-12": 9, "2024-01": 100},
           "CUSDT": {"2023-11": 50, "2023-12": 50, "2024-01": 50},  # listed for 2 months only by January
           "XAUUSDT": {"2023-10": 99, "2023-11": 99, "2023-12": 99, "2024-01": 99}}
    sector = {"AUSDT": "L1", "BUSDT": "L1", "CUSDT": "L1", "XAUUSDT": "TradFi"}
    u = monthly_universe(inv, sector, top=5, excluded=("TradFi",))
    assert u["2024-01"] == ["BUSDT", "AUSDT"]  # ranked on Oct-Dec; C too young; XAU excluded
    assert u["2024-02"] == ["CUSDT", "BUSDT", "AUSDT"]  # the month after the last listed one is included
    inv["BUSDT"]["2024-01"] = 0  # changing January's data cannot change January's universe
    assert monthly_universe(inv, sector, top=5, excluded=("TradFi",))["2024-01"] == ["BUSDT", "AUSDT"]


def test_build_prices_delisting_and_funding(tmp_path):
    root = str(tmp_path)
    minutes = np.arange(D0 - 2 * 3_600_000, D0 + 4 * DAY, MIN)
    store_mark(root, "binance_futures", "AAAUSDT", [(int(m), 1.0, 1.0, 1.0, float(i)) for i, m in enumerate(minutes)])
    gone = D0 + DAY + 30 * MIN  # BBB is delisted half an hour after midnight on day 1
    store_mark(root, "binance_futures", "BBBUSDT", [(int(m), 1.0, 1.0, 1.0, 7.0) for m in minutes if m < gone])
    store_funding(root, "binance_futures", [("AAAUSDT", D0 + 8 * 3_600_000, 1e-4, 1.0),
                                            ("AAAUSDT", D0 + 16 * 3_600_000, 2e-4, 1.0),
                                            ("AAAUSDT", D0 + DAY, 3e-4, 1.0),
                                            ("AAAUSDT", D0 + DAY + 8 * 3_600_000, 4e-4, 1.0)])
    inv = {s: {"2023-10": 1, "2023-11": 1, "2023-12": 1} for s in ("AAAUSDT", "BBBUSDT")}
    smap = {"version": 0, "excluded": [], "asset": {"AAA": "L1", "BBB": "DeFi"}}
    p = build(root, D0, D0 + 4 * DAY, top=5, smap=smap, inventory=inv, extra=())
    a, b = p.symbols.index("AAAUSDT"), p.symbols.index("BBBUSDT")
    first = (minutes[0])
    idx = lambda ms: (ms - MIN - first) // MIN  # noqa: E731  # the candle that closes at ms
    assert p.close[:, a].tolist() == [idx(d) for d in p.day]
    assert p.fill[:, a].tolist() == [idx(d + 60 * MIN) for d in p.day]
    assert p.sector == ["L1", "DeFi"]
    # BBB: day 0 trades; day 1's close is fresh but its fill is the 30-minute-old last mark, the settlement (not
    # fresh: out of the universe, closed there); the last mark is carried as a price, never fresh again
    assert p.fresh[:, b].tolist() == [True, False, False, False]
    assert p.universe[:, b].tolist() == [True, False, False, False]
    assert p.fill[:, b].tolist() == [7.0] * 4 and not p.hole.any()
    assert p.funding[:, a] == pytest.approx([6e-4, 4e-4, 0, 0])  # (01:00, next day 01:00]
    assert p.universe[:, a].all()
    p.save(str(tmp_path / "p.npz"))
    q = DailyPanel.load(str(tmp_path / "p.npz"))
    assert q.symbols == p.symbols and np.array_equal(q.close, p.close, equal_nan=True)


# --- lab building blocks -------------------------------------------------------------------------------------------

def test_zscore_rank_and_long_short():
    x = np.array([[1.0, 2.0, 3.0, 10.0, 20.0, np.nan]])
    mask = np.ones_like(x, dtype=bool)
    g = ["A", "A", "A", "B", "B", "B"]
    z = lab.xs_zscore(x, mask, g, min_n=2)
    assert z[0, :3] == pytest.approx([-1.2247, 0, 1.2247], abs=1e-4) and z[0, 3:5] == pytest.approx([-1, 1])
    assert lab.xs_rank(x, mask)[0, :5] == pytest.approx([0.1, 0.3, 0.5, 0.7, 0.9])
    w = lab.long_short(x, mask, q=0.34, groups=g)
    assert w[0].tolist() == pytest.approx([-0.25, 0, 0.25, -0.25, 0.25, 0])  # each sector gets half the gross
    w = lab.long_short(x, mask, q=0.2)
    assert np.abs(w).sum() == pytest.approx(1) and w.sum() == pytest.approx(0) and w[0, 4] == 0.5


def test_rolling_beta_and_neutral_residuals():
    rng = np.random.default_rng(1)
    m = rng.normal(0, 0.02, 200)
    true = np.array([0.5, 1.0, 1.5, 2.0])
    r = m[:, None] * true + rng.normal(0, 1e-4, (200, 4))
    beta = lab.rolling_beta(r, m, window=60, min_obs=30)
    assert np.isnan(beta[28]).all() and beta[-1] == pytest.approx(true, abs=0.01)
    x = rng.normal(0, 1, (5, 6))
    groups, b = ["A", "A", "A", "B", "B", "B"], rng.normal(1, 0.3, (5, 6))
    e = lab.neutralize(x, np.ones_like(x, dtype=bool), groups, b)
    assert np.abs(e[:, :3].sum(axis=1)).max() < 1e-12 and np.abs(e[:, 3:].sum(axis=1)).max() < 1e-12
    assert np.abs((e * b).sum(axis=1)).max() < 1e-12


def test_context_has_no_look_ahead():
    rng = np.random.default_rng(2)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (150, 5)), axis=0))
    p = make_panel(price, sector=["A", "A", "B", "B", "B"])
    p.symbols[0] = "BTCUSDT"
    full = lab.context(p, beta_window=40)
    cut = 100
    short = lab.context(DailyPanel(p.day[:cut], p.symbols, p.sector, p.close[:cut], p.fill[:cut], p.fresh[:cut],
                                   p.funding[:cut], p.universe[:cut], p.hole[:cut]), beta_window=40)
    for k in ("r", "beta", "resid"):
        assert np.array_equal(full[k][:cut], short[k], equal_nan=True), k


# --- evaluate ------------------------------------------------------------------------------------------------------

def test_evaluate_by_hand():
    fill = [[100.0, 50.0], [110.0, 50.0], [110.0, 45.0], [110.0, 45.0]]
    funding = [[1e-3, -1e-3], [0, 0], [0, 0], [0, 0]]
    w = [[0.5, -0.5], [np.nan, np.nan], [0.0, 0.0], [np.nan, np.nan]]
    res = lab.evaluate(make_panel(fill, funding=funding), w, fee_bps=5, slippage_bps=5)
    c = 1e-3
    day0 = 0.5 * 0.10 - 1.0 * c - (0.5 * 1e-3 + 0.5 * 1e-3)  # long +10%, short flat; pay 1x traded; both pay funding
    assert res["net"][0] == pytest.approx(day0)
    eq = 1 + day0
    wl, ws = 0.5 * 1.10 / eq, -0.5 / eq  # drifted weights held through day 1 (NaN row)
    day1 = ws * -0.10
    assert res["net"][1] == pytest.approx(day1)
    eq1 = eq * (1 + day1)
    assert res["turnover"][2] == pytest.approx(abs(wl * eq / eq1) + abs(ws * 0.9 * eq / eq1))
    assert res["before_costs"][0] == pytest.approx(0.05 - 1e-3)


def test_evaluate_matches_the_multileg_engine():
    rng = np.random.default_rng(3)
    t, n = 40, 3
    fill = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (t, n)), axis=0))
    w = np.full((t, n), np.nan)
    w[1] = [0.5, -0.3, 0.2]
    w[20] = [-0.2, 0.4, 0.3]  # one rebalance; NaN rows hold, as the engine holds quantities
    legs_w = np.zeros((t, n))
    legs_w[:19], legs_w[19:] = w[1], w[20]  # the engine fills row i's target at row i + 1's price
    for fee, slip, tol in ((0, 0, 1e-12), (4, 2, 1e-4)):
        # with costs the engine sizes a rebalance on the equity after its fees, evaluate on the equity before:
        # the gap is fee x fee-sized (2e-5 here)
        res = lab.evaluate(make_panel(fill), w, start=1, fee_bps=fee, slippage_bps=slip)
        legs = backtest_legs(D0 + np.arange(t) * DAY, ["A", "B", "C"], fill, legs_w, fee_bps=fee, slippage_bps=slip,
                             capital=1.0, markets={s: Market() for s in "ABC"})
        assert np.prod(1 + res["net"]) == pytest.approx(legs.equity[-1], rel=tol)


def test_hole_days_hold_the_book():
    fill = [[100.0, 100.0], [100.0, 100.0], [120.0, 90.0], [120.0, 90.0]]  # row 1: a data hole, carried prices
    uni = [[True, True], [False, False], [True, True], [True, True]]
    w = [[0.5, -0.5], [0.0, 0.0], [np.nan, np.nan], [np.nan, np.nan]]
    res = lab.evaluate(make_panel(fill, universe=uni, hole=[False, True, False, False]), w, fee_bps=0, slippage_bps=0)
    assert res["turnover"][1] == 0 and res["net"][1] == pytest.approx(0.5 * 0.2 + 0.5 * 0.1)


def test_a_held_symbol_that_leaves_the_universe_is_closed():
    fill = [[100.0, 100.0], [110.0, 100.0], [110.0, 100.0], [110.0, 100.0]]
    uni = [[True, True], [True, False], [True, True], [True, True]]  # symbol 1 drops out on a no-trade row
    res = lab.evaluate(make_panel(fill, universe=uni), [[0.5, 0.5], [np.nan] * 2, [np.nan] * 2, [np.nan] * 2],
                       fee_bps=0, slippage_bps=0)
    assert res["gross"][1] == pytest.approx(0.55 / 1.05) and res["gross"][2] == res["gross"][1]


def test_a_wiped_out_account_stays_wiped_out():
    fill = [[100.0, 100.0], [350.0, 100.0], [350.0, 200.0], [350.0, 400.0]]
    w = [[-0.5, 0.5], [0.0, 1.0], [0.0, 1.0], [np.nan] * 2]  # the short loses 125% of equity; coin 1 doubles afterwards
    res = lab.evaluate(make_panel(fill), w, fee_bps=0, slippage_bps=0)
    assert res["net"].tolist() == res["before_costs"].tolist() == [-1.0, 0.0, 0.0] and res["turnover"][1] == 0
    m = res["metrics"]
    assert m["ruined"] == D0 and m["total_return"] == m["max_drawdown"] == m["cagr"] == -1.0
    assert lab.evaluate(make_panel(fill), np.abs(w), fee_bps=0, slippage_bps=0)["metrics"]["ruined"] is None
