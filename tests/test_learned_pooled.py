"""The pooled positioning model (TG-68): who is a member when, the sizes, a planted signal found, no look-ahead, coins
without data."""
import importlib.util
import json

import numpy as np
import pytest
from test_classics import context, market
from test_learned_hourly import (CUT, D0, DAYS, EVERY, FIRST, HOUR, MIN, NAMES, daily_panel, grid_panel, installed, world,
                                 write)

from pradolab.record import metrics
from pradolab.xs.learned import core, hourly, pooled
from pradolab.xs.panel import DAY_MS, EXCHANGE, read_mark

COST = {"fee_bps": 5, "slippage_bps": 2}


def store_inventory(root, inventory):
    path = root / "meta" / "backfill-inventory.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(inventory))


def store_metrics(root, symbol, ts, **v):
    v = {c: v.get(c, np.full(len(ts), 2.0)) for c in metrics.COLUMNS.values()}
    write(root / "futures" / f"exchange={EXCHANGE}" / "metrics" / f"{symbol}.parquet", ts=ts, **v)


def ready(p, root):
    """What `members` reads: all coins are big from the start, except the L2 one that never is."""
    p.meta |= {"trailing": 1, "excluded": []}
    store_inventory(root, {s: {"2023-12": 1, "2024-01": 1, "2024-02": 1, "2024-03": 1} for s in p.symbols if s != "S0USDT"})
    p.sector[2] = "L2"
    return p


def test_a_big_coin_is_a_member_from_the_month_it_was_first_big_and_a_layer_2_always(tmp_path, monkeypatch):
    monkeypatch.setattr(pooled, "TOP", 1)
    p = daily_panel(100, 5)
    p.sector[:] = ["Other", "A", "A", "L2", "A"]
    p.meta |= {"trailing": 1, "excluded": []}
    a, b, c, d, e = p.symbols
    store_inventory(tmp_path, {a: {"2023-12": 99}, b: {"2023-12": 1, "2024-01": 5, "2024-02": 1},
                               c: {"2023-12": 1, "2024-01": 1, "2024-02": 5}, d: {"2023-12": 1}, e: {"2024-02": 1}})
    p.universe[95:, 1] = False
    m = pooled.members(tmp_path, p)
    # month sizes are ranked for the month after: b is the biggest in February, c in March
    assert [np.flatnonzero(x).tolist() for x in m.T] == [[], list(range(31, 95)), list(range(60, 100)), list(range(100)), []]
    assert pooled.symbols(tmp_path, p) == [b, c, d]


def test_a_coin_is_sized_when_its_side_changes_and_out_when_it_leaves(monkeypatch):
    n = 7
    move = np.full((n, 3), np.nan)
    move[1], move[4, 0], move[6, 1] = [0.01, 0.01, -0.01], -0.01, 0.01
    sigma = np.repeat([[0.01, 0.02, 0.04]], n, axis=0)
    sigma[3:, 0] = 0.02
    uni = np.ones((n, 3), bool)
    uni[3, 1] = False  # the second coin leaves for a row: flat until the next signal
    uni[2], hole = False, np.arange(n) == 2
    P = grid_panel(np.ones((n, 3)), hole=hole, universe=uni)
    monkeypatch.setattr(pooled, "CAP", 0.5)
    w = pooled.sized(P, sigma, move)
    assert w[0].tolist() == [0, 0, 0]
    assert w[1] == pytest.approx([0.5, 2 / 7, -1 / 7]) and w[2] == pytest.approx(w[1])  # 4/7, 2/7, 1/7, the first capped
    assert w[3] == pytest.approx([0.5, 0, -1 / 7])
    assert w[5] == pytest.approx([-0.4, 0, -1 / 7]) and w[6] == pytest.approx([-0.4, 0.4, -1 / 7])


def test_only_positioning_rows_published_by_the_decision_are_used(tmp_path):
    p, ctx = world(tmp_path, 45)
    ready(p, tmp_path)
    ts, now = D0 + np.arange(45 * 288) * 5 * MIN, D0 + 40 * DAY_MS + HOUR
    # at 01:00 the snapshot of 00:55 is out, that of 01:00 is not; nor is the taker row of 00:55, which ends at 01:00
    store_metrics(tmp_path, "BTCUSDT", ts, oi=np.select([ts >= now, ts == now - 5 * MIN], [1e9, 4.0], 2.0),
                  taker_ratio=np.where(ts >= now - 5 * MIN, 1e6, 1.0))
    P, _, slots, X = pooled.market(p, ctx, str(tmp_path))
    names = [k for k, _ in hourly.positioning_features(tmp_path, P.day[:200], ["BTCUSDT"])]
    k = int(np.flatnonzero(P.day == now)[0])
    more = dict(zip(names, X[True][k, np.flatnonzero(slots[k] == 0)[0], X[False].shape[2]:]))
    assert more["oi_4"] == pytest.approx(np.log(2)) and more["taker_1"] == more["taker_4"] == 0


@pytest.fixture(scope="module")
def worlds(tmp_path_factory):
    """Metrics exist for BTC and ETH only (from `world`): the other ten coins are the ones without data."""
    full, cut = tmp_path_factory.mktemp("full"), tmp_path_factory.mktemp("cut")
    (p, ctx), (q, known) = world(full), world(cut, CUT)
    return (ready(p, full), ctx), (ready(q, cut), known)


@pytest.mark.parametrize("family,params,fn", [
    pytest.param(*t, id=f"{t[0]}-{'-'.join(map(str, t[1].values()))}", marks=installed(t[1])) for t in pooled.GRID])
def test_a_forecast_and_a_day_do_not_change_when_the_future_is_cut_off(worlds, monkeypatch, family, params, fn):
    monkeypatch.setattr(core, "FIRST", FIRST)
    monkeypatch.setattr(core, "EVERY", EVERY)
    (p, ctx), (q, known) = worlds
    full, cut = fn(p, ctx, **params), fn(q, known, **params)
    key = ("hourly", "pooled", params["model"], params["positioning"])
    a, b = ctx[key][0], known[key][0]
    assert np.isfinite(b[-1]).sum() == 12 and np.nanstd(b) > 0  # all coins, with metrics or without
    assert np.allclose(a[:len(b)], b, rtol=1e-6, atol=1e-9, equal_nan=True)
    days = len(cut["net"]) - 1  # the last day ends at a fill 5 minutes after the cut
    for k in ("net", "before_costs", "turnover", "funding", "gross"):
        assert np.allclose(full[k][:days], cut[k][:days], rtol=1e-9, atol=1e-12), k
    assert full["gross"].max() > 0 and len(full["net"]) == DAYS - 1 - ctx["start"]


@pytest.mark.parametrize("model", ["xgb", "logistic"])
def test_a_planted_signal_is_found_only_with_the_positioning_data(tmp_path, monkeypatch, model):
    if importlib.util.find_spec("xgboost" if model == "xgb" else "sklearn") is None:
        pytest.skip("needs requirements-ml.txt")
    monkeypatch.setattr(core, "FIRST", FIRST)
    monkeypatch.setattr(core, "EVERY", EVERY)
    p, ctx = world(tmp_path)
    ready(p, tmp_path)
    # the crowd is long before a coin rises: each coin's own next day, known only to its long/short ratio
    t5 = D0 + np.arange(DAYS * 288) * 5 * MIN
    for s in NAMES:
        ts, close = read_mark(tmp_path, s)
        at = lambda t: close[np.minimum(np.searchsorted(ts, t), len(ts) - 1)]  # noqa: E731
        store_metrics(tmp_path, s, t5, all_accounts=np.exp(20 * np.log(at(t5 + DAY_MS) / at(t5))))
    run = {x: {f: fn(p, ctx, **q)["before_costs"].mean() for f, q, fn in pooled.GRID if q == {"model": model, "positioning": x}}
           for x in (True, False)}
    for family in ("pooled_direction", "pooled_rank"):
        assert run[True][family] > 5e-4 and run[True][family] > 3 * abs(run[False][family]), (family, run)


def test_a_market_without_minutes_stays_flat():
    p, x = market()
    for _, params, fn in pooled.GRID:
        assert not fn(p, {**context(p, x), "start": 400, "cost": COST}, **params)["net"].any()
