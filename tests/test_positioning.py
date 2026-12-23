"""Open interest and long/short rules (TG-66): which snapshot a midnight may see, and every rule by hand."""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_classics import context, cut, market

from pradolab.record import metrics
from pradolab.xs import positioning as pos
from pradolab.xs.panel import DailyPanel

DAY, MIN = 86_400_000, 60_000
D0 = 20_000 * DAY


def flat(days, n=2):
    one = np.ones((days, n))
    return DailyPanel(D0 + np.arange(days, dtype=np.int64) * DAY, ["BTCUSDT", "ETHUSDT", "XUSDT"][:n], ["A"] * n,
                      one * 100, one, one > 0, one * 0, one > 0, np.zeros(days, bool), {})


def write(root, symbol, ts, **columns):
    path = metrics.path(root, symbol)
    pos.os.makedirs(pos.os.path.dirname(path), exist_ok=True)
    col = lambda c: np.asarray(columns.get(c, np.ones(len(ts))), dtype=float)  # noqa: E731
    pq.write_table(pa.table([np.asarray(ts, dtype=np.int64), *(col(c) for c in metrics.COLUMNS.values())],
                            schema=metrics.SCHEMA), path)


def test_a_midnight_sees_the_last_snapshot_before_it_and_no_unfinished_taker_row(tmp_path):
    ts = D0 + np.arange(3 * 288) * 5 * MIN  # three full days
    at = lambda day, hhmm: day * 288 + (hhmm // 100 * 60 + hhmm % 100) // 5  # noqa: E731
    oi, taker = np.full(len(ts), 50.0), np.full(len(ts), np.e)
    oi[at(0, 2355)], oi[at(1, 0)] = 51, 999  # row 1 is the midnight between these two
    oi[at(1, 2320):at(2, 0)] = 0  # no number since 23:15: 45 minutes old, still good
    oi[at(1, 2315)] = 52
    oi[at(2, 2255):] = np.nan  # over an hour: nothing
    taker[at(0, 2355)] = np.e ** 100  # covers 23:55-24:00: part of the next day
    taker[at(1, 2355):at(2, 1200)] = np.nan  # over half of the last day is missing
    for s in pos.SYMBOLS:
        write(tmp_path, s, ts, oi=oi, taker_ratio=taker)
    x = pos.load(tmp_path, flat(5, 3))
    assert x["oi"][:, 0].tolist() == pytest.approx([np.nan, 51, 52, np.nan, np.nan], nan_ok=True)
    assert x["log_taker"][:, 1] == pytest.approx([np.nan, 1, (100 + 287) / 288, np.nan, np.nan], nan_ok=True)
    assert np.isnan(x["oi"][:, 2]).all() and x["all_accounts"][1, 0] == 1


def test_a_missing_file_says_how_to_get_it(tmp_path):
    with pytest.raises(SystemExit, match="pradolab.record metrics"):
        pos.load(tmp_path, flat(2))


def test_the_four_quadrants():
    p = flat(16)
    oi = np.full((16, 2), 100.0)
    p.close[8:, 0], oi[8:, 0] = 110, 120  # up on new longs
    p.close[8:, 1], oi[8:, 1] = 90, 120  # down on new shorts
    up, down = ({"oi": s} for s in ("up", "down"))
    ctx = {"metrics": {"oi": oi}}
    assert pos.quadrants(p, ctx, **up)[8].tolist() == [0.5, -0.5] and not pos.quadrants(p, ctx, **down).any()
    oi[8:] = 80  # short covering, longs giving up
    assert pos.quadrants(p, ctx, **down)[8].tolist() == [-0.5, 0.5] and not pos.quadrants(p, ctx, **up).any()
    assert not pos.quadrants(p, ctx, **down)[15].any()  # a week later nothing has moved
    oi[1] = np.nan
    assert not pos.quadrants(p, ctx, **down)[8].any()


def small(t, seed, sd):
    return np.random.default_rng(seed).normal(0, sd, (t, 2))


def test_a_flush_is_faded_for_two_days():
    p = flat(110)
    step = np.clip(small(110, 0, 0.01), -0.015, 0.015)
    step[100] = -0.2
    r = np.full((110, 2), 0.001)
    r[100] = [-0.08, 0.05]
    w = pos.oi_flush(p, {"metrics": {"oi": np.exp(np.cumsum(step, axis=0))}, "r": r})
    assert w[100].tolist() == w[101].tolist() == [0.5, -0.5] and not w[102].any() and not w[:100].any()


def test_small_accounts_are_faded_and_takers_followed():
    p, t = flat(110), 110
    top, everyone = np.exp(small(t, 1, 0.01)), np.exp(small(t, 2, 0.01))
    everyone[100], top[101] = [2, 0.5], [2, 0.5]
    w = pos.crowding(p, {"metrics": {"all_accounts": everyone, "top_positions": top}})
    assert w[100].tolist() == [-0.5, 0.5] and w[101].tolist() == [0.5, -0.5]
    flow = small(t, 3, 0.01)
    flow[100], flow[101] = [1, -1], np.nan
    w = pos.taker_flow(p, {"metrics": {"log_taker": flow}})
    assert w[100].tolist() == [0.5, -0.5] and not w[101].any()


@pytest.mark.parametrize("family,params,fn", [pytest.param(*t, id=f"{t[0]}-{i}") for i, t in enumerate(pos.GRID)])
def test_a_rule_uses_only_the_past_and_waits_for_its_data(family, params, fn):
    p, x = market()
    rng, start = np.random.default_rng(5), 300
    m = {c: np.exp(np.cumsum(rng.normal(0, s, p.close.shape), axis=0)) for c, s in
         (("oi", 0.03), ("top_positions", 0.02), ("all_accounts", 0.02))}
    m["log_taker"] = rng.normal(0, 0.05, p.close.shape)
    for v in m.values():
        v[:start, 0] = v[:, 1:] = np.nan
    w = fn(p, {**context(p, x), "metrics": m}, **params)
    assert w.shape == p.close.shape and np.isfinite(w).all() and np.abs(w).sum(axis=1).max() == 0.5
    assert not w[:start].any() and not w[:, 1:].any() and w[:, 0].any()
    for k in (640, 641):
        q, y = cut(p, x, k)
        q.funding[-1], q.fill[-1] = 9.0, np.nan
        got = fn(q, {**context(q, y), "metrics": {c: v[:k].copy() for c, v in m.items()}}, **params)
        assert np.allclose(got, w[:k], rtol=1e-9, atol=1e-12)
