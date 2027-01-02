"""research/illiquid.py: thirds by what was known, what a trade costs, and parts that add up to the whole."""
import numpy as np
import pytest

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
from pradolab.backtest.data import DAY_MS
from pradolab.xs import dollar, lab
from research import illiquid as I
from test_sampled import D0, world


def test_thirds():
    x = np.array([[5.0, 1, 3, 2, 4, np.nan, 9], [1, 2, np.nan, np.nan, np.nan, np.nan, 3]])
    member = np.array([[True] * 6 + [False], [True] * 7])
    assert I.thirds(x, member).tolist() == [[0, 2, 1, 1, 0, -1, -1], [2, 1, -1, -1, -1, -1, 0]]
    assert I.thirds(x, member, False).tolist() == [[2, 0, 1, 0, 1, -1, -1], [0, 1, -1, -1, -1, -1, 2]]


def test_half_the_spread_between_neighbours():
    """Bid 100, ask 100.1, and trades that come in runs; a pair too far apart does not count."""
    r = np.random.default_rng(0)
    sell = r.random(4000) < 0.5
    ts = np.cumsum(r.integers(1, 400, 4000))
    assert I.half_spread(ts, np.where(sell, 100.0, 100.1), sell) == pytest.approx(5.0)
    assert np.isnan(I.half_spread(ts * 1000, np.where(sell, 100.0, 100.1), sell))


def test_the_line_of_costs():
    r = np.random.default_rng(0)
    volume, sigma = np.exp(r.normal(18, 2, 5000)), np.exp(r.normal(-3, 0.5, 5000))
    half = 2 * (volume / 1e8) ** -0.5 * (sigma / 0.05) * np.exp(r.normal(0, 0.5, 5000))
    line = I.line_of(half, volume, sigma)
    assert np.allclose(line["b"], [np.log(2), -0.5, 1], atol=0.03)
    assert I.half_of(line, 1e8, 0.05) == pytest.approx(2 * np.exp(0.125), rel=0.03)  # the mean, not the median
    assert I.a_side(1.0, 0.04, 1e8, 1e4) == pytest.approx(6e-4 + 0.5 * 0.04 * 0.01)


def test_what_is_known_at_midnight(tmp_path, monkeypatch):
    got = []
    for later in (False, True):
        w, x = world(tmp_path / str(later), monkeypatch)
        np.savez(tmp_path / str(later) / "xs" / "ohlcv-2023-01-01-x.npz", symbols=np.array(["C01USDT"]), volume=np.r_[np.zeros(9), np.ones(300)][:, None])
        if later:
            load = dollar.load

            def changed(*a, _load=load, **k):
                out = _load(*a, **k)
                for v in out.values():
                    late = v["t_close"] > D0 + 250 * DAY_MS
                    v["usd"] = np.where(late, 7 * v["usd"], v["usd"])
                    for c in ("high", "low", "close"):
                        v[c] = np.where(late, 3 * v[c] ** 1.1, v[c])
                return out
            monkeypatch.setattr(dollar, "load", changed)
        got.append((w, I.known(w.root, w)))
    (w, a), (_, b) = got
    before = w.day <= D0 + 250 * DAY_MS
    for k in a:
        assert np.isfinite(a[k][before]).mean() > 0.5
        assert np.allclose(a[k][before], b[k][before], equal_nan=True), k
        assert k == "age" or not np.allclose(a[k][~before], b[k][~before], equal_nan=True)
    d = np.searchsorted(w.day, D0 + 200 * DAY_MS)
    assert a["volume"][d] == pytest.approx(1e4 * dollar.PER_DAY, rel=0.05)
    assert a["age"][d, w.names.index("C01USDT")] == pytest.approx(200, abs=0.1)  # its bars are older than the candles: the older one counts


def panel(days=60, n=6, seed=0):
    r = np.random.default_rng(seed)
    price = 100 * np.exp(np.cumsum(r.normal(0, 0.03, (days, n)), axis=0))
    return type("P", (), {"day": D0 + np.arange(days) * DAY_MS, "fill": price, "close": price, "hole": np.zeros(days, bool), "universe": np.ones((days, n), bool),
                          "funding": r.normal(0, 1e-4, (days, n)), "symbols": [f"S{i}" for i in range(n)]})


def test_the_parts_of_a_daily_rule_add_up():
    p = panel()
    R = lab.hold_returns(p)
    b = I.limited(p, np.random.default_rng(1).normal(0, 0.2, p.close.shape), R, 0)
    flat, rows = lab.evaluate(p, b, R=R), slice(0, len(p.day) - 1)
    r, b = np.nan_to_num(R[rows]), b[rows]
    held, third = b * (1 + r) / (1 + flat["net"][:, None]), np.broadcast_to(np.arange(6) % 3, b.shape)
    whole, traded = I.pieces(b, held, r, p.funding[rows], np.ones(b.shape, bool))
    assert np.allclose(whole, flat["before_costs"]) and np.allclose(traded.sum(axis=1), flat["turnover"])
    some = [I.pieces(b, held, r, p.funding[rows], third == i) for i in range(3)]
    assert np.allclose(sum(g for g, _ in some), whole) and np.allclose(sum(t for _, t in some), traded)


def test_a_part_trades_only_what_is_in_it(monkeypatch):
    monkeypatch.setattr(I.sampled, "FIRST", D0)
    n = 40  # two instruments, a row a day, bets of two days
    at = np.tile(D0 + np.arange(n) * DAY_MS, 2)
    w = type("W", (), {"day": D0 + np.arange(n) * DAY_MS, "share": np.full((n, 2), 0.1), "sigma": np.full((n, 2), 0.04)})
    rows = type("R", (), {"at": at, "j": np.repeat([0, 1], n), "ok": np.tile(np.arange(n) < n - 2, 2), "of": {0: slice(0, n), 1: slice(n, 2 * n)}, "world": w, "filled": at + 1,
                          "price": np.full(2 * n, 100.0), "t1": np.tile(np.minimum(np.arange(n) + 2, n - 1), 2)})
    third = np.zeros((n, 2), np.int8)
    third[:, 1] = 2
    third[20:, 0] = 1
    b = I.part(rows, np.ones(2 * n), third, 0)
    assert set(b["j"]) == {0} and b["in"].max() < D0 + 20 * DAY_MS
    dear = I.dearer(w, b, np.full((n, 2), 1.0), np.full((n, 2), 1e8), 1e5)
    assert np.allclose(dear["fees"], b["fees"] / 7e-4 * (6e-4 + 0.5 * 0.04 * 0.01))


def test_the_verdict_finds_who_earns():
    r, n = np.random.default_rng(0), 1500
    good, bad = r.normal(0.002, 0.01, n), r.normal(0, 0.01, n)
    nets = {f"coins|{h}|xgb|{t}|{name}|{k}": x if k == "net" else np.full(n, 1e-4) for h in I.HORIZONS for t in I.TRAITS
            for name, x in (("easy", bad), ("hard", good)) for k in ("net", "fees")}
    nets |= {f"coins|{h}|xgb|all|all|{k}": (good + bad) / 2 if k == "net" else np.full(n, 1e-4) for h in I.HORIZONS for k in ("net", "fees")}
    got = I.judge(nets)
    assert got["the gains come from the hard ones"] and not got["it pays to keep to easy coins"] and not got["the gains survive in the easy ones"]
    assert got["against hard"]["mean"] < -2 and got["pairs"][0]["hard"]["holm"] < 0.05


def test_hindsight_shows_in_the_coins_that_were_picked():
    p = panel(days=400, n=12)
    have = np.arange(12) % 2 == 0
    p.close = p.fill = p.close * np.exp(0.01 * np.arange(400)[:, None] * have)  # what was picked rises by 1% a day
    got = I.hindsight(p, have, p.day[0] - np.arange(12) * DAY_MS, 50)
    made = {x["picked"]: x["made"] for x in got if x["age"] == "hard"}
    assert len(got) == 6 and all(x["share"] == pytest.approx(0.5) for x in got)
    assert made[True] - made[False] == pytest.approx(100, abs=45)
    assert np.mean([x["trend 30"] for x in got if x["picked"]]) > 50 > np.mean([x["trend 30"] for x in got if not x["picked"]])
