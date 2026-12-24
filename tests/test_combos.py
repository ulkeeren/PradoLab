"""The grid of every mixture: its runner, its daily module and what is said about all trials together (TG-70)."""
import importlib.util
import json
import math
from collections import ChainMap, Counter

import numpy as np
import pytest
from test_classics import context, cut, market
from test_learned_context import world
from test_learned_pooled import store_metrics

from pradolab.xs import lab
from pradolab.xs.learned import combos, core
from pradolab.xs.learned.combos import daily

boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")
REAL_POSITIONING = daily.BLOCKS["positioning"]  # `small` puts another in its place
COST = {"fee_bps": 5.0, "slippage_bps": 2.0}


def positioning(p, ctx):
    """A block of the real one's shape without its files: only the coins 0 to 5 have data."""
    x = np.where(np.arange(12) < 6, ctx["ohlcv"]["taker_buy"] / ctx["ohlcv"]["volume"], np.nan)
    return {"oi_24": x}, {}


@pytest.fixture(scope="module", autouse=True)
def small():
    with pytest.MonkeyPatch.context() as m:
        m.setitem(daily.BLOCKS, "positioning", positioning)
        m.setattr(core, "XGB", {**core.XGB, "min_child_weight": 20})  # 12 coins, not 50
        yield


def ready(p, x, known=None, days=None):
    ctx = context(p, x) | world(days or len(p.day), known=known) | {"start": 400, "cost": COST}
    if known is not None:
        ctx["sessions"] = {k: v[:, :len(p.day)] for k, v in ctx["sessions"].items()}
    daily.prepare(p, ctx)
    return ctx


@pytest.fixture(scope="module")
def full():
    p, x = market()
    p.symbols[1] = "ETHUSDT"
    return p, x, ready(p, x)


# --- the daily module ------------------------------------------------------------------------------------------------

def test_the_grid_is_every_mixture_once():
    labels = [json.dumps([f, sorted(q.items())], default=str) for job in daily.GRID for f, q, _ in job]
    count = Counter(f for job in daily.GRID for f, _, _ in job)
    assert len(labels) == len(set(labels))
    assert count == {"combo_daily": 511 * 6, "combo_training": 210, "combo_books": 30}
    assert len(daily.BLOCKS) == 9 and len(daily.MIXTURES) == 511


def test_every_coin_feature_is_in_one_block(full):
    p, _, ctx = full
    mine = [k for b in daily.OWN for k in daily.BLOCKS[b](p, ctx)[0]]
    assert sorted(mine) == sorted(core.coin_features(p, ctx))


@pytest.mark.parametrize("ranks", [True, False])
def test_blocks_share_out_all_columns(full, ranks):
    X, at = daily.table(full[0], full[2], ranks)
    assert sorted(i for v in at.values() for i in v) == list(range(X.shape[2])) and all(at.values())
    assert all(np.isfinite(X[600][:, i]).any() for i in range(X.shape[2])), "a feature that is never there"


@pytest.mark.parametrize("ranks", [True, False])
def test_the_table_does_not_know_the_future(full, ranks):
    p, x, ctx = full
    q, y = cut(p, x, 640)
    q.funding[-1], q.fill[-1] = 9.0, np.nan
    later = ready(q, y, known=639, days=len(p.day))
    now, before = daily.table(q, later, ranks)[0], daily.table(p, ctx, ranks)[0][:640]
    assert np.allclose(now, before, rtol=1e-4, atol=1e-5, equal_nan=True)


def test_positioning_is_read_five_minutes_before_midnight(tmp_path):
    p, x = market(560)
    ts = np.arange(558 * 288 + 1, dtype=np.int64) * 300_000
    oi = np.full(len(ts), 100.0)
    oi[558 * 288 - 1], oi[558 * 288:] = 200.0, 1e6  # the row of 23:55, then what is published after midnight
    store_metrics(tmp_path, "S1USDT", ts, oi=oi)
    f, _ = REAL_POSITIONING(p, context(p, x) | {"root": tmp_path})
    assert f["oi_24"][558, 1] == pytest.approx(math.log(2)) and f["oi_24"][557, 1] == pytest.approx(0)
    assert np.isnan(f["oi_24"][:, [0, *range(2, 12)]]).all()  # no file
    assert REAL_POSITIONING(p, context(p, x) | {"root": tmp_path / "elsewhere"}) is None


@boosted
@pytest.mark.parametrize("ask,days,training", [
    ("which", 7, {}), ("which", 1, {"loss": "pairs", "depth": 2}), ("direction", 28, {}),
    ("direction", 7, {"loss": "odds", "window": 200})])
def test_a_trial_uses_only_the_past(full, ask, days, training):
    p, x, ctx = full
    s = daily.forecast(p, ChainMap({}, ctx), "price+rules+positioning", ask, days, trees=20, **training)
    assert np.isfinite(s[core.FIRST:][p.universe[core.FIRST:]]).all() and np.isnan(s[:core.FIRST]).all()
    k = core.FIRST + daily.EVERY + 1  # one row after the second model: its last training outcome is complete just then
    q, y = cut(p, x, k)
    q.funding[-1], q.fill[-1] = 9.0, np.nan
    late = ready(q, y, known=k - 1, days=len(p.day))
    again = daily.forecast(q, late, "price+rules+positioning", ask, days, trees=20, **training)
    assert np.allclose(again, s[:k], rtol=1e-3, atol=1e-4, equal_nan=True)
    w = daily.book(p, ctx, s, ask, days)
    assert np.allclose(daily.book(q, late, again, ask, days), w[:k], atol=1e-3)


@boosted
def test_every_setting_reaches_the_model(full):
    p, _, ctx = full
    usual = {"loss": "squared", "depth": 4, "trees": 20, "window": None}
    for ask, other in daily.ASKS.items():
        base = daily.forecast(p, ChainMap({}, ctx), "price", ask, 7, **usual)
        for change in ({"loss": other}, {"depth": 2}, {"trees": 10}, {"window": 100}):
            s = daily.forecast(p, ChainMap({}, ctx), "price", ask, 7, **usual | change)
            assert np.nanmax(np.abs(s - base)) > 1e-3, (ask, change)
            assert np.nanmin(s) < 0 < np.nanmax(s), (ask, change)  # a book needs both sides of 0


@boosted
def test_a_planted_signal_is_found_and_only_in_its_block(full):
    p, x, _ = full
    ctx = ready(p, x)
    ahead = np.nan_to_num(core.outcome(p, 7, funding=False))
    noisy = ahead + np.random.default_rng(1).normal(0, 0.1, ahead.shape)
    X, at = daily.table(p, ctx, True)
    X = X.copy()
    X[:, :, at["funding"][0]] = np.take_along_axis(noisy, daily.context.slots(p)[0], 1)
    ctx["combos", "table", True] = X, at
    good, bad = (daily.trial(p, ctx, inputs, "which", 7, trees=30)["metrics"] for inputs in ("funding", "price"))
    assert good["ic"] > 0.2 and good["ic_t"] > 5 and good["sharpe"] > 2 > abs(bad["ic_t"])


def test_books_by_hand(full):
    p, _, ctx = full
    t, score = 620, np.tile(np.arange(12.0) - 5.5, (len(p.day), 1))  # S9 is out of the universe
    ctx = ChainMap({("combos", "groups"): {"big": np.arange(12) < np.full((len(p.day), 1), 5)}}, ctx)
    w = daily.book(p, ctx, score, "which", 1)[t]
    assert np.flatnonzero(w > 0).tolist() == [10, 11] and np.flatnonzero(w < 0).tolist() == [0, 1]
    assert np.abs(w).sum() == pytest.approx(1) and w.sum() == pytest.approx(0)
    w = daily.book(p, ctx, score, "which", 1, coins="big", form="spread")[t]
    assert np.flatnonzero(w).tolist() == [0, 1, 3, 4] and w[4] == pytest.approx(2 * w[3])
    assert w.sum() == pytest.approx(0)
    both, only = (daily.book(p, ctx, score, "direction", 1, form=f)[t] for f in ("fifths", "long_only"))
    assert (both[:6] < 0).all() and np.allclose(only, np.maximum(both, 0)) and both[9] == 0
    slow = daily.book(p, ctx, np.where(np.arange(len(p.day))[:, None] < t, -score, score), "which", 7)[t]
    assert slow[11] == pytest.approx(0.25 * (1 - 6) / 7)  # one new book, six old ones


# --- the runner ------------------------------------------------------------------------------------------------------

class Tiny:
    """Three jobs of two trials whose second trial needs what the first left in ctx."""
    def __init__(self):
        self.calls, self.prepared, self.fail = [], 0, None
        self.GRID = [[("tiny", {"k": k, "side": s}, self.trial) for s in (1, -1)] for k in range(3)]

    def prepare(self, p, ctx):
        self.prepared += 1

    def trial(self, p, ctx, k, side):
        if k == self.fail:
            raise RuntimeError("power cut")
        if side == 1:
            assert "mine" not in ctx, "another job's forecast"
            ctx["mine"] = k
        assert ctx["mine"] == k
        self.calls.append((k, side))
        w = np.zeros(p.close.shape)
        w[:, k] = side * 0.5
        return w


def test_a_stopped_run_goes_on_and_gives_the_labs_numbers(full, tmp_path, monkeypatch):
    p, _, ctx = full
    tiny = Tiny()
    monkeypatch.setattr(combos.importlib, "import_module", lambda name: tiny)
    before = set(ctx)
    tiny.fail = 1
    with pytest.raises(RuntimeError):
        combos.train(p, ctx, "tiny", str(tmp_path), workers=1)
    assert (1, 1) not in tiny.calls and set(ctx) == before  # job 2 may have begun before the stop
    tiny.fail, tiny.calls = None, []
    (tmp_path / "tiny" / "00002.npz").write_bytes(b"\0" * 500)  # what a power cut leaves of a file
    paths = combos.train(p, ctx, "tiny", str(tmp_path), workers=1)
    assert tiny.calls == [(1, 1), (1, -1), (2, 1), (2, -1)] and tiny.prepared == 2
    combos.train(p, ctx, "tiny", str(tmp_path))
    assert len(tiny.calls) == 4 and tiny.prepared == 2  # nothing left to do
    trials, net, gross = combos.gather(paths)
    for i, m in enumerate(trials):
        w = np.zeros(p.close.shape)
        w[:, m["params"]["k"]] = m["params"]["side"] * 0.5
        want = lab.evaluate(p, w, start=400, **COST)
        assert m["params"] == {"k": i // 2, "side": (1, -1)[i % 2]} and m["sharpe"] == want["metrics"]["sharpe"]
        np.testing.assert_allclose(net[:, i], want["net"])
        np.testing.assert_allclose(gross[:, i], want["before_costs"])
    tiny.GRID[0] = [("tiny", {"k": 0, "side": 1}, tiny.trial)]  # another job under the same number is not this one
    combos.train(p, ctx, "tiny", str(tmp_path))
    assert tiny.calls[4:] == [(0, 1)]


# --- what is said about all trials ------------------------------------------------------------------------------------

def test_follow_takes_the_best_of_the_past_only():
    rng = np.random.default_rng(0)
    net = rng.normal(0, 0.01, (1000, 6))
    net[:500, 2] += 0.005  # the best one until day 500, then the worst
    net[500:, 2] -= 0.005
    got = combos.follow(net)
    first = 4 * combos.LOOK
    assert not got[:first].any()
    np.testing.assert_allclose(got[first + 1:first + combos.LOOK], net[first + 1:first + combos.LOOK, 2])
    assert got[first] == pytest.approx(net[first, 2] - combos.SWITCH / 2)
    changed = net.copy()
    changed[first - 1:] = rng.normal(0, 0.01, changed[first - 1:].shape)
    changed[first - 1, 2] = -5.0  # not complete at the decision of `first`
    assert (combos.follow(changed)[first + 1:first + 9] == changed[first + 1:first + 9, 2]).all()
    everyone = combos.follow(net, 1.0)
    np.testing.assert_allclose(everyone[first + 1:], net[first + 1:].mean(axis=1))  # never a switch
    three = np.argsort(-combos.sharpe(net[:first - 1]))[:3]
    assert combos.follow(net, 0.5)[first] == pytest.approx(net[first, three].mean() - combos.SWITCH / 2)


def test_effects_find_the_block_that_helps():
    rng = np.random.default_rng(0)
    common = rng.normal(0, 0.01, (2000, 1))
    trials, net = [], []
    for days in (1, 7):
        for mix in ("a", "b", "c", "a+b", "a+c", "b+c", "a+b+c"):
            trials.append({"family": "f", "params": {"inputs": mix, "days": days}})
            gain = 0.001 * ("a" in mix) * (days == 7)  # `a` helps, but only the 7-day models
            net.append(common[:, 0] + rng.normal(gain, 0.002, 2000))
    trials.append({"family": "g", "params": {"inputs": "all"}})
    net.append(common[:, 0])
    got = {(e["block"], e["case"]): e for e in combos.effects(trials, np.column_stack(net)) if e["family"] == "f"}
    assert got["a", None]["pairs"] == 6 and got["a", "days=7"]["pairs"] == 3
    e = got["a", "days=7"]
    assert e["sharpe"] == pytest.approx(0.001 / math.hypot(0.01, 0.002) * math.sqrt(lab.YEAR), rel=0.25)
    assert e["sharpe"] > 5 * e["se"] and e["better"] == 1
    assert all(abs(v["sharpe"]) < 3 * v["se"] for (b, c), v in got.items() if b != "a" or c == "days=1")


def test_halves_and_the_report(capsys):
    rng = np.random.default_rng(0)
    luck, skill = rng.normal(0, 0.01, (1000, 200)), rng.normal(0, 0.01, (1000, 200)) + np.linspace(-0.002, 0.002, 200)
    a, b = combos.halves(luck), combos.halves(skill)
    assert a["best_first"] > 1.5 and abs(a["best_second"]) < 0.8 and abs(a["rank_correlation"]) < 0.2
    assert b["rank_correlation"] > 0.6 and b["best_second"] > 2
    trials = [{"family": "f", "params": {"inputs": f"x{i}"}} for i in range(200)]
    rep = combos.report(trials, skill, np.arange(1000) * 86_400_000)
    assert rep["accounts"]["best so far"]["sharpe"] > 1 and "200 trials" in capsys.readouterr().out
    json.dumps(rep)
