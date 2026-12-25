"""One model for all regimes or one for each (combos/regimes.py, TG-74), and its controls."""
import json
from collections import ChainMap

import numpy as np
import pytest
from test_classics import cut, market
from test_combos import boosted, ready, small  # noqa: F401  (small: the shared small settings)

from pradolab.xs import phases
from pradolab.xs.learned import combos, core
from pradolab.xs.learned.combos import controls, daily, regimes


@pytest.fixture(scope="module")
def full():
    p, x = market()
    p.symbols[1] = "ETHUSDT"
    return p, x, ready(p, x)


def test_the_grids_are_fixed_and_the_controls_are_no_trials():
    labels = [json.dumps([f, sorted(q.items())]) for job in regimes.GRID + controls.GRID for f, q, _ in job]
    assert len(labels) == len(set(labels)) and len(regimes.GRID) == 12 * (2 + 4 * 11) == 552
    assert len(controls.GRID) == 2 * 12 * 4 + 42 * 2 * 4 == 432
    assert "controls" not in combos.MODULES and all(j[0][0] == "control_regimes" for j in controls.GRID)
    assert not {q.get("by") for job in regimes.GRID for _, q, _ in job} & {"oracle", "late"}
    assert all("world" not in blocks for blocks in regimes.INPUTS.values())


def spy(monkeypatch):
    """Trees replaced by a constant: the weighted mean of what they were taught, on top of the base."""
    def train(X, y, rounds=core.ROUNDS, weight=None, base=None):
        mean = np.average(y - (base(X) if base else 0), weights=weight)
        return lambda q: np.full(len(q), mean) + (base(q) if base else 0)
    monkeypatch.setattr(regimes, "_train", train)
    monkeypatch.setattr(regimes, "MIN_ROWS", 2)


def test_every_way_teaches_and_uses_the_right_days(monkeypatch):
    spy(monkeypatch)
    s = np.array([1, 1, -1, -1, 0, np.nan])
    y, day = np.array([10.0, 14, -6, -10, 5, 100]), np.array([0, 1, 2, 3, 4, 365])
    ask = np.column_stack([np.zeros(4), [1, -1, 0, np.nan]])
    X = np.column_stack([np.zeros(6), s])
    said = {how: regimes.fit(how)(X, y, day)(ask) for how in ("one", "separate", "weights", "residual", "recent")}
    assert said["one"] == pytest.approx([y.mean()] * 4)
    assert said["separate"][:2] == pytest.approx([12, -8]) and np.isnan(said["separate"][2:]).all()  # one day of 0: no model
    assert said["weights"][0] == pytest.approx((24 + 0.5 * (y.sum() - 24)) / (2 + 0.5 * 4)) and np.isnan(said["weights"][3])
    assert said["residual"] == pytest.approx([12, -8, y.mean(), y.mean()])  # the base where a state has no model
    old = 0.5 ** ((365 - day) / 365)
    assert said["recent"] == pytest.approx([(old * y).sum() / old.sum()] * 4)


def test_the_world_block_is_never_read(full, monkeypatch):
    def forbidden(p, ctx):
        raise AssertionError("FRED data")
    monkeypatch.setitem(daily.BLOCKS, "world", forbidden)
    p, _, ctx = full
    _, at = daily.table(p, ChainMap({}, {k: v for k, v in ctx.items() if k[:2] != ("combos", "table")}), True, ("world",))
    assert set(at) == set(daily.BLOCKS) - {"world"}


@boosted
@pytest.mark.parametrize("how,by,ask", [("one", None, "which"), ("recent", None, "direction"), ("input", "swing", "which"),
                                        ("input", "coin", "direction"), ("separate", "coin", "which"),
                                        ("separate", "ret60", "direction"), ("weights", "swing", "direction"),
                                        ("residual", "coin", "direction")])
def test_a_trial_uses_only_the_past(full, how, by, ask, monkeypatch):
    monkeypatch.setattr(core, "ROUNDS", 20)
    monkeypatch.setattr(regimes, "MIN_ROWS", 100)
    p, x, ctx = full
    s = regimes.forecast(p, ChainMap({}, ctx), "coin", ask, 7, how, by)
    assert np.isfinite(s[core.FIRST:]).any() and np.isnan(s[:core.FIRST]).all()
    k = core.FIRST + daily.EVERY + 1  # one row after the second model
    q, y = cut(p, x, k)
    q.funding[-1], q.fill[-1] = 9.0, np.nan
    again = regimes.forecast(q, ready(q, y, known=k - 1, days=len(p.day)), "coin", ask, 7, how, by)
    assert np.allclose(again, s[:k], rtol=1e-3, atol=1e-4, equal_nan=True)


@boosted
def test_models_of_their_own_help_when_the_states_differ(full, monkeypatch):
    """The sign of the one input that matters turns with the state: one model sees nothing, one per state sees it all."""
    monkeypatch.setattr(core, "ROUNDS", 60)
    p, _, ctx = full
    own = ChainMap({}, ctx)
    rng = np.random.default_rng(0)
    col, mask = regimes.context.slots(p)
    s = np.broadcast_to(np.where(np.arange(len(mask)) // 40 % 2 == 0, 1.0, -1.0)[:, None], mask.shape)
    X, at = daily.table(p, ctx, False, skip=("world",))
    X = np.array(X)
    X[:, :, at["price"][0]] = signal = rng.normal(size=mask.shape).astype(np.float32)
    own["combos", "table", False, "world"] = X, at
    own["combos", "target", "direction", 1] = np.where(mask, s * signal + rng.normal(0, 0.5, mask.shape), np.nan)
    own["regimes", "state", "stage"] = s
    y = np.full(p.close.shape, np.nan)
    np.put_along_axis(y, col, s * signal, 1)
    skill = {how: np.nanmean(np.sign(regimes.forecast(p, own, "coin", "direction", 1, how, None if how == "one" else "stage")
                                     * y)) for how in ("one", *regimes.HOW)}
    assert skill["one"] < 0.2 and min(skill["separate"], skill["residual"], skill["input"]) > 0.4
    assert skill["one"] < skill["weights"] < skill["separate"]


def test_the_controls_have_states(full):
    p, _, ctx = full
    own = ChainMap({}, ctx)
    oracle, late, chance = (regimes.state(p, own, by)[:, 0] for by in ("oracle", "late", "chance-3"))
    assert np.array_equal(late[regimes.LATE:], oracle[:-regimes.LATE], equal_nan=True) and np.isnan(late[:regimes.LATE]).all()
    assert set(chance[np.isfinite(chance)]) <= {-1, 0, 1} and not np.array_equal(chance, regimes.state(p, own, "chance-10")[:, 0])


def test_compare_finds_the_way_that_helps():
    rng = np.random.default_rng(0)
    cases = [{"inputs": "coin", "ask": a, "days": 7} for a in ("which", "direction")]
    common, trials, net, ctrl, cnet = rng.normal(0.0005, 0.01, (1500, 2)), [], [], [], []
    for k, c in enumerate(cases):
        add = lambda rows, cols, gain, **q: (rows.append({"params": {**c, **q}}),  # noqa: E731
                                             cols.append(common[:, k] + rng.normal(gain, 0.002, 1500)))
        add(trials, net, 0, how="one")
        for by in regimes.THREE:
            add(trials, net, 0.001, how="separate", by=by)
            add(trials, net, 0, how="input", by=by)
        for i in range(42):
            add(ctrl, cnet, 0, how="separate", by=f"chance-{i}")
            add(ctrl, cnet, 0, how="input", by=f"chance-{i}")
        add(ctrl, cnet, 0.002, how="separate", by="oracle")
    got = regimes.compare(trials, np.column_stack(net), ctrl, np.column_stack(cnet), n_boot=300)
    assert got["separate", "all"]["sharpe"] > 1 and got["separate", "all"]["p"] < 0.02 and got["input", "all"]["p"] > 0.02
    assert got["separate", "oracle"]["sharpe"] > got["separate", "all"]["sharpe"]
    assert got["separate", "chance"]["above"] == 7 and got["input", "chance"]["above"] <= 3
    assert abs(got["separate", "chance"]["sharpe"]) < 0.25  # `one` has an error of 0.1 of its own in each case
    assert got["separate", "chance"]["detected"] > 1
