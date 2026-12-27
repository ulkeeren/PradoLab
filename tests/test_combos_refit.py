"""The comparison of refit paces (TG-84): only the pace differs, and the paired change is worked out on the right pairs."""
import numpy as np
import pytest

from pradolab.xs.learned import context, core
from pradolab.xs.learned.combos import daily, refit


def test_32_trials_the_slow_ones_last():
    params = [p for job in refit.GRID for _, p, _ in job]
    assert len(params) == 32 and len({tuple(p.items()) for p in params}) == 32
    assert [p["every"] for p in params] == [182] * 8 + [91] * 8 + [28] * 8 + [7] * 8


def test_a_trial_passes_its_pace_and_keeps_the_rest(monkeypatch):
    rng, seen = np.random.default_rng(0), []
    mask, col = np.ones((40, 3), bool), np.tile([2, 0, 1], (40, 1))
    X, y, s = rng.normal(size=(40, 3, 9)), rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
    at = {name: [i] for i, name in enumerate(refit.regimes.INPUTS["all"])}
    monkeypatch.setattr(daily, "table", lambda p, ctx, ranks, skip=(): (X, at))
    monkeypatch.setattr(daily, "target", lambda p, ctx, ask, days: y)
    monkeypatch.setattr(context, "slots", lambda p: (col, mask))
    monkeypatch.setattr(core, "walk_forward", lambda *a, **k: seen.append((a, k)) or s)
    monkeypatch.setattr(daily, "judged", lambda p, ctx, out, ask, days: out)
    p = type("P", (), {"close": np.zeros((40, 3))})
    for every in refit.EVERY:
        out = refit.trial(p, {}, "coin", "which", 7, every)
        assert (out[:, 2] == s[:, 0]).all() and (out[:, 0] == s[:, 1]).all()  # slots back to coins
    assert [k for _, k in seen] == [{"every": e} for e in refit.EVERY]
    assert all(a[0].shape == (40, 3, 4) and a[3] == 7 for a, _ in seen)  # price, risk, volume and funding only


def test_compare_pairs_the_same_case():
    rng = np.random.default_rng(0)
    trials = [{"params": p} for job in refit.GRID for _, p, _ in job]
    base = {tuple(c.values()): rng.normal(0.0002 * i, 0.01, 1500) for i, c in enumerate(refit.CASES)}
    lift = {182: 0.0, 91: 0.0, 28: 0.001, 7: 0.001}
    net = np.column_stack([base[tuple(m["params"].values())[:3]] + lift[m["params"]["every"]] for m in trials])
    order = rng.permutation(32)  # by the parameters, not by the place
    got = {(m["every"], m["against"]): m for m in refit.compare([trials[i] for i in order], net[:, order], n_boot=300)}
    assert got[91, 182]["sharpe"] == pytest.approx(0) and got[91, 182]["p"] == 1
    assert got[28, 182]["sharpe"] == pytest.approx(0.001 / 0.01 * 365 ** 0.5, rel=0.05) and got[28, 182]["p"] < 0.01
    assert got[7, 28]["sharpe"] == pytest.approx(0) and len(got[7, 28]["cases"]) == 8
