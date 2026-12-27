"""Does a model that is refitted more often trade better? (TG-84)

    python -m pradolab.xs combos --root E:\\tgdata --only refit --out RUN [--device cuda]
    python -m pradolab.xs.learned.combos.refit RUN

Eight cases of regimes.py's `one` (one XGBoost for all coins; inputs `coin` or `all`; `which` coin or `direction`; 7 or 28 days
ahead), each refitted every 182 days, as the live ones are, or every 91, 28 or 7. Everything else is the same: rows, seed, books,
costs. The first model is fitted on the same day in all four, so the only difference is how old a model gets. 32 trials.
The plan and what follows from which answer were frozen in ROOT/train/plan-refit.md before the first run.
"""
import json
import os
import sys

import numpy as np

from .. import context, core
from . import daily, regimes

EVERY = (182, 91, 28, 7)


def trial(p, ctx, inputs: str, ask: str, days: int, every: int) -> dict:
    X, at = daily.table(p, ctx, ask == "which", skip=("world",))
    col, mask = context.slots(p)
    s = core.walk_forward(X[:, :, [i for name in regimes.INPUTS[inputs] for i in at[name]]], daily.target(p, ctx, ask, days), mask,
                          days, core.booster(), every=every)
    out = np.full(p.close.shape, np.nan)
    t, k = np.nonzero(mask)
    out[t, col[t, k]] = s[t, k]
    return daily.judged(p, ctx, out, ask, days)


def prepare(p, ctx):
    regimes.prepare(p, ctx, names=())


CASES = [{"inputs": i, "ask": a, "days": d} for i in regimes.INPUTS for a in ("which", "direction") for d in (7, 28)]
GRID = [[("combo_refit", {**c, "every": e}, trial)] for e in EVERY for c in CASES]  # the slow ones last


def compare(trials: list[dict], net, n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """The change of the yearly Sharpe of every case when it is refitted more often than every 182 days, and against the next slower
    pace: mean over the cases, standard error and two-sided p-value from redrawn histories (the same days for all trials)."""
    from ....backtest.reality import block_length, day_counts
    at = {tuple(m["params"].values()): i for i, m in enumerate(trials)}
    c = day_counts(len(net), max(block_length(x) for x in net.T), n_boot, np.random.default_rng(seed)) / len(net)
    seen, luck = context.sharpe(net.mean(axis=0), (net ** 2).mean(axis=0)), context.sharpe(c @ net, c @ net ** 2)
    out = []
    for a, b in ((91, 182), (28, 182), (7, 182), (28, 91), (7, 28)):
        i, j = ([at[(*case.values(), e)] for case in CASES] for e in (a, b))
        d, drawn = seen[i] - seen[j], (luck[:, i] - luck[:, j]).mean(axis=1)
        out.append({"every": a, "against": b, "sharpe": float(d.mean()), "se": float(drawn.std()), "cases": d.round(3).tolist(),
                    "p": float((np.sum(np.abs(drawn - d.mean()) >= abs(d.mean())) + 1) / (n_boot + 1))})
    return out


def main(run: str):
    from . import gather
    folder = os.path.join(run, "refit")
    trials, net, before = gather(sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".npz")))
    for e in EVERY:
        own = [i for i, m in enumerate(trials) if m["params"]["every"] == e]
        s, g = (context.sharpe(x[:, own].mean(axis=0), (x[:, own] ** 2).mean(axis=0)) for x in (net, before))
        print(f"every {e:>3} days: Sharpe {s.mean():+.2f} on average ({' '.join(f'{v:+.2f}' for v in s)}), "
              f"{g.mean():+.2f} before costs, rank correlation {np.mean([trials[i].get('ic', np.nan) for i in own]):.4f}")
    got = compare(trials, net)
    for m in got:
        print(f"{m['every']:>3} against {m['against']:>3}: {m['sharpe']:+.3f} +- {m['se']:.3f}, p {m['p']:.2f}   {m['cases']}")
    with open(os.path.join(run, "refit.json"), "w", encoding="utf-8") as f:
        json.dump(got, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
