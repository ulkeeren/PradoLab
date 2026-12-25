"""One model for all regimes, or one each for the bullish, the neutral and the bearish? (TG-74)

    python -m pradolab.xs combos --root E:\\tgdata --only regimes --out RUN [--device cuda]
    python -m pradolab.xs combos --root E:\\tgdata --only controls --out CONTROLS [--device cuda]
    python -m pradolab.xs.learned.combos.regimes RUN CONTROLS

The forecasts of daily.py (`which` coin and `direction`, 1, 7 and 28 days ahead) from what we know of the coin itself
(`coin`: price, risk, volume, funding) or that plus sectors, sessions, rules and positioning (`all`; the world block is
left out, FRED does not allow its data here). `by` is the regime of phases.py that was known at each close. The ways to
use it, `how`:
- `one`: one model that is told nothing; the one to beat.
- `recent`: one model where a day counts half as much for every year it lies back: maybe the present differs from the
  past without any regime.
- `input`: one model that gets the state as one more input (for `which` also times the coin's beta, see context.py).
- `separate`: a model per state, taught and used on the days of that state only. The bullish model is the one that
  trades while the state is bullish, and so on. A state with fewer than 500 rows so far has no model: no trade.
- `weights`: a model per state taught on all days, the days of other states at half weight (ours). Boot & Pick, "Optimal
  Forecasts from Markov Switching Models" (JBES 2018): other regimes still teach something, so do not drop them.
- `residual`: `one`, corrected per state by 50 trees that learn what it left over on the days of that state (after the
  gated residual experts of arXiv 2608.12251, which beat a hard switch there).

With enough models something always looks better, so `controls` trains the same ways on states that say nothing or say
too much. They are no trials, nobody could or would trade them:
- `chance-i`: 42 random chains (phases.chain), six for each detector with three states, as long-lived as that detector's.
- `oracle`: the regime of the day ahead as dated years later, the most a perfect detector could give; `late` is the same 13
  days late, the median delay of `swing`.
`compare` puts them side by side: `separate` on chance states less `one` is what splitting the data costs; on detected
states less on chance states is what the regime itself is worth.
"""
import json
import math
import os
import sys

import numpy as np

from ... import lab, phases
from .. import context, core
from ..core import xs_rank
from . import daily

COIN = ("price", "risk", "volume", "funding")
INPUTS = {"coin": COIN, "all": (*COIN, "sectors", "sessions", "rules", "positioning")}
HOW = ("input", "separate", "weights", "residual")
THREE = tuple(d for d in phases.DIRECTION if d != "stages4")
HALF_LIFE, OTHERS, CORRECTION, LATE, MIN_ROWS = 365, 0.5, 50, 13, 500


def state(p, ctx, by: str) -> np.ndarray:
    """[T x K] the state of each slot's coin at each close."""
    key = "regimes", "state", by
    if key not in ctx:
        kind, _, i = by.partition("-")
        if kind == "chance":
            s = phases.chain(phases.detect(p, ctx, THREE[int(i) % len(THREE)]), np.random.default_rng(int(i)))
        elif kind in ("oracle", "late"):
            s = phases.hindsight(p)
            s = s if kind == "oracle" else np.r_[np.full(LATE, np.nan), s[:-LATE]]
        else:
            s = phases.detect(p, ctx, by)
        col, _ = context.slots(p)
        ctx[key] = np.take_along_axis(s, col, 1) if s.ndim == 2 else np.broadcast_to(s[:, None], col.shape)
    return ctx[key]


def _train(X, y, rounds: int = core.ROUNDS, weight=None, base=None):
    """X -> the forecast of trees taught on (X, y); on top of the forecast `base` they learn what it left over."""
    import xgboost as xgb
    data = lambda q, **more: xgb.DMatrix(q, nthread=core.XGB["nthread"], **more,  # noqa: E731
                                         **({} if base is None else {"base_margin": base(q)}))
    b = xgb.train(core.XGB, data(X, label=y, weight=weight), rounds)
    return lambda q: b.predict(data(q))


def fit(how: str):
    """A `fit` for core.walk_forward on inputs whose last column is the state of the row."""
    def train(X, y, day):
        s, X = X[:, -1], X[:, :-1]
        if how == "one":
            one = _train(X, y)
            return lambda q: one(q[:, :-1])
        if how == "recent":
            one = _train(X, y, weight=0.5 ** ((day[-1] - day) / HALF_LIFE))
            return lambda q: one(q[:, :-1])
        base = _train(X, y) if how == "residual" else None
        models = {}
        for k in np.unique(s[np.isfinite(s)]):
            own = s == k
            if own.sum() < MIN_ROWS:
                continue
            models[k] = _train(X, y, weight=np.where(own, 1.0, OTHERS)) if how == "weights" else \
                _train(X[own], y[own], CORRECTION if base else core.ROUNDS, base=base)

        def predict(q):
            z, q = q[:, -1], q[:, :-1]
            out = base(q) if base else np.full(len(q), np.nan)
            for k, m in models.items():
                if (z == k).any():
                    out[z == k] = m(q[z == k])
            return out
        return predict
    return train


def forecast(p, ctx, inputs: str, ask: str, days: int, how: str, by: str | None = None) -> np.ndarray:
    """[T x N] out-of-sample scores around 0; NaN before the first model and where a state has none."""
    X, at = daily.table(p, ctx, ask == "which", skip=("world",))
    col, mask = context.slots(p)
    X = X[:, :, [i for name in INPUTS[inputs] for i in at[name]]]
    s = np.full(mask.shape, np.nan) if by is None else state(p, ctx, by)
    more, how = [s], how
    if how == "input":  # an input like any other, and no state for `fit` to go by
        beta = np.take_along_axis(xs_rank(core.coin_features(p, ctx)["beta"], p.universe) - 0.5, col, 1)
        more, how = [s] + ([s * beta] if ask == "which" else []) + [np.full(mask.shape, np.nan)], "one"
    X = np.concatenate([X, np.stack(more, axis=2).astype(np.float32)], axis=2)
    s = core.walk_forward(X, daily.target(p, ctx, ask, days), mask, days, fit(how), every=daily.EVERY)
    out = np.full(p.close.shape, np.nan)
    t, k = np.nonzero(mask)
    out[t, col[t, k]] = s[t, k]
    return out


def trial(p, ctx, inputs: str, ask: str, days: int, how: str, by: str | None = None) -> dict:
    return daily.judged(p, ctx, forecast(p, ctx, inputs, ask, days, how, by), ask, days)


def prepare(p, ctx, names=tuple(phases.DETECTORS)):
    for ask in ("which", "direction"):
        daily.table(p, ctx, ask == "which", skip=("world",))
        for days in daily.DAYS:
            daily.target(p, ctx, ask, days)
    for by in names:
        state(p, ctx, by)
    ctx.pop("votes", None)  # the tables hold them now


CASES = [{"inputs": i, "ask": a, "days": d} for i in INPUTS for a in ("which", "direction") for d in daily.DAYS]
GRID = [[("combo_regimes", {**c, "how": how}, trial)] for c in CASES for how in ("one", "recent")] + \
       [[("combo_regimes", {**c, "how": how, "by": by}, trial)] for c in CASES for by in phases.DETECTORS for how in HOW]


# --- the result ------------------------------------------------------------------------------------------------------

def compare(trials: list[dict], net, controls: list[dict], cnet, n_boot: int = 2000, seed: int = 0) -> dict:
    """What every way adds to the yearly Sharpe of `one` in the same case, averaged over the cases, with its standard error
    and two-sided p-value from redrawn histories (the same days for all): {(how, by): ...}, `by` a detector, "all" of them,
    "oracle", "late" or "chance". For the last, `low` to `high` is what luck alone does on its two cases, `detected` what the
    real detectors with three states did there, and `above` how many of these beat 95% of the chains."""
    from ....backtest.reality import block_length, day_counts
    case = lambda m: tuple(m["params"][k] for k in ("inputs", "ask", "days"))  # noqa: E731
    rows, r = [*trials, *controls], np.hstack([net, cnet])
    base = {case(m): i for i, m in enumerate(trials) if m["params"]["how"] == "one"}
    pairs = {}
    for i, m in enumerate(rows):
        how, by = m["params"]["how"], m["params"].get("by")
        if how == "one":
            continue
        pairs.setdefault((how, by), []).append((i, base[case(m)]))
        if by in phases.DETECTORS:
            pairs.setdefault((how, "all"), []).append((i, base[case(m)]))
    used = sorted({i for v in pairs.values() for pair in v for i in pair})
    c = day_counts(len(r), max(block_length(r[:, i]) for i in used), n_boot, np.random.default_rng(seed)) / len(r)
    seen, luck = context.sharpe(r.mean(axis=0), (r ** 2).mean(axis=0)), context.sharpe(c @ r, c @ r ** 2)
    out = {}
    for key, v in pairs.items():
        a, b = (list(x) for x in zip(*v))
        d, drawn = (seen[a] - seen[b]).mean(), (luck[:, a] - luck[:, b]).mean(axis=1)
        out[key] = {"trials": len(v), "sharpe": float(d), "se": float(drawn.std()),
                    "p": float((np.sum(np.abs(drawn - d) >= abs(d)) + 1) / (n_boot + 1))}
    for how in HOW:
        chains = np.array([out.pop(k)["sharpe"] for k in list(out) if k[0] == how and str(k[1]).startswith("chance")])
        if len(chains):
            same = {case(m) for m in controls if str(m["params"].get("by")).startswith("chance")}
            mine = np.array([np.mean([seen[i] - seen[base[case(m)]] for i, m in enumerate(trials) if case(m) in same and
                                      (m["params"]["how"], m["params"].get("by")) == (how, d)]) for d in THREE])
            out[how, "chance"] = {"trials": len(chains) * len(same), "sharpe": float(chains.mean()),
                                  "low": float(np.quantile(chains, 0.05)), "high": float(np.quantile(chains, 0.95)),
                                  "detected": float(mine.mean()), "above": int((mine > np.quantile(chains, 0.95)).sum())}
    return out


def main(run: str, controls: str):
    from . import gather
    load = lambda d, name: gather(sorted(  # noqa: E731
        os.path.join(d, name, f) for f in os.listdir(os.path.join(d, name)) if f.endswith(".npz")))
    (trials, net, _), (ctrl, cnet, _) = load(run, "regimes"), load(controls, "controls")
    got = compare(trials, net, ctrl, cnet)
    print(f"{'how':<10}{'regime':<10}{'trials':>7}{'change of the Sharpe':>22}{'p':>8}")
    for (how, by), m in sorted(got.items(), key=lambda x: (x[0][0], -x[1]["sharpe"])):
        if by == "chance":
            print(f"{how:<10}{by:<10}{m['trials']:>7}{m['sharpe']:>+12.2f}, 90% of them {m['low']:+.2f} to {m['high']:+.2f}; "
                  f"on these cases the real detectors gave {m['detected']:+.2f}, {m['above']} of {len(THREE)} above that range")
        else:
            print(f"{how:<10}{by or '-':<10}{m['trials']:>7}{m['sharpe']:>+12.2f} +- {m['se']:.2f}{m['p']:>12.2f}")
    with open(os.path.join(run, "arms.json"), "w", encoding="utf-8") as f:
        json.dump([{"how": h, "by": b, **{k: None if isinstance(v, float) and math.isnan(v) else v for k, v in m.items()}}
                   for (h, b), m in got.items()], f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
