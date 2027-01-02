r"""Costs known while learning: the idea of Jensen, Kelly, Malamud and Pedersen on our dollar bar models (TG-94).

    python -m research.cost_taught --root E:\tgdata --out E:\tgdata\xs\runs\costtaught-tg94 --cache FOLDER [--device cuda]
    needs: python -m pradolab.xs.dollar build. FOLDER keeps the forecasts, so that a run that was stopped goes on where it was.

"Machine Learning and the Implementable Efficient Frontier" (RFS 2026): do not forecast a return and subtract the costs afterwards; let the model put
out the position itself and fit it to return - costs - risk in one step (eqs. 9, 25, 26). It then learns where an edge can be used. The cost is paid on
the change of the position, so a signal that lasts is cheap. Their cost is price impact, ours the same share of every trade (7 bps a side).
The models are `direction` of xs/sampled.py (TG-85): XGBoost for all instruments, all inputs, triple-barrier bets, a refit every 91 days, the next fine
bar's close, funding. Only what the model is taught differs. In units of the barrier's width (one volatility over the horizon): z is what a long from
this bar earns from fill to fill until its barrier, at most 3 either way; c the cost of both sides; f the position asked for, which is the model's output.
Fixed before the first run:
- today: the chance that the barrier above comes first; a bet of full size where the expected move exceeds both sides' cost, which is subtracted after
  the learning. (So the control "today's forecast, only where its gain exceeds the cost" is today's model itself.)
- each bet: f maximises f z - c|f| - f^2/2, the net return less the risk. The bet is f: its side, and its size in volatilities.
- changes: the same, but c/2 is paid on |f - f a horizon earlier| of the same instrument, as in the paper: what goes on costs nothing.
- weighted: today's model, its rows weighted by how far the move exceeds the cost, |z| - c; where neither a long nor a short pays, nothing is learned.
Three ways x labels over 25 bars (about a day) and 175 (about a week) = 6 trials, each against today's model at the same horizon.
- No setting is searched. The penalty on risk is that of a z with variance 1 (without costs the objective is then plain least squares). With costs in
  proportion to the trade another risk aversion makes all bets larger or smaller alike, and the Sharpe ratio stays. |f| is rounded off within KINK = 0.5%
  of a volatility; a bet under LEAST = 1% is none. Rows count a quarter in `each bet`, `changes` and `blind`, as they do in today's loss at a chance of one
  half, so that the limits on the trees (core.XGB) mean the same.
- Everywhere, today's model too: a position that goes on in another size pays for the difference (sampled.bets lets it have that for nothing).
- To see where a gain comes from, counted nowhere. sized: today's forecast, the size of a bet what is left after the cost, in volatilities (the paper's rival
  "Static-ML"). blind: the objective without costs, c subtracted from |f| afterwards: against it `each bet` differs only in what it knew while learning.
What counts: teaching the costs helps if the mean gain in Sharpe over the 6 pairs is above zero with p < 5% (bootstrap of blocks of 20 days, the same
days for all) AND the mean gain at double costs is above zero. A single pair counts only with p < 5% after Holm's correction for the 6 and a gain at
double costs. The verdict is that of the coins, 2021 on. Stocks, metals, oil and currencies have a year of trades: the same table, no verdict.
"""
import argparse
import copy
import json
import logging
import os
import pickle
from types import SimpleNamespace

import numpy as np

from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import sampled
from pradolab.xs.learned import core
from research.chain_models import HORIZONS, bootstrap, holm, p_of
from research.coin_cap import sharpe
from research.hold_spread import record

log = logging.getLogger("pradolab.taught")

TRIALS, OTHERS = ("each bet", "changes", "weighted"), ("sized", "blind")
MODELS = ("today", "each bet", "changes", "weighted", "blind")
KINK, LEAST, MOST = 0.005, 0.01, 3.0
KEPT = ("j", "at", "t1", "ok", "usual", "price", "filled", "unit", "cost")


def earned(rows, horizon: int):
    """Puts on the rows the barrier's width `unit`, `z` and `cost` in it, `before` (the row a horizon earlier, -1: none), and when z was known."""
    rows.unit = rows.sigma * np.sqrt(horizon)
    rows.cost = np.nan_to_num(2 * sampled.PER_SIDE / rows.unit, nan=0.0).astype(np.float32)
    z, rows.before = np.zeros(len(rows.at), np.float32), np.full(len(rows.at), -1)
    rows.known, rows.learn = rows.end.copy(), rows.ok.copy()
    for s in rows.of.values():
        k = s.start + np.flatnonzero(rows.ok[s])
        out = s.start + rows.t1[k]
        z[k] = np.clip((rows.price[out] / rows.price[k] - 1) / rows.unit[k], -MOST, MOST)
        rows.known[k] = rows.filled[out]
        rows.learn[k] = rows.filled[out] > rows.at[out]  # the last bars of all have no fine bar after them
        rows.before[s.start + horizon:s.stop] = np.arange(s.start, s.stop - horizon) if s.stop - s.start > horizon else -1
    rows.z = z


def bend(x):
    """Slope and curvature of |x|, rounded off within KINK."""
    r = np.sqrt(x * x + KINK * KINK)
    return x / r, KINK * KINK / r ** 3


def utility(z, cost, w, before=None):
    """The objective for xgb.train: slope and curvature of -w (f z - costs - f^2 / 2) in the position f. Costs: both sides of every bet, or, with
    `before` (place of the row a horizon earlier, -1: none), half of them on each change, from nothing and back to nothing at the ends.
    The curvature is that of the risk, and more only where a step of `eta` would else jump over the kink: XGBoost takes every row for itself and does not
    see that the two ends of a position that goes on move together, so the full one all but stops a signal that lasts."""
    def damped(slope, curve):
        return slope, np.maximum(w, 2 * core.XGB["eta"] * curve)

    if before is not None:
        has, half = np.flatnonzero(before >= 0), w * cost / 2
        last = np.ones(len(z), bool)
        last[before[has]] = False

    def obj(f, _):
        if before is None:
            g, h = bend(f)
            return damped(w * (f - z + cost * g), w * (1 + cost * h))
        step = f.copy()
        step[has] -= f[before[has]]
        g, h = (half * v for v in bend(step))
        out, into = (half * v * last for v in bend(f))
        back = lambda v: np.bincount(before[has], v[has], len(f)).astype(np.float32)  # noqa: E731
        return damped(w * (f - z) + g - back(g) + out, w + h + back(h) + into)
    return obj


def taught(device: str, cost, before=None):
    """A fit for sampled.walk whose output is the position. `cost`, `before`: of all rows."""
    def fit(X, y, w):
        import xgboost as xgb

        class Feed(xgb.DataIter):  # as in sampled.booster
            def __init__(self):
                super().__init__()
                self.parts = X.batches()

            def reset(self):
                self.parts = X.batches()

            def next(self, input_data):
                if (part := next(self.parts, None)) is None:
                    return 0
                input_data(data=part[1], label=y[part[0]])
                return 1

        d, old = xgb.QuantileDMatrix(Feed(), nthread=core.XGB["nthread"]), None
        if before is not None:
            want = before[X.rows]
            old = np.minimum(np.searchsorted(X.rows, want), len(X.rows) - 1)
            old = np.where(X.rows[old] == want, old, -1)
        b = xgb.train({**core.XGB, "device": device, "base_score": 0.0}, d, core.ROUNDS, obj=utility(y, cost[X.rows], w, old))
        return lambda Q: np.concatenate([b.predict(xgb.DMatrix(q, nthread=core.XGB["nthread"])) for _, q in Q.batches()])
    return fit


def learned(rows, name: str, device: str) -> np.ndarray:
    """One model's forecasts of all rows, out of sample: a chance for `today` and `weighted`, else a position."""
    if name == "today":
        return sampled.walk(rows, rows.y, rows.ok, sampled.booster(device), rows.columns())
    late = SimpleNamespace(X=rows.X, at=rows.at, end=rows.known, w=rows.w)
    go = lambda y, fit, w: sampled.walk(late, y, rows.learn, fit, rows.columns(), w)  # noqa: E731
    if name == "weighted":
        return go((rows.z > 0).astype(np.int8), sampled.booster(device), rows.w * np.maximum(np.abs(rows.z) - rows.cost, 0))
    fit = {"blind": sampled.booster(device, "reg:squarederror", base_score=0.0), "each bet": taught(device, rows.cost),
           "changes": taught(device, rows.cost, rows.before)}[name]
    return go(rows.z, fit, rows.w / 4)


def forecasts(root, horizons, device: str, cache, symbols=None):
    """(horizon, what the rules need of the rows, {model: forecasts}); what the folder `cache` has is not trained again."""
    os.makedirs(cache, exist_ok=True)
    world = None
    for h in horizons:
        table = os.path.join(cache, f"rows-{h}.pkl")
        paths = {name: os.path.join(cache, f"{name.replace(' ', '-')}-{h}.npy") for name in MODELS}
        if not all(map(os.path.exists, (table, *paths.values()))):
            world = world or sampled.World(root, symbols)
            rows = sampled.Rows(world, "dollar", horizon=h)
            earned(rows, h)
            log.info("%d bars ahead: %d instruments, %d rows, a median cost of %.3f of the barrier (coins %.3f)", h, len(world.names), len(rows.at),
                     np.median(rows.cost[rows.ok]), np.median(rows.cost[rows.ok & world.coin[rows.j]]))
            small = copy.copy(world)
            small.fine = {}  # gigabytes that the rules do not need
            kept = SimpleNamespace(world=small, of=rows.of, **{k: np.array(getattr(rows, k)) for k in (*KEPT, "y", "w")})
            atomic_write(table, lambda f: pickle.dump(kept, f, protocol=5))  # noqa: B023
            for name, path in paths.items():
                if not os.path.exists(path):
                    p = learned(rows, name, device)
                    atomic_write(path, lambda f: np.save(f, p.astype(np.float32)))  # noqa: B023
                    log.info("%d bars ahead: %s is learned", h, name)
            del rows, kept
        with open(table, "rb") as f:
            rows = pickle.load(f)
        p = {name: np.load(path) for name, path in paths.items()}
        if any(len(v) != len(rows.at) for v in p.values()):
            raise ValueError(f"{cache}: forecasts of other rows; use a new folder")
        yield h, rows, p


def asked(rows, p: dict) -> dict:
    """{rule: (side, size) of the bet from each row}."""
    both = 2 * sampled.PER_SIDE
    out = {name: (sampled.direction(rows, p[name]), np.ones(len(rows.at))) for name in ("today", "weighted")}
    move = (2 * p["today"] - 1) * rows.usual
    for name, side, left in (("each bet", p["each bet"], np.abs(p["each bet"])), ("changes", p["changes"], np.abs(p["changes"])),
                             ("sized", move, (np.abs(move) - both) / rows.unit), ("blind", p["blind"], np.abs(p["blind"]) - rows.cost)):
        left = np.nan_to_num(left)
        out[name] = np.where(left > LEAST, np.sign(np.nan_to_num(side)), 0.0), np.clip(left, 0, 1)
    return {name: out[name] for name in ("today", *TRIALS, *OTHERS)}


def resized(b: dict) -> dict:
    """The bets, a position that goes on in another size paying for the difference."""
    same = (b["in"][1:] == b["out"][:-1]) & (b["j"][1:] == b["j"][:-1]) & (b["side"][1:] == b["side"][:-1])
    change = np.r_[0.0, np.where(same, np.abs(np.diff(b["w"])), 0.0)][:len(b["w"])]
    return {**b, "fees": b["fees"] + sampled.PER_SIDE * change / np.maximum(b["w"], 1e-300)}


def run(root, out, cache, device: str, symbols=None, horizons=HORIZONS) -> dict:
    os.makedirs(out, exist_ok=True)
    trials, nets = [], {}
    for h, rows, p in forecasts(root, horizons, device, cache, symbols):
        chance = {k: v if k in ("today", "weighted") else 1 / (1 + np.exp(-v)) for k, v in p.items()}  # the same order, which is all the AUC sees
        auc = {k: sampled.skill(rows, v).get("auc") for k, v in chance.items()}
        bets = {rule: resized(sampled.bets(rows, *way)) for rule, way in asked(rows, p).items()}
        for book, mine in (("coins", rows.world.coin), ("other markets", ~rows.world.coin)):
            daily = {rule: sampled.daily(rows.world, b, mine) for rule, b in bets.items()}
            if not all(r["gross"].any() for r in daily.values()):
                log.info("%s, %d bars ahead: a rule never trades, left out", book, h)
                continue
            first = max(np.argmax(r["gross"] > 0) for r in daily.values())  # the first day on which every rule has held something
            for rule, r in daily.items():
                r, b, key = {k: v[first:] for k, v in r.items()}, bets[rule], f"{book}|{h}|{rule}"
                nets |= {f"{key}|{k}": r[k] for k in ("day", "net", "before_costs", "fees")}
                trials.append({"book": book, "horizon": h, "rule": rule, "auc": auc.get(rule, auc["today"]),
                               **record(r, {k: v[mine[b["j"]]] for k, v in b.items()})})
                log.info("%-28s Sharpe %+.2f, before costs %+.2f", key, trials[-1]["sharpe"], trials[-1]["sharpe_before_costs"])
    got = {book: report(book, trials, nets) for book in dict.fromkeys(t["book"] for t in trials)}
    atomic_write(os.path.join(out, "nets.npz"), lambda f: np.savez_compressed(f, **nets))
    atomic_write(os.path.join(out, "trials.json"), lambda f: f.write(json.dumps(trials, indent=1).encode()))
    atomic_write(os.path.join(out, "result.json"), lambda f: f.write(json.dumps(got, indent=1).encode()))
    return got


def report(book: str, trials, nets) -> dict:
    """Judges the pairs of one book and prints them; writes each trial's numbers into it."""
    mine = [t for t in trials if t["book"] == book]
    of = lambda t, k: nets[f"{book}|{t['horizon']}|{t['rule']}|{k}"]  # noqa: E731
    first = max(of(t, "day")[0] for t in mine)
    column = lambda ts, k: np.column_stack([of(t, k)[of(t, "day") >= first] for t in ts])  # noqa: E731
    twin = {t["horizon"]: t for t in mine if t["rule"] == "today"}
    new = [t for t in mine if t["rule"] != "today"]
    old = [twin[t["horizon"]] for t in new]
    gain, draws = bootstrap(column(old, "net"), column(new, "net"))
    before = sharpe(column(new, "before_costs")) - sharpe(column(old, "before_costs"))
    double = sharpe(column(new, "net") - column(new, "fees")) - sharpe(column(old, "net") - column(old, "fees"))
    for t, *v in zip(new, gain, before, double, p_of(draws)):
        t |= dict(zip(("gain", "gain_before_costs", "gain_double_costs", "p"), map(float, v)))
    pairs = [i for i, t in enumerate(new) if t["rule"] in TRIALS]
    for i, q in zip(pairs, holm(p_of(draws[:, pairs]))):
        new[i] |= {"holm": float(q), "passes": bool(q < 0.05 and gain[i] > 0 and double[i] > 0)}
    days = len(column(new, "net"))
    print(f"\n{book}, {days} days; turnover and drawdown at the volatility of today's model")
    print(f"{'ahead':>5} {'':<10}{'AUC':>6}{'Sharpe':>7}{'before':>7}{'x2':>7}{'turnover':>9}{'drawdown':>9}{'bps a trip':>11}{'days':>6}{'vol':>7}"
          f"{'gain':>7}{'before':>7}{'x2':>7}{'p':>7}{'Holm':>7}")
    for t in mine:
        net, was = column([t], "net")[:, 0], column([twin[t["horizon"]]], "net")[:, 0]
        k = was.std() / net.std() if net.std() > 0 else np.nan
        grown = np.cumprod(1 + k * net)
        t |= {"turnover_same_vol": float(k * column([t], "fees").sum() / sampled.PER_SIDE / days * 365),
              "max_drawdown_same_vol": float((grown / np.maximum(np.maximum.accumulate(grown), 1) - 1).min())}
        print(f"{t['horizon']:>5} {t['rule']:<10}{t['auc']:>6.3f}{t['sharpe']:>+7.2f}{t['sharpe_before_costs']:>+7.2f}{t['sharpe_double_costs']:>+7.2f}"
              f"{t['turnover_same_vol']:>9.0f}{t['max_drawdown_same_vol']:>9.0%}{t['per_bet']:>11.1f}{t['days_held']:>6.1f}{t['vol']:>7.1%}", end="")
        print("" if "gain" not in t else f"{t['gain']:>+7.2f}{t['gain_before_costs']:>+7.2f}{t['gain_double_costs']:>+7.2f}{t['p']:>7.3f}"
              + (f"{t['holm']:>7.3f}" + "  PASSES" * t["passes"] if "holm" in t else ""))
    print("by year: " + " ".join(f"{y:>6}" for y in mine[0]["yearly"]))
    for t in mine:
        print(f"{t['horizon']:>5} {t['rule']:<10}" + " ".join(f"{t['yearly'].get(y, np.nan):>+6.2f}" for y in mine[0]["yearly"]))
    out = {}
    for name in ("all", *TRIALS, *OTHERS):
        k = pairs if name == "all" else [i for i, t in enumerate(new) if t["rule"] == name]
        if k:
            x = draws[:, k].mean(axis=1)
            out[name] = {"gain": float(gain[k].mean()), "interval": np.quantile(x, [0.025, 0.975]).tolist(), "p": float(p_of(x[:, None])[0]),
                         "gain_before_costs": float(before[k].mean()), "gain_double_costs": float(double[k].mean())}
            print(f"{name:<9} mean gain {out[name]['gain']:+.3f}, 95% [{out[name]['interval'][0]:+.3f}, {out[name]['interval'][1]:+.3f}], "
                  f"p {out[name]['p']:.3f}, before costs {out[name]['gain_before_costs']:+.3f}, at double costs {out[name]['gain_double_costs']:+.3f}")
    a = out["all"]
    out["passes"] = bool(a["gain"] > 0 and a["p"] < 0.05 and a["gain_double_costs"] > 0)
    if book == "coins":
        print("teaching the costs helps" if out["passes"] else "no proof that teaching the costs helps")
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--cache", required=True)
    a.add_argument("--device", default="cpu")
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    background()
    run(a.root, a.out, a.cache, a.device)


if __name__ == "__main__":
    main()
