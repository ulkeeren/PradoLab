"""Thousands of models, one question (TG-70): does any mixture of inputs, target, horizon and training make money, and
would we have known which one?

    python -m pradolab.xs combos --root E:\\tgdata [--only daily,meta,hourly] [--device cuda]

Each module here has a `GRID` of jobs fixed before the first run. A job is a list of trials (family, params, fn) that
share one trained model, `fn` as everywhere in the lab. `prepare(p, ctx)` computes once what the jobs share; then jobs
run in threads, each on its own layer over the shared context, so its forecasts are gone when it ends. Every finished
job is a file of its own: after a power cut the same command goes on where it was.

The best of thousands looks good by luck alone. So `report` gives, next to the lab's checks over all trials:
- `follow`: what an account would have made that every 91 days looks at the past only, takes the trial with the best
  Sharpe so far (or the best 5% of them, equal money) and holds it until the next look. It pays for each switch. The one
  thing it cannot undo: we knew in 2026 which kinds of trial to list.
- `effects`: what a block of inputs adds on average over all mixtures it is added to, with its error. Hundreds of pairs
  say more than one winner.
- `halves`: do the trials that were good in the first half of the years stay good in the second?
"""
import importlib
import json
import logging
import math
import os
import zipfile
from collections import ChainMap
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ....backtest.reality import block_length, day_counts
from ... import lab
from .. import core

log = logging.getLogger("pradolab.xs")
MODULES = ("daily", "meta", "hourly")
LOOK, TOP = 91, 0.05
SWITCH = 14e-4  # out of one book of gross 1 and into another, at the lab's 7 bps


def names(job) -> str:
    return json.dumps([[family, params] for family, params, _ in job])


def done(path: str, job) -> bool:
    """A file of this very job, whole (a power cut can leave a broken one)."""
    try:
        with np.load(path) as z:
            return str(z["job"]) == names(job) and len(z["net"]) > 0
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def work(p, ctx, job, path: str):
    own, trials, net, before = ChainMap({}, ctx), [], [], []
    for family, params, fn in job:
        r = fn(p, own, **params)
        r = r if isinstance(r, dict) else lab.evaluate(p, r, start=ctx["start"], R=ctx["R"], **ctx["cost"])
        trials.append({"family": family, "params": params, **r["metrics"], "yearly": lab.yearly(r["day"], r["net"])})
        net.append(r["net"])
        before.append(r["before_costs"])
    with open(path + ".tmp", "wb") as f:
        np.savez(f, job=names(job), trials=json.dumps(trials), net=np.column_stack(net), before=np.column_stack(before))
    os.replace(path + ".tmp", path)


def train(p, ctx, module: str, out: str, workers: int = 3, device: str | None = None) -> list[str]:
    """Run the jobs of a module that have no file under `out` yet; returns every job's file."""
    m, folder = importlib.import_module(f"{__name__}.{module}"), os.path.join(out, module)
    os.makedirs(folder, exist_ok=True)
    paths = [os.path.join(folder, f"{i:05d}.npz") for i in range(len(m.GRID))]
    todo = [(job, path) for job, path in zip(m.GRID, paths) if not done(path, job)]
    print(f"{module}: {len(todo)} of {len(paths)} jobs to run", flush=True)
    if todo:
        if device:
            core.XGB["device"] = device
        m.prepare(p, ctx)
        with ThreadPoolExecutor(workers) as pool:
            runs = [pool.submit(work, p, ctx, *t) for t in todo]
            try:
                for i, r in enumerate(runs, 1):
                    r.result()
                    if i % 25 == 0 or i == len(runs):
                        print(f"{module}: {i} of {len(runs)}", flush=True)
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
    return paths


def gather(paths: list[str]) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """(trials, [T x N] net returns, the same before costs) of the finished jobs."""
    trials, net, before = [], [], []
    for path in paths:
        with np.load(path) as z:
            trials += json.loads(str(z["trials"]))
            net.append(z["net"])
            before.append(z["before"])
    return trials, np.hstack(net), np.hstack(before)


# --- what the whole grid says ----------------------------------------------------------------------------------------

def sharpe(net) -> np.ndarray:
    sd = net.std(axis=0)
    return np.divide(net.mean(axis=0), sd, out=np.zeros(net.shape[1:]), where=sd > 0) * math.sqrt(lab.YEAR)


def follow(net, top: float | None = None) -> np.ndarray:
    """[T] returns of the account that at every LOOK takes the best trial so far, or the best share `top` of them. It is
    in cash until the first look, a year in. Row t - 1 is not complete at the decision of row t: it does not count."""
    out, held = np.zeros(len(net)), np.array([], dtype=int)
    for t in range(4 * LOOK, len(net), LOOK):
        best = np.argsort(-sharpe(net[:t - 1]), kind="stable")[:1 if top is None else max(1, round(top * net.shape[1]))]
        out[t:t + LOOK] = net[t:t + LOOK, best].mean(axis=1)
        out[t] -= SWITCH * (1 - len(np.intersect1d(best, held)) / len(best)) / (1 if len(held) else 2)
        held = best
    return out


def effects(trials: list[dict], net, n_boot: int = 1000, seed: int = 0) -> list[dict]:
    """Per family with `inputs` and per block: the mean change of the yearly Sharpe over all pairs of trials that differ
    in this block only (`case`: only the pairs with that parameter), its standard error from redrawn histories
    (stationary bootstrap, the same days for all trials), and the share of pairs it improved."""
    out = []
    rng = np.random.default_rng(seed)
    for family in dict.fromkeys(m["family"] for m in trials):
        at = {}
        for i, m in enumerate(trials):
            if m["family"] == family and "inputs" in m["params"]:
                rest = tuple(sorted((k, v) for k, v in m["params"].items() if k != "inputs"))
                at[frozenset(m["params"]["inputs"].split("+")), rest] = i
        pairs = {}
        for (blocks, rest), i in at.items():
            for b in blocks:
                if (blocks - {b}, rest) in at:
                    pairs.setdefault((b, None), []).append((i, at[blocks - {b}, rest]))
                    for k, v in rest:
                        pairs.setdefault((b, f"{k}={v}"), []).append((i, at[blocks - {b}, rest]))
        if not pairs:
            continue
        used = sorted(at.values())
        where, r = {i: n for n, i in enumerate(used)}, net[:, used]
        c = day_counts(len(r), max(block_length(x) for x in r.T), n_boot, rng) / len(r)
        mean, square = c @ r, c @ r ** 2
        sd = np.sqrt(np.maximum(square - mean ** 2, 0))
        luck = np.divide(mean, sd, out=np.zeros(mean.shape), where=sd > 0) * math.sqrt(lab.YEAR)
        seen = sharpe(r)
        for (block, case), v in pairs.items():
            a, b = (np.array([where[i] for i in side]) for side in zip(*v))
            d = seen[a] - seen[b]
            out.append({"family": family, "block": block, "case": case, "pairs": len(v), "sharpe": float(d.mean()),
                        "se": float((luck[:, a] - luck[:, b]).mean(axis=1).std()), "better": float((d > 0).mean())})
    return out


def halves(net, top: float = TOP) -> dict:
    """Sharpe of the trials in the first and in the second half of the days: rank correlation, and what the best `top`
    of the first half made in the second against all trials."""
    a, b = (sharpe(x) for x in (net[:len(net) // 2], net[len(net) // 2:]))
    ranks = [np.argsort(np.argsort(x)) for x in (a, b)]
    best = np.argsort(-a)[:max(1, round(top * len(a)))]
    return {"rank_correlation": float(np.corrcoef(ranks)[0, 1]), "best_first": float(a[best].mean()),
            "best_second": float(b[best].mean()), "all_second": float(b.mean())}


def report(trials: list[dict], net, day) -> dict:
    books = {"best so far": follow(net), f"best {TOP:.0%} so far": follow(net, TOP), "all trials": net.mean(axis=1)}
    rep = {"accounts": {k: lab.summary(v) | {"yearly": lab.yearly(day, v)} for k, v in books.items()},
           "effects": effects(trials, net), "halves": halves(net), "above_zero": float((sharpe(net) > 0).mean())}
    print(f"\n{len(trials)} trials, {rep['above_zero']:.0%} with a Sharpe above 0; accounts that knew the past only:")
    for k, m in rep["accounts"].items():
        print(f"  {k:<22} Sharpe {m['sharpe']:.2f} +- {m['sharpe_se']:.2f}, worst fall {m['max_drawdown']:.0%}")
    h = rep["halves"]
    print(f"Best {TOP:.0%} of the first half: Sharpe {h['best_first']:.2f} there, {h['best_second']:.2f} in the second "
          f"(all trials {h['all_second']:.2f}); rank correlation of the halves {h['rank_correlation']:.2f}")
    overall = sorted((e for e in rep["effects"] if not e["case"]), key=lambda e: -e["sharpe"])
    for family in dict.fromkeys(e["family"] for e in overall):
        print(f"What a block adds to the Sharpe, {family}:")
        for e in (e for e in overall if e["family"] == family):
            print(f"  {e['block']:<12} {e['sharpe']:+.3f} +- {e['se']:.3f}, "
                  f"better in {e['better']:.0%} of {e['pairs']}")
    return rep
