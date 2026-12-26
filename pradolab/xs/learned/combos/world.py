"""One model for all markets of the world, one per kind of market, or one per market? (TG-81)

    python -m pradolab.xs.learned.combos.world train --root E:\\tgdata --coins PANEL.npz --out RUN [--device cuda]
    python -m pradolab.xs.learned.combos.world train ... --out CONTROLS --controls
    python -m pradolab.xs.learned.combos.world report RUN CONTROLS --root E:\\tgdata --coins PANEL.npz

The markets are the 36 of markets.py: US stocks and five industries since 1926, Treasuries, currencies, gold and eleven coins.
The question, asked after every close: will this market be higher after its next 5, 21 or 63 open days (`days`)? The answer
2p - 1 is the exposure, so an unsure model holds little. It is judged by the bench of turns.py like every other way to see a
turn: against twelve months of trend (`trend12`), which also stands in where a model has no answer yet.
- `inputs`: `own` (13 numbers from the market's own closes), and with it `others` (the markets of its kind above their 100-day
  mean, the month of the other kinds), `curve` (the 2-year yield, the slope of the Treasury curve and its change, the
  volatility of US stocks, their correlation with bonds; the Fed's curve, a day late), `calendar` (season, distance from the
  turn of the month, weekday), or `all`. The first three are the ones of turning/learned.py.
- `scope` as in scope.py: `all` (the one to beat among the models), `kind`, `market`, and `all+kind`, `all+market`: the model of
  all markets corrected by a small second one. Under 1,000 rows of a kind or 300 of a market (six years) the model of all answers.
- `model`: XGBoost (core.XGB, 200 trees) or a logistic regression. Every kind of market weighs the same in the model of all.
Models learn from every fifth day and are refitted every 252 rows, from row 1,500 on (1931), on everything before. A row is
taught only once its outcome is complete: the days begin at the close after the decision, where turns.py trades.

The trials, fixed before the first run: 5 inputs x 3 horizons x 5 scopes x 2 models = 150. A trial passes as in turns.py: a gain
over trend12 with p < 5% after counting all of them and the 30 methods of TG-76, in three kinds of market and both halves of
the history. A scope is worth having if its mean gain over `all` has p < 5% after Holm's correction for four scopes and is above
all of its controls. Controls (60 runs, no trials; XGBoost on `own`, five seeds): the kinds dealt out anew among the markets,
or every market asking another market's model.
"""
import argparse
import json
import logging
import math
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from ....record.store import atomic_write
from ... import turning, turns
from ...markets import phases_of
from ...panel import DAY_MS
from ...turning.__main__ import kept
from ...turning.__main__ import world as load_world
from ...turning.learned import _around, _seen
from .. import core
from . import scope

BLOCKS = ("others", "curve", "calendar")
INPUTS = ("own", *(f"own+{b}" for b in BLOCKS), "all")
DAYS, SCOPES, LEAST = (5, 21, 63), ("all", "kind", "market", "all+kind", "all+market"), {"kind": 1000, "market": 300}
EVERY, FIRST, FIFTH = 252, 1500, 5


def calendar(day) -> np.ndarray:
    """[T x 4] sine and cosine of the season, days to the nearest turn of a month, weekday, of the date that ends at `day`."""
    date = (day // DAY_MS - 1).astype("datetime64[D]")
    month = date.astype("datetime64[M]")
    gone = (date - month.astype("datetime64[D]")).astype(int)
    left = ((month + np.timedelta64(1, "M")).astype("datetime64[D]") - date).astype(int)
    turn = 2 * np.pi * (date - date.astype("datetime64[Y]").astype("datetime64[D]")).astype(int) / 365.25
    return np.column_stack([np.sin(turn), np.cos(turn), np.minimum(gone, left), (day // DAY_MS + 2) % 7]).astype(np.float32)


def outcome(m, days: int) -> tuple[np.ndarray, int]:
    """([T x M] 1 if the market is higher `days` open days after the close that follows row t, else 0; the number of rows after
    which every outcome is complete). NaN where that takes longer than usual."""
    y, limit = np.full(m.r.shape, np.nan), 2 * days + 10
    for i in range(len(m.name)):
        rows, c = turns.closes_of(m, i)
        c, a = c[1:], np.arange(len(rows) - days - 1)
        soon = rows[a + 1 + days] - rows[a] <= limit
        y[rows[a[soon]], i] = c[a + 1 + days][soon] > c[a + 1][soon]
    return y, limit


def tables(m) -> dict:
    own, others = _seen(m)
    wide = lambda x: np.broadcast_to(x[:, None], (*m.r.shape, x.shape[1]))  # noqa: E731
    return {"own": own, "others": others, "curve": wide(_around(m).astype(np.float32)), "calendar": wide(calendar(m.day))}


def exposures(m, x: dict, inputs: str, days: int, scope_: str, model: str, seed: int | None = None) -> np.ndarray:
    """[T x M] 2p - 1; NaN before the first model and in a market's first year."""
    y, wait = outcome(m, days)
    unit = np.broadcast_to(np.arange(len(m.name), dtype=np.float32)[None, :, None], (*m.r.shape, 1))
    X = np.concatenate([*(x[b] for b in (x if inputs == "all" else inputs.split("+"))), unit], axis=2)
    kind = np.unique(m.kind, return_inverse=True)[1]
    more, by = {}, scope_.removeprefix("all+")
    if scope_ != "all":
        label = kind if by == "kind" else np.arange(len(kind))
        more = {"groups": lambda row: label, "least": LEAST[by], "correct": "+" in scope_,
                "shuffle": None if seed is None else ("deal" if by == "kind" else "swap", seed)}
    ready = np.isfinite(x["own"][:, :, 6])  # a year of returns
    y = np.where((m.day // DAY_MS % FIFTH == 0)[:, None], y, np.nan)
    s = core.walk_forward(X, y, ready, wait, scope.fit(model, True, alike=kind, **more), first=FIRST, every=EVERY)
    return 2 * scope.sigmoid(s) - 1


CASES = [{"inputs": i, "days": d, "model": k} for i in INPUTS for d in DAYS for k in scope.MODELS]
GRID = [{**c, "scope": s} for c in CASES for s in SCOPES]
CONTROLS = [{"inputs": "own", "days": d, "model": "xgb", "scope": s, "seed": i} for i in range(5) for d in DAYS for s in SCOPES[1:]]


def name_of(q: dict) -> str:
    return " ".join(f"{v}" for v in q.values())


def file_of(folder: str, q: dict) -> str:
    return os.path.join(folder, name_of(q).replace(" ", "_") + ".npz")


def train(m, grid: list[dict], folder: str, workers: int = 3):
    """Every trial of the grid that has no file yet; each file is written whole."""
    os.makedirs(folder, exist_ok=True)
    todo = [q for q in grid if not os.path.exists(file_of(folder, q))]
    print(f"{len(todo)} of {len(grid)} trials to run", flush=True)
    if not todo:
        return
    x = tables(m)

    def work(q):
        got = exposures(m, x, q["inputs"], q["days"], q["scope"], q["model"], q.get("seed")).astype(np.float32)
        atomic_write(file_of(folder, q), lambda f: np.savez_compressed(f, x=got, day=m.day, params=json.dumps(q)))
        print(name_of(q), flush=True)

    with ThreadPoolExecutor(workers) as pool:
        runs = [pool.submit(work, q) for q in todo]
        try:
            for r in runs:
                r.result()
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def wanted(m, grid: list[dict], folder: str) -> dict[str, list[np.ndarray]]:
    """{name: what `turns.exposures` would give}"""
    out = {}
    for q in grid:
        with np.load(file_of(folder, q)) as z:
            if not np.array_equal(z["day"], m.day):
                raise SystemExit(f"{name_of(q)} covers other days")
            x = z["x"].astype(float)
        out[name_of(q)] = [x[np.isfinite(m.r[:, i]), i] for i in range(len(m.name))]
    return out


def earned(m, x: dict[str, list[np.ndarray]], times: float = 1.0) -> np.ndarray:
    """[W x K] weekly returns of all kinds together, trend12 where there is no answer, at `times` the usual costs."""
    base = turns.exposures(m, turns.Method(turns.trend12))
    with patch.dict(turns.COST, {k: v * times for k, v in turns.COST.items()}):
        return np.column_stack([turns.together(m, turns.weekly(m, [np.where(np.isfinite(a), a, b) for a, b in zip(v, base)]))[0]
                                for v in x.values()])


def periods(m, x) -> dict[str, float]:
    """The Sharpe ratio by decade, and by year since 2015."""
    week = (np.arange(len(x)) + m.day[0] // turns.WEEK_MS) * turns.WEEK_MS
    year = week.astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    out = {f"{d}s": turns.sharpe(x[year // 10 * 10 == d]) for d in np.unique(year // 10 * 10)}
    return out | {str(y): turns.sharpe(x[year == y]) for y in np.unique(year[year >= 2015])}


def report(m, root: str, run: str, controls: str):
    x, chance = wanted(m, GRID, run), wanted(m, CONTROLS, controls)
    trials = [{"family": "world", "params": q} for q in GRID]
    net = earned(m, x)
    doc = {"scopes": [], "controls": []}
    pairs = scope.rivals(trials, "scope", "all")
    got = scope.against(net, pairs, year=turns.WEEKS)
    fair = dict(zip(got, scope.holm([v["p"] for v in got.values()])))
    scope.show("against one model for all markets", got, lambda n: f"  after Holm {fair[n]:.2f}")
    for by in ("model", "days", "inputs"):
        scope.show(f"by {by}", scope.against(net, scope.rivals(trials, "scope", "all", (by,)), year=turns.WEEKS))
    scope.show("other inputs against the own closes alone",
               scope.against(net, scope.rivals(trials, "inputs", "own"), year=turns.WEEKS))
    doc["scopes"] = [{"scope": n[0], **v, "p_holm": fair[n]} for n, v in got.items()]

    real = {name_of(q): turns.sharpe(net[:, i]) for i, q in enumerate(GRID)}
    cnet = earned(m, chance)
    for s in SCOPES[1:]:
        gain = {}
        for i, q in enumerate(CONTROLS):
            if q["scope"] == s:
                rest = {k: v for k, v in q.items() if k != "seed"}
                one = real[name_of({**rest, "scope": "all"})]
                gain.setdefault(q["seed"], []).append((turns.sharpe(cnet[:, i]) - one, real[name_of(rest)] - one))
        luck, mine = (np.array([np.mean([v[k] for v in g]) for g in gain.values()]) for k in (0, 1))
        doc["controls"].append({"scope": s, "real": float(mine[0]), "chance": float(luck.mean()), "low": float(luck.min()),
                                "high": float(luck.max())})
        print(f"{s:<12} real {mine[0]:+.3f}, on groups that mean nothing {luck.mean():+.3f} ({luck.min():+.3f} to {luck.max():+.3f})")

    old = turning.methods()
    for k, method in old.items():
        with open(kept(root, k, method, m), "rb") as f:
            x[k] = pickle.load(f)
    methods = {**{name_of(q): turns.Method(None, "TG-81") for q in GRID}, **old}
    rows, book = turns.run(m, methods, phases_of, x)
    turns.show(sorted(rows[:2], key=lambda r: r["method"] != "trend12") + sorted(rows[2:], key=lambda r: -r["sharpe"])[:25] + rows[-1:])
    print(f"passed: {[r['method'] for r in rows if r.get('passed')] or 'none'}; "
          f"candidates: {[r['method'] for r in rows if r.get('candidate')] or 'none'}")
    twice = earned(m, {k: x[k] for k in methods if not methods[k].sizes}, 2.0)
    dear = dict(zip((k for k in methods if not methods[k].sizes), twice.T))
    for r in sorted((r for r in rows[2:] if r["source"] == "TG-81"), key=lambda r: -r["sharpe"])[:3] + rows[:1]:
        k = r["method"]
        i = [q["method"] for q in rows].index(k)
        v = turns.sharpe(dear[k]) if k in dear else turns.sharpe(earned(m, {k: turns.exposures(m, turns.Method(turns.trend12))}, 2.0)[:, 0])
        r["double_costs"], r["periods"] = v, periods(m, book[:, i])
        print(f"{k}: Sharpe {r['sharpe']:.2f}, at double costs {v:.2f}\n    " + " ".join(f"{a}: {b:.2f}" for a, b in r["periods"].items()))
    doc["bench"] = rows
    clean = lambda v: None if isinstance(v, float) and not math.isfinite(v) else v  # noqa: E731
    with open(os.path.join(run, "report.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, default=lambda v: clean(v.item()) if hasattr(v, "item") else str(v))
    np.savez_compressed(os.path.join(run, "returns.npz"), net=book, names=np.array([r["method"] for r in rows]))


def main():
    p = argparse.ArgumentParser(prog="python -m pradolab.xs.learned.combos.world")
    p.add_argument("action", choices=("train", "report"))
    p.add_argument("folders", nargs="*", help="report: RUN CONTROLS")
    p.add_argument("--root", required=True)
    p.add_argument("--coins", required=True, help="the daily coin panel (.npz) that `pradolab.xs` built")
    p.add_argument("--out")
    p.add_argument("--controls", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--device", help="cuda trains the big models on the graphics card")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    m = load_world(a.root, a.coins)
    if a.device:
        core.XGB["device"] = a.device
    if a.action == "train":
        train(m, CONTROLS if a.controls else GRID, a.out, a.workers)
    else:
        report(m, a.root, *a.folders)


if __name__ == "__main__":
    main()
