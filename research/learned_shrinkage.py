r"""How far to shrink the correlations: a fixed share, a formula, or what the state of the market says? (TG-96)

    python -m research.learned_shrinkage --root E:\tgdata --out E:\tgdata\xs\runs\learnedshrink-tg96

De Nard & Kostovic, "Learning the Shrinkage Intensity: A Data-Driven Approach for Risk-Optimized Portfolios" (J. of Financial Econometrics 2026; as a working
paper "AI Shrinkage"). For every past day one can work out how calm the minimum-variance portfolio would have been with each of a grid of intensities; a model
learns from that which one suits the state of the market. Only the abstract could be opened (see the notes), so the learner below is OURS, built on that idea.

- Action: the share `s` of the way from the sample correlations to their mean, one of `pf.SHARES`. Our fixed rule `half` is s = 0.5.
- Loss of an action: log of the mean squared daily return of the minimum-variance portfolio over the 21 days after its trade, less the mean over the actions.
- State, known at the decision: mean and spread of the correlations, how far they moved between the two halves of the window, last month's volatility against
  the window's, the intensity of Ledoit & Wolf's formula for this very target (2004, "Honey, I shrunk the sample covariance matrix"), instruments per day.
- Learners: `line`, a ridge regression of the loss on s, s^2 and both times the state; `trees`, XGBoost on s and the state. Settings as in xs/blends.py (TG-83).
  Refitted every 12 decisions on all whose 21 days were over, 60 at least; the action with the lowest forecast is taken.

Fixed before the first run.
1. Calm (the first measure). The cases of TG-112 (research/covariances.py): 25 markets since 1973, 100 coins since 2021 with 252, 120 and 60 days; from the first learned
   decision on. 4 trials: `line` and `trees`, long only and long-short. A trial passes if it is calmer than `half`, `linear` (Ledoit & Wolf 2004, to the identity)
   and `qis` each in at least three of the four cases, after a false discovery rate of 10% over all 48 comparisons, and its Sharpe ratio after costs is nowhere significantly
   (p < 5%) below that of `half`.
2. Money (the second). The bench of TG-77 (stocks, bonds, currencies since 1962, both books), `minvar` with the learned share, s = 0.5 until the first fit: its yardsticks, costs and
   pass rule, and p counts its 22 rules, the 4 of research/cost_aware.py and our 2: 28.
Controls, no trials: `past`, the share that was best on average so far (learning without a state); `honey`, the formula for this target; `oracle`, the share that
turned out best (what there is to gain at most); every fixed share.
"""
import argparse
import json
import logging
import os
from unittest import mock

import numpy as np

from pradolab.backtest.compare import discoveries, paired, sharpe_diff
from pradolab.backtest.hrp import min_variance_long
from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import blends
from pradolab.xs import portfolio as pf
from research import cost_aware
from research import covariances as cv

log = logging.getLogger("pradolab.shrink")

AFTER, FIRST, EVERY = 21, 60, 12
LEARNERS, FIXED, KINDS = ("line", "trees"), ("half", "linear", "qis"), ("long", "long-short")
HALF = pf.SHARES.index(0.5)
OTHERS = cost_aware.bench


def honey(z) -> float:
    """Ledoit & Wolf's intensity toward the mean correlation, for returns `z` [days x N] of mean 0 and variance 1."""
    t, n = z.shape
    c = z.T @ z / t
    off = ~np.eye(n, dtype=bool)
    mean = c[off].mean()
    pi = (z ** 2).T @ z ** 2 / t - c ** 2  # how unsure each entry is
    theta = (z ** 3).T @ z / t - c  # how it errs together with the variance of its row
    rho = np.diag(pi).sum() + mean * theta[off].sum()
    gamma = ((c - mean)[off] ** 2).sum()
    return float(np.clip((pi.sum() - rho) / gamma / t, 0, 1)) if gamma > 0 else 1.0


def units(x) -> np.ndarray:
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1)


def state(x) -> np.ndarray:
    """[6] what the window `x` [days x N] says about itself."""
    t, n = x.shape
    z, off = units(x), ~np.eye(n, dtype=bool)
    if n < 2:
        return np.zeros(6)
    c, one, two = (cv.corr(units(v))[off] for v in (x, x[:t // 2], x[t // 2:]))
    size = lambda v: np.sqrt((v ** 2).mean(axis=0)) + 1e-9  # noqa: E731
    return np.array([c.mean(), c.std(), np.sqrt(((one - two) ** 2).mean()), np.log(size(x[-21:]) / size(x)).mean(), honey(z), n / t])


def table(states, line: bool) -> np.ndarray:
    """[K x S x F] the inputs of every action in every state."""
    s = np.broadcast_to(np.array(pf.SHARES)[None, :, None], (len(states), len(pf.SHARES), 1))
    z = np.broadcast_to(states[:, None], (len(states), len(pf.SHARES), states.shape[1]))
    return np.concatenate([s, s ** 2, s * z, s ** 2 * z] if line else [s, z], axis=-1)


def trees(x, y, new) -> np.ndarray:
    import xgboost as xgb
    return np.mean([xgb.XGBRegressor(**{**blends.TREES, "n_jobs": 1}, random_state=s).fit(x, y).predict(new) for s in range(blends.SEEDS)], axis=0)


def choose(states, loss, rows, how: str) -> np.ndarray:
    """[K] the action taken at each decision (-1: nothing learned yet). `loss` [K x S]; that of the decision at row t is known from t + 1 + AFTER on."""
    loss = loss - loss.mean(axis=1, keepdims=True)
    out, fit = np.full(len(rows), -1), {"line": blends.ridge, "trees": trees}.get(how)
    known = np.searchsorted(rows, rows - 1 - AFTER, "right")
    if how == "oracle":
        return loss.argmin(axis=1)
    begin = int(np.argmax(known >= FIRST)) if (known >= FIRST).any() else len(rows)
    if how == "past":
        for k in range(begin, len(rows)):
            out[k] = loss[:known[k]].mean(axis=0).argmin()
        return out
    x = table(states, how == "line")
    for k in range(begin, len(rows), EVERY):
        s, new = slice(0, known[k]), x[k:k + EVERY]
        f = fit(x[s].reshape(-1, x.shape[2]), loss[s].ravel(), new.reshape(-1, x.shape[2]))
        out[k:k + EVERY] = f.reshape(len(new), -1).argmin(axis=1)
    return out


def losses(after, w) -> np.ndarray:
    """[S] log mean squared return over the days `after` [AFTER x N] of the portfolios `w` [S x N]."""
    return np.log(((np.nan_to_num(after) @ w.T) ** 2).mean(axis=0) + 1e-16)


# ---- 1. how calm


def calm(root, case: str) -> tuple[dict, dict]:
    r, funding, cost, year, day, rows, play = cv.data(root, case)
    look = cv.CASES[case]
    rows = rows[rows < len(r) - 1]
    states, loss, books = [], {k: [] for k in KINDS}, {k: {} for k in KINDS}
    for t in rows:
        on = play(t)
        x = r[t - look + 1:t + 1, on]
        z, sd = units(x), x.std(axis=0)
        scale, c = np.outer(sd, sd), cv.corr(z)
        states.append(state(x))
        for kind, solve in zip(KINDS, (min_variance_long, cv.long_short)):
            w = np.array([solve(pf._toward_mean(c, s) * scale) for s in pf.SHARES])
            rest = {"linear": cv.ESTIMATES["linear"](z), "qis": cv.ESTIMATES["qis"](z), "honey": pf._toward_mean(c, honey(z))}
            books[kind][t] = on, w, {n: solve(v * scale) for n, v in rest.items()}
            loss[kind].append(losses(r[t + 2:t + 2 + AFTER, on], w))
    log.info("%s: %d decisions, portfolios done", case, len(rows))
    states, found, series = np.array(states), {}, {}
    for kind in KINDS:
        taken = {how: choose(states, np.array(loss[kind]), rows, how) for how in (*LEARNERS, "past", "oracle")}
        begin = int(np.argmax(taken["past"] >= 0))
        plans = {}
        for k, t in enumerate(rows[begin:], begin):
            on, w, rest = books[kind][t]
            for n, v in {**{how: w[a[k]] for how, a in taken.items()}, **rest, "half": w[HALF], **{f"s = {s}": w[i] for i, s in enumerate(pf.SHARES)}}.items():
                plans.setdefault(n, {})[t] = np.zeros(r.shape[1])
                plans[n][t][on] = v
        for n, plan in plans.items():
            x = cv.follow(r, funding, plan, cost)
            series[f"{kind}|{n}"] = np.stack([x["before"], x["net"]])
            found[f"{kind}|{n}"] = {"volatility": float(x["before"].std() * year ** 0.5), "sharpe": float(x["net"].mean() / x["net"].std() * year ** 0.5), "turnover": x["traded"] * year}
        for how, a in taken.items():
            found[f"{kind}|{how}"]["share"] = float(np.array(pf.SHARES)[a[begin:]].mean())
            found[f"{kind}|{how}"]["spread"] = float(np.array(pf.SHARES)[a[begin:]].std())
    found["from"], found["decisions"] = str(day[rows[begin] + 2].astype("M8[ms]").astype("M8[D]")), len(rows) - begin
    found["formula"] = float(states[begin:, 4].mean())
    log.info("%s: done", case)
    return found, series


def verdict(found: dict, series: dict) -> tuple[list[dict], dict]:
    risk = lambda x: (x[0] - x[0].mean()) ** 2  # noqa: E731
    tests = []
    for case, s in series.items():
        for kind in KINDS:
            for how in LEARNERS:
                a = s[f"{kind}|{how}"]
                for other in (*FIXED, "past", "honey"):
                    b = s[f"{kind}|{other}"]
                    tests.append({"case": case, "kind": kind, "rule": how, "against": other, "volatility": float(a[0].std() / b[0].std() - 1), "p": paired(risk(a), risk(b))[2],
                                  "sharpe": found[case][f"{kind}|{how}"]["sharpe"] - found[case][f"{kind}|{other}"]["sharpe"], "p_sharpe": sharpe_diff(a[1], b[1])[1]})
    counted = [t for t in tests if t["against"] in FIXED]
    for t, yes in zip(counted, discoveries(np.array([t["p"] for t in counted]))):
        t["calmer"] = bool(yes and t["volatility"] < 0)
    passed = {}
    for kind in KINDS:
        for how in LEARNERS:
            mine = [t for t in counted if t["kind"] == kind and t["rule"] == how]
            enough = all(sum(t["calmer"] for t in mine if t["against"] == o) >= 3 for o in FIXED)
            passed[f"{kind}|{how}"] = enough and not any(t["against"] == "half" and t["sharpe"] < 0 and t["p_sharpe"] < 0.05 for t in mine)
    return tests, passed


# ---- 2. what it earns


def bench(m, g, book, kinds, start, look: int = pf.LOOK, names=None, keep: dict = None) -> dict:
    """The bench's runs, those of cost_aware.py, and `minvar` with the learned share and its controls."""
    runs = OTHERS(m, g, book, kinds, start, look, names)
    side, rows, x = pf.sides(m, g, book, kinds, look), runs["minvar"]["rows"], np.nan_to_num(g.x)
    states, loss, books = [], [], []
    for t in rows:
        on = np.flatnonzero(side[t])
        s = side[t, on]
        w = pf.Window(x[t - look + 1:t + 1, on] * s, m.kind[on])
        v = np.array([min_variance_long(w.cov(pf._toward_mean(w.corr, a))) for a in pf.SHARES]) * s
        states.append(state(w.r)), loss.append(losses(x[t + 2:t + 2 + AFTER, on], v)), books.append((on, v))
    for how in (*LEARNERS, "past", "oracle"):
        taken, out = choose(np.array(states), np.array(loss), rows, how), np.zeros((len(rows), x.shape[1]))
        for k, (t, (on, v)) in enumerate(zip(rows, books)):
            out[k, on] = pf.scaled(x[t - pf.FAST + 1:t + 1, on], v[taken[k] if taken[k] >= 0 else HALF])
        runs[f"minvar {how}"] = {**pf.trade(m, g, rows, out), "weights": out, "rows": rows, "share": np.array(pf.SHARES)[np.where(taken < 0, HALF, taken)]}
    log.info("%s, %d days: done", book, look)
    if keep is not None and look == pf.LOOK:
        keep.update(runs)
    return runs


def money(root, book: str) -> tuple[list[dict], dict]:
    m = pf._world(root, None)
    g = pf.grid(m)
    start = int(np.flatnonzero(np.isfinite(g.x[:, m.kind == "bonds"]).any(axis=1))[0]) + pf.LOOK
    runs, ours = {}, tuple(f"minvar {how}" for how in LEARNERS)
    with mock.patch.multiple(pf, bench=lambda *a: bench(*a, keep=runs), TRIALS=(*pf.TRIALS, *cost_aware.TRIALS, *ours)):
        rows = pf.judge(m, g, book, ("stocks", "bonds", "currencies"), start)
    first = runs["minvar"]["rows"][0] + 2
    net = lambda n: pf.net(runs[n])[first:]  # noqa: E731
    for v in rows:
        v["volatility"] = float(net(v["rule"]).std() * pf.YEAR ** 0.5)
        if "share" in runs[v["rule"]]:
            v["share"] = float(runs[v["rule"]]["share"].mean())
        if v["rule"].startswith("minvar ") and v["rule"] not in cost_aware.TRIALS + cost_aware.SAME:
            v["against minvar"] = [v["sharpe"] - pf.sharpe(net("minvar")), sharpe_diff(cost_aware.weeks(net(v["rule"])), cost_aware.weeks(net("minvar")))[1]]
    return rows, {f"{book}|{n}": net(n) for n in (*ours, "minvar", "minvar past", "minvar oracle")}


# ---- shown


def show_calm(found, tests, passed):
    for case, v in found.items():
        print(f"\n{case} days from {v['from']}, {v['decisions']} decisions; the formula says {v['formula']:.2f} on average\n{'':10}" + "".join(f"{k + ': volatility':>24}{'Sharpe':>8}{'turn':>6}{'share':>7}" for k in KINDS))
        for n in dict.fromkeys(k.split("|")[1] for k in v if "|" in k):
            print(f"{n:10}" + "".join(f"{v[f'{k}|{n}']['volatility']:>24.2%}{v[f'{k}|{n}']['sharpe']:>8.2f}{v[f'{k}|{n}']['turnover']:>6.1f}" + (f"{v[f'{k}|{n}']['share']:>7.2f}" if "share" in v[f"{k}|{n}"] else " " * 7) for k in KINDS))
    print()
    for t in tests:
        print(f"{t['case']:12}{t['kind']:>11} {t['rule']:6} against {t['against']:7}{t['volatility']:>+8.2%}  p {t['p']:.4f} {'calmer' if t.get('calmer') else '':7} Sharpe {t['sharpe']:+.2f} (p {t['p_sharpe']:.2f})")
    print("passed:", passed)


def show_money(book, rows):
    print(f"\n{book}: {'rule':22}{'Sharpe':>7}{'dear':>7}{'fall':>6}{'vol':>6}{'turn':>6}")
    for v in sorted(rows, key=lambda v: -v["sharpe"]):
        if v["rule"].startswith("minvar") or v["best_plain"] or v["rule"] in ("markowitz", "qis", "ivol"):
            print(f"      {v['rule'] + ' *' * v['best_plain']:22}{v['sharpe']:>7.2f}{v['dear']:>7.2f}{v['drawdown']:>6.0%}{v['volatility']:>6.1%}{v['turnover']:>6.1f}" + (f"  share {v['share']:.2f}" if "share" in v else "")
                  + (f"  quarters {' '.join(f'{q:+.2f}' for q in v['ahead'])}, p {v['p']:.2f}{'  PASSED' * v['passed']}" if "p" in v else "")
                  + (f"  against minvar {v['against minvar'][0]:+.3f} (p {v['against minvar'][1]:.2f})" if "against minvar" in v else ""))


def main():
    a = argparse.ArgumentParser(prog="python -m research.learned_shrinkage")
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--part", choices=("calm", "money"), required=True)
    o = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    background()
    os.makedirs(o.out, exist_ok=True)
    if o.part == "calm":
        found, series = {}, {}
        for case in cv.CASES:
            found[case], series[case] = calm(o.root, case)
        tests, passed = verdict(found, series)
        result, flat = {"cases": found, "tests": tests, "passed": passed}, {f"{c}|{n}": x for c, s in series.items() for n, x in s.items()}
        show_calm(found, tests, passed)
    else:
        result, flat = {}, {}
        for book in ("hold", "trend"):
            result[book], more = money(o.root, book)
            flat |= more
            show_money(book, result[book])
    atomic_write(os.path.join(o.out, f"{o.part}.json"), lambda f: f.write(json.dumps(result, indent=1).encode()))
    atomic_write(os.path.join(o.out, f"{o.part}.npz"), lambda f: np.savez_compressed(f, **flat))


if __name__ == "__main__":
    main()
