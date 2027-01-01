r"""Does it help to put the trading cost into the optimisation, instead of subtracting it afterwards? (TG-96)

    python -m research.cost_aware --root E:\tgdata --coins E:\tgdata\xs\panel-2020-01-01-2026-12-15-top50-map1.npz --out E:\tgdata\xs\runs\costaware-tg96

Hautsch & Voigt, "Large-scale portfolio allocation under transaction costs and model uncertainty" (J. of Econometrics 2019, read as arXiv 1709.06296v2):
a quadratic charge on the trade is the same problem with a shrunken covariance and the mean moved toward what is held (their eq. 3-5); a proportional
one leaves a zone in which nothing is traded. They charge 50 bps and trade daily, each trade weighed against one day's risk. Ours is the bench of
TG-77, TG-82 and TG-91 (pradolab/xs/portfolio.py) as it is: panel, costs, yardstick and pass rule, monthly trades at the next close.

Fixed before the first run, 4 trials on top of the 22 rules of that bench, so p counts 26:
- `markowitz quadratic`, `markowitz proportional`: max DAYS * (mean'w - a/2 w'cov w) - charge(w - held), w >= 0, at most `MOST` times the capital.
  `a` is the aversion at which the bench's own weights, already scaled to 10% volatility, are the answer without a charge: nothing else changes.
- `minvar quadratic`, `minvar proportional`: min DAYS * a/2 w'cov w + charge(w - held), w >= 0, as much exposure in total as the bench's `minvar`;
  a = 4 as in the paper.
- proportional: what the bench charges, bp a side by kind of market (`turns.COST`), once per trade. DAYS = 21, the days until the next decision.
- quadratic: b/2 |w - held|^2 with one b for all markets, the one that would have charged as much as was really paid for all trades the rule
  without a charge has made so far (the very first purchase left out; it goes uncharged).
`markowitz none` and `minvar none` are no trials: the bench's own rules through our solver, to see that only the charge makes a difference.
Orders are fixed in units at the decision and filled at the next close, so what is not traded stays as it is.
Passed as on card TG-77, in a book of stocks, bonds and currencies since 1962. The years with coins are printed and decide nothing.
"""
import argparse
import json
import os
from unittest import mock

import numpy as np

from pradolab.backtest.compare import sharpe_diff
from pradolab.record.backfill import background
from pradolab.xs import portfolio as pf

DAYS, AVERSION = 21, 4.0
TRIALS = tuple(f"{rule} {charge}" for rule in ("markowitz", "minvar") for charge in ("quadratic", "proportional"))
SAME = ("markowitz none", "minvar none")
BENCH = pf.bench


def solve(q, b, cost, held, total: float, full: bool, tol: float = 1e-9, most: int = 20_000) -> np.ndarray:
    """argmin w'q w / 2 - b'w + cost'|w - held| over w >= 0 whose sum is `total` (full) or at most that. Accelerated gradient steps in
    units of each market's own risk, with a restart whenever the speed points uphill."""
    d = 1 / np.sqrt(np.diag(q))
    q, b, p = q * np.outer(d, d), b * d, held / d
    step = 1 / np.linalg.eigvalsh(q)[-1]
    zone = step * cost * d

    def nearest(y):
        def at(price):  # [... x N] the answer at a price for exposure
            u = y - p - np.multiply.outer(price, d)
            return np.maximum(p + np.sign(u) * np.maximum(np.abs(u) - zone, 0), 0)
        free = at(0.0)
        if not full and free @ d <= total:
            return free
        kinks = np.sort(np.concatenate([y - p - zone, y - p + zone, y - zone, y + zone]) / np.tile(d, 4))[::-1]
        sums = at(kinks) @ d  # rising, and a straight line between two kinks
        return at(np.interp(total, sums, kinks) if total <= sums[-1] else kinks[-1] - (total - sums[-1]) / (d @ d))
    x = nearest(np.maximum(p, 0))
    y, k = x, 1.0
    for _ in range(most):
        new = nearest(y - step * (q @ y - b))
        if np.abs(new - y).max() <= tol * max(np.abs(new).max(), 1e-12):
            break
        if (y - new) @ (new - x) > 0:
            k = 1.0
        k_new = (1 + (1 + 4 * k * k) ** 0.5) / 2
        y, x, k = new + (k - 1) / k_new * (new - x), new, k_new
    return new * d


def drift(w, r) -> np.ndarray:
    """What the weights `w` have become after the returns `r` [days x M]."""
    grown = np.prod(1 + r, axis=0)
    return w * grown / (1 + w @ (grown - 1))


def follow(m, g, side, rows, base, name: str, look: int) -> np.ndarray:
    """[months x M] the weights after each trade of the rule `name`; `base`: those of the same rule without a charge."""
    rule, charge = name.split()
    x, cost = np.nan_to_num(g.x), np.array([pf.COST[k] for k in m.kind]) / 1e4
    out, paid, moved = np.zeros(base.shape), 0.0, 0.0
    for k, t in enumerate(rows):
        since = x[rows[k - 1] + 2:t + 1] if k else x[:0]
        held = drift(out[k - 1], since) if k else np.zeros(len(cost))
        if k:
            trade = base[k] - drift(base[k - 1], since)
            paid, moved = paid + np.abs(trade) @ cost, moved + trade @ trade
        want, on = np.zeros(len(cost)), np.flatnonzero(side[t])
        s, size = side[t, on], base[k, on] * side[t, on]
        if size.any():
            w = pf.Window(x[t - look + 1:t + 1, on] * s, m.kind[on])
            mean, cov, a = w.r.mean(axis=0), w.cov(), AVERSION
            if rule == "markowitz":
                a = mean @ size / (size @ cov @ size)
            else:
                mean, cov = 0 * mean, w.cov(pf._toward_mean(w.corr))
            q, b, c, p = DAYS * a * cov, DAYS * mean, cost[on], held[on] * s
            if charge != "proportional":
                each = 2 * paid / moved if moved and charge == "quadratic" else 0.0
                q, b, c = q + each * np.eye(len(on)), b + each * p, 0 * c
            want[on] = s * (solve(q, b, c, p, pf.MOST, False) if rule == "markowitz" else solve(q, b, c, p, size.sum(), True))
        out[k] = want * (1 + x[t + 1]) / (1 + held @ x[t + 1])  # until the fill the old portfolio is held
    return out


def bench(m, g, book, kinds, start, look: int = pf.LOOK, names=None, keep: dict = None) -> dict:
    """The bench's own runs and ours beside them."""
    runs, side = BENCH(m, g, book, kinds, start, look, names), pf.sides(m, g, book, kinds, look)
    for name in (*TRIALS, *SAME):
        base = runs[name.split()[0]]
        w = follow(m, g, side, base["rows"], base["weights"], name, look)
        runs[name] = {**pf.trade(m, g, base["rows"], w), "weights": w, "rows": base["rows"]}
    if keep is not None and look == pf.LOOK:
        keep.update(runs)
    return runs


def judge(m, g, book, kinds, start) -> tuple[list[dict], dict]:
    """(the bench's table with our trials in it, {rule: run}); yardstick, p and pass rule are the bench's own code."""
    runs = {}
    with mock.patch.multiple(pf, bench=lambda *a: bench(*a, keep=runs), TRIALS=(*pf.TRIALS, *TRIALS)):
        return pf.judge(m, g, book, kinds, start), runs


def alone(g, rows, w) -> float:
    """The share of the positions held at a trade that were left as they were."""
    x = np.nan_to_num(g.x)
    held = np.array([drift(w[k - 1], x[rows[k - 1] + 2:rows[k] + 2]) for k in range(1, len(rows))])
    return float((np.abs(w[1:] - held) < 1e-9)[np.abs(held) > 1e-9].mean())


def weeks(x) -> np.ndarray:
    return x[len(x) % 5:].reshape(-1, 5).sum(axis=1)


def report(m, g, table, runs) -> list[dict]:
    """Our trials, the same rules without a charge and the yardstick: what came from cheaper trading and what from other weights."""
    first = next(iter(runs.values()))["rows"][0] + 2
    decade = (g.day[first:] - 1).astype("M8[ms]").astype("M8[Y]").astype(int) // 10 * 10 + 1970
    row = {v["rule"]: v for v in table}
    plain = next(v["rule"] for v in table if v["best_plain"])
    cut = lambda n, **k: pf.net(runs[n], **k)[first:]  # noqa: E731
    out = []
    for n in (plain, "markowitz", "minvar", *SAME, *TRIALS):
        x, w = cut(n), runs[n]["weights"]
        line = {**row[n], "before": pf.sharpe(cut(n, times=0)), "twice": pf.sharpe(cut(n, times=2)), "volatility": float(x.std() * pf.YEAR ** 0.5),
                "cost": float(runs[n]["paid"][first:].mean() * pf.YEAR), "decades": {int(d): pf.sharpe(x[decade == d]) for d in np.unique(decade)}}
        base = n.split()[0] if n in (*TRIALS, *SAME) else n
        for other in dict.fromkeys([plain, base]):
            if other != n:
                line[f"against {other}"] = [line["sharpe"] - row[other]["sharpe"], sharpe_diff(weeks(x), weeks(cut(other)))[1]]
        if base != n:
            far = np.abs(w - runs[base]["weights"]).sum(axis=1) / np.maximum(np.abs(runs[base]["weights"]).sum(axis=1), 1e-9)
            line["far"] = float(far.mean())  # from the weights without a charge, as a share of them
            line["alone"] = alone(g, runs[n]["rows"], w)
        out.append(line)
    return out


def main():
    a = argparse.ArgumentParser(prog="python -m research.cost_aware")
    for name in ("--root", "--coins", "--out"):
        a.add_argument(name, required=True)
    o = a.parse_args()
    background()
    os.makedirs(o.out, exist_ok=True)
    m = pf._world(o.root, o.coins)
    g = pf.grid(m)
    day = (g.day - 1).astype("M8[ms]").astype("M8[D]")
    start = int(np.flatnonzero(np.isfinite(g.x[:, m.kind == "bonds"]).any(axis=1))[0]) + pf.LOOK
    late = int(np.flatnonzero(day >= np.datetime64("2021-01-31"))[0])
    found, series = {}, {"day": g.day}
    for label, kinds, s in (("decides", ("stocks", "bonds", "currencies"), start), ("since 2021, all", tuple(pf.COST), late)):
        for book in ("hold", "trend"):
            table, runs = judge(m, g, book, kinds, s)
            lines = report(m, g, table, runs)
            found[f"{book}, {label}"] = {"table": table, "ours": lines}
            series.update({f"{book}|{label}|{n}|{k}": run[k] for n, run in runs.items() for k in ("gross", "paid", "weights")[:3 if n in TRIALS else 2]})
            print(f"\n{book}, {label}: {day[s]} to {day[-1]}\n{'':24}{'Sharpe':>7}{'before':>7}{'twice':>7}{'dear':>7}{'fall':>6}{'gross':>6}{'turn':>6}{'cost':>7}{'p':>6}")
            for v in lines:
                print(f"{v['rule']:24}{v['sharpe']:>7.3f}{v['before']:>7.3f}{v['twice']:>7.3f}{v['dear']:>7.3f}{v['drawdown']:>6.0%}{v['exposure']:>6.1f}{v['turnover']:>6.1f}{v['cost']:>7.2%}"
                      + (f"{v['p']:>6.2f}{' PASSED' if v['passed'] else ''}" if "p" in v else "") + "".join(f"  {k} {d:+.3f} (p {p:.2f})" for k, (d, p) in
                                                                                                      ((k, u) for k, u in v.items() if k.startswith("against"))))
            print("by decade " + "; ".join(f"{v['rule']}: " + " ".join(f"{x:.2f}" for x in v["decades"].values()) for v in lines), flush=True)
            with open(os.path.join(o.out, "result.json"), "w", encoding="utf-8") as f:
                json.dump(found, f, indent=1)
    np.savez_compressed(os.path.join(o.out, "series.npz"), **series)


if __name__ == "__main__":
    main()
