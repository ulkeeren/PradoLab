"""The bar studies read side by side (TG-85, TG-90): each model against its twin on other bars, and what costs and luck leave of the best.

    python -m research.bars E:\\tgdata\\xs\\runs\\bars-tg85 bars=time
    python -m research.bars E:\\tgdata\\xs\\runs\\bars-tg90-kinds bars=dollar
    python -m research.bars E:\\tgdata\\xs\\runs\\bars-tg90-sizes per_day=25 horizon=25

A trial's twin has the named parameters and otherwise the same ones. Both are read over the same days, from the first bet of either.
"""
import json
import os
import sys

import numpy as np

from pradolab.backtest import compare
from pradolab.xs import lab
from pradolab.xs.sampled import PER_SIDE


def twins(trials: list[dict], base: dict) -> list[tuple[int, int]]:
    """[(trial, the same trial with the parameters `base`)], without the base trials themselves."""
    name = lambda x, more={}: (x["family"], json.dumps({**x["params"], **more}, sort_keys=True))  # noqa: E731, B006
    at = {name(x): i for i, x in enumerate(trials)}
    pairs = [(i, at.get(name(x, base))) for i, x in enumerate(trials)]
    return [(i, j) for i, j in pairs if j is not None and i != j]


def at_cost(net, before, bps: float):
    """Daily returns if a side had cost `bps` instead of PER_SIDE; funding stays."""
    return before - (before - net) * bps / 1e4 / PER_SIDE


def sharpe(r) -> float:
    return float(r.mean() / r.std() * lab.YEAR ** 0.5) if r.std() > 0 else float("nan")


def text(x: dict) -> str:
    return " ".join([x["family"], *(f"{k}={v}" for k, v in x["params"].items())])


def side_by_side(trials, series, base):
    for book in ("coins", "other markets"):
        rows = []
        for i, j in twins(trials, base):
            if (i, book) not in series or (j, book) not in series:
                continue
            (a, a0), (b, b0) = series[i, book], series[j, book]
            on = np.flatnonzero((a0 != 0) | (b0 != 0))
            if len(on) < 100:
                continue
            a, a0, b, b0 = (x[on[0]:] for x in (a, a0, b, b0))
            rows.append((sharpe(a) - sharpe(b), compare.sharpe_diff(a, b)[1], sharpe(a0) - sharpe(b0)))
            auc = [(trials[k]["skill"] or {}).get("auc", float("nan")) for k in (i, j)]
            print(f"{text(trials[i])[:70]:70s} {sharpe(a):6.2f} | twin {sharpe(b):6.2f} | p {rows[-1][1]:.3f} | mean t {compare.paired(a, b)[1]:+.1f}"
                  f" | before costs {sharpe(a0):6.2f} {sharpe(b0):6.2f} | auc {auc[0]:.4f} {auc[1]:.4f} | {len(a)} days")
        if rows:
            d, p, d0 = map(np.array, zip(*rows))
            print(f"== {book}: better than the twin in {(d > 0).sum()} of {len(d)}, mean Sharpe difference {d.mean():+.2f}, before costs "
                  f"{d0.mean():+.2f}; p < 5%: {(p < 0.05).sum()}, after false discovery rate 10%: {compare.discoveries(p).sum()}\n")


def best(trials, series, day, book: str = "coins", n: int = 8):
    cols = [i for i in range(len(trials)) if (i, book) in series and (series[i, book][0] != 0).sum() > 100]
    net, before = (np.stack([series[i, book][k] for i in cols], 1) for k in (0, 1))
    out = lab.checks([dict(family=trials[i]["family"], params=trials[i]["params"]) for i in cols], net, before, day)
    print(f"== {book}, {len(cols)} trials: PBO {out['pbo']:.2f}, SPA p {out['reality']['spa_p']:.4f}, the best by past days (CPCV) earns a Sharpe of "
          f"{out['cpcv']['all']['median_sharpe']:.2f}")
    for c in sorted(range(len(cols)), key=lambda c: -sharpe(net[:, c]))[:n]:
        a, a0, x = net[:, c], before[:, c], trials[cols[c]]["books"][book]
        top, fees = np.sort(a)[::-1], (a0 - a).mean()
        print(f"{text(trials[cols[c]])[:70]:70s} {sharpe(a):5.2f} | DSR {out['trials'][c]['dsr']:.2f} | at 10, 15, 20 bps "
              + " ".join(f"{sharpe(at_cost(a, a0, b)):5.2f}" for b in (10, 15, 20))
              + f" | gone at {a0.mean() / fees * PER_SIDE * 1e4 if fees > 0 else float('nan'):.0f} bps | invested {x['gross']:.2f} | best day "
              f"{top[0] / a.sum():.0%}, best ten {top[:10].sum() / a.sum():.0%} of the profit, {np.datetime64(int(day[a.argmax()]), 'ms').astype('datetime64[D]')}")


def shapes(shape):
    if not isinstance(shape, dict):  # barkinds writes one list a trial
        return
    first, *rest = shape
    for other in rest:
        a, b = ({x["symbol"]: x for x in shape[k] if x["n"] >= 5000} for k in (first, other))
        both = sorted(a.keys() & b.keys())
        for k, x in ((first, a), (other, b)):
            print(f"{k}: median of {len(both)} instruments", {c: round(float(np.median([x[s][c] for s in both])), 3) for c in ("kurtosis", "autocorrelation", "volatility_clustering")})


def main():
    folder, *base = sys.argv[1:]
    base = {k: int(v) if v.isdigit() else v for k, v in (x.split("=") for x in base)}
    with open(os.path.join(folder, "trials.json"), encoding="utf-8") as f:
        done = json.load(f)
    with np.load(os.path.join(folder, "nets.npz")) as z:
        last = "before" if "0|coins|before" in z else "before_costs"
        series = {(int(k.split("|")[0]), k.split("|")[1]): (z[k], z[k[:-3] + last]) for k in z
                  if k.endswith("|net") and k[0] != "c"}  # c0, c1, ...: the control of limits.py
        day = z["day"]
    shapes(done.get("shape"))
    side_by_side(done["trials"], series, base)
    best(done["trials"], series, day)


if __name__ == "__main__":
    main()
