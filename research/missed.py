"""How many good strategies does a test miss, and does choosing by the false discovery rate pay? (TG-93)

    python -m research.missed RETURNS.npz [KEY]      # [T x N] returns of every trial, or their gains over a benchmark

- `missed`: Harvey & Liu (2020). Redraw the history, call the best share p0 of the trials truly good at the mean they had in it, set the
  mean of all others to zero, redraw that world many times and count what each rule gets wrong. Type I: false ones among those a rule
  believes. Type II: good ones among those it rejects. `missed`: good ones it rejects among the good. `hurdles` does the same for
  fixed t-values. All trials share the redrawn days, so their correlation stays.
- `fdr_plus`: Bajgrowicz & Scaillet (2012): the winners to hold if a share `rate` of them may be luck. Half of the lucky p-values belong
  to winners; how many trials have no edge at all is read from the p-values above 0.6 (Storey 2002).
- `walk`: their persistence test: choose on the past only, hold, choose again.

The sizes in `missed` are those of the luckiest trials twice over, so they are too good and the rules look better than they are; `edge`
plants a stated Sharpe ratio in random trials instead. Both stages and the luck of the SPA test read redrawn means of the same returns,
each from its own histories: shifting a trial's mean shifts its redrawn means and leaves its standard error alone, so nothing is redrawn twice.
`block` is the longest that any trial asks for, as in `reality_check`. Among thousands of trials one odd one then sets it (140 days of 2,173 for
the 4,290 of TG-73, where half ask for 2): few independent runs are left and the rules miss more and believe more luck. Try 10 as well.
"""
import math
import sys
from statistics import NormalDist

import numpy as np

from pradolab.backtest.compare import discoveries
from pradolab.backtest.reality import block_length, day_counts, drawn_days, redrawn
from pradolab.control import background

GRID = np.arange(1.5, 5.01, 0.1)  # the fixed hurdles
TAIL = np.vectorize(NormalDist().cdf, otypes=[float])


def stepwise(t, luck, level: float = 0.05) -> np.ndarray:
    """[N] the trials that `reality_check` keeps with p_adj <= level, from their t-values and [B x N] t-values of redrawn histories
    without any edge. Left out: Hansen's rule for hopeless trials; the made-up worlds have none."""
    k, out = int(level * (len(luck) + 1)), np.zeros(len(t), bool)
    top = luck.max(axis=1)
    while not out.all():
        new = ~out & (t > max(np.partition(top, -k)[-k], 0))
        if not new.any():
            break
        out |= new
        top = luck[:, ~out].max(axis=1, initial=0)
    return out


def fdr_plus(p, gain, rate: float = 0.10, above: float = 0.6) -> np.ndarray:
    """[N] True for the winners to hold, from two-sided p-values and the sign of `gain`."""
    p, won = np.asarray(p, float), np.asarray(gain, float) > 0
    none = min(1.0, (p > above).mean() / (1 - above))  # the share of trials with no edge either way
    order = np.argsort(np.where(won, p, np.inf), kind="stable")[:won.sum()]
    good = np.flatnonzero(none * len(p) * p[order] / 2 <= rate * np.arange(1, len(order) + 1))
    out = np.zeros(len(p), bool)
    out[order[:good[-1] + 1 if len(good) else 0]] = True
    return out


def two_sided(x, ratio: bool = True, block: float = 10, n_boot: int = 1000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """([N] Sharpe ratio per period, or the mean, [N] two-sided p-value) of the columns, with the paper's plain stationary bootstrap."""
    c = day_counts(len(x), block, n_boot, np.random.default_rng(seed)) / len(x)
    seen, luck = x.mean(axis=0), c @ x
    if ratio:
        sd, sds = x.std(axis=0), np.sqrt(np.maximum(c @ x ** 2 - luck ** 2, 0))
        seen, luck = (np.divide(a, b, out=np.zeros(a.shape), where=b > 1e-12) for a, b in ((seen, sd), (luck, sds)))
    return seen, ((np.abs(luck - seen) >= np.abs(seen)).sum(axis=0) + 1) / (n_boot + 1)


def rules(luck) -> dict:
    """The rules to judge: each turns the t-values of all trials into the ones it believes."""
    return {"SPA 5%": lambda t: stepwise(t, luck), "FDR 10%": lambda t: discoveries(TAIL(-t), 0.10),
            "FDR+ 10%": lambda t: fdr_plus(2 * TAIL(-np.abs(t)), t, 0.10)}


def rates(false, hit, good: int, n: int) -> np.ndarray:
    """(false among the believed, good among the rejected, good ones rejected among the good, no good one found, false ones, good ones
    rejected) from the counts of one world, along the last axis."""
    believed, lost = false + hit, good - hit
    return np.stack([false / np.maximum(believed, 1), lost / np.maximum(n - believed, 1), lost / max(good, 1),
                     np.logical_and(good > 0, hit == 0), false, lost], axis=-1)


def missed(x, shares=(0, 0.02, 0.05, 0.10), outer: int = 40, inner: int = 100, n_boot: int = 499, block: float | None = None,
           seed: int = 0, edge: float | None = None) -> list[dict]:
    """One row per share of good trials: the average `rates` of every rule, and `fixed`, those of every hurdle in GRID. `edge`: a true
    Sharpe ratio per period for that share of random trials, instead of the paper's sizes."""
    x, rng = np.asarray(x, float), np.random.default_rng(seed)
    block = max(block_length(c) for c in x.T) if block is None else block
    mean, sd, n = x.mean(axis=0), x.std(axis=0), x.shape[1]
    (m1, s1), (m2, s2), (m3, s3) = (redrawn(x, drawn_days(len(x), block, k, rng), block) for k in (outer, inner, n_boot))
    test, rows = rules(((m3 - mean) / s3).astype(np.float32)), []
    for share in shares:
        k = 0 if share == 0 else max(1, round(share * n))
        found, size = {name: [] for name in (*test, "fixed")}, []
        for m, s in zip(m1, s1) if k else [(mean, sd)]:
            top = np.argsort(-m / s)[:k] if edge is None else rng.choice(n, k, replace=False)
            good, true = np.zeros(n, bool), np.zeros(n)
            good[top] = True
            true[top] = m[top] if edge is None else edge * sd[top]
            size.append((true / sd)[top].mean() if k else 0.0)
            for t in (m2 - mean + true) / s2:
                for name, rule in test.items():
                    on = rule(t)
                    found[name].append(rates((on & ~good).sum(), (on & good).sum(), k, n))
                false, hit = (len(v) - np.searchsorted(np.sort(v), GRID, side="right") for v in (t[~good], t[good]))
                found["fixed"].append(rates(false, hit, k, n))
        rows.append({"share": share, "good": k, "sharpe": float(np.mean(size)), **{name: np.mean(v, axis=0) for name, v in found.items()}})
    return rows


def hurdle(row: dict, cost: float | None = None, rate: float = 0.05) -> float:
    """The lowest fixed t-value with at most `rate` false ones among the believed or, with `cost`, with at most one false one per
    `cost` good ones missed (a false one hurts `cost` times as much). NaN above the grid."""
    f = row["fixed"]
    ok = f[:, 0] <= rate if cost is None else f[:, 4] * cost <= f[:, 5]
    return float(GRID[ok.argmax()]) if ok.any() else math.nan


def walk(x, choose, past: int, hold: int, switch: float = 0.0) -> tuple[np.ndarray, list[np.ndarray]]:
    """([T] returns, the trials held in each period): at every `hold` rows `choose([past x N])` names the trials to hold at equal
    weight. It does not see the row before the decision, which is not complete then. Moving all the money costs `switch`."""
    out, held, old = np.zeros(len(x)), [], np.zeros(x.shape[1])
    for t in range(past + 1, len(x), hold):
        on = np.asarray(choose(x[t - 1 - past:t - 1]))
        w = on / max(on.sum(), 1)
        out[t:t + hold] = x[t:t + hold] @ w
        out[t] -= switch * np.abs(w - old).sum() / 2
        held, old = held + [np.flatnonzero(on)], w
    return out, held


def main():
    background()
    with np.load(sys.argv[1]) as z:
        x = z[sys.argv[2] if len(sys.argv) > 2 else "net"]
    x = x[:, x.std(axis=0) > 0]
    print(f"{x.shape[1]} trials, {len(x)} rows. false: among the believed; missed: among the good; blind: no good one found")
    for row in missed(x):
        print(f"\n{row['share']:.0%} good ({row['good']}), Sharpe {row['sharpe']:.3f} a row; t for 5% false {hurdle(row):.1f}, for one false per good one "
              f"missed {hurdle(row, 1):.1f}, per five missed {hurdle(row, 5):.1f}")
        for r in rules(None):
            print(f"  {r:<10}" + "".join(f"{k} {v:>6.1%}  " for k, v in zip(("false", "type II", "missed", "blind"), row[r])))


if __name__ == "__main__":
    main()
