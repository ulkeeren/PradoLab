"""Is the best of many strategies more than luck? The bootstrap tests of White, Hansen, and Romano & Wolf, and Lo's
standard error of a Sharpe ratio. They answer the same question as the Deflated Sharpe in `overfit.py` by another road:
instead of a formula for the best of N independent normal trials, they redraw the history the trials share.

- Stationary bootstrap (Politis & Romano 1994): make a new history out of the old one by copying runs of consecutive
  days. Start on a random day, walk forward, and jump to a new random day with probability 1 / block. The runs keep the
  autocorrelation. Every strategy gets the same drawn days, which keeps their correlation: 20 near copies count as
  about one trial. The mean run length is the one of Politis & White (2004, constant corrected in 2009).
- Reality Check (White 2000): the statistic is the best strategy's mean return over the benchmark. Subtract from every
  redrawn mean the strategy's own mean, so that nobody has an edge, and take the best again: the p-value is how often
  luck alone does at least as well. Two weaknesses: the most volatile strategies decide the maximum, and hopeless
  strategies are treated as if they just matched the benchmark.
- Superior Predictive Ability (Hansen 2005) repairs both. Each mean is divided by its standard error, and a strategy
  whose t-value is below -sqrt(2 log log T) keeps its loss in the redrawn histories, so it stops counting. `spa_p` is
  this "consistent" version. `spa_upper_p` lets every strategy count (the Reality Check on t-values), `spa_lower_p`
  none that lost.
- Which ones survive (Romano & Wolf 2005, stepwise): accept the best, then test the next against the best of what is
  left, and so on. `p_adj` holds the adjusted p-values of their 2016 note: p_adj <= 5% are the strategies kept by the
  5% procedure, with at most a 5% chance that even one of them is a false discovery. It uses Hansen's centring (the
  stepwise SPA of Hsu, Hsu & Kuan 2010) instead of White's, so the smallest p_adj is exactly `spa_p`.
- Standard error of the Sharpe ratio (Lo 2002): sqrt((1 + SR^2 / 2) / T) for independent normal returns, and a GMM
  version for skewed, fat-tailed and autocorrelated ones, which is used here.

Not here: the Monte Carlo permutation of Masters (in Aronson 2006) shuffles which position meets which day's market
return. A net return series has the same mean in any order, so that test needs the positions, and its null ("the timing
is random") says nothing about fees, funding or a long bias. Returns are per period and simple, as in `overfit.py`.
"""
import math

import numpy as np


def sharpe_se(r, lag: int | None = None) -> float:
    """Standard error of the per-period Sharpe ratio of `r` (Lo 2002, appendix A): the delta method on the mean and the
    variance, with Newey-West weights over `lag` autocovariances (4 (T / 100)^(2/9) by default, 7 for six years of
    days). lag=0 assumes independent returns but still counts skewness and fat tails."""
    r = np.asarray(r, dtype=float)
    t, sd = len(r), r.std()
    if t < 2 or not sd > 0:
        return math.nan
    z = (r - r.mean()) / sd
    u = z - r.mean() / sd / 2 * (z ** 2 - 1)  # each day's pull on the ratio: through the mean, and through the variance
    lag = int(4 * (t / 100) ** (2 / 9)) if lag is None else lag
    v = u @ u + 2 * sum((1 - k / (lag + 1)) * (u[k:] @ u[:-k]) for k in range(1, lag + 1))
    return math.sqrt(max(v, 0.0)) / t


def block_length(r) -> float:
    """Mean block length for the stationary bootstrap of one series (Politis & White 2004): about 1 for independent
    returns, longer when the autocorrelation dies slowly. It grows with T^(1/3)."""
    x = np.asarray(r, dtype=float)
    n = len(x)
    x = x - x.mean()
    if n < 10 or not x @ x > 0:
        return 1.0
    rho = np.correlate(x, x, "full")[n - 1:] / (x @ x)
    small = np.abs(rho[1:]) < 2 * math.sqrt(math.log10(n) / n)  # small[k - 1] is lag k
    top = math.ceil(math.sqrt(n))
    m = next((m for m in range(1, top) if small[m:m + 5].all()), top)  # the correlogram is negligible after lag m
    k = np.arange(1, min(2 * m, n - 1) + 1)
    w = np.minimum(1, 2 * (1 - k / (2 * m))) * rho[k]  # flat-top window: full weight up to lag m, then fading to 0
    g, spectrum = 2 * (k @ w), 1 + 2 * w.sum()
    b = (abs(g) / max(abs(spectrum), 1e-12)) ** (2 / 3) * n ** (1 / 3)  # (2 G^2 / D)^(1/3) T^(1/3), D = 2 spectrum^2
    return float(min(max(b, 1.0), 3 * math.sqrt(n), n / 3))


def day_counts(t: int, block: float, n_boot: int, rng) -> np.ndarray:
    """[n_boot x t] how often the stationary bootstrap draws each day (the last day is followed by the first).
    A redrawn mean is then counts @ returns / t: no need to build the redrawn histories."""
    day = np.arange(t)
    jump = rng.random((n_boot, t)) < 1 / block
    jump[:, 0] = True
    run = np.maximum.accumulate(np.where(jump, day, 0), axis=1)  # where the current run began
    first = np.take_along_axis(rng.integers(t, size=(n_boot, t)), run, axis=1)
    drawn = (first + day - run) % t + t * np.arange(n_boot)[:, None]
    return np.bincount(drawn.ravel(), minlength=n_boot * t).reshape(n_boot, t).astype(float)


def reality_check(returns, benchmark=0.0, *, n_boot: int = 2000, block: float | None = None, seed: int = 0) -> dict:
    """The tests of the module doc on the [T x N] returns of every trial, against `benchmark` (a number or [T] returns).
    Pass every trial that was run, losers too: the p-values are only as honest as that list. `block` is the mean run
    length in periods; by default the longest that any trial needs (`block_length`), because too long only costs some
    precision while too short hides dependence and makes luck look rare. All p-values are (k + 1) / (n_boot + 1). Dividing by
    an estimated error makes the SPA slightly eager on short samples: with 60 simulated noise strategies its 5% test
    rejected 4-7% of the time over six years of days and 6-10% over 500 days."""
    d = np.asarray(returns, dtype=float) - np.asarray(benchmark, dtype=float).reshape(-1, 1)
    if not np.isfinite(d).all():
        raise ValueError("returns and benchmark must be finite")
    t, n = d.shape
    if block is None:
        block = max(block_length(c) for c in d.T)
    mean = d.mean(axis=0)
    boot = day_counts(t, block, n_boot, np.random.default_rng(seed)) @ d / t
    se = boot.std(axis=0)
    live = se > 1e-12 * np.abs(d).max()  # a trial that never traded has no t-value: it cannot win

    def tvalue(x):
        return np.maximum(np.divide(x, se, out=np.zeros(x.shape), where=live), 0.0)

    def p_value(luck, seen):
        return (np.sum(luck >= seen, axis=0) + 1) / (n_boot + 1)

    stat = tvalue(mean)
    floor = -math.sqrt(2 * math.log(max(math.log(t), 1.0)))
    luck = {name: tvalue(boot - np.where(hopeless, 0.0, mean)) for name, hopeless in (
        ("spa_p", mean < floor * se), ("spa_lower_p", mean < 0), ("spa_upper_p", False))}
    out = {"reality_check_p": float(p_value((boot - mean).max(axis=1), mean.max())),
           **{name: float(p_value(x.max(axis=1), stat.max())) for name, x in luck.items()}}
    order = np.argsort(stat)  # weakest first: each trial is tested against the best of itself and the weaker ones
    p = p_value(np.maximum.accumulate(luck["spa_p"][:, order], axis=1), stat[order])
    p_adj = np.empty(n)
    p_adj[order] = np.maximum.accumulate(p[::-1])[::-1]  # never below that of a stronger trial: the steps stop there
    return {**out, "p_adj": p_adj, "block": float(block), "n_boot": n_boot}
