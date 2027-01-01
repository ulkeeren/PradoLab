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
  none that lost. One thing differs from Hansen: he measures the standard error once and keeps it in every redrawn
  history. Then a trial whose error came out too small by luck (few bets, a rare big loss that did not come, long runs
  of days) looks great, and the redrawn histories are never allowed the same luck: over 4,290 trials without any edge
  that test said "edge" at 5% in 25% to 67% of the cases. Here every redrawn history measures its own error, as Romano &
  Wolf (2005) advise: 3% to 7%, at any run length.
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
from concurrent.futures import ThreadPoolExecutor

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


def drawn_days(t: int, block: float, n_boot: int, rng) -> np.ndarray:
    """[n_boot x t] the days of every history of the stationary bootstrap (the last day is followed by the first)."""
    day = np.arange(t)
    jump = rng.random((n_boot, t)) < 1 / block
    jump[:, 0] = True
    run = np.maximum.accumulate(np.where(jump, day, 0), axis=1)  # where the current run began
    first = np.take_along_axis(rng.integers(t, size=(n_boot, t)), run, axis=1)
    return (first + day - run) % t


def day_counts(t: int, block: float, n_boot: int, rng) -> np.ndarray:
    """[n_boot x t] how often the stationary bootstrap draws each day. A redrawn mean is then counts @ returns / t: no
    need to build the redrawn histories."""
    drawn = drawn_days(t, block, n_boot, rng) + t * np.arange(n_boot)[:, None]
    return np.bincount(drawn.ravel(), minlength=n_boot * t).reshape(n_boot, t).astype(float)


def mean_se(x, block: float) -> np.ndarray:
    """Standard error of the mean over the last axis: the spread the stationary bootstrap would give it, in closed form
    (Politis & Romano 1994): the autocovariances of the days in a circle, weighted by the chance that two days stay in
    one run."""
    t = x.shape[-1]
    lag = np.arange(t)
    w = 2 * (1 - lag / t) * (1 - 1 / block) ** lag
    w[0] = 1
    w = np.fft.rfft(w).real
    w[1:(t + 1) // 2] *= 2  # stands for its mirror image too
    f = np.fft.rfft(x - x.mean(axis=-1, keepdims=True))
    return np.sqrt(np.maximum((f.real ** 2 + f.imag ** 2) @ w, 0) / t ** 3)


def redrawn(d, days, block: float) -> tuple[np.ndarray, np.ndarray]:
    """([n_boot x N], [n_boot x N]) mean and standard error of every column of `d` in every redrawn history."""
    n_boot, n = len(days), d.shape[1]
    mean, se, rows = np.empty((n_boot, n)), np.empty((n_boot, n)), np.ascontiguousarray(d.T)
    wide = min(n, 128)
    many = 256 // wide

    def part(job):
        i, k = job
        x = rows[i:i + wide][:, days[k:k + many]]  # [trials x histories x days]
        mean[k:k + many, i:i + wide], se[k:k + many, i:i + wide] = x.mean(axis=-1).T, mean_se(x, block).T

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(part, [(i, k) for i in range(0, n, wide) for k in range(0, n_boot, many)]))
    return mean, se


def reality_check(returns, benchmark=0.0, *, n_boot: int = 2000, block: float | None = None, seed: int = 0) -> dict:
    """The tests of the module doc on the [T x N] returns of every trial, against `benchmark` (a number or [T] returns).
    Pass every trial that was run, losers too: the p-values are only as honest as that list. `block` is the mean run
    length in periods; by default what 95% of the trials need (`block_length`), and up to 20 trials what all do: too long
    only makes a real edge harder to see, too short makes luck look rare. Until 2027 it was the longest of all: one of 5,511
    asked for 140 days, half for 2. With 4 of 150 trials that depend on their own past, the worst case, luck passes 6.8% of
    the time at a level of 5% (the longest: 5.3%; 570 made-up worlds). All p-values are (k + 1) / (n_boot + 1)."""
    d = np.asarray(returns, dtype=float) - np.asarray(benchmark, dtype=float).reshape(-1, 1)
    if not np.isfinite(d).all():
        raise ValueError("returns and benchmark must be finite")
    t, n = d.shape
    if block is None:
        block = np.quantile([block_length(c) for c in d.T], 0.95, method="higher")
    mean = d.mean(axis=0)
    se = mean_se(d.T, block)
    boot, boot_se = redrawn(d, drawn_days(t, block, n_boot, np.random.default_rng(seed)), block)
    least = 1e-12 * np.abs(d).max()  # a trial that never traded has no t-value: it cannot win

    def tvalue(x, se):
        return np.maximum(np.divide(x, se, out=np.zeros(x.shape), where=se > least), 0.0)

    def p_value(luck, seen):
        return (np.sum(luck >= seen, axis=0) + 1) / (n_boot + 1)

    stat = tvalue(mean, se)
    floor = -math.sqrt(2 * math.log(max(math.log(t), 1.0)))
    luck = {name: tvalue(boot - np.where(hopeless, 0.0, mean), boot_se) for name, hopeless in (
        ("spa_p", mean < floor * se), ("spa_lower_p", mean < 0), ("spa_upper_p", False))}
    out = {"reality_check_p": float(p_value((boot - mean).max(axis=1), mean.max())),
           **{name: float(p_value(x.max(axis=1), stat.max())) for name, x in luck.items()}}
    order = np.argsort(stat)  # weakest first: each trial is tested against the best of itself and the weaker ones
    p = p_value(np.maximum.accumulate(luck["spa_p"][:, order], axis=1), stat[order])
    p_adj = np.empty(n)
    p_adj[order] = np.maximum.accumulate(p[::-1])[::-1]  # never below that of a stronger trial: the steps stop there
    return {**out, "p_adj": p_adj, "block": float(block), "n_boot": n_boot}
