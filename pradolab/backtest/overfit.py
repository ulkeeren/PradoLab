"""Overfitting checks: Deflated Sharpe Ratio, Probability of Backtest Overfitting, purged k-fold cross-validation.

Try enough configurations and the best one shows a high Sharpe even when none has an edge: the largest of N noisy
estimates grows with N. The Deflated Sharpe Ratio (Bailey & López de Prado 2014) is the probability that the true
Sharpe beats the best Sharpe N zero-edge trials would show. The Probability of Backtest Overfitting (Bailey, Borwein,
López de Prado & Zhu 2015) is how often the configuration that wins on one half of the data ends up in the bottom half
on the other. Sharpe ratios here are per period, not annualised: both tests are free of the time scale.
"""
import itertools
import math
from statistics import NormalDist

import numpy as np

EULER = 0.5772156649015329
_NORMAL = NormalDist()


def moments(r) -> tuple[float, float, float]:
    """Per-period Sharpe, skewness and kurtosis (normal = 3) of the returns `r`; NaN when they do not vary."""
    r = np.asarray(r, dtype=float)
    sd = r.std()
    if len(r) < 2 or not sd > 0:
        return math.nan, math.nan, math.nan
    z = (r - r.mean()) / sd
    return float(r.mean() / r.std(ddof=1)), float(np.mean(z ** 3)), float(np.mean(z ** 4))


def psr(sr: float, t: int, skew: float = 0.0, kurt: float = 3.0, sr_ref: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio: P(true Sharpe > `sr_ref`) for a per-period Sharpe `sr` estimated from `t` returns.
    Negative skew and fat tails make the estimate noisier, so they lower the probability."""
    var = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    if t < 2 or not var > 0 or not math.isfinite(sr - sr_ref):
        return math.nan
    return _NORMAL.cdf((sr - sr_ref) * math.sqrt(t - 1) / math.sqrt(var))


def expected_max_sharpe(n_trials: float, sr_var: float) -> float:
    """Expected largest per-period Sharpe of `n_trials` independent trials with zero true Sharpe whose estimates have
    variance `sr_var` (the False Strategy theorem)."""
    if n_trials <= 1:
        return 0.0
    z = (1 - EULER) * _NORMAL.inv_cdf(1 - 1 / n_trials) + EULER * _NORMAL.inv_cdf(1 - 1 / (n_trials * math.e))
    return math.sqrt(sr_var) * z


def deflated_sharpe(r, n_trials: float = 1, sr_var: float | None = None) -> float:
    """P(true Sharpe of the returns `r` > the expected best of `n_trials` zero-edge trials). `sr_var` is the variance
    of the per-period Sharpe across the trials; without it, that of one estimate at zero edge, 1/(T-1). With one trial
    this is the PSR against 0. Correlated trials count for less: pass an effective N below the number tried."""
    t = len(r)
    sr, skew, kurt = moments(r)
    if sr_var is None:
        sr_var = 1 / (t - 1) if t > 1 else math.nan
    return psr(sr, t, skew, kurt, expected_max_sharpe(n_trials, sr_var))


def deflate_all(returns, n_trials: float | None = None, noise: bool = False) -> np.ndarray:
    """DSR of every column of a T x N matrix of trial returns: N trials (or `n_trials`) with the variance of their
    Sharpe ratios. That variance holds real differences too: one rule that works, or some that surely lose, raise the hurdle for
    all. With `noise` it is what luck alone gives, 1/(T-1): on made-up data that found 50 to 85 of 100 real edges where the other
    found 24 to 55, with 0 to 1 false alarms in 100 (TG-93)."""
    cols = np.asarray(returns, dtype=float).T
    srs = np.array([moments(c)[0] for c in cols])
    srs = srs[np.isfinite(srs)]
    var = float(np.var(srs, ddof=1)) if len(srs) > 1 and not noise else None
    return np.array([deflated_sharpe(c, n_trials or len(cols), var) for c in cols])


def pbo(returns, blocks: int = 16) -> float:
    """Probability of Backtest Overfitting by combinatorially symmetric cross-validation (CSCV). The T x N matrix of
    trial returns is cut into `blocks` time blocks; every choice of half the blocks is an in-sample set and the rest
    its out-of-sample set. PBO is the share of splits where the in-sample best (by Sharpe) ranks at or below the
    out-of-sample median: about 0.5 when the winner is luck, near 0 when it holds up. NaN with too little data."""
    r = np.asarray(returns, dtype=float)
    t, n = r.shape
    t -= t % blocks
    if n < 2 or blocks < 2 or blocks % 2 or t < 2 * blocks:
        return math.nan
    parts = r[:t].reshape(blocks, t // blocks, n)
    s1, s2 = parts.sum(axis=1), (parts ** 2).sum(axis=1)  # blocks x n
    halves = np.array(list(itertools.combinations(range(blocks), blocks // 2)))
    pick = np.zeros((len(halves), blocks))
    pick[np.arange(len(halves))[:, None], halves] = 1
    rows = t / 2

    def sharpe(a, b):  # from the sums of returns and of their squares over `rows` returns
        mean = a / rows
        sd = np.sqrt(np.maximum(b / rows - mean ** 2, 0.0))
        return np.where(sd > 0, mean / np.where(sd > 0, sd, 1.0), 0.0)

    lost = 0
    for some in np.array_split(pick, math.ceil(len(pick) * n / 4e6)):  # thousands of trials: not all splits at once
        ins_1, ins_2 = some @ s1, some @ s2
        ins, oos = sharpe(ins_1, ins_2), sharpe(s1.sum(0) - ins_1, s2.sum(0) - ins_2)
        won = oos[np.arange(len(some)), ins.argmax(axis=1)][:, None]
        rank = (oos < won).sum(axis=1) + ((oos == won).sum(axis=1) + 1) / 2  # 1 = worst .. n = best, ties averaged
        logit = np.log(rank / (n + 1 - rank))  # logit of the relative rank rank / (n + 1)
        lost += np.sum(logit <= 0)
    return float(lost / len(pick))


def purged_kfold(t0, t1, k: int = 5, embargo: float = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, test) index arrays of `k` contiguous test folds, for samples whose labels span [t0[i], t1[i]], sorted by
    t0 (López de Prado, AFML ch. 7). Training samples whose label window overlaps the test fold's are purged, and
    those starting within `embargo` (units of t0) after its last label ends are dropped: features that carry over
    from one sample to the next would otherwise leak the test labels into training."""
    t0, t1 = np.asarray(t0), np.asarray(t1)
    if t0.shape != t1.shape or t0.ndim != 1 or np.any(t1 < t0) or np.any(np.diff(t0) < 0):
        raise ValueError("t0 and t1 must be 1-D arrays of the same length, t0 sorted and t1 >= t0")
    if not 2 <= k <= len(t0):
        raise ValueError(f"k must be in [2, {len(t0)}], got {k}")
    folds = []
    for test in np.array_split(np.arange(len(t0)), k):
        start, end = t0[test[0]], t1[test].max()
        folds.append((np.flatnonzero((t1 < start) | (t0 > end + embargo)), test))
    return folds


MAX_SPLITS = 100  # C(N, k) models or picks; C(30, 15) would be 155M splits and an 18 GB path table


def cpcv(t0, t1, n_groups: int = 6, k: int = 2, embargo: float = 0) -> dict:
    """Combinatorial purged cross-validation (López de Prado, AFML ch. 12) for samples whose labels span [t0, t1],
    sorted by t0. The samples are cut into `n_groups` contiguous groups; every choice of `k` of them is one split's
    test set, C(N, k) splits. Training samples are purged around each test group and embargoed after it, as in
    purged_kfold (k = 1 is purged k-fold). Each group is tested in C(N-1, k-1) splits; path j takes, for every group,
    its j-th such split, so the C(N-1, k-1) paths each test every sample exactly once: that many full backtests
    instead of walk-forward's one. Returns {"groups": [index arrays], "combos": [tuples], "splits": [(train, test)],
    "paths": [paths x groups] split index per group}."""
    t0, t1 = np.asarray(t0), np.asarray(t1)
    n = len(t0)
    if 1 <= k < n_groups and math.comb(n_groups, k) > MAX_SPLITS:
        raise ValueError(f"CPCV with {n_groups} groups and {k} tested makes {math.comb(n_groups, k):,} splits "
                         f"(at most {MAX_SPLITS}): use fewer groups or test groups")
    if not 1 <= k < n_groups <= n:
        raise ValueError(f"need 1 <= k < n_groups <= samples, got k={k}, n_groups={n_groups}, {n} samples")
    if t0.shape != t1.shape or np.any(t1 < t0) or np.any(np.diff(t0) < 0):
        raise ValueError("t0 and t1 must be 1-D arrays of the same length, t0 sorted and t1 >= t0")
    groups = np.array_split(np.arange(n), n_groups)
    combos = list(itertools.combinations(range(n_groups), k))
    splits = []
    for combo in combos:
        out = np.zeros(n, dtype=bool)
        for g in combo:
            start, end = t0[groups[g][0]], t1[groups[g]].max()
            out |= ~((t1 < start) | (t0 > end + embargo))
        splits.append((np.flatnonzero(~out), np.concatenate([groups[g] for g in combo])))
    paths = np.zeros((math.comb(n_groups - 1, k - 1), n_groups), dtype=np.int64)
    seen = np.zeros(n_groups, dtype=np.int64)
    for s, combo in enumerate(combos):
        for g in combo:
            paths[seen[g], g] = s
            seen[g] += 1
    return {"groups": groups, "combos": combos, "splits": splits, "paths": paths}


def cpcv_select(returns, n_groups: int = 6, k: int = 2, embargo: int = 0, t0=None, t1=None) -> dict:
    """CPCV of the procedure "pick the trial with the best Sharpe on the training rows" over a T x N matrix of trial
    returns per row (e.g. the stat-arb trials): each split picks on its training rows, its test rows get the pick's
    returns, and every path's returns give one out-of-sample Sharpe (per row). Each row's information spans
    [t0, t1] (default: the row itself); give the span a row's result depends on (e.g. its fold's formation and
    trading rows) so that training rows sharing it with a test group are purged.
    Returns {"paths": [{"sharpe", "total", "returns"}], "picks": [trial per split]}."""
    r = np.asarray(returns, dtype=float)
    rows = np.arange(len(r))
    cv = cpcv(rows if t0 is None else t0, rows if t1 is None else t1, n_groups, k, embargo)
    test_returns, picks = [], []
    for train, test in cv["splits"]:
        if not len(train):
            raise ValueError("a CPCV split has no training rows left after purging: use more groups or fewer tested")
        tr = r[train]
        sd = np.nanstd(tr, axis=0)
        sr = np.where(sd > 0, np.nanmean(tr, axis=0) / np.where(sd > 0, sd, 1.0), -np.inf)
        best = int(np.argmax(sr))
        picks.append(best)
        col = np.full(len(r), np.nan)
        col[test] = r[test, best]
        test_returns.append(col)
    paths = []
    for row in cv["paths"]:
        x = np.full(len(r), np.nan)
        for g, s in enumerate(row):
            x[cv["groups"][g]] = test_returns[s][cv["groups"][g]]
        sr, _, _ = moments(np.nan_to_num(x))
        paths.append({"sharpe": sr, "total": float(np.nansum(x)), "returns": x})
    return {"paths": paths, "picks": picks}
