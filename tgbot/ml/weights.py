"""Sample weights and the sequential bootstrap (López de Prado, AFML ch. 4).

Triple-barrier labels overlap in time: a label decided at the close of bar t0 and ended at the close of t1 is built
from the returns of bars t0+1 .. t1, and its neighbours use many of the same bars. A model then sees one price move
several times, grows overconfident, and its CV scores come out optimistic. The tools here:
- concurrency c_t: how many labels use bar t;
- average uniqueness of a label: the mean of 1/c_t over its bars (1 = it shares no bar, 1/4 = four labels on the
  same bars);
- return attribution: |sum of r_t / c_t over its bars|, each bar's return split among the labels open on it; large
  moves weigh more, shared ones less;
- time decay: weights falling linearly with cumulative uniqueness from 1 (newest) to `decay` (oldest); a negative
  decay gives the oldest |decay| share no weight at all (decay = 1: none);
- sequential bootstrap: draws samples one at a time, each with probability proportional to the uniqueness it would
  have among the samples already drawn, so a bootstrap sample holds fewer copies of the same move.
`sample_weights` normalises to mean 1; training (train.fit_weights) applies the mode, the decay and that scaling
within each training set, so min_child_weight keeps its meaning there and no later sample shapes an earlier model's
weights. `group` keeps labels of different instruments apart: they use different price paths, so they do not dilute
each other.
"""
import numpy as np

MODES = ("none", "uniqueness", "return", "seqboot")


def _flat(t0, t1, group=None, n_bars=None):
    """(t0, t1, n_bars) with each group's bars moved to its own range, so groups never share a bar."""
    t0, t1 = np.asarray(t0, dtype=np.int64), np.asarray(t1, dtype=np.int64)
    if np.any(t1 <= t0):
        raise ValueError("every label must end after it starts (t1 > t0)")
    size = int(max(t1.max(initial=0) + 1, n_bars or 0))
    if group is None:
        return t0, t1, size
    _, g = np.unique(np.asarray(group), return_inverse=True)
    return t0 + g * size, t1 + g * size, size * (int(g.max(initial=0)) + 1)


def concurrency(t0, t1, n_bars: int | None = None, group=None) -> np.ndarray:
    """[bars] number of labels using each bar (label i uses bars t0_i + 1 .. t1_i)."""
    t0, t1, n = _flat(t0, t1, group, n_bars)
    d = np.zeros(n + 1)
    np.add.at(d, t0 + 1, 1)
    np.add.at(d, t1 + 1, -1)
    return np.cumsum(d)[:n]


def _span_sum(t0, t1, per_bar) -> np.ndarray:
    """Sum of per_bar over each label's bars t0 + 1 .. t1 (prefix sums)."""
    cum = np.r_[0.0, np.cumsum(per_bar)]
    return cum[t1 + 1] - cum[t0 + 1]


def uniqueness(t0, t1, group=None) -> np.ndarray:
    """Average uniqueness of each label: the mean of 1 / concurrency over its bars, in (0, 1]."""
    f0, f1, n = _flat(t0, t1, group)
    c = concurrency(f0, f1, n)
    return _span_sum(f0, f1, 1.0 / np.maximum(c, 1)) / (f1 - f0)


def attribution(t0, t1, r, group=None) -> np.ndarray:
    """|sum over each label's bars of r_t / c_t|: r = per-bar log returns [T], or [T x instruments] with `group`
    holding each label's instrument column; NaN and +-inf count as 0."""
    r = np.nan_to_num(np.asarray(r, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)  # a 0 value gives log r = -inf
    f0, f1, n = _flat(t0, t1, group, len(r))
    if group is None:
        per = np.r_[r, np.zeros(n - len(r))]
    else:
        values = np.unique(np.asarray(group))
        width = n // len(values)
        per = np.concatenate([np.r_[r[:, v] if r.ndim == 2 else r, np.zeros(width - len(r))] for v in values])
    return np.abs(_span_sum(f0, f1, per / np.maximum(concurrency(f0, f1, n), 1)))


def time_decay(u, decay: float = 1.0) -> np.ndarray:
    """Linear decay over cumulative uniqueness `u` (samples in time order): 1 for the newest, `decay` at the start of
    the axis; decay < 0 zeroes the oldest |decay| share (AFML snippet 4.11)."""
    if not -1 < decay <= 1:
        raise ValueError(f"decay must be in (-1, 1], got {decay}")
    cum = np.cumsum(u)
    if not len(cum) or decay == 1:
        return np.ones(len(cum))
    slope = (1 - decay) / cum[-1] if decay >= 0 else 1 / ((decay + 1) * cum[-1])
    return np.maximum(1 - slope * cum[-1] + slope * cum, 0.0)


def sample_weights(t0, t1, r=None, mode: str = "uniqueness", decay: float = 1.0, group=None) -> np.ndarray:
    """Weights of samples in time order, mean 1: uniqueness or return attribution (mode "seqboot" scores with
    uniqueness; its training weights are bootstrap draws), times the time decay; mode "none" = the decay alone."""
    if mode not in MODES:
        raise ValueError(f"weights must be one of {MODES}, got {mode!r}")
    u = uniqueness(t0, t1, group)
    w = attribution(t0, t1, r, group) if mode == "return" else np.ones(len(u)) if mode == "none" else u
    w = w * time_decay(u, decay)
    return w / w.mean() if len(w) and w.sum() > 0 else np.ones(len(w))


def sequential_bootstrap(t0, t1, n_draws: int | None = None, rng=None, group=None) -> np.ndarray:
    """Indices of `n_draws` samples (default: as many as there are) drawn one at a time, each with probability
    proportional to its average uniqueness among the samples drawn so far (AFML snippet 4.5), in O(draws x (N +
    label length x concurrency)): the uniqueness sums are updated only for labels sharing a bar with the new draw.
    `group` keeps instruments apart, as in uniqueness()."""
    # shortcut: the cumulative sum per draw makes it O(N^2) (~1 s at 14k samples, ~1 min at 100k); switch to a
    # Fenwick tree (O(log N) sampling and updates) when training sets reach ~50k samples
    rng = rng if rng is not None else np.random.default_rng()
    f0, f1, n = _flat(t0, t1, group)
    m = len(f0)
    n_draws = m if n_draws is None else int(n_draws)
    length = (f1 - f0).astype(float)
    on_bar = {}  # labels using each bar, only for bars some label uses (rows x instruments can be millions)
    for i, (a, b) in enumerate(zip(f0.tolist(), f1.tolist())):
        for t in range(a + 1, b + 1):
            on_bar.setdefault(t, []).append(i)
    on_bar = {t: np.array(x, dtype=np.int64) for t, x in on_bar.items()}
    drawn = np.zeros(n)  # copies drawn so far using each bar
    s = length.copy()  # sum over each label's bars of 1 / (drawn + 1): its uniqueness x length if drawn next
    out = np.empty(n_draws, dtype=np.int64)
    for k in range(n_draws):
        cum = np.cumsum(s / length)
        j = min(int(np.searchsorted(cum, rng.random() * cum[-1], side="right")), m - 1)
        out[k] = j
        for t in range(f0[j] + 1, f1[j] + 1):
            s[on_bar[t]] += 1 / (drawn[t] + 2) - 1 / (drawn[t] + 1)
            drawn[t] += 1
    return out


def bootstrap_uniqueness(t0, t1, idx, group=None) -> float:
    """Average uniqueness of the drawn samples `idx` (with repeats) among themselves."""
    idx = np.asarray(idx)
    t0, t1 = np.asarray(t0)[idx], np.asarray(t1)[idx]
    return float(uniqueness(t0, t1, None if group is None else np.asarray(group)[idx]).mean())


def stats(w, u) -> dict:
    """What MLflow logs about a weighting: mean uniqueness and the effective sample size (sum w)^2 / sum w^2."""
    w = np.asarray(w, dtype=float)
    return {"weight_mean_uniqueness": float(np.mean(u)) if len(u) else None,
            "weight_ess": float(w.sum() ** 2 / (w ** 2).sum()) if len(w) and (w ** 2).sum() > 0 else None}
