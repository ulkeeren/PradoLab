"""Univariate Hawkes process with an exponential kernel: arrivals that make more arrivals.

A Poisson process has a constant rate. Trades do not: one trade makes the next one more likely for a short while
(people react, algos chase, orders get split). The Hawkes intensity (expected events per second right now) is
  lambda(t) = mu + alpha * sum_{t_i < t} exp(-beta (t - t_i)),
a base rate mu plus a jump of alpha at every event that fades with rate beta. Read it as a family tree: "immigrant"
events arrive at rate mu, and every event has on average n = alpha / beta children (the area under one jump). n is the
branching ratio, the share of all events triggered by earlier events rather than arriving on their own; n < 1 is
needed for the process to settle (n >= 1 explodes). The jump halves every ln2 / beta seconds (the half-life).
Long-run rate: mu / (1 - n).

Log-likelihood on the window [t0, t1] (log of the intensity at each event minus the expected count, the compensator):
  l = sum_i log(mu + alpha A_i) - mu T - alpha B,   A_i = sum_{j<i} exp(-beta (t_i - t_j)),
  B = sum_i (1 - exp(-beta (t1 - t_i))) / beta      (each jump's area, cut off at t1), T = t1 - t0.

`fit` uses EM on the family tree for a fixed beta. E-step: event i is an immigrant with probability mu / lambda_i and
a child of earlier events with probability alpha A_i / lambda_i. M-step: mu = (expected immigrants) / T and
alpha = (expected children) / B. Only the sum of the immigrant probabilities is needed, so no n x n matrix is built.
beta is chosen by profile likelihood: the EM optimum on a log grid of betas, then a golden-section search between the
best grid point's neighbours.

Goodness of fit (time rescaling): the compensator increments Lambda(t_i) - Lambda(t_{i-1}), the expected count
between two events, are iid Exp(1) under the right model. `ks_exp1` measures the largest gap between their empirical
CDF and 1 - exp(-x); a Poisson fit to bursty data leaves too many tiny and too many huge gaps and scores worse.

The sums A_i follow A_i = exp(-beta (t_i - t_{i-1})) (1 + A_{i-1}). `decay_sums` evaluates them without a per-event
loop as a running log-sum-exp (np.logaddexp.accumulate), so exp(beta t) never overflows; times are rebased to the
start of each chunk of events and the running sum is carried across, which keeps the numbers small and exact.
"""
import math

import numpy as np

CHUNK = 1 << 16
BETAS = np.geomspace(1 / 600, 100.0, 25)  # half-lives from ~7 min down to ~7 ms


def decay_sums(s, logw=None, chunk: int = CHUNK) -> np.ndarray:
    """D_i = sum_{j<i} exp(logw_j - (s_i - s_j)) for non-decreasing s, in O(n) (logw = 0 if omitted)."""
    s = np.asarray(s, dtype=float)
    out = np.empty(len(s))
    carry, prev = -np.inf, s[0] if len(s) else 0.0  # carry = log of the sum over all earlier events, based at prev
    for start in range(0, len(s), chunk):
        seg = s[start:start + chunk] - s[start]
        y = seg if logw is None else seg + logw[start:start + chunk]
        carry -= s[start] - prev
        acc = np.logaddexp.accumulate(np.concatenate(([carry], y)))
        out[start:start + chunk] = np.exp(acc[:-1] - seg)
        carry, prev = acc[-1], s[start]
    return out


def _window(t, t0, t1):
    t = np.asarray(t, dtype=float)
    t0 = t[0] if t0 is None else float(t0)
    t1 = t[-1] if t1 is None else float(t1)
    if len(t) < 2 or not t1 > t0 or t[0] < t0 or t[-1] > t1 or np.any(np.diff(t) < 0):
        raise ValueError("need >= 2 sorted event times inside [t0, t1] with t1 > t0")
    return t - t0, t1 - t0


def _stats(tt, T, beta):
    """A_i and B for one beta (they do not depend on mu or alpha, so EM reuses them)."""
    return decay_sums(beta * tt), -np.expm1(-beta * (T - tt)).sum() / beta


def _em(A, B, T, q, iters, tol):
    """EM for fixed beta in terms of q, the expected share of triggered events; returns mu, alpha, loglik.

    After one M-step mu T + alpha B = N (expected count = actual count), so mu = N (1 - q) / T, alpha = N q / B and
    EM is a map q -> step(q) on [0, 1]. Plain EM creeps (the error shrinks by a fixed factor per step, thousands of
    steps when that factor is near 1), so every two steps are extrapolated to the limit of that geometric series
    (Aitken / Steffensen). Near q = 0 the factor is above 1 (q = 0 is a false fixed point that EM moves away from);
    there the steps are doubled while the likelihood still rises. The fixed point, hence the answer, is the EM one.
    """
    N = len(A)

    def params(q):
        return N * (1 - q) / T, N * q / B

    def step(q):
        mu, alpha = params(q)
        return 1 - mu * np.sum(1.0 / (mu + alpha * A)) / N  # 1 - (expected immigrants) / N

    def loglik(q):
        mu, alpha = params(q)
        return float(np.log(mu + alpha * A).sum() - mu * T - alpha * B)

    q = min(max(q, 1e-6), 1 - 1e-6)
    for _ in range(iters):
        q1 = step(q)
        q2 = step(q1)
        rho = (q2 - q1) / (q1 - q) if q1 != q else 0.0  # how much of each step survives into the next
        jump = q2 + (q2 - q1) * rho / (1 - rho) if abs(rho) < 1 else -1.0  # where the geometric steps add up to
        if 0 <= jump < 1:
            new = jump
        else:  # EM moves away from q = 0 or crawls (rho >= 1): keep stepping that way, doubling, while it climbs
            new, best, h = q2, loglik(q2), q2 - q
            while 0 < new + h < 1 and (l := loglik(new + h)) > best:
                new, best, h = new + h, l, 2 * h
        done = abs(new - q) <= tol
        q = new
        if done:
            break
    mu, alpha = params(q)
    return mu, alpha, loglik(q)


def fit(t, t0=None, t1=None, betas=None, iters: int = 200, tol: float = 1e-8) -> dict:
    """Maximum-likelihood mu, alpha, beta for sorted event times t (seconds) on [t0, t1] (default: first/last event)."""
    tt, T = _window(t, t0, t1)
    N = len(tt)
    betas = BETAS if betas is None else np.asarray(betas, dtype=float)
    q = 0.5

    def profile(beta):
        nonlocal q
        A, B = _stats(tt, T, beta)
        mu, alpha, ll = _em(A, B, T, q, iters, tol)
        q = alpha * B / N  # warm start for the next beta
        return ll, mu, alpha

    grid = [profile(b) for b in betas]
    k = int(np.argmax([g[0] for g in grid]))
    best = (grid[k][0], betas[k], grid[k][1], grid[k][2])
    if len(betas) > 1:  # golden section on log beta between the neighbours of the best grid point
        lo, hi = math.log(betas[max(k - 1, 0)]), math.log(betas[min(k + 1, len(betas) - 1)])
        g = (math.sqrt(5) - 1) / 2
        c, d = hi - g * (hi - lo), lo + g * (hi - lo)
        fc, fd = profile(math.exp(c)), profile(math.exp(d))
        for _ in range(20):
            if fc[0] > fd[0]:
                hi, d, fd = d, c, fc
                c = hi - g * (hi - lo)
                fc = profile(math.exp(c))
            else:
                lo, c, fc = c, d, fd
                d = lo + g * (hi - lo)
                fd = profile(math.exp(d))
            if hi - lo < 2e-3:  # 0.2% in beta, far below its standard error
                break
        for x, f in ((c, fc), (d, fd)):
            if f[0] > best[0]:
                best = (f[0], math.exp(x), f[1], f[2])
    ll, beta, mu, alpha = map(float, best)
    return {"mu": mu, "alpha": alpha, "beta": beta, "branching": alpha / beta, "half_life_s": math.log(2) / beta,
            "loglik": ll, "n_events": N, "duration_s": T}


def log_likelihood(t, mu, alpha, beta, t0, t1) -> float:
    tt, T = _window(t, t0, t1)
    A, B = _stats(tt, T, beta)
    return float(np.log(mu + alpha * A).sum() - mu * T - alpha * B)


def intensity(t, mu, alpha, beta, grid) -> np.ndarray:
    """lambda at each grid time: mu plus the jumps of the events strictly before it."""
    t = np.asarray(t, dtype=float)
    grid = np.asarray(grid, dtype=float)
    A = decay_sums(beta * (t - t[0]))
    k = np.searchsorted(t, grid, "left") - 1  # last event before each grid time
    out = np.full(len(grid), float(mu))
    m = k >= 0
    out[m] += alpha * np.exp(-beta * (grid[m] - t[k[m]])) * (1 + A[k[m]])
    return out


def compensator_residuals(t, mu, alpha, beta, t0) -> np.ndarray:
    """Lambda(t_i) - Lambda(t_{i-1}) (from t0 for the first event); iid Exp(1) if the model is right."""
    t = np.asarray(t, dtype=float)
    A = decay_sums(beta * (t - t[0]))
    dt = np.diff(t, prepend=float(t0))
    # integral of the jumps between t_{i-1} and t_i: (1 + A_{i-1}) (1 - exp(-beta dt_i)) / beta
    exc = np.r_[0.0, (1 + A[:-1]) * -np.expm1(-beta * dt[1:])]
    return mu * dt + alpha / beta * exc


def ks_exp1(x) -> float:
    """Kolmogorov-Smirnov distance between the sample x and Exp(1)."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    F = -np.expm1(-x)
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - F), np.max(F - (i - 1) / n)))


def simulate(mu, alpha, beta, T, rng) -> np.ndarray:
    """Event times on [0, T] by Ogata thinning: propose at the current (falling) intensity, keep with lambda/bound."""
    out, t, exc = [], 0.0, 0.0  # exc = alpha * sum of decayed jumps at time t
    while True:
        bound = mu + exc  # the intensity only falls until the next event
        w = rng.exponential(1 / bound)
        t += w
        if t > T:
            return np.array(out)
        exc *= math.exp(-beta * w)
        if rng.random() * bound <= mu + exc:
            out.append(t)
            exc += alpha


def jitter_ms(ts_ms, rng) -> np.ndarray:
    """Millisecond timestamps to sorted seconds, each spread uniformly inside its millisecond.

    Many trades share a millisecond; a Hawkes likelihood needs distinct times (zero gaps give A_i jumps of exactly 1
    and infinite rates at fine kernels). The true order inside the millisecond is unknown, so a uniform position in
    [ts, ts + 1 ms) is the neutral guess; it cannot move an event into another millisecond, so the order between
    different milliseconds is kept. Fits with half-lives near 1 ms are not trustworthy on such data.
    """
    ts = np.asarray(ts_ms, dtype=np.int64)
    return np.sort((ts + rng.random(len(ts))) / 1000.0)


# ---- several time scales at once ----
# One exponential has one memory length. Real order flow excites itself on many scales at once (an order splits into
# fills within milliseconds, algos react within seconds, a cascade of stops runs for minutes); the kernel then looks
# like a power law, which a sum of exponentials at fixed, log-spaced decays approximates well (Bacry et al. 2015):
#     lambda(t) = mu + sum_k alpha_k sum_{t_i < t} exp(-beta_k (t - t_i)),   branching n = sum_k alpha_k / beta_k.
# With the betas fixed, EM is closed form: each event is an immigrant with probability mu / lambda_i, or the child of
# an earlier event through kernel k with probability alpha_k D_ik / lambda_i; then mu = (expected immigrants) / T and
# alpha_k = (expected children through k) / B_k, B_k = sum_j (1 - exp(-beta_k (t1 - t_j))) / beta_k. D does not depend
# on the parameters, so it is computed once and every iteration is a few vector operations.
SCALES = np.array([1000.0, 100.0, 10.0, 1.0, 0.1, 0.01])  # half-lives ~0.7 ms, 7 ms, 70 ms, 0.7 s, 7 s, 69 s


def fit_multi(t, t0=None, t1=None, betas=SCALES, iters: int = 5000, tol: float = 1e-9) -> dict:
    """Multi-scale exponential Hawkes by EM with fixed decays. Returns mu, alphas, betas, the branching ratio of each
    scale and in total, half-lives, loglik."""
    t, T = _window(t, t0, t1)  # times from t0, window length
    betas = np.asarray(betas, dtype=float)
    n = len(t)
    D = np.column_stack([decay_sums(b * t) for b in betas])  # n x K
    B = np.array([-np.expm1(-b * (T - t)).sum() / b for b in betas])
    mu, alpha = 0.5 * n / T, 0.5 * n / B / len(betas)
    ll_old = -np.inf
    for _ in range(iters):
        exc = D * alpha
        lam = mu + exc.sum(1)
        ll = np.log(lam).sum() - mu * T - alpha @ B
        if ll - ll_old < tol * abs(ll):
            break
        ll_old = ll
        mu = (mu / lam).sum() / T
        alpha = (exc / lam[:, None]).sum(0) / B
    nk = alpha / betas
    return {"mu": float(mu), "alphas": alpha.tolist(), "betas": betas.tolist(), "branching_by_scale": nk.tolist(),
            "branching": float(nk.sum()), "half_lives_s": (np.log(2) / betas).tolist(), "loglik": float(ll),
            "n_events": int(n), "duration_s": float(T)}


def intensity_multi(t, mu, alphas, betas, grid) -> np.ndarray:
    return mu + sum(intensity(t, 0.0, a, b, grid) for a, b in zip(alphas, betas))


def compensator_residuals_multi(t, mu, alphas, betas, t0) -> np.ndarray:
    """The compensator of a sum of kernels is the sum of their compensators."""
    t = np.asarray(t, dtype=float)
    r = compensator_residuals(t, mu, 0.0, 1.0, t0)
    for a, b in zip(alphas, betas):
        r = r + compensator_residuals(t, 0.0, a, b, t0)
    return r
