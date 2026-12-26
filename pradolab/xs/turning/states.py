"""Hidden bullish and bearish states, filtered day by day, on any market: five published versions (TG-76).

All answer 1 in the bullish state and -1 in the bearish one, from closes up to that day only. Every fit falls on a fixed number
of open days since the market's first one, and a year is 252 open days, for coins too (ours). They speak after `FIRST` = 3 years
unless said otherwise (ours; the papers waited 8 to 20 years, which young markets do not have).
"""
import functools
import math

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize
from scipy.special import expit, gammaln

from .. import phases
from ..turns import Method

YEAR, FIRST, WINDOW, MONTH = 252, 756, 3000, 21


# --- Dai, Zhang & Zhu: the probability of a bull market, and thresholds that weigh the trading costs --------------------

def thresholds(l1, l2, m1, m2, s, k: float = 0.001, rate: float = 0.0, n: int = 400) -> tuple[float, float]:
    """(ps, pb): sell when the probability falls to ps, buy when it rises to pb. Z(p), the worth of being invested over being
    flat, stays between log(1 - k) and log(1 + k); between the two its drift is zero (the paper's equation far from the end
    of its horizon, solved by primal-dual active sets instead of small time steps). Never sell: -1, never buy: 2."""
    p = np.linspace(0, 1, n + 1)
    a, b = 0.5 * ((m1 - m2) * p * (1 - p) / s) ** 2 * n * n, (l2 - (l1 + l2) * p) * n
    f = (m1 - m2) * p + m2 - s * s / 2 - rate
    up, down = a + np.maximum(b, 0), a + np.maximum(-b, 0)
    up[-1] = down[0] = 0.0
    lo, hi = math.log(1 - k), math.log(1 + k)
    where = np.sign(f)  # -1 at the lower bound, 1 at the upper one, 0 between them
    for _ in range(4 * n):  # the bounds move by about a step a round
        free = where == 0
        z = solve_banded((1, 1), [np.r_[0, np.where(free, -up, 0)[:-1]], np.where(free, up + down, 1),
                                  np.r_[np.where(free, -down, 0)[1:], 0]], np.select([where < 0, where > 0], [lo, hi], f))
        push = up * (np.r_[z[1:], 0] - z) + down * (np.r_[0, z[:-1]] - z) + f
        new = np.where(free, 1.0 * (z >= hi) - (z <= lo), np.where(where * push > 0, where, 0))
        if (new == where).all():
            break
        where = new
    low, high = np.flatnonzero(where < 0), np.flatnonzero(where > 0)
    return p[low[-1]] if len(low) else -1.0, p[high[0]] if len(high) else 2.0


def drifts(c, r) -> tuple[float, float, float, float] | None:
    """(l1, l2, m1, m2) from the bull and bear phases that had ended, and were known to have, by the last close: one over
    their length and their drift, a year. The mean of the phases of the first ten years, then a third of every newer one."""
    size = min(0.20 * r.std() * math.sqrt(YEAR) / 0.16, 0.40)
    dated, final = phases.swings(c, size, size)[1:]
    run, x, out = phases.episodes(dated), np.log1p(r), {}
    for j in range(run.max() + 1):
        rows = np.flatnonzero(run == j)
        years = len(rows) / YEAR
        new = np.array([years, x[rows].sum() / years + x[rows].var() * YEAR / 2])
        out.setdefault(dated[rows[0]], []).append((final[rows[-1]], new))
    if len(out) < 2:
        return None
    got = []
    for sign in (1.0, -1.0):
        early = [v for t, v in out[sign] if t < 10 * YEAR] or [out[sign][0][1]]
        length, drift = np.mean(early, axis=0)
        rate = 1 / length
        for years, m in [v for _, v in out[sign]][len(early):]:
            rate, drift = rate * 2 / 3 + 1 / years / 3, drift * 2 / 3 + m / 3
        got.append((rate, drift))
    return got[0][0], got[1][0], got[0][1], got[1][1]


def dai(c, r) -> np.ndarray:
    """The paper's version with shorts: trader A is long from pb down to ps, trader B, who sees the market upside down, short
    from 1 - qb up to 1 - qs; the answer is A less B (0 between them). Parameters once a year, volatility that of the last
    year, costs 0.1%. Ours: a phase is a move of 20% x the market's volatility so far / 16%, at most 40%; no interest rate,
    because r is less financing already; the probability starts at its long-run value."""
    out, p, a, b = np.full(len(r), np.nan), None, 0, 0
    x = np.log1p(r)
    for start in range(FIRST, len(r), YEAR):
        got = drifts(c[:start], r[:start])
        if got is None:
            continue
        (l1, l2, m1, m2), s = got, x[start - YEAR:start].std() * math.sqrt(YEAR)
        ps, pb = thresholds(l1, l2, m1, m2, s)
        qs, qb = thresholds(l2, l1, s * s - m2, s * s - m1, s)
        p = l2 / (l1 + l2) if p is None else p
        for t in range(start, min(start + YEAR, len(r))):
            w = (m1 - m2) * p * (1 - p) / (s * s)
            p = p + (l2 - (l1 + l2) * p - w * ((m1 - m2) * p + m2 - s * s / 2)) / YEAR + w * x[t]
            p = min(max(p, 0.0), 1.0)
            a = 1 if p >= pb else 0 if p <= ps else a
            b = 1 if 1 - p >= qb else 0 if 1 - p <= qs else b
            out[t] = a - b
    return out


# --- two normal states: a rolling fit, and one that learns every day --------------------------------------------------

def fit_two(x, seen) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean [2 x W], var [2 x W], switch [2 x W]) of a two-state normal hidden Markov model for each column of returns x
    [L x W] where `seen`, by EM. State 0 is the calm one. One start, the wildest 30% of the days in state 1 (ours, for ten
    random ones: starts with 10 and 50% end within 0.01 of the same likelihood in 97 windows of US stocks)."""
    size = np.where(seen, np.abs(x), np.nan)
    wild = size >= np.nanquantile(size, 0.7, axis=0)
    g = np.stack([seen & ~wild, seen & wild]).astype(float)
    mean, var, switch = _em(x, seen, np.zeros((2, x.shape[1])), (g * x * x).sum(axis=1) / g.sum(axis=1),
                            np.full((2, x.shape[1]), 0.03))
    order = np.argsort(var, axis=0)
    return tuple(np.take_along_axis(v, order, axis=0) for v in (mean, var, switch))


def _em(x, seen, mean, var, switch, rounds: int = 40):
    last = np.full(x.shape[1], -np.inf)
    for _ in range(rounds):
        f = np.where(seen, np.exp(-0.5 * (x - mean[:, None]) ** 2 / var[:, None]) / np.sqrt(var[:, None]), 1.0) + 1e-300
        a, scale = np.empty(f.shape), np.empty(x.shape)
        s01, s10 = switch
        p1 = s01 / (s01 + s10)
        p0 = 1 - p1
        for t in range(len(x)):
            u0, u1 = (p0 * (1 - s01) + p1 * s10) * f[0, t], (p0 * s01 + p1 * (1 - s10)) * f[1, t]
            scale[t] = s = u0 + u1
            a[0, t], a[1, t] = p0, p1 = u0 / s, u1 / s
        like = (np.log(scale) * seen).sum(axis=0)
        g, b0, b1 = np.empty(f.shape), np.ones(x.shape[1]), np.ones(x.shape[1])
        moved = np.zeros((2, x.shape[1]))
        for t in range(len(x) - 1, -1, -1):
            g[0, t], g[1, t] = a[0, t] * b0, a[1, t] * b1
            if t:
                e0, e1 = f[0, t] * b0 / scale[t], f[1, t] * b1 / scale[t]
                on = seen[t - 1]
                moved += a[0, t - 1] * s01 * e1 * on, a[1, t - 1] * s10 * e0 * on
                b0, b1 = (1 - s01) * e0 + s01 * e1, s10 * e0 + (1 - s10) * e1
        g *= seen
        total = g.sum(axis=1)
        mean = (g * x).sum(axis=1) / total
        var = np.maximum((g * (x - mean[:, None]) ** 2).sum(axis=1) / total, 1e-12)
        switch = np.clip(moved / np.maximum(total - g[:, -1], 1e-9), 1e-6, 0.5)
        if (like - last < 0.01).all():
            break
        last = like
    return mean, var, switch


def rolling(x, refit: int = MONTH, batch: int = 400) -> np.ndarray:
    """[T] the state at each close, 0 calm or 1 wild: the last one of the likeliest path (Viterbi) through the window."""
    out, starts = np.full(len(x), np.nan), np.arange(FIRST, len(x), refit)
    if not len(starts):  # a young market
        return out
    for some in np.array_split(starts, max(math.ceil(len(starts) / batch), 1)):
        rows = some + np.arange(-WINDOW, refit)[:, None]
        seen = (rows >= 0) & (rows < len(x))
        got = np.where(seen, x[np.clip(rows, 0, len(x) - 1)], 0.0)
        first = max(WINDOW - some[-1], 0)  # no market has a day before
        mean, var, switch = fit_two(got[first:WINDOW], seen[first:WINDOW])
        f = np.where(seen, -0.5 * (got - mean[:, None]) ** 2 / var[:, None] - 0.5 * np.log(var[:, None]), 0.0)
        (go01, go10), (stay0, stay1) = np.log(switch), np.log(1 - switch)
        v0, v1 = np.log(switch[1] / switch.sum(axis=0)), np.log(switch[0] / switch.sum(axis=0))
        for t in range(len(rows)):
            v0, v1 = np.maximum(v0 + stay0, v1 + go10) + f[0, t], np.maximum(v0 + go01, v1 + stay1) + f[1, t]
            on = seen[t] & (t >= WINDOW)
            out[rows[t, on]] = (v1 > v0)[on]
    return out


def hmm(c, r) -> np.ndarray:
    """The wild state is the bearish one, once it holds more than half of the last six days. Two normal states on the log
    returns of the last 3,000 days, as rebuilt by Shu, Yu & Mulvey (2024). Ours: fitted every 21 days instead of daily."""
    state = rolling(np.log1p(r))
    mean = np.convolve(np.nan_to_num(state), np.ones(6) / 6)[:len(state)]
    out = np.where(mean > 0.5, -1.0, 1.0)
    out[:FIRST + 5] = np.nan
    return out


def hmm_adaptive(c, r, first: int = 1000, keep: float = 0.998, sure: float = 0.92) -> np.ndarray:
    """The same model, fitted once on the first 1,000 days and then moved a little every day (memory 500 days). The state for
    tomorrow changes only when the other one has 92%. As in Nystrup's thesis (2014), but the daily step is the online EM of
    Nystrup, Boyd, Lindström & Madsen (2019) instead of a score step (ours)."""
    x, out = np.log1p(r), np.full(len(r), np.nan)
    if len(x) <= first:
        return out
    mean, var, switch = (v[:, 0].tolist() for v in fit_two(x[:first, None], np.ones((first, 1), dtype=bool)))
    p1 = switch[0] / sum(switch)
    part = [1 - p1, p1]
    pair = [[part[0] * (1 - switch[0]), part[0] * switch[0]], [part[1] * switch[1], part[1] * (1 - switch[1])]]
    s0, s1, s2 = part[:], [part[j] * mean[j] for j in (0, 1)], [part[j] * (var[j] + mean[j] ** 2) for j in (0, 1)]
    p, state = part[:], 1.0
    for t in range(len(x)):
        go = [[1 - switch[0], switch[0]], [switch[1], 1 - switch[1]]]
        like = [math.exp(max(-0.5 * (x[t] - mean[j]) ** 2 / var[j], -600)) / math.sqrt(var[j]) for j in (0, 1)]
        joint = [[p[i] * go[i][j] * like[j] for j in (0, 1)] for i in (0, 1)]
        total = sum(joint[0]) + sum(joint[1])
        p = [(joint[0][j] + joint[1][j]) / total for j in (0, 1)]
        if t >= first:
            for j in (0, 1):
                for i in (0, 1):
                    pair[i][j] = keep * pair[i][j] + (1 - keep) * joint[i][j] / total
                s0[j], s1[j], s2[j] = (keep * a + (1 - keep) * p[j] * x[t] ** n for n, a in enumerate((s0[j], s1[j], s2[j])))
                mean[j] = s1[j] / s0[j]
                var[j] = max(s2[j] / s0[j] - mean[j] ** 2, 1e-12)
            switch = [min(max(pair[0][1] / sum(pair[0]), 1e-6), 0.5), min(max(pair[1][0] / sum(pair[1]), 1e-6), 0.5)]
        wild = p[0] * switch[0] + p[1] * (1 - switch[1])
        if var[0] > var[1]:
            wild = 1 - wild
        state = -1.0 if wild > sure else 1.0 if wild < 1 - sure else state
        if t >= first:
            out[t] = state
    return out


# --- Dueker & Neely: spread, tails and drift each with their own two states -------------------------------------------

BITS = np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)])  # S1 (spread), S2 (tails), S3 of the 8 joint states
BANDS = np.array([0.0, 0.003, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1])  # in daily volatilities: 0.2 to 6 bp for a currency


def _unpack(q):
    """Rows of free numbers -> mean [B x 8], scale h [B x 8], degrees of freedom n [B x 8], chance to stay [B x 3 x 2]."""
    q = np.atleast_2d(q)
    mean = q[:, :1] + q[:, 1:4] @ BITS.T
    h = np.exp(np.where(BITS[:, 0], q[:, 4:5], q[:, 5:6]))
    n = 2.01 + np.exp(np.where(BITS[:, 1], q[:, 6:7], q[:, 7:8]))
    return mean, h, n, 0.5 + 0.4999 * expit(q[:, 8:14]).reshape(-1, 3, 2)


def _walk(q, y) -> tuple[np.ndarray, np.ndarray]:
    """(log likelihood [B], filtered probabilities [T x B x 8]) of the returns y for each row of parameters."""
    mean, h, n, stay = _unpack(q)
    step = np.ones((len(mean), 8, 8))
    for j in range(3):
        same = BITS[:, None, j] == BITS[None, :, j]
        s = stay[:, j][:, BITS[:, j]][:, :, None]
        step *= np.where(same, s, 1 - s)
    f = np.exp(gammaln((n + 1) / 2) - gammaln(n / 2) - 0.5 * np.log(math.pi * n * h)
               - 0.5 * (n + 1) * np.log1p((y[:, None, None] - mean) ** 2 / (n * h)))
    out, p = np.empty(f.shape), np.ones((len(mean), 1, 8)) / 8
    f, sums = f[:, :, None, :], np.empty((len(y), len(mean)))
    for t in range(len(y)):
        p = (p @ step) * f[t]
        s = p.sum(axis=2, keepdims=True)
        p /= s
        out[t], sums[t] = p[:, 0], s[:, 0, 0]
    return np.log(sums).sum(axis=0), out


@functools.lru_cache(100)  # the same first years come back with every new day
def fit_dueker(y: bytes) -> np.ndarray:
    """The 14 parameters for daily returns (as bytes) in volatilities: BFGS from the likeliest 3 of 200 random starts (ours)."""
    y, rng, k = np.frombuffer(y), np.random.default_rng(0), 200
    q = np.column_stack([rng.normal(0, 0.3, (k, 4)), rng.uniform(-3, 0, k), rng.uniform(-1, 1, k), rng.uniform(1, 4, k),
                         rng.uniform(-1, 2, k), rng.uniform(1, 5, (k, 6))])
    bumps = np.vstack([np.zeros(14), 1e-5 * np.eye(14)])

    def cost(v):
        got = -_walk(v + bumps, y)[0] / len(y)
        return got[0], (got[1:] - got[0]) / 1e-5
    found = [minimize(cost, v, jac=True, method="L-BFGS-B", bounds=[(-1, 1)] * 4 + [(-8, 4)] * 2 + [(-3, 6)] * 2 + [(-3, 9)] * 6,
                      options={"maxiter": 100}) for v in q[np.argsort(-_walk(q, y)[0])[:3]]]
    return min(found, key=lambda v: v.fun).x


def _ahead(q, p) -> np.ndarray:
    """[T] the mean of the expected returns of the next eight days, from the filtered probabilities p [T x 8]."""
    stay, out = _unpack(q)[3][0], np.full(len(p), q[0])
    for j in range(3):
        p1, (zero, one) = p @ BITS[:, j], stay[j]
        rest = (1 - zero) / (2 - zero - one)
        out += q[1 + j] * (rest + np.mean((zero + one - 1) ** np.arange(1, 9)) * (p1 - rest))
    return out


def _banded(a, f1, f2) -> np.ndarray:
    """[T x B] long until a < f1, short until a >= f2."""
    out, z = np.empty((len(a), len(f1))), np.where(a[0] >= (f1 + f2) / 2, 1.0, -1.0)
    for t in range(len(a)):
        out[t] = z = np.where(z > 0, np.where(a[t] >= f1, 1.0, -1.0), np.where(a[t] < f2, -1.0, 1.0))
    return out


def dueker(c, r) -> np.ndarray:
    """Long until the return expected over the next eight days falls under f1, short until it reaches f2; f1 < f2 made the
    most in the sample after 10 bp a trade. Estimated on the first 8 years and never again, as they did for four currencies;
    before that on the first 3 (ours). Ours too: the bands are tried in daily volatilities, returns go in without the
    interest difference where the panel has none."""
    out = np.full(len(r), np.nan)
    f = np.unique(np.r_[-BANDS, BANDS])
    f1, f2 = (v.ravel() for v in np.meshgrid(f, f))
    f1, f2 = f1[f1 < f2], f2[f1 < f2]
    for n, end in ((FIRST, 8 * YEAR), (8 * YEAR, len(r))):
        if len(r) <= n:
            break
        sd = r[:n].std()
        y = r[:end] / sd
        q = fit_dueker(y[:n].tobytes())
        a = _ahead(q, _walk(q, y)[1][:, 0])
        z = _banded(a[:n], f1, f2)
        net = (z[:-1] * r[1:n, None]).sum(axis=0) - 0.001 * (z[1:] != z[:-1]).sum(axis=0)
        k = int(np.argmax(net))
        out[n:end] = _banded(a, f1[k:k + 1], f2[k:k + 1])[n:, 0]
    return out


# --- the jump model whose penalty is chosen every month ---------------------------------------------------------------

PENALTIES = np.array([5.0, 15.0, 35.0, 70.0, 150.0])


def _paths(F, rows, mean, sd, centres, penalty, seen):
    """Least-cost paths of B problems side by side: (total cost [B], state [L x B], sum of the cost so far [L x B x 2])."""
    v, all_v = np.zeros((rows.shape[1], 2)), np.empty((*rows.shape, 2))
    for t in range(len(rows)):
        x = np.clip((F[rows[t]] - mean) / sd, -3, 3)
        loss = 0.5 * ((x[:, None] - centres) ** 2).sum(axis=2) * seen[t][:, None]
        all_v[t] = v = loss + np.minimum(v, v.min(axis=1, keepdims=True) + penalty[:, None])
    path, k, b = np.empty(rows.shape, dtype=np.int8), v.argmin(axis=1), np.arange(rows.shape[1])
    path[-1] = k
    for t in range(len(rows) - 2, -1, -1):
        w = all_v[t]
        path[t] = k = np.where(w[b, 1 - k] + penalty < w[b, k], 1 - k, k)
    return v.min(axis=1), path, all_v


def jump_states(r, penalties=PENALTIES, starts: int = 10, refit: int = phases.REFIT, batch: int = 60) -> np.ndarray:
    """[T x P] 1 or -1 as seen at each close for every penalty: two states of Shu's three features, centres fitted twice a
    year on the last 3,000 days, bullish = the state that earned more in them."""
    F, x = phases.jump_features(r), np.nan_to_num(r)
    F[:60] = 0  # until the slowest average means something; `seen` leaves them out
    out, dates = np.full((len(r), len(penalties)), np.nan), np.arange(FIRST - YEAR, len(r), refit)
    if not len(dates):
        return out
    for some in np.array_split(dates, max(math.ceil(len(dates) / batch), 1)):
        rng = [np.random.default_rng(int(d)) for d in some]
        rows = some + np.arange(-WINDOW, refit)[:, None]
        seen = (rows >= 60) & (rows < len(r))
        rows = np.clip(rows, 0, len(r) - 1)
        past = np.where(seen[:WINDOW, :, None], F[rows[:WINDOW]], np.nan)
        mean, sd = np.nanmean(past, axis=0), np.nanstd(past, axis=0)
        first = np.empty((len(some), starts, 2, 3))
        for i, g in enumerate(rng):  # k-means++ draws
            X = np.clip((past[:, i][seen[:WINDOW, i]] - mean[i]) / sd[i], -3, 3)
            for s in range(starts):
                a = X[g.integers(len(X))]
                d = ((X - a) ** 2).sum(axis=1)
                first[i, s] = a, X[g.choice(len(X), p=d / d.sum())]
        i, s, k = (v.ravel() for v in np.indices((len(some), starts, len(penalties))))
        centres, pen, last = first[i, s], penalties[k], np.full(len(i), np.inf)
        cost, live = np.empty(len(i)), np.arange(len(i))
        while len(live):
            j = i[live]
            got, path, _ = _paths(F, rows[:WINDOW, j], mean[j], sd[j], centres[live], pen[live], seen[:WINDOW, j])
            cost[live] = got
            better = last[live] - got > 1e-8
            last[live] = got
            live, path, j = live[better], path[:, better], j[better]
            for state in (0, 1):
                on = (path == state) & seen[:WINDOW, j]
                n = on.sum(axis=0)
                for f in range(3):
                    z = np.clip((F[rows[:WINDOW], f] - mean[:, f]) / sd[:, f], -3, 3)[:, j]
                    centres[live, state, f] = np.where(n > 0, (z * on).sum(axis=0) / np.maximum(n, 1), centres[live, state, f])
        best = cost.reshape(len(some), starts, -1).argmin(axis=1)
        ii, kk = (v.ravel() for v in np.indices((len(some), len(penalties))))
        centres = centres.reshape(len(some), starts, len(penalties), 2, 3)[ii, best.ravel(), kk]
        _, _, v = _paths(F, rows[:, ii], mean[ii], sd[ii], centres, penalties[kk], seen[:, ii])
        path = _paths(F, rows[:WINDOW, ii], mean[ii], sd[ii], centres, penalties[kk], seen[:WINDOW, ii])[1]
        earned = [(x[rows[:WINDOW, ii]] * (path == state) * seen[:WINDOW, ii]).sum(axis=0) for state in (0, 1)]
        bull = np.argmax(earned, axis=0)
        for t in range(WINDOW, len(rows)):
            on = seen[t, ii]
            out[rows[t, ii][on], kk[on]] = np.where(v[t].argmin(axis=1) == bull, 1.0, -1.0)[on]
    return out


def jump_cv(c, r) -> np.ndarray:
    """The jump model with the penalty that had the best net Sharpe ratio in the last 8 years, chosen every 21 days, one day
    of delay and 10 bp a side as in the paper. Ours: the penalties to choose from are those of their Table 3; a choice needs
    one year of live states, so the first fit has two years; the choice is made for the position that is taken here, long
    or short, not long or out."""
    state = jump_states(np.log1p(r))
    out, held = np.full(len(r), np.nan), np.nan_to_num(np.vstack([np.zeros((2, state.shape[1])), state[:-2]]))
    net = held * r[:, None] - 0.001 * np.abs(np.diff(held, axis=0, prepend=0))
    for start in range(FIRST, len(r), MONTH):
        past = net[max(FIRST - YEAR + 2, start - 8 * YEAR + 1):start + 1]
        k = int(np.argmax(past.mean(axis=0) / np.maximum(past.std(axis=0), 1e-12)))
        out[start:start + MONTH] = state[start:start + MONTH, k]
    return out


METHODS = {
    "dai": Method(dai, "Dai, Zhang & Zhu 2011"),
    "hmm": Method(hmm, "Bulla et al. 2011"),
    "hmm_adaptive": Method(hmm_adaptive, "Nystrup 2014"),
    "dueker": Method(dueker, "Dueker & Neely 2007"),
    "jump_cv": Method(jump_cv, "Shu, Yu & Mulvey 2024"),
}
