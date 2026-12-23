"""Exponential ACD(1,1) (Engle & Russell 1998): the GARCH of the time between trades.

Short gaps between trades cluster, like large returns do. ACD models the gap x_i as its expected size psi_i times
pure noise:
  x_i = psi_i * eps_i,   eps_i ~ Exp(1) iid (mean 1),
  psi_i = omega + a * x_{i-1} + b * psi_{i-1}.
a is how much the last gap moves the next expectation (reaction), b how long that expectation lingers (memory);
a + b is the persistence and must stay below 1 for a finite long-run mean omega / (1 - a - b). A shock fades by a
factor a + b per trade.

Fit: maximise the exponential log-likelihood l = -sum_i (log psi_i + x_i / psi_i) with a small Nelder-Mead on
unconstrained parameters (omega = exp(u0) > 0, a + b = logistic(u1) in (0, 1), a / (a + b) = logistic(u2)), so every
step is a valid model. The gaps are divided by their mean first (the fit is scale-free) and omega is scaled back.
psi_0 is set to the sample mean.

Real gaps also follow the clock (short at the US open, long at night). That deterministic part should be divided out
first, x_i / phi(t_i) with phi the intraday profile of the mean gap, or the fit mistakes the daily pattern for
clustering; pass it as `scale`. Zero gaps (trades in the same millisecond) are dropped: log psi and x / psi are fine
at zero, but they belong to one aggressive order split into fills, not to separate arrivals (Engle & Russell
merge them the same way).

The psi recursion is a linear filter; unrolled, psi_i = b^i psi_0 + omega (1 - b^i) / (1 - b) + a sum_{j<i} b^{i-1-j}
x_j, and the sum is the same decayed running sum as the Hawkes A_i (hawkes.decay_sums, a running log-sum-exp), so one
likelihood costs a few vector passes and no per-trade Python loop.
"""
import math

import numpy as np

from .hawkes import decay_sums


def _psi(x, omega, a, b, psi0):
    c = -math.log(max(b, 1e-300))
    i = np.arange(len(x))
    bi = np.exp(-c * i)
    E = np.zeros(len(x))
    E[1:] = (decay_sums(c * i, np.log(x)) + x)[:-1]  # sum_{j<=i-1} b^{i-1-j} x_j
    geo = i if b == 1 else -np.expm1(-c * i) / (1 - b)
    return bi * psi0 + omega * geo + a * E


def _params(u):
    p = 1 / (1 + math.exp(-u[1]))
    s = 1 / (1 + math.exp(-u[2]))
    return math.exp(u[0]), p * s, p * (1 - s)


def _nelder_mead(f, x0, step=0.5, iters=600, tol=1e-10):
    """Minimise f by reflecting, expanding and shrinking a simplex of len(x0) + 1 points (no derivatives)."""
    pts = [np.asarray(x0, dtype=float)]
    for k in range(len(x0)):
        p = pts[0].copy()
        p[k] += step
        pts.append(p)
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) <= tol * (abs(vals[0]) + 1e-12):
            break
        mid = np.mean(pts[:-1], axis=0)
        r = mid + (mid - pts[-1])
        fr = f(r)
        if fr < vals[0]:
            e = mid + 2 * (mid - pts[-1])
            fe = f(e)
            pts[-1], vals[-1] = (e, fe) if fe < fr else (r, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = r, fr
        else:
            cpt = mid + 0.5 * (pts[-1] - mid)
            fcp = f(cpt)
            if fcp < vals[-1]:
                pts[-1], vals[-1] = cpt, fcp
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    k = int(np.argmin(vals))
    return pts[k], vals[k]


def fit(x, scale=None) -> dict:
    """Maximum-likelihood exponential ACD(1,1) on the gaps x (divided by `scale` first, zero gaps dropped)."""
    x = np.asarray(x, dtype=float)
    if scale is not None:
        x = x / np.asarray(scale, dtype=float)
    x = x[x > 0]
    if len(x) < 10 or not np.all(np.isfinite(x)):
        raise ValueError("need at least 10 positive finite durations")
    m = x.mean()
    z = x / m

    def nll(u):
        omega, a, b = _params(u)
        psi = _psi(z, omega, a, b, 1.0)
        return float(np.sum(np.log(psi) + z / psi))

    u, v = _nelder_mead(nll, [math.log(0.1), math.log(0.9 / 0.1), math.log(0.1 / 0.9)])
    omega, a, b = _params(u)
    return {"omega": float(omega * m), "a": a, "b": b, "persistence": a + b, "mean_duration": float(m),
            "loglik": float(-v - len(z) * math.log(m)), "n": len(z)}


def simulate(omega, a, b, n, rng) -> np.ndarray:
    """n gaps from the model, started at the long-run mean and with 500 burn-in draws discarded."""
    eps = rng.exponential(1.0, n + 500)
    out = np.empty(n + 500)
    psi = omega / (1 - a - b)
    x = psi
    for i in range(n + 500):
        psi = omega + a * x + b * psi
        x = psi * eps[i]
        out[i] = x
    return out[500:]
