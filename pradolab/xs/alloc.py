"""Allocation across sectors: split the risk along a tree whose first level is the sector map, and compare it with
trees found in the data and with the usual rules (TG-51).

Every rule is long-only (weights add up to 1) and uses only the covariance of the last `lookback` days of daily
returns:
- `equal_weight` (1/N), `inverse_variance` (w ~ 1/sigma^2), `min_variance` (long-only minimum variance);
- `hrp`: López de Prado's Hierarchical Risk Parity on the tree found in the data (backtest/hrp.py);
- `sector_ivp` / `sector_erc`: the sector tree. Inside each sector, inverse variance (ivp) or equal risk
  contribution (erc); across sectors, equal risk contribution of the sector portfolios, so every sector carries the
  same share of the portfolio's variance however many coins it has;
- `cluster_ivp`: the same rule on clusters found in the data (average linkage on the correlation distance, cut
  into as many clusters as there are sectors): only the grouping differs from `sector_ivp`;
- `nco_sector` / `nco_cluster`: Nested Clustered Optimisation (López de Prado 2019): long-only minimum variance
  inside each group, then across the groups' portfolios.
Risk contribution of coin i: w_i (Sigma w)_i / w' Sigma w; they add up to 1, a sector's is the sum over its coins.

Walk-forward: weights are set on the first tradable day of every month (when the universe changes) from the days
before, then held and left to drift until the next month, through `lab.evaluate` (fees, slippage, funding). The
coins are the month's universe with a full window of returns; coins flat over the window (volatility under a tenth
of the median) get 0, as in backtest/hrp.py.
"""
from functools import partial

import numpy as np

from ..backtest.hrp import _live, hrp, linkage, min_variance_long

RULES = ("equal_weight", "inverse_variance", "min_variance", "hrp", "sector_ivp", "sector_erc", "cluster_ivp",
         "nco_sector", "nco_cluster")


def ivp(cov) -> np.ndarray:
    w = 1 / np.diag(cov)
    return w / w.sum()


def erc(cov, budget=None, iters: int = 10_000, tol: float = 1e-12) -> np.ndarray:
    """Long-only weights whose risk contributions w_i (Sigma w)_i / w' Sigma w equal `budget` (default 1/N), by
    cyclical coordinate descent (Griveau-Billion, Richard & Roncalli 2013)."""
    cov = np.asarray(cov, dtype=float)
    n = len(cov)
    b = np.full(n, 1 / n) if budget is None else np.asarray(budget, dtype=float)
    w = 1 / np.sqrt(np.diag(cov))
    w /= w.sum()
    for _ in range(iters):
        prev = w.copy()
        for i in range(n):
            sigma = np.sqrt(w @ cov @ w)
            c = cov[i] @ w - cov[i, i] * w[i]
            w[i] = (-c + np.sqrt(c * c + 4 * cov[i, i] * b[i] * sigma)) / (2 * cov[i, i])
        if np.abs(w - prev).max() < tol * w.max():
            break
    return w / w.sum()


def risk_contributions(w, cov) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    return w * (cov @ w) / (w @ cov @ w)


def clusters(cov, k: int) -> np.ndarray:
    """Labels of `k` clusters: average linkage on the correlation distance sqrt((1 - rho) / 2), cut at k."""
    sd = np.sqrt(np.diag(cov))
    d = np.sqrt(np.clip((1 - np.clip(cov / np.outer(sd, sd), -1, 1)) / 2, 0, None))
    n = len(cov)
    members = {i: [i] for i in range(n)}
    for m, (a, b, _, _) in enumerate(linkage(d, "average")[:n - k]):
        members[n + m] = members.pop(int(a)) + members.pop(int(b))
    labels = np.zeros(n, dtype=int)
    for g, mem in enumerate(members.values()):
        labels[mem] = g
    return labels


def _blocks(cov, labels, inner):
    """[N x G] matrix whose column g holds group g's inner weights (0 outside it)."""
    groups = [np.flatnonzero(np.asarray(labels) == g) for g in dict.fromkeys(labels)]
    b = np.zeros((len(cov), len(groups)))
    for g, idx in enumerate(groups):
        b[idx, g] = inner(cov[np.ix_(idx, idx)]) if len(idx) > 1 else 1.0
    return b


def tree_parity(cov, labels, inner: str = "ivp") -> np.ndarray:
    """Inside each group `inner` ("ivp" or "erc"), across groups equal risk contribution."""
    b = _blocks(cov, labels, ivp if inner == "ivp" else erc)
    return b @ erc(b.T @ cov @ b)


def nco(cov, labels) -> np.ndarray:
    """Long-only minimum variance inside each group, then across the groups' portfolios."""
    b = _blocks(cov, labels, min_variance_long)
    return b @ min_variance_long(b.T @ cov @ b)


def allocate(rule: str, cov, sectors) -> np.ndarray:
    n = len(cov)
    if rule == "equal_weight" or n == 1:
        return np.full(n, 1 / n)
    k = len(set(sectors))
    data = lambda: clusters(cov, min(k, n))  # noqa: E731
    w = {"inverse_variance": lambda: ivp(cov), "min_variance": lambda: min_variance_long(cov),
         "hrp": lambda: hrp(cov)[0], "sector_ivp": lambda: tree_parity(cov, sectors, "ivp"),
         "sector_erc": lambda: tree_parity(cov, sectors, "erc"), "cluster_ivp": lambda: tree_parity(cov, data()),
         "nco_sector": lambda: nco(cov, sectors), "nco_cluster": lambda: nco(cov, data())}[rule]()
    return w / w.sum()


def rebalance_rows(p) -> list[int]:
    """The first non-hole row of every month."""
    month = p.day.astype("datetime64[ms]").astype("datetime64[M]")
    out, seen = [], set()
    for t, m in enumerate(month):
        if m not in seen and not p.hole[t]:
            seen.add(m)
            out.append(t)
    return out


def weights(p, ctx, rule: str, lookback: int = 180) -> np.ndarray:
    """[T x N] monthly weights of `rule` (NaN rows between rebalances: hold). Each rebalance's coins, weights,
    sectors and risk contributions go to ctx[("alloc", rule, lookback)]."""
    r = ctx["r"]
    w = np.full(r.shape, np.nan)
    log = ctx.setdefault(("alloc", rule, lookback), [])
    for t in rebalance_rows(p):
        if t < lookback:
            continue
        win = r[t - lookback + 1:t + 1]
        idx = np.flatnonzero(p.universe[t] & np.isfinite(win).all(axis=0))
        w[t] = 0.0
        if len(idx) < 2:
            continue
        idx = idx[_live(win[:, idx])]
        cov = np.cov(win[:, idx], rowvar=False)
        sec = [p.sector[j] for j in idx]
        x = allocate(rule, cov, sec)
        w[t, idx] = x
        log.append({"row": t, "symbols": [p.symbols[j] for j in idx], "sector": sec, "weights": x,
                    "rc": risk_contributions(x, cov), "vol": float(np.sqrt(x @ cov @ x * 365))})
    return w


GRID = [("equal_weight", {"lookback": 180}, partial(weights, rule="equal_weight"))] + \
       [(rule, {"lookback": lb}, partial(weights, rule=rule)) for lb in (90, 180) for rule in RULES[1:]]


def sector_summary(log: list[dict]) -> dict:
    """Mean weight and mean risk contribution per sector over the rebalances, and the effective number of sectors
    by risk (1 / sum of squared sector risk shares: 10 sectors with equal risk give 10)."""
    sectors = sorted({s for e in log for s in e["sector"]})
    wt, rc, eff = {s: [] for s in sectors}, {s: [] for s in sectors}, []
    for e in log:
        sec = np.array(e["sector"])
        share = {s: float(e["rc"][sec == s].sum()) for s in sectors}
        for s in sectors:
            wt[s].append(float(e["weights"][sec == s].sum()))
            rc[s].append(share[s])
        eff.append(1 / sum(v * v for v in share.values()))
    return {"weight": {s: float(np.mean(v)) for s, v in wt.items()},
            "risk": {s: float(np.mean(v)) for s, v in rc.items()}, "effective_sectors": float(np.mean(eff)),
            "ex_ante_vol": float(np.mean([e["vol"] for e in log]))}
