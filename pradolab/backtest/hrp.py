"""Hierarchical Risk Parity (López de Prado, AFML ch. 16) against equal weight, inverse volatility and mean-variance,
walk-forward on the cross-sectional panel through the multi-leg engine.

HRP from a covariance matrix, in three steps:
1. Tree clustering: correlation distance d_ij = sqrt((1 - rho_ij) / 2), then the Euclidean distance between the
   columns of d (two assets are close when they are close to the same others), then single linkage. The linkage
   matrix has scipy's format: row k merges clusters a < b at height h into cluster N + k of `size` assets.
2. Quasi-diagonalisation: the leaves in dendrogram order, so similar assets sit next to each other and the reordered
   covariance matrix has its large values near the diagonal.
3. Recursive bisection: from the root down, each cluster's weight is split between its two children by inverse
   variance, alpha = 1 - V_left / (V_left + V_right), where V is the variance of the child's own inverse-variance
   portfolio. AFML halves the sorted list by position; here each split follows the tree (the children of the
   merge), so a block of three near-duplicates is one child and not cut in two.
No matrix is inverted, so a noisy or near-singular covariance does not blow up the weights.

The rivals: `equal_weight` (1/N), `inverse_vol` (1/sigma), `min_variance_long` (long-only minimum variance, the
rival AFML uses), `min_variance` (Sigma^-1 1) and `mean_variance` (the Markowitz tangency portfolio Sigma^-1 mu,
from the same window's mean returns). The last two are unconstrained (a negative weight is a short, so they can hedge
the market and are not like-for-like with the long-only rules) and use the pseudo-inverse. Every rule is scaled to
gross 1 (sum |w| = 1, 1x margin).

Walk-forward as in statarb.py: folds of `formation_days` then `trading_days`, anchored at the first bar's UTC
midnight. A fold's universe (`statarb.tradable`) and its weights come only from rows before its first trading row;
the covariance uses the last `lookback_days` of formation (rows where every universe symbol has a return, so gap
rows are left out). The weights are held through the fold (quantities fixed, weights drift with prices unless
`rebalance` is set) and the engine fills them on the next bar, fees, slippage and funding included.

Overfitting: every (rule, lookback) is one trial (equal weight has no lookback: one trial), deflated together and
fed to PBO, like statarb's trials. The report also runs every trial without fees and slippage. Out-of-sample
volatility (`vol`, annualised) is the number HRP claims to improve; returns of long-only books over a few weeks
mostly follow the market.

python -m pradolab.backtest.hrp --root E:\\tgdata --start 2026-10-07 --end 2026-10-18 --top 40
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np

from .data import DAY_MS
from .engine import MARGINS, log_returns
from .multileg import backtest_legs
from .overfit import deflate_all, pbo
from .statarb import _returns, _stamp, fill_prices, load_days, tradable, walk_forward

METHODS = ("hrp", "equal_weight", "inverse_vol", "min_variance_long", "min_variance", "mean_variance")


def linkage(d, method: str = "single") -> np.ndarray:
    """Single (or "average") linkage of the N x N distance matrix `d`: an (N - 1) x 4 matrix in scipy's format."""
    d = np.array(d, dtype=float)
    n = len(d)
    np.fill_diagonal(d, np.inf)
    ids, size, active, out = list(range(n)), [1] * n, list(range(n)), []
    for k in range(n - 1):
        sub = d[np.ix_(active, active)]
        i, j = divmod(int(np.argmin(sub)), len(active))
        a, b = active[i], active[j]
        out.append([min(ids[a], ids[b]), max(ids[a], ids[b]), sub[i, j], size[a] + size[b]])
        if method == "single":  # the closest member
            d[a] = d[:, a] = np.minimum(d[a], d[b])
        else:  # average: the mean distance over all member pairs
            d[a] = d[:, a] = (size[a] * d[a] + size[b] * d[b]) / (size[a] + size[b])
        d[a, a] = np.inf
        ids[a], size[a] = n + k, size[a] + size[b]
        active.remove(b)
    return np.array(out, dtype=float).reshape(-1, 4)


def _ivp_var(cov, idx) -> float:
    """Variance of the inverse-variance portfolio of the assets `idx`."""
    c = cov[np.ix_(idx, idx)]
    w = 1 / np.diag(c)
    w /= w.sum()
    return float(w @ c @ w)


def hrp(cov) -> tuple[np.ndarray, np.ndarray, list]:
    """(weights summing to 1, linkage matrix, quasi-diagonal leaf order) of the covariance matrix `cov`."""
    cov = np.asarray(cov, dtype=float)
    n = len(cov)
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sd, sd), -1, 1)
    d = np.sqrt(np.clip((1 - corr) / 2, 0, None))
    link = linkage(np.sqrt(((d[:, None, :] - d[None, :, :]) ** 2).sum(axis=-1)))
    members = [[i] for i in range(n)]
    for a, b, _, _ in link:
        members.append(members[int(a)] + members[int(b)])
    w, stack = np.zeros(n), [(len(members) - 1, 1.0)]
    while stack:
        node, share = stack.pop()
        if node < n:
            w[node] = share
            continue
        left, right = (int(x) for x in link[node - n, :2])
        vl, vr = _ivp_var(cov, members[left]), _ivp_var(cov, members[right])
        alpha = 1 - vl / (vl + vr)
        stack += [(left, share * alpha), (right, share * (1 - alpha))]
    return w, link, members[-1]


def _simplex(v) -> np.ndarray:
    """Euclidean projection onto {w >= 0, sum w = 1}."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    k = np.flatnonzero(u - css / np.arange(1, len(v) + 1) > 0)[-1]
    return np.maximum(v - css[k] / (k + 1), 0)


def min_variance_long(cov, iters: int = 3000) -> np.ndarray:
    """argmin w' cov w over the simplex, by accelerated projected gradient (FISTA)."""
    n = len(cov)
    step = 1 / np.linalg.eigvalsh(cov)[-1]  # 1 / Lipschitz constant of the gradient cov w of w' cov w / 2
    w = y = np.full(n, 1 / n)
    k = 1.0
    for _ in range(iters):
        w_next = _simplex(y - step * cov @ y)
        k_next = (1 + math.sqrt(1 + 4 * k * k)) / 2
        y, w, k = w_next + (k - 1) / k_next * (w_next - w), w_next, k_next
    return w


def portfolio(method: str, r) -> np.ndarray:
    """Weights (sum |w| = 1) of the rule `method` from the T x N returns `r` (rows with a NaN are left out). Columns
    whose volatility here is under 1/10 of the median one get 0: `tradable` checks the whole formation window, but a
    TradFi perp can be flat over a shorter lookback (market closed), and a flat column would take all the weight."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r).all(axis=1)]
    out = np.zeros(r.shape[1])
    if len(r) < 3:
        return out
    live = _live(r)
    if live.any():
        out[live] = _rule(method, r[:, live])
    return out


def _live(r) -> np.ndarray:
    """Columns of complete-row returns `r` whose volatility is >= 1/10 of the median one (as statarb.tradable, on
    this window): a market closed here is not a diversifier."""
    sd = r.std(axis=0)
    return sd > 0.1 * np.median(sd)


def _rule(method: str, r) -> np.ndarray:
    n = r.shape[1]
    if method == "equal_weight" or n == 1:
        return np.full(n, 1 / n)
    cov = np.cov(r, rowvar=False)
    w = {"hrp": lambda: hrp(cov)[0], "inverse_vol": lambda: 1 / np.sqrt(np.diag(cov)),
         "min_variance_long": lambda: min_variance_long(cov), "min_variance": lambda: np.linalg.pinv(cov) @ np.ones(n),
         "mean_variance": lambda: np.linalg.pinv(cov) @ r.mean(axis=0)}[method]()
    s = np.abs(w).sum()
    return w / s if s > 0 else np.zeros(n)


def fold_window(t, logp, r_all, a: int, b: int, lookback_days: float):
    """(universe mask, its returns over the last `lookback_days` of formation [a, b)); only rows before b."""
    ok = tradable(logp, a, b, r_all)
    s = max(a, int(np.searchsorted(t, t[b - 1] - lookback_days * DAY_MS)))
    return ok, r_all[s + 1:b][:, ok]


def method_weights(method: str, t, price, folds, lookback_days: float, returns=None) -> np.ndarray:
    """[T x N] targets of `method`, re-estimated at the start of each fold and held through its trading rows."""
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.log(np.asarray(price, dtype=float))
    r_all, w = _returns(logp, returns), np.zeros(logp.shape)
    for a, b, c in folds:
        ok, r = fold_window(t, logp, r_all, a, b, lookback_days)
        if ok.any():
            w[b:c, ok] = portfolio(method, r)
    return w


def compare(t, symbols, price, *, formation_days: float = 3, trading_days: float = 1, lookbacks=(1, 3),
            returns=None, fill_price=None, markets=None, **cost) -> dict:
    """Every (rule, lookback) walk-forward through `backtest_legs` (`cost`: its fee, slippage, capital, leverage,
    margin and rebalance options), with DSR and PBO over the trials and, per fold, the HRP tree and every rule's
    weights at the longest lookback (for the UI)."""
    t, symbols, price = np.asarray(t), list(symbols), np.asarray(price, dtype=float)
    if max(lookbacks) > formation_days:
        raise ValueError("a lookback cannot be longer than the formation window")
    folds = walk_forward(t, formation_days, trading_days)
    if not folds:
        raise ValueError("the panel is shorter than one formation window")
    start = folds[0][1]
    span_t, span_price = t[start:], price[start:]
    span_fill = None if fill_price is None else np.asarray(fill_price, dtype=float)[start:]
    no_fees = {**cost, "fee_bps": 0.0, "slippage_bps": 0.0}
    runs = []
    for method, lb in [("equal_weight", None)] + [(m, lb) for lb in lookbacks for m in METHODS if m != "equal_weight"]:
        w = method_weights(method, t, price, folds, lb or formation_days, returns)[start:]
        w[-2:] = 0  # flat at the end: the exits pay their fees and slippage
        res, gross = (backtest_legs(span_t, symbols, span_price, w, markets=markets, fill_price=span_fill, **c)
                      for c in (cost, no_fees))
        r = log_returns(res.equity)
        per_year = len(r) / (res.metrics["days"] / 365.25) if res.metrics.get("days") else math.nan
        m = {"method": method, "lookback_days": lb, **res.metrics, "sharpe_gross": gross.metrics["sharpe"],
             "vol": float(r.std(ddof=1) * math.sqrt(per_year)) if len(r) > 1 else math.nan}
        runs.append((m, r, log_returns(gross.equity)))
    returns_m, gross_m = (np.column_stack([x[i] for x in runs]) for i in (1, 2))
    trials = [m for m, _, _ in runs]
    for m, d, dg in zip(trials, deflate_all(returns_m), deflate_all(gross_m)):
        m["dsr"], m["dsr_gross"] = float(d), float(dg)

    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.log(price)
    r_all, detail = _returns(logp, returns), []
    for a, b, c in folds:
        ok, r = fold_window(t, logp, r_all, a, b, max(lookbacks))
        item = {"day": datetime.fromtimestamp(int(t[b]) / 1000, timezone.utc).strftime("%Y-%m-%d"),
                "rows": [a, b, c], "symbols": [s for s, k in zip(symbols, ok) if k]}
        rc = r[np.isfinite(r).all(axis=1)]
        live = _live(rc) if len(rc) > 2 else np.zeros(rc.shape[1], dtype=bool)
        if live.sum() > 1:
            item["flat"] = [s for s, k in zip(item["symbols"], live) if not k]
            item["symbols"] = [s for s, k in zip(item["symbols"], live) if k]
            w, link, order = hrp(np.cov(rc[:, live], rowvar=False))
            item["hrp"] = {"weights": w.tolist(), "link": link.tolist(), "order": order}
            item["weights"] = {m: portfolio(m, r)[live].tolist() for m in METHODS}
        detail.append(item)
    return {"folds": folds, "start_row": start, "n_trials": len(trials), "trials": trials, "returns": returns_m,
            "returns_gross": gross_m, "pbo": pbo(returns_m), "pbo_gross": pbo(gross_m), "folds_detail": detail}


COLS = ["total_return", "return_before_costs", "vol", "sharpe", "dsr", "dsr_gross", "max_drawdown", "turnover",
        "fees", "funding"]


def label(m: dict) -> str:
    return m["method"] + ("" if m["lookback_days"] is None else f" {m['lookback_days']:g}d")


def print_report(rep: dict, fmt):
    rows = sorted(rep["trials"], key=lambda m: m["vol"] if math.isfinite(m["vol"]) else math.inf)
    width = {c: max(10, len(c) + 2) for c in COLS}
    cell = lambda c, m: f"{m['vol'] * 100:.1f}%" if c == "vol" else fmt("dsr" if c == "dsr_gross" else c, m.get(c, math.nan))  # noqa: E731
    print(f"\n{'rule (sorted by out-of-sample vol)':<36}" + "".join(f"{c:>{width[c]}}" for c in COLS))
    for m in rows:
        print(f"{label(m):<36}" + "".join(f"{cell(c, m):>{width[c]}}" for c in COLS))
    print(f"\noverfitting: {rep['n_trials']} trials; best DSR {fmt('dsr', max(m['dsr'] for m in rows))}, "
          f"PBO {fmt('pbo', rep['pbo'])}; before fees and slippage: best DSR "
          f"{fmt('dsr', max(m['dsr_gross'] for m in rows))}, PBO {fmt('pbo', rep['pbo_gross'])}")


def save(rep: dict, out: str, t, symbols, args: dict):
    os.makedirs(out, exist_ok=True)
    clean = lambda v: None if isinstance(v, float) and not math.isfinite(v) else v  # noqa: E731
    trials = [{k: clean(v) for k, v in m.items()} for m in rep["trials"]]
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"args": args, "symbols": symbols, "folds": rep["folds"], "n_trials": rep["n_trials"],
                   "pbo": clean(rep["pbo"]), "pbo_gross": clean(rep["pbo_gross"]), "trials": trials,
                   "folds_detail": rep["folds_detail"]}, f, indent=1)
    keys = list(dict.fromkeys(k for r in trials for k in r))
    with open(os.path.join(out, "trials.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(keys)
        wr.writerows([r.get(k) for k in keys] for r in trials)
    np.savez_compressed(os.path.join(out, "returns.npz"), returns=rep["returns"], returns_gross=rep["returns_gross"],
                        t=np.asarray(t)[rep["start_row"] + 1:], trials=np.array([label(m) for m in rep["trials"]]))


def list_runs(root) -> list[dict]:
    """Saved runs under ROOT/ml/hrp, newest first: {id, ...their args}."""
    base = os.path.join(root, "ml", "hrp")
    out = []
    for name in sorted(os.listdir(base), reverse=True) if os.path.isdir(base) else ():
        path = os.path.join(base, name, "report.json")
        if os.path.isfile(path):
            out.append({"id": name, "mtime": os.path.getmtime(path)})
    return sorted(out, key=lambda r: -r["mtime"])


def load_run(root, run_id: str) -> dict:
    if not run_id or not all(ch.isalnum() or ch in "-_" for ch in run_id):
        raise ValueError(f"bad run id {run_id!r}")
    path = os.path.join(root, "ml", "hrp", run_id, "report.json")
    if not os.path.isfile(path):
        raise ValueError(f"no HRP run {run_id!r}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    from ..replay.__main__ import parse_ts
    from .__main__ import fmt
    from .market import load_markets
    p = argparse.ArgumentParser(prog="pradolab.backtest.hrp")
    p.add_argument("--root", required=True)
    p.add_argument("--exchange", default="binance_futures")
    p.add_argument("--start", required=True, help="UTC day; its universe and clock size are taken from this day")
    p.add_argument("--end", required=True, help="UTC time, exclusive")
    p.add_argument("--top", type=int, default=40)
    p.add_argument("--bars-per-day", type=float, default=1000.0, help="panel clock, sized on the first day")
    p.add_argument("--every", type=int, default=5, help="trade on every k-th panel bar")
    p.add_argument("--max-fill-delay", type=float, default=60.0,
                   help="seconds: a fill is the first trade after the decision's close if it comes this soon")
    p.add_argument("--exclude", default="", help="comma list of symbols to drop from the panel (e.g. TradFi perps)")
    p.add_argument("--formation-days", type=float, default=3.0)
    p.add_argument("--trading-days", type=float, default=1.0)
    p.add_argument("--lookbacks", default="1,3", help="covariance windows in days, comma list (<= formation)")
    p.add_argument("--fee-bps", type=float, default=5.0)
    p.add_argument("--slippage-bps", type=float, default=1.0)
    p.add_argument("--leverage", type=float, default=1.0)
    p.add_argument("--margin", default="cross", choices=MARGINS)
    p.add_argument("--capital", type=float, default=10_000.0)
    p.add_argument("--no-funding", action="store_true")
    p.add_argument("--rebalance", type=float, help="also resize the legs when one drifts this far from its weight")
    p.add_argument("--out", help="result folder (default ROOT/ml/hrp/run-START-END)")
    args = p.parse_args()
    sys.stdout.reconfigure(errors="replace")
    if args.formation_days < 1:  # the universe and clock come from the first day: it must be formation only
        p.error("--formation-days must be >= 1")

    start, end = parse_ts(args.start), parse_ts(args.end)
    start -= start % DAY_MS
    panel = load_days(args.root, args.exchange, start, end, args.top, args.bars_per_day,
                      os.path.join(args.root, "ml", "hrp", "panel")).every(args.every)
    drop = {x.strip().upper() for x in args.exclude.split(",") if x.strip()}
    if drop:
        keep = [j for j, s in enumerate(panel.symbols) if s not in drop]
        panel = replace(panel, symbols=[panel.symbols[j] for j in keep], price=panel.price[:, keep],
                        staleness=panel.staleness[:, keep], next_price=panel.next_price[:, keep],
                        next_ts=panel.next_ts[:, keep])
    t, symbols, price = panel.t_close, panel.symbols, panel.price
    print(f"{len(t):,} bars x {len(symbols)} symbols, {int(panel.gap.sum())} gap row(s)")
    markets = load_markets(args.root, args.exchange, symbols, int(t[0]), int(t[-1]), funding=not args.no_funding)
    t0 = time.perf_counter()
    try:
        rep = compare(t, symbols, price, formation_days=args.formation_days, trading_days=args.trading_days,
                      lookbacks=tuple(float(x) for x in args.lookbacks.split(",")), returns=panel.returns,
                      fill_price=fill_prices(panel, args.max_fill_delay * 1000), markets=markets,
                      fee_bps=args.fee_bps, slippage_bps=args.slippage_bps, capital=args.capital,
                      leverage=args.leverage, margin=args.margin, rebalance=args.rebalance)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    print(f"{len(rep['folds'])} folds, trading from {datetime.fromtimestamp(t[rep['start_row']] / 1000, timezone.utc):%Y-%m-%d}; "
          f"{rep['n_trials']} trials in {time.perf_counter() - t0:.0f} s; funding "
          f"{'included' if all(m.funding_known for m in markets.values()) else 'not available, left out'}")
    print_report(rep, fmt)
    out = args.out or os.path.join(args.root, "ml", "hrp", f"run-{_stamp(start)}-{_stamp(end)}" + ("-ex" if drop else ""))
    save(rep, out, t, symbols, vars(args))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
