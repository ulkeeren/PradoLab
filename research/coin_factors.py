r"""How much of what our coin strategies earn is pay for three known factors, and how much is alpha? (TG-106)

    python -m research.coin_factors --root E:\tgdata --panel E:\tgdata\xs\panel-2020-01-01-2026-12-15-top50-map1.npz
        --runs E:\tgdata\xs\runs\joint5511-tg73-2021-01-01-2026-12-15 --out E:\tgdata\xs\runs\alpha-tg106 [--luck 500]

The factors are those of Liu, Tsyvinski and Wu, "Common Risk Factors in Cryptocurrency" (2022; read as NBER paper 25882): the market, small minus big,
and winners minus losers of the last three weeks, each week anew, the thirds cut at 30% and 70%. Theirs are weighted by market value over 1,707 coins above
1 million dollars, 2014-2018, without any cost, and a weekly book of the smallest coins cannot be had at those prices; they chose three
weeks because it paid most in their own data. Ours, from the 50 coins that could be traded at the time:
- size and weights by the dollars traded in the last 30 days: market values are not among our data. In the paper the two sort alike.
- perpetuals, so a short costs its funding and not a loan; filled an hour after the close; costs as in xs/lab.py, for the `after costs` line.
`alpha` is what is left of a strategy's daily return after its beta to each factor, with Newey-West errors. The factors are taken before costs, as the paper
does, which is hard on the strategies; `cheap` takes them after costs, as what one could have bought instead.
Fixed before the first run: all stored trials, the alpha's p one-sided, believed at a false discovery rate of 10%.

Then the factors nobody names: IPCA (Kelly, Pruitt and Su, "Characteristics are covariances", 2019; read as NBER paper 24540). A coin's betas follow from what
it looks like (`traits`), the factors from the returns. The paper's Sharpe ratios of 2.6 and more are before costs, and it says itself that the turnover is high.
Six trials, fixed before the first run: 1, 2 or 3 factors, with and without an alpha of the traits' own; out of sample from 2021 on, refit every 13 weeks.
A trial passes with p_adj < 5% in the SPA test over the six, after costs.
"""
import argparse
import json
import os
from statistics import NormalDist

import numpy as np

from pradolab.backtest.compare import discoveries
from pradolab.backtest.reality import reality_check
from pradolab.record.store import atomic_write
from pradolab.xs import lab, ohlcv
from pradolab.xs.panel import DailyPanel

NAMES, WEEK, CUT, LAG = ("market", "size", "momentum"), 7, 0.3, 10


def side(score, weight, ok, top: bool) -> np.ndarray:
    """The third with the highest (lowest) score, weighted by `weight`, sum 1."""
    k = np.flatnonzero(ok & np.isfinite(score + weight))
    k = k[np.argsort(score[k], kind="stable")]
    n, out = max(int(CUT * len(k)), 1), np.zeros(len(score))
    k = k[-n:] if top else k[:n]
    out[k] = weight[k] / weight[k].sum()
    return out


def books(p, dollars) -> dict[str, np.ndarray]:
    """{factor: [T x N] weights}, new every WEEK days, NaN between; the losing sides of `size` and `momentum` are below zero."""
    traded = np.full(dollars.shape, np.nan)
    d = np.nan_to_num(dollars)
    traded[29:] = np.lib.stride_tricks.sliding_window_view(d, 30, axis=0).mean(axis=2)
    traded = np.where(traded > 0, traded, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        past = np.vstack([np.full((21, p.close.shape[1]), np.nan), np.log(p.close[21:] / p.close[:-21])])
    out = {n: np.zeros(p.close.shape) for n in NAMES}
    for t in range(0, len(p.day), WEEK):
        ok = p.universe[t] & np.isfinite(traded[t])
        if ok.sum() < 10:
            continue
        out["market"][t] = np.where(ok, traded[t], 0) / traded[t][ok].sum()
        out["size"][t] = side(-traded[t], traded[t], ok, True) - side(-traded[t], traded[t], ok, False)
        out["momentum"][t] = side(past[t], traded[t], ok, True) - side(past[t], traded[t], ok, False)
    return {n: lab.every(w, WEEK) for n, w in out.items()}


def earned(p, w, start: int, R) -> dict:
    """The factor's daily returns: its long side less its short side, each a book of its own, as in the paper. In one account of both, a loser
    that doubles in a day can end it, and a factor does not end."""
    long, short = (lab.evaluate(p, np.where(np.isnan(w), np.nan, np.maximum(s * w, 0)), start=start, R=R) for s in (1, -1))
    before = long["before_costs"] - short["before_costs"]
    return {"day": long["day"], "before_costs": before, "net": before - long["fees"] - short["fees"]}


def regress(Y, F, lag: int = LAG) -> dict:
    """Of each column of Y on the factors: yearly alpha, its t (Newey-West), the betas and the share explained."""
    X = np.column_stack([np.ones(len(F)), F])
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ Y
    e = Y - X @ b
    pull = (X @ inv[0])[:, None] * e  # each day's pull on alpha
    var = (pull ** 2).sum(axis=0) + 2 * sum((1 - k / (lag + 1)) * (pull[k:] * pull[:-k]).sum(axis=0) for k in range(1, lag + 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"alpha": b[0] * lab.YEAR, "t": b[0] / np.sqrt(var), "beta": b[1:], "r2": 1 - e.var(axis=0) / Y.var(axis=0)}


# --- the latent factors -----------------------------------------------------------------------------------------------------

def traits(p, o) -> tuple[np.ndarray, list[str]]:
    """[T x N x L] what is known of a coin at the close, each ranked against the other coins that could be held, from -0.5 to 0.5."""
    r = lab.signal_returns(p)
    zero = np.nan_to_num(r)
    total, log = np.cumsum(zero, axis=0), np.log(p.close)
    last = lambda x, k: np.vstack([np.full((k, x.shape[1]), np.nan), x[k:] - x[:-k]])  # noqa: E731
    mean = lambda x, k: last(np.cumsum(np.nan_to_num(x), axis=0), k) / k  # noqa: E731
    vol = np.sqrt(np.maximum(mean(zero ** 2, 30) - mean(zero, 30) ** 2, 0))
    dollars, market = np.nan_to_num(o["volume"]), zero[:, [p.symbols.index("BTCUSDT")]]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = {"ret_7": last(log, 7), "ret_21": last(log, 21), "ret_90": last(log, 90), "size": np.log(mean(dollars, 30)), "volatility": vol,
             "beta": mean(zero * market, 90) / mean(market ** 2, 90), "funding": mean(p.funding, 7), "rush": np.log(mean(dollars, 7) / mean(dollars, 30)),
             "illiquid": mean(np.abs(zero) / np.where(dollars > 0, dollars, np.nan), 30), "down": total - np.maximum.accumulate(total, axis=0),
             "takers": mean(o["taker_buy"], 7) / mean(dollars, 7)}
    return np.stack([lab.xs_rank(np.where(np.isfinite(v), v, np.nan), p.universe) for v in x.values()], axis=2) - 0.5, list(x)


def ipca(Z: list, r: list, k: int, alpha: bool = False, rounds: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Kelly, Pruitt and Su's estimate by turns: returns r[t] of the coins with traits Z[t] are Z (gamma_a + gamma_b f[t]). Returns
    (gamma, the factors' means), a last column with the constant factor 1 if `alpha`; Z @ gamma @ mean is the forecast."""
    W, x = np.array([z.T @ z for z in Z]), np.array([z.T @ v for z, v in zip(Z, r)])
    L = W.shape[1]
    G = np.linalg.eigh(np.einsum("ti,tj->ij", x, x))[1][:, ::-1][:, :k]
    A = np.zeros(L)
    for _ in range(rounds):
        f = np.array([np.linalg.solve(G.T @ w @ G + 1e-9 * np.eye(k), G.T @ (v - w @ A)) for w, v in zip(W, x)])
        full = np.column_stack([f, np.ones(len(f))]) if alpha else f
        n = full.shape[1]
        left = np.einsum("tij,ta,tb->iajb", W, full, full, optimize=True).reshape(L * n, L * n)
        new = np.linalg.solve(left + 1e-9 * np.trace(left) / (L * n) * np.eye(L * n), np.einsum("ti,ta->ia", x, full).ravel()).reshape(L, n)
        Q = np.linalg.svd(new[:, :k], full_matrices=False)
        old, G, A = G @ G.T, Q[0], new[:, k] if alpha else A
        if np.abs(G @ G.T - old).max() < 1e-6:
            break
    f = np.array([np.linalg.solve(G.T @ w @ G + 1e-9 * np.eye(k), G.T @ (v - w @ A)) for w, v in zip(W, x)])
    return np.column_stack([G, A]), np.r_[f.mean(axis=0), 1.0 if alpha else 0.0]


def forecasts(p, o, R, start: int) -> dict[str, np.ndarray]:
    """{trial: [T x N] the coming week's expected return}, on each WEEK-th day, by models refit every 13 weeks out of the weeks that were over."""
    X, _ = traits(p, o)
    X = np.concatenate([X, np.ones((*X.shape[:2], 1))], axis=2)
    earned = np.nan_to_num(R) - np.nan_to_num(p.funding)
    days = np.arange(91, len(p.day) - WEEK - 1, WEEK)
    ok = [p.universe[t] & np.isfinite(X[t]).all(axis=1) for t in days]
    week = [earned[t:t + WEEK].sum(axis=0) for t in days]
    out = {f"ipca {k}{' alpha' if a else ''}": np.full(p.close.shape, np.nan) for k in (1, 2, 3) for a in (False, True)}
    for name, F in out.items():
        k, model = int(name.split()[1]), None
        for i, t in enumerate(days):
            if t < start - WEEK:
                continue
            if model is None or i % 13 == 0:
                known = [j for j in range(i - 1) if ok[j].sum() > 10]  # the week before this one is filled an hour after this close
                model = ipca([X[days[j]][ok[j]] for j in known], [week[j][ok[j]] for j in known], k, "alpha" in name)
            F[t, ok[i]] = X[t][ok[i]] @ model[0] @ model[1]
    return out


def latent(p, o, start: int) -> dict:
    """The book of each forecast, long the best fifth of the coins and short the worst, new every week, with lab.py's checks over the six."""
    R, trials, nets, before = lab.hold_returns(p), [], [], []
    for name, F in forecasts(p, o, R, start).items():
        w = np.where(np.isfinite(F).any(axis=1)[:, None], lab.long_short(F, p.universe), np.nan)
        res = lab.evaluate(p, w, start=start, R=R)
        trials.append({"family": "ipca", "params": {"model": name}, **res["metrics"], "yearly": lab.yearly(res["day"], res["net"])})
        nets.append(res["net"])
        before.append(res["before_costs"])
    return lab.checks(trials, np.column_stack(nets), np.column_stack(before), res["day"])


def run(root, panel: str, runs: str, out: str, luck: int = 0) -> dict:
    p = DailyPanel.load(panel)
    o = ohlcv.load(root, p)
    with np.load(os.path.join(runs, "returns.npz")) as z:
        day, Y = z["day"], z["net"]
    with open(os.path.join(runs, "report.json"), encoding="utf-8") as f:
        trials = json.load(f)["trials"]
    start = int(np.searchsorted(p.day, day[0]))
    R = lab.hold_returns(p)
    res = {n: earned(p, w, start, R) for n, w in books(p, o["volume"]).items()}
    assert (res["market"]["day"] == day).all()
    F = {k: np.column_stack([res[n][k] for n in NAMES]) for k in ("before_costs", "net")}
    moved, years = Y.std(axis=0) > 0, (day * 1_000_000).astype("datetime64[ns]").astype("datetime64[Y]").astype(int) + 1970
    found = {k: regress(Y[:, moved], F[k]) for k in F}
    raw = regress(Y[:, moved], np.empty((len(Y), 0)))
    up = lambda t: np.array([1 - NormalDist().cdf(v) for v in t])  # noqa: E731
    a = found["before_costs"]
    rows = [{"family": t["family"], "params": t["params"], "sharpe": t["sharpe"], "a_year": float(raw["alpha"][i]), "t": float(raw["t"][i]), "alpha": float(a["alpha"][i]),
             "alpha_t": float(a["t"][i]), "cheap_t": float(found["net"]["t"][i]), "beta": a["beta"][:, i].tolist(), "r2": float(a["r2"][i])}
            for i, t in enumerate(t for t, m in zip(trials, moved) if m)]
    for r, yes, had in zip(rows, discoveries(up(a["t"])), discoveries(up(raw["t"]))):
        r["believed"], r["believed_before"] = bool(yes), bool(had)
    factors = {n: {"sharpe": lab.summary(x["net"])["sharpe"], "before": lab.summary(x["before_costs"])["sharpe"], "a_year": float(x["before_costs"].mean() * lab.YEAR),
                   "by_year": {y: float(x["before_costs"][years == y].sum()) for y in np.unique(years).tolist()}} for n, x in res.items()}
    more = latent(p, o, start)
    of = regress(more["net"], F["before_costs"])
    for i, m in enumerate(more["trials"]):
        m["alpha"], m["alpha_t"], m["r2"] = float(of["alpha"][i]), float(of["t"][i]), float(of["r2"][i])
    os.makedirs(out, exist_ok=True)
    atomic_write(os.path.join(out, "factors.npz"), lambda f: np.savez_compressed(f, day=day, **F))
    result = {"factors": factors, "trials": rows, "ipca": more["trials"]}
    if luck:  # many trials are the same bet: redraw the days of all of them at once
        result["spa_p"] = reality_check(Y[:, moved] - F["before_costs"] @ a["beta"], n_boot=luck)["spa_p"]
    atomic_write(os.path.join(out, "alphas.json"), lambda f: f.write(json.dumps(result, indent=1).encode()))
    return result


def show(found: dict, n: int = 12):
    for name, m in found["factors"].items():
        print(f"{name:9} Sharpe {m['sharpe']:+.2f} after costs, {m['before']:+.2f} before; {m['a_year']:+.0%} a year;", {y: f"{v:+.0%}" for y, v in m["by_year"].items()})
    rows = found["trials"]
    good = [r for r in rows if r["t"] > 1.645]
    print(f"{len(rows)} trials; t over 1.645: {len(good)} as they are, {sum(r['alpha_t'] > 1.645 for r in rows)} after the factors, "
          f"{sum(r['cheap_t'] > 1.645 for r in rows)} after the factors with costs; believed at 10% false: {sum(r['believed_before'] for r in rows)} and {sum(r['believed'] for r in rows)}")
    if "spa_p" in found:
        print(f"the SPA test over the alphas of all trials: p = {found['spa_p']:.2f}")
    kept = np.array([r["alpha"] / r["a_year"] for r in good])
    if len(good):
        print(f"of those {len(good)} the factors explain {np.median([r['r2'] for r in good]):.0%} of the movement; alpha is {np.median(kept):.0%} of what they earn (medians)")
    print(f"{'':44}{'Sharpe':>7}{'a year':>8}{'alpha':>8}{'t':>6}{'cheap':>7}  market  size  momentum  explained")
    best = {}
    for r in sorted(rows, key=lambda r: -r["sharpe"]):
        best.setdefault(r["family"], r)  # the best of each family
    for r in list(best.values())[:n]:
        name = f"{r['family']} {' '.join(str(v) for v in r['params'].values())}"[:43]
        print(f"{name:44}{r['sharpe']:7.2f}{r['a_year']:8.1%}{r['alpha']:8.1%}{r['alpha_t']:6.1f}{r['cheap_t']:7.1f}{''.join(f'{b:8.2f}' for b in r['beta'])}{r['r2']:10.0%}")

    print("\nlatent factors: Sharpe after and before costs, p of the SPA test, alpha against the three factors and its t")
    for m in found["ipca"]:
        print(f"{m['params']['model']:16}{m['sharpe']:+7.2f}{m['sharpe_before_costs']:+7.2f}{m['p_adj']:7.2f}{m['alpha']:8.1%}{m['alpha_t']:6.1f}"
              f"   turned over {m['turnover_per_year']:.0f} times a year, {m['max_drawdown']:.0%} at worst")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("root", "panel", "runs", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--luck", type=int, default=0, help="draws of the SPA test over all alphas; 500 take 90 s and 2 GB")
    a = ap.parse_args()
    show(run(a.root, a.panel, a.runs, a.out, a.luck))


if __name__ == "__main__":
    main()
