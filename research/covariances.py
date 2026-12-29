"""Does a better covariance make a calmer portfolio? Four estimates, two minimum-variance portfolios, four sets of data (TG-112).

    python -m research.covariances E:\\tgdata E:\\tgdata\\xs\\runs\\shrink-tg112

Fixed on the card before the first run, 32 trials: ESTIMATES x (long only, long and short) x CASES. All estimates see the same daily
returns, each instrument divided by its own volatility. Decided at a close, traded at the next one, held with the prices until the next
decision. Costs per side: coins 7 bps and funding, markets as in turns.COST. The measure is the volatility the portfolio then had: to
make it small is all that minimum variance promises. HRP, inverse volatility and 1/N stand beside it and are no trials.
`qis` passes if in one kind of portfolio it is calmer than both `half` and `linear` in at least three of the four cases, also after a
false discovery rate of 10%, and its Sharpe ratio after costs is not significantly worse than that of `half`.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.covariance import ledoit_wolf

from pradolab.backtest import compare
from pradolab.backtest.hrp import hrp, min_variance_long
from pradolab.backtest.shrink import qis
from pradolab.record.backfill import background
from pradolab.xs import markets, panel, portfolio

CASES = {"markets 252": 252, "coins 252": 252, "coins 120": 120, "coins 60": 60}  # days an estimate looks back
MOST, LEAST = 100, 30  # coins at a time
PANEL, VOLUME = "panel-2020-01-01-2026-12-15-top50-map1.npz", "ohlcv-2020-01-01-2026-12-14.npz"


def corr(z) -> np.ndarray:
    return z.T @ z / len(z)


ESTIMATES = {"sample": corr, "half": lambda z: portfolio._toward_mean(corr(z)), "linear": lambda z: ledoit_wolf(z)[0], "qis": qis}


def long_short(cov) -> np.ndarray:
    w = np.linalg.pinv(cov, hermitian=True).sum(axis=1)
    return w / w.sum()


def rules(x) -> dict:
    """{name: weights} from the returns `x` [days x N]."""
    sd = x.std(axis=0)
    z, scale = (x - x.mean(axis=0)) / sd, np.outer(sd, sd)
    out = {}
    for name, fn in ESTIMATES.items():
        cov = fn(z) * scale
        out[f"long {name}"], out[f"long-short {name}"] = min_variance_long(cov), long_short(cov)
    return {**out, "HRP": hrp(corr(z) * scale)[0], "inverse volatility": 1 / sd / (1 / sd).sum(), "1/N": np.full(len(sd), 1 / len(sd))}


def follow(r, funding, plan: dict, cost) -> dict:
    """The daily returns of the weights in `plan` {row of the decision: [N]}. `funding[t]`: paid by a long from close t to close t + 1."""
    r, due = np.nan_to_num(r), {t + 1: w for t, w in plan.items()}
    before, paid, moved, held = np.zeros(len(r)), np.zeros(len(r)), 0.0, np.zeros(r.shape[1])
    for t in range(min(due), len(r)):
        got = held @ r[t]
        before[t] = got - held @ funding[t - 1]
        held = held * (1 + r[t]) / (1 + got)
        if t in due:
            move = np.abs(due[t] - held)
            paid[t], moved, held = move @ cost, moved + move.sum(), due[t]
    first = min(due) + 1
    return {"before": before[first:], "net": (before - paid)[first:], "traded": moved / (len(r) - first)}


def data(root, case: str):
    """(returns, funding, cost, days a year, first day, the rows that decide, row -> the instruments in play)."""
    look = CASES[case]
    if case.startswith("markets"):
        m = markets.load(root)
        g = portfolio.grid(m)
        ok = np.isfinite(g.x)
        rows = g.ends[(g.ends >= np.searchsorted(g.day.astype("M8[ms]"), np.datetime64("1973-01-01")))]
        return (g.x, np.zeros(g.x.shape), np.array([portfolio.COST[k] for k in m.kind]) / 1e4, portfolio.YEAR, g.day, rows,
                lambda t: np.flatnonzero(ok[t - look + 1:t + 1].all(axis=0)))
    p = panel.DailyPanel.load(os.path.join(root, "xs", PANEL))
    with np.load(os.path.join(root, "xs", VOLUME)) as z:
        if z["symbols"].tolist() != list(p.symbols):
            raise SystemExit("the two coin files name other coins")
        volume = np.nan_to_num(z["volume"])
    r = np.vstack([np.full(p.close.shape[1], np.nan), p.close[1:] / p.close[:-1] - 1])
    ok = np.isfinite(r)

    def play(t):
        on = np.flatnonzero(ok[t - look + 1:t + 1].all(axis=0) & (volume[t - 29:t + 1] > 0).all(axis=0))
        return np.sort(on[np.argsort(-volume[t - 29:t + 1, on].mean(axis=0), kind="stable")][:MOST])
    rows = np.arange(np.searchsorted(p.day.astype("M8[ms]"), np.datetime64("2021-01-01")), len(r) - 1, 7)
    return r, p.funding, np.full(r.shape[1], 7e-4), 365, p.day, np.array([t for t in rows if len(play(t)) >= LEAST]), play


def run(root, case: str) -> tuple[dict, dict, np.ndarray]:
    background()
    r, funding, cost, year, day, rows, play = data(root, case)
    plans, number = {}, []
    for t in rows[rows < len(r) - 1]:
        on = play(t)
        number.append(len(on))
        for name, w in rules(r[t - CASES[case] + 1:t + 1, on]).items():
            plans.setdefault(name, {})[t] = np.zeros(r.shape[1])
            plans[name][t][on] = w
    line, series = {}, {}
    for name, plan in plans.items():
        x = follow(r, funding, plan, cost)
        series[name] = np.stack([x["before"], x["net"]])
        line[name] = {"volatility": float(x["before"].std() * year ** 0.5), "sharpe": float(x["net"].mean() / x["net"].std() * year ** 0.5),
                      "return": float(x["net"].mean() * year), "turnover": x["traded"] * year,
                      "gross": float(np.mean([np.abs(w).sum() for w in plan.values()])), "largest": float(np.mean([np.abs(w).max() for w in plan.values()]))}
    return {"instruments": float(np.mean(number)), "days": int(len(day) - rows[0] - 2), "rules": line}, series, day[rows[0] + 2:]


def main():
    root, out = sys.argv[1:]
    os.makedirs(out, exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        found = dict(zip(CASES, pool.map(run, [root] * len(CASES), CASES)))
    risk = lambda x: (x[0] - x[0].mean()) ** 2  # noqa: E731
    tests = []
    for case, (line, series, day) in found.items():
        print(f"\n== {case} days: {line['instruments']:.0f} instruments, {line['days']} days from {np.datetime64(int(day[0]), 'ms').astype('M8[D]')}")
        print(f"{'':22}{'volatility':>11}{'Sharpe':>8}{'a year':>8}{'turnover':>9}{'gross':>7}{'largest':>8}")
        for name, x in line["rules"].items():
            print(f"{name:22}{x['volatility']:>11.2%}{x['sharpe']:>8.2f}{x['return']:>8.1%}{x['turnover']:>9.1f}{x['gross']:>7.2f}{x['largest']:>8.0%}")
        years = day.astype("M8[ms]").astype("M8[Y]")
        for kind in ("long", "long-short"):
            q = series[f"{kind} qis"]
            for other in ("half", "linear"):
                o = series[f"{kind} {other}"]
                calmer = np.mean([q[0, years == y].std() < o[0, years == y].std() for y in np.unique(years)])
                diff, p_sharpe = compare.sharpe_diff(q[1], o[1])
                tests.append({"case": case, "kind": kind, "against": other, "volatility": float(q[0].std() / o[0].std() - 1), "p": compare.paired(risk(q), risk(o))[2],
                              "years_calmer": float(calmer), "sharpe_diff": line["rules"][f"{kind} qis"]["sharpe"] - line["rules"][f"{kind} {other}"]["sharpe"], "p_sharpe": p_sharpe})
    holds = compare.discoveries(np.array([t["p"] for t in tests]))
    print("\nqis against the other shrinkage: volatility, p, still there after a false discovery rate of 10%, years calmer, Sharpe after costs")
    for t, yes in zip(tests, holds):
        t["holds"] = bool(yes)
        print(f"{t['case']:12}{t['kind']:>11} {t['against']:7}{t['volatility']:>+8.2%}  p {t['p']:.4f} {'yes' if yes else 'no':>4}{t['years_calmer']:>6.0%}{t['sharpe_diff']:>+7.2f} p {t['p_sharpe']:.3f}")
    passed = {}
    for kind in ("long", "long-short"):
        good = [c for c in CASES if all(t["holds"] and t["volatility"] < 0 for t in tests if t["case"] == c and t["kind"] == kind)]
        worse = [t["case"] for t in tests if t["kind"] == kind and t["against"] == "half" and t["sharpe_diff"] < 0 and t["p_sharpe"] < 0.05]
        passed[kind] = len(good) >= 3 and not worse
        print(f"{kind}: calmer than both in {good}, Sharpe significantly worse in {worse}: {'PASSED' if passed[kind] else 'not passed'}")
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
        json.dump({"cases": {c: v[0] for c, v in found.items()}, "tests": tests, "passed": passed}, f, indent=1)
    np.savez_compressed(os.path.join(out, "series.npz"), **{f"{c}|{n}": x for c, v in found.items() for n, x in v[1].items()}, **{f"{c}|day": v[2] for c, v in found.items()})


if __name__ == "__main__":
    main()
