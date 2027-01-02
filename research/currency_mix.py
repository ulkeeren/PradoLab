r"""How much carry, how much momentum, how much value? Let the past of the portfolio itself decide. (TG-96)

    python -m research.currency_mix --root E:\tgdata --out E:\tgdata\xs\runs\currencymix-tg96

Barroso & Santa-Clara, "Beyond the Carry Trade" (JFQA 2015), after Brandt, Santa-Clara & Valkanov (2009): the weight of a currency is theta'x / N, x its
traits, theta a few numbers that hold for all currencies and months. They are the ones with which the portfolio's past months, costs taken off, would have
been worth most to an investor with power utility (aversion 4). Refitted every month on all months so far, 240 at least. Their gain over equal weights comes with
a rule of its own (their equation 9): nothing in a currency whose interest difference for the month is smaller than the cost.

Ours: the currencies of xs/markets.py with the interest a holder earns (central bank rates, xs/value.py), monthly, decided at the last close of a month,
traded at the next close, 1 bp a side, each book brought to 10% volatility: panel, costs and pass rule of TG-77. Decisions start once all traits have 240 months
of past, for all rules on the same day.

Fixed before the first run, 4 trials:
- `policy`: x = the five currency books of TG-83 (carry, value, momentum, rate change, commodity), each at 10% volatility. `policy filter`: with equation 9.
- `paper`: x = the paper's own four: sign of the interest difference, the difference, momentum of 3 months, real depreciation over 5 years (the last three
  in standard deviations across currencies). `paper filter`: with equation 9.
Yardsticks: the five books alone and their equal mix; the one with the best Sharpe ratio over the whole test, known only afterwards, is the one to beat.
Passed as on card TG-77: a higher Sharpe ratio than that; p < 5% for its weekly lead at equal risk (reality check over the 4 trials); ahead in three of four
quarters of the time; ahead at twice the costs and dearer borrowing; no deeper fall; and ahead also if the first fit is made after 120 or after 360 months
(the setting `look` of TG-77; compared over the days that both have).
Controls, no trials: `policy free` (theta fitted without costs), `mix filter` (the equal mix under equation 9: is it the learning or the filter?), `paper mix` and
`paper mix filter` (the paper's four, equal weights). Also shown: each against the equal mix and the best single book, the share of the interest, and the paper's own years.
"""
import argparse
import json
import logging
import os
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from pradolab.backtest.compare import sharpe_diff
from pradolab.backtest.reality import reality_check
from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import blends
from pradolab.xs import markets as mk
from pradolab.xs import portfolio as pf
from pradolab.xs import value as v

log = logging.getLogger("pradolab.mix")

AVERSION, FIRST = 4.0, 240
TRIALS = ("policy", "policy filter", "paper", "paper filter")
NEAR = (120, 360)


def worth(theta, x, gain, cash, cost) -> tuple[float, np.ndarray]:
    """(minus the mean power utility of the months, its slope): x [K x M x J], gain [K x M], cash [K], cost [M]. Trades are from month to month."""
    w = x @ theta
    step = np.diff(w, axis=0, prepend=0)
    r = 1 + cash + (w * gain).sum(axis=1) - np.abs(step) @ cost
    if r.min() <= 0.01:
        return 1e6 * (1 - r.min()), np.zeros(len(theta))
    slope = np.einsum("kmj,km->kj", x, gain) - np.einsum("kmj,km->kj", np.diff(x, axis=0, prepend=0), np.sign(step) * cost)
    return float((r ** (1 - AVERSION)).mean() / (AVERSION - 1)), -(r ** -AVERSION @ slope) / len(r)


def fit(x, gain, cash, cost, start) -> np.ndarray:
    """Concave in theta but for the kinks of the cost: BFGS, then a look around without slopes."""
    a = minimize(worth, start, (x, gain, cash, cost), jac=True, method="BFGS").x
    b = minimize(lambda t: worth(t, x, gain, cash, cost)[0], a, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-9, "maxiter": 400}).x
    return min((a, b), key=lambda t: worth(t, x, gain, cash, cost)[0])


def learn(x, gain, cash, cost, begin: int, first: int = FIRST) -> np.ndarray:
    """[K x J] theta at every decision, from the months `begin` on whose outcome was known: that of decision k - 1 is not yet."""
    out = np.zeros((len(x), x.shape[2]))
    for k in range(begin + first + 1, len(x)):
        s = slice(begin, k - 1)
        out[k] = fit(x[s], gain[s], cash[s], cost, out[k - 1])
    return out


def standard(score) -> np.ndarray:
    """[months x M] in standard deviations across the currencies of the month, zero where there is none."""
    n = np.isfinite(score).sum(axis=1, keepdims=True)
    z = np.where(np.isfinite(score), score, 0)
    mean = z.sum(axis=1, keepdims=True) / np.maximum(n, 1)
    d = np.where(np.isfinite(score), score - mean, 0)
    sd = np.sqrt((d ** 2).sum(axis=1, keepdims=True) / np.maximum(n, 1))
    return np.where(n >= 4, d / np.where(sd > 0, sd, 1), 0)


def interest(w) -> np.ndarray:
    """[months x M] the interest difference to the dollar for a month."""
    usd = v.stair(w.f.rate["USD"], w.now - v.DAY_MS)
    return w.each(w.fx, lambda c: (v.stair(w.f.rate[c], w.now - v.DAY_MS) - usd) / 1200)


def paper_traits(w, spot, cost, filtered: bool) -> np.ndarray:
    """[months x M x 4] sign, interest difference, 3-month momentum and 5-year real depreciation, over the number of currencies."""
    d, t = interest(w), w.rows
    if filtered:
        d = np.sign(d) * (np.abs(d) - cost)
    past = lambda p, k: np.where((t >= k)[:, None], p[np.maximum(t - k, 0)], np.nan)  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        mom = np.where(w.alive & w.fx, spot[t] / past(spot, 63) - 1, np.nan)
        cpi = lambda c, lag: v.known(w.more.cpi[c], w.month, lag)  # noqa: E731
        late = lambda c: blends.LATE.get(c, 2)  # noqa: E731
        prices = w.each(w.fx, lambda c: np.log(cpi(c, late(c)) / cpi(c, late(c) + 60)) - np.log(cpi("USD", late(c)) / cpi("USD", late(c) + 60)))
        rev = -(np.log(past(spot, 42) / past(spot, 42 + 5 * pf.YEAR)) + prices)
    full = np.isfinite(d) & np.isfinite(mom) & np.isfinite(rev)
    n = np.maximum(full.sum(axis=1), 1)[:, None, None]
    return np.stack([np.where(full, np.sign(interest(w)), 0), *(standard(np.where(full, s, np.nan)) for s in (d, mom, rev))], axis=-1) / n


def outcomes(w) -> tuple[np.ndarray, np.ndarray]:
    """([K x M] return between this decision's trade and the next one's, [K] the dollar's interest for the month)."""
    x, t = np.nan_to_num(w.g.x), w.rows
    gain = np.zeros((len(t), x.shape[1]))
    for k in range(len(t) - 1):
        gain[k] = np.prod(1 + x[t[k] + 2:t[k + 1] + 2], axis=0) - 1
    return gain, np.nan_to_num(v.stair(w.f.rate["USD"], w.now - v.DAY_MS)) / 1200


def candidates(w, spot, first: int = FIRST, trials=TRIALS) -> tuple[dict, dict, int]:
    """({rule: [months x M] weights before sizing}, {trial: theta}, the first decision)."""
    cost = np.array([pf.COST[k] for k in w.kind]) / 1e4
    fx = blends.fx_books(w)
    gain, cash = outcomes(w)
    pays = np.abs(np.nan_to_num(interest(w))) > cost
    five, four, sifted = np.stack(list(fx.values()), axis=-1), paper_traits(w, spot, cost, False), paper_traits(w, spot, cost, True)
    begin = {id(x): int(np.flatnonzero((np.abs(x).sum(axis=1) > 0).all(axis=1))[0]) for x in (five, four)}
    start = max(begin.values()) + first + 1
    out = {**fx, "mix": five.mean(axis=-1), "mix filter": five.mean(axis=-1) * pays, "paper mix": four.mean(axis=-1), "paper mix filter": sifted.mean(axis=-1) * pays}
    theta = {}
    for name, x, b, c in (("policy", five, five, cost), ("policy filter", five * pays[..., None], five, cost), ("paper", four, four, cost),
                          ("paper filter", sifted * pays[..., None], four, cost), ("policy free", five, five, 0 * cost)):
        if name in trials or name == "policy free" and first == FIRST:
            theta[name] = learn(x, gain, cash, c, begin[id(b)], first)
            out[name] = (x @ theta[name][..., None])[..., 0]
            log.info("%s, first fit after %d months: done", name, first)
    return out, theta, start


def run(w, raw, start: int) -> dict:
    return {n: pf.trade(w.m, w.g, w.rows[start:], w.sized(x)[start:]) for n, x in raw.items()}


def judge(w, runs, near: list[tuple[dict, int]], plain) -> list[dict]:
    """The pass rule of TG-77 (portfolio.judge) for our books."""
    first = w.rows[min(len(w.rows) - 1, runs["start"])] + 2
    runs = runs["runs"]
    cut = lambda r, at=first, **k: pf.net(r, **k)[at:]  # noqa: E731
    dear = {"times": 2, "borrow": 0.006}
    best = max(plain, key=lambda n: pf.sharpe(cut(runs[n])))
    unit, weeks = lambda x: x / x.std(), lambda x: x[len(x) % 5:].reshape(-1, 5).sum(axis=1)  # noqa: E731
    base = unit(cut(runs[best]))
    p = reality_check(np.column_stack([weeks(unit(cut(runs[n])) - base) for n in TRIALS]))["p_adj"]
    day = (w.g.day - 1).astype("M8[ms]").astype("M8[D]")
    years = {"1996-2011": (np.datetime64("1996-03-31"), np.datetime64("2011-12-31")), "2012-": (np.datetime64("2012-01-01"), np.datetime64("2100-01-01"))}
    out = []
    for n, r in runs.items():
        x = cut(r)
        row = {"rule": n, "sharpe": pf.sharpe(x), "before": pf.sharpe(cut(r, times=0)), "dear": pf.sharpe(cut(r, **dear)), "drawdown": pf.drawdown(x), "turnover": r["turnover"],
               "spot": r["spot"], "ahead": [pf.sharpe(a) - pf.sharpe(b) for a, b in zip(np.array_split(x, 4), np.array_split(cut(runs[best]), 4))], "best_plain": n == best,
               "years": {k: pf.sharpe(pf.net(r)[max(first, int(np.searchsorted(day, a))):int(np.searchsorted(day, b, "right"))]) for k, (a, b) in years.items()}}
        for other in dict.fromkeys(["mix", best]):
            if n != other:
                row[f"against {other}"] = [row["sharpe"] - pf.sharpe(cut(runs[other])), sharpe_diff(weeks(x), weeks(cut(runs[other])))[1]]
        if n in TRIALS:
            row["near"] = []
            for a, s in near:
                at = max(first, w.rows[s] + 2)
                row["near"].append(pf.sharpe(cut(a[n], at)) - pf.sharpe(cut(a[best], at)))
            row["p"] = float(p[TRIALS.index(n)])
            row["passed"] = bool(row["sharpe"] > pf.sharpe(cut(runs[best])) and row["p"] < 0.05 and sum(a > 0 for a in row["ahead"]) >= 3 and min(row["near"]) > 0
                                 and row["dear"] > pf.sharpe(cut(runs[best], **dear)) and row["drawdown"] >= pf.drawdown(cut(runs[best])))
        out.append(row)
    return out


def main():
    a = argparse.ArgumentParser(prog="python -m research.currency_mix")
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    o = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    background()
    os.makedirs(o.out, exist_ok=True)
    f, more = blends.load(o.root)
    bare = mk.load(o.root)
    m = v.honest(bare, f.rate)
    g, spot = pf.grid(m), pf.grid(bare)
    w = blends.World(m, g, f, more)
    raw, theta, start = candidates(w, spot.price)
    runs = run(w, raw, start)
    first = w.rows[start] + 2
    for n, x in raw.items():  # the same positions, paid the change of the exchange rate alone
        runs[n]["spot"] = pf.sharpe(pf.net(pf.trade(replace(m, r=bare.r), replace(g, x=spot.x), w.rows[start:], w.sized(x)[start:]))[first:])
    near = [(run(w, r, s), s) for r, _, s in (candidates(w, spot.price, k) for k in NEAR)]
    plain = [*blends.fx_books(w), "mix"]
    table = judge(w, {"runs": runs, "start": start}, near, plain)
    day = (g.day - 1).astype("M8[ms]").astype("M8[D]")
    found = {"from": str(day[first]), "to": str(day[-1]), "currencies": int((np.abs(raw["mix"][start:]).sum(axis=0) > 0).sum()),
             "table": table, "theta": {n: {"first": x[start].tolist(), "last": x[-1].tolist(), "mean": x[start:].mean(axis=0).tolist(), "sd": x[start:].std(axis=0).tolist()} for n, x in theta.items()}}
    atomic_write(os.path.join(o.out, "result.json"), lambda fh: fh.write(json.dumps(found, indent=1).encode()))
    atomic_write(os.path.join(o.out, "series.npz"), lambda fh: np.savez_compressed(fh, day=g.day, **{f"net|{n}": pf.net(r) for n, r in runs.items()},
                                                                                   **{f"theta|{n}": x for n, x in theta.items()}))
    print(f"{found['from']} to {found['to']}, {found['currencies']} currencies\n{'':18}{'Sharpe':>7}{'before':>7}{'dear':>7}{'spot':>7}{'fall':>6}{'turn':>6}{'96-11':>7}{'2012-':>7}")
    for r in table:
        print(f"{r['rule'] + ' *' * r['best_plain']:18}{r['sharpe']:>7.2f}{r['before']:>7.2f}{r['dear']:>7.2f}{r['spot']:>7.2f}{r['drawdown']:>6.0%}{r['turnover']:>6.1f}"
              + "".join(f"{x:>7.2f}" for x in r["years"].values()) + "".join(f"  {k} {d:+.2f} (p {p:.2f})" for k, (d, p) in ((k, x) for k, x in r.items() if k.startswith("against")))
              + (f"  quarters {' '.join(f'{q:+.2f}' for q in r['ahead'])}, near {' '.join(f'{q:+.2f}' for q in r['near'])}, p {r['p']:.2f}{'  PASSED' * r['passed']}" if "p" in r else ""))
    for n, x in found["theta"].items():
        print(f"{n}: mean {np.round(x['mean'], 2)}, sd {np.round(x['sd'], 2)}, last {np.round(x['last'], 2)}")


if __name__ == "__main__":
    main()
