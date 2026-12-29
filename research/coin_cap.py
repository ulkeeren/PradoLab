r"""May one coin take the whole account? A limit on each coin's share, on every daily rule we have (TG-113).

    python -m research.coin_cap --root E:\tgdata --out E:\tgdata\xs\runs\cap-tg113 [--workers 3]

Why. On 26-29 December 2026 MAGMA rose from 0.20 to 1.54 dollars. It made both the best and the worst paper accounts, and one short of it
emptied an account. The rules open equal positions, then let them drift until they trade again: a short that doubles grows.

The books are those of `signals.catalogue()` that are plain rules (the models need their forecasts trained again), as `lab.evaluate` trades
them: daily, 5 + 2 bps, funding. Coins only: in the 25 other markets `turns.weekly` resizes each position every day by its volatility, and
`--markets` prints the most that one market ever cost there. A limit is looked at once a day, at the fill of 01:00 UTC, not in between. What it
cuts stays in cash until the rule trades again. Fixed before the first run, 8 limits (RULES):
- both: no coin beyond 5, 10 or 20% of the equity. short: the same for shorts only.
- loss: a coin that has cost 2 or 5% of the equity since it was opened is closed, until the rule drops it or takes the other side.
A limit passes if in both halves of the history (2021-23, 2024-26) the mean change of the rules' Sharpe is not negative AND their mean drawdown,
at the same volatility, is smaller. p: 2,000 bootstraps of blocks of 20 days, the same days for all rules, since the rules resemble each other.
The history ends on 13 December 2026: what gave the idea is not in the test.
"""
import argparse
import collections
import json
import os
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np

from pradolab.record.backfill import background
from pradolab.xs import lab, signals
from pradolab.xs import __main__ as cli

RULES = {**{f"both {c}%": {"long": c / 100, "short": c / 100} for c in (5, 10, 20)}, **{f"short {c}%": {"short": c / 100} for c in (5, 10, 20)},
         **{f"loss {c}%": {"loss": c / 100} for c in (2, 5)}}
COST = {"fee_bps": 5.0, "slippage_bps": 2.0}
VOL, BLOCK, DRAWS = 0.10, 20, 2000


def limited(p, w, R, start: int, long: float = np.inf, short: float = np.inf, loss: float = np.inf) -> np.ndarray:
    """The books that `lab.evaluate` would hold on the way with the weights `w`, each coin inside the limits; every row is a full book."""
    out, held, cost = np.zeros(w.shape), np.zeros(w.shape[1]), sum(COST.values()) / 1e4
    earned, barred = np.zeros(w.shape[1]), np.zeros(w.shape[1])  # since it was opened; the side on which it is shut out
    for t in range(start, len(p.day) - 1):
        want = held
        if not p.hole[t]:
            fresh = not np.isnan(w[t]).all()
            want = np.where(p.universe[t], np.nan_to_num(w[t]) if fresh else held, 0.0)
            if fresh:
                barred[np.sign(want) != barred] = 0
                want = np.where(barred != 0, 0.0, want)
            out_of_it = (earned < -loss) & (want != 0) & (np.sign(want) == np.sign(held))
            barred[out_of_it] = np.sign(want[out_of_it])
            want = np.clip(np.where(out_of_it, 0.0, want), -short, long)
        r = np.nan_to_num(R[t])
        net = want @ r - np.abs(want - held).sum() * cost - want @ np.nan_to_num(p.funding[t])
        out[t] = want
        if net <= -1:
            break
        earned = np.where((want != 0) & (np.sign(want) == np.sign(held)), earned, 0.0) + want * r
        held = want * (1 + r) / (1 + net)
    return out


_world = None


def world(root):
    global _world
    if _world is None:
        a = SimpleNamespace(root=root, start="2020-01-01", end="2026-12-15", top=50, since="2021-01-01", **COST)
        _world = cli.setup(a, "classics", candles=True)
    return _world


def job(root, names: list[str]) -> list[dict]:
    background()
    p, start, _, ctx = world(root)
    ctx.update(start=start, cost=COST)
    out = []
    for s in (s for s in signals.catalogue() if s.name in names):
        try:
            w = s.fn(p, ctx, **s.params)
            if isinstance(w, dict):
                raise TypeError("trades inside the day")
        except Exception as e:
            out.append({"name": s.name, "error": repr(e)[:200]})
            continue
        w = np.asarray(w, float)
        books = {"none": limited(p, w, ctx["R"], start)} | {k: limited(p, w, ctx["R"], start, **rule) for k, rule in RULES.items()}
        runs = {k: lab.evaluate(p, b, start=start, R=ctx["R"], **COST) for k, b in books.items()}
        plain = lab.evaluate(p, w, start=start, R=ctx["R"], **COST)
        assert np.allclose(plain["net"], runs["none"]["net"], atol=1e-9), s.name
        rows, b = slice(start, len(p.day) - 1), books["none"]
        gain = b[rows] * np.nan_to_num(ctx["R"][rows])
        t, j = np.unravel_index(np.argmin(gain), gain.shape)
        out.append({"name": s.name, "group": s.group, "net": np.column_stack([r["net"] for r in runs.values()]), "ruined": [r["metrics"]["ruined"] for r in runs.values()],
                    "gross": [r["metrics"]["gross"] for r in runs.values()], "turnover": [r["metrics"]["turnover_per_year"] for r in runs.values()],
                    "biggest": float(np.abs(b[rows]).max()), "days_over_20": int((np.abs(b[rows]) > 0.2).any(axis=1).sum()),
                    "worst": [p.symbols[j], int(p.day[start + t]), float(gain[t, j]), float(b[start + t, j])]})
    return out


def sharpe(x) -> np.ndarray:
    """[..., days, k] -> [..., k]"""
    sd = x.std(axis=-2, ddof=1)
    return x.mean(axis=-2) / np.where(sd > 0, sd, np.nan) * np.sqrt(lab.YEAR)


def drawdown(x) -> np.ndarray:
    """The deepest fall of each column at a volatility of VOL a year, sums instead of products."""
    sd = x.std(axis=0, ddof=1)
    c = np.cumsum(x / np.where(sd > 0, sd, np.nan) * VOL / np.sqrt(lab.YEAR), axis=0)
    return (np.maximum(np.maximum.accumulate(c, axis=0), 0) - c).max(axis=0)


def judge(nets: np.ndarray, day) -> list[dict]:
    """[rules of trading x days x (none, *RULES)]"""
    half = day < np.datetime64("2024-01-01", "ms").astype(np.int64)
    parts = {"all": np.ones(len(day), bool), "2021-23": half, "2024-26": ~half}
    s = {k: np.array([sharpe(n[m]) for n in nets]) for k, m in parts.items()}
    d = {k: np.array([drawdown(n[m]) for n in nets]) for k, m in parts.items()}
    rng, n = np.random.default_rng(0), len(day)
    boot = np.empty((DRAWS, nets.shape[2]))
    for i in range(DRAWS):
        rows = ((rng.integers(n, size=n // BLOCK + 1)[:, None] + np.arange(BLOCK)) % n).ravel()[:n]
        x = sharpe(nets[:, rows])
        boot[i] = np.nanmean(x - x[:, :1], axis=0)
    out = []
    for k, name in enumerate(RULES, 1):
        gain, less = {q: float(np.nanmean(s[q][:, k] - s[q][:, 0])) for q in parts}, {q: float(np.nanmean(d[q][:, 0] - d[q][:, k])) for q in parts}
        side = np.nanmean(boot[:, k] > 0)
        out.append({"rule": name, "sharpe": gain, "interval": np.nanquantile(boot[:, k], [0.025, 0.975]).tolist(), "p": float(2 * min(side, 1 - side)),
                    "less_drawdown": less, "better": float(np.nanmean(s["all"][:, k] > s["all"][:, 0])), "worst_day": float(np.median(nets[:, :, k].min(axis=1))),
                    "passes": all(gain[q] >= 0 and less[q] > 0 for q in ("2021-23", "2024-26"))})
    return out


def markets(root):
    from pradolab.xs import markets as M
    from pradolab.xs import turns
    m = M.load(root)
    by = turns.weekly(m, turns.exposures(m, turns.Method(turns.trend12)))
    n = {k: np.isfinite(by[:, [i for i, v in enumerate(m.kind) if v == k]]).sum(axis=1) for k in dict.fromkeys(m.kind)}
    kinds = np.sum([v > 0 for v in n.values()], axis=0)
    part = np.column_stack([by[:, i] / np.maximum(n[k], 1) / np.maximum(kinds, 1) for i, k in enumerate(m.kind)])
    recent = np.arange(len(part)) >= len(part) - 52 * 36
    for text, rows in (("whole history", np.ones(len(part), bool)), ("last 36 years", recent)):
        x = np.where(rows[:, None], np.nan_to_num(part), 0)
        t, i = np.unravel_index(np.argmin(x), x.shape)
        print(f"{len(m.name)} markets, 12-month trend, {text}: the worst week of one market cost {x[t, i]:.2%} of the equity ({m.name[i]}, "
              f"{np.datetime64(int((m.day[0] // turns.WEEK_MS + t) * turns.WEEK_MS), 'ms').astype('datetime64[D]')})")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--names")
    a.add_argument("--markets", action="store_true")
    a = a.parse_args()
    if a.markets:
        return markets(a.root)
    todo = [s.name for s in signals.catalogue() if s.model == "rule" and not s.group.startswith("learned")]
    todo = [n for n in todo if not a.names or n in a.names.split(";")]
    parts = [todo[i:i + 6] for i in range(0, len(todo), 6)]  # neighbours share what they keep in ctx
    done = []
    with ProcessPoolExecutor(a.workers) as pool:
        for got in pool.map(job, [a.root] * len(parts), parts):
            done += got
            print(f"\r{len(done)}/{len(todo)}", end="", flush=True)
    print()
    failed, fine = [x for x in done if "error" in x], [x for x in done if "error" not in x]
    p, start, *_ = world(a.root)
    day, nets = p.day[start:-1], np.array([x["net"] for x in fine])
    still = nets[:, :, 0].std(axis=1) == 0
    rows = judge(nets[~still], day)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "nets.npz"), day=day, nets=nets.astype(np.float32), names=[x["name"] for x in fine], rules=["none", *RULES])
    with open(os.path.join(a.out, "result.json"), "w", encoding="utf-8") as f:
        json.dump({"rules": rows, "failed": failed, "books": [{k: v for k, v in x.items() if k != "net"} for x in fine]}, f, indent=1)
    print(f"{len(fine)} rules ({still.sum()} never traded), {len(failed)} not run: {collections.Counter(x['error'][:60] for x in failed).most_common(4)}")
    print(f"without a limit: {sum(x['ruined'][0] is not None for x in fine)} accounts emptied; a coin was beyond 20% on a day in {sum(x['days_over_20'] > 0 for x in fine)} of them")
    print(f"{'limit':<11}{'Sharpe':>8}{'95%':>17}{'p':>7}{'21-23':>8}{'24-26':>8}{'better':>8}{'less DD':>9}{'21-23':>8}{'24-26':>8}{'emptied':>9}  passes")
    for k, r in enumerate(rows, 1):
        s, d, i = r["sharpe"], r["less_drawdown"], r["interval"]
        print(f"{r['rule']:<11}{s['all']:>+8.3f}  [{i[0]:+.3f}, {i[1]:+.3f}]{r['p']:>6.3f}{s['2021-23']:>+8.3f}{s['2024-26']:>+8.3f}{r['better']:>8.0%}"
              f"{d['all']:>+9.2%}{d['2021-23']:>+8.2%}{d['2024-26']:>+8.2%}{sum(x['ruined'][k] is not None for x in fine):>9}  {'YES' if r['passes'] else 'no'}")
    print("the worst days that one coin made:")
    for x in sorted(fine, key=lambda x: x["worst"][2])[:8]:
        s, t, g, w = x["worst"]
        print(f"  {np.datetime64(t, 'ms').astype('datetime64[D]')} {s:<14}{g:>8.1%} of the equity, held {w:+.0%}  {x['name']}")


if __name__ == "__main__":
    main()
