r"""Learn from lows and highs only? N-period min-max labels of Han, Kim and Enke on our dollar bar models (TG-94).

    python -m research.minmax_labels --root E:\tgdata --out E:\tgdata\xs\runs\minmax-tg94 --cache FOLDER [--device cuda]
    needs: python -m pradolab.xs.dollar build. FOLDER keeps the forecasts, so that a run that was stopped goes on where it was.

"A machine learning trading system for the stock market based on N-period Min-Max labeling using XGBoost" (Expert Systems with Applications 2023): a label for every
bar is mostly noise; label the local lows (buy) and highs (sell) alone, and let XGBoost tell one from the other. The models here are `direction` of xs/sampled.py
(TG-85): XGBoost for all instruments, all inputs, a refit every 91 days, the next fine bar's close, 7 bps a side, funding. Only the rows that teach, and what, differ.
A low is known only later: a label enters the learning once the last bar that made it a low has been filled, and it is never an input.
Fixed before the first run, for h = 25 bars (about a day) and 175 (about a week), which is how far today's label looks ahead:
- today: every bar; which barrier comes first within h bars.
- window: the bars whose price is the lowest (1) or the highest (0) of the h before and the h after them. Others teach nothing.
- block: the same out of blocks of 2h + 1 bars side by side, one low and one high each (the paper's text could not be had; it can be read both ways).
- reversing: the labels of `window`, traded as in the paper: what was bought at a likely low is held until a likely high, then sold short, and so on.
- As many bets as today: a row is a bet where |2p - 1| is above a limit, set each midnight so that in the 91 days before as large a share of the rows would have been one as today's
  model asked for. Nobody trades before 30 such days. Out at today's barrier, except `reversing`.
3 ways x 2 horizons = 6 trials, each against today's model at the same horizon. Each row weighs the same: these labels hardly overlap.
- To see where a gain comes from, counted nowhere. At a low, the h bars before are higher: half of the label can be read from the inputs and says nothing about what comes.
  past: lowest or highest of the h bars before only, all of it known. future: of the h bars after only. same rows: today's label, on the rows of `window` alone.
  today reversing: today's forecasts with the exit of `reversing`.
- AUC: how well a forecast orders ALL bars by today's label; `own`: how well it tells its own lows from its own highs.
What counts: these labels help if the mean gain in Sharpe over the 6 pairs is above zero with p < 5% (bootstrap of blocks of 20 days, the same days for all) AND the
mean gain at double costs is above zero. A single pair counts only with p < 5% after Holm's correction for the 6 and a gain at double costs. The verdict is that of the
coins, 2021 on. Stocks, metals, oil and currencies have a year of trades: the same table, no verdict.
"""
import argparse
import copy
import json
import logging
import os
import pickle
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from pradolab.backtest.data import DAY_MS
from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import sampled
from research.chain_models import HORIZONS, bootstrap, holm, p_of
from research.coin_cap import sharpe
from research.hold_spread import KEPT, MIN_DAYS, WINDOW, held, record

log = logging.getLogger("pradolab.minmax")

LABELS = ("window", "block", "past", "future", "same rows")
TRIALS, OTHERS = ("window", "block", "reversing"), ("past", "future", "same rows", "today reversing")
NEVER = np.iinfo(np.int64).max


def lows_and_highs(price, before: int, after: int) -> np.ndarray:
    """1 where a price is the lowest of the `before` ahead of it, itself and the `after` that follow, 0 where the highest, -1 elsewhere and where some of them are missing."""
    n, size = len(price), before + after + 1
    if n < size:
        return np.full(n, -1, np.int8)
    shift = (before - after) // 2
    low, high = (f(price, size, origin=shift) == price for f in (minimum_filter1d, maximum_filter1d))
    out = np.where(low & ~high, 1, np.where(high & ~low, 0, -1)).astype(np.int8)
    out[:before], out[n - after:] = -1, -1
    return out


def blocks(price, size: int) -> np.ndarray:
    """The same with one low (1) and one high (0) in every block of `size` prices."""
    out, n = np.full(len(price), -1, np.int8), len(price) // size
    if n:
        x, start = price[:n * size].reshape(n, size), np.arange(n) * size
        out[start + x.argmin(1)], out[start + x.argmax(1)] = 1, 0
    return out


def labels(rows, h: int) -> dict:
    """{name: (label of each row, when it was known)}; NEVER where the row teaches nothing."""
    out = {name: (np.zeros(len(rows.at), np.int8), np.full(len(rows.at), NEVER)) for name in LABELS}
    barrier = np.full(len(rows.at), NEVER)
    for j, s in rows.of.items():
        price, filled, n = rows.price[s], rows.filled[s], s.stop - s.start
        hole = np.cumsum(np.diff(rows.at[s], prepend=rows.at[s][0]) > sampled.HOLE) * rows.world.coin[j]
        barrier[s] = np.where(rows.t1[s] >= 0, rows.at[s][np.maximum(rows.t1[s], 0)], NEVER)
        i = np.arange(n)
        ends = {"window": i + h, "block": i // (2 * h + 1) * (2 * h + 1) + 2 * h, "past": i, "future": i + h}
        begins = {"window": i - h, "block": i // (2 * h + 1) * (2 * h + 1), "past": i - h, "future": i}
        found = {"window": lows_and_highs(price, h, h), "block": blocks(price, 2 * h + 1), "past": lows_and_highs(price, h, 0), "future": lows_and_highs(price, 0, h)}
        for name, y in found.items():
            a, b = np.maximum(begins[name], 0), np.minimum(ends[name], n - 1)
            good = (y >= 0) & (hole[a] == hole[b]) & rows.ok[s] & (filled[b] > rows.at[s][b])  # the last bars of all have no fine bar after them
            out[name][0][s], out[name][1][s] = np.maximum(y, 0), np.where(good, filled[b], NEVER)
    known = out["window"][1]
    out["same rows"] = rows.y, np.maximum(known, barrier)
    return out


def learned(rows, y, known, device: str) -> np.ndarray:
    """Forecasts of all rows, out of sample, by models that learned from the rows whose label was known by then."""
    one = np.ones(len(y), np.float32)
    late = SimpleNamespace(X=rows.X, at=rows.at, end=known, w=one)
    return sampled.walk(late, y, rows.ok, sampled.booster(device), rows.columns())


def forecasts(root, horizons, device: str, cache, symbols=None):
    """(horizon, what the rules need of the rows, {model: forecasts}); what the folder `cache` has is not trained again."""
    os.makedirs(cache, exist_ok=True)
    world = None
    for h in horizons:
        table = os.path.join(cache, f"rows-{h}.pkl")
        paths = {name: os.path.join(cache, f"{name.replace(' ', '-')}-{h}.npy") for name in ("today", *LABELS)}
        if not all(map(os.path.exists, (table, *paths.values()))):
            world = world or sampled.World(root, symbols)
            rows = sampled.Rows(world, "dollar", horizon=h)
            small = copy.copy(world)
            small.fine = {}  # gigabytes that the rules do not need
            kept = SimpleNamespace(world=small, of=rows.of, **{k: np.array(getattr(rows, k)) for k in (*KEPT, "y", "w")})
            if os.path.exists(table):
                with open(table, "rb") as f:
                    if not np.array_equal(pickle.load(f).at, kept.at):
                        raise ValueError(f"{cache}: forecasts of other rows; use a new folder")
            else:
                atomic_write(table, lambda f: pickle.dump(kept, f, protocol=5))  # noqa: B023
            del kept
            marks = labels(rows, h)
            for name, path in paths.items():
                if not os.path.exists(path):
                    p = sampled.walk(rows, rows.y, rows.ok, sampled.booster(device), rows.columns()) if name == "today" else learned(rows, *marks[name], device)
                    atomic_write(path, lambda f: np.save(f, p.astype(np.float32)))  # noqa: B023
                    log.info("%d bars: %s is learned from %d rows", h, name, rows.ok.sum() if name == "today" else (marks[name][1] < NEVER).sum())
            del rows, marks
        with open(table, "rb") as f:
            rows = pickle.load(f)
        yield h, rows, {name: np.load(path) for name, path in paths.items()}


def limit(rows, f, today, mine) -> np.ndarray:
    """[rows] how strong |f| has to be to be a bet, so that it is one as often as `today` [rows] asks for one in the WINDOW days before each midnight; NaN in the
    first MIN_DAYS."""
    k = np.flatnonzero(mine & np.isfinite(f) & (rows.at >= sampled.FIRST))
    k = k[np.argsort(rows.at[k], kind="stable")]
    day, t, size, asked = rows.world.day, rows.at[k], np.abs(f[k]), today[k] != 0
    out = np.full(len(day), np.nan)
    for d in range(len(day)) if len(t) else ():
        if day[d] - t[0] >= MIN_DAYS * DAY_MS:
            a, b = np.searchsorted(t, [day[d] - WINDOW * DAY_MS, day[d]])
            if b > a:
                out[d] = np.quantile(size[a:b], 1 - asked[a:b].mean())
    return out[np.maximum(np.searchsorted(day, rows.at, "right") - 1, 0)]


def books(rows, p: dict, mine) -> dict:
    """{rule: its bets} of the instruments `mine`; nobody trades before all limits are known."""
    f = {name: 2 * v.astype(float) - 1 for name, v in p.items()}
    today = np.where(mine[rows.j], sampled.direction(rows, p["today"].astype(float)), 0.0)
    least = {name: limit(rows, f[name], today, mine[rows.j]) for name in LABELS}
    ready = np.all([np.isfinite(v) for v in least.values()], axis=0)
    today = np.where(ready, today, 0.0)
    side = {name: np.where(ready & mine[rows.j] & (np.abs(f[name]) > least[name]), np.sign(f[name]), 0.0) for name in LABELS}
    out = {"today": sampled.bets(rows, today)} | {name: sampled.bets(rows, side[name]) for name in LABELS}
    out["reversing"] = held(rows, side["window"], f["window"], -least["window"])
    with np.errstate(divide="ignore", invalid="ignore"):
        out["today reversing"] = held(rows, today, f["today"], -2 * sampled.PER_SIDE / rows.usual)
    return {name: out[name] for name in ("today", *TRIALS, *OTHERS)}


def auc(y, p) -> float:
    """The share of pairs of a 1 and a 0 that p orders rightly."""
    y = y[np.argsort(p, kind="stable")]
    return float(np.cumsum(y == 0)[y == 1].sum() / max((y == 0).sum() * (y == 1).sum(), 1))


def run(root, out, cache, device: str, symbols=None, horizons=HORIZONS) -> dict:
    os.makedirs(out, exist_ok=True)
    trials, nets = [], {}
    for h, rows, p in forecasts(root, horizons, device, cache, symbols):
        marks, knows = labels(rows, h), {}
        for name, v in p.items():
            own = np.isfinite(v) & (marks[name][1] < NEVER) if name != "today" else np.zeros(len(v), bool)
            knows[name] = {"auc": sampled.skill(rows, v).get("auc"), "own": auc(marks[name][0][own], v[own]) if own.any() else None, "taught": int(own.sum())}
        knows |= {"reversing": knows["window"], "today reversing": knows["today"]}
        for book, mine in (("coins", rows.world.coin), ("other markets", ~rows.world.coin)):
            bets = books(rows, p, mine)
            daily = {rule: sampled.daily(rows.world, b, mine) for rule, b in bets.items()}
            if not all(r["gross"].any() for r in daily.values()):
                log.info("%s, %d bars ahead: a rule never trades, left out", book, h)
                continue
            first = max(np.argmax(r["gross"] > 0) for r in daily.values())
            for rule, r in daily.items():
                r = {k: v[first:] for k, v in r.items()}
                nets |= {f"{book}|{h}|{rule}|{k}": r[k] for k in ("day", "net", "before_costs", "fees")}
                trials.append({"book": book, "horizon": h, "rule": rule, **knows[rule], **record(r, bets[rule])})
                log.info("%-32s Sharpe %+.2f, before costs %+.2f", f"{book}|{h}|{rule}", trials[-1]["sharpe"], trials[-1]["sharpe_before_costs"])
    got = {book: report(book, trials, nets, TRIALS, "these labels help") for book in dict.fromkeys(t["book"] for t in trials)}
    atomic_write(os.path.join(out, "nets.npz"), lambda f: np.savez_compressed(f, **nets))
    atomic_write(os.path.join(out, "trials.json"), lambda f: f.write(json.dumps(trials, indent=1).encode()))
    atomic_write(os.path.join(out, "result.json"), lambda f: f.write(json.dumps(got, indent=1).encode()))
    return got


def report(book: str, trials, nets, counted, claim: str) -> dict:
    """Judges the rules `counted` of one book against `today` at the same horizon, and prints all; writes each trial's numbers into it."""
    mine = [t for t in trials if t["book"] == book]
    of = lambda t, k: nets[f"{book}|{t['horizon']}|{t['rule']}|{k}"]  # noqa: E731
    first = max(of(t, "day")[0] for t in mine)
    column = lambda ts, k: np.column_stack([of(t, k)[of(t, "day") >= first] for t in ts])  # noqa: E731
    twin = {t["horizon"]: t for t in mine if t["rule"] == "today"}
    new = [t for t in mine if t["rule"] != "today"]
    old = [twin[t["horizon"]] for t in new]
    gain, draws = bootstrap(column(old, "net"), column(new, "net"))
    before = sharpe(column(new, "before_costs")) - sharpe(column(old, "before_costs"))
    double = sharpe(column(new, "net") - column(new, "fees")) - sharpe(column(old, "net") - column(old, "fees"))
    for t, *v in zip(new, gain, before, double, p_of(draws)):
        t |= dict(zip(("gain", "gain_before_costs", "gain_double_costs", "p"), map(float, v)))
    pairs = [i for i, t in enumerate(new) if t["rule"] in counted]
    for i, q in zip(pairs, holm(p_of(draws[:, pairs]))):
        new[i] |= {"holm": float(q), "passes": bool(q < 0.05 and gain[i] > 0 and double[i] > 0)}
    print(f"\n{book}, {len(column(new, 'net'))} days")
    print(f"{'ahead':>5} {'':<16}{'AUC':>6}{'own':>6}{'taught':>9}{'Sharpe':>7}{'before':>7}{'x2':>7}{'turnover':>9}{'drawdown':>9}{'net':>6}{'bets':>8}{'days':>6}{'bps a bet':>10}"
          f"{'gain':>7}{'before':>7}{'x2':>7}{'p':>7}{'Holm':>7}")
    for t in mine:
        print(f"{t['horizon']:>5} {t['rule']:<16}{t['auc']:>6.3f}{t['own'] or np.nan:>6.3f}{t['taught']:>9}{t['sharpe']:>+7.2f}{t['sharpe_before_costs']:>+7.2f}{t['sharpe_double_costs']:>+7.2f}"
              f"{t['turnover_per_year']:>9.0f}{t['max_drawdown']:>9.0%}{t['net_exposure']:>+6.2f}{t['bets']:>8.0f}{t['days_held']:>6.1f}{t['per_bet']:>10.1f}", end="")
        print("" if "gain" not in t else f"{t['gain']:>+7.2f}{t['gain_before_costs']:>+7.2f}{t['gain_double_costs']:>+7.2f}{t['p']:>7.3f}"
              + (f"{t['holm']:>7.3f}" + "  PASSES" * t["passes"] if "holm" in t else ""))
    print("by year: " + " ".join(f"{y:>6}" for y in mine[0]["yearly"]))
    for t in mine:
        print(f"{t['horizon']:>5} {t['rule']:<16}" + " ".join(f"{t['yearly'].get(y, np.nan):>+6.2f}" for y in mine[0]["yearly"]))
    out = {}
    for name in ("all", *dict.fromkeys(t["rule"] for t in new)):
        k = pairs if name == "all" else [i for i, t in enumerate(new) if t["rule"] == name]
        x = draws[:, k].mean(axis=1)
        out[name] = {"gain": float(gain[k].mean()), "interval": np.quantile(x, [0.025, 0.975]).tolist(), "p": float(p_of(x[:, None])[0]),
                     "gain_before_costs": float(before[k].mean()), "gain_double_costs": float(double[k].mean())}
        print(f"{name:<16} mean gain {out[name]['gain']:+.3f}, 95% [{out[name]['interval'][0]:+.3f}, {out[name]['interval'][1]:+.3f}], p {out[name]['p']:.3f}, "
              f"before costs {out[name]['gain_before_costs']:+.3f}, at double costs {out[name]['gain_double_costs']:+.3f}")
    a = out["all"]
    out["passes"] = bool(a["gain"] > 0 and a["p"] < 0.05 and a["gain_double_costs"] > 0)
    if book == "coins":
        print(claim if out["passes"] else f"no proof: {claim}")
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--cache", required=True)
    a.add_argument("--device", default="cpu")
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    background()
    run(a.root, a.out, a.cache, a.device)


if __name__ == "__main__":
    main()
