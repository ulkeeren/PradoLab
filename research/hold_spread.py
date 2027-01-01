r"""Harder to get in than to stay in: the buy/hold spread of Novy-Marx and Velikov on our dollar bar models (TG-93).

    python -m research.hold_spread --root E:\tgdata --out E:\tgdata\xs\runs\hold-tg93 --cache FOLDER [--device cuda]
    needs: python -m pradolab.xs.dollar build. FOLDER keeps the forecasts, so that the rules can be run again without training.

Novy-Marx, Velikov 2016, "A Taxonomy of Anomalies and Their Trading Costs" (RFS 29): buy what enters the top 10% of a signal, keep it until it
leaves the top 20% (signals that turn over slowly) or the top half (fast ones). Of their three ways to save costs this one did best.
The models are `direction` of xs/sampled.py (TG-85): one for all instruments, all inputs, triple-barrier labels, a refit every 91 days, 7 bps a
side, the next fine bar's close, funding. Each is trained once; only what is done with its forecasts differs.
Fixed before the first run:
- today: in when the expected move pays the round trip, out at the barrier; if the same side is asked for there, it goes on.
- 10/20, 10/50, 30/50, the three spreads of the paper (sections 5.1 and 6.3): in when today's rule would go in AND the forecast is among the strongest
  10% (30%) of its side, out at the first bar whose forecast is not among the strongest 20% of that side any more, or (50) has changed sides.
  No barrier. The other side's entry closes and opens at once.
- How strong: |2 P(up) - 1| against those of all instruments of the same book in the WINDOW days before the last midnight, both sides together (the
  strongest 10% of a side: the strongest 20% of all). Nothing is traded by any rule before there are MIN_DAYS of them.
- XGBoost and the line, labels over 25 bars (about a day) and 175 (about a week): 4 models x 3 spreads = 12 pairs with today's rule.
- To see where a gain comes from, counted nowhere: 10/10 (the paper's plain sort: one threshold, the same exit) and 10/barrier (strict entry, today's exit).
What counts: the spread helps if the mean gain in Sharpe over the 12 pairs is above zero with p < 5% (bootstrap of blocks of 20 days, the same days
for all) AND the mean gain at double costs is above zero. A single pair counts only with p < 5% after Holm's correction for the 12 and a gain at double
costs. The verdict is that of the coins, 2021 on. Stocks, metals, oil and currencies have a year of trades: the same table, no verdict.
"""
import argparse
import copy
import json
import logging
import os
import pickle
from types import SimpleNamespace

import numpy as np

from pradolab.backtest.compare import sharpe_diff
from pradolab.backtest.data import DAY_MS
from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import lab, sampled
from research.chain_models import HORIZONS, alone, bootstrap, holm, p_of
from research.coin_cap import sharpe

log = logging.getLogger("pradolab.hold")

SPREADS = {"10/20": (0.10, 0.20), "10/50": (0.10, 0.50), "30/50": (0.30, 0.50)}
OTHERS = {"10/10": (0.10, 0.10), "10/barrier": (0.10, None)}
WINDOW, MIN_DAYS = 91, 30
KEPT = ("j", "at", "t1", "ok", "usual", "price", "filled")


def kept(rows, p: dict) -> SimpleNamespace:
    """What the rules need of sampled.Rows, and the forecasts."""
    world = copy.copy(rows.world)
    world.fine = {}  # gigabytes that the rules do not need
    return SimpleNamespace(world=world, of=rows.of, p=p, skill={name: sampled.skill(rows, v) for name, v in p.items()},
                           **{k: np.array(getattr(rows, k)) for k in KEPT})


def forecasts(root, horizons, device: str, cache, symbols=None):
    """(horizon, kept rows) one after the other; what the folder `cache` has is not trained again."""
    paths, world = {h: os.path.join(cache, f"forecasts-{h}.pkl") for h in horizons}, None
    os.makedirs(cache, exist_ok=True)
    for h, path in paths.items():
        if os.path.exists(path):
            continue
        world = world or sampled.World(root, symbols)
        rows = sampled.Rows(world, "dollar", horizon=h)
        log.info("%d bars ahead: %d instruments, %d rows", h, len(world.names), len(rows.at))
        p = {name: sampled.walk(rows, rows.y, rows.ok, fit, rows.columns()) for name, fit in (("xgb", sampled.booster(device)), ("line", sampled.line))}
        atomic_write(path, lambda f: pickle.dump(kept(rows, p), f, protocol=5))
        del rows
    del world
    for h, path in paths.items():
        with open(path, "rb") as f:
            yield h, pickle.load(f)


def levels(rows, f, may, parts) -> np.ndarray:
    """[days x parts] how strong a forecast has to be to belong to the strongest `part` of its side, by the forecasts of the WINDOW days before
    each midnight; NaN until there are MIN_DAYS of them. One half: any forecast of that side."""
    k = np.flatnonzero(may & np.isfinite(f))
    k = k[np.argsort(rows.at[k], kind="stable")]
    day, t, size = rows.world.day, rows.at[k], np.abs(f[k])
    out, parts = np.full((len(day), len(parts)), np.nan), np.asarray(parts)
    for d in range(len(day)) if len(t) else ():
        if day[d] - t[0] >= MIN_DAYS * DAY_MS:
            a, b = np.searchsorted(t, [day[d] - WINDOW * DAY_MS, day[d]])
            if b > a:
                out[d] = np.quantile(size[a:b], 1 - 2 * parts) * (parts < 0.5)
    return out


def held(rows, enter, f, least) -> dict:
    """The bets of the spread: in where `enter` [rows] says 1 or -1, out at the first later bar at which the forecast for that side is below `least`
    [rows] or not known. In the form of sampled.bets."""
    weight, out = sampled.weights(rows, enter), []
    may = sampled.weights(rows, np.ones(len(rows.at))) > 0
    for j, s in rows.of.items():
        go, last = np.flatnonzero(weight[s] > 0), s.stop - s.start - 1
        leave = {side: np.flatnonzero(~(may[s] & (side * f[s] >= least[s]))) for side in (1, -1)}
        i = 0
        while i < len(go) and go[i] < last:
            a = go[i]
            side = int(enter[s][a])
            k = np.searchsorted(leave[side], a, "right")
            b = leave[side][k] if k < len(leave[side]) else last
            out.append((j, s.start + a, s.start + b, side))
            i = np.searchsorted(go, b)
    j, a, b, side = np.array(out, int).reshape(-1, 4).T
    return {"j": j, "in": rows.filled[a], "out": rows.filled[b], "p_in": rows.price[a], "p_out": rows.price[b], "side": side.astype(float), "w": weight[a],
            "fees": np.full(len(a), 2 * sampled.PER_SIDE)}


def books(rows, p, book) -> dict:
    """{rule: (daily returns, bets)} of the instruments `book`, from the first day on that all rules know what is strong."""
    world, f = rows.world, 2 * p - 1
    today = np.where(book[rows.j], sampled.direction(rows, p), 0.0)
    parts = sorted({x for pair in (SPREADS | OTHERS).values() for x in pair if x is not None})
    strong = levels(rows, f, (sampled.weights(rows, np.ones(len(rows.at))) > 0) & book[rows.j], parts)
    if not np.isfinite(strong).any():
        return {}
    day = world.day[np.argmax(np.isfinite(strong[:, 0]))]
    strong = strong[np.maximum(np.searchsorted(world.day, rows.at, "right") - 1, 0)]
    today = np.where(np.isfinite(strong[:, 0]), today, 0.0)
    bets = {"today": sampled.bets(rows, today)}
    for name, (buy, hold) in (SPREADS | OTHERS).items():
        enter = np.where(np.abs(f) > strong[:, parts.index(buy)], today, 0.0)
        bets[name] = sampled.bets(rows, enter) if hold is None else held(rows, enter, f, strong[:, parts.index(hold)])
    out = {}
    for name, b in bets.items():
        r = sampled.daily(world, b, book)
        out[name] = {k: v[r["day"] >= day] for k, v in r.items()}, b
    return out


def record(r: dict, b: dict) -> dict:
    """One trial's numbers; `per_bet`: what a dollar in a bet earned before costs and funding, in bps; a bet that goes on past its barrier is one bet."""
    k = np.flatnonzero(b["out"] > b["in"])
    w, n = b["w"][k], b["fees"][k].sum() / (2 * sampled.PER_SIDE)
    made, days = b["side"][k] * (b["p_out"][k] / b["p_in"][k] - 1), (b["out"][k] - b["in"][k]) / DAY_MS
    return {**lab.summary(r["net"], r), "sharpe_double_costs": alone(r["net"] - r["fees"]), "yearly": lab.yearly(r["day"], r["net"]), "bets": float(n),
            "days_held": float(days.sum() / max(n, 1)), "per_bet": float(1e4 * (w * made).sum() / max((w * b["fees"][k]).sum() / (2 * sampled.PER_SIDE), 1e-300))}


def run(root, out, cache, device: str, symbols=None, horizons=HORIZONS) -> dict:
    os.makedirs(out, exist_ok=True)
    trials, nets = [], {}
    for h, rows in forecasts(root, horizons, device, cache, symbols):
        for model, p in rows.p.items():
            for book, mine in (("coins", rows.world.coin), ("other markets", ~rows.world.coin)):
                for rule, (r, b) in books(rows, p, mine).items():
                    key = f"{book}|{h}|{model}|{rule}"
                    nets |= {f"{key}|{k}": r[k] for k in ("day", "net", "before_costs", "fees")}
                    trials.append({"book": book, "horizon": h, "model": model, "rule": rule, "skill": rows.skill[model], **record(r, b)})
                    t = trials[-1]
                    log.info("%-32s Sharpe %+.2f, before costs %+.2f, %.0f trades a year", key, t["sharpe"], t["sharpe_before_costs"], t["turnover_per_year"])
    got = {book: report(book, trials, nets) for book in dict.fromkeys(t["book"] for t in trials)}
    atomic_write(os.path.join(out, "nets.npz"), lambda f: np.savez_compressed(f, **nets))
    atomic_write(os.path.join(out, "trials.json"), lambda f: f.write(json.dumps(trials, indent=1).encode()))
    atomic_write(os.path.join(out, "result.json"), lambda f: f.write(json.dumps(got, indent=1).encode()))
    return got


def report(book: str, trials, nets) -> dict:
    """Judges the pairs of one book and prints them; writes each pair's numbers into its trial."""
    mine = [t for t in trials if t["book"] == book]
    twin = {(t["horizon"], t["model"]): t for t in mine if t["rule"] == "today"}
    of = lambda t, k: nets[f"{book}|{t['horizon']}|{t['model']}|{t['rule']}|{k}"]  # noqa: E731
    pairs = [t for t in mine if t["rule"] in SPREADS]
    first = max(of(t, "day")[0] for t in pairs)
    column = lambda ts, k: np.column_stack([of(t, k)[of(t, "day") >= first] for t in ts])  # noqa: E731
    old = [twin[t["horizon"], t["model"]] for t in pairs]
    gain, draws = bootstrap(column(old, "net"), column(pairs, "net"))
    double = sharpe(column(pairs, "net") - column(pairs, "fees")) - sharpe(column(old, "net") - column(old, "fees"))
    for t, o, g, g2, p, q in zip(pairs, old, gain, double, p_of(draws), holm(p_of(draws))):
        t |= {"gain": float(g), "gain_double_costs": float(g2), "p": float(p), "holm": float(q), "passes": bool(q < 0.05 and g > 0 and g2 > 0),
              "p_ledoit_wolf": sharpe_diff(of(t, "net"), of(o, "net"))[1]}
    print(f"\n{book}, {len(column(pairs, 'net'))} days")
    print(f"{'ahead':>5} {'model':<6}{'rule':<11}{'Sharpe':>7}{'before':>7}{'x2':>7}{'turnover':>9}{'gross':>6}{'net':>6}"
          f"{'drawdown':>9}{'(same vol)':>11}{'bets':>8}{'days':>6}{'bps a bet':>10}{'gain':>7}{'x2':>7}{'p':>7}{'Holm':>7}{'LW':>7}")
    for t in mine:
        vol = twin[t["horizon"], t["model"]]["vol"] / t["vol"] if t["vol"] > 0 else np.nan
        same = np.cumprod(1 + vol * of(t, "net"))
        t["max_drawdown_same_vol"] = float((same / np.maximum(np.maximum.accumulate(same), 1) - 1).min())
        print(f"{t['horizon']:>5} {t['model']:<6}{t['rule']:<11}{t['sharpe']:>+7.2f}{t['sharpe_before_costs']:>+7.2f}{t['sharpe_double_costs']:>+7.2f}"
              f"{t['turnover_per_year']:>9.0f}{t['gross']:>6.2f}{t['net_exposure']:>+6.2f}{t['max_drawdown']:>9.0%}{t['max_drawdown_same_vol']:>11.0%}"
              f"{t['bets']:>8.0f}{t['days_held']:>6.1f}{t['per_bet']:>10.1f}", end="")
        print("" if "gain" not in t else f"{t['gain']:>+7.2f}{t['gain_double_costs']:>+7.2f}{t['p']:>7.3f}{t['holm']:>7.3f}{t['p_ledoit_wolf']:>7.3f}"
              + "  PASSES" * t["passes"])
    print("by year: " + " ".join(f"{y:>6}" for y in mine[0]["yearly"]))
    for t in mine:
        print(f"{t['horizon']:>5} {t['model']:<6}{t['rule']:<11}" + " ".join(f"{v:>+6.2f}" for v in t["yearly"].values()))
    out = {}
    for name, k in {"all": slice(None), **{r: [i for i, t in enumerate(pairs) if t["rule"] == r] for r in SPREADS}}.items():
        x = draws[:, k].mean(axis=1)
        out[name] = {"gain": float(gain[k].mean()), "interval": np.quantile(x, [0.025, 0.975]).tolist(), "p": float(p_of(x[:, None])[0]),
                     "gain_double_costs": float(double[k].mean())}
        print(f"{name:<6} mean gain {out[name]['gain']:+.3f}, 95% [{out[name]['interval'][0]:+.3f}, {out[name]['interval'][1]:+.3f}], p {out[name]['p']:.3f}, "
              f"at double costs {out[name]['gain_double_costs']:+.3f}")
    a = out["all"]
    out["passes"] = bool(a["gain"] > 0 and a["p"] < 0.05 and a["gain_double_costs"] > 0)
    if book == "coins":
        print("the spread helps" if out["passes"] else "no proof that the spread helps")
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
