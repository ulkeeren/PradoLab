r"""The worst 5% of the next day: can XGBoost tell it better than a line drawn at a multiple of volatility? (TG-105)

    python -m research.worst_day --root E:\tgdata --out E:\tgdata\xs\runs\worst-tg105 [--device cuda]
    needs: python -m pradolab.xs.dollar build

What is forecast: the 5% and the 95% quantile of the return over the next 25 dollar bars (about a day), from the next fine bar's close to the close
of the fine bar after the 25th: where a long, and where a short, ends in its worst day of twenty. A walk forward as in xs/sampled.py: a refit
every 91 days from 2021 on, out of what was over by then; all instruments in one model, the return in units of the volatility known at the time.
Fixed before the first run. The forecasts:
- `normal`: 1.645 volatilities, the line of TG-102 (volatility of the last 100 bars).
- `scaled`: as many volatilities as the days known by the refit say. Fat tails are then no longer news: this is the line to beat.
- `vol`: XGBoost with the quantile loss and the volatility inputs alone (`VOL`).
- `all`: the same with every input (price, flow, funding, positioning).
Judged by the pinball loss, in volatilities, so that each instrument counts alike: the mean of a day's rows, the days compared in pairs (stationary
bootstrap), coins and the rest apart. A Sharpe ratio would say nothing here: a forecast of the tail has no side to trade. `all` or `vol` passes where
its loss is below `scaled`'s with p < 5% after Holm over the 8 comparisons, and the loss in basis points is not higher. `beyond` must be near 5%.
"""
import argparse
import json
import logging
import os

import numpy as np

from pradolab.backtest.compare import paired, pinball
from pradolab.backtest.data import DAY_MS
from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import sampled
from research.chain_models import holm

log = logging.getLogger("pradolab.worst")

AHEAD, TAILS = 25, (0.05, 0.95)
NORMAL = 1.6449
VOL = ("vol_20", "vol_100", "range_1", "cs", "roll", "size", "day_sin", "day_cos", "week_sin", "week_cos")


def ahead(rows, n: int = AHEAD):
    """Puts the return over the next n bars, in volatilities, in the place of the triple barrier: `z`, `unit` (one volatility), and when it was over."""
    size = len(rows.at)
    rows.z, rows.unit, end, ok = np.full(size, np.nan), rows.sigma * np.sqrt(n), np.full(size, np.iinfo(np.int64).max), np.zeros(size, bool)
    for j, s in rows.of.items():
        at, price, filled = rows.at[s], rows.price[s], rows.filled[s]
        k = np.arange(len(at) - n)
        if not len(k):
            continue
        i = s.start + k
        rows.z[i] = np.log(price[k + n] / price[k]) / rows.unit[i]
        end[i] = filled[k + n]
        ok[i] = filled[k + n] > at[k + n]  # the last bars of all have no fine bar after them
        if rows.world.coin[j]:
            holes = np.cumsum(np.diff(at, prepend=at[0]) > sampled.HOLE)
            ok[i] &= holes[k + n] == holes[k]
    rows.end, rows.ok, rows.w = end, ok & np.isfinite(rows.z), np.ones(size, np.float32)  # all overlap alike


def scaled(q: float):
    """As many volatilities as the days so far say."""
    def fit(X, y, w):
        k = float(np.quantile(y, q))
        return lambda Q: np.full(len(Q), k)
    return fit


def judge(rows, p: dict, q: float, mine) -> dict:
    """Each forecast's loss over the rows `mine`, where all of them exist, and its days against `scaled`'s."""
    k = np.flatnonzero(mine & np.all([np.isfinite(v) for v in p.values()], axis=0))
    day, at = np.unique(rows.at[k] // DAY_MS, return_inverse=True)
    daily = lambda v: np.bincount(at, v) / np.bincount(at)  # noqa: E731
    year = (day * DAY_MS).astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    of, out = {}, {"rows": len(k), "days": len(day)}
    for name, v in p.items():
        loss = pinball(rows.z[k], v[k], q)
        of[name] = daily(loss), daily(loss * rows.unit[k] * 1e4)
        gone = daily((rows.z[k] < v[k]) if q < 0.5 else (rows.z[k] > v[k]))
        out[name] = {"loss": float(of[name][0].mean()), "loss_bps": float(of[name][1].mean()), "beyond": float(gone.mean()),
                     "beyond_by_year": {int(y): float(gone[year == y].mean()) for y in np.unique(year)}}
    for name in p:
        a, b = of[name], of["scaled"]
        if name != "scaled":
            gain, t, pv = paired(b[0], a[0])
            out[name] |= {"gain": gain / out["scaled"]["loss"], "t": t, "p": pv, "gain_bps": 1 - out[name]["loss_bps"] / out["scaled"]["loss_bps"],
                          "years_better": f"{sum(a[0][year == y].mean() < b[0][year == y].mean() for y in np.unique(year))} of {len(np.unique(year))}"}
    return out


def run(root, out, device: str, symbols=None) -> list[dict]:
    os.makedirs(out, exist_ok=True)
    world = sampled.World(root, symbols)
    rows = sampled.Rows(world, "dollar", horizon=AHEAD)
    ahead(rows)
    names = np.array(rows.names)
    log.info("%d instruments, %d rows, %d of them labelled", len(world.names), len(rows.at), rows.ok.sum())
    coin, found = np.zeros(len(rows.at), bool), []
    for j, s in rows.of.items():
        coin[s] = world.coin[j]
    for q in TAILS:
        xgb = sampled.booster(device, "reg:quantileerror", quantile_alpha=q)
        p = {"normal": np.full(len(rows.at), NORMAL * np.sign(q - 0.5)), "scaled": sampled.walk(rows, rows.z, rows.ok, scaled(q), np.arange(1)),
             "vol": sampled.walk(rows, rows.z, rows.ok, xgb, np.flatnonzero(np.isin(names, VOL))),
             "all": sampled.walk(rows, rows.z, rows.ok, xgb, np.arange(len(names)))}
        atomic_write(os.path.join(out, f"forecasts-{q}.npz"), lambda f: np.savez_compressed(f, **{k: v.astype(np.float32) for k, v in p.items()}))  # noqa: B023
        for group, mine in (("coins", coin), ("others", ~coin)):
            if (mine & rows.ok).any():
                found.append({"tail": q, "group": group, **judge(rows, p, q, mine)})
    tests = [(r, name) for r in found for name in ("vol", "all")]
    for (r, name), pv in zip(tests, holm([r[name]["p"] for r, name in tests])):
        m = r[name]
        m["p_holm"], m["passes"] = float(pv), bool(m["gain"] > 0 and pv < 0.05 and m["gain_bps"] >= 0)
    atomic_write(os.path.join(out, "trials.json"), lambda f: f.write(json.dumps(found, indent=1).encode()))
    return found


def show(found: list[dict]):
    for r in found:
        print(f"\n{r['tail']:.0%} tail, {r['group']}: {r['rows']} rows, {r['days']} days")
        print(f"{'':9}{'loss':>8}{'bps':>8}{'beyond':>9}{'gain':>8}{'t':>7}{'Holm p':>8}  years better")
        for name in ("normal", "scaled", "vol", "all"):
            m = r[name]
            more = f"{m['gain']:8.1%}{m['t']:7.1f}{m.get('p_holm', m['p']):8.3f}  {m['years_better']}{'  PASSES' * m.get('passes', False)}" if "gain" in m else ""
            print(f"{name:9}{m['loss']:8.4f}{m['loss_bps']:8.1f}{m['beyond']:9.1%}{more}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--symbols")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    background()
    show(run(a.root, a.out, a.device, a.symbols and a.symbols.split(",")))


if __name__ == "__main__":
    main()
