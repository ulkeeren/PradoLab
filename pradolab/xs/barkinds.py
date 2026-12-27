"""One XGBoost, many ways to cut the same trades into bars (TG-90).

    python -m pradolab.xs.barkinds kinds --root E:\\tgdata --out E:\\tgdata\\xs\\runs\\bars-tg90-kinds [--device cuda]
    python -m pradolab.xs.barkinds sizes --root E:\\tgdata --out E:\\tgdata\\xs\\runs\\bars-tg90-sizes [--device cuda]
    needs: python -m pradolab.xs.dollar build --root E:\\tgdata --folder fine

The model is `direction` of xs/sampled.py: XGBoost for all instruments together, all inputs, triple-barrier labels, a refit every
91 days, 7 bps a side. All bars are put together from the same fine bars, 1,000 a day. Fixed before the first run, 19 trials:
- kinds: dollar, hourly and the ten of `dollar.INFORMED`, each about 25 bars a day, labels over 25 bars, every instrument.
- sizes: dollar bars, 25, 100, 200 and 500 a day. Once with labels over 25 bars, so that smaller bars also mean a shorter bet; once
  with labels over one day, so that only the sampling differs. On the COINS and OTHERS with the most traded dollars: 500 bars a day
  of all instruments are more than this computer can hold. Smaller bars also get the long windows of the 25 (sampled.inputs).
How to read it: the main measure is the daily return after costs against the 25 dollar bars of the same study, day by day. An AUC
compares only labels over the same time. Smaller bars trade more, and 7 bps is too little for thin markets: the same table once more
at 10, 15 and 20 bps, and the cost at which nothing is left (nets.npz has the returns before and after costs). Papers in which range
and CUSUM bars win leave out slippage or funding, or fill an order at the price that gave the signal; here it is filled at the next
fine bar's close and pays funding. The 40 are today's largest: levels flatter, differences between two sizes hardly.
A trial that is in trials.json is not run again.
"""
import argparse
import json
import logging
import os

import numpy as np
import pyarrow.parquet as pq

from ..record.backfill import background
from ..record.store import atomic_write
from . import dollar, sampled

log = logging.getLogger("pradolab.bars")

COINS, OTHERS = 30, 10
KINDS = [{"bars": k, "per_day": 25, "horizon": 25} for k in ("dollar", "time", *dollar.INFORMED)]
SIZES = [{"bars": "dollar", "per_day": n, "horizon": h} for n in (25, 100, 200, 500) for h in dict.fromkeys((25, n))]


def largest(root) -> list[str]:
    """The coins and the other instruments with the most traded dollars."""
    with open(os.path.join(root, "bars", "dollar", "kinds.json"), encoding="utf-8") as f:
        kinds = json.load(f)
    total = {}
    for exchange in (dollar.HISTORY, dollar.TRADFI):
        folder = os.path.dirname(dollar.out_path(root, exchange, "x"))
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
            t = pq.read_table(os.path.join(folder, name), columns=["symbol", "usd"]).group_by("symbol").aggregate([("usd", "sum")])
            for s, usd in zip(t["symbol"].to_pylist(), t["usd_sum"].to_pylist()):
                total[s] = total.get(s, 0.0) + usd
    coin = {s: kinds.get(s, "COIN") == "COIN" for s in total}
    rank = sorted(total, key=total.get, reverse=True)
    return [s for s in rank if coin[s]][:COINS] + [s for s in rank if not coin[s]][:OTHERS]


def run(root, out, todo: list[dict], symbols=None, device: str = "cpu") -> dict:
    os.makedirs(out, exist_ok=True)
    trials, series = os.path.join(out, "trials.json"), os.path.join(out, "nets.npz")
    done, nets = {"trials": [], "shape": []}, {}
    if os.path.exists(trials):
        with open(trials, encoding="utf-8") as f:
            done = json.load(f)
        with np.load(series) as z:
            nets = dict(z)
    todo = [p for p in todo if p not in [t["params"] for t in done["trials"]]]
    if not todo:
        return done
    world = sampled.World(root, symbols, "fine")
    day = world.day[np.searchsorted(world.day, sampled.FIRST):-1]
    if len(nets.setdefault("day", day)) != len(day):
        raise SystemExit(f"{out} ends on another day than the bars do now: start a new folder")
    log.info("%d instruments, %d of them not coins, %d trials", len(world.names), (~world.coin).sum(), len(todo))
    for params in todo:
        rows = sampled.Rows(world, params["bars"], params["per_day"], params["horizon"])
        log.info("%s: %d bars, %d inputs", params, len(rows.at), len(rows.names))
        p = sampled.walk(rows, rows.y, rows.ok, sampled.booster(device), rows.columns())
        b = sampled.bets(rows, sampled.direction(rows, p))
        books = {"coins": sampled.daily(world, b, world.coin), "other markets": sampled.daily(world, b, ~world.coin)}
        for name, r in books.items():
            for k in ("net", "before_costs"):
                nets[f"{len(done['trials'])}|{name}|{k}"] = r[k]
        done["trials"].append({**sampled.record("bars", params, books, sampled.skill(rows, p)), "rows": len(rows.at), "bets": len(b["j"])})
        done["shape"].append(rows.stats)
        atomic_write(series, lambda f: np.savez_compressed(f, **nets))  # first: a line in trials.json has its returns
        atomic_write(trials, lambda f: f.write(json.dumps(done, indent=1).encode()))
        del rows, p, b
    return done


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("study", choices=("kinds", "sizes"))
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="cpu")
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    background()
    if a.study == "kinds":
        run(a.root, a.out, KINDS, None, a.device)
    else:
        run(a.root, a.out, SIZES, largest(a.root), a.device)


if __name__ == "__main__":
    main()
