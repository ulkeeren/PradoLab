"""How much of pradolab.xs.limits hangs on its fill rule (TG-108): the saved forecasts again, a resting order filled only once the price
trades 1, 5 or 10 bps beyond it. No new trials: nothing here is chosen by its result.

    python -m research.limits_fill E:\\tgdata E:\\tgdata\\xs\\runs\\limits-tg108      writes fill.json there; about 25 minutes
"""
import json
import logging
import sys

import numpy as np

from pradolab.record.backfill import background
from pradolab.xs import lab, limits, sampled


def main():
    root, out = sys.argv[1:]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    background()
    world, found = sampled.World(root, None, "fine"), []
    for per_day in (25, 100):
        rows = sampled.Rows(world, "dollar", per_day, limits.HORIZON)
        p = np.load(f"{out}/p-{per_day}.npy")
        if len(p) != len(rows.at):
            raise SystemExit("the bars have changed since the forecasts were saved")
        side = sampled.direction(rows, p)
        for limits.THROUGH in (1e-4, 5e-4, 1e-3):
            (bets, orders), = limits.books(rows, side, [world.grid // per_day])
            r = sampled.daily(world, bets, world.coin)
            net, before = (float(r[k].mean() / r[k].std() * lab.YEAR ** 0.5) for k in ("net", "before_costs"))
            found.append({"per_day": per_day, "through_bps": limits.THROUGH * 1e4, "book": "coins", "sharpe": net, "before": before,
                          **limits.told(orders, bets, world.coin)})
            logging.info(json.dumps(found[-1]))
    with open(f"{out}/fill.json", "w", encoding="utf-8") as f:
        json.dump(found, f, indent=1)


if __name__ == "__main__":
    main()
