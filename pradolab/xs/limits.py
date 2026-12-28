"""The short bets of TG-90 with limit orders in place of market orders (TG-108).

    python -m pradolab.xs.limits --root E:\\tgdata --out E:\\tgdata\\xs\\runs\\limits-tg108 [--device cuda]

Smaller bars gave the better forecast before costs, and 7 bps a side took all of it. A resting order pays 2. What it costs instead is
that it is filled when the price comes to it: the bets that run away at once are missed, those that go wrong are not. A backtest that
fills every order at the maker's fee leaves exactly this out.

Fixed before the first run, 12 trials: MODELS x (market, limit for 1 bar, limit for 5 bars). The forecasts, the threshold and so the
signals are the same for all three; only the order differs.
- The order rests at the close of the fine bar after the signal, the price at which the market order is filled.
- It is filled at that price once a later fine bar trades at least THROUGH beyond it. A touch is not enough: who stood before us in the
  queue is unknown.
- An entry that waited in vain, or until its bet is over, is cancelled and nothing is held. An exit that waited in vain is sold at the
  market for PER_SIDE.
- `control`: the same moments with sides drawn at random. It has to lose about its fees; if it earns, the simulation is wrong.
Not known: the order book of the past, old tick sizes. The instruments are today's: levels flatter.
"""
import argparse
import json
import logging
import os

import numpy as np

from ..record.backfill import background
from ..record.store import atomic_write
from . import barkinds, sampled

log = logging.getLogger("pradolab.bars")

MAKER, THROUGH, HORIZON = 2e-4, 1e-4, 25
MODELS = [(25, "all"), (100, "all"), (200, "all"), (500, "largest")]  # bars a day; 500 of all instruments do not fit into this computer
WAITS = (1, 5)  # bars of the model


def fill(fine: dict, i: int, buy: bool, wait: int, end: int | None = None) -> int:
    """The fine bar that fills an order resting at the close of fine bar `i`: one of the next `wait` and before `end`; -1: none."""
    s, limit = slice(i + 1, min(i + 1 + wait, len(fine["close"]) if end is None else end)), fine["close"][i]
    hit = np.flatnonzero(fine["low"][s] < limit * (1 - THROUGH) if buy else fine["high"][s] > limit * (1 + THROUGH))
    return i + 1 + int(hit[0]) if len(hit) else -1


def quotes(fine: dict, at, t1, side, go, wait: int) -> tuple[list, list]:
    """One instrument's bets (row, in, out, price in, price out, fees), and its entry orders (row, filled, what the bet made from the
    limit to its end, held or not). `go`: the rows that may bet; `wait` in fine bars. One bet at a time, as in sampled.turns."""
    t, close, start = fine["t_close"], fine["close"], at[go]
    seen = np.minimum(np.searchsorted(t, at, "right"), len(t) - 1)  # the fine bar at whose close the order is there
    bets, orders, held, i = [], [], None, 0
    while i < len(go):
        a = go[i]
        b, way, f0, f1 = t1[a], side[a], seen[a], seen[t1[a]]
        if held is None:
            k = fill(fine, f0, way > 0, wait, f1)
            orders.append((a, k >= 0, way * (close[f1] / close[f0] - 1)))
            if k < 0:
                i = max(int(np.searchsorted(start, t[min(f0 + wait, f1)])), i + 1)
                continue
            held = t[k], close[f0], MAKER
        i = int(np.searchsorted(go, b))
        if i < len(go) and go[i] == b and side[b] == way:  # asks for the same again: goes on without an order
            bets.append((a, held[0], t[f1], held[1], close[f1], held[2]))
            held = t[f1], close[f1], 0.0
            continue
        k = fill(fine, f1, way < 0, wait)
        z, price, fee = (k, close[f1], MAKER) if k >= 0 else (last := min(f1 + wait, len(t) - 1), close[last], sampled.PER_SIDE)
        bets.append((a, held[0], t[z], held[1], price, held[2] + fee))
        held = None
    return bets, orders


def books(rows, side, waits) -> list[tuple[dict, dict]]:
    """For each wait (fine bars): the bets as sampled.daily reads them, and the entry orders."""
    world, weight = rows.world, sampled.weights(rows, side)
    out = [([], []) for _ in waits]
    for name, fine in world.chunks(world.names):
        j = world.names.index(name)
        if (s := rows.of.get(j)) is None:
            continue
        at, t1, way, go = np.array(rows.at[s]), np.array(rows.t1[s]), np.asarray(side[s]), np.flatnonzero(weight[s] > 0)
        for (bets, orders), wait in zip(out, waits):
            b, o = quotes(fine, at, t1, way, go, wait)
            bets += [(j, way[x[0]], weight[s.start + x[0]], *x[1:]) for x in b]
            orders += [(j, *x[1:]) for x in o]
    done = []
    for bets, orders in out:
        c, o = np.array(bets, float).reshape(-1, 8).T, np.array(orders, float).reshape(-1, 3).T
        done.append(({"j": c[0].astype(int), "side": c[1], "w": c[2], "in": c[3].astype(np.int64), "out": c[4].astype(np.int64), "p_in": c[5],
                      "p_out": c[6], "fees": c[7]}, {"j": o[0].astype(int), "filled": o[1] > 0, "made": o[2]}))
    return done


def told(orders: dict, bets: dict, book) -> dict:
    """What became of the entry orders of `book`, in basis points of the bet."""
    k, x = book[orders["j"]], book[bets["j"]]
    if not k.any() or not x.any():
        return {}
    yes, made = orders["filled"][k], orders["made"][k] * 1e4
    ends = bets["fees"][x] > MAKER * 1.5  # the bets that end with an order: maker twice, or once at the market
    return {"orders": int(k.sum()), "filled": float(yes.mean()), "filled_made_bps": float(made[yes].mean()) if yes.any() else None,
            "missed_made_bps": float(made[~yes].mean()) if (~yes).any() else None,
            "exits_at_market": float((bets["fees"][x][ends] >= sampled.PER_SIDE).mean()) if ends.any() else None}


def run(root, out, models=MODELS, device: str = "cpu") -> dict:
    os.makedirs(out, exist_ok=True)
    trials, series = os.path.join(out, "trials.json"), os.path.join(out, "nets.npz")
    done, nets = {"trials": [], "control": []}, {}
    if os.path.exists(trials):
        with open(trials, encoding="utf-8") as f:
            done = json.load(f)
        with np.load(series) as z:
            nets = dict(z)
    world, which = None, None
    for per_day, those in models:
        if any(t["params"]["per_day"] == per_day for t in done["trials"]):
            continue
        if which != those:
            world, which = sampled.World(root, barkinds.largest(root) if those == "largest" else None, "fine"), those
        day = world.day[np.searchsorted(world.day, sampled.FIRST):-1]
        if len(nets.setdefault("day", day)) != len(day):
            raise SystemExit(f"{out} ends on another day than the bars do now: start a new folder")
        rows = sampled.Rows(world, "dollar", per_day, HORIZON)
        log.info("%d a day, %d instruments: %d bars", per_day, len(world.names), len(rows.at))
        kept = os.path.join(out, f"p-{per_day}.npy")
        if os.path.exists(kept):
            p = np.load(kept)
        else:
            p = sampled.walk(rows, rows.y, rows.ok, sampled.booster(device), rows.columns()).astype(np.float32)
            atomic_write(kept, lambda f, p=p: np.save(f, p))
        side, known = sampled.direction(rows, p), sampled.skill(rows, p)
        chance = np.random.default_rng(per_day).choice([-1.0, 1.0], len(side)) * np.abs(side)
        waits = [w * world.grid // per_day for w in WAITS]
        new, control = [], []
        for to, way in ((new, side), (control, chance)):
            to.append((0, sampled.bets(rows, way), None))
            to += [(w, *x) for w, x in zip(WAITS, books(rows, way, waits))]
        for label, found in (("trials", new), ("control", control)):
            for wait, b, orders in found:
                params = {"per_day": per_day, "horizon": HORIZON, "instruments": those, "order": "limit" if wait else "market", "wait": wait}
                parts = {"coins": world.coin, "other markets": ~world.coin}
                r = {n: sampled.daily(world, b, k) for n, k in parts.items()}
                for n in r:
                    for k in ("net", "before_costs"):
                        nets[f"{'c' * (label == 'control')}{len(done[label])}|{n}|{k}"] = r[n][k]
                line = sampled.record("limits" if label == "trials" else "control", params, r, known if label == "trials" else None)
                done[label].append({**line, "bets": len(b["j"]), "entries": {n: told(orders, b, k) for n, k in parts.items()} if orders else {}})
        atomic_write(series, lambda f: np.savez_compressed(f, **nets))  # first: a line in trials.json has its returns
        atomic_write(trials, lambda f: f.write(json.dumps(done, indent=1).encode()))
        del rows, p, side, chance, new, control
    return done


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="cpu")
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    background()
    run(a.root, a.out, MODELS, a.device)


if __name__ == "__main__":
    main()
