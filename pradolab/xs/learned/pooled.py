"""Open interest and long/short ratios of many coins, a day ahead (TG-68): does what looked hopeful for BTC and ETH
(`hourly.py`, 24 hours, with positioning data) hold for the other layer 1 and 2 coins and the big ones?

One model for all coins and both books, fixed before the first run on more than BTC and ETH:
- Coins (`members`): those in the lab's universe that day that are an L1 or L2 of the sector map or have by then been
  among the TOP = 20 largest of a month by the universe's own volume measure. A coin counts from that month on, not before.
- Decision every 4 hours at a full hour H, filled at H:05 at the mark. Question: is the mark higher 24 hours later?
- Inputs in natural units, the ones of `hourly_direction`: `price_features` of the coin (scaled by its own 30-day
  volatility), BTC's last 4 and 24 hours, the clock; with `positioning` also its open interest, long/short and taker ratios.
- Binance publishes a 5-minute row 2 to 3 minutes after its stamp, so at H only the snapshot of H - 5 min and the taker rows
  that ended by then are used: one row older than in `hourly.py`. A coin or a year without such data is NaN (the logistic
  regression puts the training mean there).
- Trained on all members' outcomes complete before each refit: every 91 days, from a year of data on (hourly.forecast).
  Each of xgb (core.XGB, core.ROUNDS) and logistic, with and without positioning.
- Expected move = (2 P(up) - 1) x the coin's mean absolute 24-hour move of the last 30 days.

Two books per model, 8 trials:
- pooled_direction: each coin by itself. Long above +COST (a round trip, 14 bps), short below -COST, in between it keeps what
  it has. Its share of the equity is set when its side changes: 1/volatility over the sum of all members' 1/volatility, at
  most CAP = 10%.
- pooled_rank: long the fifth with the highest expected move, short the fifth with the lowest, equal money, half of the
  equity each side; a coin held needs to be beaten by more than COST (hourly.ranked).
Costs, funding, holes and the daily rows are `hourly.book`'s. A trade in one coin also brings the others back to their
weights, and pays for it.

The data: python -m pradolab.xs metrics --root E:\\tgdata   (resumes where it stopped)
"""
import json
import os

import numpy as np

from ...record import metrics
from ...record.futures import MINUTE_MS
from .. import sectors as sec
from ..classics.alphas import delay
from ..classics.factors import _mean
from ..classics.smc import _ffill
from ..panel import DAY_MS, _month, monthly_universe
from . import core, hourly
from .hourly import AHEAD, HOUR_MS, MONTH, STEP

TOP = 20
CAP = 0.10
DELAY_MS = 5 * MINUTE_MS


def big(root, p) -> np.ndarray:
    """[T x N] the coins that by that day have been among the TOP largest of a month."""
    with open(os.path.join(root, "meta", "backfill-inventory.json"), encoding="utf-8") as f:
        inventory = json.load(f)
    months = monthly_universe(inventory, {s: g for s, g in zip(p.symbols, p.sector) if s in inventory}, TOP,
                              p.meta["trailing"], p.meta["excluded"])
    return np.logical_or.accumulate([np.isin(p.symbols, months.get(_month(d), [])) for d in p.day])


def members(root, p) -> np.ndarray:
    """[T x N] the coins a book may hold that day (see the module doc)."""
    sector = np.array(p.sector)
    return p.universe & (big(root, p) | np.isin(sector, ("L1", "L2"))) & (sector != sec.OTHER)


def symbols(root, p) -> list[str]:
    return [p.symbols[j] for j in np.flatnonzero(members(root, p).any(axis=0))]


def market(p, ctx, root):
    """(panel every STEP hours, volatility, slots, {positioning: [T x K x F] inputs}, all their names). `slots` [T x K]
    are the columns of each row's members, padded with others. Without positioning: the first inputs of the same array."""
    key = ("pooled", "market")
    if key not in ctx:
        member = members(root, p)
        cols = np.flatnonzero(member.any(axis=0))
        names = [p.symbols[j] for j in cols]
        P, bars = hourly.load(root, p, names, STEP)
        row = (P.day - P.day[0]) // DAY_MS  # the lab's row whose fill is the last one by then
        P.universe, P.hole = member[row][:, cols] & P.fresh, p.hole[row]
        slots = np.argsort(~P.universe, axis=1, kind="stable")[:, :P.universe.sum(axis=1).max()]
        take = lambda v: np.take_along_axis(np.where(np.isfinite(v), v, np.nan), slots, 1).astype(np.float32)  # noqa: E731
        sigma, turn = hourly.volatility(bars, STEP), 2 * np.pi * P.day / DAY_MS
        with np.errstate(divide="ignore", invalid="ignore"):
            f = dict(hourly.price_features(P, bars, sigma, STEP))
            btc = names.index("BTCUSDT")
            f |= {f"btc_{h}": np.repeat(f[f"ret_{h}"][:, [btc]], len(names), axis=1) for h in (4, 24)}
            for name, x in (("day", turn), ("week", turn / 7)):
                f |= {f"{name}_{g.__name__}": np.repeat(g(x)[:, None], len(names), axis=1) for g in (np.sin, np.cos)}
            hours, more = np.arange(P.day[0], P.day[-1] + 1, HOUR_MS) - DELAY_MS, {}
            for j, s in enumerate(names):  # coin by coin: all of them on the hour would take gigabytes
                for name, v in hourly.positioning_features(root, hours, [s]):
                    more.setdefault(name, np.empty(P.close.shape, np.float32))[:, j] = v[::STEP, 0]
        have = sum(os.path.exists(metrics.path(root, s)) for s in names)
        print(f"{have} of {len(names)} coins have positioning data", flush=True)
        X = np.stack([take(v) for v in (*f.values(), *more.values())], axis=2)
        ctx[key] = P, sigma, slots, {False: X[:, :, :len(f)], True: X}, [*f, *more]
    return ctx[key]


def expected_move(p, ctx, root, model: str, positioning: bool = True, hours: int = AHEAD, columns=None) -> np.ndarray:
    """[T x N] the move each member is expected to make over the next `hours`, NaN for the others. `columns`: a tuple of
    the inputs to use, by their place in the names of `market`."""
    P, sigma, slots, X, _ = market(p, ctx, root)
    X, ahead = X[positioning] if columns is None else np.take(X[True], columns, axis=2), hours // STEP
    ret = core.outcome(P, ahead, funding=False)
    y, mask = (np.take_along_axis(v, slots, 1) for v in (np.where(np.isfinite(ret), ret > 0, np.nan),
                                                         P.universe & (sigma > 0)))
    fit = core.booster({"objective": "binary:logistic"}) if model == "xgb" else hourly.logistic()
    up = np.full(sigma.shape, np.nan)
    np.put_along_axis(up, slots, hourly.forecast(ctx, ("pooled", model, positioning, hours, columns), P, X, y, mask,
                                                 ahead, fit), 1)
    logc = np.log(P.close)
    return (2 * up - 1) * _mean(np.abs(logc - delay(logc, ahead)), MONTH // STEP)


def sized(P, sigma, move) -> np.ndarray:
    """The weights of pooled_direction."""
    side = hourly.follow(move, out=~P.universe & ~P.hole[:, None])
    calm = np.divide(1, sigma, out=np.zeros(sigma.shape), where=P.universe & (sigma > 0))
    share = np.minimum(calm / np.maximum(calm.sum(axis=1, keepdims=True), 1e-300), CAP)
    turned = side != np.vstack([np.zeros((1, side.shape[1])), side[:-1]])
    return side * np.column_stack([np.nan_to_num(_ffill(x)) for x in np.where(turned, share, np.nan).T])


def direction(p, ctx, root, model: str, positioning: bool):
    P, sigma, *_ = market(p, ctx, root)
    return P, sized(P, sigma, expected_move(p, ctx, root, model, positioning))


def ranking(p, ctx, root, model: str, positioning: bool):
    P, *_ = market(p, ctx, root)
    return P, hourly.ranked(P, expected_move(p, ctx, root, model, positioning))


GRID = [(family, {"model": m, "positioning": x}, hourly._trial(rule))
        for family, rule in (("pooled_direction", direction), ("pooled_rank", ranking))
        for m in ("xgb", "logistic") for x in (True, False)]
