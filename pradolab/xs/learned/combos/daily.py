"""Every mixture of what we know about a coin, on daily bars (TG-70): which kind of information helps a boosted model?

What is known is sorted into nine blocks (`BLOCKS`): the coin's own prices, risk, volume and funding; its sector; the
hours of the day it moves in (sessions.py); the world (the whole market's state, stablecoins, interest rates, page
views: context.py); the votes of 24 textbook rules (stack.py); open interest and long/short ratios (record/metrics.py).
Three grids, all fixed before the first run:

- `combo_daily`: each of the 511 mixtures of blocks x two questions x three horizons `days` (1, 7, 28), 3,066 trials. As
  every mixture is there, what a block adds can be averaged over the 255 others it is added to (`effects` in
  __init__.py). That says more than the best trial, which is mostly the luckiest.
- `combo_training`: with all blocks, depth 2, 4 or 6 x 100, 200 or 400 trees x squared loss or the natural one (`pairs`:
  learning to rank as in rank.py; `odds`: the probability of a rise) x all the past or the last two years, again for
  each question and horizon.
- `combo_books`: with all blocks and the usual training, other ways to trade the same forecast: only layer 1 and 2 coins
  or only the big ones (pooled.py), weights in proportion to the rank (`spread`), no short positions (`long_only`).

The questions:
- `which`: the rank of a coin's return, funding included, among the day's universe. Inputs as ranks of the day; a number
  for the whole market enters as it is and times the coin's beta (context.py says why). Top fifth long, bottom fifth
  short.
- `direction`: the return over the coin's volatility, cut at +-3. Inputs in natural units. Long or short each coin by
  the sign of the forecast, at 40% volatility per coin (stack.py).
Every day 1/`days` of the book is renewed. Models see the past only (core.walk_forward) and are refitted every 182 days
instead of 91: Gu, Kelly & Xiu (RFS 2020) refit once a year, and there are 3,276 models.

Look-ahead: positioning is read 5 minutes before the decision at midnight UTC, because Binance publishes a row 2 to 3
minutes after its stamp (pooled.py). Coins that are neither a layer 1 or 2 nor ever among the 20 biggest have none: NaN,
which trees take as an answer of its own.
"""
import itertools
import logging
import math
import os

import numpy as np

from ....record import metrics
from ... import lab
from ...classics.indicators import _book
from ...panel import DAY_MS
from .. import context, core, hourly, pooled, rank, sessions, stack
from ..core import _mean, xs_rank
from ..meta import volatility

log = logging.getLogger("pradolab.xs")
EVERY = 182
DAYS = (1, 7, 28)
OWN = {"price": ("ret_", "resid_", "from_", "ma_"),
       "risk": ("vol_", "range_", "ivol_", "beta", "max_", "min_", "skew_"),
       "volume": ("volume_", "trade_size", "illiquidity", "taker_", "age"), "funding": ("funding_",)}
WORLD = ("money", "macro", "attention")


def _own(prefixes):
    return lambda p, ctx: ({k: v for k, v in core.coin_features(p, ctx).items() if k.startswith(prefixes)}, {})


def world(p, ctx):
    coin, market = {}, core.market_features(p, ctx)
    for name in WORLD:
        got = context.BLOCKS[name](p, ctx)
        if got is None:
            log.warning("no data for %s", name)
        else:
            coin, market = coin | got[0], market | got[1]
    return coin, market


def rules(p, ctx):
    v = stack.votes(p, ctx)
    return {name: v[:, :, i] for i, name in enumerate(stack.RULES)}, {}


def positioning(p, ctx):
    """The features of hourly.py at 5 minutes before each decision."""
    root, out = ctx.get("root"), {}
    hours = np.arange(p.day[0], p.day[-1] + 1, hourly.HOUR_MS) - pooled.DELAY_MS
    for j in np.flatnonzero(p.universe.any(axis=0)):
        if root is not None and os.path.exists(metrics.path(root, p.symbols[j])):
            for name, v in hourly.positioning_features(root, hours, [p.symbols[j]]):
                x = out.setdefault(name, np.full(p.close.shape, np.nan, np.float32))
                x[:, j] = v[::DAY_MS // hourly.HOUR_MS, 0]
    return (out, {}) if out else None


BLOCKS = {**{k: _own(v) for k, v in OWN.items()}, "sectors": context.sectors, "sessions": sessions.block,
          "world": world, "rules": rules, "positioning": positioning}


def table(p, ctx, ranks: bool, skip=()) -> tuple[np.ndarray, dict[str, list[int]]]:
    """([T x K x F] float32 on the slots of context.slots, {block: its columns}): coin features as ranks of the day and
    the market's numbers also times the beta rank, or (`ranks` False) everything in natural units. Without the blocks `skip`."""
    key = ("combos", "table", ranks, *skip)
    if key not in ctx:
        col, _ = context.slots(p)
        beta = xs_rank(core.coin_features(p, ctx)["beta"], p.universe) - 0.5
        X, at = [], {}
        for name, block in BLOCKS.items():
            if name in skip:
                continue
            coin, market = block(p, ctx) or ({}, {})
            if not coin and not market:
                log.warning("no data for the block %s: its trials equal the ones without it", name)
            columns = [xs_rank(v, p.universe) - 0.5 if ranks else v for v in coin.values()]
            columns += [np.broadcast_to(v[:, None], beta.shape) for v in market.values()]
            columns += [v[:, None] * beta for v in market.values()] if ranks else []
            at[name] = list(range(len(X), len(X) + len(columns)))
            X += [np.take_along_axis(np.where(np.isfinite(v), v, np.nan), col, 1).astype(np.float32) for v in columns]
        ctx[key] = np.stack(X, axis=2), at
    return ctx[key]


def natural(p, ctx):
    return table(p, ctx, ranks=False)


def target(p, ctx, ask: str, days: int) -> np.ndarray:
    """[T x K] what the squared loss learns: rank of the outcome less 0.5, or outcome over volatility within +-3."""
    key = ("combos", "target", ask, days)
    if key not in ctx:
        y = core.outcome(p, days)
        if ask == "which":
            y = xs_rank(y, p.universe) - 0.5
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.clip(y / volatility(ctx, days), -3, 3)
        ctx[key] = np.take_along_axis(np.where(p.universe & np.isfinite(y), y, np.nan), context.slots(p)[0], 1)
    return ctx[key]


def forecast(p, ctx, inputs: str, ask: str, days: int, loss: str = "squared", depth: int = 4, trees: int = 200,
             window: int | None = None) -> np.ndarray:
    """[T x N] out-of-sample scores around 0, higher = better; NaN before the first model."""
    key = ("combos", "forecast", inputs, ask, days, loss, depth, trees, window)
    if key not in ctx:
        X, at = table(p, ctx, ask == "which")
        col, mask = context.slots(p)
        names = list(BLOCKS) if inputs == "all" else inputs.split("+")
        columns = [i for n in names for i in at[n]]
        y, objective = target(p, ctx, ask, days), {}
        if loss == "pairs":
            y, objective = rank.fifth(y), {"objective": "rank:pairwise"}
        elif loss == "odds":
            y, objective = np.where(np.isfinite(y), y > 0, np.nan), {"objective": "binary:logistic"}
        s = np.full(y.shape, np.nan)
        if columns:
            s = core.walk_forward(X[:, :, columns], y, mask, days,
                                  core.booster({"max_depth": depth, **objective}, trees, by_day=loss == "pairs"),
                                  every=EVERY, window=window) - (0.5 if loss == "odds" else 0.0)
        out = np.full(p.close.shape, np.nan)
        t, k = np.nonzero(mask)
        out[t, col[t, k]] = s[t, k]
        ctx[key] = out
    return ctx[key]


def book(p, ctx, score, ask: str, days: int, coins: str = "all", form: str = "fifths") -> np.ndarray:
    among = p.universe if coins == "all" else p.universe & ctx["combos", "groups"][coins]
    s = np.where(among, score, np.nan)
    if ask == "direction":
        w = _book(p, ctx, np.maximum(np.sign(s), 0) if form == "long_only" else np.sign(s))
    elif form == "spread":
        w = xs_rank(s, among) - 0.5
        w = np.nan_to_num(w) / np.maximum(np.nansum(np.abs(w), axis=1, keepdims=True), 1e-12)
    else:
        w = lab.long_short(s, among)
    w[~np.isfinite(s).any(axis=1)] = np.nan  # before the first model, and on a data hole
    return np.nan_to_num(_mean(w, days, 1))  # the last `days` daily books


def judged(p, ctx, s, ask: str, days: int, coins: str = "all", form: str = "fifths") -> dict:
    """`lab.evaluate` of the forecast's book, with its daily rank correlation `ic` and its t-value (one day in `days`
    counts: the outcomes overlap)."""
    r = lab.evaluate(p, book(p, ctx, s, ask, days, coins, form), start=ctx["start"], R=ctx["R"], **ctx["cost"])
    ic = context.daily_ic(np.take_along_axis(s, context.slots(p)[0], 1), target(p, ctx, ask, days))[ctx["start"]:]
    ic = ic[np.isfinite(ic)]
    if len(ic) > 1 and ic.std() > 0:
        r["metrics"] |= {"ic": float(ic.mean()), "ic_t": float(ic.mean() / ic.std(ddof=1) * math.sqrt(len(ic) / days))}
    return r


def trial(p, ctx, inputs: str, ask: str, days: int, coins: str = "all", form: str = "fifths", **training) -> dict:
    return judged(p, ctx, forecast(p, ctx, inputs, ask, days, **training), ask, days, coins, form)


def prepare(p, ctx):
    big = pooled.big(ctx["root"], p) if ctx.get("root") else np.zeros(p.universe.shape, bool)
    ctx["combos", "groups"] = {"L1L2": np.isin(p.sector, ("L1", "L2")) & np.ones(p.universe.shape, bool), "big": big}
    for ask in ("which", "direction"):
        table(p, ctx, ask == "which")
        for days in DAYS:
            target(p, ctx, ask, days)
    for key in ("votes", "coin_features"):
        ctx.pop(key, None)  # both tables hold them now


ASKS = {"which": "pairs", "direction": "odds"}
_CASES = [{"ask": a, "days": d} for a in ASKS for d in DAYS]
MIXTURES = ["+".join(c) for n in range(1, len(BLOCKS) + 1) for c in itertools.combinations(BLOCKS, n)]
GRID = [[("combo_daily", {"inputs": m, **c}, trial)] for m in MIXTURES for c in _CASES] + \
       [[("combo_training", {"inputs": "all", **c, "loss": loss, "depth": depth, "trees": trees, "window": window},
          trial)]
        for c in _CASES for loss in ("squared", ASKS[c["ask"]]) for depth in (2, 4, 6) for trees in (100, 200, 400)
        for window in (None, 730) if (loss, depth, trees, window) != ("squared", 4, 200, None)] + \
       [[("combo_books", {"inputs": "all", **c, "coins": g, "form": f}, trial) for g in ("all", "L1L2", "big")
         for f in ("fifths", "spread" if c["ask"] == "which" else "long_only") if (g, f) != ("all", "fifths")]
        for c in _CASES]
