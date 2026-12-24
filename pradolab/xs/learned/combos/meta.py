"""Meta-labels for all 24 rules of `stack.RULES`, one model per rule and set of inputs (TG-70). `learned/meta.py` did it for
four rules chosen by hand with one set of inputs; what a bet, its label, its weight and its size are is explained there.

- Rules: the first trial of each family, as in stack.py, so no parameter is picked by its past result. Every day a rule
  holds a coin is one bet on its side, open until the rule leaves or turns, at most H = 7 days, for the fast rules too.
- Inputs: one block of `daily.natural` or all of them, in natural units: each number x as it is and once more times the
  side of the bet ("this coin rose" becomes "it moved the bet's way"), whether that makes sense for it or not, so nobody
  chooses which features have a direction. Plus the side and the age of the position.
- Known at day[t], when the bet is made: the inputs, the rule's book, its side and age. The label is complete once the bet
  is closed, at fill t + 7 at the latest; `walk_forward` therefore learns from rows up to refit - 8 only.
- One model answers both uses, "size" and "veto". A rule needs 500 finished bets before its first model; until then, and
  before `core.FIRST`, it holds nothing.

Everything lies on the slots of `context.slots`: about 50 coins a day instead of 400. `prepare` makes what the jobs share;
a job writes only its own forecast to ctx.
"""
import numpy as np

from ... import classics, strategies
from .. import core, meta, stack
from ..context import slots

H = 7
BLOCKS = ("price", "risk", "volume", "funding", "sectors", "sessions", "world", "rules", "positioning")


def prepare(p, ctx):
    """Fill ctx with the inputs and, per rule, its bets: the arrays of `meta.label` on the slots."""
    from . import daily
    ctx["combo_meta", "inputs"] = daily.natural(p, ctx)
    first = {family: (params, fn) for family, params, fn in reversed(strategies.GRID + classics.grid())}
    col, mask = slots(p)
    for rule in stack.RULES:
        params, fn = first[rule]
        b = meta.label(p, ctx, meta.held(p, ctx, fn(p, ctx, **params)), H)
        b = {k: np.take_along_axis(b[k], col, axis=1) for k in ("book", "side", "age", "rows", "y", "on")}
        b["on"] &= mask  # an empty slot shows column 0
        ctx["combo_meta", rule] = b


def features(ctx, rule: str, inputs: str) -> np.ndarray:
    """[T x K x F] float32: the columns x of the inputs, x times the side of the bet, the side, the age."""
    (X, blocks), b = ctx["combo_meta", "inputs"], ctx["combo_meta", rule]
    x = X[:, :, [i for name in (BLOCKS if inputs == "all" else (inputs,)) for i in blocks[name]]]
    side = b["side"][:, :, None].astype(np.float32)
    return np.concatenate([x, x * side, side, b["age"][:, :, None]], axis=2, dtype=np.float32)


def chance(ctx, rule: str, inputs: str) -> np.ndarray:
    """[T x K] out-of-sample p of every bet (NaN before the first model)."""
    key = ("combo_meta", rule, inputs)
    if key not in ctx:
        b = ctx["combo_meta", rule]
        ctx[key] = core.walk_forward(features(ctx, rule, inputs), b["y"], b["on"], H, meta.boosted)
    return ctx[key]


def wide(p, v, empty=0) -> np.ndarray:
    """[T x K] on the slots -> [T x N]; `empty` where there is no slot."""
    out = np.full(p.universe.shape, empty, dtype=v.dtype)
    out[p.universe] = v[slots(p)[1]]  # the slots hold each day's universe in order
    return out


def book(p, ctx, rule: str, inputs: str, use: str) -> np.ndarray:
    b = {k: wide(p, ctx["combo_meta", rule][k]) for k in ("book", "rows")}
    return meta.position(p, b, wide(p, chance(ctx, rule, inputs), np.nan), use)


GRID = [[("combo_meta", {"rule": r, "inputs": i, "use": u}, book) for u in ("size", "veto")]
        for r in stack.RULES for i in (*BLOCKS, "all")]
