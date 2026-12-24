"""The pooled 4-hourly model of `pooled.py` on every combination of input blocks and horizons (TG-70): 504 trials,
fixed before the first run.

- Coins, decisions (every 4 hours at a full hour H, filled at H:05), costs and books are those of `pooled.py`, and so is
  what is known at H: marks and funding up to H, positioning data up to the snapshot of H - 5 min.
- Inputs: every non-empty subset of the six BLOCKS, 63 in all. Each input of `pooled.market` is in exactly one block.
- Question: is the mark higher 4, 12, 24 or 72 hours later? A model trained at H learns only from outcomes complete
  before H, so the purge grows with the horizon; the size of the move is the mean over the last 30 days at that horizon.
- One XGBoost model per combination (core.XGB, core.ROUNDS, refitted every 91 days), read by two books: "direction" is
  the one of pooled_direction, "rank" the one of pooled_rank.
All six blocks at 24 hours, and all but positioning, are pooled.py's xgb trials again: a check, not new evidence.

A job is the two trials of one model. `prepare` computes the inputs once; a job adds only its forecast to its context.
"""
from itertools import combinations

from .. import hourly, pooled

BLOCKS = {"trend": ("ret_", "ma_", "place_"), "risk": ("vol", "range_"), "funding": ("funding_",), "bitcoin": ("btc_",),
          "clock": ("day_", "week_"), "positioning": ("oi_", *hourly.CROWD, "taker_")}  # how their inputs' names begin
HOURS = (4, 12, 24, 72)


def columns(inputs: str, names) -> tuple[int, ...]:
    """The places in `names` of the inputs in the blocks `inputs`, e.g. "trend+risk"."""
    begin = tuple(b for block in inputs.split("+") for b in BLOCKS[block])
    return tuple(i for i, name in enumerate(names) if name.startswith(begin))


def prepare(p, ctx):
    if ctx.get("root"):  # without minutes every trial stays flat (hourly._trial)
        pooled.market(p, ctx, ctx["root"])


def trade(p, ctx, root, book: str, inputs: str, hours: int):
    P, sigma, _, _, names = pooled.market(p, ctx, root)
    move = pooled.expected_move(p, ctx, root, "xgb", hours=hours, columns=columns(inputs, names))
    return P, pooled.sized(P, sigma, move) if book == "direction" else hourly.ranked(P, move)


GRID = [[("combo_hourly", {"book": book, "inputs": "+".join(blocks), "hours": h}, hourly._trial(trade))
         for book in ("direction", "rank")]
        for n in range(1, len(BLOCKS) + 1) for blocks in combinations(BLOCKS, n) for h in HOURS]
