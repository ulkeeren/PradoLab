"""The sizes of sizing.py on random sector maps. No trials: run them into a folder of their own and never count or trade them."""
from . import sizing
from .sizing import trial

SIZES = ({"size": "equal"}, {"size": "equal_risk"}, {"size": "tilt_ratio", "model": "xgb", "days": 28},
         {"size": "vol_all", "model": "xgb", "days": 7})
GRID = [[("control_sizing", {"books": b, **s, "seed": i}, trial) for s in SIZES] for i in range(10) for b in sizing.KINDS]


def prepare(p, ctx):
    sizing.prepare(p, ctx, sizing.KINDS)
