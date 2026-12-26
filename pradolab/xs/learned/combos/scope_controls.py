"""The scopes of scope.py on groups that mean nothing: what splitting the data costs by itself. No trials: run them into a
folder of their own and never count or trade them."""
from . import scope
from .scope import trial

GRID = [[("control_scope", {"inputs": "coin", "ask": a, "days": 7, "model": "xgb", "scope": s, "seed": i}, trial)]
        for i in range(10) for a in ("which", "direction") for s in scope.SCOPES[1:]]


def prepare(p, ctx):
    scope.prepare(p, ctx, clock=False)
