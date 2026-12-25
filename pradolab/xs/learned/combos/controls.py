"""The models of regimes.py on states that mean nothing (`chance-i`) or know the future (`oracle`, `late`): what they earn is
the yardstick for the real ones. No trials: run them into a folder of their own and never count or trade them."""
from . import regimes
from .regimes import trial

CHAINS = [f"chance-{i}" for i in range(42)]
BOTH = [c for c in regimes.CASES if c["inputs"] == "coin" and c["days"] == 7]
GRID = [[("control_regimes", {**c, "how": how, "by": by}, trial)] for by in ("oracle", "late") for c in regimes.CASES
        for how in regimes.HOW] + \
       [[("control_regimes", {**c, "how": how, "by": by}, trial)] for by in CHAINS for c in BOTH for how in regimes.HOW]


def prepare(p, ctx):
    regimes.prepare(p, ctx, ("oracle", "late", *CHAINS))
