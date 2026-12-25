"""The detectors of TG-74 (pradolab/xs/phases.py), which were made for bitcoin, on any market.

Their thresholds were chosen for bitcoin's size of moves. `even` puts every market on one scale first: its closes as if it had
always moved 17.5% a year, the volatility of US stocks, for which 20% and 15% are the published thresholds.
"""
import math

import numpy as np

from .. import phases
from ..turns import Method, volatility

DAY_VOL = 0.175 / math.sqrt(252)


def even(r) -> np.ndarray:
    """Closes rebuilt from the returns over the volatility known the day before; NaN for the first 31 days."""
    x = np.r_[np.nan, r[1:] / np.maximum(volatility(r)[:-1], 1e-9)] * DAY_VOL
    return np.where(np.isfinite(x), np.exp(np.cumsum(np.nan_to_num(x))), np.nan)


def swing(c, r) -> np.ndarray:
    """Bullish 20% above the last low, bearish 15% under the last top (Lunde & Timmermann 2004)."""
    return phases.swings(even(r), 0.20, 0.15)[0]


def ret60(c, r) -> np.ndarray:
    """The sign of the last 60 days, neutral within half of the move that luck makes in that time."""
    x, out = np.log(even(r)), np.full(len(r), np.nan)
    out[60:] = (x[60:] - x[:-60]) / (DAY_VOL * math.sqrt(60))
    return np.where(np.isfinite(out), np.sign(out) * (np.abs(out) > 0.5), np.nan)


def stage(c, r) -> np.ndarray:
    """Weinstein's stages: above a rising 30-week average, or under a falling one, for five days."""
    return phases.confirmed(phases.stage(c[:, None])[:, 0])


def jump(penalty: float):
    """The jump model of Shu, Yu & Mulvey (2024) with three states, fitted twice a year on the last 3,000 days as they do."""
    return lambda c, r: phases.jumps(c, penalty, window=3000)


METHODS = {
    "swing": Method(swing, "Lunde & Timmermann 2004"),
    "ret60": Method(ret60, "ours, TG-74"),
    "stage": Method(stage, "Weinstein 1988"),
    "jump15": Method(jump(15), "Shu, Yu & Mulvey 2024"),
    "jump50": Method(jump(50), "Shu, Yu & Mulvey 2024"),
}
