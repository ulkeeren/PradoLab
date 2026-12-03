"""Position sizing by volatility targeting and the pre-/post-trade limits. Pure functions; a breach raises `Halt`."""
import math
from dataclasses import dataclass

import numpy as np


class Halt(Exception):
    """The loop must stop: the message says why."""


@dataclass(frozen=True)
class Limits:
    symbol_notional: float  # max |position| per symbol, USDT
    total_notional: float  # max sum of |position| over symbols, USDT
    daily_loss: float  # halt once equity is this far below the UTC day's starting equity, USDT
    stale_s: float = 10.0  # halt when a symbol's market data is older than this
    drift: float = 0.10  # a held position may grow this much past its cap with the price before it is a breach


def vol_target_qty(signal: float, closes, equity: float, target_vol: float, bars_per_year: float,
                   lookback: int = 60) -> float:
    """Base-asset quantity whose annualised volatility is `target_vol` x equity, times the signal (-1..+1).
    sigma = std of the last `lookback` log returns x sqrt(bars per year); 0 until that much history exists."""
    c = np.asarray(closes, dtype=float)
    if not signal or len(c) < lookback + 1:
        return 0.0
    r = np.diff(np.log(c[-lookback - 1:]))
    sigma = float(r.std(ddof=1)) * math.sqrt(bars_per_year)
    if not math.isfinite(sigma) or sigma <= 0:
        return 0.0
    return signal * equity * target_vol / sigma / c[-1]


def clip_targets(targets: dict, prices: dict, lim: Limits) -> dict:
    """Pre-trade: each target cut to the symbol cap, then all scaled together to fit the total cap."""
    out = {}
    for s, q in targets.items():
        cap = lim.symbol_notional / prices[s]
        out[s] = max(-cap, min(cap, q))
    total = sum(abs(q) * prices[s] for s, q in out.items())
    if total > lim.total_notional:
        out = {s: q * lim.total_notional / total for s, q in out.items()}
    return out


def check_positions(positions: dict, prices: dict, lim: Limits):
    """Post-trade: what is actually held, priced now. Past the caps plus the drift slack -> Halt."""
    slack = 1 + lim.drift
    for s, q in positions.items():
        n = abs(q) * prices[s]
        if n > lim.symbol_notional * slack:
            raise Halt(f"{s} position {n:,.0f} USDT over the {lim.symbol_notional:,.0f} USDT symbol limit")
    total = sum(abs(q) * prices[s] for s, q in positions.items())
    if total > lim.total_notional * slack:
        raise Halt(f"total position {total:,.0f} USDT over the {lim.total_notional:,.0f} USDT limit")


def check_loss(equity: float, day_start: float, lim: Limits):
    loss = day_start - equity
    if loss >= lim.daily_loss:
        raise Halt(f"daily loss {loss:,.2f} USDT reached the {lim.daily_loss:,.0f} USDT limit "
                   f"(equity {equity:,.2f}, day start {day_start:,.2f})")
