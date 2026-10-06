"""Classic strategies as target-position series.

A strategy maps bars to `position[i]` in {-1, 0, +1}: the exposure it wants after seeing the close of bar i, using
bars[:i+1] only (tests/test_backtest.py re-runs every strategy on truncated bars to check this). The engine fills it
on the next bar. `side` makes any of them long-only or short-only; entries win over exits and over the current state,
so dropping one side never moves the other side's trades.
"""
from dataclasses import dataclass, field

import numpy as np

from .indicators import ema, rolling_max, rolling_min, rolling_std, rsi, shift, sma

SIDES = ("long_short", "long_only", "short_only")


@dataclass(frozen=True)
class Param:
    name: str
    default: int | float
    min: float | None = None
    max: float | None = None

    @property
    def is_int(self) -> bool:
        return isinstance(self.default, int)

    def cast(self, value) -> int | float:
        v = float(value)
        if self.is_int:
            if not v.is_integer():
                raise ValueError(f"{self.name} must be a whole number, got {value!r}")
            v = int(v)
        if (self.min is not None and v < self.min) or (self.max is not None and v > self.max):
            raise ValueError(f"{self.name} must be in [{self.min}, {self.max}], got {v}")
        return v


@dataclass
class Signal:
    position: np.ndarray
    overlays: dict = field(default_factory=dict)  # name -> series drawn over the price
    panel: dict = field(default_factory=dict)  # name -> series drawn in their own pane (oscillators)
    levels: tuple = ()  # horizontal guide lines for the panel


@dataclass(frozen=True)
class Strategy:
    name: str
    label: str
    family: str
    params: tuple
    fn: object

    @property
    def doc(self) -> str:
        return " ".join((self.fn.__doc__ or "").split())

    def resolve(self, params: dict | None = None) -> dict:
        """Defaults overridden by `params`, cast and range-checked; unknown names are an error."""
        params = dict(params or {})
        known = {p.name: p for p in self.params}
        unknown = set(params) - set(known)
        if unknown:
            raise ValueError(f"{self.name} has no parameter(s) {sorted(unknown)}; it takes {sorted(known)}")
        return {name: p.cast(params.get(name, p.default)) for name, p in known.items()}

    def run(self, bars, params: dict | None = None, side: str = "long_short") -> Signal:
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}, got {side!r}")
        sig = self.fn(bars, **self.resolve(params))
        pos = np.nan_to_num(np.asarray(sig.position, dtype=float))
        if side == "long_only":
            pos = np.maximum(pos, 0.0)
        elif side == "short_only":
            pos = np.minimum(pos, 0.0)
        sig.position = pos
        return sig


STRATEGIES: dict[str, Strategy] = {}


def strategy(name, label, family, *params):
    def register(fn):
        STRATEGIES[name] = Strategy(name, label, family, tuple(params), fn)
        return fn
    return register


def _need(ok: bool, msg: str):
    if not ok:
        raise ValueError(msg)


def _regime(a, b) -> np.ndarray:
    """+1 while a > b, -1 while a < b, 0 while either is undefined (stop-and-reverse)."""
    pos = np.sign(a - b)
    pos[np.isnan(pos)] = 0.0
    return pos


def hold(long_entry, short_entry, long_exit, short_exit) -> np.ndarray:
    """Position state machine: an entry sets the side (whatever the current state), an exit flattens its own side."""
    pos = np.zeros(len(long_entry))
    s = 0
    for i, (le, se, lx, sx) in enumerate(zip(long_entry.tolist(), short_entry.tolist(), long_exit.tolist(),
                                             short_exit.tolist())):
        if le:
            s = 1
        elif se:
            s = -1
        elif (s == 1 and lx) or (s == -1 and sx):
            s = 0
        pos[i] = s
    return pos


# --- trend following -----------------------------------------------------------------------------------------------

@strategy("sma_cross", "SMA crossover", "trend", Param("fast", 10, 1), Param("slow", 30, 2))
def sma_cross(bars, fast, slow):
    """Long while the fast simple moving average of the close is above the slow one, short while it is below."""
    _need(fast < slow, "fast must be shorter than slow")
    f, s = sma(bars.close, fast), sma(bars.close, slow)
    return Signal(_regime(f, s), overlays={f"SMA {fast}": f, f"SMA {slow}": s})


@strategy("ema_cross", "EMA crossover", "trend", Param("fast", 12, 1), Param("slow", 26, 2))
def ema_cross(bars, fast, slow):
    """Long while the fast exponential moving average is above the slow one, short while it is below. Reacts faster
    than the SMA version, so it also whipsaws more."""
    _need(fast < slow, "fast must be shorter than slow")
    f, s = ema(bars.close, fast), ema(bars.close, slow)
    return Signal(_regime(f, s), overlays={f"EMA {fast}": f, f"EMA {slow}": s})


@strategy("macd", "MACD signal cross", "trend", Param("fast", 12, 1), Param("slow", 26, 2), Param("signal", 9, 1))
def macd(bars, fast, slow, signal):
    """MACD line = EMA(fast) - EMA(slow) of the close, signal line = EMA of the MACD line. Long while MACD is above
    its signal line, short while below."""
    _need(fast < slow, "fast must be shorter than slow")
    m = ema(bars.close, fast) - ema(bars.close, slow)
    s = ema(m, signal)
    return Signal(_regime(m, s), panel={"MACD": m, "signal": s}, levels=(0.0,))


@strategy("donchian", "Donchian breakout", "trend", Param("entry", 20, 2), Param("exit", 10, 1))
def donchian(bars, entry, exit):
    """Turtle-style channel breakout: long when the close breaks above the highest high of the previous `entry` bars,
    short when it breaks below the lowest low. A long is closed when the close falls below the lowest low of the
    previous `exit` bars (shorts mirrored)."""
    c = bars.close
    hi_e, lo_e = shift(rolling_max(bars.high, entry)), shift(rolling_min(bars.low, entry))
    hi_x, lo_x = shift(rolling_max(bars.high, exit)), shift(rolling_min(bars.low, exit))
    pos = hold(c > hi_e, c < lo_e, c < lo_x, c > hi_x)
    return Signal(pos, overlays={f"high {entry}": hi_e, f"low {entry}": lo_e})


# --- mean reversion ------------------------------------------------------------------------------------------------

@strategy("bollinger", "Bollinger reversion", "mean reversion", Param("n", 20, 2), Param("k", 2.0, 0.1))
def bollinger(bars, n, k):
    """Long when the close drops below the lower band (SMA - k std), short when it rises above the upper band
    (SMA + k std); either is closed when the close gets back to the middle band."""
    c = bars.close
    mid, sd = sma(c, n), rolling_std(c, n)
    up, lo = mid + k * sd, mid - k * sd
    pos = hold(c < lo, c > up, c >= mid, c <= mid)
    return Signal(pos, overlays={"upper": up, f"SMA {n}": mid, "lower": lo})


@strategy("rsi", "RSI reversion", "mean reversion",
          Param("n", 14, 2), Param("lower", 30.0, 0, 100), Param("upper", 70.0, 0, 100), Param("exit", 50.0, 0, 100))
def rsi_reversion(bars, n, lower, upper, exit):
    """Long when Wilder's RSI falls below `lower` (oversold), short above `upper` (overbought); a long is closed when
    the RSI gets back above `exit`, a short when it gets back below it."""
    _need(lower < exit < upper, "need lower < exit < upper")
    r = rsi(bars.close, n)
    pos = hold(r < lower, r > upper, r >= exit, r <= exit)
    return Signal(pos, panel={f"RSI {n}": r}, levels=(lower, exit, upper))


@strategy("zscore", "Z-score reversion", "mean reversion",
          Param("n", 50, 2), Param("entry", 2.0, 0.0), Param("exit", 0.0, 0.0))
def zscore(bars, n, entry, exit):
    """z = (close - SMA n) / std n. Long when z < -entry, short when z > entry; a long is closed once z is back above
    -exit, a short once it is back below exit (exit 0 = at the mean)."""
    _need(exit < entry, "exit must be smaller than entry")
    c = bars.close
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (c - sma(c, n)) / rolling_std(c, n)
    z[~np.isfinite(z)] = np.nan
    pos = hold(z < -entry, z > entry, z >= -exit, z <= exit)
    return Signal(pos, panel={f"z {n}": z}, levels=(-entry, -exit, exit, entry) if exit else (-entry, 0.0, entry))
