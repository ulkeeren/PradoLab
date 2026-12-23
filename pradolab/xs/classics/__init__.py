"""Textbook strategies of well-known quant authors, run on the same daily lab as `strategies.py` (TG-59).

One module per theme. Each has a docstring that names the book or paper behind every rule and a
`GRID = [(family, params, fn), ...]`, with `fn(p, ctx, **params) -> weights [T x N]` as in `lab`; on top of
`lab.context`, `ctx["ohlcv"]` holds the daily candles (`ohlcv.load`). Parameters come from the source and were fixed
before the first run: every trial counts in the Deflated Sharpe, so none is tuned here. `python -m pradolab.xs
classics` runs them all next to the four TG-53 families. New modules are picked up by themselves.
"""
import importlib
import pkgutil


def modules() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(__path__))


def grid(only=None) -> list[tuple]:
    """Every module's trials, or those of the modules named in `only`."""
    return [t for m in (only or modules()) for t in importlib.import_module(f"{__name__}.{m}").GRID]
