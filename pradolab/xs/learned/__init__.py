"""Strategies whose rule is learned from the past instead of written down: gradient boosting and the linear models it has
to beat, run on the same daily lab as the textbook rules (TG-65).

`core.py` holds the features, the targets and the walk-forward training every module shares. Each other module is one use
of a model and has a `GRID = [(family, params, fn), ...]` like `xs/classics`. Settings are fixed before the first run;
every trial counts in the overfitting checks. Needs requirements-ml.txt (README, "Gradient boosting"): run it from that
environment, `python -m pradolab.xs learned`. `combos/` holds the thousands of mixtures of TG-70, with a command of its
own.
"""
import importlib
import pkgutil


def modules() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if m.name not in ("core", "combos"))


def grid(only=None) -> list[tuple]:
    """Every module's trials, or those of the modules named in `only`."""
    return [t for m in (only or modules()) for t in importlib.import_module(f"{__name__}.{m}").GRID]
