"""The ways to see a turn of a market that `turns.run` compares (TG-76). Every module has METHODS = {name: turns.Method}."""
import importlib
import pkgutil


def methods() -> dict:
    out = {}
    for found in pkgutil.iter_modules(__path__):
        if found.name.startswith("_"):
            continue
        more = importlib.import_module(f"{__name__}.{found.name}").METHODS
        if out.keys() & more.keys():
            raise ValueError(f"two methods named {sorted(out.keys() & more.keys())}")
        out |= more
    return out
