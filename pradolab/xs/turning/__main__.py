"""python -m pradolab.xs.turning --root E:/tgdata --coins PANEL.npz [NAMES...]: every method on all markets, as one table.

Working out all exposures takes about an hour of CPU time, so each method's are kept in ROOT/markets/exposures.
"""
import argparse
import hashlib
import inspect
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .. import markets, phases, turns
from ..panel import DailyPanel
from . import methods


def world(root: str, coins: str):
    return markets.with_coins(markets.load(root), DailyPanel.load(coins))


def kept(root: str, name: str, method, m) -> str:
    """The file of a method's exposures, named after the code and the data they come from.
    shortcut: of what a method imports, only these files count; empty the folder after a change in classics/."""
    code = [Path(inspect.getfile(x)).read_bytes() for x in (method.fn, phases, turns, markets)]
    data = f"{name} {m.day[0]} {m.day[-1]} {m.name.tolist()}".encode()
    return os.path.join(root, "markets", "exposures", f"{name}-{hashlib.sha256(data + b''.join(code)).hexdigest()[:16]}.pkl")


def work(root: str, coins: str, name: str) -> None:
    m, method = world(root, coins), methods()[name]
    x, path = turns.exposures(m, method), kept(root, name, method, m)
    with open(path + f".{os.getpid()}", "wb") as f:
        pickle.dump(x, f)
    os.replace(f.name, path)


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m pradolab.xs.turning")
    p.add_argument("--root", required=True)
    p.add_argument("--coins", required=True, help="the daily coin panel (.npz) that `pradolab.xs` built")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("names", nargs="*", help="only these methods; the luck test then counts only them")
    a = p.parse_args()
    m, found = world(a.root, a.coins), methods()
    found = {k: found[k] for k in a.names or found}
    path = {k: kept(a.root, k, v, m) for k, v in found.items()}
    os.makedirs(os.path.join(a.root, "markets", "exposures"), exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        for job in [pool.submit(work, a.root, a.coins, k) for k in found if not os.path.exists(path[k])]:
            job.result()
    wanted = {}
    for k, v in path.items():
        with open(v, "rb") as f:
            wanted[k] = pickle.load(f)
    turns.show(turns.run(m, found, markets.phases_of, wanted)[0])


if __name__ == "__main__":
    main()
