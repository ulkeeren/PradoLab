"""python -m pradolab.xs panel --root E:\\tgdata [--start 2020-01-01] [--end 2026-12-15] [--top 50]

Builds (or loads from ROOT/xs/) the daily sector panel and prints its coverage: universe size per year, names per
sector, and the universe symbols the sector map does not list yet. Runs in Windows background mode (low CPU and
disk priority): the recorder shares the disk.
"""
import argparse
import ctypes
import os
import sys
from collections import Counter

import numpy as np

from . import sectors as sec
from .panel import DailyPanel, build


def background():
    if os.name == "nt":  # PROCESS_MODE_BACKGROUND_BEGIN: low CPU and I/O priority, the recorder goes first
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00100000)


def day_ms(s: str) -> int:
    return int(np.datetime64(s, "ms").astype(np.int64))


def panel_path(root, args) -> str:
    v = sec.load()["version"]
    return os.path.join(root, "xs", f"panel-{args.start}-{args.end}-top{args.top}-map{v}.npz")


def get_panel(args) -> DailyPanel:
    path = panel_path(args.root, args)
    if os.path.exists(path) and not getattr(args, "rebuild", False):
        return DailyPanel.load(path)
    p = build(args.root, day_ms(args.start), day_ms(args.end), top=args.top,
              progress=lambda i, n, s: print(f"\r{i}/{n} {s:<20}", end="", flush=True) if i % 10 == 0 or i == n else None)
    print()
    p.save(path)
    print(f"saved {path}")
    return p


def add_panel_args(p):
    p.add_argument("--root", required=True)
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-12-15", help="exclusive UTC day")
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--rebuild", action="store_true")


def coverage(p: DailyPanel):
    years = np.array([str(np.datetime64(int(d), "ms").astype("datetime64[Y]")) for d in p.day])
    n = p.universe.sum(axis=1)
    print(f"{len(p.day):,} days x {len(p.symbols)} symbols (map v{p.meta['map_version']}, top {p.meta['top']})")
    for y in np.unique(years):
        k = years == y
        print(f"  {y}: universe {n[k].min()}-{n[k].max()} names, mean {n[k].mean():.0f}")
    print(f"  data holes (most symbols' marks missing, no trading): "
          f"{', '.join(str(np.datetime64(int(d), 'ms').astype('datetime64[D]')) for d in p.day[p.hole]) or 'none'}")
    ever = p.universe.any(axis=0)
    print("names per sector (ever in the universe):",
          ", ".join(f"{s} {c}" for s, c in Counter(np.array(p.sector)[ever]).most_common()))
    other = [s for s, g, e in zip(p.symbols, p.sector, ever) if e and g == sec.OTHER]
    if other:
        print(f"not in the sector map ({len(other)}): {' '.join(other)}")


def main():
    ap = argparse.ArgumentParser(prog="pradolab.xs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_panel_args(sub.add_parser("panel", help="build the daily panel and show its coverage"))
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    background()
    if args.cmd == "panel":
        coverage(get_panel(args))


if __name__ == "__main__":
    main()
