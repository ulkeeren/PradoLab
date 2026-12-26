"""Treasury curve carry: long the maturities that pay most if the curve stays as it is, short those that pay least (TG-78).

    python -m pradolab.xs.carry --root E:\\tgdata

Koijen, Moskowitz, Pedersen & Vrugt, "Carry" (Journal of Financial Economics 2018), their strategy on US Treasuries: six
maturities; carry of a bond = what it earns over the next month at an unchanged curve, less the one-month bill; divided by its
duration, like its return, so that a long bond does not rule the book; every month weights by rank, the longs adding up to 1 and
the shorts to -1. They report a Sharpe ratio of 0.68 for August 1971 to September 2012, and 0.78 with the carry averaged over
twelve months.

**Not an edge here.** The six maturities make 1.08 in the paper's years and 0.57 after them, but nearly all of it is the half-year
bond, whose yield on the curve of notes lies above the bill that finances it, times the leverage that equal duration gives it.
Without it: 0.28 in the paper's years, below zero since 2012. The table shows both.

Differences: zero-coupon bonds on the Federal Reserve's fitted curve instead of baskets of real ones, at the middle of the
paper's maturity groups (ours). Signal and return come from the same fit: an error of the fit looks like carry today and is
earned back next month. `lag` therefore takes the signal from some days before the trade; what disappears with it was never there.
"""
import argparse
import math
import os

import numpy as np

from . import markets as mk

YEARS = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 7.5])
MONTH = 1 / 12
SEEN = ("1971-08", "2012-09")  # the months of the paper


def ranks(n: int) -> np.ndarray:
    """[n] weights by rank, lowest carry first: the longs add up to 1, the shorts to -1."""
    w = np.arange(n) - (n - 1) / 2
    return w / w[w > 0].sum()


def book(curve, bill, ends, smooth: int = 1, lag: int = 0, cost_bp: float = 0.0, years=YEARS) -> np.ndarray:
    """[months] return of each month after ends[0]: `ends` are the rows of the curve on which a month ends, bill[k] is the return
    of the one-month bill bought at ends[k]. `cost_bp` of the value traded per side."""
    n, best = len(years), ranks(len(years))
    now = np.column_stack([mk.zero(curve[ends], y) for y in years])
    later = np.column_stack([mk.zero(curve[ends], y - MONTH) for y in years])
    old = curve[np.maximum(ends - lag, 0)]
    carry = np.column_stack([np.exp(y * mk.zero(old, y) - (y - MONTH) * mk.zero(old, y - MONTH)) for y in years])
    carry = (carry - 1 - bill[:, None]) / years
    if smooth > 1:
        s = np.cumsum(np.vstack([np.zeros(n), carry]), axis=0)
        carry = np.vstack([np.full((smooth - 1, n), np.nan), (s[smooth:] - s[:-smooth]) / smooth])
    w = np.where(np.isfinite(carry).all(axis=1)[:, None], best[np.argsort(np.argsort(carry, axis=1), axis=1)], 0.0)
    r = (np.exp(years * now[:-1] - (years - MONTH) * later[1:]) - 1 - bill[:-1, None]) / years
    traded = np.abs(np.diff(w / years, axis=0, prepend=0)).sum(axis=1)[:-1]
    return (w[:-1] * r).sum(axis=1) - traded * cost_bp / 1e4


def sharpe(x) -> float:
    return float(x.mean() / x.std(ddof=1) * math.sqrt(12))


def load(root: str):
    """(curve, bill, ends, month of each return): the month ends since the curve began."""
    m = mk.load(root)
    on = np.isfinite(m.curve).all(axis=1)
    day, curve = m.day[on] - 1, m.curve[on]  # a row is the midnight that ends its date
    month = day.astype("M8[ms]").astype("M8[M]")
    ends = np.flatnonzero(month[1:] != month[:-1])
    days, french = mk._french(os.path.join(root, "markets", "raw", mk.FACTORS))
    of = (days - 1).astype("M8[ms]").astype("M8[M]")
    growth = {k: np.prod(1 + french["RF"][of == k]) - 1 for k in np.unique(of)}  # a bill's month is known when it starts
    held = month[ends] + np.timedelta64(1, "M")
    known = np.array([k in growth for k in held])
    return curve, np.array([growth[k] for k in held[known]]), ends[known], held[known]


def main():
    a = argparse.ArgumentParser(prog="python -m pradolab.xs.carry")
    a.add_argument("--root", required=True)
    curve, bill, ends, month = load(a.parse_args().root)
    month = month[:-1]
    seen = (month >= np.datetime64(SEEN[0])) & (month <= np.datetime64(SEEN[1]))
    parts = {"before": month < np.datetime64(SEEN[0]), "paper": seen, "after": month > np.datetime64(SEEN[1])}
    print(f"months: {', '.join(f'{k} {v.sum()}' for k, v in parts.items())}, until {month[-1]}\n"
          f"{'carry of':<21}{'signal':<14}{'cost':>6}" + "".join(f"{k:>9}" for k in parts) + f"{'all':>9}{'worst month':>13}")
    for years, smooth in ((YEARS, 1), (YEARS, 12), (YEARS[1:], 1), (YEARS[1:], 12)):
        for lag, cost in ((0, 0), (1, 0), (5, 0), (1, 1)):
            x = book(curve, bill, ends, smooth, lag, cost, years)
            print(f"{len(years)} bonds, {smooth:>2} months   {lag} days old{'':<4}{cost:>4}bp" + "".join(f"{sharpe(x[v]):>9.2f}" for v in parts.values())
                  + f"{sharpe(x):>9.2f}{x.min() / x.std():>10.1f} sd")


if __name__ == "__main__":
    main()
