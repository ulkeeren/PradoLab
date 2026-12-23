"""Who holds what: rules on the open interest and the long/short ratios of BTC and ETH (`record/metrics.py`), daily.

`load` puts the 5-minute history on the panel's rows, NaN wherever it does not exist (BTC starts on 2020-09-01, ETH on
2021-12-01, some days are missing). Row t has the last snapshot before day[t], at most an hour old, and the mean log
taker ratio of the day that ends 5 minutes before midnight: that column covers the 5 minutes AFTER its stamp, so the
23:55 row is not finished at midnight. No data, no position. Each coin gets half of the equity, long, short or flat;
until ETH's history starts the other half stays in cash. "Unusual" is `classics.events.zscore`: against the 90 days
before.

None of these has a clean academic source for a perpetual; the futures books and traders' sites repeat them:
- `quadrants`: the open-interest table of the futures books (e.g. John Murphy, "Technical Analysis of the Futures
  Markets", 1986). Price up + open interest up: new longs, the rise is strong. Price down + open interest up: new
  shorts, the fall is strong. Price up + open interest down: shorts covering, a weak rise. Price down + open interest
  down: longs giving up, the fall is near its end. `oi="up"` trades the first two WITH the price, `oi="down"` the last
  two AGAINST it, each flat otherwise, so the two trials never hold a coin on the same day and add up to the whole table. Moves are over 7
  days, a full week because weekends are quiet; open interest is counted in coins, since in dollars it rises with the
  price.
- `oi_flush`: a one-day fall of the open interest beyond 2 sd is a wave of liquidations, which push the price too far.
  Take the other side of that day's price move for two days (the horizon of `events.crash_rebound`).
- `crowding`: all accounts against the top traders. When the log ratio of the all-accounts long/short ratio to the top
  traders' position ratio is more than 1 sd above normal, small accounts are unusually long: short. Mirrored for
  longs.
- `taker_flow`: Chordia & Subrahmanyam, "Order imbalance and individual stock returns" (2004): imbalances persist, so
  yesterday's points to today's return. Go with a taker buy/sell ratio more than 1 sd from normal, for a day.
"""
import os

import numpy as np
import pyarrow.parquet as pq

from ..record import metrics
from ..record.futures import MINUTE_MS
from .classics.calendar import lag
from .classics.events import recent, zscore
from .intraday import SYMBOLS, WEIGHT
from .panel import DAY_MS

LEVELS = ("oi", "top_positions", "all_accounts")
STEP = 5 * MINUTE_MS
MAX_AGE = 60 * MINUTE_MS


def load(root, p) -> dict[str, np.ndarray]:
    """{"oi", "top_positions", "all_accounts", "log_taker"}: [T x N], see the module doc."""
    out = {c: np.full(p.close.shape, np.nan) for c in (*LEVELS, "log_taker")}
    for s in SYMBOLS:
        path = metrics.path(root, s)
        if not os.path.exists(path):
            raise SystemExit(f"no {path} (run: python -m pradolab.record metrics --root {root})")
        j, t = p.symbols.index(s), pq.read_table(path, columns=["ts", *LEVELS, "taker_ratio"])
        ts = t["ts"].to_numpy()
        for c in LEVELS:
            x = t[c].to_numpy()
            ok = x > 0  # Binance writes 0 or nothing when it has no number
            seen, x = np.r_[-np.inf, ts[ok]], np.r_[np.nan, x[ok]]
            i = np.searchsorted(seen, p.day) - 1
            out[c][:, j] = np.where(p.day - seen[i] <= MAX_AGE, x[i], np.nan)
        x, row = t["taker_ratio"].to_numpy(), (ts + STEP - p.day[0]) // DAY_MS + 1
        ok = (x > 0) & (row >= 0) & (row < len(p.day))
        n = np.bincount(row[ok], minlength=len(p.day))
        total = np.bincount(row[ok], np.log(x[ok]), len(p.day))
        out["log_taker"][:, j] = np.where(n >= DAY_MS // STEP // 2, total / np.maximum(n, 1), np.nan)
    return out


def _change(x, days: int) -> np.ndarray:
    return np.log(x / lag(x, days))


def _book(p, side) -> np.ndarray:
    return np.where(p.universe, WEIGHT * np.nan_to_num(side), 0.0)


def quadrants(p, ctx, oi: str, days: int = 7):
    move, change = np.sign(_change(p.close, days)), _change(ctx["metrics"]["oi"], days)
    return _book(p, np.where(change > 0, move, 0.0) if oi == "up" else np.where(change < 0, -move, 0.0))


def oi_flush(p, ctx, k: float = 2.0, hold: int = 2):
    flush = zscore(_change(ctx["metrics"]["oi"], 1)) < -k
    return _book(p, recent(np.where(flush, -np.sign(np.nan_to_num(ctx["r"])), 0.0), hold))


def _unusual(x, k: float) -> np.ndarray:
    z = zscore(x)
    return np.where(np.abs(z) > k, np.sign(z), 0.0)


def crowding(p, ctx, k: float = 1.0):
    return _book(p, -_unusual(np.log(ctx["metrics"]["all_accounts"] / ctx["metrics"]["top_positions"]), k))


def taker_flow(p, ctx, k: float = 1.0):
    return _book(p, _unusual(ctx["metrics"]["log_taker"], k))


GRID = [("quadrants", {"oi": "up", "days": 7}, quadrants),
        ("quadrants", {"oi": "down", "days": 7}, quadrants),
        ("oi_flush", {"k": 2.0, "hold": 2}, oi_flush),
        ("crowding", {"k": 1.0}, crowding),
        ("taker_flow", {"k": 1.0}, taker_flow)]
