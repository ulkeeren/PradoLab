"""Cross-sectional panel: T x N prices of many symbols on one market-wide dollar-bar clock.

Beta, correlation and stat-arb compare symbols bar by bar, so every symbol needs a price at the same instants.
Each symbol's own bars close at its own times, so they cannot be stacked into a matrix. Here one clock serves all:
a bar closes when the cumulative dollar volume of the whole symbol set crosses the next multiple of `threshold`.
That is the carry rule of the live dollar bars (`tgbot.bars`), except that bars close at the end of a millisecond:
every trade stamped at or before the close is in the bar, and a millisecond that crosses several multiples closes
one bar.

At each close every symbol gets its previous-tick price: its last trade at or before the close, never one after.
A symbol that has not traded yet has NaN. `staleness` is how old that trade is (ms). Stale prices are the price of
a common clock: a thin symbol's price barely moves from bar to bar, so its returns are mostly zero and its
correlation with everything shrinks towards zero (the Epps effect). Check staleness before trusting a correlation;
`Panel.every(k)` gives a coarser clock where that bias is smaller.

Trades are streamed hour by hour (`iter_trades`), so memory is one hour of the selected symbols plus the T x N
output. agg-id gaps are ignored: lost trades only slow the clock down a little, the prices stay previous-tick.

Look-ahead: `top` picks the symbols by dollar volume over the whole requested range, and a `bars_per_day` target is
turned into a threshold from the whole range's dollar volume. Both know the future of the range; give explicit
`symbols` and `threshold` when that matters.

python -m tgbot.backtest.panel --root E:\\tgdata --start 2026-11-30 [--end ...] [--top 50] [--bars-per-day 1000 |
       --threshold USD] [--symbols BTCUSDT,ETHUSDT] [--coarse 10] [--save [PATH]]
"""
import argparse
import os
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone

import numpy as np

from ..replay.__main__ import parse_ts
from .data import DAY_MS, LoadStats, activity_all, iter_trades


@dataclass
class Panel:
    """Row t = bar t (oldest first), column j = `symbols[j]`."""
    t_close: np.ndarray  # [T] int64, ms of the close
    symbols: list  # [N]
    price: np.ndarray  # [T, N] float64, previous-tick price; NaN before the symbol's first trade
    staleness: np.ndarray  # [T, N] float64, ms since that trade; NaN before the first trade
    threshold: float  # dollars per bar

    @property
    def returns(self) -> np.ndarray:
        """[T, N] log returns, row t = bar t-1 -> t; row 0 and anything next to a NaN price are NaN."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.diff(np.log(self.price), axis=0, prepend=np.nan)

    def every(self, k: int) -> "Panel":
        """The clock that closes every k-th bar (about the clock with k x threshold)."""
        rows = slice(k - 1, None, k)
        return replace(self, t_close=self.t_close[rows], price=self.price[rows], staleness=self.staleness[rows],
                       threshold=self.threshold * k)

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, t_close=self.t_close, symbols=np.array(self.symbols), price=self.price,
                            staleness=self.staleness, threshold=self.threshold)

    @classmethod
    def load(cls, path) -> "Panel":
        with np.load(path) as f:
            return cls(f["t_close"], f["symbols"].tolist(), f["price"], f["staleness"], float(f["threshold"]))


def build_panel(root, exchange, symbols=None, start_ms=None, end_ms=None, top=50, threshold=None, bars_per_day=None,
                stats: LoadStats | None = None) -> Panel:
    """The panel of `symbols` (None: the `top` symbols by dollar volume in the range, biggest first) over
    [start_ms, end_ms), on a dollar clock of `threshold` dollars per bar or about `bars_per_day` bars per day."""
    if threshold is None and bars_per_day is None:
        raise ValueError("give a threshold or a bars-per-day target")
    if symbols is not None:
        symbols = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
    if symbols is None or threshold is None:
        act = activity_all(root, exchange, symbols, start_ms, end_ms)
        if symbols is None:
            symbols = sorted(act, key=lambda s: -act[s]["dollar"])[:top]
        if threshold is None:
            days = max((act[s]["days"] for s in symbols if s in act), default=0)
            if not days > 0:
                raise ValueError("no trades for these symbols in the selected range")
            threshold = sum(act[s]["dollar"] for s in symbols if s in act) / days / bars_per_day
    if not symbols:
        raise ValueError("no symbols")
    if not threshold > 0:
        raise ValueError(f"threshold must be > 0, got {threshold}")

    col = {s: j for j, s in enumerate(symbols)}
    last_p = np.full(len(symbols), np.nan)
    last_t = np.full(len(symbols), np.nan)
    carry = 0.0  # bars' worth of dollars since the last close, in [0, 1)
    t_blocks, p_blocks, s_blocks = [], [], []
    for groups in iter_trades(root, exchange, symbols, start_ms, end_ms, stats):
        ts = np.concatenate([c["ts"] for c in groups.values()])
        usd = np.concatenate([c["price"] * c["qty"] for c in groups.values()])
        order = np.argsort(ts, kind="stable")
        ts, usd = ts[order], usd[order]
        first = np.flatnonzero(np.r_[True, ts[1:] != ts[:-1]])  # first trade of each millisecond
        cum = carry + np.cumsum(np.add.reduceat(usd, first)) / threshold
        n = np.floor(cum)
        closes = ts[first[np.flatnonzero(np.diff(n, prepend=0.0) > 0)]]
        carry = cum[-1] - n[-1]
        price, seen = np.tile(last_p, (len(closes), 1)), np.tile(last_t, (len(closes), 1))
        for symbol, c in groups.items():
            j = col[symbol]
            i = np.searchsorted(c["ts"], closes, "right") - 1  # last trade at or before each close
            ok = i >= 0
            price[ok, j], seen[ok, j] = c["price"][i[ok]], c["ts"][i[ok]]
            last_p[j], last_t[j] = c["price"][-1], c["ts"][-1]
        if len(closes):
            t_blocks.append(closes)
            p_blocks.append(price)
            s_blocks.append(closes[:, None] - seen)
    if not t_blocks:
        empty = np.empty((0, len(symbols)))
        return Panel(np.empty(0, dtype=np.int64), symbols, empty, empty.copy(), float(threshold))
    return Panel(np.concatenate(t_blocks), symbols, np.vstack(p_blocks), np.vstack(s_blocks), float(threshold))


def corr(returns: np.ndarray, min_obs: int = 3) -> np.ndarray:
    """N x N Pearson correlation of the columns, each pair over the rows where both are finite (a symbol listed
    late still pairs with the rest). NaN for pairs with fewer than `min_obs` rows or a column that never moves."""
    m = np.isfinite(returns).astype(float)
    x = np.where(m > 0, returns, 0.0)
    n = m.T @ m  # rows where both i and j exist
    sx, sxx = x.T @ m, (x * x).T @ m  # [i, j]: sum of x_i, x_i^2 over those rows
    with np.errstate(invalid="ignore", divide="ignore"):
        var = sxx - sx * sx / n
        r = (x.T @ x - sx * sx.T / n) / np.sqrt(var * var.T)
    r[(n < min_obs) | ~(var > 0) | ~(var.T > 0)] = np.nan
    np.fill_diagonal(r, np.where(np.diag(var) > 0, 1.0, np.nan))
    return r


def mean_offdiag(c: np.ndarray) -> float:
    """Mean pairwise correlation (the diagonal left out)."""
    v = c[~np.eye(len(c), dtype=bool)]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def main():
    p = argparse.ArgumentParser(prog="tgbot.backtest.panel")
    p.add_argument("--root", required=True, help="data root (recorded and/or imported trades)")
    p.add_argument("--exchange", default="binance_futures")
    p.add_argument("--start", required=True, help="UTC ISO time")
    p.add_argument("--end", help="UTC ISO time, exclusive (default: start + 1 day)")
    p.add_argument("--symbols", help="comma list (default: the --top symbols by dollar volume in the range)")
    p.add_argument("--top", type=int, default=50)
    size = p.add_mutually_exclusive_group()
    size.add_argument("--bars-per-day", type=float, default=1000.0, help="size the clock to about N bars per day")
    size.add_argument("--threshold", type=float, help="explicit dollars per bar")
    p.add_argument("--coarse", type=int, default=10, help="also report correlation on every k-th bar")
    p.add_argument("--save", nargs="?", const="", metavar="PATH",
                   help="save the panel as .npz (default path: ROOT/panel/panel-START-END-nN.npz)")
    args = p.parse_args()
    sys.stdout.reconfigure(errors="replace")

    start = parse_ts(args.start)
    end = parse_ts(args.end) if args.end else start + DAY_MS
    t0 = time.perf_counter()
    stats = LoadStats()
    panel = build_panel(args.root, args.exchange, args.symbols.split(",") if args.symbols else None, start, end,
                        args.top, args.threshold, None if args.threshold else args.bars_per_day, stats)
    T, N = panel.price.shape
    print(f"panel {T:,} bars x {N} symbols, ${panel.threshold:,.0f} per bar ({T / ((end - start) / DAY_MS):,.0f} "
          f"bars/day), from {stats.trades:,} aggTrades in {stats.hours} h, {len(stats.missing_hours)} missing "
          f"hour(s); {time.perf_counter() - t0:.1f} s")
    if T < 2:
        raise SystemExit("not enough bars: widen the range or lower the threshold")
    stale = np.nanmedian(panel.staleness, axis=0) / 1000
    order = np.argsort(stale)
    print(f"median staleness {np.nanmedian(panel.staleness) / 1000:.2f} s; freshest "
          + ", ".join(f"{panel.symbols[j]} {stale[j]:.2f}" for j in order[:3]) + "; stalest "
          + ", ".join(f"{panel.symbols[j]} {stale[j]:.1f}" for j in order[::-1][:3]) + " (s)")
    fine, coarse = mean_offdiag(corr(panel.returns)), mean_offdiag(corr(panel.every(args.coarse).returns))
    print(f"mean pairwise correlation {fine:.3f} every bar, {coarse:.3f} every {args.coarse} bars "
          f"(higher on the coarser clock = Epps effect from stale prices)")
    if args.save is not None:
        day = lambda ms: datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y%m%dT%H%M")  # noqa: E731
        path = args.save or os.path.join(args.root, "panel", f"panel-{day(start)}-{day(end)}-n{N}.npz")
        panel.save(path)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
