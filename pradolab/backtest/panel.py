"""Cross-sectional panel: T x N prices of many symbols on one market-wide dollar-bar clock.

Beta, correlation and stat-arb compare symbols bar by bar, so every symbol needs a price at the same instants.
Each symbol's own bars close at its own times, so they cannot be stacked into a matrix. Here one clock serves all:
a bar closes when the cumulative dollar volume of the whole symbol set crosses the next multiple of `threshold`.
That is the carry rule of the live dollar bars (`pradolab.bars`), except that bars close at the end of a millisecond:
every trade stamped at or before the close is in the bar, and a millisecond that crosses several multiples closes
one bar.

At each close every symbol gets its previous-tick price: its last trade at or before the close, never one after.
A symbol that has not traded yet has NaN. `staleness` is how old that trade is (ms). Stale prices are the price of
a common clock: a thin symbol's price barely moves from bar to bar, so its returns are mostly zero and its
correlation with everything shrinks towards zero (the Epps effect). Check staleness before trusting a correlation;
`Panel.every(k)` gives a coarser clock where that bias is smaller.

`price` is a mark for signals, not a fill price: for a thin symbol it is often a trade printed long before the
close, so filling a decision taken at close t at `price[t]` (or at `price[t+1]`, often the same old trade) books
the move the signal reacted to as profit. Fill at `next_price[t]`, the first trade strictly after the close, or
later. Even that is optimistic on a fine clock: the clock runs on exchange event time, and a live system sees each
trade only after a network delay (tens of ms), so it decides a little later than `t_close` and fills later still.

Recording outages: a return whose interval holds an hour with no recording, or that is more than `gap_factor`
times the median bar long (an outage inside an hour), is NaN (`gap`), so it does not spike volatility estimates.

Trades are streamed hour by hour (`iter_trades`), so memory is one hour of the selected symbols plus the T x N
output; `max_bars` refuses to grow the output beyond a bound. agg-id gaps are ignored: lost trades only slow the
clock down a little, the prices stay previous-tick.

Look-ahead: `top` picks the symbols by dollar volume over the whole requested range, and a `bars_per_day` target is
turned into a threshold from the whole range's dollar volume. Both know the future of the range; give explicit
`symbols` and `threshold` when that matters.

python -m pradolab.backtest.panel --root E:\\tgdata --start 2026-11-30 [--end ...] [--top 50] [--bars-per-day 1000 |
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
from .data import DAY_MS, LoadStats, iter_trades

COLUMNS = ("agg_id", "ts", "price", "qty")  # all the panel reads (agg_id only orders same-ms trades)


@dataclass
class Panel:
    """Row t = bar t (oldest first), column j = `symbols[j]`."""
    t_close: np.ndarray  # [T] int64, ms of the close
    symbols: list  # [N]
    price: np.ndarray  # [T, N] float64, previous-tick price (a mark); NaN before the symbol's first trade
    staleness: np.ndarray  # [T, N] float64, ms since that trade; NaN before the first trade
    next_price: np.ndarray  # [T, N] float64, first trade strictly after the close; NaN if none in the range
    next_ts: np.ndarray  # [T, N] float64, ms of that trade
    gap: np.ndarray  # [T] bool, the bar t-1 -> t spans a recording outage
    threshold: float  # dollars per bar

    @property
    def returns(self) -> np.ndarray:
        """[T, N] log returns, row t = bar t-1 -> t; row 0, `gap` rows and anything next to a NaN price are NaN."""
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.diff(np.log(self.price), axis=0, prepend=np.nan)
        r[self.gap] = np.nan
        return r

    def without(self, drop) -> "Panel":
        """The panel without the symbols in `drop`."""
        keep = [j for j, s in enumerate(self.symbols) if s not in drop]
        return replace(self, symbols=[self.symbols[j] for j in keep], price=self.price[:, keep],
                       staleness=self.staleness[:, keep], next_price=self.next_price[:, keep], next_ts=self.next_ts[:, keep])

    def every(self, k: int) -> "Panel":
        """The clock that closes every k-th bar (about the clock with k x threshold)."""
        if int(k) != k or k < 1:
            raise ValueError(f"every(k) needs a whole k >= 1, got {k}")
        idx = np.arange(k - 1, len(self.t_close), k)
        gaps = np.cumsum(self.gap)[idx] if len(idx) else np.zeros(0, dtype=np.int64)
        return replace(self, t_close=self.t_close[idx], price=self.price[idx], staleness=self.staleness[idx],
                       next_price=self.next_price[idx], next_ts=self.next_ts[idx],
                       gap=np.diff(gaps, prepend=0) > 0, threshold=self.threshold * k)

    def save(self, path) -> str:
        """Write a .npz (the extension is added when missing) and return its path."""
        path = str(path) if str(path).endswith(".npz") else f"{path}.npz"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, t_close=self.t_close, symbols=np.array(self.symbols), price=self.price,
                            staleness=self.staleness, next_price=self.next_price, next_ts=self.next_ts, gap=self.gap,
                            threshold=self.threshold)
        return path

    @classmethod
    def load(cls, path) -> "Panel":
        with np.load(path) as f:
            return cls(f["t_close"], f["symbols"].tolist(), f["price"], f["staleness"], f["next_price"], f["next_ts"],
                       f["gap"], float(f["threshold"]))


def dollar_volume(root, exchange, symbols=None, start_ms=None, end_ms=None) -> dict[str, tuple[float, float]]:
    """{SYMBOL: (dollar volume, days its trading hours cover)} over the range, reading only the panel's columns."""
    stats, usd = LoadStats(), {}
    for groups in iter_trades(root, exchange, symbols, start_ms, end_ms, stats, columns=COLUMNS):
        for s, c in groups.items():
            usd[s] = usd.get(s, 0.0) + float(c["price"] @ c["qty"])
    return {s: (v, stats.symbols[s].covered_ms / DAY_MS) for s, v in usd.items()}


def build_panel(root, exchange, symbols=None, start_ms=None, end_ms=None, top=50, threshold=None, bars_per_day=None,
                stats: LoadStats | None = None, max_bars: int | None = None, gap_factor: float = 30.0) -> Panel:
    """The panel of `symbols` (None: the `top` symbols by dollar volume in the range, biggest first) over
    [start_ms, end_ms), on a dollar clock of `threshold` dollars per bar or about `bars_per_day` bars per day.
    Raises ValueError as soon as the panel would get more than `max_bars` rows."""
    if threshold is None and bars_per_day is None:
        raise ValueError("give a threshold or a bars-per-day target")
    if symbols is not None:
        symbols = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
    if symbols is None or threshold is None:
        act = dollar_volume(root, exchange, symbols, start_ms, end_ms)
        if symbols is None:
            symbols = sorted(act, key=lambda s: -act[s][0])[:top]
        if threshold is None:
            days = max((act[s][1] for s in symbols if s in act), default=0)
            if not days > 0:
                raise ValueError("no trades for these symbols in the selected range")
            threshold = sum(act[s][0] for s in symbols if s in act) / days / bars_per_day
    if not symbols:
        raise ValueError("no symbols")
    if not threshold > 0:
        raise ValueError(f"threshold must be > 0, got {threshold}")

    stats = stats if stats is not None else LoadStats()
    missing_before = len(stats.missing_hours)
    col = {s: j for j, s in enumerate(symbols)}
    last_p = np.full(len(symbols), np.nan)
    last_t = np.full(len(symbols), np.nan)
    pend = np.zeros(len(symbols), dtype=np.int64)  # first row still waiting for the symbol's next trade
    fills = []  # (column, rows a:b, price, ts): rows of earlier hours whose next trade came in a later hour
    carry = 0.0  # bars' worth of dollars since the last close, in [0, 1)
    rows = 0
    blocks = []
    for groups in iter_trades(root, exchange, symbols, start_ms, end_ms, stats, columns=COLUMNS):
        ts = np.concatenate([c["ts"] for c in groups.values()])
        usd = np.concatenate([c["price"] * c["qty"] for c in groups.values()])
        order = np.argsort(ts, kind="stable")
        ts, usd = ts[order], usd[order]
        first = np.flatnonzero(np.r_[True, ts[1:] != ts[:-1]])  # first trade of each millisecond
        cum = carry + np.cumsum(np.add.reduceat(usd, first)) / threshold
        n = np.floor(cum)
        closes = ts[first[np.flatnonzero(np.diff(n, prepend=0.0) > 0)]]
        carry = cum[-1] - n[-1]
        if max_bars is not None and rows + len(closes) > max_bars:
            raise ValueError(f"more than {max_bars:,} bars: raise the threshold or shorten the range")
        price, seen = np.tile(last_p, (len(closes), 1)), np.tile(last_t, (len(closes), 1))
        nxt, nxt_ts = np.full_like(price, np.nan), np.full_like(price, np.nan)
        for symbol, c in groups.items():
            j = col[symbol]
            if pend[j] < rows:
                fills.append((j, pend[j], rows, c["price"][0], c["ts"][0]))
            i = np.searchsorted(c["ts"], closes, "right")  # first trade after each close; i - 1: last at or before
            ok, after = i > 0, i < len(c["ts"])
            price[ok, j], seen[ok, j] = c["price"][i[ok] - 1], c["ts"][i[ok] - 1]
            nxt[after, j], nxt_ts[after, j] = c["price"][i[after]], c["ts"][i[after]]
            pend[j] = rows + int(after.sum())  # closes increase, so the waiting rows are a suffix
            last_p[j], last_t[j] = c["price"][-1], c["ts"][-1]
        if len(closes):
            blocks.append((closes, price, closes[:, None] - seen, nxt, nxt_ts))
            rows += len(closes)
    if not blocks:
        e = np.empty((0, len(symbols)))
        return Panel(np.empty(0, dtype=np.int64), symbols, e, e.copy(), e.copy(), e.copy(), np.zeros(0, bool),
                     float(threshold))
    t_close, price, stale, nxt, nxt_ts = (np.concatenate(x) for x in zip(*blocks))
    del blocks
    for j, a, b, p, t in fills:
        nxt[a:b, j], nxt_ts[a:b, j] = p, t
    gap = np.zeros(len(t_close), dtype=bool)
    for h in stats.missing_hours[missing_before:]:
        i = np.searchsorted(t_close, h)  # the first close after the unrecorded hour
        if 0 < i < len(gap):
            gap[i] = True
    dt = np.diff(t_close)
    if len(dt):
        gap[1:] |= dt > gap_factor * np.median(dt)
    return Panel(t_close, symbols, price, stale, nxt, nxt_ts, gap, float(threshold))


def corr(returns: np.ndarray, min_obs: int | None = None, complete: bool = False) -> np.ndarray:
    """N x N Pearson correlation of the columns, each pair over the rows where both are finite (a symbol listed
    late still pairs with the rest). NaN for pairs with fewer than `min_obs` rows (default: 30 or a tenth of the
    rows, whichever is more) or a column that never moves. A pairwise matrix need not be positive semi-definite;
    `complete=True` uses only the rows where every column is finite, which is what PCA needs."""
    if complete:
        returns = returns[np.isfinite(returns).all(axis=1)]
    if min_obs is None:
        min_obs = max(30, int(np.ceil(0.1 * len(returns))))
    m = np.isfinite(returns).astype(float)
    x = np.where(m > 0, returns, 0.0)
    n = m.T @ m  # rows where both i and j exist
    sx, sxx = x.T @ m, (x * x).T @ m  # [i, j]: sum of x_i, x_i^2 over those rows
    with np.errstate(invalid="ignore", divide="ignore"):
        var = sxx - sx * sx / n
        r = (x.T @ x - sx * sx.T / n) / np.sqrt(var * var.T)
    bad = (n < min_obs) | ~(var > 0) | ~(var.T > 0)
    r[bad] = np.nan
    np.fill_diagonal(r, np.where(np.diag(bad), np.nan, 1.0))
    return r


def mean_offdiag(c: np.ndarray) -> float:
    """Mean pairwise correlation (the diagonal left out)."""
    v = c[~np.eye(len(c), dtype=bool)]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def main():
    p = argparse.ArgumentParser(prog="pradolab.backtest.panel")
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
    if args.coarse < 1:
        p.error("--coarse must be >= 1")

    start = parse_ts(args.start)
    end = parse_ts(args.end) if args.end else start + DAY_MS
    t0 = time.perf_counter()
    stats = LoadStats()
    try:
        panel = build_panel(args.root, args.exchange, args.symbols.split(",") if args.symbols else None, start, end,
                            args.top, args.threshold, args.bars_per_day if args.threshold is None else None, stats)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    T, N = panel.price.shape
    print(f"panel {T:,} bars x {N} symbols, ${panel.threshold:,.0f} per bar ({T / ((end - start) / DAY_MS):,.0f} "
          f"bars/day), from {stats.trades:,} aggTrades in {stats.hours} h, {len(stats.missing_hours)} missing "
          f"hour(s), {int(panel.gap.sum())} bar(s) across an outage; {time.perf_counter() - t0:.1f} s")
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
        path = panel.save(args.save or os.path.join(args.root, "panel", f"panel-{day(start)}-{day(end)}-n{N}.npz"))
        print(f"saved {path}")


if __name__ == "__main__":
    main()
