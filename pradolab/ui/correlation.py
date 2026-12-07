"""Correlation heatmap view of a cross-sectional panel (pradolab/backtest/panel.py), served at /api/correlation.

The UI runs on the recorder's machine, so a request is bounded before it can allocate: at most `MAX_DAYS` of range,
at most `MAX_CELLS` T x N cells (a bars-per-day request is checked up front, a threshold request stops as soon as
the panel grows past it), and one build at a time.
"""
import math
import threading
import time

import numpy as np

from ..backtest.data import DAY_MS, LoadStats
from ..backtest.panel import build_panel, corr, mean_offdiag

MAX_DAYS = 31
MAX_CELLS = 10_000_000  # 80 MB per T x N float64 array; a build holds about eight of them
MIN_BARS = 30  # rows `corr` needs for a number, on the coarser clock too
_BUILD = threading.Lock()  # each build reads whole hours of trades (about 1.5 GB at the peak)


def correlation_view(api, req: dict) -> dict:
    """Return-correlation matrices of the top-N panel on its own clock and on every `coarse`-th bar, plus each
    symbol's median staleness. The first build of a range reads every symbol once to rank them (slow); segment-only
    results are cached like the bars."""
    from .server import _num, jsonable  # server imports this module

    def whole(key, default):
        v = _num(req, key, default)
        if not math.isfinite(v) or v != int(v):
            raise ValueError(f"{key} must be a whole number, got {v}")
        return int(v)

    try:
        exchange, start, end, _, mode, size = api._spec({**req, "kind": "dollar"})
    except OverflowError:
        raise ValueError("start, end and size must be finite numbers") from None
    if start is None or end is None:
        raise ValueError("pick a start and an end")
    if not math.isfinite(size):
        raise ValueError("bar size must be a finite number")
    if not 0 < end - start <= MAX_DAYS * DAY_MS:
        raise ValueError(f"pick a range of up to {MAX_DAYS} days, with the end after the start")
    top, coarse = whole("top", 30), whole("coarse", 10)
    if not 2 <= top <= 200:
        raise ValueError("top must be between 2 and 200")
    if coarse < 2:
        raise ValueError("the coarser clock must take every 2nd bar or fewer")
    max_bars = MAX_CELLS // top
    if mode == "bars_per_day" and size * (end - start) / DAY_MS > max_bars:
        raise ValueError(f"about {size * (end - start) / DAY_MS:,.0f} bars of {top} symbols is more than "
                         f"{MAX_CELLS:,} cells: fewer bars per day, fewer symbols or a shorter range")

    def build():
        t0 = time.perf_counter()
        stats = LoadStats()
        p = build_panel(api.root, exchange, None, start, end, top, threshold=size if mode == "threshold" else None,
                        bars_per_day=size if mode == "bars_per_day" else None, stats=stats, max_bars=max_bars)
        if len(p.t_close) // coarse < MIN_BARS:
            raise ValueError(f"every {coarse} bars leaves {len(p.t_close) // coarse} bars, fewer than {MIN_BARS}: "
                             "lower k, use more bars per day or a longer range")
        fine, rough = corr(p.returns), corr(p.every(coarse).returns)
        with np.errstate(all="ignore"):
            stale = np.nanmedian(p.staleness, axis=0) / 1000
        info = {"exchange": exchange, "bars": len(p.t_close), "bars_coarse": len(p.t_close) // coarse,
                "symbols": len(p.symbols), "threshold": p.threshold, "coarse": coarse,
                "bars_per_day": len(p.t_close) / ((end - start) / DAY_MS),
                "median_staleness_s": float(np.nanmedian(p.staleness)) / 1000,
                "mean_corr": mean_offdiag(fine), "mean_corr_coarse": mean_offdiag(rough),
                "first": int(p.t_close[0]), "last": int(p.t_close[-1]), "trades": stats.trades, "hours": stats.hours,
                "missing_hours": len(stats.missing_hours), "gap_bars": int(p.gap.sum()), "wal_hours": stats.wal_hours,
                "seconds": round(time.perf_counter() - t0, 3), "cached": False}
        # matrices as lists of rows: jsonable maps NaN to None only in 1-D arrays
        out = {"symbols": p.symbols, "corr": list(fine), "corr_coarse": list(rough), "staleness_s": stale}
        return out, info, stats.from_segments_only

    with _BUILD:  # a second request for the same panel waits here and then reads it from the cache
        out, info = api._cached(("correlation", exchange, start, end, top, mode, size, coarse), build)
    return jsonable({"info": info, **out})
