"""Correlation heatmap view of a cross-sectional panel (tgbot/backtest/panel.py), served at /api/correlation."""
import time

import numpy as np

from ..backtest.data import DAY_MS, LoadStats
from ..backtest.panel import build_panel, corr, mean_offdiag


def correlation_view(api, req: dict) -> dict:
    """Return-correlation matrices of the top-N panel on its own clock and on every `coarse`-th bar, plus each
    symbol's median staleness. The first build of a range reads every symbol once to rank them (slow); segment-only
    results are cached like the bars."""
    from .server import _num, jsonable  # server imports this module

    exchange, start, end, _, mode, size = api._spec({**req, "kind": "dollar"})
    if start is None or end is None:
        raise ValueError("pick a start and an end")
    top, coarse = int(_num(req, "top", 30)), int(_num(req, "coarse", 10))
    if not 2 <= top <= 200:
        raise ValueError("top must be between 2 and 200")
    if coarse < 2:
        raise ValueError("the coarser clock must take every 2nd bar or fewer")

    def build():
        t0 = time.perf_counter()
        stats = LoadStats()
        p = build_panel(api.root, exchange, None, start, end, top, threshold=size if mode == "threshold" else None,
                        bars_per_day=size if mode == "bars_per_day" else None, stats=stats)
        if len(p.t_close) < 3:
            raise ValueError("not enough bars: widen the range or make the bars smaller")
        fine, rough = corr(p.returns), corr(p.every(coarse).returns)
        with np.errstate(all="ignore"):
            stale = np.nanmedian(p.staleness, axis=0) / 1000
        info = {"exchange": exchange, "bars": len(p.t_close), "bars_coarse": len(p.t_close) // coarse,
                "symbols": len(p.symbols), "threshold": p.threshold, "coarse": coarse,
                "bars_per_day": len(p.t_close) / ((end - start) / DAY_MS),
                "median_staleness_s": float(np.nanmedian(p.staleness)) / 1000,
                "mean_corr": mean_offdiag(fine), "mean_corr_coarse": mean_offdiag(rough),
                "first": int(p.t_close[0]), "last": int(p.t_close[-1]), "trades": stats.trades, "hours": stats.hours,
                "missing_hours": len(stats.missing_hours), "wal_hours": stats.wal_hours,
                "seconds": round(time.perf_counter() - t0, 3), "cached": False}
        # matrices as lists of rows: jsonable maps NaN to None only in 1-D arrays
        out = {"symbols": p.symbols, "corr": list(fine), "corr_coarse": list(rough), "staleness_s": stale}
        return out, info, stats.from_segments_only

    out, info = api._cached(("correlation", exchange, start, end, top, mode, size, coarse), build)
    return jsonable({"info": info, **out})
