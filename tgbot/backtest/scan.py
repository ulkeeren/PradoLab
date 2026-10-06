"""One strategy, every symbol: per-symbol backtests and a cross-section summary.

Each symbol is backtested on its own with the same capital. The summary's `equal_weight_return` is the mean of the
per-symbol returns, i.e. the capital split equally across the symbols at the start and never rebalanced.
A strategy that works on one symbol and not on the rest is more likely luck than edge; the share of profitable
symbols and the median say more than the best row.
"""
import math

import numpy as np

from .engine import backtest
from .strategies import Strategy


def scan(bars_by_symbol: dict, strategy: Strategy, params: dict | None = None, side: str = "long_short",
         min_bars: int = 50, markets: dict | None = None, **engine_opts) -> dict:
    """{"rows": [per-symbol metrics], "skipped": [...], "summary": {...}}. Symbols with fewer than `min_bars` bars
    are skipped (too short for the indicators to warm up). `markets` maps symbols to their funding/margin data."""
    markets = markets or {}
    params = strategy.resolve(params)
    rows, skipped = [], []
    for symbol, bars in bars_by_symbol.items():
        if len(bars) < max(min_bars, 2):
            skipped.append({"symbol": symbol, "bars": len(bars)})
            continue
        res = backtest(bars, strategy.run(bars, params, side).position, market=markets.get(symbol), **engine_opts)
        rows.append({"symbol": symbol, **res.metrics})
    return {"params": params, "rows": rows, "skipped": skipped, "summary": summarize(rows)}


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"symbols": 0}
    ret = np.array([r["total_return"] for r in rows])
    bench = np.array([r["benchmark_return"] for r in rows])
    sharpe = np.array([r["sharpe"] for r in rows], dtype=float)
    sharpe = sharpe[np.isfinite(sharpe)]
    return {
        "symbols": len(rows),
        "profitable": float(np.mean(ret > 0)),
        "beat_benchmark": float(np.mean(ret > bench)),
        "equal_weight_return": float(ret.mean()),
        "median_return": float(np.median(ret)),
        "benchmark_mean_return": float(bench.mean()),
        "median_sharpe": float(np.median(sharpe)) if len(sharpe) else math.nan,
        "trades": int(sum(r["trades"] for r in rows)),
        "worst_drawdown": float(min(r["max_drawdown"] for r in rows)),
        "fees": float(sum(r["fees"] for r in rows)),
        "slippage": float(sum(r["slippage"] for r in rows)),
        "funding": float(sum(r["funding"] for r in rows)),
        "liquidations": int(sum(r["liquidations"] for r in rows)),
        "liquidated_symbols": int(sum(1 for r in rows if r["liquidations"])),
        "ruined": int(sum(1 for r in rows if r["ruined"])),
        "capped_symbols": int(sum(1 for r in rows if r["orders_capped"])),
        "refused_symbols": int(sum(1 for r in rows if r["orders_rejected"])),
    }
