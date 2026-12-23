"""python -m pradolab.backtest --root E:\\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 \\
       --strategy sma_cross -p fast=10 -p slow=40 [--start 2026-10-06T17:00 --end ...] [--side long_only]

`-p name=v1,v2,...` with several values runs every combination on the same bars and prints them sorted by Sharpe.
Many combinations tried on one sample will find something that looks good by chance: check the winner on a range it
was not picked on. The DSR column deflates each Sharpe for the number of combinations tried (`--trials` sets an
effective number: lower when the combinations are near copies, higher to count earlier tries) and PBO is the chance
that the in-sample winner is below the median out of sample (pradolab/backtest/overfit.py). `--symbol all` (or a comma list) runs one parameter set on every recorded symbol instead, each
sized to its own bars-per-day. `--list` prints the strategies and their parameters. The web UI is `python -m pradolab.ui`.

Funding and liquidation use the data of `python -m pradolab.record futures` (run it for the same range first); without
it funding is left out and liquidations are checked on trade prices with a default maintenance rate, and the output
says so. `--leverage`, `--size` (share of equity used as margin) and `--margin cross|isolated` set the account.
"""
import argparse
import itertools
import math
import sys
import time

import numpy as np

from ..replay.__main__ import parse_ts
from .. import venues
from .data import KINDS, LoadStats, load_bars, load_bars_all
from .engine import EXECUTIONS, MARGINS, backtest, log_returns
from .market import load_markets, market_for
from .overfit import deflate_all, deflated_sharpe, pbo
from .scan import scan
from .strategies import SIDES, STRATEGIES

PCT = {"total_return", "benchmark_return", "return_before_costs", "max_drawdown", "win_rate", "avg_trade",
       "best_trade", "worst_trade", "exposure", "dsr", "pbo"}


def fmt(key: str, v) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, float) and not math.isfinite(v):
        return "-" if math.isnan(v) else "inf"
    if key in PCT:
        return f"{v * 100:+.2f}%" if key not in ("win_rate", "exposure", "dsr", "pbo") else f"{v * 100:.1f}%"
    if isinstance(v, int):
        return f"{v:,}"
    return f"{v:,.2f}" if abs(v) >= 100 else f"{v:.3f}"


def parse_grid(items: list[str]) -> dict[str, list[str]]:
    grid = {}
    for item in items:
        name, sep, values = item.partition("=")
        if not sep or not values:
            raise SystemExit(f"bad -p {item!r}, expected name=value or name=v1,v2,...")
        grid[name.strip()] = [v.strip() for v in values.split(",")]
    return grid


def list_strategies():
    for s in STRATEGIES.values():
        params = ", ".join(f"{p.name}={p.default}" for p in s.params)
        print(f"{s.name:<10} {s.label} ({s.family}): {params}\n           {s.doc}\n")


def main():
    p = argparse.ArgumentParser(prog="pradolab.backtest")
    p.add_argument("--list", action="store_true", help="list strategies and exit")
    p.add_argument("--root", help="data root (recorded and/or imported trades)")
    p.add_argument("--exchange", default="binance_futures", help="binance_futures (recorder) or binance_futures_hist")
    p.add_argument("--symbol", default="BTCUSDT", help="one symbol, a comma list, or 'all' (every recorded symbol)")
    p.add_argument("--start", help="UTC ISO time (default: oldest recorded hour)")
    p.add_argument("--end", help="UTC ISO time, exclusive (default: newest recorded hour)")
    p.add_argument("--bars", default="dollar", choices=sorted(KINDS))
    size = p.add_mutually_exclusive_group()
    size.add_argument("--bars-per-day", type=float, default=1000.0, help="size bars to about N per day (default)")
    size.add_argument("--threshold", type=float, help="explicit threshold (time bars: seconds)")
    p.add_argument("--strategy", default="sma_cross", choices=sorted(STRATEGIES))
    p.add_argument("-p", "--param", action="append", default=[], metavar="NAME=V[,V...]")
    p.add_argument("--side", default="long_short", choices=SIDES)
    venues.add_args(p)
    p.add_argument("--slippage-bps", type=float, default=1.0)
    p.add_argument("--execution", default="next_open", choices=EXECUTIONS)
    p.add_argument("--leverage", type=float, default=1.0, help="leverage setting at the exchange")
    p.add_argument("--size", type=float, default=1.0, help="share of equity used as margin per position (0-1]")
    p.add_argument("--margin", default="cross", choices=MARGINS)
    p.add_argument("--no-funding", action="store_true", help="leave funding payments out")
    p.add_argument("--capital", type=float, default=10_000.0)
    p.add_argument("--min-bars", type=int, default=50, help="multi-symbol: skip symbols with fewer bars")
    p.add_argument("--top", type=int, default=40, help="multi-symbol: rows to print (best and worst half each)")
    p.add_argument("--trials", type=float, help="trials the Deflated Sharpe counts (default: the combinations or "
                                                "symbols run here)")
    args = p.parse_args()
    args.fee_bps = venues.taker_bps(args.exchange, args.venue) if args.fee_bps is None else args.fee_bps

    sys.stdout.reconfigure(errors="replace")  # some symbols are not ASCII (e.g. Chinese names) on a cp125x console
    if args.list:
        return list_strategies()
    if not args.root:
        p.error("--root is required")

    strat = STRATEGIES[args.strategy]
    opts = dict(fee_bps=args.fee_bps, slippage_bps=args.slippage_bps, execution=args.execution,
                capital=args.capital, leverage=args.leverage, size=args.size, margin=args.margin)
    if args.symbol.lower() == "all" or "," in args.symbol:
        return run_many(args, strat, opts)

    t0 = time.perf_counter()
    stats = LoadStats()
    bars = load_bars(args.root, args.exchange, args.symbol, parse_ts(args.start), parse_ts(args.end), args.bars,
                     threshold=args.threshold, bars_per_day=None if args.threshold else args.bars_per_day, stats=stats)
    print(f"{len(bars):,} {args.bars} bars of {args.symbol.upper()} (threshold {bars.threshold:,.6g}) from "
          f"{stats.trades:,} aggTrades in {stats.hours} h; {stats.gaps} gap(s), {len(stats.missing_hours)} missing "
          f"hour(s); {time.perf_counter() - t0:.1f} s")
    if len(bars) < 2:
        raise SystemExit("not enough bars: widen the range or make the bars smaller")

    market = market_for(args.root, args.exchange, bars, not args.no_funding, args.venue)
    grid = parse_grid(args.param)
    combos = [dict(zip(grid, values)) for values in itertools.product(*grid.values())] or [{}]
    runs = []
    for combo in combos:
        params = strat.resolve(combo)
        res = backtest(bars, strat.run(bars, params, args.side).position, market=market, **opts)
        runs.append((params, res.metrics, log_returns(res.equity)))
    print_data_notes(runs[0][1], args)

    if len(runs) == 1:
        params, m, r = runs[0]
        if args.trials:
            m["dsr"] = deflated_sharpe(r, args.trials)
        print(f"\n{strat.label} {params} {args.side}, {args.leverage:g}x {args.margin}, size {args.size:g}, "
              f"fee {args.fee_bps:g} bps, slippage {args.slippage_bps:g} bps, fill at {args.execution}")
        for k, v in m.items():
            print(f"  {k:<17}{fmt(k, v):>14}")
        return

    returns = np.column_stack([r for *_, r in runs])
    for (_, m, _), d in zip(runs, deflate_all(returns, args.trials)):
        m["dsr"] = float(d)
    cols = ["total_return", "max_drawdown", "sharpe", "dsr", "trades", "win_rate", "liquidations"]
    runs.sort(key=lambda r: r[1]["sharpe"] if math.isfinite(r[1]["sharpe"]) else -math.inf, reverse=True)
    names = list(grid)
    print(f"\n{strat.label}, {len(runs)} combinations, sorted by Sharpe "
          f"(buy & hold {fmt('benchmark_return', runs[0][1]['benchmark_return'])}); DSR counts "
          f"{args.trials or len(runs):g} trials; PBO {fmt('pbo', pbo(returns))}")
    print("  ".join(f"{n:>8}" for n in names) + "  " + "  ".join(f"{c:>14}" for c in cols))
    for params, m, _ in runs:
        print("  ".join(f"{params[n]:>8}" for n in names) + "  " + "  ".join(f"{fmt(c, m[c]):>14}" for c in cols))


def run_many(args, strat, opts):
    params = {}
    for name, values in parse_grid(args.param).items():
        if len(values) > 1:
            raise SystemExit("a parameter grid and several symbols at once: pick one")
        params[name] = values[0]
    symbols = None if args.symbol.lower() == "all" else [s.strip() for s in args.symbol.split(",") if s.strip()]
    t0 = time.perf_counter()
    stats = LoadStats()
    bars = load_bars_all(args.root, args.exchange, symbols, parse_ts(args.start), parse_ts(args.end), args.bars,
                         threshold=args.threshold, bars_per_day=None if args.threshold else args.bars_per_day,
                         stats=stats)
    print(f"{len(bars)} symbols, {sum(len(b) for b in bars.values()):,} {args.bars} bars from {stats.trades:,} "
          f"aggTrades in {stats.hours} h; {stats.gaps} gap(s); {time.perf_counter() - t0:.1f} s")
    span = [min((int(b.t_open[0]) for b in bars.values() if len(b)), default=0),
            max((int(b.t_close[-1]) for b in bars.values() if len(b)), default=0)]
    markets = load_markets(args.root, args.exchange, list(bars), *span, not args.no_funding, args.venue)
    if len(markets) < len(bars):
        print(f"{len(bars) - len(markets)} symbol(s) not on {venues.VENUES[args.venue].label}, left out")
        bars = {s: b for s, b in bars.items() if s in markets}
    out = scan(bars, strat, params, args.side, args.min_bars, markets=markets, n_trials=args.trials, **opts)
    if out["rows"]:
        print_data_notes(out["rows"][0], args)
    rows = sorted(out["rows"], key=lambda r: r["sharpe"] if math.isfinite(r["sharpe"]) else -math.inf, reverse=True)
    if len(rows) > args.top:
        rows = rows[:args.top // 2] + [None] + rows[-(args.top - args.top // 2):]
    cols = ["bars", "total_return", "benchmark_return", "max_drawdown", "sharpe", "dsr", "trades", "win_rate",
            "liquidations"]
    print(f"\n{strat.label} {out['params']} {args.side}, sorted by Sharpe; {len(out['skipped'])} symbol(s) with fewer "
          f"than {args.min_bars} bars skipped")
    print(f"{'symbol':<16}" + "".join(f"{c:>17}" for c in cols))
    for r in rows:
        print("  ..." if r is None else f"{r['symbol']:<16}" + "".join(f"{fmt(c, r[c]):>17}" for c in cols))
    sm = out["summary"]
    if sm["symbols"]:
        print(f"\n{sm['symbols']} symbols: {sm['profitable'] * 100:.0f}% profitable, {sm['beat_benchmark'] * 100:.0f}% beat "
              f"buy & hold; equal-weight return {fmt('total_return', sm['equal_weight_return'])} (buy & hold "
              f"{fmt('total_return', sm['benchmark_mean_return'])}), median {fmt('total_return', sm['median_return'])}, "
              f"median Sharpe {fmt('sharpe', sm['median_sharpe'])}, {sm['trades']:,} trades")
        print(f"overfitting: DSR counts {args.trials or sm['symbols']:g} trials; PBO of picking the best symbol "
              f"{fmt('pbo', sm['pbo'])}")
        print(f"costs: fees {sm['fees']:,.2f}, slippage {sm['slippage']:,.2f}, funding {sm['funding']:+,.2f}; "
              f"{sm['liquidations']} liquidation(s) on {sm['liquidated_symbols']} symbol(s), "
              f"{sm['ruined']} account(s) wiped out")
        if sm["capped_symbols"] or sm["refused_symbols"]:
            print(f"position limits at {args.leverage:g}x: entries cut on {sm['capped_symbols']} symbol(s), "
                  f"refused on {sm['refused_symbols']} (their first tier allows less leverage)")


def print_data_notes(m: dict, args):
    if args.no_funding:
        print("funding: left out (--no-funding)")
    elif not m["funding_data"]:
        print("funding: no data for this range, left out; run: python -m pradolab.record futures --root "
              f"{args.root} --exchange {args.venue or args.exchange}")
    if not m["mark_data"]:
        print("liquidations: no mark prices, checked on trade prices (wicks further than the mark)")
    if not m["bracket_data"]:
        print("liquidations: no margin brackets, using a 2.5% maintenance rate")


if __name__ == "__main__":
    main()
