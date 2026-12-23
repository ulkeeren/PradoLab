"""Paper loop with risk limits and a kill switch (TG-38). Never trades on mainnet: paper server or testnet only.

    python -m pradolab.paper serve --root E:\\tgdata                                  # the paper server, first
    python -m pradolab.risk run --root E:\\tgdata --symbols BTCUSDT,ETHUSDT --strategy sma_cross --params '{"fast":5,"slow":20}'
    python -m pradolab.risk kill --root E:\\tgdata [--reason "..."]    # halts the loop: cancels, flattens, exits
    python -m pradolab.risk status --root E:\\tgdata

Status, the kill file and an event log live in <root>/paper/loop (or --dir). The UI (python -m pradolab.ui) shows it
at /loop.html with a kill button. A kill file left in place halts the next run at once: delete it to start again.
"""
import argparse
import functools
import json
import logging
import os
import sys

from ..exec import binance as bn
from ..exec.backends import Paper, Testnet
from .core import Limits
from .loop import Loop, KlineFeed, read_status, write_kill


def loop_dir(args) -> str:
    return args.dir or os.path.join(args.root, "paper", "loop")


def run(args):
    # the paper server answers by itself within 15 s (it waits that long for a resubscribed feed); 10 s made it unknown
    ex = (Paper(args.port, http=functools.partial(bn.http, timeout=30)) if args.backend == "paper"
          else Testnet.from_env())  # Disabled without keys
    ex.start()
    if ex.hedge_mode():
        sys.exit("hedge mode is on: the loop's reduce-only orders need one-way mode")
    symbols = args.symbols.upper().split(",")
    feed = KlineFeed(ex.ws, symbols, args.interval).start()
    lim = Limits(args.symbol_limit, args.total_limit, args.daily_loss, args.stale_s)
    loop = Loop(ex, feed, args.strategy, json.loads(args.params), symbols, lim, args.target_vol, loop_dir(args),
                side=args.side, interval=args.interval, lookback=args.lookback, band=args.band,
                min_notional=args.min_notional)
    print(f"loop pid {os.getpid()} on {ex.name}: {args.strategy} {loop.params} on {','.join(symbols)} "
          f"{args.interval}; stop: python -m pradolab.risk kill --dir {loop_dir(args)}", flush=True)
    try:
        reason = loop.run(args.tick_s)
    finally:
        feed.close()
        ex.close()
    sys.exit(f"halted: {reason}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m pradolab.risk", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "kill", "status"):
        s = sub.add_parser(name)
        g = s.add_mutually_exclusive_group(required=True)
        g.add_argument("--root", help="data root; the loop writes to <root>/paper/loop")
        g.add_argument("--dir", help="the loop's folder instead of <root>/paper/loop")
    sub.choices["kill"].add_argument("--reason", default="kill command")
    s = sub.choices["run"]
    s.add_argument("--backend", choices=("paper", "testnet"), default="paper")
    s.add_argument("--port", type=int, default=8060, help="paper server port")
    s.add_argument("--symbols", default="BTCUSDT")
    s.add_argument("--strategy", default="sma_cross")
    s.add_argument("--params", default="{}", help='JSON, e.g. {"fast":5,"slow":20}')
    s.add_argument("--side", default="long_short", choices=("long_short", "long_only", "short_only"))
    s.add_argument("--interval", default="1m", help="kline interval: 1m 3m 5m 15m 30m 1h")
    s.add_argument("--target-vol", type=float, default=0.2, help="annualised volatility per symbol, x equity")
    s.add_argument("--lookback", type=int, default=60, help="bars in the volatility estimate (= warm-up)")
    s.add_argument("--band", type=float, default=0.25, help="rebalance only when the target moves this much")
    s.add_argument("--min-notional", type=float, default=100, help="skip orders smaller than this, USDT")
    s.add_argument("--symbol-limit", type=float, default=5_000, help="max |position| per symbol, USDT")
    s.add_argument("--total-limit", type=float, default=8_000, help="max sum of |positions|, USDT")
    s.add_argument("--daily-loss", type=float, default=300, help="halt at this loss since 00:00 UTC, USDT")
    s.add_argument("--stale-s", type=float, default=10, help="halt when market data is older than this")
    s.add_argument("--tick-s", type=float, default=2)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.cmd == "kill":
        write_kill(loop_dir(args), args.reason)
        print(f"kill file written to {loop_dir(args)}; the loop halts on its next tick")
    elif args.cmd == "status":
        print(json.dumps({k: v for k, v in (read_status(loop_dir(args)) or {"state": "not started"}).items()
                          if k != "curve"}, indent=2))
    else:
        try:
            run(args)
        except (bn.Disabled, bn.HostRefused) as e:
            sys.exit(str(e))


if __name__ == "__main__":
    main()
