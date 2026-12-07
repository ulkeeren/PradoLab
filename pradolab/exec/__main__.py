"""Execution layer (paper server or Binance USDⓈ-M futures testnet) and the slippage comparison.

    python -m pradolab.exec status [--port 8060]       # which backends work; testnet needs BINANCE_TESTNET_API_KEY/_SECRET
    python -m pradolab.exec probe [--symbol BTCUSDT]    # public testnet endpoints, no keys: time, exchangeInfo, depth
    python -m pradolab.exec ladder --backend paper --root E:\\tgdata --symbol BTCUSDT --sizes 0.002,0.02,0.2,1
    python -m pradolab.exec report --root E:\\tgdata [--backend paper] [--slippage-bps 1]

`ladder` sends a market BUY then a reduce-only market SELL for every size, recording the book seen at send, the
latency and the fills in <root>/exec/<backend>.jsonl; `report` compares them with the backtest engine's slippage.
"""
import argparse
import glob
import inspect
import json
import logging
import os
import sys
import time

from ..backtest.engine import backtest
from . import binance as bn
from .backends import BookWatcher, Paper, Recorder, Testnet
from .slippage import load, mid, summarize, table

ENGINE_BPS = inspect.signature(backtest).parameters["slippage_bps"].default  # the backtest's --slippage-bps default
MAINNET_DEPTH = "https://fapi.binance.com/fapi/v1/depth?symbol={}&limit=20"  # public market data, for comparison


def _depth_line(name: str, d: dict) -> str:
    bids, asks = [[float(p), float(q)] for p, q in d["bids"]], [[float(p), float(q)] for p, q in d["asks"]]
    m = mid({"bids": bids, "asks": asks})
    return (f"{name:8} mid {m:,.2f}, spread {(asks[0][0] - bids[0][0]) / m * 1e4:.2f} bps, best bid/ask qty "
            f"{bids[0][1]:g}/{asks[0][1]:g}, 20 levels {sum(q for _, q in bids):g}/{sum(q for _, q in asks):g} "
            f"over {asks[-1][0] - bids[-1][0]:,.1f}")


def status(args):
    try:
        a = Paper(args.port).account()
        print(f"paper:   up on 127.0.0.1:{args.port}, wallet {a['totalWalletBalance']:,.2f} USDT")
    except bn.BinanceError:
        print(f"paper:   not running on 127.0.0.1:{args.port} (python -m pradolab.paper serve --root <dir>)")
    try:
        t = Testnet.from_env()
    except bn.Disabled as e:
        print(f"testnet: {e}")
        return
    offset = t.rest.sync_time()
    a = t.account()
    print(f"testnet: keys work, wallet {float(a['totalWalletBalance']):,.2f} USDT, clock offset {offset} ms")
    if t.hedge_mode():
        print("testnet: hedge mode is on; `ladder` needs one-way mode (Position Mode in the testnet UI)")


def probe(args):
    r = bn.Rest(bn.TESTNET_REST)
    offset = r.sync_time()
    print(f"time:    {bn.TESTNET_REST} clock offset {offset:+d} ms (server - local)")
    info = r.request("GET", "/fapi/v1/exchangeInfo")
    limits = ", ".join(f"{x['rateLimitType']} {x['limit']}/{x['intervalNum']}{x['interval'][0].lower()}"
                       for x in info["rateLimits"])
    print(f"info:    {len(info['symbols'])} symbols; limits {limits}; used weight {r.weight}")
    sym = next(s for s in info["symbols"] if s["symbol"] == args.symbol)
    f = {x["filterType"]: x for x in sym["filters"]}
    print(f"{args.symbol}: tick {f['PRICE_FILTER']['tickSize']}, step {f['LOT_SIZE']['stepSize']}, "
          f"min notional {f.get('MIN_NOTIONAL', {}).get('notional')}")
    print(_depth_line("testnet", r.request("GET", "/fapi/v1/depth", {"symbol": args.symbol, "limit": 20})))
    try:
        code, _, body = bn.http("GET", MAINNET_DEPTH.format(args.symbol), {})
        print(_depth_line("mainnet", json.loads(body)) if code == 200 else f"mainnet: depth HTTP {code}")
    except OSError as e:  # this network sees resets from fapi.binance.com REST now and then
        print(f"mainnet: depth not reachable ({type(e).__name__})")


def _position(ex, symbol: str) -> float:
    return sum(float(p["positionAmt"]) for p in ex.positions() if p["symbol"] == symbol)


def run_ladder(ex, books, rec, symbol: str, sizes: list[float], pause: float, wait: float, out=print):
    """A market BUY and a reduce-only market SELL per size, recorded by `rec`. Starts only from a flat one-way
    position, so whatever is left at the end was opened by this run and is closed."""
    if ex.hedge_mode():
        raise SystemExit("hedge mode (dualSidePosition) is on: the ladder's reduce-only orders need one-way mode")
    start = _position(ex, symbol)
    if abs(start) > 1e-12:
        raise SystemExit(f"{symbol} position is {start:g}: the ladder only runs from flat (close it or use another "
                         f"account); it never touches a position it did not open")
    keep = None
    try:
        book = books.wait(symbol)
        if ex.name == "paper":  # the paper server drops flat symbols from its feed; a far resting bid keeps it
            keep = ex.place(symbol, "BUY", sizes[0], type="LIMIT", price=round(mid(book) * 0.5, 1))
        for q in sizes:
            for side in ("BUY", "SELL"):
                time.sleep(pause)  # the book refills between orders
                try:
                    ack = rec.place(symbol, side, q, reduce_only=side == "SELL")
                except bn.ExecutionUnknown as e:
                    out(f"{side:4} {q:g}: outcome unknown ({e}); stopping, look it up by its clientOrderId")
                    return
                except bn.BinanceError as e:
                    out(f"{side:4} {q:g}: {e}")
                    break  # no reduce-only SELL after a failed BUY
                sent = float(ack.get("origQty") or q)
                fills = rec.wait_filled(ack["orderId"], sent, wait)
                got = sum(f["qty"] for f in fills)
                vwap = sum(f["price"] * f["qty"] for f in fills) / got if got else float("nan")
                out(f"{side:4} {sent:g}: filled {got:g} at {vwap:,.8g} in {len(fills)} fill(s)")
    finally:
        if keep:
            ex.cancel(symbol, keep["orderId"])
        left = _position(ex, symbol)  # all of it is this run's: it started flat
        if abs(left) > 1e-12:  # a SELL that did not fill, an unknown outcome or an interruption
            ex.place(symbol, "SELL" if left > 0 else "BUY", abs(left), reduce_only=True)
            out(f"closed the leftover position of {left:g}")


def ladder(args):
    sizes = [float(s) for s in args.sizes.split(",")]
    ex = Paper(args.port) if args.backend == "paper" else Testnet.from_env()
    books = BookWatcher(ex.ws, [args.symbol]).start()
    rec = None
    try:
        ex.start()
        rec = Recorder(ex, books, os.path.join(args.root, "exec", f"{ex.name}.jsonl")).start()
        run_ladder(ex, books, rec, args.symbol, sizes, args.pause, args.wait)
    finally:
        if rec:
            rec.close()
        ex.close()
        books.close()
    report(argparse.Namespace(**{**vars(args), "backend": ex.name}))


def report(args):
    paths = ([os.path.join(args.root, "exec", f"{args.backend}.jsonl")] if args.backend
             else sorted(glob.glob(os.path.join(args.root, "exec", "*.jsonl"))))
    edges = lambda s: [float(x) for x in s.split(",")]
    for path in paths:
        if not os.path.exists(path):
            sys.exit(f"no records at {path} (run `ladder` first)")
        name, rows = os.path.splitext(os.path.basename(path))[0], load(path, args.slippage_bps)
        for sym in sorted({r["symbol"] for r in rows} if args.symbol is None else {args.symbol}):
            mine = [r for r in rows if r["symbol"] == sym]
            print(f"\n## {name} {sym}: {len(mine)} market orders; engine model {args.slippage_bps:g} bps flat; "
                  f"bps against the mid at send, > 0 = paid\n")
            print("By notional (USDT):\n\n" + table(summarize(mine, "notional", edges(args.notional_edges))))
            print("\nBy % of the best level's quantity:\n\n"
                  + table(summarize(mine, "depth_pct", edges(args.depth_edges))))
        if name == "testnet":
            print("\nThe testnet book is thin and unrealistic: testnet slippage is not live slippage.")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m pradolab.exec", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status")
    s.add_argument("--port", type=int, default=8060)
    s = sub.add_parser("probe")
    s.add_argument("--symbol", default="BTCUSDT")
    for name in ("ladder", "report"):
        s = sub.add_parser(name)
        s.add_argument("--root", required=True, help="records go to <root>/exec/<backend>.jsonl")
        s.add_argument("--slippage-bps", type=float, default=ENGINE_BPS)
        s.add_argument("--notional-edges", default="1000,5000,25000,100000")
        s.add_argument("--depth-edges", default="10,50,100,200")
    sub.choices["report"].add_argument("--backend", choices=("paper", "testnet"), help="default: every file")
    sub.choices["report"].add_argument("--symbol", help="default: every symbol, one table each")
    s = sub.choices["ladder"]
    s.add_argument("--backend", choices=("paper", "testnet"), default="paper")
    s.add_argument("--symbol", default="BTCUSDT")
    s.add_argument("--sizes", default="0.002,0.02,0.2,1", help="base-asset quantities, comma separated")
    s.add_argument("--port", type=int, default=8060, help="paper server port")
    s.add_argument("--pause", type=float, default=1.0, help="seconds between orders")
    s.add_argument("--wait", type=float, default=10.0, help="seconds to wait for an order's fills")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        {"status": status, "probe": probe, "ladder": ladder, "report": report}[args.cmd](args)
    except (bn.Disabled, bn.HostRefused) as e:
        sys.exit(str(e))
    except bn.BinanceError as e:  # typed errors carry Binance's message, never a key
        sys.exit(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
