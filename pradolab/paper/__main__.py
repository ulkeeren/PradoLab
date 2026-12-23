"""Paper trading on USDT perpetuals with live public market data (no API key).

    python -m pradolab.paper serve --root E:\\tgdata [--port 8060] [--balance 10000] [--taker-bps 5] [--maker-bps 2]
    python -m pradolab.paper serve --root E:\\tgdata --exchange bybit_futures --port 8061   # then --port 8061 below
    python -m pradolab.paper order BTCUSDT BUY 0.002                     # market
    python -m pradolab.paper order BTCUSDT SELL 0.002 --price 95000      # limit (GTC)
    python -m pradolab.paper order BTCUSDT SELL 0.002 --reduce-only
    python -m pradolab.paper order BTCUSDT BUY 0.002 --callback-rate 0.5 [--activation-price 58000]   # trailing stop
    python -m pradolab.paper cancel BTCUSDT 7
    python -m pradolab.paper orders [--all] | positions | account | fills [--symbol BTCUSDT] [--limit 20]
    python -m pradolab.paper leverage BTCUSDT 10
    python -m pradolab.paper margin BTCUSDT isolated|cross
"""
import argparse
import json
import logging
import sys
import urllib.error
import urllib.request
from urllib.parse import urlencode

from .. import venues
from .core import SIDES
from .feeds import FEEDS
from .server import Service, make_server

DEFAULT_PORT = 8060


def call(port: int, method: str, path: str, **params):
    """One request to the paper server; returns (HTTP status, JSON body)."""
    query = urlencode({k: v for k, v in params.items() if v is not None})
    url, data = f"http://127.0.0.1:{port}{path}", None
    if method == "POST":
        data = query.encode()
    else:
        url += "?" + query
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never route localhost through a proxy
    try:
        with opener.open(urllib.request.Request(url, data=data, method=method), timeout=30) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def serve(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        rules = venues.order_rules(args.exchange)
    except Exception as e:
        sys.exit(f"no order rules from {args.exchange} ({e!r}); try again")
    svc = Service(args.root, args.balance, args.taker_bps, args.maker_bps, args.exchange, rules)
    svc.settle_missed()
    svc.start_feed()
    server = make_server(svc, port=args.port)
    logging.getLogger("pradolab.paper").info("paper trading %s on http://127.0.0.1:%d, state in %s", args.exchange, args.port, svc.dir)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        with svc.lock:
            svc.commit()  # the trailing stops' latest extremes


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pradolab.paper", description=__doc__.split("\n")[0])
    port = argparse.ArgumentParser(add_help=False)
    port.add_argument("--port", type=int, default=DEFAULT_PORT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", parents=[port], help="run the paper trading server")
    s.add_argument("--root", required=True, help="data root; state goes to <root>/paper/, brackets from <root>/futures/")
    s.add_argument("--balance", type=float, default=10_000.0, help="starting USDT balance (only for a new account)")
    s.add_argument("--exchange", default="binance_futures", choices=sorted(FEEDS),
                   help="whose market data and rules; run one server per exchange, each on its own --port")
    s.add_argument("--taker-bps", type=float, help="default: the exchange's fee without a volume tier")
    s.add_argument("--maker-bps", type=float)
    o = sub.add_parser("order", parents=[port], help="market; limit with --price; trailing stop with --callback-rate")
    o.add_argument("symbol")
    o.add_argument("side", type=str.upper, choices=SIDES)
    o.add_argument("quantity")
    kind = o.add_mutually_exclusive_group()
    kind.add_argument("--price")
    kind.add_argument("--callback-rate", help="TRAILING_STOP_MARKET: callback in percent, 0.1..10")
    o.add_argument("--activation-price", help="trailing stop: inactive until a trade reaches this price")
    o.add_argument("--reduce-only", action="store_true")
    c = sub.add_parser("cancel", parents=[port])
    c.add_argument("symbol")
    c.add_argument("order_id")
    for name in ("orders", "fills"):
        x = sub.add_parser(name, parents=[port])
        x.add_argument("--symbol")
        x.add_argument("--limit", type=int, default=20, help="with fills or orders --all")
        if name == "orders":
            x.add_argument("--all", action="store_true", help="also filled, canceled and expired orders")
    sub.add_parser("positions", parents=[port])
    sub.add_parser("account", parents=[port])
    lv = sub.add_parser("leverage", parents=[port])
    lv.add_argument("symbol")
    lv.add_argument("leverage", type=int)
    m = sub.add_parser("margin", parents=[port])
    m.add_argument("symbol")
    m.add_argument("type", choices=("isolated", "cross"))
    args = ap.parse_args(argv)

    if args.cmd == "serve":
        return serve(args)
    p = args.port
    if args.cmd == "order":
        typ = "LIMIT" if args.price else "TRAILING_STOP_MARKET" if args.callback_rate else "MARKET"
        status, out = call(p, "POST", "/fapi/v1/order", symbol=args.symbol, side=args.side, type=typ,
                           quantity=args.quantity, price=args.price, callbackRate=args.callback_rate,
                           activationPrice=args.activation_price, reduceOnly="true" if args.reduce_only else None)
    elif args.cmd == "cancel":
        status, out = call(p, "DELETE", "/fapi/v1/order", symbol=args.symbol, orderId=args.order_id)
    elif args.cmd == "orders" and args.all:
        status, out = call(p, "GET", "/fapi/v1/allOrders", symbol=args.symbol, limit=args.limit)
    elif args.cmd == "orders":
        status, out = call(p, "GET", "/fapi/v1/openOrders", symbol=args.symbol)
    elif args.cmd == "fills":
        status, out = call(p, "GET", "/fapi/v1/userTrades", symbol=args.symbol, limit=args.limit)
    elif args.cmd == "positions":
        status, out = call(p, "GET", "/fapi/v2/positionRisk")
    elif args.cmd == "account":
        status, out = call(p, "GET", "/fapi/v2/account")
    elif args.cmd == "leverage":
        status, out = call(p, "POST", "/fapi/v1/leverage", symbol=args.symbol, leverage=args.leverage)
    else:
        status, out = call(p, "POST", "/fapi/v1/marginType", symbol=args.symbol,
                           marginType="ISOLATED" if args.type == "isolated" else "CROSSED")
    print(json.dumps(out, indent=2))
    return 0 if status == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
