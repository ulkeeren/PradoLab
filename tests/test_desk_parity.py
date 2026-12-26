"""engine/desk (Rust) must trade as pradolab/paper/core.py does (TG-79).

Random accounts, orders, books, trades, marks, funding and liquidations go through `Paper`; what came out is the fixture
that engine/desk/tests/parity.rs replays to 1e-9. This test fails when the Python core no longer gives that fixture. Then:

    python tests/test_desk_parity.py            writes it again (and `cargo test` must still pass)
"""
import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pradolab.paper import core  # noqa: E402
from pradolab.xs.books import Book  # noqa: E402

FIXTURE = ROOT / "engine" / "desk" / "tests" / "golden.json"
SYMS = {"BTCUSDT": (60_000.0, "0.001", "0.10", 50.0), "ETHUSDT": (3_000.0, "0.001", "0.01", 20.0),
        "SPYUSDT": (739.0, "0.01", "0.01000", 5.0), "DOGEUSDT": (0.12, "1", "0.000010", 5.0),
        "PEPEUSDT": (0.0000123, "1000", "0.0000001", 5.0)}
TIERS = [{"cap": 20_000, "mmr": 0.01, "cum": 0, "max_leverage": 25}, {"cap": 60_000, "mmr": 0.025, "cum": 300, "max_leverage": 10},
         {"cap": 1_000_000, "mmr": 0.1, "cum": 4_800, "max_leverage": 4}]
HOUR = 3_600_000
SEEDS = (46, 63, 79, 97, 128, 150, 198, 334)  # lively ones: many fills, 27 liquidations


def _stop(o, price):  # desk's stops; once triggered they are the core's triggered trailing stop
    above = (o["side"] == "BUY") == (o["kind"] == "STOP_MARKET")
    return price >= o["stop"] if above else price <= o["stop"]


def _book(rng, sym, px, t, value):
    tick, width = float(SYMS[sym][2]), px * rng.choice([1e-5, 1e-4, 1e-3])
    levels, digits = rng.randint(3, 6), len(SYMS[sym][2].split(".")[1])
    out = {"time": t, "limit": 20, "bids": [], "asks": []}
    for side, sign in (("bids", -1), ("asks", 1)):
        p = px
        for _ in range(levels):
            p = round(round((p + sign * (tick + rng.random() * width)) / tick) * tick, digits)
            if p > 0:
                out[side].append([p, _size(rng, sym, px, value * rng.uniform(0.05, 0.6))])
    return out


def _size(rng, sym, px, value):
    step = float(SYMS[sym][1])
    return round(max(round(value / px / step), 1) * step, 3)


def _state(p):
    s = p.s
    return {"totals": [s[k] for k in ("balance", "fees", "funding", "realizedPnl", "delay", "spread", "slippage",
                                      "liquidationFees", "liquidations")] + [p.available()],
            "positions": {k: [v["positionAmt"], v["entryPrice"], p.liquidation(k)] for k, v in p._open()},
            "orders": {o["clientOrderId"]: [o["origQty"], o["executedQty"]] for o in s["orders"].values()}}


def scenario(seed, steps):
    rng = random.Random(seed)
    balance, lev = rng.choice([500.0, 5_000.0, 30_000.0]), rng.choice([2, 3, 5, 20])
    rules = {s: {"step": float(st), "min_qty": float(st), "tick": float(t), "min_notional": n} for s, (_, st, t, n) in SYMS.items()}
    p = core.Paper(core.new_state(balance), {s: TIERS for s in SYMS if s != "DOGEUSDT"}, rules=rules)
    px, now, settles, out = {s: v[0] for s, v in SYMS.items()}, 1_700_000_000_000, {}, []
    for s in sorted(SYMS):  # both sides go through the symbols in this order
        p.set_leverage(s, lev)
        settles[s] = (now // HOUR + 1) * HOUR
        p.on_mark(s, px[s], 0.0001, settles[s], now)
    room = balance * min(lev, 5)
    head = {"seed": seed, "balance": balance, "leverage": lev, "marks": {s: [px[s], 0.0001, settles[s], now] for s in SYMS}}
    for i in range(steps):
        now += rng.randint(50, 600_000)
        sym = rng.choice(list(SYMS))
        px[sym] *= math.exp(rng.gauss(0, 0.004 if rng.random() < 0.9 else 0.2))
        price = px[sym] = float(f"{px[sym]:.7g}")
        op = rng.choices(["order", "stop", "trade", "book", "mark", "target"], [35, 8, 22, 8, 25, 2])[0]
        step, fills = {"op": op, "symbol": sym, "now": now}, []
        if op == "order":
            q, mid0 = p.pos(sym)["positionAmt"], price * (1 + rng.gauss(0, 1e-4))
            book = _book(rng, sym, price, now, room)
            side, reduce = rng.choice(core.SIDES), rng.random() < 0.3
            if reduce and q and rng.random() < 0.8:
                side = "SELL" if q > 0 else "BUY"
            qty = abs(q) if reduce and q and rng.random() < 0.5 else _size(rng, sym, price, room * rng.choice([0.01, 0.1, 0.3, 0.6, 2]))
            if rng.random() < 0.02:
                qty += float(SYMS[sym][1]) / 2
            limit = None
            if rng.random() < 0.55:
                tick, digits = float(SYMS[sym][2]), len(SYMS[sym][2].split(".")[1])
                limit = round(round(price * (1 + rng.gauss(0, 0.003)) / tick) * tick, digits) + (tick / 2 if rng.random() < 0.03 else 0)
            step.update(n=i, side=side, qty=qty, price=limit, reduce=reduce, mid=mid0, book=json.loads(json.dumps(book)))
            req = {"symbol": sym, "side": side, "type": "LIMIT" if limit else "MARKET", "quantity": qty, "price": limit,
                   "reduceOnly": reduce, "clientOrderId": str(i), "arrivalMid": mid0, "activationPrice": None}
            try:
                fills = p.place(req, book, now)[1]
            except core.Reject as e:
                step["error"] = e.code
        elif op == "stop":  # as if it had arrived
            side, kind = rng.choice(core.SIDES), rng.choice(["STOP_MARKET", "TAKE_PROFIT_MARKET"])
            away = abs(rng.gauss(0, 0.004)) * (1 if (side == "BUY") == (kind == "STOP_MARKET") else -1)
            step.update(n=i, side=side, kind=kind, qty=_size(rng, sym, price, room * rng.choice([0.05, 0.3])), stop=price * (1 + away),
                        reduce=rng.random() < 0.6)
            p.s["orders"][f"s{i}"] = {"orderId": f"s{i}", "clientOrderId": str(i), "symbol": sym, "side": side, "type": core.TRAILING,
                                      "kind": kind, "stop": step["stop"], "origQty": step["qty"], "price": 0.0, "executedQty": 0.0,
                                      "cumQuote": 0.0, "reduceOnly": step["reduce"], "status": "NEW", "triggered": False}
        elif op == "trade":
            book = _book(rng, sym, price, now, room) if rng.random() < 0.7 else None
            step.update(price=price, qty=_size(rng, sym, price, room * rng.choice([0.01, 0.1, 1])), book=json.loads(json.dumps(book)))
            fills = p.on_trade(sym, price, step["qty"], now, book)
        elif op == "book":
            book = _book(rng, sym, price, now, room)
            step["book"] = json.loads(json.dumps(book))
            fills = p.on_book(sym, book, now)
        elif op == "mark":
            if now >= settles[sym]:
                settles[sym] = (now // HOUR + 1) * HOUR
            rate = round(rng.gauss(0, 3e-4), 8)
            step["mark"] = [price, rate, settles[sym], now]
            paid, fills = p.on_mark(sym, price, rate, settles[sym], now)
            if fills and any(abs(p.liquidation(s) / p.mark(s) - 1) < 1e-8 for s, _ in p._open()):
                break  # a liquidation leaves the others exactly at their prices: rounding decided here, desk closes them all
            step["paid"] = sum(e["funding"] for e in paid)
        else:
            step["weights"] = {s: rng.gauss(0, 0.4) for s in SYMS if rng.random() < 0.6}
            step["legs"] = _legs(p, step["weights"])
        step["fills"] = [[f["qty"], f["price"], f["commission"], f["realizedPnl"], f["maker"], f.get("delay", 0.0), f.get("spread", 0.0),
                          f.get("slippage", 0.0), f.get("liquidationFee", 0.0)] for f in fills]
        step["after"] = _state(p)
        out.append(step)
    return {**head, "steps": out}


def _legs(p, weights):
    """The orders pradolab/xs/books.py would send, in its order."""
    from decimal import Decimal
    legs = []

    class Snap:
        marks = {s: (p.mark(s), 0.0, 0) for s in SYMS}
        rules = {s: (Decimal(st), n) for s, (_, st, _, n) in SYMS.items()}
        depth = staticmethod(lambda s: {"-": 0})
    b = object.__new__(Book)
    b.paper = p
    b._mark = lambda *a: []
    b._order = lambda s, qty, reduce, depth, now: legs.append([s, qty, reduce]) or True
    held = p.symbols
    p.symbols = lambda: {s for s, _ in p._open()}  # books.py has no resting orders
    try:
        small = b._rebalance(Snap, {s: w for s, w in weights.items()}, 0)["small"]
    finally:
        p.symbols = held
    return {"legs": legs, "small": len(small)}


def fixture(seeds=SEEDS, steps=100) -> str:
    trail, core._trail = core._trail, _stop
    try:
        rows = [json.dumps(scenario(s, steps), separators=(",", ":")) for s in seeds]
    finally:
        core._trail = trail
    head = json.dumps({"tiers": TIERS, "symbols": {s: v[1:] for s, v in SYMS.items()}}, separators=(",", ":"))
    return head[:-1] + ',"scenarios":[\n' + ",\n".join(rows) + "\n]}\n"


def test_fixture_is_what_the_core_gives_now():
    _same(json.loads(FIXTURE.read_text(encoding="utf-8")), json.loads(fixture()))


def _same(a, b, at="fixture"):  # another C library may differ in a last digit
    if isinstance(a, (dict, list)):
        assert type(a) is type(b) and len(a) == len(b), at
        for k in a if isinstance(a, dict) else range(len(a)):
            _same(a[k], b[k], f"{at}.{k}")
    else:
        assert a == b or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6), f"{at}: {a} {b}"


if __name__ == "__main__":  # more seeds for a wider search: DESK_SEEDS=300 python tests/test_desk_parity.py other.json
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else FIXTURE
    path.write_text(fixture(range(int(os.environ["DESK_SEEDS"])) if "DESK_SEEDS" in os.environ else SEEDS), encoding="utf-8", newline="\n")
    d = json.loads(path.read_text(encoding="utf-8"))
    steps = [s for sc in d["scenarios"] for s in sc["steps"]]
    print(f"{path}: {path.stat().st_size / 1e3:,.0f} kB, {len(steps)} steps, {sum(len(s['fills']) for s in steps)} fills, "
          f"{sum(sc['steps'][-1]['after']['totals'][8] for sc in d['scenarios'])} liquidations, "
          f"errors {sorted({s['error'] for s in steps if 'error' in s})}")
