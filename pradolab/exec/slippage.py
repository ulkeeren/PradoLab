"""Realized market-order slippage against the backtest engine's model, by order size.

The engine (pradolab/backtest/engine.py) fills at the reference price +/- a flat `slippage_bps`: its cost is linear in
size. Here each recorded market order is compared three ways, all in bps against the mid of the book seen at send
(> 0 = paid):
- engine_bps: the engine's flat model;
- walk_bps:   walking that 20-level snapshot (what an instant fill would have cost);
- real_bps:   the fills that came back (the book moved meanwhile: latency), also against the touch (touch_bps).
Sizes are bucketed by notional (USDT) and by % of the quantity at the best level on the side the order takes.
Failed sends are counted apart: `rejected` (refused by the exchange) and `unknown` (no usable answer: may have run).
"""
import bisect
import json
import math
import statistics
from collections import defaultdict


def mid(book: dict) -> float:
    return (book["bids"][0][0] + book["asks"][0][0]) / 2


def walk_vwap(book: dict, side: str, qty: float) -> float | None:
    """VWAP of taking `qty` from the snapshot; None when the visible levels hold less."""
    got = quote = 0.0
    for price, size in book["asks" if side == "BUY" else "bids"]:
        take = min(size, qty - got)
        got, quote = got + take, quote + take * price
        if got >= qty - 1e-12:
            return quote / got
    return None


def adverse_bps(side: str, price: float, ref: float) -> float:
    return (price / ref - 1) * 1e4 * (1 if side == "BUY" else -1)


def analyse(order: dict, fills: list, slippage_bps: float) -> dict:
    """One "order" row (with its book) and its fills -> sizes, the three slippage figures and latencies."""
    book, side, qty = order["book"], order["side"], order["qty"]
    m, (touch, top_qty) = mid(book), book["asks" if side == "BUY" else "bids"][0]
    filled = sum(f["qty"] for f in fills)
    vwap = sum(f["price"] * f["qty"] for f in fills) / filled if filled else math.nan
    walk = walk_vwap(book, side, qty)
    first = min((f["time"] for f in fills), default=None)
    return {"symbol": order["symbol"], "side": side, "qty": qty, "notional": qty * m, "depth_pct": 100 * qty / top_qty,
            "engine_bps": slippage_bps, "walk_bps": None if walk is None else adverse_bps(side, walk, m),
            "real_bps": adverse_bps(side, vwap, m), "touch_bps": adverse_bps(side, vwap, touch),
            "ack_ms": order["ack"] - order["sent"],
            "fill_ms": None if first is None else first - order["offset"] - order["sent"],
            "book_age_ms": order["sent"] - book["recv"], "filled": filled,
            "rejected": bool(order.get("error")) and not order.get("unknown"), "unknown": bool(order.get("unknown"))}


def load(path, slippage_bps: float) -> list[dict]:
    """Analysed market orders of one recorder file (orders sent without a book are skipped)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        rows = []
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:  # a torn last line
                continue
    fills = defaultdict(list)
    for r in rows:
        if r["kind"] == "fill":
            fills[r["orderId"]].append(r)
    return [analyse(o, fills[o["orderId"]] if "orderId" in o else [], slippage_bps) for o in rows
            if o["kind"] == "order" and o.get("book") and o["type"] == "MARKET"]


def _num(x: float) -> str:
    return f"{x / 1000:g}k" if x >= 1000 else f"{x:g}"


def _mean(rows: list, key: str) -> float:
    vals = [r[key] for r in rows if r[key] is not None and not math.isnan(r[key])]
    return statistics.fmean(vals) if vals else math.nan


def _median(rows: list, key: str) -> float:
    vals = [r[key] for r in rows if r[key] is not None]
    return statistics.median(vals) if vals else math.nan


def summarize(rows: list[dict], key: str, edges: list[float]) -> list[dict]:
    """Per bucket of `key` (cut at `edges`): filled orders, rejections, mean sizes and bps, median latencies."""
    unit = "%" if key == "depth_pct" else ""
    labels = ([f"<{_num(edges[0])}{unit}"] + [f"{_num(a)}-{_num(b)}{unit}" for a, b in zip(edges, edges[1:])]
              + [f">={_num(edges[-1])}{unit}"])
    groups = [[] for _ in labels]
    for r in rows:
        groups[bisect.bisect_right(edges, r[key])].append(r)
    out = []
    for label, g in zip(labels, groups):
        done = [r for r in g if r["filled"] > 0]
        out.append({"bucket": label, "n": len(done), "rejected": sum(r["rejected"] for r in g),
                    "unknown": sum(r["unknown"] for r in g),
                    **{k: _mean(done, k) for k in ("notional", "depth_pct", "engine_bps", "walk_bps", "real_bps",
                                                    "touch_bps")},
                    **{k: _median(done, k) for k in ("ack_ms", "fill_ms", "book_age_ms")}})
    return out


COLUMNS = (("bucket", "{}"), ("n", "{}"), ("rejected", "{}"), ("unknown", "{}"), ("notional", "{:,.0f}"), ("depth_pct", "{:,.1f}"),
           ("engine_bps", "{:.2f}"), ("walk_bps", "{:.2f}"), ("real_bps", "{:.2f}"), ("touch_bps", "{:.2f}"),
           ("ack_ms", "{:.0f}"), ("fill_ms", "{:.0f}"), ("book_age_ms", "{:.0f}"))


def table(summary: list[dict]) -> str:
    """Markdown table; empty buckets show '-'."""
    cell = lambda v, f: "-" if isinstance(v, float) and math.isnan(v) else f.format(v)
    lines = ["| " + " | ".join(k for k, _ in COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(cell(row[k], f) for k, f in COLUMNS) + " |" for row in summary]
    return "\n".join(lines)
