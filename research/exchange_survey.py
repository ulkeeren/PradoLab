"""Survey every ccxt exchange that supports public websocket trades.

For each exchange (no API keys):
  1. load markets, calibrate clock offset (min-RTT fetchTime sample) where supported
  2. exchange-reported 24h volume (spot and linear swap, stable/USD quoted) via fetch_tickers
  3. watch BTC trades on spot and/or linear swap for the same wall-clock window and record
     per-trade feed lag (local receive time + offset - trade timestamp)
Then cross-exchange BTC spot price differences are sampled on a 1s grid.

    python -m research.exchange_survey --seconds 150 --out research/survey.json
"""
import argparse
import asyncio
import json
import statistics
import time

import ccxt.pro as ccxtpro

STABLE = {"USDT", "USDC", "USD", "BUSD", "FDUSD", "TUSD", "DAI", "USDD", "USDE"}
ALIASES = {"bybitid", "bybiteu", "myokx", "okxus", "gateeu"}  # same venue as bybit / okx / gate on other domains
SPOT_CANDIDATES = ["BTC/USDT", "BTC/USDC", "BTC/USD", "BTC/FDUSD"]
SWAP_CANDIDATES = ["BTC/USDT:USDT", "BTC/USDC:USDC", "BTC/USD:USD"]


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(len(s) * q))]


async def calibrate_offset(ex, samples=5):
    """exchange clock - local clock in ms, from the lowest-RTT sample; None if unsupported."""
    if not ex.has.get("fetchTime"):
        return None, None
    best = (float("inf"), None)
    for _ in range(samples):
        t0 = time.time()
        server = await asyncio.wait_for(ex.fetch_time(), 10)
        t1 = time.time()
        if t1 - t0 < best[0]:
            best = (t1 - t0, server - (t0 + t1) / 2 * 1000)
    return best[1], best[0] * 1000


def pick(ex, cands, kind, vols=None):
    """Most liquid candidate market (by 24h quote volume when known, else first listed)."""
    ok = [s for s in cands if ex.markets.get(s) and ex.markets[s].get("active") is not False and ex.markets[s].get(kind)]
    if vols:
        ok.sort(key=lambda s: -vols.get(s, 0))
    return ok[0] if ok else None


async def volumes(ex):
    """Sum exchange-reported 24h quote volume over stable/USD-quoted spot and linear swap markets."""
    out = {"spot_usd": 0.0, "swap_usd": 0.0, "n_spot": 0, "n_swap": 0, "btc_spot_usd": None, "btc_swap_usd": None, "cand": {}}
    tickers, errs = {}, []
    for typ in ("spot", "swap"):
        try:
            tickers.update(await asyncio.wait_for(ex.fetch_tickers(None, {"type": typ}), 60))
        except Exception as e:
            errs.append(f"{typ}: {type(e).__name__}")
    if not tickers:
        out["error"] = "fetch_tickers " + ", ".join(errs)
        return out
    if errs:
        out["partial"] = errs
    for sym, t in tickers.items():
        m = ex.markets.get(sym)
        if not m or m.get("quote") not in STABLE:
            continue
        qv = t.get("quoteVolume")
        if qv is None and t.get("baseVolume") and t.get("last"):
            qv = t["baseVolume"] * t["last"]
        if not qv:
            continue
        if sym in SPOT_CANDIDATES or sym in SWAP_CANDIDATES:
            out["cand"][sym] = qv
        if m.get("spot"):
            out["spot_usd"] += qv
            out["n_spot"] += 1
            if m["base"] == "BTC" and m["quote"] in ("USDT", "USDC", "USD"):
                out["btc_spot_usd"] = max(out["btc_spot_usd"] or 0, qv)
        elif m.get("swap") and m.get("linear"):
            out["swap_usd"] += qv
            out["n_swap"] += 1
            if m["base"] == "BTC":
                out["btc_swap_usd"] = max(out["btc_swap_usd"] or 0, qv)
    return out


async def setup(eid, sem):
    r = {"id": eid, "ok": False}
    try:
        ex = getattr(ccxtpro, eid)({"enableRateLimit": True, "timeout": 20000})
    except Exception as e:
        r["error"] = f"init: {e!r}"[:160]
        return r, None
    r["has_fetchTime"] = bool(ex.has.get("fetchTime"))
    r["ws_url"] = str(ex.urls.get("api", {}).get("ws") if isinstance(ex.urls.get("api"), dict) else "")[:120]
    try:
        async with sem:
            t0 = time.time()
            await asyncio.wait_for(ex.load_markets(), 60)
            r["load_markets_s"] = round(time.time() - t0, 1)
            r["volume"] = await volumes(ex)
            cand = r["volume"].pop("cand")
            r["spot"] = pick(ex, SPOT_CANDIDATES, "spot", cand)
            r["swap"] = pick(ex, SWAP_CANDIDATES, "swap", cand)
            if not (r["spot"] or r["swap"]):
                r["error"] = "no BTC spot/linear-swap market"
                await ex.close()
                return r, None
            r["offset_ms"], r["rtt_ms"] = await calibrate_offset(ex)
    except Exception as e:
        r["error"] = f"setup: {type(e).__name__}: {str(e)[:100]}"
        try:
            await ex.close()
        except Exception:
            pass
        return r, None
    r["ok"] = True
    return r, ex


async def watch(ex, symbol, offset, stop_at, rec):
    """Record (recv_ms, trade_ms, price, amount) for trades newer than subscription start."""
    seen = set()
    start_ms = time.time() * 1000 + (offset or 0)
    first = None
    t0 = time.time()
    while time.time() < stop_at:
        try:
            trades = await asyncio.wait_for(ex.watch_trades(symbol), max(1, stop_at - time.time()) + 5)
        except asyncio.TimeoutError:
            break
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:120]}"
            break
        loc_ms = time.time() * 1000
        now_ms = loc_ms + (offset or 0)
        for t in trades:
            key = t.get("id") or (t["timestamp"], t["price"], t["amount"])
            if key in seen:
                continue
            seen.add(key)
            if t["timestamp"] is None or t["timestamp"] < start_ms:
                continue  # snapshot of history sent on subscribe
            if first is None:
                first = time.time() - t0
            rec["trades"].append((now_ms, t["timestamp"], t["price"], t["amount"], loc_ms))
    rec["first_trade_s"] = None if first is None else round(first, 2)


def lag_stats(trades, calibrated):
    lags = [recv - ts for recv, ts, *_ in trades]
    if not lags:
        return {"n": 0}
    out = {"n": len(lags), "calibrated": calibrated, "jitter_ms": round(pct(lags, 0.99) - pct(lags, 0.5))}
    if calibrated:
        out.update(p50=round(pct(lags, 0.5)), p90=round(pct(lags, 0.9)), p99=round(pct(lags, 0.99)))
    return out


def price_grid(trades, t_start, t_end, max_stale_s=3.0):
    """Last trade price *as seen locally* on a 1s grid (by receive time, calibrated to the exchange clock
    scale is irrelevant here: all feeds use this machine's clock). None if the last trade is staler
    than `max_stale_s`, so illiquid venues do not fake a spread."""
    pts = sorted((loc, p) for _, _, p, _, loc in trades)
    grid, i, last, last_t = [], 0, None, None
    for sec in range(int(t_start), int(t_end)):
        ms = sec * 1000
        while i < len(pts) and pts[i][0] <= ms:
            last_t, last = pts[i]
            i += 1
        grid.append(last if last is not None and ms - last_t <= max_stale_s * 1000 else None)
    return grid


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=150)
    ap.add_argument("--out", default="research/survey.json")
    ap.add_argument("--only", help="comma separated exchange ids")
    ap.add_argument("--concurrency", type=int, default=12, help="parallel load_markets/volume calls")
    args = ap.parse_args()

    ids = [e for e in ccxtpro.exchanges if e not in ALIASES and getattr(ccxtpro, e)().has.get("watchTrades")]
    if args.only:
        ids = [e for e in ids if e in args.only.split(",")]
    print(f"{len(ids)} exchanges with watchTrades", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    setups = await asyncio.gather(*(setup(e, sem) for e in ids))
    live = [(r, ex) for r, ex in setups if ex is not None]
    print(f"setup ok: {len(live)}/{len(ids)}; watching for {args.seconds}s", flush=True)

    t_begin = time.time()
    stop_at = t_begin + args.seconds
    jobs, recs = [], {}
    for r, ex in live:
        for kind in ("spot", "swap"):
            sym = r.get(kind)
            if sym:
                rec = {"trades": [], "symbol": sym}
                recs[(r["id"], kind)] = rec
                jobs.append(watch(ex, sym, r.get("offset_ms"), stop_at, rec))
    await asyncio.gather(*jobs)
    t_end = time.time()

    for _, ex in live:
        try:
            await ex.close()
        except Exception:
            pass

    results = []
    grids = {}
    for r, _ in setups:
        row = {k: v for k, v in r.items()}
        for kind in ("spot", "swap"):
            rec = recs.get((r["id"], kind))
            if rec is None:
                continue
            cal = r.get("offset_ms") is not None
            row[f"{kind}_feed"] = {
                "symbol": rec["symbol"],
                "trades_per_s": round(len(rec["trades"]) / args.seconds, 2),
                "first_trade_s": rec.get("first_trade_s"),
                "error": rec.get("error"),
                **lag_stats(rec["trades"], cal),
            }
            if kind == "spot" and rec["symbol"].startswith("BTC/") and len(rec["trades"]) >= 5:
                grids[(r["id"], rec["symbol"].split("/")[1])] = price_grid(rec["trades"], t_begin + 5, t_end)
        results.append(row)

    # cross-exchange BTC spot gross spreads in bps, only seconds where both have a price
    pairs = []
    names = sorted(grids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a[1] != b[1]:
                continue  # USDT vs USD carries a basis; only compare like with like
            d = [abs(x - y) / ((x + y) / 2) * 1e4 for x, y in zip(grids[a], grids[b]) if x and y]
            if len(d) >= 30:
                pairs.append({"a": a[0], "b": b[0], "quote": a[1], "n": len(d), "median_bps": round(statistics.median(d), 2),
                              "p95_bps": round(pct(d, 0.95), 2), "max_bps": round(max(d), 2)})
    pairs.sort(key=lambda p: -p["p95_bps"])

    out = {"ran_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "seconds": args.seconds, "exchanges": results, "pairs": pairs}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    import gzip
    raw = {f"{k[0]}|{k[1]}": {"symbol": v["symbol"], "trades": v["trades"]} for k, v in recs.items() if v["trades"]}
    with gzip.open(args.out.replace(".json", "_raw.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(raw, f)
    print(f"saved {args.out}: {sum(1 for r in results if r.get('ok'))} ok", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
