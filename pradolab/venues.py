"""What differs between the exchanges whose USDT/USDC perpetuals we backtest and paper trade (TG-63).

    python -m pradolab.record futures --root E:\\tgdata --exchange bybit_futures|okx_futures|hyperliquid_futures \\
        [--symbols BTCUSDT,ETHUSDT] [--start 2021-01-01]

stores a venue's margin tiers (every contract) and funding settlements (the given symbols) next to Binance's, in the
same files. A backtest then takes its trades from one exchange and its rules from another (`--venue`): "what would this
strategy have made there, at the same prices?" Prices differ between venues by a few bps; that basis is not modelled.

Fees are those of an account without a volume tier (checked December 2026): Binance 5 / 2 bps taker / maker; Bybit 5.5 / 2
(help center, "USDT Perpetual and Expiry"; can differ by region); OKX 5 / 2 (okx.com/learn, "Crypto futures fees
compared"); Hyperliquid 4.5 / 1.5 (docs, trading/fees).

Maintenance margin is `mmr` x notional - `cum` everywhere, with the notional at the mark price, but:
- Bybit and OKX add the fee for closing the position to it, so their `mmr` here is the tier's rate + the taker fee.
  Check: OKX's own example (long 0.5 BTC from 60,996 with 5,000 USDT, liquidated at 51,226.5) needs 0.4% + 0.05%.
- OKX sizes its tiers in contracts, not dollars (`qty`, in coins, instead of `cap`), and a tier's rate holds for the
  whole position (no `cum`).
- Hyperliquid's rate is half the initial margin at the tier's highest leverage. It closes a liquidated position with a
  market order in its own book and leaves the rest of the margin with the trader (`Market.liq_to_book`); elsewhere the
  rest of the maintenance margin is lost.
  shortcut: its liquidator vault, which keeps everything once equity is under 2/3 of the maintenance margin, is left
  out, as is closing only 20% of positions over 100k USDC first; add them if a result ever hangs on liquidations.

Funding is position x price x rate, longs pay a positive rate, on all four; the intervals (Hyperliquid: every hour) come
with the settlements. OKX only serves the last three months. Hyperliquid uses its oracle price, we the last close.
"""
import re
import time
from dataclasses import dataclass

from .record import futures

HOUR_MS = 3_600_000
BYBIT, OKX, HYPERLIQUID = "https://api.bybit.com", "https://www.okx.com", "https://api.hyperliquid.xyz/info"


@dataclass(frozen=True)
class Venue:
    label: str
    taker_bps: float
    maker_bps: float


VENUES = {
    "binance_futures": Venue("Binance", 5.0, 2.0),
    "bybit_futures": Venue("Bybit", 5.5, 2.0),
    "okx_futures": Venue("OKX", 5.0, 2.0),
    "hyperliquid_futures": Venue("Hyperliquid", 4.5, 1.5),
}
LIQ_TO_BOOK = {"hyperliquid_futures"}


# --- symbols -------------------------------------------------------------------------------------------------------

UNITS = {"1000000": 1e6, "10000": 1e4, "1000": 1e3, "1M": 1e6, "k": 1e3}
UNIT = re.compile(f"({'|'.join(UNITS)})(?=[A-Z])")


def coin(symbol: str) -> tuple[str, float]:
    """(coin, coins per unit) of a contract: BTC-USDT-SWAP -> BTC, 1; 1000PEPEUSDT and kPEPE -> PEPE, 1000."""
    s = symbol.removesuffix("-USDT-SWAP").removesuffix("USDT")
    if m := UNIT.match(s):
        return s[m.end():], UNITS[m[1]]
    if len(s) > 4 and s.endswith("1000"):  # Bybit's SHIB1000USDT
        return s[:-4], 1e3
    return s, 1.0


def names(listed) -> dict[str, tuple[str, float]]:
    """{symbol as Binance spells it, with any unit: (the venue's own symbol, its units in one of ours)}.
    shortcut: matches by ticker, which two exchanges can use for different coins; see OTHER_COIN."""
    out = {}
    for s in listed:
        name, units = coin(s)
        for prefix, n in {"": 1.0, **UNITS}.items():
            out.setdefault(f"{prefix}{name}USDT", (s, n / units))
    return out | {s: (s, 1.0) for s in listed}


# Tickers that mean something else on Binance than here: a stock and a coin (ON, CAT, BB, QNT), or another share unit
# (JD, OPENAI). Found by comparing live prices on 2026-12-23; every other shared ticker was within 3%, INIT within 17%.
# shortcut: checked once by hand, compare again before trusting a scan over coins listed since.
OTHER_COIN = {"bybit_futures": {"JDUSDT", "CATUSDT", "ONUSDT"},
              "okx_futures": {"JDUSDT", "QNTUSDT", "OPENAIUSDT", "BBUSDT", "ONUSDT"}}


def brackets(root, venue: str) -> dict[str, list[dict]]:
    """The venue's margin tiers by our symbols."""
    tiers = futures.load_brackets(root, venue)
    if not tiers:
        raise ValueError(f"no margin tiers of {venue}: run python -m pradolab.record futures --root {root} "
                         f"--exchange {venue}")
    return {ours: [{**b, "qty": b["qty"] / ratio} if "qty" in b else b for b in tiers[s]]
            for ours, (s, ratio) in names(tiers).items()}


def rules_for_binance(root, venue: str) -> dict[str, list[dict]]:
    """`brackets` of the contracts whose prices Binance's trades can stand in for."""
    return {s: b for s, b in brackets(root, venue).items() if s not in OTHER_COIN.get(venue, ())}


def unlisted(root, exchange: str, venue: str | None, symbols) -> set[str]:
    """The `symbols` of `exchange` that cannot be traded at `venue`."""
    return set(symbols) - rules_for_binance(root, venue).keys() if venue and venue != futures.venue(exchange) else set()


# --- command line --------------------------------------------------------------------------------------------------

def add_args(p):
    p.add_argument("--venue", choices=sorted(VENUES), help="fees, funding and margin rules of this exchange, at the "
                                                           "prices of --exchange (default: the same exchange)")
    p.add_argument("--fee-bps", type=float, help="per fill, on notional (default: the venue's taker fee, "
                   + ", ".join(f"{v.label} {v.taker_bps:g}" for v in VENUES.values()) + ")")


def taker_bps(exchange: str, venue: str | None = None) -> float:
    return VENUES.get(venue or futures.venue(exchange), VENUES["binance_futures"]).taker_bps


# --- margin tiers --------------------------------------------------------------------------------------------------

def _data(answer: dict):
    """The payload of a Bybit or OKX answer."""
    if str(answer.get("retCode", answer.get("code"))) != "0":
        raise RuntimeError(f"refused: {str(answer)[:200]}")
    return answer["result"] if "result" in answer else answer["data"]


def _bybit_tiers(get) -> dict[str, list[dict]]:
    out, cursor, fee = {}, "", VENUES["bybit_futures"].taker_bps / 1e4
    while True:
        page = _data(get(f"{BYBIT}/v5/market/risk-limit?category=linear&cursor={cursor}"))  # comes back url-encoded
        for b in page["list"]:
            if b["symbol"].endswith("USDT"):
                out.setdefault(b["symbol"], []).append(
                    {"cap": float(b["riskLimitValue"]), "mmr": round(float(b["maintenanceMargin"]) + fee, 9),
                     "cum": float(b["mmDeduction"] or 0), "max_leverage": float(b["maxLeverage"])})
        cursor = page.get("nextPageCursor")
        if not cursor:
            return {s: sorted(tiers, key=lambda b: b["cap"]) for s, tiers in out.items()}
        time.sleep(0.1)


def okx_contracts(get=futures.request_json) -> dict[str, float]:
    """{instId: coins per contract} of the live USDT swaps."""
    return {x["instId"]: float(x["ctVal"]) * float(x["ctMult"] or 1)
            for x in _data(get(f"{OKX}/api/v5/public/instruments?instType=SWAP"))
            if x["instId"].endswith("-USDT-SWAP") and x["ctType"] == "linear" and x["state"] == "live"}


def _okx_tiers(get) -> dict[str, list[dict]]:
    size, fee, out = okx_contracts(get), VENUES["okx_futures"].taker_bps / 1e4, {}
    families = sorted(s.removesuffix("-SWAP") for s in size)
    for i in range(0, len(families), 3):
        for b in _data(get(f"{OKX}/api/v5/public/position-tiers?instType=SWAP&tdMode=cross&instFamily="
                           + ",".join(families[i:i + 3]))):
            s = b["instFamily"] + "-SWAP"
            out.setdefault(s, []).append({"qty": round(float(b["maxSz"]) * size[s], 9), "mmr": round(float(b["mmr"]) + fee, 9), "cum": 0.0,
                                          "max_leverage": float(b["maxLever"])})
        time.sleep(0.25)  # 10 requests per 2 s
    return {s: sorted(tiers, key=lambda b: b["qty"]) for s, tiers in out.items()}


def _hyperliquid_tiers(get) -> dict[str, list[dict]]:
    meta = get(HYPERLIQUID, b'{"type":"meta"}')
    tables = {i: [(float(x["lowerBound"]), x["maxLeverage"]) for x in t["marginTiers"]] for i, t in meta["marginTables"]}
    out = {}
    for u in meta["universe"]:
        if u.get("isDelisted"):
            continue
        tiers = tables.get(u["marginTableId"]) or [(0.0, u["maxLeverage"])]  # ids under 50: one tier at that leverage
        rows, cum, before = [], 0.0, 0.0
        for k, (low, lev) in enumerate(tiers):
            mmr = 1 / lev / 2
            cum += low * (mmr - before)
            before = mmr
            rows.append({"cap": tiers[k + 1][0] if k + 1 < len(tiers) else 1e15, "mmr": mmr, "cum": cum,
                         "max_leverage": lev})
        out[u["name"]] = rows
    return out


# --- order rules ---------------------------------------------------------------------------------------------------

def _rule(step, min_qty, tick, min_notional=0.0, **more) -> dict:
    return {"step": float(step), "min_qty": float(min_qty), "tick": float(tick), "min_notional": float(min_notional), **more}


def _binance_rules(get) -> dict[str, dict]:
    out = {}
    for s in get(f"{futures.REST}/fapi/v1/exchangeInfo")["symbols"]:
        f = {x["filterType"]: x for x in s["filters"]}
        if s["status"] == "TRADING":
            out[s["symbol"]] = _rule(f["LOT_SIZE"]["stepSize"], f["LOT_SIZE"]["minQty"], f["PRICE_FILTER"]["tickSize"],
                                     f.get("MIN_NOTIONAL", {}).get("notional", 0))
    return out


def _bybit_rules(get) -> dict[str, dict]:
    out, cursor = {}, ""
    while True:
        page = _data(get(f"{BYBIT}/v5/market/instruments-info?category=linear&status=Trading&limit=1000&cursor={cursor}"))
        for s in page["list"]:
            if s["symbol"].endswith("USDT"):
                lot = s["lotSizeFilter"]
                out[s["symbol"]] = _rule(lot["qtyStep"], lot["minOrderQty"], s["priceFilter"]["tickSize"],
                                         lot.get("minNotionalValue") or 0)
        cursor = page.get("nextPageCursor")
        if not cursor:
            return out


def _okx_rules(get) -> dict[str, dict]:
    size = okx_contracts(get)  # lots and minimums are in contracts
    return {x["instId"]: _rule(float(x["lotSz"]) * size[x["instId"]], float(x["minSz"]) * size[x["instId"]], x["tickSz"])
            for x in _data(get(f"{OKX}/api/v5/public/instruments?instType=SWAP")) if x["instId"] in size}


def _hyperliquid_rules(get) -> dict[str, dict]:
    """Prices: at most 5 significant digits and 6 - szDecimals decimals. Every order is worth 10 USDC or more."""
    return {u["name"]: _rule(10.0 ** -u["szDecimals"], 10.0 ** -u["szDecimals"], 10.0 ** (u["szDecimals"] - 6), 10, digits=5)
            for u in get(HYPERLIQUID, b'{"type":"meta"}')["universe"] if not u.get("isDelisted")}


ORDER_RULES = {"binance_futures": _binance_rules, "bybit_futures": _bybit_rules, "okx_futures": _okx_rules,
               "hyperliquid_futures": _hyperliquid_rules}


def order_rules(venue: str, get=futures.request_json) -> dict[str, dict]:
    """{our symbol: {"step", "min_qty", "tick", "min_notional"}} of the contracts that trade now, in our units."""
    own = ORDER_RULES[venue](get)
    if venue == "binance_futures":
        return own  # its spelling is ours
    clean = lambda x: float(f"{x:.12g}")  # noqa: E731  0.0001, not 0.00010000000000000002
    return {ours: {**own[s], "step": clean(own[s]["step"] / k), "min_qty": clean(own[s]["min_qty"] / k),
                   "tick": clean(own[s]["tick"] * k)} for ours, (s, k) in names(own).items()}


# --- funding -------------------------------------------------------------------------------------------------------

def _bybit_funding(s: str, start: int, end: int, get) -> list[tuple]:
    out = []
    while end > start:  # newest first, 200 a page
        page = _data(get(f"{BYBIT}/v5/market/funding/history?category=linear&symbol={s}&startTime={start}"
                         f"&endTime={end - 1}&limit=200"))["list"]
        out += [(s, int(r["fundingRateTimestamp"]), float(r["fundingRate"])) for r in page]
        if len(page) < 200:
            break
        end = out[-1][1]
        time.sleep(0.1)
    return out


def _okx_funding(s: str, start: int, end: int, get) -> list[tuple]:
    out = []
    while end > start:
        page = _data(get(f"{OKX}/api/v5/public/funding-rate-history?instId={s}&after={end}&limit=400"))
        out += [(s, int(r["fundingTime"]), float(r["realizedRate"] or r["fundingRate"])) for r in page
                if int(r["fundingTime"]) >= start]
        if not page:
            break
        end = int(page[-1]["fundingTime"])
        time.sleep(0.25)
    return out


def _hyperliquid_funding(s: str, start: int, end: int, get) -> list[tuple]:
    out = []
    while start < end:  # oldest first, 500 a page
        page = get(HYPERLIQUID, f'{{"type":"fundingHistory","coin":"{s}","startTime":{start},"endTime":{end - 1}}}'
                   .encode())
        out += [(s, int(r["time"]), float(r["fundingRate"])) for r in page]
        if len(page) < 500:
            break
        start = out[-1][1] + 1
        time.sleep(2.4)  # a full page weighs 45 of the 1200 a minute allows
    return out


def _binance_funding(s: str, start: int, end: int, get) -> list[tuple]:
    page = get(f"{futures.REST}/fapi/v1/fundingRate?symbol={s}&startTime={start}&endTime={end - 1}&limit=1000")
    return [(s, int(r["fundingTime"]), float(r["fundingRate"])) for r in page]


def missed_funding(root, venue: str, symbol: str, start: int, end: int, get=futures.request_json) -> list[tuple]:
    """[(settlement time, rate)] of our `symbol` in [start, end), oldest first, for a paper account that was switched off.
    shortcut: on Binance the first 1000 settlements (41 days at one an hour)."""
    if venue == "binance_futures":
        rows = _binance_funding(symbol, start, end, get)
    else:
        rows = SOURCES[venue][1](names(futures.load_brackets(root, venue))[symbol][0], start, end, get)
    return sorted((t // 60_000 * 60_000, rate) for _, t, rate in rows)


SOURCES = {"bybit_futures": (_bybit_tiers, _bybit_funding), "okx_futures": (_okx_tiers, _okx_funding),
           "hyperliquid_futures": (_hyperliquid_tiers, _hyperliquid_funding)}


def update(root, venue: str, symbols, start_ms: int, end_ms: int, get=futures.request_json, log=print) -> dict:
    """Store the venue's margin tiers and the settlements of `symbols` (ours or its own names; None: every contract) in
    [start_ms - 8 h, end_ms). A symbol already stored from the start on is only continued."""
    fetch_tiers, fetch_funding = SOURCES[venue]
    tiers = fetch_tiers(get)
    snapshot = futures.store_brackets(root, venue, [{"symbol": s, "brackets": b} for s, b in tiers.items()])
    known = names(tiers)
    missing = [s for s in symbols or () if s not in known]
    if missing:
        log(f"not on {VENUES[venue].label}: {', '.join(missing)}")
    start_ms -= 8 * HOUR_MS
    rows = 0
    for s in sorted(tiers) if symbols is None else dict.fromkeys(known[s][0] for s in symbols if s in known):
        have = futures.load_funding(root, venue, [s]).get(s)
        begin = int(have["ts"][-1]) + 1 if have is not None and have["ts"][0] <= start_ms + 16 * HOUR_MS else start_ms
        got = fetch_funding(s, begin, end_ms, get)
        if got:
            futures.store_funding(root, venue, [(*r, float("nan")) for r in got])
        rows += len(got)
        log(f"{s}: {len(got):,} settlements")
    return {"settlements": rows, "brackets": snapshot, "contracts": len(tiers), "missing": missing}
