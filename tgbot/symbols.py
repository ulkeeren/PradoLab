"""Symbol universe + per-symbol bar thresholds, derived from Binance 24h stats."""
import json
import time
import urllib.request
from dataclasses import dataclass

REST = "https://fapi.binance.com"


@dataclass(frozen=True, slots=True)
class Thresholds:
    tick: float
    volume: float
    dollar: float

    def for_kind(self, kind: str) -> float:
        if kind.endswith(("_run", "_imbalance")):  # run/imbalance bars: initial expected bar length in trades
            return self.tick
        return getattr(self, kind)


def _get(path: str, retries: int = 4):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(REST + path, timeout=15) as r:
                return json.load(r)
        except OSError:  # URLError, resets, timeouts
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)


def clock_offset_ms(samples: int = 7) -> float:
    """Binance server clock minus local clock, to make feed lag meaningful.

    Takes several samples and keeps the one with the smallest round trip, since the
    RTT/2 assumption is least wrong when the RTT is small.
    """
    best_rtt, best_offset = float("inf"), 0.0
    for _ in range(samples):
        t0 = time.time()
        server = _get("/fapi/v1/time")["serverTime"]
        t1 = time.time()
        if t1 - t0 < best_rtt:
            best_rtt, best_offset = t1 - t0, server - (t0 + t1) / 2 * 1000
    return best_offset


def load_universe(
    bars_per_day: int = 50,
    top: int = 0,
    only: list[str] | None = None,
    include_tradfi: bool = False,
) -> dict[str, Thresholds]:
    """Return {SYMBOL: Thresholds} for live USDT perpetuals.

    `include_tradfi` adds Binance's TRADIFI_PERPETUAL contracts (gold, silver, oil,
    equities, ETFs, ...), which `contractType == "PERPETUAL"` alone excludes.

    Thresholds are 24h totals / `bars_per_day`, so every symbol produces roughly
    the same number of bars per day regardless of its liquidity.
    `top` keeps only the N most liquid symbols (0 = all); `only` overrides both.
    """
    info = _get("/fapi/v1/exchangeInfo")
    types = {"PERPETUAL", "TRADIFI_PERPETUAL"} if include_tradfi else {"PERPETUAL"}
    live = {
        s["symbol"]
        for s in info["symbols"]
        if s["contractType"] in types and s["quoteAsset"] == "USDT" and s["status"] == "TRADING"
    }
    rows = [t for t in _get("/fapi/v1/ticker/24hr") if t["symbol"] in live and float(t["volume"]) > 0]
    rows.sort(key=lambda t: float(t["quoteVolume"]), reverse=True)

    if only:
        wanted = {s.upper() for s in only}
        rows = [t for t in rows if t["symbol"] in wanted]
        missing = wanted - {t["symbol"] for t in rows}
        if missing:
            raise ValueError(f"Not a live USDT perpetual (or no volume): {sorted(missing)}")
    elif top:
        rows = rows[:top]

    return {
        t["symbol"]: Thresholds(
            tick=max(float(t["count"]) / bars_per_day, 10.0),
            volume=float(t["volume"]) / bars_per_day,
            dollar=float(t["quoteVolume"]) / bars_per_day,
        )
        for t in rows
    }
