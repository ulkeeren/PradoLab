"""Daily cross-sectional panel from the 1-minute mark price and funding history (TG-25), 2020 onwards.

Why mark price: it is stored for every Binance USD-M symbol since 2020, delisted ones included (about 1 MB a
symbol-month), so years of daily prices need no aggTrades read. The mark tracks the index price, within a few basis
points of the last trade on liquid perps: fine for daily returns, not for intraday execution.

Row t is the UTC midnight `day[t]`:
- `close[t, j]`: the mark at day[t] (the close of the last minute candle before it): what a signal computed at
  midnight sees.
- `fill[t, j]`: the mark at day[t] + `lag_min`: the price a decision taken at midnight is traded at. Holding returns
  run fill to fill, so no decision is ever filled at a price it already saw.
- Both carry the last candle's close for up to `MAX_AGE_MS` (7 days), then NaN. A symbol delisted between two fills
  has its last mark (the settlement) as the next fill, so the move into the delisting is counted.
- `fresh[t, j]`: close and fill both come from a candle at most 10 minutes old (the mark has a candle every minute
  while the symbol trades): it is trading. A position can only be held on fresh rows (a delisted symbol drops out
  and is closed at its last price).
- `funding[t, j]`: the sum of the rates settled in (fill time t, fill time t + 1]: what $1 long held from one fill to
  the next pays (a short receives it). Three settlements a day on most symbols.
- `universe[t, j]`: on fresh rows, the month's point-in-time universe: the `top` USDT perps by their mean monthly
  aggTrades archive size (Binance Vision inventory, delisted symbols included) over the `trailing` months before,
  each of those months non-zero (so listed for at least two full months), symbols of excluded sectors dropped
  first. Only past months are used, so the universe never knows which coins survived.
  shortcut: archive bytes count trades, not dollars (cheap coins with many small trades rank high); switch to
  daily dollar volume once kline or aggTrade volume is stored for every symbol.

Vision's own mark files miss a few days for every symbol at once (2021-07, 2022-10, 2023-02, 2026-06...). `hole[t]`
flags such a day: under half the symbols fresh the day before are fresh. Prices are carried through it, and
`lab.evaluate` neither trades nor drops symbols on it, so the move across the hole lands on the day after. A hole
in one symbol only makes it leave the universe for those days.
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pyarrow.parquet as pq

from ..record.futures import MINUTE_MS, load_funding, mark_path
from . import sectors as sec

DAY_MS = 86_400_000
FRESH_MS = 10 * 60_000
MAX_AGE_MS = 7 * DAY_MS
EXCHANGE = "binance_futures"
QUOTE = "USDT"


@dataclass
class DailyPanel:
    day: np.ndarray  # [T] int64 ms, UTC midnight
    symbols: list
    sector: list  # [N] sector of each symbol (sectors.OTHER when unmapped)
    close: np.ndarray  # [T x N]
    fill: np.ndarray  # [T x N]
    fresh: np.ndarray  # [T x N] bool
    funding: np.ndarray  # [T x N] rate sum over the holding day; 0 when none
    universe: np.ndarray  # [T x N] bool
    hole: np.ndarray  # [T] bool: a gap in the stored marks of most symbols (no trading that day)
    meta: dict = field(default_factory=dict)

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez_compressed(path, day=self.day, symbols=np.array(self.symbols), sector=np.array(self.sector),
                            close=self.close, fill=self.fill, fresh=self.fresh, funding=self.funding,
                            universe=self.universe, hole=self.hole, meta=json.dumps(self.meta))
        return path if path.endswith(".npz") else path + ".npz"

    @classmethod
    def load(cls, path: str) -> "DailyPanel":
        z = np.load(path)
        return cls(z["day"], z["symbols"].tolist(), z["sector"].tolist(), z["close"], z["fill"], z["fresh"],
                   z["funding"], z["universe"], z["hole"], json.loads(str(z["meta"])))

    def columns(self, keep) -> "DailyPanel":
        """The panel on the columns `keep` (indices or a bool mask)."""
        k = np.flatnonzero(keep) if np.asarray(keep).dtype == bool else np.asarray(keep)
        return DailyPanel(self.day, [self.symbols[j] for j in k], [self.sector[j] for j in k], self.close[:, k],
                          self.fill[:, k], self.fresh[:, k], self.funding[:, k], self.universe[:, k], self.hole,
                          self.meta)


def _months(first: str, last: str) -> list[str]:
    y, m = map(int, first.split("-"))
    out = []
    while f"{y:04d}-{m:02d}" <= last:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def monthly_universe(inventory: dict, sector: dict, top: int, trailing: int = 3, excluded=()) -> dict[str, list]:
    """{"YYYY-MM": symbols} for every month after the first `trailing` ones up to the month after the last listed
    one: the `top` symbols by mean archive bytes over the `trailing` months before, each of them non-zero. `sector`
    maps the candidate symbols (the only ones ranked) to their sector; those in `excluded` are skipped."""
    first = min(m for v in inventory.values() for m in v)
    last = max(m for v in inventory.values() for m in v)
    months = _months(first, last)
    months.append(_months(last, "9999-12")[1])  # the current month, ranked on the completed ones
    cand = [s for s in sector if s in inventory and sector[s] not in excluded]
    out = {}
    for i in range(trailing, len(months)):
        prev = months[i - trailing:i]
        score = {s: sum(inventory[s].get(x, 0) for x in prev) / trailing for s in cand
                 if all(inventory[s].get(x, 0) > 0 for x in prev)}
        out[months[i]] = sorted(score, key=lambda s: (-score[s], s))[:top]
    return out


def _at(ts, close, when, max_age):
    """Close of the last minute candle that ends at or before each time in `when`, and its age; NaN beyond `max_age`."""
    i = np.searchsorted(ts, when - MINUTE_MS, "right") - 1
    ok = i >= 0
    age = np.where(ok, when - MINUTE_MS - ts[np.maximum(i, 0)], np.inf)
    return np.where(ok & (age <= max_age), close[np.maximum(i, 0)], np.nan), age


def read_mark(root, symbol: str, exchange: str = EXCHANGE):
    """(ts, close) of a symbol's stored 1-minute mark candles, sorted; None when none are stored."""
    path = mark_path(root, exchange, symbol)
    if not os.path.exists(path):
        return None
    t = pq.read_table(path, columns=["ts", "close"])
    ts, c = t["ts"].to_numpy(), t["close"].to_numpy()
    if len(ts) > 1 and np.any(np.diff(ts) <= 0):
        o = np.argsort(ts, kind="stable")
        ts, c = ts[o], c[o]
    return ts, c


def build(root, start_ms: int, end_ms: int, top: int = 50, trailing: int = 3, lag_min: float = 60,
          smap: dict | None = None, inventory: dict | None = None, exchange: str = EXCHANGE, extra=("BTCUSDT",),
          progress=None) -> DailyPanel:
    """The daily panel over the UTC days [start_ms, end_ms) (see the module doc). `inventory` defaults to the
    backfill's cached Vision inventory (ROOT/meta/backfill-inventory.json, never refreshed here); `extra` symbols are
    read even when never in the universe (BTC as the market)."""
    smap = smap or sec.load()
    if inventory is None:
        with open(os.path.join(root, "meta", "backfill-inventory.json"), encoding="utf-8") as f:
            inventory = json.load(f)
    marks = os.path.dirname(mark_path(root, exchange, "X"))
    have = {f[:-8] for f in os.listdir(marks) if f.endswith(".parquet")} if os.path.isdir(marks) else set()
    cand = {s: sec.sector_of([s], smap)[0] for s in inventory if s.endswith(QUOTE) and s in have}
    months = monthly_universe(inventory, cand, top, trailing, smap["excluded"])
    day = np.arange(start_ms - start_ms % DAY_MS, end_ms, DAY_MS, dtype=np.int64)
    in_range = {m for m in (_month(d) for d in day)}
    symbols = sorted({s for m, ss in months.items() if m in in_range for s in ss} | {s for s in extra if s in have})
    lag = int(lag_min * MINUTE_MS)
    t, n = len(day), len(symbols)
    close, fill, funding = np.full((t, n), np.nan), np.full((t, n), np.nan), np.zeros((t, n))
    fresh = np.zeros((t, n), dtype=bool)
    settle = load_funding(root, exchange, symbols, int(day[0]) + lag if t else None,
                          int(day[-1]) + DAY_MS + lag + 1 if t else None)
    for j, s in enumerate(symbols):
        m = read_mark(root, s, exchange)
        if m is not None and len(m[0]):
            close[:, j], age_c = _at(*m, day, MAX_AGE_MS)
            fill[:, j], age_f = _at(*m, day + lag, MAX_AGE_MS)
            fresh[:, j] = (age_c <= FRESH_MS) & (age_f <= FRESH_MS)
        f = settle.get(s)
        if f is not None and len(f["ts"]):
            cs = np.r_[0.0, np.cumsum(f["rate"])]
            k = np.searchsorted(f["ts"], np.r_[day, day[-1] + DAY_MS] + lag, "right")
            funding[:, j] = cs[k[1:]] - cs[k[:-1]]
        if progress:
            progress(j + 1, n, s)
    col = {s: j for j, s in enumerate(symbols)}
    universe = np.zeros((t, n), dtype=bool)
    for i, d in enumerate(day):
        for s in months.get(_month(d), ()):
            universe[i, col[s]] = True
    universe &= fresh
    hole, ref = np.zeros(t, dtype=bool), 0
    for i, k in enumerate(fresh.sum(axis=1)):
        hole[i] = ref >= 10 and k < ref / 2
        ref = ref if hole[i] else k
    meta = {"map_version": smap["version"], "top": top, "trailing": trailing, "lag_min": lag_min,
            "excluded": smap["excluded"], "exchange": exchange}
    return DailyPanel(day, symbols, sec.sector_of(symbols, smap), close, fill, fresh, funding, universe, hole, meta)


def _month(ms) -> str:
    return np.datetime64(int(ms), "ms").astype("datetime64[M]").astype(str)
