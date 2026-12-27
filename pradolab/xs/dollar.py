"""Dollar bars (López de Prado, AFML ch. 2) of every instrument whose trades are stored, for the models of TG-85.

    python -m pradolab.xs.dollar build  --root E:\\tgdata [--workers 2]     resumes: a month that is there is left alone
    python -m pradolab.xs.dollar status --root E:\\tgdata

`build` reads each hour of trades once and writes ROOT/bars/dollar/<exchange>/<month>.parquet, one row group per symbol.
- A bar closes with the trade that brings its dollar volume to a 1/PER_DAY of the symbol's usual day: the mean of the DAYS
  days before, known when the day starts. A trade is not split between two bars, as `bars.DollarBarBuilder` does: the second
  half would be a bar without a move. What a day leaves unfinished goes on the next day, at that day's size.
- PER_DAY = 200 is a fine grid to merge from: `merge(bars, 8)` gives about 25 bars a day.
- Usual days: the exchange's own daily candles (xs/ohlcv.py), one request for a symbol the lab has none of. No bars before
  MIN_DAYS of them.
- The last bar of a month is cut short, so that months can be built side by side.
- `load` goes on with the recorder's trades where Binance's published history ends.
It runs at idle priority, and waits while the recorder struggles or memory is short.
"""
import argparse
import glob
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..backtest.data import DAY_MS, HOUR_MS, LoadStats, hour_trades
from ..control import background
from ..record.backfill import PauseRule, recorder_signal
from ..record.store import atomic_write
from ..record.vision import load_manifest
from . import ohlcv

log = logging.getLogger("pradolab.dollar")

HISTORY, LIVE = "binance_futures_hist", "binance_futures"
PER_DAY, DAYS, MIN_DAYS = 200, 30, 5
TWINS = ("BTCBUSD", "BTCUSDC", "ETHBUSD", "ETHUSDC")  # BTC and ETH once more
COLUMNS = ("agg_id", "ts", "price", "qty", "is_sell")  # agg_id orders the trades of one millisecond
SCHEMA = pa.schema([("symbol", pa.string()), ("t_open", pa.int64()), ("t_close", pa.int64()), ("open", pa.float64()),
                    ("high", pa.float64()), ("low", pa.float64()), ("close", pa.float64()), ("usd", pa.float64()),
                    ("buy", pa.float64()), ("n", pa.int64())])
FIELDS = SCHEMA.names[1:]
FIRST, HIGH, LOW, LAST, SUM = ("t_open", "open"), ("high",), ("low",), ("t_close", "close"), ("usd", "buy", "n")
SCARCE = 1.5  # GB of commit left: wait


def _day(text) -> int:
    return int(np.datetime64(text, "ms").astype(np.int64))


def join(x: dict, cuts: np.ndarray) -> dict:
    """Rows `cuts[i]` to `cuts[i + 1]` of bars or trades as one bar."""
    last = np.r_[cuts[1:], len(x["close"])] - 1
    return {**{c: x[c][cuts] for c in FIRST}, **{c: x[c][last] for c in LAST}, **{c: np.maximum.reduceat(x[c], cuts) for c in HIGH},
            **{c: np.minimum.reduceat(x[c], cuts) for c in LOW}, **{c: np.add.reduceat(x[c], cuts) for c in SUM}}


def merge(bars: dict, k: int) -> dict:
    """Every `k` bars as one; what is left over at the end is not a full bar."""
    n = len(bars["close"]) // k * k
    return join({c: v[:n] for c, v in bars.items()}, np.arange(0, n, k)) if n else {c: v[:0] for c, v in bars.items()}


class Builder:
    """One symbol's bars out of its trades, hour by hour."""

    def __init__(self):
        self.done, self.parts = 0.0, []  # share of the open bar, [(bar number, pieces)]

    def feed(self, c: dict, size: float):
        usd = c["price"] * c["qty"]
        filled = self.done + np.cumsum(usd) / size
        bar = np.floor(np.r_[self.done, filled[:-1]]).astype(np.int64)  # a trade belongs to the bar that is open before it
        cuts = np.flatnonzero(np.r_[True, bar[1:] != bar[:-1]])
        trades = {"t_open": c["ts"], "t_close": c["ts"], **dict.fromkeys(("open", "high", "low", "close"), c["price"]),
                  "usd": usd, "buy": np.where(c["is_sell"], 0.0, usd), "n": np.ones(len(usd), np.int64)}
        self.parts.append((bar[cuts], join(trades, cuts)))
        self.done = filled[-1]

    def bars(self) -> dict:
        number = np.concatenate([b for b, _ in self.parts])
        x = {c: np.concatenate([p[c] for _, p in self.parts]) for c in FIELDS}
        return join(x, np.flatnonzero(np.r_[True, number[1:] != number[:-1]]))


def usual(volume: np.ndarray) -> np.ndarray:
    """[days] the mean of the DAYS days before each day; NaN with fewer than MIN_DAYS of them."""
    v = np.nan_to_num(volume)
    total, n = (np.r_[0, np.cumsum(x)] for x in (v, v > 0))
    i = np.arange(len(v))
    a = np.maximum(i - DAYS, 0)
    n = n[i] - n[a]
    return np.where(n >= MIN_DAYS, (total[i] - total[a]) / np.maximum(n, 1), np.nan)


def sizes(root, exchange: str, start: int, end: int, fetch=ohlcv.fetch) -> dict[str, np.ndarray]:
    """{SYMBOL: [days from `start`] dollars per bar}; NaN where it is not known yet."""
    first = start - DAYS * DAY_MS
    daily, days = {}, (end - first) // DAY_MS
    stored = {s for t in range(start, end, 7 * DAY_MS) for s in
              pq.read_table(segment(root, exchange, t), columns=["symbol"], read_dictionary=["symbol"])["symbol"].unique().to_pylist()}
    if exchange == HISTORY:  # the lab's own daily candles; row t ended at midnight t
        path = max(glob.glob(os.path.join(root, "xs", "ohlcv-*.npz")), key=os.path.getmtime)
        with np.load(path) as z:
            volume, at = z["volume"], (_day(os.path.basename(path)[6:16]) - DAY_MS - first) // DAY_MS + np.arange(len(z["volume"]))
            ok = (at >= 0) & (at < days)
            for j, s in enumerate(z["symbols"].tolist()):
                daily[s] = np.zeros(days)
                daily[s][at[ok]] = np.nan_to_num(volume[ok, j])
    for s in sorted(stored - set(daily) - set(TWINS)):
        daily[s] = fetch(s, first + np.arange(1, days + 1) * DAY_MS)[:, list(ohlcv.FIELDS).index("volume")]
    return {s: usual(daily[s])[DAYS:] / PER_DAY for s in daily.keys() & stored}


def segment(root, exchange: str, ts: int) -> str:
    """The last stored hour of that day, or of the first stored day after it."""
    d = str(np.datetime64(ts, "ms").astype("datetime64[D]"))
    found = glob.glob(os.path.join(root, "trades", f"exchange={exchange}", f"date={d}", "hour=*", "part-0.parquet"))
    return max(found) if found else segment(root, exchange, ts + DAY_MS)


def span(root, exchange: str) -> tuple[int, int]:
    """The stored days; the last one of the recorder is not over yet."""
    days = sorted(d[5:] for d in os.listdir(os.path.join(root, "trades", f"exchange={exchange}")) if d.startswith("date="))
    return _day(days[0]), _day(days[-1]) + (DAY_MS if exchange == HISTORY else 0)


class Pace:
    """Waits while the recorder struggles or commit is short; looks every 5 s."""

    def __init__(self, root):
        self.root, self.rule, self.next = root, PauseRule(), 0.0

    def __call__(self):
        from .trainer import free
        while time.time() >= self.next:
            self.next = time.time() + 5
            if text := self.rule.update(recorder_signal(self.root), time.time()):
                log.info(text)
            if not self.rule.paused and (os.name != "nt" or free()[1] >= SCARCE):
                return
            time.sleep(5)


def out_path(root, exchange: str, month: str) -> str:
    return os.path.join(root, "bars", "dollar", exchange, f"{month}.parquet")


def build_month(root, exchange: str, month: str, start: int, size: dict[str, np.ndarray], end: int, only=None) -> tuple[str, int, float]:
    background(), pa.set_cpu_count(1)
    t, pace, builders = time.time(), Pace(root), {}
    a = max(_day(month + "-01"), start)
    b = min(_day(np.datetime64(month, "M") + np.timedelta64(1, "M")), end)
    for h in range(a, b, HOUR_MS):
        pace()
        for s, c in (hour_trades(root, exchange, h, only, None, None, LoadStats(), COLUMNS) or {}).items():
            if s in size and np.isfinite(x := size[s][(h - start) // DAY_MS]):
                builders.setdefault(s, Builder()).feed(c, x)
    path, n = out_path(root, exchange, month + ("+" if only else "")), 0
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def write(f):
        nonlocal n
        with pq.ParquetWriter(f, SCHEMA, compression="zstd") as w:
            for s in sorted(builders):
                x = builders[s].bars()
                n += len(x["close"])
                w.write_table(pa.table({"symbol": [s] * len(x["close"]), **x}, schema=SCHEMA))
    atomic_write(path, write)
    return month, n, time.time() - t


def added(root, month: str, start: int, size: dict[str, np.ndarray]) -> set[str]:
    """The instruments whose trades of that month came to the store after its bars were built. Their bars go to a file beside it, once."""
    if os.path.exists(out_path(root, HISTORY, month + "+")):
        return set()
    a, b = ((_day(np.datetime64(month, "M") + np.timedelta64(k, "M")) - start) // DAY_MS for k in (0, 1))
    here = {s for s, days in load_manifest(root).items() if any(d.startswith(month) for d in days)}
    return {s for s in here & size.keys() if np.isfinite(size[s][max(a, 0):b]).any()} - names(root, HISTORY, month)


def build(root, workers: int = 2, fetch=ohlcv.fetch):
    for exchange in (HISTORY, LIVE):
        if not os.path.isdir(os.path.join(root, "trades", f"exchange={exchange}")):
            continue
        start, end = span(root, exchange)
        months = np.unique(np.arange(start, end, DAY_MS).astype("datetime64[ms]").astype("datetime64[M]"))
        todo = [m for m in map(str, months[::-1]) if not os.path.exists(out_path(root, exchange, m))
                or exchange == LIVE and m == str(months[-1])]  # the recorder's month goes on
        log.info("%s: %d months to build, first the usual days", exchange, len(todo))
        size = sizes(root, exchange, start, end, fetch)
        log.info("%s: %d instruments", exchange, len(size))
        jobs = [(m, None) for m in todo] + [(m, new) for m in map(str, months) if m not in todo and exchange == HISTORY
                                            and (new := added(root, m, start, size))]
        with ProcessPoolExecutor(workers) as pool:
            for job in as_completed([pool.submit(build_month, root, exchange, m, start, size, end, new) for m, new in jobs]):
                log.info("%s %s: %d bars in %.0f s", exchange, *job.result())


def names(root, exchange: str, month: str = "*") -> set[str]:
    """The symbols that have bars: each row group is one."""
    files = [pq.ParquetFile(f).metadata for f in glob.glob(out_path(root, exchange, month))]
    return {m.row_group(i).column(0).statistics.min for m in files for i in range(m.num_row_groups) if m.row_group(i).num_rows}


def load(root, symbols=None, start: int | None = None, k: int = 1) -> dict[str, dict]:
    """{SYMBOL: bars}, `k` merged into one: Binance's history, then what the recorder saw after its end."""
    parts, want = {}, None if symbols is None else [("symbol", "in", list(symbols))]
    for exchange in (HISTORY, LIVE):
        ended = {s: x[-1]["t_close"][-1] for s, x in parts.items()}
        for path in sorted(glob.glob(out_path(root, exchange, "*"))):
            t = pq.read_table(path, filters=want, read_dictionary=["symbol"])
            if not len(t):
                continue
            s = t["symbol"].combine_chunks()
            code, names, x = s.indices.to_numpy(), s.dictionary.to_pylist(), {c: t[c].to_numpy() for c in FIELDS}
            cuts = np.flatnonzero(np.r_[True, code[1:] != code[:-1], True])
            for a, b in zip(cuts[:-1], cuts[1:]):
                ok = x["t_open"][a:b] > max(ended.get(names[code[a]], 0), start or 0)
                if ok.any():
                    parts.setdefault(names[code[a]], []).append({c: v[a:b][ok] for c, v in x.items()})
    return {s: merge({c: np.concatenate([y[c] for y in x]) for c in FIELDS}, k) for s, x in parts.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("build", "status"))
    p.add_argument("--root", required=True)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    if a.command == "build":
        if os.name == "nt":
            from .trainer import leash
            leash()
        return build(a.root, a.workers)
    for exchange in (HISTORY, LIVE):
        for path in sorted(glob.glob(out_path(a.root, exchange, "*"))):
            m = pq.ParquetFile(path).metadata
            print(exchange, os.path.basename(path)[:7], m.num_rows, "bars of", m.num_row_groups, "instruments")


if __name__ == "__main__":
    main()
