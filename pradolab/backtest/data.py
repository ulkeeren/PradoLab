"""Bars for research and backtests: recorded trades through the live bar builders.

Trades come from the recording layout (Parquet segments, or the WAL for hours not compacted yet) in replay order
(ts, agg_id) and go through the same `pradolab.bars` builders with the same agg-id gap rule as `pradolab.workers.Worker`,
so a backtest sees exactly the bars the live pipeline would have produced. Time bars are added here as a baseline
(backtest only; the live pipeline builds information-driven bars).

Bar size is either an explicit threshold or a bars-per-day target. The target is turned into a threshold from the
activity inside the selected range, which is mild look-ahead (the threshold knows the range's total volume); use an
explicit threshold when that matters.
"""
import glob
import json
import os
from dataclasses import dataclass, field, fields, replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..bars import BUILDERS, BarBuilder
from ..record.store import order_rows, segment_path
from ..record.wal import HOUR_MS, hour_start, read_wal_hour, wal_files
from ..replay.source import _recorded_bounds

DAY_MS = 86_400_000
TRADE_COLS = ("agg_id", "price", "qty", "first_id", "last_id", "ts", "is_sell")
_DTYPES = {"agg_id": np.int64, "price": np.float64, "qty": np.float64, "first_id": np.int64, "last_id": np.int64,
           "ts": np.int64, "is_sell": np.bool_}


class TimeBarBuilder(BarBuilder):
    """Classic time bars, `threshold` = bar length in seconds (aligned to UTC epoch multiples).

    Trade-driven like the other builders: a bar closes when the first trade of a later interval arrives, so an
    interval without trades produces no bar.
    """
    kind = "time"

    def __init__(self, symbol, threshold):
        super().__init__(symbol, threshold)
        self._ms = max(int(round(self.threshold * 1000)), 1)

    def reset(self):
        super().reset()
        self._bucket = None

    def update(self, ts, price, qty, n_trades, is_sell):
        bucket = ts // self._ms
        out = [self._close()] if self._o is not None and bucket != self._bucket else []
        self._bucket = bucket
        self._absorb(ts, price, qty, 1, n_trades, is_sell)
        return out


KINDS = {"time": TimeBarBuilder, **BUILDERS}


@dataclass
class Bars:
    """Closed bars as numpy columns (row i = bar i, oldest first)."""
    symbol: str
    kind: str
    threshold: float  # as requested; run bars move their own target per bar
    t_open: np.ndarray  # ms of the first trade
    t_close: np.ndarray  # ms of the last trade
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    n_trades: np.ndarray
    buy_qty: np.ndarray
    sell_qty: np.ndarray
    buy_usd: np.ndarray
    sell_usd: np.ndarray

    @classmethod
    def from_bars(cls, symbol, kind, threshold, bars: list) -> "Bars":
        cols = list(zip(*(b.row() for b in bars))) if bars else [()] * 15
        ints = lambda c: np.array(c, dtype=np.int64)  # noqa: E731
        flts = lambda c: np.array(c, dtype=np.float64)  # noqa: E731
        # Bar.row(): symbol, kind, threshold, t_open, t_close, o, h, l, c, n_agg, n_trades, buy/sell qty, buy/sell usd
        return cls(symbol, kind, float(threshold), ints(cols[3]), ints(cols[4]), flts(cols[5]), flts(cols[6]),
                   flts(cols[7]), flts(cols[8]), ints(cols[10]), flts(cols[11]), flts(cols[12]), flts(cols[13]),
                   flts(cols[14]))

    def __len__(self):
        return len(self.close)

    def __getitem__(self, s: slice) -> "Bars":
        return replace(self, **{f.name: getattr(self, f.name)[s] for f in fields(self) if f.type is np.ndarray})

    @property
    def volume(self) -> np.ndarray:
        return self.buy_qty + self.sell_qty

    @property
    def dollar(self) -> np.ndarray:
        return self.buy_usd + self.sell_usd


@dataclass
class SymbolStats:
    hours: int = 0  # hours in which the symbol traded
    trades: int = 0  # aggTrades read
    gaps: int = 0  # agg-id holes; the partial bars around them were dropped
    covered_ms: int = 0  # time covered by those hours (clipped to the range)


@dataclass
class LoadStats:
    hours: int = 0  # hours with trades of any selected symbol
    segments: int = 0
    wal_hours: int = 0
    missing_hours: list = field(default_factory=list)  # no segment and no WAL at all
    symbols: dict = field(default_factory=dict)  # SYMBOL -> SymbolStats

    @property
    def trades(self) -> int:
        return sum(s.trades for s in self.symbols.values())

    @property
    def gaps(self) -> int:
        return sum(s.gaps for s in self.symbols.values())

    @property
    def from_segments_only(self) -> bool:
        """Recorded segments are immutable, so bars built only from them can be cached (imported history is not:
        `pradolab.record.backfill` rewrites its hours while it runs)."""
        return self.wal_hours == 0


def _in_order(codes, ts, agg_id) -> bool:
    """Whether the rows are by symbol, then in replay order; segments are written so, and sorting takes half the time."""
    same, tie = codes[1:] == codes[:-1], ts[1:] == ts[:-1]
    later = (ts[1:] > ts[:-1]) | (tie & (agg_id[1:] >= agg_id[:-1]))
    return bool(((codes[1:] > codes[:-1]) | (same & later)).all())


def hour_trades(root, exchange, hour_ms, symbols=None, start_ms=None, end_ms=None, stats: LoadStats | None = None,
                columns=TRADE_COLS):
    """One recorded hour as {SYMBOL: numpy columns in replay order (ts, agg_id)}; None when the hour was not
    recorded. `symbols` = None reads every symbol of the hour. `columns` limits the trade columns read (less memory);
    agg_id and ts are always included, they set the order. An exchange like "binance_futures+binance_futures_hist"
    reads several sources as one (see `_union_hour`)."""
    stats = stats if stats is not None else LoadStats()
    if "+" in exchange:
        return _union_hour(root, exchange.split("+"), hour_ms, symbols, start_ms, end_ms, stats, columns)
    read = [c for c in TRADE_COLS if c in columns or c in ("agg_id", "ts")]
    seg = segment_path(root, exchange, hour_ms)
    if os.path.exists(seg):
        stats.segments += 1
        filters = [("symbol", "in", sorted(symbols))] if symbols else []
        if start_ms is not None:
            filters.append(("ts", ">=", start_ms))
        if end_ms is not None:
            filters.append(("ts", "<", end_ms))
        t = pq.read_table(seg, columns=["symbol", *read], filters=filters or None, read_dictionary=["symbol"])
        sym = t["symbol"].combine_chunks()
        enc = sym if pa.types.is_dictionary(sym.type) else sym.dictionary_encode()
        names, codes = enc.dictionary.to_pylist(), enc.indices.to_numpy(zero_copy_only=False)
        cols = {c: t[c].to_numpy() for c in read}
        del t, sym, enc
        pa.default_memory_pool().release_unused()  # mimalloc keeps freed pages, which numpy cannot reuse
    elif wal_files(root, exchange, hour_ms):
        stats.wal_hours += 1
        rows = order_rows([r for r in read_wal_hour(root, exchange, hour_ms) if (not symbols or r[0] in symbols)
                           and (start_ms is None or r[6] >= start_ms) and (end_ms is None or r[6] < end_ms)])
        names = sorted({r[0] for r in rows})
        index = {s: i for i, s in enumerate(names)}
        codes = np.array([index[r[0]] for r in rows], dtype=np.int32)
        cols = {c: np.array([r[i + 1] for r in rows], dtype=_DTYPES[c]) for i, c in enumerate(TRADE_COLS) if c in read}
    else:
        stats.missing_hours.append(hour_ms)
        return None
    if not _in_order(codes, cols["ts"], cols["agg_id"]):
        order = np.lexsort((cols["agg_id"], cols["ts"], codes))  # by symbol, then replay order
        codes = codes[order]
        for c in cols:  # one column at a time: only one extra copy alive
            cols[c] = cols[c][order]
    cuts = np.flatnonzero(np.diff(codes)) + 1
    return {names[codes[a]]: {c: v[a:b] for c, v in cols.items()}
            for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(codes)]) if b > a}


def _union_hour(root, sources, hour_ms, symbols, start_ms, end_ms, stats: LoadStats, columns=TRADE_COLS):
    """One hour from several sources: per symbol, every agg_id once; where sources overlap the first listed one wins.

    Live first, history second ("binance_futures+binance_futures_hist") keeps every trade the recorder saw exactly
    as it saw it, and Binance's history fills in the trades the recorder missed (agg ids are the same in both).
    History first ("binance_futures_hist+binance_futures") takes Binance's final aggregates instead: right at a
    disconnect the live feed can hold an aggregate that later grew (717 of 368 M trades in Oct-Nov 2026, see `qc`).
    """
    out, found = {}, False
    for ex in sources:
        st = LoadStats()
        groups = hour_trades(root, ex, hour_ms, symbols, start_ms, end_ms, st, columns)
        stats.segments += st.segments
        stats.wal_hours += st.wal_hours
        if groups is None:
            continue
        found = True
        for symbol, c in groups.items():
            have = out.get(symbol)
            new = None if have is None else ~np.isin(c["agg_id"], have["agg_id"])
            if have is None:
                out[symbol] = c
            elif new.any():
                both = {k: np.concatenate([have[k], c[k][new]]) for k in have}
                order = np.lexsort((both["agg_id"], both["ts"]))
                out[symbol] = {k: v[order] for k, v in both.items()}
    if not found:
        stats.missing_hours.append(hour_ms)
        return None
    return out


def iter_trades(root, exchange, symbols=None, start_ms=None, end_ms=None, stats: LoadStats | None = None,
                columns=TRADE_COLS):
    """Yield {SYMBOL: numpy columns} for each hour inside [start_ms, end_ms) in which a selected symbol traded.

    Each hour's file is read once for all symbols. `symbols` = None means every recorded symbol. None bounds mean
    the oldest/newest recorded hour; explicit bounds are clipped to the recorded ones. `columns`: see `hour_trades`.
    """
    stats = stats if stats is not None else LoadStats()
    symbols = {s.upper() for s in symbols} if symbols else None
    first, last = _recorded_bounds(root, exchange)
    start_ms = first if start_ms is None else max(start_ms, first)
    end_ms = last if end_ms is None else min(end_ms, last)
    hour = hour_start(start_ms)
    while hour < end_ms:
        groups = hour_trades(root, exchange, hour, symbols, start_ms, end_ms, stats, columns)
        if groups:
            span = min(hour + HOUR_MS, end_ms) - max(hour, start_ms)
            stats.hours += 1
            for symbol, c in groups.items():
                st = stats.symbols.setdefault(symbol, SymbolStats())
                st.hours += 1
                st.trades += len(c["ts"])
                st.covered_ms += span
            yield groups
        hour += HOUR_MS


class _Feeder:
    """One symbol's bar builder fed hour by hour, with the same agg-id gap rule as `Worker`."""

    def __init__(self, symbol, kind, threshold, stats: SymbolStats):
        self.symbol, self.kind, self.threshold, self.stats = symbol, kind, threshold, stats
        self.builder = KINDS[kind](symbol, threshold)
        self.prev = None
        self.out = []

    def feed(self, c: dict):
        builder, update, out, prev = self.builder, self.builder.update, self.out, self.prev
        n_trades = (c["last_id"] - c["first_id"] + 1).tolist()
        for agg, ts, price, qty, n, sell in zip(c["agg_id"].tolist(), c["ts"].tolist(), c["price"].tolist(),
                                                 c["qty"].tolist(), n_trades, c["is_sell"].tolist()):
            if prev is not None and agg != prev + 1:
                self.stats.gaps += 1
                builder.reset()
            prev = agg
            closed = update(ts, price, qty, n, sell)
            if closed:
                out += closed
        self.prev = prev

    def bars(self) -> Bars:
        return Bars.from_bars(self.symbol, self.kind, self.threshold, self.out)


def activity_all(root, exchange, symbols=None, start_ms=None, end_ms=None) -> dict[str, dict]:
    """{SYMBOL: totals of its trades in the range and the days they cover} (for bars-per-day sizing)."""
    stats = LoadStats()
    acc = {}
    for groups in iter_trades(root, exchange, symbols, start_ms, end_ms, stats):
        for symbol, c in groups.items():
            a = acc.setdefault(symbol, [0.0, 0.0, 0.0])
            a[0] += float((c["last_id"] - c["first_id"] + 1).sum())
            a[1] += float(c["qty"].sum())
            a[2] += float((c["qty"] * c["price"]).sum())
    return {s: {"trades": a[0], "volume": a[1], "dollar": a[2], "days": stats.symbols[s].covered_ms / DAY_MS}
            for s, a in acc.items()}


def activity(root, exchange, symbol, start_ms=None, end_ms=None) -> dict:
    empty = {"trades": 0.0, "volume": 0.0, "dollar": 0.0, "days": 0.0}
    return activity_all(root, exchange, [symbol], start_ms, end_ms).get(symbol.upper(), empty)


def suggest_threshold(kind: str, act: dict, bars_per_day: float) -> float:
    """Threshold that yields about `bars_per_day` bars per day of the given activity.

    Tick, run and imbalance bars are sized in trades (for run/imbalance bars that is only the initial expected
    length E0[T], see `Thresholds.for_kind`; they adapt from there), volume bars in base units, dollar bars in quote
    units, time bars in seconds.
    """
    if not bars_per_day > 0:
        raise ValueError("bars per day must be > 0")
    if kind == "time":
        return DAY_MS / 1000 / bars_per_day
    if act["days"] <= 0:
        raise ValueError("no trades for this symbol in the selected range")
    unit = kind if kind in ("volume", "dollar") else "trades"
    return max(act[unit] / act["days"] / bars_per_day, 1.0 if unit == "trades" else 1e-12)


def load_bars_all(root, exchange, symbols=None, start_ms=None, end_ms=None, kind="dollar", threshold=None,
                  bars_per_day=None, stats: LoadStats | None = None) -> dict[str, Bars]:
    """{SYMBOL: Bars} for every selected symbol (None: all recorded) that traded in [start_ms, end_ms).

    With `bars_per_day` each symbol gets its own threshold from its own activity (one extra, vectorised pass);
    an explicit `threshold` is used for all of them.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown bar kind {kind!r}, expected one of {sorted(KINDS)}")
    if threshold is None and bars_per_day is None:
        raise ValueError("give a threshold or a bars-per-day target")
    per_symbol = None
    if threshold is None:
        per_symbol = {s: suggest_threshold(kind, a, bars_per_day)
                      for s, a in activity_all(root, exchange, symbols, start_ms, end_ms).items()}
    stats = stats if stats is not None else LoadStats()
    feeders = {}
    for groups in iter_trades(root, exchange, symbols, start_ms, end_ms, stats):
        for symbol, c in groups.items():
            f = feeders.get(symbol)
            if f is None:
                th = threshold if per_symbol is None else per_symbol.get(symbol)
                if th is None:  # first traded after the sizing pass (the WAL hour grew meanwhile)
                    continue
                f = feeders[symbol] = _Feeder(symbol, kind, th, stats.symbols[symbol])
            f.feed(c)
    return {s: f.bars() for s, f in sorted(feeders.items())}


def load_bars(root, exchange, symbol, start_ms=None, end_ms=None, kind="dollar", threshold=None, bars_per_day=None,
              stats: LoadStats | None = None) -> Bars:
    """Bars of one symbol over [start_ms, end_ms), sized by `threshold` or by a `bars_per_day` target."""
    symbol = symbol.upper()
    if kind not in KINDS:
        raise ValueError(f"unknown bar kind {kind!r}, expected one of {sorted(KINDS)}")
    if threshold is None and bars_per_day is not None:
        threshold = suggest_threshold(kind, activity(root, exchange, symbol, start_ms, end_ms), bars_per_day)
    out = load_bars_all(root, exchange, [symbol], start_ms, end_ms, kind, threshold, stats=stats)
    return out.get(symbol) or Bars.from_bars(symbol, kind, threshold, [])


def exchanges(root) -> list[str]:
    """Exchange ids that have recorded or imported data under `root`, plus "<id>+<id>_hist" (live and imported
    history read as one) when both exist."""
    out = set()
    for kind in ("trades", "wal"):
        for d in glob.glob(os.path.join(root, kind, "exchange=*")):
            out.add(os.path.basename(d).split("=", 1)[1])
    out |= {f"{e.removesuffix('_hist')}+{e}" for e in out if e.endswith("_hist") and e.removesuffix("_hist") in out}
    return sorted(out)


def recorded_symbols(root, exchange) -> list[str]:
    """Symbols to offer for an exchange: the import manifest, else the newest saved thresholds, else the newest
    segment's symbols."""
    if "+" in exchange:
        return sorted(set().union(*(recorded_symbols(root, e) for e in exchange.split("+"))))
    meta = os.path.join(root, "meta", f"exchange={exchange}")
    manifest = os.path.join(meta, "imported.json")
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as f:
            return sorted(json.load(f))
    saved = sorted(glob.glob(os.path.join(meta, "thresholds-*.json")))
    if saved:
        with open(saved[-1], encoding="utf-8") as f:
            return sorted(json.load(f))
    segs = sorted(glob.glob(os.path.join(root, "trades", f"exchange={exchange}", "date=*", "hour=*", "part-0.parquet")))
    if segs:
        return sorted(set(pq.read_table(segs[-1], columns=["symbol"])["symbol"].to_pylist()))
    return []


def recorded_range(root, exchange) -> tuple[int, int]:
    """(start of the oldest, end of the newest) recorded hour in ms; (0, 0) if nothing is recorded."""
    return _recorded_bounds(root, exchange)
