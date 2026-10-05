"""Information-driven bar builders (tick / volume / dollar).

Pure python, no I/O: feed trades in, get closed bars out. The hot path is meant
to be ported to C++ later; this is the reference implementation the port is
tested against.

Conventions
- `is_sell` is the aggressor side: Binance `m` (buyer is maker) == True -> sell.
- Volume/dollar bars split a trade across bars when it overflows the threshold,
  so every bar holds exactly `threshold` units (except tick bars, see below).
- Tick bars count *actual* trades (`l - f + 1` per aggTrade). An aggTrade is
  atomic, so the bar closes on the aggTrade that crosses the threshold and the
  overflow is carried into the next bar.
- When a trade is split, it is counted in `n_agg`/`n_trades` of the first bar only.
"""
from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class Bar:
    symbol: str
    kind: str
    threshold: float
    t_open: int  # ms epoch of first trade
    t_close: int  # ms epoch of last trade
    open: float
    high: float
    low: float
    close: float
    n_agg: int
    n_trades: int
    buy_qty: float
    sell_qty: float
    buy_usd: float
    sell_usd: float

    def row(self) -> tuple:
        return (
            self.symbol, self.kind, self.threshold, self.t_open, self.t_close,
            self.open, self.high, self.low, self.close, self.n_agg, self.n_trades,
            self.buy_qty, self.sell_qty, self.buy_usd, self.sell_usd,
        )


class BarBuilder:
    kind = "base"

    def __init__(self, symbol: str, threshold: float):
        if not threshold > 0:
            raise ValueError(f"threshold must be > 0, got {threshold}")
        self.symbol = symbol
        self.threshold = float(threshold)
        self.reset()

    def reset(self):
        """Drop the partially built bar (e.g. after a gap in the feed)."""
        self._acc = 0.0
        self._clear()

    def _clear(self):
        self._o = None
        self._h = self._l = self._c = 0.0
        self._t_open = self._t_close = 0
        self._n_agg = self._n_trades = 0
        self._buy_qty = self._sell_qty = self._buy_usd = self._sell_usd = 0.0

    def _absorb(self, ts, price, qty, n_agg, n_trades, is_sell):
        if self._o is None:
            self._o = self._h = self._l = price
            self._t_open = ts
        else:
            if price > self._h:
                self._h = price
            if price < self._l:
                self._l = price
        self._c = price
        self._t_close = ts
        self._n_agg += n_agg
        self._n_trades += n_trades
        if is_sell:
            self._sell_qty += qty
            self._sell_usd += qty * price
        else:
            self._buy_qty += qty
            self._buy_usd += qty * price

    def _close(self) -> Bar:
        bar = Bar(
            self.symbol, self.kind, self.threshold, self._t_open, self._t_close,
            self._o, self._h, self._l, self._c, self._n_agg, self._n_trades,
            self._buy_qty, self._sell_qty, self._buy_usd, self._sell_usd,
        )
        self._clear()
        return bar

    def update(self, ts: int, price: float, qty: float, n_trades: int, is_sell: bool) -> list[Bar]:
        raise NotImplementedError


class TickBarBuilder(BarBuilder):
    kind = "tick"

    def update(self, ts, price, qty, n_trades, is_sell):
        self._absorb(ts, price, qty, 1, n_trades, is_sell)
        self._acc += n_trades
        if self._acc >= self.threshold:
            self._acc -= self.threshold
            return [self._close()]
        return []


class _QtyBarBuilder(BarBuilder):
    """Volume/dollar bars: a trade contributes `qty * _unit(price)` units."""

    def _unit(self, price: float) -> float:
        raise NotImplementedError

    def update(self, ts, price, qty, n_trades, is_sell):
        out = []
        unit = self._unit(price)
        remaining = qty
        first = True
        while True:
            room = (self.threshold - self._acc) / unit
            if remaining < room:
                self._absorb(ts, price, remaining, 1 if first else 0, n_trades if first else 0, is_sell)
                self._acc += remaining * unit
                break
            if room > 0:
                self._absorb(ts, price, room, 1 if first else 0, n_trades if first else 0, is_sell)
            out.append(self._close())
            self._acc = 0.0
            remaining -= room
            first = False
            if remaining <= 0:
                break
        return out


class VolumeBarBuilder(_QtyBarBuilder):
    kind = "volume"

    def _unit(self, price):
        return 1.0


class DollarBarBuilder(_QtyBarBuilder):
    kind = "dollar"

    def _unit(self, price):
        return price


BUILDERS = {c.kind: c for c in (TickBarBuilder, VolumeBarBuilder, DollarBarBuilder)}
