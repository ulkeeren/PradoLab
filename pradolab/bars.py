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
- Run bars (AFML 2.3.2.2) close when the longer of the buy/sell runs exceeds its expectation,
  estimated from EWMAs of previous bars. See `_RunBarBuilder`.
- Imbalance bars (AFML 2.3.2.1) close when the signed buy-minus-sell flow exceeds its expectation,
  same EWMA scheme. See `_ImbalanceBarBuilder`.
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


class _RunBarBuilder(BarBuilder):
    """Run bars (López de Prado, AFML 2.3.2.2).

    theta = max(sum of buy weights, sum of sell weights) inside the bar. The bar closes when
    theta >= E[T] * max(E[w_buy per tick], E[w_sell per tick]), where E[T] and the per-tick
    expectations are EWMAs over previous bars (span `n_prev_bars`). Runs of one-sided flow
    therefore produce shorter bars than balanced flow.

    - `threshold` is the initial expected bar length E0[T], in actual trades. The first bar is a
      warm-up that closes after E0[T] trades, because the per-tick expectations are unknown.
    - After each bar `self.threshold` holds the theta target that closed it (recorded in `Bar.threshold`).
    - E[T] is clamped to [lo, hi] * E0[T]; unbounded, run bars can collapse or explode (AFML warns of this).
    - Trades are atomic: the bar closes on the aggTrade that crosses the target, no overflow is carried.
    - Aggressor side comes from the exchange (`is_sell`), no tick rule needed.
    - `reset()` (gap in the feed) drops only the partial bar and keeps the learned EWMAs.
    """

    def __init__(self, symbol, threshold, n_prev_bars=10, bounds=(0.1, 10.0)):
        self._alpha = 2.0 / (n_prev_bars + 1)
        self._t0 = float(threshold)
        self._lo, self._hi = bounds[0] * self._t0, bounds[1] * self._t0
        self._exp_t = self._t0
        self._eb = self._es = None  # EWMA of buy/sell weight per tick; None until the warm-up bar closes
        super().__init__(symbol, threshold)

    def _weight(self, price, qty, n_trades) -> float:
        raise NotImplementedError

    def reset(self):
        self._clear()
        self._ticks = 0
        self._w_buy = self._w_sell = 0.0

    def state(self) -> dict:
        return {"exp_t": self._exp_t, "eb": self._eb, "es": self._es}

    def load_state(self, st: dict):
        self._exp_t, self._eb, self._es = st["exp_t"], st["eb"], st["es"]

    def update(self, ts, price, qty, n_trades, is_sell):
        self._absorb(ts, price, qty, 1, n_trades, is_sell)
        w = self._weight(price, qty, n_trades)
        if is_sell:
            self._w_sell += w
        else:
            self._w_buy += w
        self._ticks += n_trades

        if self._eb is None:  # warm-up
            target, theta = self._exp_t, self._ticks
        else:
            target, theta = self._exp_t * max(self._eb, self._es), max(self._w_buy, self._w_sell)
        if theta < target:
            return []

        self.threshold = target
        n, a = self._ticks, self._alpha
        obs_b, obs_s = self._w_buy / n, self._w_sell / n
        self._eb = obs_b if self._eb is None else a * obs_b + (1 - a) * self._eb
        self._es = obs_s if self._es is None else a * obs_s + (1 - a) * self._es
        self._exp_t = min(max(a * n + (1 - a) * self._exp_t, self._lo), self._hi)
        bar = self._close()
        self.reset()
        return [bar]


class TickRunBarBuilder(_RunBarBuilder):
    kind = "tick_run"

    def _weight(self, price, qty, n_trades):
        return n_trades


class VolumeRunBarBuilder(_RunBarBuilder):
    kind = "volume_run"

    def _weight(self, price, qty, n_trades):
        return qty


class DollarRunBarBuilder(_RunBarBuilder):
    kind = "dollar_run"

    def _weight(self, price, qty, n_trades):
        return qty * price


class _ImbalanceBarBuilder(BarBuilder):
    """Imbalance bars (López de Prado, AFML 2.3.2.1).

    theta = sum of signed weights b * w inside the bar (b = +1 buy, -1 sell aggressor). The bar closes when
    |theta| >= E[T] * |E[b w per tick]|, where E[T] and the per-tick expectation are EWMAs over previous bars
    (span `n_prev_bars`). Flow that is more one-sided than usual reaches the target sooner, so bars come faster
    when informed traders are active.

    Same conventions as `_RunBarBuilder`: `threshold` is E0[T] in actual trades and the first bar is a warm-up of
    E0[T] trades; after each bar `self.threshold` holds the target that closed it; E[T] is clamped to [lo, hi] * E0[T];
    trades are atomic; `reset()` drops only the partial bar and keeps the learned EWMAs.
    When buys and sells balance out, E[b w] goes to zero and so does the target, which shortens bars; the clamp on
    E[T] is the only brake (AFML notes this instability too).
    """

    def __init__(self, symbol, threshold, n_prev_bars=10, bounds=(0.1, 10.0)):
        self._alpha = 2.0 / (n_prev_bars + 1)
        self._t0 = float(threshold)
        self._lo, self._hi = bounds[0] * self._t0, bounds[1] * self._t0
        self._exp_t = self._t0
        self._ei = None  # EWMA of b*w per tick; None until the warm-up bar closes
        super().__init__(symbol, threshold)

    def _weight(self, price, qty, n_trades) -> float:
        raise NotImplementedError

    def reset(self):
        self._clear()
        self._ticks = 0
        self._theta = 0.0

    def state(self) -> dict:
        return {"exp_t": self._exp_t, "ei": self._ei}

    def load_state(self, st: dict):
        self._exp_t, self._ei = st["exp_t"], st["ei"]

    def update(self, ts, price, qty, n_trades, is_sell):
        self._absorb(ts, price, qty, 1, n_trades, is_sell)
        w = self._weight(price, qty, n_trades)
        self._theta += -w if is_sell else w
        self._ticks += n_trades

        if self._ei is None:  # warm-up
            target, theta = self._exp_t, self._ticks
        else:
            target, theta = self._exp_t * abs(self._ei), abs(self._theta)
        if theta < target:
            return []

        self.threshold = target
        n, a = self._ticks, self._alpha
        obs = self._theta / n
        self._ei = obs if self._ei is None else a * obs + (1 - a) * self._ei
        self._exp_t = min(max(a * n + (1 - a) * self._exp_t, self._lo), self._hi)
        bar = self._close()
        self.reset()
        return [bar]


class TickImbalanceBarBuilder(_ImbalanceBarBuilder):
    kind = "tick_imbalance"

    def _weight(self, price, qty, n_trades):
        return n_trades


class VolumeImbalanceBarBuilder(_ImbalanceBarBuilder):
    kind = "volume_imbalance"

    def _weight(self, price, qty, n_trades):
        return qty


class DollarImbalanceBarBuilder(_ImbalanceBarBuilder):
    kind = "dollar_imbalance"

    def _weight(self, price, qty, n_trades):
        return qty * price


BUILDERS = {
    c.kind: c
    for c in (
        TickBarBuilder, VolumeBarBuilder, DollarBarBuilder,
        TickRunBarBuilder, VolumeRunBarBuilder, DollarRunBarBuilder,
        TickImbalanceBarBuilder, VolumeImbalanceBarBuilder, DollarImbalanceBarBuilder,
    )
}
DEFAULT_KINDS = ("tick", "volume", "dollar")
