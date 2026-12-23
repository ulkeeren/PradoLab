"""Bar-by-bar backtest of a target-position series on a USDT perpetual, by Binance's rules or another venue's
(pradolab/venues.py says where they differ).

`position[i]` is the exposure (sign = side, 1 = one unit of `size`) wanted after the close of bar i. With
execution="next_open" (default) it is filled at the open of bar i+1, i.e. the first trade after the signal, so a
strategy can never trade on information it did not have. execution="close" fills at the signal bar's own close,
which is optimistic: it assumes you trade at the very price that produced the signal.

Sizing: a position's notional is |position| * size * leverage * equity at the fill; `size` is the fraction of equity
put up as margin. When the target changes the position is resized; in between the quantity is held. A flip
(long -> short) is two fills, close then open, so every round trip is one `Trade`.

Costs, all charged to equity:
- `fee_bps` on traded notional (Binance USDT-M taker: 5 bps at VIP 0) and `slippage_bps` against you on every fill.
- Funding (with a `Market`): at each settlement a long pays notional * rate at the settlement's mark price (a short
  receives it; negative rates reverse this). Settlements between two bars hit the position held between them.
- Liquidation: when equity backing the position falls to the maintenance margin (notional * rate - amount of the
  margin tier for that notional), the position is closed at the liquidation price and the remaining maintenance
  margin is lost (the clearance fee; Hyperliquid: only the cost of closing in its book). margin="cross" puts the whole account behind the position, so a liquidation
  leaves ~0; margin="isolated" risks only the position's margin (notional / leverage). Losses beyond the liquidation
  price (gaps) are the insurance fund's, as on Binance. The trigger is the mark price: a bar's trade low/high only
  counts when the 1-minute mark candles over the same time went as far, or on trade prices alone when there is no
  mark data (more liquidations than reality: trades wick further than the mark). After a liquidation the strategy
  stays flat until its target changes.
- Position limits: the exchange only accepts a notional up to the last bracket tier that still allows the leverage
  setting. Larger entries are cut to that limit (`orders_capped`); if even the first tier allows less leverage the
  entry is refused (`orders_rejected`).
Not modelled: partial fills, latency beyond one trade, lot size and minimum notional, ADL.
"""
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from .overfit import deflated_sharpe

EXECUTIONS = ("next_open", "close")
MARGINS = ("cross", "isolated")
YEAR_MS = 365.25 * 86_400_000
MINUTE_MS = 60_000
DEFAULT_MMR = 0.025  # the most common first-bracket maintenance rate on Binance USDT-M (Oct 2026); used without data


def _empty(dtype=float):
    return field(default_factory=lambda: np.zeros(0, dtype=dtype))


@dataclass
class Market:
    """What the exchange charges or enforces for one symbol besides trading fees (pradolab/record/futures.py)."""
    funding_ts: np.ndarray = _empty(np.int64)
    funding_rate: np.ndarray = _empty()
    funding_mark: np.ndarray = _empty()  # mark price at the settlement; NaN = unknown, the last close is used
    mark_ts: np.ndarray = _empty(np.int64)  # 1-minute mark price candles, open time
    mark_high: np.ndarray = _empty()
    mark_low: np.ndarray = _empty()
    brackets: list = field(default_factory=list)  # [{"cap", "mmr", "cum", "max_leverage"}] ascending; OKX: "qty" for "cap"
    liq_to_book: bool = False  # a liquidation only costs the closing order, the rest of the margin stays (Hyperliquid)
    funding_known: bool = False  # settlements were fetched for the range (an empty list then means none happened)

    @staticmethod
    def _cap(b: dict, price: float | None) -> float:
        return b["cap"] if "cap" in b else b["qty"] * price  # a tier sized in coins is worth more when the price rises

    def bracket(self, notional: float, price: float | None = None) -> dict:
        for b in self.brackets:
            if notional <= self._cap(b, price):
                return b
        if self.brackets:
            return self.brackets[-1]
        return {"cap": math.inf, "mmr": DEFAULT_MMR, "cum": 0.0, "max_leverage": 125}

    def max_notional(self, leverage: float, price: float | None = None) -> float:
        """Largest position the exchange accepts at this leverage setting: the cap of the last tier that still allows it
        (0 when even the first tier does not; unlimited without bracket data)."""
        if not self.brackets:
            return math.inf
        return max((self._cap(b, price) for b in self.brackets if b["max_leverage"] >= leverage), default=0.0)

    def liquidation_loss(self, notional: float, rate: float, amount: float, cost: float) -> float:
        """What a liquidation takes besides the price move: the rest of the maintenance margin, or only `cost` (fee and
        slippage per unit of notional) where the exchange closes the position in its book."""
        left = max(rate * notional - amount, 0.0)
        return min(left, notional * cost) if self.liq_to_book else left


def liquidation_price(qty: float, wallet: float, rate: float, amount: float) -> float:
    """Price P at which equity wallet + qty * P falls to the maintenance margin rate * |qty| * P - amount."""
    if qty > 0:
        return (-wallet - amount) / (qty * (1 - rate))
    return (wallet + amount) / (-qty * (1 + rate))


@dataclass
class Trade:
    side: int  # +1 long, -1 short
    entry_bar: int  # bar whose open (or close) filled the entry
    entry_ts: int
    entry_price: float  # incl. slippage
    equity_before: float
    exit_bar: int | None = None  # None: still open at the end, marked to the last close
    exit_ts: int | None = None
    exit_price: float | None = None
    pnl: float = 0.0  # incl. fees, slippage and funding
    ret: float = 0.0  # pnl / equity_before
    fees: float = 0.0
    funding: float = 0.0  # paid (+) or received (-)
    liquidated: bool = False

    @property
    def bars_held(self) -> int | None:
        return None if self.exit_bar is None else self.exit_bar - self.entry_bar


@dataclass
class Result:
    equity: np.ndarray  # at each bar's close
    position: np.ndarray  # exposure held at each bar's close
    benchmark: np.ndarray  # buy & hold from the first close, no costs
    trades: list
    metrics: dict

    def trade_rows(self) -> list[dict]:
        return [{**asdict(t), "bars_held": t.bars_held} for t in self.trades]


class _Book:
    def __init__(self, capital, fee, slip, leverage, margin, market: Market):
        self.cash, self.qty, self.w = capital, 0.0, 0.0
        self.fee, self.slip, self.leverage, self.isolated, self.market = fee, slip, leverage, margin == "isolated", market
        self.iso_wallet = 0.0  # isolated: the position's own wallet, so that its equity is iso_wallet + qty * price
        self.liq = None  # liquidation price of the open position
        self.mm = (0.0, 0.0)  # (rate, amount) of its maintenance margin bracket
        self.fees = self.slippage = self.notional = self.funding = self.liq_loss = 0.0
        self.liquidations = self.capped = self.rejected = 0
        self.min_max_leverage = math.inf  # lowest leverage cap the exchange would have allowed for the wanted sizes
        self.trades: list[Trade] = []
        self.open: Trade | None = None

    def equity(self, price: float) -> float:
        return self.cash + self.qty * price

    @property
    def held(self) -> float:
        return self.w if self.qty else 0.0

    def _fill(self, dq: float, price: float) -> float:
        px = price * (1 + self.slip) if dq > 0 else price * (1 - self.slip)
        fee = abs(dq) * px * self.fee
        self.cash -= dq * px + fee
        self.qty += dq
        self.fees += fee
        self.slippage += abs(dq) * price * self.slip
        self.notional += abs(dq) * px
        if self.open is not None:
            self.open.fees += fee
        if self.isolated:  # margin re-based at this fill: notional / leverage
            self.iso_wallet = abs(self.qty) * px / self.leverage - self.qty * px
        self._update_liq(px)
        return px

    def _update_liq(self, price: float):
        if not self.qty:
            self.liq = None
            return
        b = self.market.bracket(abs(self.qty) * price, price)
        self.mm = b["mmr"], b["cum"]
        self.liq = liquidation_price(self.qty, self.iso_wallet if self.isolated else self.cash, *self.mm)

    def _close_trade(self, i, ts, px, liquidated=False):
        t = self.open
        t.exit_bar, t.exit_ts, t.exit_price, t.liquidated = i, ts, px, liquidated
        t.pnl = self.cash - t.equity_before
        t.ret = t.pnl / t.equity_before
        self.trades.append(t)
        self.open = None

    def target(self, w: float, i: int, ts: int, price: float):
        if w == self.w:
            return
        if self.qty and (w == 0 or (w > 0) != (self.w > 0)):  # flat or flip: close the running trade first
            px = self._fill(-self.qty, price)
            self.qty = 0.0
            self._close_trade(i, ts, px)
        self.w = w  # also when the order is cut or refused: no retry until the target changes
        if not w:
            return
        eq = self.equity(price)
        if eq <= 0:
            return
        notional = abs(w) * eq
        limit = self.market.max_notional(self.leverage, price)
        if notional > limit:  # the exchange refuses positions above the tier limit of the leverage setting
            self.min_max_leverage = min(self.min_max_leverage, self.market.bracket(notional, price)["max_leverage"])
            if limit <= 0:
                self.rejected += 1
                return
            self.capped += 1
            notional = limit
        qty = math.copysign(notional, w) / price
        if self.open is None:
            self.open = Trade(1 if w > 0 else -1, i, ts, 0.0, eq)
            self.open.entry_price = self._fill(qty - self.qty, price)
        else:  # resize within the same side
            self._fill(qty - self.qty, price)

    def settle(self, rate: float, mark: float):
        if not self.qty:
            return
        pay = self.qty * mark * rate  # > 0: we pay
        self.cash -= pay
        self.funding += pay
        if self.isolated:
            self.iso_wallet -= pay
        if self.open is not None:
            self.open.funding += pay
        self._update_liq(mark)

    def check_liquidation(self, i: int, ts: int, low: float, high: float) -> bool:
        if self.liq is None or not ((self.qty > 0 and low <= self.liq) or (self.qty < 0 and high >= self.liq)):
            return False
        px = self.liq
        rate, amount = self.mm
        lost = self.market.liquidation_loss(abs(self.qty) * px, rate, amount, self.fee + self.slip)
        self.cash += self.qty * px - lost
        self.qty = 0.0
        self.liq = None
        self.liq_loss += lost
        self.liquidations += 1
        self._close_trade(i, ts, px, liquidated=True)
        return True  # self.w keeps the old target: no re-entry until the strategy changes its mind


def _mark_extremes(market: Market, t_from: np.ndarray, t_to: np.ndarray):
    """Lowest low / highest high of the mark candles overlapping each [t_from, t_to]; NaN where none."""
    n = len(t_from)
    lo, hi = np.full(n, np.nan), np.full(n, np.nan)
    if not len(market.mark_ts):
        return lo, hi
    a = np.searchsorted(market.mark_ts, t_from - MINUTE_MS + 1, "left")
    b = np.searchsorted(market.mark_ts, t_to, "right")
    for k in np.flatnonzero(b > a):
        lo[k] = market.mark_low[a[k]:b[k]].min()
        hi[k] = market.mark_high[a[k]:b[k]].max()
    return lo, hi


def backtest(bars, position, *, fee_bps: float = 5.0, slippage_bps: float = 1.0, execution: str = "next_open",
             capital: float = 10_000.0, leverage: float = 1.0, size: float = 1.0, margin: str = "cross",
             market: Market | None = None) -> Result:
    if execution not in EXECUTIONS:
        raise ValueError(f"execution must be one of {EXECUTIONS}, got {execution!r}")
    if margin not in MARGINS:
        raise ValueError(f"margin must be one of {MARGINS}, got {margin!r}")
    if not leverage > 0 or not 0 < size <= 1:
        raise ValueError("leverage must be > 0 and size in (0, 1]")
    market = market if market is not None else Market()
    n = len(bars)
    target = np.nan_to_num(np.asarray(position, dtype=float)) * size * leverage
    if len(target) != n:
        raise ValueError(f"position has {len(target)} values for {n} bars")
    o, c = bars.open.tolist(), bars.close.tolist()
    t_open, t_close = bars.t_open, bars.t_close

    # liquidation triggers: trade extremes, capped by the mark price where it is known
    gap_lo, gap_hi = _mark_extremes(market, np.r_[t_open[:1], t_close[:-1]], t_open)
    bar_lo, bar_hi = _mark_extremes(market, t_open, t_close)
    gap_lo = np.fmax(bars.open, gap_lo).tolist()
    gap_hi = np.fmin(bars.open, gap_hi).tolist()
    bar_lo = np.fmax(bars.low, bar_lo).tolist()
    bar_hi = np.fmin(bars.high, bar_hi).tolist()
    f_ts, f_rate, f_mark = market.funding_ts.tolist(), market.funding_rate.tolist(), market.funding_mark.tolist()
    j = int(np.searchsorted(market.funding_ts, t_open[0])) if n and len(f_ts) else len(f_ts)
    t_open, t_close, tgt = t_open.tolist(), t_close.tolist(), target.tolist()

    book = _Book(float(capital), fee_bps / 1e4, slippage_bps / 1e4, leverage, margin, market)
    equity, held = np.zeros(n), np.zeros(n)
    ruin = capital * 1e-9
    for i in range(n):
        if i > 0:
            while j < len(f_ts) and f_ts[j] < t_open[i]:  # settlements between two bars
                book.settle(f_rate[j], f_mark[j] if f_mark[j] == f_mark[j] else c[i - 1])
                j += 1
            book.check_liquidation(i, t_open[i], gap_lo[i], gap_hi[i])
            if execution == "next_open":
                book.target(tgt[i - 1], i, t_open[i], o[i])
        while j < len(f_ts) and f_ts[j] <= t_close[i]:  # settlements during the bar
            book.settle(f_rate[j], f_mark[j] if f_mark[j] == f_mark[j] else c[i])
            j += 1
        book.check_liquidation(i, t_close[i], bar_lo[i], bar_hi[i])
        if execution == "close":
            book.target(tgt[i], i, t_close[i], c[i])
        equity[i] = book.equity(c[i])
        held[i] = book.held
        if equity[i] <= ruin:  # nothing left to trade with
            equity[i:] = max(equity[i], 0.0)
            break
    if book.open is not None:
        t = book.open
        t.pnl = equity[-1] - t.equity_before
        t.ret = t.pnl / t.equity_before
        book.trades.append(t)
    benchmark = capital * bars.close / bars.close[0] if n else np.zeros(0)
    res = Result(equity, held, benchmark, book.trades, {})
    res.metrics = metrics(bars, res, capital, book, leverage, market)
    return res


def metrics(bars, res: Result, capital: float, book: _Book | None = None, leverage: float = 1.0,
            market: Market | None = None) -> dict:
    """Summary numbers. Sharpe/Sortino use per-bar log returns scaled by the bars per year of this sample (bars are
    not equally spaced in time, so this is the usual approximation for information-driven bars). `dsr` is the
    Deflated Sharpe Ratio of one trial, i.e. P(true Sharpe > 0); a scan replaces it with the one for all its trials.
    Costs are in quote currency; `funding` > 0 means paid."""
    n, eq = len(res.equity), res.equity
    if n == 0:
        return {"bars": 0}
    span_ms = int(bars.t_close[-1] - bars.t_open[0])
    r = log_returns(eq)
    per_year = (n - 1) / (span_ms / YEAR_MS) if span_ms > 0 and n > 1 else math.nan
    sd = r.std(ddof=1) if len(r) > 1 else math.nan
    downside = math.sqrt(np.mean(np.minimum(r, 0.0) ** 2)) if len(r) else math.nan
    closed = [t for t in res.trades if t.exit_bar is not None]
    wins = [t.pnl for t in closed if t.pnl > 0]
    losses = [t.pnl for t in closed if t.pnl <= 0]
    costs = (book.fees + book.slippage + book.funding + book.liq_loss) if book else math.nan
    out = {
        "total_return": eq[-1] / capital - 1,
        "benchmark_return": float(res.benchmark[-1] / capital - 1),
        "return_before_costs": (eq[-1] + costs) / capital - 1 if book else math.nan,
        "max_drawdown": float((eq / np.maximum.accumulate(np.maximum(eq, 1e-12)) - 1).min()),
        "sharpe": _ratio(r.mean(), sd, per_year) if len(r) > 1 else math.nan,
        "sortino": _ratio(r.mean(), downside, per_year) if len(r) > 1 else math.nan,
        "dsr": deflated_sharpe(r),
        "trades": len(closed),
        "open_trade": len(closed) < len(res.trades),
        "win_rate": len(wins) / len(closed) if closed else math.nan,
        "profit_factor": sum(wins) / -sum(losses) if losses and sum(losses) < 0 else (math.inf if wins else math.nan),
        "avg_trade": float(np.mean([t.ret for t in closed])) if closed else math.nan,
        "best_trade": max((t.ret for t in closed), default=math.nan),
        "worst_trade": min((t.ret for t in closed), default=math.nan),
        "avg_bars_held": float(np.mean([t.bars_held for t in closed])) if closed else math.nan,
        "exposure": float(np.mean(res.position != 0)),
        "fees": book.fees if book else math.nan,
        "slippage": book.slippage if book else math.nan,
        "funding": book.funding if book else math.nan,
        "liquidations": book.liquidations if book else 0,
        "liquidation_losses": book.liq_loss if book else math.nan,
        "costs": costs,
        "turnover": book.notional / capital if book else math.nan,
        "ruined": bool(eq[-1] <= capital * 1e-9),
        "orders_capped": book.capped if book else 0,
        "orders_rejected": book.rejected if book else 0,
        "max_leverage_allowed": book.min_max_leverage if book and math.isfinite(book.min_max_leverage) else math.nan,
        "leverage": leverage,
        "funding_data": bool(market and market.funding_known),
        "mark_data": bool(market is not None and len(market.mark_ts)),
        "bracket_data": bool(market and market.brackets),
        "final_equity": float(eq[-1]),
        "bars": n,
        "days": span_ms / 86_400_000,
    }
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in out.items()}


def log_returns(equity) -> np.ndarray:
    return np.diff(np.log(np.maximum(equity, 1e-12)))  # a wiped-out account floors at 1e-12 instead of log(0)


def _ratio(mean: float, sd: float, per_year: float) -> float:
    if not sd or not math.isfinite(sd) or not math.isfinite(per_year):
        return math.nan
    return float(mean / sd * math.sqrt(per_year))
