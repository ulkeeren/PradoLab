"""Bar-by-bar backtest of a target-position series.

`position[i]` is the exposure (fraction of equity, sign = side) wanted after the close of bar i. With
execution="next_open" (default) it is filled at the open of bar i+1, i.e. the first trade after the signal, so a
strategy can never trade on information it did not have. execution="close" fills at the signal bar's own close,
which is optimistic: it assumes you trade at the very price that produced the signal.

Sizing: when the target changes, the position is resized to target * equity at the fill price; in between the
quantity is held (no rebalancing churn). A flip (long -> short) is two fills, close then open, so every round trip is
one `Trade`. Costs: `fee_bps` on traded notional (Binance USDT-M taker fee is 5 bps at VIP 0) and `slippage_bps`
against you on every fill.
Not modelled: funding payments, liquidation (trading stops if equity reaches zero), partial fills, latency beyond
one trade.
"""
import math
from dataclasses import asdict, dataclass

import numpy as np

EXECUTIONS = ("next_open", "close")
YEAR_MS = 365.25 * 86_400_000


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
    pnl: float = 0.0  # incl. fees and slippage
    ret: float = 0.0  # pnl / equity_before
    fees: float = 0.0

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
    def __init__(self, capital, fee, slip):
        self.cash, self.qty, self.w = capital, 0.0, 0.0
        self.fee, self.slip = fee, slip
        self.fees = self.notional = 0.0
        self.trades: list[Trade] = []
        self.open: Trade | None = None

    def equity(self, price: float) -> float:
        return self.cash + self.qty * price

    def _fill(self, dq: float, price: float) -> float:
        px = price * (1 + self.slip) if dq > 0 else price * (1 - self.slip)
        fee = abs(dq) * px * self.fee
        self.cash -= dq * px + fee
        self.qty += dq
        self.fees += fee
        self.notional += abs(dq) * px
        if self.open is not None:
            self.open.fees += fee
        return px

    def target(self, w: float, i: int, ts: int, price: float):
        if w == self.w:
            return
        if self.qty and (w == 0 or (w > 0) != (self.w > 0)):  # flat or flip: close the running trade first
            t = self.open
            t.exit_bar, t.exit_ts, t.exit_price = i, ts, self._fill(-self.qty, price)
            self.qty = 0.0
            t.pnl = self.cash - t.equity_before
            t.ret = t.pnl / t.equity_before
            self.trades.append(t)
            self.open = None
        if w:
            eq = self.equity(price)
            if self.open is None:
                self.open = Trade(1 if w > 0 else -1, i, ts, 0.0, eq)
                self.open.entry_price = self._fill(w * eq / price - self.qty, price)
            else:  # resize within the same side
                self._fill(w * eq / price - self.qty, price)
        self.w = w


def backtest(bars, position, *, fee_bps: float = 5.0, slippage_bps: float = 1.0, execution: str = "next_open",
             capital: float = 10_000.0, leverage: float = 1.0) -> Result:
    if execution not in EXECUTIONS:
        raise ValueError(f"execution must be one of {EXECUTIONS}, got {execution!r}")
    n = len(bars)
    target = np.nan_to_num(np.asarray(position, dtype=float)) * leverage
    if len(target) != n:
        raise ValueError(f"position has {len(target)} values for {n} bars")
    o, c = bars.open.tolist(), bars.close.tolist()
    t_open, t_close = bars.t_open.tolist(), bars.t_close.tolist()
    tgt = target.tolist()
    book = _Book(float(capital), fee_bps / 1e4, slippage_bps / 1e4)
    equity, held = np.zeros(n), np.zeros(n)
    for i in range(n):
        if execution == "next_open" and i > 0:
            book.target(tgt[i - 1], i, t_open[i], o[i])
        elif execution == "close":
            book.target(tgt[i], i, t_close[i], c[i])
        equity[i] = book.equity(c[i])
        held[i] = book.w
        if equity[i] <= 0:  # ruined: no liquidation engine, just stop
            equity[i:] = equity[i]
            break
    if book.open is not None:
        t = book.open
        t.pnl = equity[-1] - t.equity_before
        t.ret = t.pnl / t.equity_before
        book.trades.append(t)
    benchmark = capital * bars.close / bars.close[0] if n else np.zeros(0)
    res = Result(equity, held, benchmark, book.trades, {})
    res.metrics = metrics(bars, res, capital, book)
    return res


def metrics(bars, res: Result, capital: float, book: _Book | None = None) -> dict:
    """Summary numbers. Sharpe/Sortino use per-bar log returns scaled by the bars per year of this sample (bars are
    not equally spaced in time, so this is the usual approximation for information-driven bars)."""
    n, eq = len(res.equity), res.equity
    if n == 0:
        return {"bars": 0}
    span_ms = int(bars.t_close[-1] - bars.t_open[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.diff(np.log(np.maximum(eq, 1e-12)))
    per_year = (n - 1) / (span_ms / YEAR_MS) if span_ms > 0 and n > 1 else math.nan
    sd = r.std(ddof=1) if len(r) > 1 else math.nan
    downside = math.sqrt(np.mean(np.minimum(r, 0.0) ** 2)) if len(r) else math.nan
    closed = [t for t in res.trades if t.exit_bar is not None]
    wins = [t.pnl for t in closed if t.pnl > 0]
    losses = [t.pnl for t in closed if t.pnl <= 0]
    out = {
        "total_return": eq[-1] / capital - 1,
        "benchmark_return": float(res.benchmark[-1] / capital - 1),
        "max_drawdown": float((eq / np.maximum.accumulate(eq) - 1).min()),
        "sharpe": _ratio(r.mean(), sd, per_year) if len(r) > 1 else math.nan,
        "sortino": _ratio(r.mean(), downside, per_year) if len(r) > 1 else math.nan,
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
        "turnover": book.notional / capital if book else math.nan,
        "final_equity": float(eq[-1]),
        "bars": n,
        "days": span_ms / 86_400_000,
    }
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in out.items()}


def _ratio(mean: float, sd: float, per_year: float) -> float:
    if not sd or not math.isfinite(sd) or not math.isfinite(per_year):
        return math.nan
    return float(mean / sd * math.sqrt(per_year))
