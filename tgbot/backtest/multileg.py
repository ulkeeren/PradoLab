"""Multi-leg backtest: target weights on an aligned T x N price panel, all legs in one USDT-M account.

Input: `t[T]` (ms, ascending), `symbols[N]`, `price[T x N]` (NaN while a symbol is not tradable) and `weights[T x N]`,
the strategy's targets after seeing bar i (rows of a pairs, basket or beta-neutral strategy). `weights[i, k]` is the
share of account equity put up as margin for leg k, sign = side; its notional is |w| * leverage * equity at the fill.
A row's |weights| add up to at most 1 (the total initial margin fits in the account). As in the single-leg engine
(engine.py, which this mirrors and does not change): a target is filled at the next bar's price, i.e. on information the
strategy had; a leg is resized only when its target changes and its quantity is held in between; a flip is a close
then an open. Legs closed or flipped in a bar are closed first, then every new size is based on the equity after those
closes, so the order of the legs does not matter. With one leg and bars whose open is the close the results equal the
single-leg engine's (tests/test_multileg.py checks this on every strategy).

Costs per leg, as in engine.py: `fee_bps` and `slippage_bps` on every fill's notional, funding at each settlement of
the leg's symbol (`markets`, see market.load_markets) on notional at the settlement's mark price (the leg's last price
when unknown), applied to the position held before the bar's fill.

Untradable (NaN) prices: a leg is not filled while its price is NaN; the latest target is filled at its next price.
Equity and liquidation checks use each leg's last known price, so a leg that stops trading stays open at its last
price (delisting settlement is not modelled).

Margin and liquidation, checked at every bar's prices before and after its fills:
- cross: one wallet. The account is liquidated when its equity (wallet + every leg's unrealised PnL) falls to the
  sum of the legs' maintenance margins (each from its own Binance bracket at its current notional). All legs are
  closed at the bar's prices and what is left of the equity goes as the clearance fee, so the account ends at 0; a
  gap below 0 is the insurance fund's. A winning leg's profit backs a losing one, so a hedge whose legs offset is not
  liquidated by a move that would take out either leg alone, but when the hedge itself loses, everything goes.
  Binance may liquidate large positions in steps; that is not modelled (shortcut: all legs at once).
- isolated: each leg has its own margin, notional / leverage at its last fill, and its own liquidation price as in
  engine.py. A liquidated leg loses that margin and nothing more; the other legs stay open, now unhedged. The leg
  stays flat until its target changes.
Shortcut: liquidation is checked on the panel's prices only, not on wicks between them (fewer liquidations than
reality); use a finer grid when that matters. Not modelled: partial fills, lot sizes, ADL, multi-asset margin.
"""
import argparse
import math
import sys
from dataclasses import dataclass

import numpy as np

from .engine import MARGINS, YEAR_MS, Market, _ratio, liquidation_price, log_returns
from .overfit import deflated_sharpe


@dataclass
class LegsResult:
    equity: np.ndarray  # [T] account equity at each bar
    position: np.ndarray  # [T x N] target held (weight * leverage), 0 while flat
    notional: np.ndarray  # [T x N] signed notional qty * last price
    pnl: np.ndarray  # [T x N] each leg's cumulative PnL after its own costs; a row sums to equity - capital
    legs: list  # per-leg metrics
    metrics: dict  # portfolio metrics


class _Legs:
    def __init__(self, capital, fee, slip, leverage, isolated, markets):
        n = len(markets)
        self.cash, self.fee, self.slip, self.leverage, self.isolated, self.markets = capital, fee, slip, leverage, \
            isolated, markets
        self.qty, self.w, self.iso, self.cf = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)  # cf: cash flows
        self.liq, self.mm = np.full(n, np.nan), [(0.0, 0.0)] * n  # isolated: liquidation price, (rate, amount)
        self.fees, self.slippage, self.traded, self.funding, self.liq_loss = (np.zeros(n) for _ in range(5))
        self.liquidations, self.capped, self.rejected = (np.zeros(n, dtype=int) for _ in range(3))
        self.limit = [m.max_notional(leverage) for m in markets]

    def notional(self, last):
        return np.where(self.qty != 0, self.qty * last, 0.0)  # 0 * NaN would be NaN for a leg not listed yet

    def equity(self, last) -> float:
        return self.cash + float(self.notional(last).sum())

    def _fill(self, k, dq, price):
        px = price * (1 + self.slip) if dq > 0 else price * (1 - self.slip)
        fee = abs(dq) * px * self.fee
        self.cash -= dq * px + fee
        self.cf[k] -= dq * px + fee
        self.qty[k] += dq
        self.fees[k] += fee
        self.slippage[k] += abs(dq) * price * self.slip
        self.traded[k] += abs(dq) * px
        if self.isolated:  # margin re-based at this fill: notional / leverage
            self.iso[k] = abs(self.qty[k]) * px / self.leverage - self.qty[k] * px
        self._update_liq(k, px)

    def _update_liq(self, k, price):
        if not self.isolated:
            return
        if not self.qty[k]:
            self.liq[k] = math.nan
            return
        b = self.markets[k].bracket(abs(self.qty[k]) * price)
        self.mm[k] = b["mmr"], b["cum"]
        self.liq[k] = liquidation_price(self.qty[k], self.iso[k], *self.mm[k])

    def target(self, tgt, price, last):
        change = np.isfinite(price) & (tgt != self.w)
        flip = (self.qty != 0) & ((tgt == 0) | ((tgt > 0) != (self.w > 0)))
        for k in np.flatnonzero(change & flip):  # flat or flip: close first
            self._fill(k, -self.qty[k], price[k])
            self.qty[k] = 0.0
        self.w[change] = tgt[change]  # also when the order is cut or refused: no retry until the target changes
        eq = self.equity(last)
        if eq <= 0:
            return
        for k in np.flatnonzero(change & (tgt != 0)):
            notional = abs(tgt[k]) * eq
            if notional > self.limit[k]:  # Binance refuses positions above the tier limit of the leverage setting
                if self.limit[k] <= 0:
                    self.rejected[k] += 1
                    continue
                self.capped[k] += 1
                notional = self.limit[k]
            self._fill(k, math.copysign(notional, tgt[k]) / price[k] - self.qty[k], price[k])

    def settle(self, k, rate, mark):
        if not self.qty[k]:
            return
        pay = self.qty[k] * mark * rate  # > 0: we pay
        self.cash -= pay
        self.cf[k] -= pay
        self.funding[k] += pay
        if self.isolated:
            self.iso[k] -= pay
        self._update_liq(k, mark)

    def check_liquidation(self, last):
        q = self.qty
        if self.isolated:
            for k in np.flatnonzero(((q > 0) & (last <= self.liq)) | ((q < 0) & (last >= self.liq))):
                px, (rate, amount) = self.liq[k], self.mm[k]
                lost = max(rate * abs(q[k]) * px - amount, 0.0)  # what is left of the leg's margin
                self.cash += q[k] * px - lost
                self.cf[k] += q[k] * px - lost
                self.liq_loss[k] += lost
                self.liquidations[k] += 1
                q[k] = 0.0
                self.liq[k] = math.nan
            return
        legs = np.flatnonzero(q)
        if not len(legs):
            return
        mm = np.array([(b := self.markets[k].bracket(abs(q[k]) * last[k]))["mmr"] * abs(q[k]) * last[k] - b["cum"]
                       for k in legs])
        eq = self.equity(last)
        if eq > mm.sum():
            return
        share = mm / mm.sum()  # the clearance fee (or the insurance fund's gap) split by maintenance margin
        self.cf[legs] += q[legs] * last[legs] - eq * share
        self.liq_loss[legs] += max(eq, 0.0) * share
        self.liquidations[legs] += 1
        q[legs] = 0.0
        self.cash = 0.0


def backtest_legs(t, symbols, price, weights, *, fee_bps: float = 5.0, slippage_bps: float = 1.0,
                  capital: float = 10_000.0, leverage: float = 1.0, margin: str = "cross",
                  markets: dict | None = None) -> LegsResult:
    if margin not in MARGINS:
        raise ValueError(f"margin must be one of {MARGINS}, got {margin!r}")
    if not leverage > 0:
        raise ValueError("leverage must be > 0")
    t = np.asarray(t, dtype=np.int64)
    price = np.asarray(price, dtype=float)
    w = np.nan_to_num(np.asarray(weights, dtype=float))
    n_bars, n = price.shape if price.ndim == 2 else (0, 0)
    if price.ndim != 2 or w.shape != price.shape or len(t) != n_bars or len(symbols) != n:
        raise ValueError(f"need t[T], symbols[N], price and weights [T x N]; got {len(t)}, {len(symbols)}, "
                         f"{price.shape}, {w.shape}")
    if np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly ascending")
    if np.any(np.abs(w).sum(axis=1) > 1 + 1e-9):
        raise ValueError("the |weights| of a bar must add up to at most 1 (total initial margin <= equity)")
    rows = np.where(np.isfinite(price), np.arange(n_bars)[:, None], 0)
    last = price[np.maximum.accumulate(rows, axis=0), np.arange(n)]  # last known price; NaN before the first
    tgt = w * leverage
    mk = [(markets or {}).get(s) or Market() for s in symbols]

    book = _Legs(float(capital), fee_bps / 1e4, slippage_bps / 1e4, leverage, margin == "isolated", mk)
    funding = [(k, m.funding_ts.tolist(), m.funding_rate.tolist(), m.funding_mark.tolist()) for k, m in enumerate(mk)
               if len(m.funding_ts)]
    nxt = {k: int(np.searchsorted(m.funding_ts, t[0], "right")) if n_bars else 0 for k, m in enumerate(mk)}
    equity, held, notional, pnl = np.zeros(n_bars), np.zeros((n_bars, n)), np.zeros((n_bars, n)), np.zeros((n_bars, n))
    ruin = capital * 1e-9
    for i in range(n_bars):
        if i > 0:
            for k, f_ts, f_rate, f_mark in funding:  # settlements since the last bar hit the positions held then
                j = nxt[k]
                while j < len(f_ts) and f_ts[j] <= t[i]:
                    book.settle(k, f_rate[j], f_mark[j] if f_mark[j] == f_mark[j] else last[i - 1, k])
                    j += 1
                nxt[k] = j
            book.check_liquidation(last[i])
            book.target(tgt[i - 1], price[i], last[i])
            book.check_liquidation(last[i])
        notional[i] = book.notional(last[i])
        equity[i] = book.cash + notional[i].sum()
        held[i] = np.where(book.qty != 0, book.w, 0.0)
        pnl[i] = book.cf + notional[i]
        if equity[i] <= ruin:  # nothing left to trade with
            equity[i:] = max(equity[i], 0.0)
            pnl[i:] = pnl[i]
            break
    res = LegsResult(equity, held, notional, pnl, [], {})
    res.legs = [{"symbol": s, "pnl": float(pnl[-1, k]) if n_bars else 0.0, "fees": float(book.fees[k]),
                 "slippage": float(book.slippage[k]), "funding": float(book.funding[k]),
                 "liquidations": int(book.liquidations[k]), "liquidation_losses": float(book.liq_loss[k]),
                 "turnover": float(book.traded[k] / capital), "exposure": float(np.mean(held[:, k] != 0)) if n_bars
                 else 0.0, "orders_capped": int(book.capped[k]), "orders_rejected": int(book.rejected[k])}
                for k, s in enumerate(symbols)]
    res.metrics = metrics(t, res, capital, leverage, mk)
    return res


def metrics(t, res: LegsResult, capital: float, leverage: float, markets: list) -> dict:
    """Portfolio numbers, named as in engine.metrics. Exposures are notional / equity per bar: gross sums |notional|
    of all legs, net keeps the signs (0 = dollar neutral). `turnover` is traded notional / capital, `funding` > 0
    means paid, `liquidations` counts legs liquidated. `dsr` is the Deflated Sharpe Ratio of this one run."""
    n, eq = len(res.equity), res.equity
    if n == 0:
        return {"bars": 0}
    span_ms = int(t[-1] - t[0])
    r = log_returns(eq)
    per_year = (n - 1) / (span_ms / YEAR_MS) if span_ms > 0 and n > 1 else math.nan
    sd = r.std(ddof=1) if len(r) > 1 else math.nan
    downside = math.sqrt(np.mean(np.minimum(r, 0.0) ** 2)) if len(r) else math.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        gross = np.where(eq > 0, np.abs(res.notional).sum(axis=1) / eq, np.nan)
        net = np.where(eq > 0, res.notional.sum(axis=1) / eq, np.nan)
    total = {k: sum(leg[k] for leg in res.legs) for k in ("fees", "slippage", "funding", "liquidation_losses",
                                                          "turnover", "liquidations", "orders_capped",
                                                          "orders_rejected")}
    costs = total["fees"] + total["slippage"] + total["funding"] + total["liquidation_losses"]
    return {
        "total_return": float(eq[-1] / capital - 1),
        "return_before_costs": float((eq[-1] + costs) / capital - 1),
        "max_drawdown": float((eq / np.maximum.accumulate(np.maximum(eq, 1e-12)) - 1).min()),
        "sharpe": _ratio(r.mean(), sd, per_year) if len(r) > 1 else math.nan,
        "sortino": _ratio(r.mean(), downside, per_year) if len(r) > 1 else math.nan,
        "dsr": deflated_sharpe(r),
        "gross_exposure": float(np.nanmean(gross)) if np.isfinite(gross).any() else math.nan,
        "max_gross_exposure": float(np.nanmax(gross)) if np.isfinite(gross).any() else math.nan,
        "net_exposure": float(np.nanmean(net)) if np.isfinite(net).any() else math.nan,
        **total,
        "costs": costs,
        "ruined": bool(eq[-1] <= capital * 1e-9),
        "leverage": leverage,
        "funding_data": all(m.funding_known for m in markets),
        "bracket_data": all(m.brackets for m in markets),
        "final_equity": float(eq[-1]),
        "legs": len(res.legs),
        "bars": n,
        "days": span_ms / 86_400_000,
    }


def grid_prices(root, exchange, symbols, start_ms, end_ms, step_s: float):
    """Demo only (TG-2 builds the real panel): each symbol's last trade price in every `step_s`-second UTC interval
    (time bars), NaN where it did not trade. t is the last ms of each interval."""
    from .data import load_bars_all
    bars = load_bars_all(root, exchange, symbols, start_ms, end_ms, "time", threshold=step_s)
    missing = [s for s in symbols if not len(bars.get(s, ()))]
    if missing:
        raise SystemExit(f"no trades of {missing} in this range")
    ms = max(int(round(step_s * 1000)), 1)
    idx = {s: bars[s].t_open // ms for s in symbols}
    lo, hi = min(int(v[0]) for v in idx.values()), max(int(v[-1]) for v in idx.values())
    price = np.full((hi - lo + 1, len(symbols)), np.nan)
    for k, s in enumerate(symbols):
        price[idx[s] - lo, k] = bars[s].close
    return (np.arange(lo, hi + 1, dtype=np.int64) + 1) * ms - 1, price


def main():
    """python -m tgbot.backtest.multileg --root E:\tgdata --long ETHUSDT --short BTCUSDT [--ratio 1 --weight 0.5]
    [--grid 60 --start ... --end ... --leverage 1 --margin cross]: a fixed-ratio pair held from the first bar."""
    from ..replay.__main__ import parse_ts
    from .__main__ import fmt
    from .market import load_markets
    p = argparse.ArgumentParser(prog="tgbot.backtest.multileg")
    p.add_argument("--root", required=True)
    p.add_argument("--exchange", default="binance_futures")
    p.add_argument("--long", required=True, help="symbol bought")
    p.add_argument("--short", required=True, help="symbol sold")
    p.add_argument("--ratio", type=float, default=1.0, help="short notional per unit of long notional")
    p.add_argument("--weight", type=float, default=0.5, help="share of equity put up as margin for the long leg")
    p.add_argument("--grid", type=float, default=60.0, help="seconds between the panel's prices")
    p.add_argument("--start", help="UTC ISO time (default: oldest recorded hour)")
    p.add_argument("--end", help="UTC ISO time, exclusive (default: newest recorded hour)")
    p.add_argument("--fee-bps", type=float, default=5.0)
    p.add_argument("--slippage-bps", type=float, default=1.0)
    p.add_argument("--leverage", type=float, default=1.0)
    p.add_argument("--margin", default="cross", choices=MARGINS)
    p.add_argument("--capital", type=float, default=10_000.0)
    p.add_argument("--no-funding", action="store_true")
    args = p.parse_args()
    sys.stdout.reconfigure(errors="replace")

    symbols = [args.long.upper(), args.short.upper()]
    t, price = grid_prices(args.root, args.exchange, symbols, parse_ts(args.start), parse_ts(args.end), args.grid)
    gaps = ", ".join(f"{s} {np.isnan(price[:, k]).mean() * 100:.2f}%" for k, s in enumerate(symbols))
    print(f"{len(t):,} prices every {args.grid:g} s, {(t[-1] - t[0]) / 86_400_000:.2f} days; untradable: {gaps}")
    markets = load_markets(args.root, args.exchange, symbols, int(t[0]), int(t[-1]), funding=not args.no_funding)
    weights = np.tile([args.weight, -args.weight * args.ratio], (len(t), 1))
    res = backtest_legs(t, symbols, price, weights, fee_bps=args.fee_bps, slippage_bps=args.slippage_bps,
                        capital=args.capital, leverage=args.leverage, margin=args.margin, markets=markets)
    m = res.metrics
    if not m["funding_data"]:
        print("funding: " + ("left out (--no-funding)" if args.no_funding else "no data for this range, left out"))
    if not m["bracket_data"]:
        print("liquidations: no margin brackets, using a 2.5% maintenance rate")
    print(f"\nlong {symbols[0]} / short {symbols[1]} x{args.ratio:g}, weight {args.weight:g}, {args.leverage:g}x "
          f"{args.margin}, fee {args.fee_bps:g} bps, slippage {args.slippage_bps:g} bps")
    cols = ["pnl", "fees", "slippage", "funding", "liquidations", "turnover", "exposure"]
    print(f"  {'leg':<12}" + "".join(f"{c:>14}" for c in cols))
    for leg in res.legs:
        print(f"  {leg['symbol']:<12}" + "".join(f"{fmt(c, leg[c]):>14}" for c in cols))
    print()
    for k, v in m.items():
        print(f"  {k:<19}{fmt(k, v):>14}")


if __name__ == "__main__":
    main()
