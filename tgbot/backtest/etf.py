"""The ETF trick (López de Prado, AFML §2.4.1): a multi-leg position as one total-return series.

`etf(t, price, weights)` answers: what is $1 put into this basket worth at every row? Models (labels, volatility,
features) then treat the basket as one instrument, the way they treat a single symbol's price.

- `weights[i]` is the target after seeing row i: the dollar weight of each leg per $1 of basket value (sign = side;
  gross > 1 is leverage, the rest is cash). It is filled at the next row's price, or at `fill_price[i]` (as in
  multileg.backtest_legs).
- Holdings are re-set only on rebalance rows: by default the rows whose target differs from the previous one;
  `rebalance` (bool [T], aligned with the targets) picks them instead, e.g. every row for a constant-weight basket.
  On a rebalance every priced leg is sized to its weight on the basket's value before costs, valued at the prices
  known at the fill: each leg's fill price, or its last price before the fill when it has none. (Without
  `fill_price` the fill is the next row's price, so this is that row's price.) In between, the units are held and
  the weights drift with the prices.
- Costs: `fee_bps + slippage_bps` of every traded notional, deducted from the value on the fill row.
- Funding (`markets`, a {symbol: Market} as from market.load_markets): a settlement between two rows hits the units
  held before the later row's fill, at its mark price (the leg's last price when unknown). Longs pay positive rates.
- NaN prices: a leg without a price is marked at its last one, never trades, and keeps its units; its latest target
  is filled at its next price (that leg only).

Same accounting as multileg.backtest_legs at leverage 1 without margin checks or liquidations. Without costs and
without `fill_price` the two agree to rounding (tests/test_etf.py). With costs they differ in the second order:
multileg sizes increases on the equity left after a row's closing fees and charges the fee on the slipped price, the
ETF trick sizes every leg on the value before costs and charges fee + slippage on the traded notional. With
`fill_price`, multileg sizes on the next row's close, which comes after the fill (a small look-ahead); the ETF trick
on the prices at the fill, so the two differ by the moves between fill and close (~1e-3 of the value in the test).

`pair_baskets` and `residual_baskets` turn the TG-8 stat-arb positions (statarb.py) into such series.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Basket:
    value: np.ndarray  # [T] what $1 put in on row 0 is worth after each row (1 until the first fill)
    holdings: np.ndarray  # [T x N] units of each symbol held after the row's fills, per $1 put in
    weights: np.ndarray  # [T x N] dollar weight of each leg per $1 of value: holdings x last price / value
    costs: np.ndarray  # [T] fees and slippage paid on the row
    funding: np.ndarray  # [T] funding paid (+) or received (-) on the row
    rebalanced: np.ndarray  # [T] bool: holdings were re-set on the row
    turnover: float  # traded notional / the $1 put in


def last_prices(price) -> np.ndarray:
    """Each column's last finite price at or before each row (NaN before its first)."""
    rows = np.where(np.isfinite(price), np.arange(len(price))[:, None], 0)
    return price[np.maximum.accumulate(rows, axis=0), np.arange(price.shape[1])]


def etf(t, price, weights, *, fee_bps: float = 0.0, slippage_bps: float = 0.0, symbols=None, markets=None,
        rebalance=None, fill_price=None) -> Basket:
    t = np.asarray(t, dtype=np.int64)
    price = np.asarray(price, dtype=float)
    w = np.nan_to_num(np.asarray(weights, dtype=float))
    if price.ndim != 2 or w.shape != price.shape or len(t) != len(price):
        raise ValueError(f"need t[T], price and weights [T x N]; got {len(t)}, {price.shape}, {w.shape}")
    if np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly ascending")
    n_rows, n = price.shape
    if rebalance is None:
        rebalance = (w != np.vstack([np.zeros((1, n)), w[:-1]])).any(axis=1)
    rebalance = np.asarray(rebalance, dtype=bool)
    fills = price if fill_price is None else np.asarray(fill_price, dtype=float)
    if rebalance.shape != (n_rows,) or fills.shape != price.shape:
        raise ValueError("rebalance must be bool [T] and fill_price [T x N]")
    fills = fills[1:] if fill_price is None else fills[:-1]  # fills[i - 1]: the fill of row i - 1's target
    last = last_prices(price)
    at_fill = np.where(np.isfinite(fills), fills, last[:-1])  # what each leg is worth when row i - 1's target fills
    funding_legs = []
    for k, s in enumerate(symbols or []):
        m = (markets or {}).get(s)
        if m is not None and len(m.funding_ts):  # settlements after row i - 1 up to row i: idx[i - 1]:idx[i]
            funding_legs.append((k, np.searchsorted(m.funding_ts, t, "right"), m.funding_rate, m.funding_mark))
    cost = (fee_bps + slippage_bps) / 1e4

    value, holdings, costs, funding = np.ones(n_rows), np.zeros((n_rows, n)), np.zeros(n_rows), np.zeros(n_rows)
    rebalanced = np.zeros(n_rows, dtype=bool)
    h, target, pending = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
    cash, turnover = 1.0, 0.0
    for i in range(1, n_rows):
        for k, idx, rate, mark in funding_legs:
            for j in range(idx[i - 1], idx[i]) if h[k] else ():
                pay = h[k] * (mark[j] if mark[j] == mark[j] else last[i - 1, k]) * rate[j]
                cash -= pay
                funding[i] += pay
        if rebalance[i - 1]:
            target, pending = w[i - 1], np.ones(n, dtype=bool)
        go = pending & np.isfinite(fills[i - 1])
        if go.any():
            px = fills[i - 1, go]
            v = cash + float(np.where(h != 0, h * at_fill[i - 1], 0.0).sum())
            new = target[go] * v / px
            traded = float((np.abs(new - h[go]) * px).sum())
            cash -= float(((new - h[go]) * px).sum()) + cost * traded
            costs[i], turnover = cost * traded, turnover + traded
            h[go], pending[go], rebalanced[i] = new, False, True
        holdings[i] = h
        value[i] = cash + float(np.where(h != 0, h * last[i], 0.0).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        dollar = np.where(holdings != 0, holdings * last, 0.0) / value[:, None]
    return Basket(value, holdings, dollar, costs, funding, rebalanced, turnover)


def _held(t, price, target, a: int, fill_price=None, reset=None, symbols=None, markets=None):
    """ETF of `target` from row a on (with funding when `markets` are given), and the dollar weights per $1 of it that
    a position decided at each row buys: the target on rows where the basket re-sets (the target changes, or `reset`
    [T] is set), else the drifted weights it holds."""
    change = (target[a:] != np.vstack([np.zeros((1, target.shape[1])), target[a:-1]])).any(axis=1)
    if reset is not None:
        change |= np.asarray(reset, dtype=bool)[a:]
    b = etf(t[a:], price[a:], target[a:], fill_price=None if fill_price is None else fill_price[a:], symbols=symbols,
            markets=markets, rebalance=change)
    return b.value, np.where(change[:, None], target[a:], np.nan_to_num(b.weights))


def pair_baskets(t, price, folds, cands, n_pairs: int, fill_price=None, resets=None, symbols=None, markets=None):
    """Each fold's first `n_pairs` pairs (statarb.pair_candidates) as spread series: $1/(1 + beta) of i long against
    $beta/(1 + beta) of j short (the hedge ratio from the fold's formation rows), bought on the fold's first row,
    re-set to those dollar weights on the rows in resets[:, m] (TG-8 sizes each entry that way) and held in between.
    Funding with `symbols` and `markets`. Returns (value [T x M], weights [M x T x N] per $1 of the spread, as in
    _held, pairs [(fold, i, j, alpha, beta, sigma)]); value is NaN and weights 0 outside each fold."""
    n_rows, n = price.shape
    pairs = [(f, i, j, alpha, beta, sigma) for f, c in enumerate(cands) for i, j, alpha, beta, sigma, _ in c[:n_pairs]]
    value, wts = np.full((n_rows, len(pairs)), np.nan), np.zeros((len(pairs), n_rows, n))
    for m, (f, i, j, _, beta, _) in enumerate(pairs):
        a, _, c = folds[f]
        target = np.zeros((c, n))
        target[a:, i], target[a:, j] = 1 / (1 + beta), -beta / (1 + beta)
        value[a:c, m], wts[m, a:c] = _held(t[:c], price[:c], target, a, None if fill_price is None else fill_price[:c],
                                           None if resets is None else resets[:c, m], symbols, markets)
    return value, wts, pairs


def residual_baskets(t, price, hedge, rehedge, fill_price=None, symbols=None, markets=None):
    """Symbol i's factor-neutral residual portfolio as a series: $1 of i minus hedge[r][:, i], the eigenportfolio
    dollars that cancel its factor exposure (statarb.pca_scores), where r is the latest re-hedge row: the rows in
    rehedge[:, i] that have a hedge (TG-8 hedges a position when it opens) and the first row with one. Held in
    between; funding with `symbols` and `markets`. Returns (value [T x N], weights [N x T x N] as in _held); NaN
    before the first hedge."""
    n_rows, n = price.shape
    value, wts = np.full((n_rows, n), np.nan), np.zeros((n, n_rows, n))
    for i in range(n):
        has = hedge[:, :, i].any(axis=1)
        if not has.any():
            continue
        rows = np.flatnonzero(has & (rehedge[:, i] | (np.arange(n_rows) == has.argmax())))
        target = np.zeros((n_rows, n))
        for r0, r1 in zip(rows, np.r_[rows[1:], n_rows]):
            target[r0:r1] = -hedge[r0][:, i]
            target[r0:r1, i] += 1
        value[rows[0]:, i], wts[i, rows[0]:] = _held(t, price, target, rows[0], fill_price, None, symbols, markets)
    return value, wts
