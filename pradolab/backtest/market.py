"""Funding, mark price and margin brackets (fetched by `python -m pradolab.record futures`) as engine `Market`s."""
from ..record.futures import funding_coverage, load_brackets, load_funding, load_mark
from .engine import Market

MAX_FUNDING_INTERVAL_MS = 8 * 3_600_000


def load_markets(root, exchange: str, symbols, start_ms: int, end_ms: int, funding: bool = True) -> dict[str, Market]:
    """{SYMBOL: Market} for a backtest over [start_ms, end_ms]. Funding counts as known when the stored settlements
    reach to within one funding interval of both ends; otherwise it is left out and the result says so."""
    brackets = load_brackets(root, exchange)
    cover = funding_coverage(root, exchange) if funding else None
    known = bool(cover) and cover[0] <= start_ms + MAX_FUNDING_INTERVAL_MS and cover[1] >= end_ms - MAX_FUNDING_INTERVAL_MS
    settlements = load_funding(root, exchange, symbols, start_ms, end_ms + 1) if known else {}
    out = {}
    for s in symbols:
        m = Market(brackets=brackets.get(s, []), funding_known=known)
        f = settlements.get(s)
        if f is not None:
            m.funding_ts, m.funding_rate, m.funding_mark = f["ts"], f["rate"], f["mark"]
        mark = load_mark(root, exchange, s, start_ms, end_ms + 1)
        if mark is not None and len(mark["ts"]):
            m.mark_ts, m.mark_high, m.mark_low = mark["ts"], mark["high"], mark["low"]
        out[s] = m
    return out


def market_for(root, exchange: str, bars, funding: bool = True) -> Market:
    """The Market covering one symbol's bars."""
    if not len(bars):
        return Market()
    return load_markets(root, exchange, [bars.symbol], int(bars.t_open[0]), int(bars.t_close[-1]), funding)[bars.symbol]
