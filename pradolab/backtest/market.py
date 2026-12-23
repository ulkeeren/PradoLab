"""Funding, mark price and margin brackets (fetched by `python -m pradolab.record futures`) as engine `Market`s."""
from .. import venues
from ..record.futures import funding_coverage, load_brackets, load_funding, load_mark
from ..record.futures import venue as venue_of
from .engine import Market

MAX_FUNDING_INTERVAL_MS = 8 * 3_600_000


def load_markets(root, exchange: str, symbols, start_ms: int, end_ms: int, funding: bool = True,
                 venue: str | None = None) -> dict[str, Market]:
    """{SYMBOL: Market} for a backtest over [start_ms, end_ms]. Funding counts as known when the stored settlements
    reach to within one funding interval of both ends; otherwise it is left out and the result says so.
    `venue`: the rules of another exchange than the one the trades come from. Symbols it does not list are left out."""
    if venue and venue != venue_of(exchange):
        return _other_rules(root, exchange, symbols, start_ms, end_ms, funding, venue)
    brackets = load_brackets(root, exchange)
    cover = funding_coverage(root, exchange) if funding else None
    known = bool(cover) and cover[0] <= start_ms + MAX_FUNDING_INTERVAL_MS and cover[1] >= end_ms - MAX_FUNDING_INTERVAL_MS
    settlements = load_funding(root, exchange, symbols, start_ms, end_ms + 1) if known else {}
    out = {}
    for s in symbols:
        m = Market(brackets=brackets.get(s, []), funding_known=known, liq_to_book=venue_of(exchange) in venues.LIQ_TO_BOOK)
        f = settlements.get(s)
        if f is not None:
            m.funding_ts, m.funding_rate, m.funding_mark = f["ts"], f["rate"], f["mark"]
        out[s] = _with_marks(m, root, exchange, s, start_ms, end_ms)
    return out


def _with_marks(m: Market, root, exchange, symbol, start_ms, end_ms) -> Market:
    mark = load_mark(root, exchange, symbol, start_ms, end_ms + 1)
    if mark is not None and len(mark["ts"]):
        m.mark_ts, m.mark_high, m.mark_low = mark["ts"], mark["high"], mark["low"]
    return m


def _other_rules(root, exchange, symbols, start_ms, end_ms, funding, venue) -> dict[str, Market]:
    """Margin tiers and funding of `venue`, mark prices of `exchange`: they belong to the prices of the trades. Funding
    is stored per symbol there, so it is known per symbol too (a coin listed inside the range: not known)."""
    tiers = venues.rules_for_binance(root, venue)
    native = venues.names(load_brackets(root, venue))
    listed = [s for s in symbols if s in tiers]
    stored = load_funding(root, venue, [native[s][0] for s in listed], start_ms, end_ms + 1) if funding and listed else {}
    out = {}
    for s in listed:
        m = Market(brackets=tiers[s], liq_to_book=venue in venues.LIQ_TO_BOOK)
        f = stored.get(native[s][0])
        if f is not None and f["ts"][0] <= start_ms + MAX_FUNDING_INTERVAL_MS and f["ts"][-1] >= end_ms - MAX_FUNDING_INTERVAL_MS:
            m.funding_ts, m.funding_rate, m.funding_mark, m.funding_known = f["ts"], f["rate"], f["mark"], True
        out[s] = _with_marks(m, root, exchange, s, start_ms, end_ms)
    return out


def market_for(root, exchange: str, bars, funding: bool = True, venue: str | None = None) -> Market:
    """The Market covering one symbol's bars."""
    if not len(bars):
        return Market()
    out = load_markets(root, exchange, [bars.symbol], int(bars.t_open[0]), int(bars.t_close[-1]), funding, venue)
    if bars.symbol not in out:
        raise ValueError(f"{venues.VENUES[venue].label} does not list {bars.symbol}")
    return out[bars.symbol]
