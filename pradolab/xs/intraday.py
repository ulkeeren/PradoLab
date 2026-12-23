"""Clock and news strategies on 1-minute candles of BTC and ETH, priced next to the daily trials (TG-61).

A rule returns orders, `fill` prices one order and `evaluate` books them all on the lab's daily rows. Every coin gets
half of the equity, so gross exposure never exceeds 1. Choices that decide the result:
- A decision made on the candle that ends at minute m is filled at the open of minute m, the next candle.
- A stop, or an entry level, touched inside a minute fills at the level, or at the minute's open if that is already
  beyond it. A target always fills at its level. Stop and target in one minute: the stop counts, the order is unknown.
- A two-sided order (the news straddle) buys at `hi` or sells at `lo`, whichever is touched first, cancels the other,
  and keeps the other end as its stop. Both ends in one minute is therefore always a full loss of the range.
- Costs are the lab's per side; a settlement in (entry, exit] pays funding, like the lab's (fill, fill].
- A position held over a row's end (01:00 UTC) is marked there and goes on at half of the equity.
  shortcut: that small rebalance is free; charge it if a rule ever holds for days.
- Orders with a missing minute in their signal or life, or on a `p.hole` row, are dropped.
shortcut: the candles are the MARK price, which wicks less than the last trade: stops are hit too rarely and breakouts
look too good. Measured on the stored aggTrades of all 190 releases, news_breakout earns 7 bps a trade before costs,
not the 21 it shows here, so it loses after costs. Price a rule on trades before believing a profit it shows here.
shortcut: stock-market holidays count as normal days; add a list if a session rule ever looks worth trading.

The rules, with their sources. Parameters were fixed before the first run and never tuned.
- opening_range: Toby Crabel (Day Trading with Short Term Price Patterns and Opening Range Breakout, 1990) for the
  idea; the rule is Zarattini & Aziz, "Can Day Trading Really Be Profitable?" (2023, QQQ): the first 5-minute candle's
  direction, in at the open of the second, stop at the first one's other end, target 10 times the risk, else out at the
  session's close. No trade if it closed where it opened. They risk 1% per trade with up to 4x leverage: a 5-minute
  range is under 1% on 96 to 99% of days, so a cap would bind here too, and a fixed half per coin stands in for it.
  (Zarattini, Barbon & Aziz 2024 enter with a stop order at the range's end and place the stop by the ATR.)
  Sessions: Hong Kong 09:30-16:00 (Shanghai opens at the same time), London 08:00-16:30, New York 09:30-16:00.
- london_breakout: a retail forex rule without an author. What most of the published versions share (DailyForex, The
  Right Trader, ForexCracked, NewYorkCityServers): the range of 00:00-07:00 GMT, in GMT all year (07:00 is London's
  open in summer, one hour before it in winter); the first 15-minute close outside it, until 10:00, is followed; stop
  at the range's other end; one trade a day; out at 12:00. Targets differ (1 to 2 times the risk): 1.5 is their middle.
- intraday_momentum: Gao, Han, Li & Zhou, "Market Intraday Momentum" (JFE 2018, SPY): the sign of the return from the
  previous close to 10:00 New York is traded from 15:30 to 16:00.
- overnight_btc: Padysak & Vojtko, "Seasonality, Trend-following, and Mean Reversion in Bitcoin" (Quantpedia, February
  2022): long BTC from 21:00 to 23:00 UTC every day. BTC only, so gross is 0.5.
- pre_fomc: Lucca & Moench, "The Pre-FOMC Announcement Drift" (JF 2015, S&P 500): long from 24 hours before a scheduled
  decision until 15 minutes before it. A decision at another time than 14:00 New York was not scheduled: no trade.
- news_follow, news_fade: after FOMC, CPI and payrolls, with or against the first 5 minutes' move until minute 60: the
  windows of our own macro/study.py, which has already seen most of this sample and found a coin toss.
- news_breakout: the retail "straddle" of the same releases: the two-sided order at the ends of the last 30 minutes'
  range, live from the release, out after 60 minutes (EarnForex: one hour; the opposite order's level as the stop:
  FXNX). The versions disagree on the range (5 to 30 minutes) and on a target, so there is none.
"""
import math
from datetime import datetime, timedelta
from typing import NamedTuple

import numpy as np
import pyarrow.parquet as pq

from ..macro import store
from ..news.adapters import _us_eastern_offset
from ..record.futures import MINUTE_MS, load_funding, mark_path
from . import lab
from .panel import DAY_MS, EXCHANGE

SYMBOLS = ("BTCUSDT", "ETHUSDT")
WEIGHT = 1 / len(SYMBOLS)
DAY = DAY_MS // MINUTE_MS
NEWS = ("FOMC", "CPI", "NFP")
SESSIONS = {"hongkong": ((9, 30), (16, 0)), "london": ((8, 0), (16, 30)), "newyork": ((9, 30), (16, 0))}


# --- the clock and the data ----------------------------------------------------------------------------------------

def _british_summer(d: datetime) -> bool:
    last_sunday = lambda month: 31 - (datetime(d.year, month, 31).weekday() + 1) % 7  # noqa: E731
    return datetime(d.year, 3, last_sunday(3), 1) <= d < datetime(d.year, 10, last_sunday(10), 2)


UTC_MINUS_LOCAL = {"newyork": _us_eastern_offset, "london": lambda d: -_british_summer(d), "hongkong": lambda d: -8}


def to_utc(day_ms: int, city: str, clock: tuple[int, int]) -> int:
    """UTC ms of the wall-clock time `clock` in `city` on the calendar day that starts at UTC midnight `day_ms`."""
    d = datetime(1970, 1, 1) + timedelta(milliseconds=int(day_ms), hours=clock[0], minutes=clock[1])
    return int(day_ms) + (60 * (clock[0] + UTC_MINUS_LOCAL[city](d)) + clock[1]) * MINUTE_MS


class Minutes:
    """Candles on a gapless minute grid from the panel's first midnight (NaN where missing), the calendar, funding."""

    def __init__(self, day, bars: dict, events=(), funding: dict | None = None):
        self.t0, self.day = int(day[0]), day
        self.bars = bars  # {symbol: {"open", "high", "low", "close"}: [minutes]}
        self.events = sorted({(int(ts), kind) for ts, kind in events if self.t0 <= ts < day[-1] + DAY_MS})
        self.funding = funding or {}
        self.weekdays = [int(d) for d in day if (d // DAY_MS + 3) % 7 < 5]  # 1970-01-01 was a Thursday

    def at(self, day_ms: int, city: str, clock) -> int:
        return (to_utc(day_ms, city, clock) - self.t0) // MINUTE_MS

    def releases(self, kinds=NEWS) -> list[int]:
        return sorted({(ts - self.t0) // MINUTE_MS for ts, kind in self.events if kind in kinds})


def load(root, p) -> Minutes:
    t0, n = int(p.day[0]), len(p.day) * DAY
    bars = {}
    for s in SYMBOLS:
        t = pq.read_table(mark_path(root, EXCHANGE, s), filters=[("ts", ">=", t0), ("ts", "<", t0 + n * MINUTE_MS)])
        i = (t["ts"].to_numpy() - t0) // MINUTE_MS
        bars[s] = {c: np.full(n, np.nan) for c in ("open", "high", "low", "close")}
        for c, x in bars[s].items():
            x[i] = t[c].to_numpy()
    events = [(r["ts"], r["kind"]) for r in store.load(root) if r["exact"]]
    if not events:
        raise SystemExit(f"no events under {root}/macro (run: python -m pradolab.macro update)")
    return Minutes(p.day, bars, events, load_funding(root, EXCHANGE, SYMBOLS))


# --- the engine ----------------------------------------------------------------------------------------------------

class Order(NamedTuple):
    start: int  # minute index: filled at its open, or watched from it on when two-sided
    end: int  # out at the open of this minute at the latest
    side: int | None  # 1 long, -1 short, None two-sided
    lo: float = -math.inf  # a long's stop
    hi: float = math.inf  # a short's stop
    reward: float = math.inf  # the target, in multiples of the risk (entry to stop)


def fill(m: dict, od: Order):
    """(entry minute, entry price, exit minute, exit price, side) of an order on the candles `m`; None if a minute is
    missing or no level is touched."""
    o, h, l = (m[c][od.start:od.end] for c in ("open", "high", "low"))
    last = float(m["open"][od.end])
    if not np.isfinite(o + h + l).all() or not math.isfinite(last):
        return None
    i, side, px = 0, od.side, float(o[0])
    if side is None:
        up, down = h >= od.hi, l <= od.lo
        touched = np.flatnonzero(up | down)
        if not len(touched):
            return None
        i = int(touched[0])
        side = 1 if up[i] and (not down[i] or od.hi - o[i] <= o[i] - od.lo) else -1  # both: the nearer end first
        px = float(max(o[i], od.hi) if side > 0 else min(o[i], od.lo))
    stop = float(od.lo if side > 0 else od.hi)
    target = px + od.reward * (px - stop)
    stopped = l[i:] <= stop if side > 0 else h[i:] >= stop
    hit = np.flatnonzero(stopped | (h[i:] >= target if side > 0 else l[i:] <= target))
    if not len(hit):
        return od.start + i, px, od.end, last, side
    k = int(hit[0])
    out = target if not stopped[k] else min(o[i + k], stop) if side > 0 else max(o[i + k], stop)
    return od.start + i, px, od.start + i + k, float(out), side


def evaluate(p, ctx, orders: dict[str, list[Order]], *, fee_bps: float = 5.0, slippage_bps: float = 2.0) -> dict:
    """What `lab.evaluate` returns, for `orders` per symbol, from row ctx["start"]. `gross` and `net_exp` are averages
    over the row's 24 hours. The metrics add, per trade (one coin, in and out): trades_per_year, win_rate (after costs
    and funding), gross_bps, funding_bps and breakeven_bps (the cost per side that leaves the mean trade at zero)."""
    x, start = ctx["intraday"], ctx["start"]
    cost = (fee_bps + slippage_bps) / 1e4
    edge = (p.day[start:] - x.t0) // MINUTE_MS + int(p.meta.get("lag_min", 60))  # row k holds minutes [edge[k], edge[k + 1])
    out = {k: np.zeros(len(edge) - 1) for k in ("net", "before_costs", "turnover", "fees", "funding", "gross", "net_exp")}
    trades = []
    for s, todo in orders.items():
        m, f, free = x.bars[s], x.funding.get(s, {"ts": np.zeros(0, dtype=np.int64), "rate": np.zeros(0)}), 0
        settled = (f["ts"] - x.t0) // MINUTE_MS  # a settlement is stamped a few ms after its minute begins
        for od in sorted(todo, key=lambda od: od.start):
            k = int(np.searchsorted(edge, od.start, "right")) - 1
            if k < 0 or od.end > edge[-1] or p.hole[start + k]:
                continue
            if od.start < free:
                raise ValueError(f"{s}: two positions at once at minute {od.start}")
            got = fill(m, od)
            if got is None:
                continue
            a, px, b, px_out, side = got
            free = b
            k, last = int(np.searchsorted(edge, a, "right")) - 1, int(np.searchsorted(edge, b))
            marks = [(a, px)] + [(int(e), float(m["open"][e])) for e in edge[k + 1:last]] + [(b, px_out)]
            paid = 0.0
            for j, ((t, was), (u, now)) in enumerate(zip(marks, marks[1:]), k):
                pnl = WEIGHT * side * (now / was - 1)
                fund = WEIGHT * side * f["rate"][slice(*np.searchsorted(settled, (t, u), "right"))].sum()
                paid += fund / WEIGHT
                traded = WEIGHT * ((j == k) + (now / was if u == b else 0))
                for name, v in (("net", pnl - fund - traded * cost), ("before_costs", pnl - fund), ("turnover", traded),
                                ("fees", traded * cost), ("funding", fund), ("gross", WEIGHT * (u - t) / DAY),
                                ("net_exp", WEIGHT * side * (u - t) / DAY)):
                    out[name][j] += v
            r = side * (px_out / px - 1)
            trades.append((a, r, paid, r - paid - cost * (1 + px_out / px)))
    tr = np.array(sorted(trades)).reshape(-1, 4)
    gross, paid = (float(tr[:, c].mean()) * 1e4 if len(tr) else math.nan for c in (1, 2))
    out["metrics"] = {**lab.summary(out["net"], out), "ruined": None,  # gross 1 at most: no day can lose everything
                      "trades_per_year": len(tr) / len(out["net"]) * lab.YEAR,
                      "win_rate": float((tr[:, 3] > 0).mean()) if len(tr) else math.nan,
                      "gross_bps": gross, "funding_bps": paid, "breakeven_bps": (gross - paid) / 2}
    out["day"] = p.day[start:len(p.day) - 1]
    out["trades"] = tr  # [entry minute, gross return, funding paid, net return]
    return out


# --- the rules: (candles of one coin, Minutes, params) -> orders ----------------------------------------------------

def _sign(x) -> int:
    return int(x > 0) - int(x < 0)  # 0 for NaN


def opening_range(m, x, venue: str) -> list[Order]:
    out = []
    for d in x.weekdays:
        a, b = (x.at(d, venue, clock) for clock in SESSIONS[venue])
        side = _sign(m["close"][a + 4] - m["open"][a])
        if side:
            out.append(Order(a + 5, b, side, m["low"][a:a + 5].min(), m["high"][a:a + 5].max(), 10))
    return out


def london_breakout(m, x) -> list[Order]:
    out = []
    for d in x.weekdays:
        a = (d - x.t0) // MINUTE_MS
        lo, hi = m["low"][a:a + 420].min(), m["high"][a:a + 420].max()
        for i in range(a + 435, a + 601, 15):  # the 15-minute candles that end at 07:15 ... 10:00
            side = int(m["close"][i - 1] > hi) - int(m["close"][i - 1] < lo)
            if side:
                out.append(Order(i, a + 720, side, lo, hi, 1.5))
                break
    return out


def intraday_momentum(m, x) -> list[Order]:
    out = []
    for before, d in zip(x.weekdays, x.weekdays[1:]):
        side = _sign(m["close"][x.at(d, "newyork", (10, 0)) - 1] / m["close"][x.at(before, "newyork", (16, 0)) - 1] - 1)
        if side:
            out.append(Order(x.at(d, "newyork", (15, 30)), x.at(d, "newyork", (16, 0)), side))
    return out


def overnight(m, x) -> list[Order]:
    return [Order(a + 21 * 60, a + 23 * 60, 1) for a in range(0, len(x.day) * DAY, DAY)]


def pre_fomc(m, x) -> list[Order]:
    scheduled = {x.at(int(d), "newyork", (14, 0)) for d in x.day}
    return [Order(e - DAY, e - 15, 1) for e in x.releases(("FOMC",)) if e in scheduled and e >= DAY]


def news_move(m, x, side: int) -> list[Order]:
    moves = [(e, _sign(m["close"][e + 4] / m["close"][e - 1] - 1)) for e in x.releases()]
    return [Order(e + 5, e + 60, side * move) for e, move in moves if move]


def news_breakout(m, x) -> list[Order]:
    return [Order(e, e + 60, None, m["low"][e - 30:e].min(), m["high"][e - 30:e].max()) for e in x.releases()]


def _trial(rule, symbols=SYMBOLS, **fixed):
    """The rule as a lab strategy that evaluates itself."""
    return lambda p, ctx, **params: evaluate(
        p, ctx, {s: rule(ctx["intraday"].bars[s], ctx["intraday"], **fixed, **params) for s in symbols}, **ctx["cost"])


GRIDS = {
    "sessions": [("opening_range", {"venue": v}, _trial(opening_range)) for v in SESSIONS] + [
        ("london_breakout", {}, _trial(london_breakout)),
        ("intraday_momentum", {}, _trial(intraday_momentum)),
        ("overnight_btc", {}, _trial(overnight, ("BTCUSDT",)))],
    "news": [("pre_fomc", {}, _trial(pre_fomc)),
             ("news_follow", {}, _trial(news_move, side=1)),
             ("news_fade", {}, _trial(news_move, side=-1)),
             ("news_breakout", {}, _trial(news_breakout))],
}
