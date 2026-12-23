"""Rules that only read the calendar: which days of the week, the month and the Fed's rhythm to hold Bitcoin on.

Row t is the UTC date day[t]: the position is held from its 01:00 to the next day's 01:00. The papers time a stock
index; the market here is BTC alone (gross 1, long or flat), which is the lab's own market return and costs one trade
in and one out. Weekends are ordinary trading days. None of these rules can see a price except `same_weekday`.

- `monday`: Caporale & Plastun, "The Day of the Week Effect in the Cryptocurrency Market" (Finance Research Letters
  2019). Of BTC, LTC, XRP and Dash only BTC has an anomaly in their sample: higher returns on Mondays. Long BTC on
  Mondays.
- `weekdays`: French, "Stock Returns and the Weekend Effect" (1980): stocks fell from Friday's close to Monday's. For
  coins that trade through the weekend: long from Monday to Friday, flat on Saturday and Sunday (ours, no paper
  found).
- `turn_of_month`: Lakonishok & Smidt, "Are Seasonal Anomalies Real? A Ninety-Year Perspective" (1988): nearly all of
  the Dow's gains of 1897-1986 fell on the last trading day of a month and the first three of the next. Long on those
  four.
- `expiry_week`: Stivers & Sun, "Returns and Option Activity over the Option-Expiration Week for S&P 100 Stocks"
  (2013): the largest stocks do well in the week that ends with the monthly option expiry, and poorly in the next one.
  Deribit's monthly options expire on the last Friday of a month at 08:00 UTC: long over the 7 days up to 01:00 of
  that Friday. The quarterly expiries are four of these twelve, about 24 since 2021: too few for a trial of their own.
- `same_weekday`: Long, Zaremba, Demir, Szczygielski & Vasenin, "Seasonality in the Cross-Section of Cryptocurrency
  Returns" (2020), after Keloharju, Linnainmaa & Nyberg (2016). Every day, rank the coins on their mean return on this
  weekday over the last 20 weeks (at least 16 of them), long the top fifth, short the bottom fifth, equal weights.
- `fomc_cycle`: Cieslak, Morse & Vissing-Jorgensen, "Stock Returns over the FOMC Cycle" (2019): since 1994 the equity
  premium was earned in weeks 0, 2, 4 and 6 after a scheduled Fed decision, counted in stock-market days: days -1 to
  3, 9 to 13, 19 to 23 and 29 to 33, the decision being day 0. Long BTC in those weeks. A weekend belongs to the
  Monday after it, as in a stock's close-to-close return. The Fed publishes the dates a year ahead, so tomorrow's
  meeting is no look-ahead. shortcut: US holidays count as trading days; pass them to np.busday_count if the rule ever
  looks worth trading. It needs `ctx["fomc"]` (`fomc_days`), so it is in FOMC and not in GRID: `python -m pradolab.xs
  classics --only fomc`.
"""
import numpy as np

from ...macro import store
from .. import lab
from ..intraday import to_utc
from ..panel import DAY_MS


def lag(x, k: int) -> np.ndarray:
    """x[t - k] at row t of a [T x N] array, NaN before there is one."""
    return np.vstack([np.full((min(k, len(x)), x.shape[1]), np.nan), x[:max(len(x) - k, 0)]])


def _dates(p):
    return p.day.astype("datetime64[ms]").astype("datetime64[D]")


def _weekday(p):
    return (p.day // DAY_MS + 3) % 7  # 0 = Monday; 1970-01-01 was a Thursday


def _month_end(d):
    return (d.astype("datetime64[M]") + np.timedelta64(1, "M")).astype("datetime64[D]") - np.timedelta64(1, "D")


def _btc(p, on) -> np.ndarray:
    w = np.zeros(p.universe.shape)
    w[on, p.symbols.index("BTCUSDT")] = 1.0
    return w


def monday(p, ctx):
    return _btc(p, _weekday(p) == 0)


def weekdays(p, ctx):
    return _btc(p, _weekday(p) < 5)


def turn_of_month(p, ctx, before: int = 1, after: int = 3):
    d = _dates(p)
    to_end = (_month_end(d) - d).astype(int)
    return _btc(p, (to_end < before) | ((d - d.astype("datetime64[M]").astype("datetime64[D]")).astype(int) < after))


def expiry_week(p, ctx, days: int = 7):
    d = _dates(p)
    last = _month_end(d)
    expiry = last - ((last.astype(int) - 1) % 7).astype("timedelta64[D]")  # 1970-01-02 was a Friday
    to_go = (expiry - d).astype(int)
    return _btc(p, (1 <= to_go) & (to_go <= days))


def same_weekday(p, ctx, weeks: int = 20):
    past = np.stack([lag(ctx["r"], 7 * k - 1) for k in range(1, weeks + 1)])  # r[t + 1] is the return of date day[t]
    n = np.isfinite(past).sum(axis=0)
    mean = np.where(n >= 0.8 * weeks, np.nansum(past, axis=0) / np.maximum(n, 1), np.nan)
    return lab.long_short(mean, p.universe)


def fomc_days(root) -> np.ndarray:
    """The dates of the scheduled Fed decisions, past and announced: those at 14:00 New York."""
    days = {(r["ts"] // DAY_MS) for r in store.load(root) if r["kind"] == "FOMC" and
            r["ts"] == to_utc(r["ts"] // DAY_MS * DAY_MS, "newyork", (14, 0))}
    return np.array(sorted(days), dtype="datetime64[D]")


def fomc_cycle(p, ctx):
    meetings = ctx["fomc"]
    day = np.busday_offset(_dates(p), 0, roll="forward")
    i = np.searchsorted(meetings, day, "right")  # meetings[i] is the next one
    since = np.where(i > 0, np.busday_count(meetings[np.maximum(i - 1, 0)], day), -99)
    eve = (i < len(meetings)) & (np.busday_count(day, meetings[np.minimum(i, len(meetings) - 1)]) == 1)
    return _btc(p, eve | np.isin((since + 1) // 5, (0, 2, 4, 6)))


GRID = [("monday", {}, monday),
        ("weekdays", {}, weekdays),
        ("turn_of_month", {"before": 1, "after": 3}, turn_of_month),
        ("expiry_week", {"days": 7}, expiry_week),
        ("same_weekday", {"weeks": 20}, same_weekday)]
FOMC = [("fomc_cycle", {}, fomc_cycle)]
