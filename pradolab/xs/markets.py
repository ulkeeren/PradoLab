"""Daily returns of markets that are not coins, decades long: US stocks, Treasuries, currencies, gold (TG-72).

    m = load(root)      # reads ROOT/markets/raw/*, caches ROOT/markets/markets.npz; downloads nothing

Row t is the UTC midnight `day[t]` that ENDS the date the source prints, like the coins' panel: Monday 19 October 1987 is the
row of Tuesday 00:00. A row exists for every date on which one of the markets was open, and what is in it had been traded by
then (the bond and stock files themselves come out days to weeks later and are revised: good for research, not a live feed).
Within a row the clocks differ: currencies at noon in New York, stocks and bonds in the afternoon, gold at the midnight itself,
so part of what looks like one market leading another by a day is the clock.
- `r[t, j]`: return since the market's previous open day, in excess of financing; NaN while closed and outside its life.
- `curve[t]`: the Treasury curve of the day, `zero(curve, 2)` its two-year yield.
- `price[t, j]`: product of (1 + r) so far, about what 1 in a futures contract became; unchanged on closed days, NaN outside
  its life.

What each market is, and what is not exact:
- stocks: Ken French's daily files, all US stocks since July 1926 (`US stocks`) and five industries, value weighted, less the
  one-month bill (RF). "Technology" is his HiTec: computers, software, telephone and television. Free to use as academics do,
  not to pass on.
- bonds: zero-coupon Treasuries of a constant 2, 5, 10 and 30 years on the Federal Reserve's fitted curve (feds200628), the
  first two since 1961, 10 since 1971, 30 since 1985. A row earns what buying the n-year zero at the last close and selling it
  now makes: n * y(n) before less (n - dt) * y(n - dt) now, y(n - dt) on the line between the years n - 1 and n. The curve is
  smoothed and refitted, nobody could trade it to the basis point, and its long end jumps when other bonds enter the fit: on
  1 December 1987 the 30-year yield fell 0.56 points while the 10-year rose, an 18% "return" that was never there.
- currencies: noon rates of the Federal Reserve's H.10 as dollars per unit. The spot change only: the interest difference
  between the two countries, which a holder also earns or pays, is not in the file.
  Which ones: the euro (since 1999; the file has no Deutsche Mark), the other currencies of rich countries that float, and those
  emerging ones whose central bank has let the rate float and targeted inflation for 20 years (Brazil, Mexico, South Africa,
  South Korea, Thailand); each from the day its peg or band ended. Left out: pegs, bands and managed rates (Hong Kong, Denmark,
  China, Singapore, Taiwan, Malaysia, India, Sri Lanka, Venezuela). A rule of today: currencies that failed are missing.
- gold: closes of PAXGUSDT, a coin backed by gold, since 28 August 2020. It trades every day, so weekend closes are skipped and
  Monday's return runs from Friday's close. It strays from gold by some tenths of a percent, most while gold is closed.
- financing (`cash`): RF, which the file rounds to 0.01% a day, so a single year can be 1% off; after its last day the one-year
  zero yield of the Fed curve.
"""
import csv
import glob
import io
import json
import os
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass

import numpy as np

from ..record.store import atomic_write
from .panel import DAY_MS

VERSION = 2  # raise it when the numbers change: the cache is made anew
YEAR_MS = 365.25 * DAY_MS
FACTORS, INDUSTRIES = "F-F_Research_Data_Factors_daily_CSV.zip", "5_Industry_Portfolios_daily_CSV.zip"
CURVE, RATES = "feds200628.csv", "H10.zip"
INDUSTRY = {"Cnsmr": "Consumer", "Manuf": "Manufacturing", "HiTec": "Technology", "Hlth": "Health", "Other": "Other stocks"}
TENORS = (2, 5, 10, 30)
FLOATING = {  # series of H.10 ("RXI$US" is quoted in dollars per unit, "RXI" in units per dollar) and first floating day
    "EUR": ("RXI$US_N.B.EU", "1999-01-04"), "JPY": ("RXI_N.B.JA", "1973-02-14"), "GBP": ("RXI$US_N.B.UK", "1972-06-23"),
    "CHF": ("RXI_N.B.SZ", "1973-01-23"), "CAD": ("RXI_N.B.CA", "1971-01-04"), "AUD": ("RXI$US_N.B.AL", "1983-12-12"),
    "NZD": ("RXI$US_N.B.NZ", "1985-03-04"), "SEK": ("RXI_N.B.SD", "1992-11-19"), "NOK": ("RXI_N.B.NO", "1992-12-10"),
    "MXN": ("RXI_N.B.MX", "1994-12-22"), "BRL": ("RXI_N.B.BZ", "1999-01-18"), "ZAR": ("RXI_N.B.SF", "1995-03-13"),
    "KRW": ("RXI_N.B.KO", "1997-12-16"), "THB": ("RXI_N.B.TH", "1997-07-02")}


@dataclass(frozen=True)
class Markets:
    name: np.ndarray  # [M]
    kind: np.ndarray  # [M] "stocks", "bonds", "currencies", "gold" or, after `with_coins`, "coins"
    day: np.ndarray  # [T] int64 ms, the UTC midnight that ends the date
    r: np.ndarray  # [T x M]
    price: np.ndarray  # [T x M]
    curve: np.ndarray  # [T x 6] beta0-3 (percent) and tau1-2 (years) of the Fed's Treasury curve, for `zero`; NaN on other days


def zero(curve, years) -> np.ndarray:
    """[T] the continuously compounded zero yield (a fraction) of `years` on each row's curve (Svensson 1994)."""
    b0, b1, b2, b3, t1, t2 = curve.T
    hump = lambda x: (1 - np.exp(-x)) / x  # noqa: E731
    a, b = years / t1, years / t2
    return (b0 + b1 * hump(a) + b2 * (hump(a) - np.exp(-a)) + b3 * (hump(b) - np.exp(-b))) / 100


def _ends(dates) -> np.ndarray:
    """The midnights (ms) that end the dates "YYYY-MM-DD"."""
    return np.array(dates, dtype="datetime64[D]").astype("datetime64[ms]").astype(np.int64) + DAY_MS


def _french(path: str) -> tuple[np.ndarray, dict]:
    """(day, {column: fractions}) of the first block of a daily file: from its header line to the first line without a date."""
    with zipfile.ZipFile(path) as z:
        rows = csv.reader(io.StringIO(z.read(z.namelist()[0]).decode("latin1")))
    head, dates, values = None, [], []
    for x in rows:
        date = x[0].strip() if x else ""
        if len(date) == 8 and date.isdigit():
            dates.append(f"{date[:4]}-{date[4:6]}-{date[6:]}")
            values.append([float(v) for v in x[1:]])
        elif dates:
            break
        elif len(x) > 1 and not date:
            head = [k.strip() for k in x[1:]]
    v = np.array(values)
    return _ends(dates), dict(zip(head, np.where(v <= -99, np.nan, v / 100).T))


def _curve(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(day, [n x 30] zero yields of 1 to 30 years as fractions, [n x 6] parameters) of the days with a curve."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        head = next(x for x in rows if x and x[0] == "Date")
        at = [head.index(k) for k in [f"SVENY{n:02d}" for n in range(1, 31)] + [f"BETA{i}" for i in range(4)] + ["TAU1", "TAU2"]]
        got = [(x[0], [np.nan if x[i] in ("NA", "") else float(x[i]) for i in at]) for x in rows if x]
    v = np.array([v for _, v in got])
    some = np.isfinite(v[:, 0])
    y, curve = v[some, :30] / 100, v[some, 30:]
    curve[~(curve[:, 5] > 0), 5] = 1.0  # the older days have no second hump: beta3 is 0 and tau2 means nothing
    return _ends([d for d, _ in got])[some], y, curve


def _rates(path: str) -> dict:
    """{currency: (day, dollars per unit)} of the days with a rate, from the first floating day on."""
    want = {series: (name, start) for name, (series, start) in FLOATING.items()}
    out, now, got = {}, None, []
    with zipfile.ZipFile(path) as z, z.open("H10_data.xml") as f:
        for event, e in ET.iterparse(f, events=("start", "end")):
            tag = e.tag.rpartition("}")[2]
            if tag == "Series" and event == "start":
                now, got = want.get(e.get("SERIES_NAME")), []
            elif tag == "Obs" and event == "end":
                if now and e.get("OBS_STATUS") == "A" and e.get("TIME_PERIOD") >= now[1]:
                    got.append((e.get("TIME_PERIOD"), float(e.get("OBS_VALUE"))))
            elif tag == "Series":
                if now:
                    v = np.array([x for _, x in got])
                    out[now[0]] = _ends([d for d, _ in got]), v if "$US" in FLOATING[now[0]][0] else 1 / v
                e.clear()
    return out


def _gold(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(day, close) of the weekdays in Binance's monthly archives; milliseconds until 2024, microseconds since."""
    got = {}
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for x in csv.reader(io.StringIO(z.read(z.namelist()[0]).decode())):
                ts = int(x[0])
                got[(ts // 1000 if ts > 10 ** 14 else ts) + DAY_MS] = float(x[4])
    day = np.array(sorted(got), dtype=np.int64)
    c = np.array([got[d] for d in day.tolist()])
    week = (day // DAY_MS + 2) % 7 < 5  # day 0 is Thursday 1 January 1970, and day[t] ends the date before
    return day[week], c[week]


def build(raw: str) -> Markets:
    gold = sorted(glob.glob(os.path.join(raw, "PAXGUSDT-1d-*.zip")))
    if not gold:
        raise FileNotFoundError(f"no PAXGUSDT-1d-*.zip in {raw}")
    days, factors = _french(os.path.join(raw, FACTORS))
    ind_day, industries = _french(os.path.join(raw, INDUSTRIES))
    curve_day, y, curve = _curve(os.path.join(raw, CURVE))
    paid = np.concatenate([[0], np.cumsum(factors["RF"])])

    def cash(a, b):
        """What financing cost from midnight `a` to `b`."""
        bill = paid[np.searchsorted(days, b, "right")] - paid[np.searchsorted(days, a, "right")]
        one = y[np.maximum(np.searchsorted(curve_day, a, "right") - 1, 0), 0]
        return bill + one * np.maximum(b - np.maximum(a, days[-1]), 0) / YEAR_MS

    def change(day, x):
        return np.concatenate([[np.nan], x[1:] / x[:-1] - 1])

    rf = dict(zip(days.tolist(), factors["RF"]))
    less = np.array([rf.get(d, np.nan) for d in ind_day.tolist()])
    series = [("US stocks", "stocks", days, factors["Mkt-RF"])]
    series += [(INDUSTRY[k], "stocks", ind_day, v - less) for k, v in industries.items()]
    for n in TENORS:
        at = np.flatnonzero(np.isfinite(y[:, n - 1]) & np.isfinite(y[:, n - 2]))
        d, dt = curve_day[at], np.diff(curve_day[at]) / YEAR_MS
        now = y[at[1:], n - 1] + (y[at[1:], n - 2] - y[at[1:], n - 1]) * dt
        made = np.expm1(n * y[at[:-1], n - 1] - (n - dt) * now) - cash(d[:-1], d[1:])
        series.append((f"{n}-year bond", "bonds", d, np.r_[np.nan, made]))
    rates = _rates(os.path.join(raw, RATES))
    series += [(k, "currencies", d, change(d, v)) for k in FLOATING for d, v in [rates[k]]]
    d, c = _gold(gold)
    series.append(("Gold", "gold", d, change(d, c) - np.r_[np.nan, cash(d[:-1], d[1:])]))

    return _panel(series, curve_day, curve)


def _panel(series, curve_day, curve) -> Markets:
    """Markets of (name, kind, open days, returns), each on its own days."""
    day = np.unique(np.concatenate([d for _, _, d, _ in series]))
    r, price = np.full((2, len(day), len(series)), np.nan)
    for j, (_, _, d, x) in enumerate(series):
        at = np.searchsorted(day, d)
        r[at, j] = x
        price[at[0]:at[-1] + 1, j] = np.cumprod(1 + np.nan_to_num(r[at[0]:at[-1] + 1, j]))
    curves = np.full((len(day), 6), np.nan)
    some = np.isin(curve_day, day)
    curves[np.searchsorted(day, curve_day[some])] = curve[some]
    return Markets(np.array([s[0] for s in series]), np.array([s[1] for s in series]), day, r, price, curves)


def load(root: str) -> Markets:
    raw, path = os.path.join(root, "markets", "raw"), os.path.join(root, "markets", "markets.npz")
    files = [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in sorted(os.scandir(raw), key=lambda f: f.name)]
    key = json.dumps([VERSION, files])
    if os.path.exists(path):
        with np.load(path) as z:
            if str(z["key"]) == key:
                return Markets(**{k: z[k] for k in Markets.__dataclass_fields__})
    m = build(raw)
    atomic_write(path, lambda f: np.savez_compressed(f, key=np.array(key), **vars(m)))
    return m


def with_coins(m: Markets, p) -> Markets:
    """`m` and the coins of the daily panel `p` (panel.DailyPanel) that had a perpetual by the end of January 2020: 11 names,
    chosen by nothing that came later. A coin trades every day; its return is the perpetual's less the funding a long pays."""
    series = []
    for j in range(len(m.name)):
        at = np.r_[np.argmax(np.isfinite(m.price[:, j])), np.flatnonzero(np.isfinite(m.r[:, j]))]
        series.append((str(m.name[j]), str(m.kind[j]), m.day[at], m.r[at, j]))
    for j, name in enumerate(p.symbols):
        at = np.flatnonzero(np.isfinite(p.close[:, j]))
        if len(at) and p.day[at[0]] < _ends(["2020-01-31"])[0]:
            paid = np.r_[0.0, np.cumsum(p.funding[:, j])]
            c = p.close[at, j]
            series.append((name, "coins", p.day[at], np.r_[np.nan, c[1:] / c[:-1] - 1 - (paid[at[1:]] - paid[at[:-1]])]))
    return _panel(series, m.day, m.curve)


def phases_of(m: Markets) -> tuple[np.ndarray, np.ndarray]:
    """(up [M], down [M]) for `phases.swings(m.price[:, j], up[j], down[j])`: 20% and 15% for stocks, as Lunde and Timmermann
    published. The others (ours): the same times their volatility over that of all US stocks on the days both were open, at
    most the 40% and 30% of phases.BIG. The volatility is that of the whole history: for dating afterwards, not for trading."""
    x, size = m.r[:, m.name.tolist().index("US stocks")], np.ones(len(m.name))
    for j in np.flatnonzero(m.kind != "stocks"):
        both = np.isfinite(x) & np.isfinite(m.r[:, j])
        size[j] = m.r[both, j].std() / x[both].std()
    return np.minimum(0.20 * size, 0.40), np.minimum(0.15 * size, 0.30)
