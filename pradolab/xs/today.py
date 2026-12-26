"""The lab's whole daily world up to today: what the strategies of classics, learned, positioning, alloc and strategies
read, from 2020 to the last closed UTC day, so that their LAST row is today's decision (TG-80).

`world(root, now_ms) -> (p, ctx)`: the DailyPanel and the context `__main__.setup` builds for `learned`, without
"intraday". Call it from 00:05 UTC on: the settlement of midnight has to be published. Every later call of the same day
gives the same world. A second process that calls it waits for the first one.

The past is the newest stored panel with its candles and sessions. Its last row is made again, since the funding of that
day was not complete when it was built. Everything from there on comes from Binance's public REST API into
ROOT/xs/today/, a folder laid out like the data root, so `panel.build`, `ohlcv.load`, `positioning.load` and
`sessions.split` make the new rows with the code that made the old ones. A day already there is not fetched again.

Fetched coins: everyone in the universe since `KEEP` days before the stored end, and BTC and ETH. The other columns are
NaN from the stored end on, their funding too: no rule may hold them, and a coin that enters the universe gets its
missing days that morning. Hourly marks are enough for the days before it entered (an hour's close is the close of its
last minute); the sessions need minutes.

What a decision at 00:05 cannot know, and how the backtest treats it:
- `fill` of the last row (01:00) and its `funding` (paid until tomorrow 01:00) are NaN, not 0. A rule that needed them
  would look ahead; funding is read one row late everywhere.
- The funding of the row before lacks the settlement of 01:00, which only the coins that pay every hour or two have. The
  backtest includes it; tomorrow this row has it as well.
- `fresh` of the last row: a candle at midnight and the status TRADING. The backtest also wants a price at 01:00.
- `ctx["outside"]` is read as stored: a value counts from day D + 2 (the dollar D + 8), so `outside.update` of the day
  before is enough. A source that was not updated is carried for up to 14 days, as in the backtest, with a warning here.
- Open interest and the long/short ratios: Binance keeps 5-minute values for 30 days only. They equal the daily files
  of data.binance.vision to the 4 decimals REST gives, but a taker ratio stamped T there is stamped T + 5 minutes in the
  files. Days nobody fetched in time stay NaN: no data, no position.

A delisted coin ends at its delivery time. The stored marks run on until the end of that month, so the backtest holds
such a coin a few days longer than anybody could.

A coin whose marks cannot be fetched is out of the universe today and its price is carried, as over a gap in the stored
marks. When that hits BTCUSDT, or over 20% of the fetched coins or of today's universe, `world` raises, as `live.py`.
"""
import glob
import json
import logging
import os
import time
from types import SimpleNamespace
from urllib.parse import quote

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..record import futures, metrics
from ..record.backfill import meta_path
from ..record.futures import MINUTE_MS, REST, request_json
from . import lab, ohlcv, outside, positioning
from . import sectors as sec
from .classics import calendar
from .learned import sessions
from .live import MARKET, MAX_FAILED, PAUSE_S, _universes
from .panel import DAY_MS, EXCHANGE, FRESH_MS, DailyPanel, _month, build, read_mark

log = logging.getLogger("pradolab.xs")

KEEP = 35  # days: models learn from outcomes of up to 28 days, also of a coin that has just left the universe
WEEK = 7 * DAY_MS  # the longest window of the session features
HOUR_MS = 60 * MINUTE_MS
SETTLED = 5 * MINUTE_MS  # after midnight; a decision sees no later settlement
STEP = positioning.STEP
RATIOS = {"topLongShortPositionRatio": ("longShortRatio", "top_positions", 0),
          "globalLongShortAccountRatio": ("longShortRatio", "all_accounts", 0),
          "takerlongshortRatio": ("buySellRatio", "taker_ratio", STEP),  # what to add for the stamp of the files
          "openInterestHist": ("sumOpenInterest", "oi", 0)}
FIELDS = ("close", "fill", "fresh", "funding", "universe")


def _stored(root, smap) -> DailyPanel:
    found = glob.glob(os.path.join(glob.escape(os.path.join(root, "xs")), f"panel-2020-01-01-*-top50-map{smap['version']}.npz"))
    if not found:
        raise FileNotFoundError(f"no panel of map version {smap['version']} under {root}/xs (run: python -m pradolab.xs panel)")
    return DailyPanel.load(max(found))


def _marks(cache, s: str, start: int, end: int, minutes_from: int, get):
    """Append the coin's marks of [start, end) that the cache lacks: minutes from `minutes_from` on, hours before."""
    have = read_mark(cache, s)
    if have is not None and len(have[0]):
        start = max(start, int(have[0][-1]) + MINUTE_MS)
    minutes, rows = min(max(start, minutes_from), end), []
    for t in range(start, minutes, 1500 * HOUR_MS):
        page = get(f"{REST}/fapi/v1/markPriceKlines?symbol={quote(s)}&interval=1h&startTime={t}"
                   f"&endTime={min(t + 1500 * HOUR_MS, minutes) - 1}&limit=1500")
        rows += [(int(k[0]) + HOUR_MS - MINUTE_MS, *[float(k[4])] * 4) for k in page]
        time.sleep(PAUSE_S)
    if minutes < end:
        rows += futures.fetch_mark(s, minutes, end, get, PAUSE_S)
    if rows:
        futures.store_mark(cache, EXCHANGE, s, rows)


def _funding(cache, first: int, last: int, get):
    """Every settlement from the midnight `first` to just after the midnight `last`."""
    seen = futures.funding_coverage(cache, EXCHANGE)
    if seen is None or seen[1] < last:
        start = first if seen is None else max(first, seen[1] - DAY_MS // 3)
        for t in range(start, last + SETTLED, DAY_MS):  # day by day: a lost connection keeps the days before it
            futures.store_funding(cache, EXCHANGE, futures.fetch_funding(t, min(t + DAY_MS, last + SETTLED), get))
    if not futures.load_funding(cache, EXCHANGE, [MARKET], last - MINUTE_MS, last + SETTLED):
        raise RuntimeError("the funding of midnight is not published yet, try again in a few minutes")


def _positions(root, cache, p, get) -> dict:
    """`positioning.load` of the stored files, and of the REST endpoints for the days after them."""
    out, last, after = positioning.load(root, p), int(p.day[-1]), {}
    for s in positioning.SYMBOLS:
        end = pq.read_table(metrics.path(root, s), columns=["ts"])["ts"].to_numpy()[-1]
        after[s] = p.day - STEP > end  # a row is complete with the snapshot 5 minutes before it
        path, found = metrics.path(cache, s), {}
        try:
            if after[s].any():
                start = max(int(p.day[after[s]][0]) - DAY_MS - STEP, last - 29 * DAY_MS)  # older ones are gone
                if os.path.exists(path) and len(ts := pq.read_table(path, columns=["ts"])["ts"].to_numpy()):
                    start = max(start, int(ts[-1]) - HOUR_MS)  # again the last hour: the taker ratio comes later
                for t in range(start, last, 500 * STEP):
                    until = min(t + 500 * STEP, last)
                    for name, (key, column, late) in RATIOS.items():
                        for x in get(f"{REST}/futures/data/{name}?symbol={s}&period=5m&startTime={t - late}"
                                     f"&endTime={until - late - 1}&limit=500"):
                            found.setdefault(int(x["timestamp"]) + late, {})[column] = float(x[key])
                        time.sleep(PAUSE_S)
        except Exception:  # the rules on it stay flat today; the next call asks again
            log.exception("no open interest and long/short ratios for %s today", s)
            found = {}
        new = pa.Table.from_pylist([{"ts": t, **found[t]} for t in sorted(found)], schema=metrics.SCHEMA)
        futures._merge(path, new, ["ts"], metrics.SCHEMA)
    new = positioning.load(cache, p)
    for c in out:
        for s, rows in after.items():
            j = p.symbols.index(s)
            out[c][rows, j] = new[c][rows, j]
    return out


def _sessions(root, p) -> dict:
    """`sessions.split` of every column of `p` from the marks under `root`; not cached, a late mark would never enter."""
    edges = sessions.bounds(p.day)
    out = {f: np.full((3, *p.close.shape), np.nan, dtype=np.float32) for f in ("ret", "vol")}
    for j, s in enumerate(p.symbols):
        m = read_mark(root, s)
        if m is not None and len(m[0]):
            out["ret"][:, :, j], out["vol"][:, :, j] = sessions.split(*m, edges)
    return out


def _outside(root, last: int) -> dict:
    out, today = outside.load(root), np.datetime64(last, "ms").astype("datetime64[D]")
    for name in outside.NAMES:
        end = max((max(x) for x in out.get(name, {}).values() if x), default="never")
        if end == "never" or np.datetime64(end) < today - outside.DEFAULT_LAG:
            log.warning("outside data %s end on %s: the last values are carried, run outside.update", name, end)
    for kind in outside.NEWS:
        if not any(k == kind and t > last for t, k in out.get("releases", ())):
            log.warning("the calendar has no %s after today, run python -m pradolab.macro update", kind)
    return out


def world(root, now_ms: int, get=request_json) -> tuple[DailyPanel, dict]:
    """`_world`, by one process at a time: all write the same files."""
    from .deskrun import lock
    while (held := lock(root, "xs/today/world.lock")) is None:
        time.sleep(5)
    with held:
        return _world(root, now_ms, get)


def _world(root, now_ms: int, get) -> tuple[DailyPanel, dict]:
    """The panel up to the last UTC midnight <= now_ms and its context (see the module doc). Raises when the data are too
    broken to trade on. Writes under ROOT/xs/today/ only, except for the archive list that `live.py` keeps up to date."""
    cache, smap = os.path.join(root, "xs", "today"), sec.load()
    os.makedirs(os.path.join(cache, "xs"), exist_ok=True)  # ohlcv.load saves there
    old = _stored(root, smap)
    last = int(now_ms // DAY_MS * DAY_MS)
    first = min(int(old.day[-1]), last - DAY_MS)
    day = np.arange(first, last + 1, DAY_MS, dtype=np.int64)  # the rows made here
    months = _universes(root, _month(last), smap)
    newest = max(months)
    members = [set(months.get(min(_month(d), newest), ())) for d in day]
    since = _month(first - KEEP * DAY_MS)
    wanted = sorted({MARKET, *positioning.SYMBOLS}.union(*members, *(v for m, v in months.items() if since <= m <= _month(last))))
    with open(meta_path(root, "backfill-inventory.json"), encoding="utf-8") as f:
        inventory = json.load(f)

    # fetch
    listed = {s["symbol"]: s for s in get(f"{REST}/fapi/v1/exchangeInfo")["symbols"]}
    trading, failed = {s for s, x in listed.items() if x["status"] == "TRADING"}, set()

    def fail(s, why):
        log.warning("%s left out today: %s", s, why)
        failed.add(s)
        if s == MARKET or any(len(failed.intersection(g)) > MAX_FAILED * len(g) for g in (wanted, members[-1])):
            raise RuntimeError(f"no usable prices for {len(failed)} of {len(wanted)} symbols, e.g. {sorted(failed)[:5]}")

    for s in sorted(wanted, key=lambda s: s != MARKET):  # BTC first: without it there is no point in the rest
        inside = [int(d) for d, m in zip(day, members) if s in m]
        end = min(last, int(listed.get(s, {}).get("deliveryDate", 0)))
        try:
            _marks(cache, s, first - DAY_MS - HOUR_MS, end, inside[0] - WEEK if inside else end, get)
            have = read_mark(cache, s)
        except Exception as e:  # request_json has retried already; one coin must not stop the others
            fail(s, repr(e))
        else:
            if s in trading and (have is None or not len(have[0]) or last - have[0][-1] > FRESH_MS):
                fail(s, "no mark at midnight")
    _funding(cache, first, last, get)

    # the new rows: the closed days as `build` makes them, and today, whose fill and funding do not exist yet
    args = {"smap": smap, "inventory": inventory, "extra": wanted}
    closed, today = build(cache, first, last, **args), build(cache, last, last + 1, lag_min=0, **args)
    today.fill[:], today.funding[:] = np.nan, np.nan
    today.fresh &= [s in trading for s in today.symbols]

    # stored and new days side by side
    symbols = sorted({*old.symbols, *closed.symbols, *today.symbols})
    n, col = int(np.searchsorted(old.day, first)), {s: j for j, s in enumerate(symbols)}
    full, sector = np.r_[old.day[:n], day], sec.sector_of(symbols, smap)
    shape = (len(full), len(symbols))

    def lay(out, q, values):
        """Put `values` [... x T x N] of the panel `q` in their place; of the stored one only the rows before `first`."""
        t, rows = np.searchsorted(full, q.day[0]), n if q is old else len(q.day)
        out[..., t:t + rows, [col[s] for s in q.symbols]] = values[..., :rows, :]

    parts = [(old, root)]
    if new := [s for s in symbols if s not in set(old.symbols)]:  # entered the universe after the stored panel
        past = build(root, int(old.day[0]), first, smap=smap, extra=new,
                     inventory={s: inventory[s] for s in new if s in inventory})
        past.universe[:] = False  # it ranked only these; a coin that ever was a member has a column in the stored panel
        parts += [(past, root)] if past.symbols else []
    x = {f: np.zeros(shape, bool) if f in ("fresh", "universe") else np.full(shape, np.nan) for f in FIELDS}
    x["funding"][:n] = 0.0  # as `build` has it before a listing
    for q in (*(q for q, _ in parts), closed, today):
        for f in FIELDS:
            lay(x[f], q, getattr(q, f))
    x["universe"][n:] = [[s in m for s in symbols] for m in members]
    x["universe"] &= x["fresh"] & np.array([s != sec.OTHER for s in sector])
    p = DailyPanel(full, symbols, sector, **x, hole=np.r_[old.hole[:n], closed.hole, today.hole], meta=old.meta)
    if not p.fresh[-1, col[MARKET]]:
        raise RuntimeError(f"{MARKET} does not trade")

    fetched = [s for s in closed.symbols if s in wanted and s not in failed]
    parts.append((SimpleNamespace(day=day, symbols=fetched, close=np.empty((len(day), len(fetched)))), cache))
    candles = {f: np.full(shape, np.nan) for f in ohlcv.FIELDS}
    parted = {f: np.full((3, *shape), np.nan, dtype=np.float32) for f in ("ret", "vol")}
    for q, where in parts:
        for f, v in ohlcv.load(root if q is old else cache, q, get).items():
            lay(candles[f], q, v)
        for f, v in (sessions.load if q is old else _sessions)(where, q).items():
            lay(parted[f], q, v)
    return p, lab.context(p) | {"ohlcv": candles, "sessions": parted, "metrics": _positions(root, cache, p, get),
                                "fomc": calendar.fomc_days(root), "outside": _outside(root, last), "root": root}
