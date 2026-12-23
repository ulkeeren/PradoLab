"""The daily panel up to today from Binance's public REST API, for the paper runner (TG-58).

`panel.build` reads the stored 1-minute marks, which are not refreshed daily. `live_panel` gives the same DailyPanel
from daily mark candles; the caller runs the strategies on it once a day after 00:00 UTC and trades the LAST row.

- `close[t]` is the close of the 1-day mark candle that ends at day[t], the price `build` takes from the last minute
  candle of that day. The candle still in progress is never used.
- `fill` is a copy of `close` and `funding` is 0: no strategy reads them for the last row, and the paper accounts book
  their own fills and funding. Do not run `lab.evaluate` on this panel.
- `fresh`: the coin has a candle that day and its mark moved. Binance keeps serving candles frozen at the settlement
  price for a delisted coin, so a candle alone does not mean it trades. On the last row it must also be TRADING.
- Columns: every coin of the window's monthly universes (residuals of past rows need that day's cross-section) and
  BTCUSDT. Coins missing from the sector map take their place in the ranking, as in `build`, and are then left out.
- A coin whose request fails, or that is TRADING but has no candle for the last day, has a NaN last close and is out of
  the universe. When that hits BTCUSDT, or over 20% of the columns or of the current universe, `live_panel` raises.

Month turnover: the universe of a month needs the Vision archive list of the month before, which appears a few days
late and not at once. Until that month is listed for nearly as many symbols as the one before it, the newest complete
universe stays in use, and the list is refreshed at most once per UTC day.
"""
import json
import logging
import time
from collections import Counter
from urllib.parse import quote

import numpy as np

from ..record.backfill import Gate, PauseRule, Stopped, Throttle, inventory, meta_path
from ..record.futures import REST, request_json
from . import sectors as sec
from .panel import DAY_MS, EXCHANGE, QUOTE, DailyPanel, _month, monthly_universe

log = logging.getLogger("pradolab.xs")

MARKET = "BTCUSDT"
TOP, TRAILING = 50, 3
MAX_FAILED = 0.2
PUBLISHED = 0.97  # a finished month has always listed at least 98% as many symbols as the month before (2020-2026)
PAUSE_S = 0.2  # between requests: the live recorder shares this line
MAX_WAIT_S = 600  # how long a refresh waits for a struggling recorder before it gives up for the day

_tried: dict[str, int] = {}  # root -> UTC day of the last inventory refresh, failed ones included


def _refresh(root) -> dict:
    until = time.monotonic() + MAX_WAIT_S

    def wait(s):  # Gate waits for the recorder without a limit; trading must not
        if time.monotonic() > until:
            raise Stopped(f"the recorder has needed the line for {MAX_WAIT_S} s")
        time.sleep(s)

    # its own stop file: backfill.stop stays behind after a stopped backfill and would block every refresh
    gate = Gate(root, Throttle(1e6), PauseRule(), meta_path(root, "xs-live.stop"), min_free=0, sleep=wait)
    return inventory(root, gate, max_age_h=time.time() % 86_400 / 3600)  # a list from today is not fetched again


def _universes(root, month: str, smap: dict) -> dict[str, list]:
    """{"YYYY-MM": symbols} from the cached inventory, refreshed when it does not cover `month` yet."""
    def rank(inv):
        listed = Counter(m for v in inv.values() for m in v)
        *_, prev, last = sorted(listed)
        if listed[last] < PUBLISHED * listed[prev]:
            inv = {s: {m: b for m, b in v.items() if m != last} for s, v in inv.items()}
        sector = {s: sec.sector_of([s], smap)[0] for s in inv if s.endswith(QUOTE)}
        months = monthly_universe(inv, sector, TOP, TRAILING, smap["excluded"])
        return {m: [s for s in ss if sector[s] != sec.OTHER] for m, ss in months.items()}

    with open(meta_path(root, "backfill-inventory.json"), encoding="utf-8") as f:
        months = rank(json.load(f))
    today = int(time.time() // 86_400)
    if max(months) < month and _tried.get(str(root)) != today:
        _tried[str(root)] = today
        try:
            months = rank(_refresh(root))
        except Exception:  # an older universe is still tradable, so nothing here may stop the day's run
            log.exception("could not refresh the archive list, next try tomorrow")
    if max(months) < month:
        log.warning("the archives before %s are not all published yet: still on the universe of %s", month, max(months))
    return months


def live_panel(root, now_ms: int, *, days: int = 400, get=request_json) -> DailyPanel:
    """The panel of the `days` UTC midnights up to the last one <= now_ms (see the module doc). Raises when the data is
    too broken to trade on. `root` is only read, except for the inventory cache."""
    smap = sec.load()
    day = now_ms // DAY_MS * DAY_MS - np.arange(days - 1, -1, -1, dtype=np.int64) * DAY_MS
    months = _universes(root, _month(day[-1]), smap)
    newest = max(months)
    members = [months.get(min(_month(d), newest), []) for d in day]
    symbols = sorted({MARKET}.union(*members))
    trading = {s["symbol"] for s in get(f"{REST}/fapi/v1/exchangeInfo")["symbols"] if s["status"] == "TRADING"}
    col = {s: j for j, s in enumerate(symbols)}
    t, n = len(day), len(symbols)
    close, fresh, universe = np.full((t, n), np.nan), np.zeros((t, n), dtype=bool), np.zeros((t, n), dtype=bool)
    failed = set()

    def fail(s, why):
        log.warning("%s left out today: %s", s, why)
        failed.add(s)
        if s == MARKET or any(len(failed.intersection(g)) > MAX_FAILED * len(g) for g in (symbols, members[-1])):
            raise RuntimeError(f"live panel: no usable prices for {len(failed)} of {n} symbols, e.g. {sorted(failed)[:5]}")

    for s in sorted(symbols, key=lambda s: s != MARKET):  # BTC first: without it there is no point in the rest
        j = col[s]
        try:
            page = get(f"{REST}/fapi/v1/markPriceKlines?symbol={quote(s)}&interval=1d&startTime={day[0] - DAY_MS}"
                       f"&endTime={day[-1] - 1}&limit={days}")
            for k in page:
                i = (int(k[0]) + DAY_MS - day[0]) // DAY_MS  # the row of the midnight this candle ends at
                if 0 <= i < t:
                    close[i, j], fresh[i, j] = float(k[4]), float(k[2]) > float(k[3])
        except Exception as e:  # request_json has retried already; one coin must not stop the others
            fail(s, repr(e))
        else:
            if s in trading and np.isnan(close[-1, j]):
                fail(s, "no candle for the last day")
        time.sleep(PAUSE_S)
    fresh[-1] &= [s in trading for s in symbols]
    for i, m in enumerate(members):
        universe[i, [col[s] for s in m]] = True
    universe &= fresh
    meta = {"map_version": smap["version"], "top": TOP, "trailing": TRAILING, "lag_min": 0,
            "excluded": smap["excluded"], "exchange": EXCHANGE}
    return DailyPanel(day, symbols, sec.sector_of(symbols, smap), close, close.copy(), fresh, np.zeros((t, n)),
                      universe, np.zeros(t, dtype=bool), meta)
