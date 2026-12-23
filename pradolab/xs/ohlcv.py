"""Daily traded candles with volume, aligned to the daily panel (the panel itself only has mark closes).

`load(root, p)` returns {field: [T x N]} on the panel's rows and symbols, from Binance's public 1-day klines. Row t is
the candle that ENDED at day[t], so everything in row t is known at that midnight, like `p.close[t]`:
- `open`, `high`, `low`, `close`: traded prices (the panel's `close` is the mark: a few bps apart);
- `volume`: traded value in USDT; `trades`: number of trades; `taker_buy`: the part of `volume` bought by takers.
A day without trades (Binance keeps serving flat candles after a delisting) and a day without a candle are NaN.
The first call downloads about 30 MB once, slowly because the live recorder shares the line, and caches it next to
the panel in ROOT/xs/. shortcut: the cache is per date range and never extended; extend it once this runs daily.
"""
import json
import logging
import os
import time
from urllib.parse import quote

import numpy as np

from ..record.futures import REST, request_json
from .panel import DAY_MS

log = logging.getLogger("pradolab.xs")

FIELDS = {"open": 1, "high": 2, "low": 3, "close": 4, "volume": 7, "trades": 8, "taker_buy": 10}  # kline columns
LIMIT = 1500
PAUSE_S = 0.25


def fetch(symbol: str, day: np.ndarray, get=request_json, pause: float = PAUSE_S) -> np.ndarray:
    """[T x fields] of one symbol on the rows `day` (consecutive UTC midnights)."""
    out = np.full((len(day), len(FIELDS)), np.nan)
    start, end = int(day[0]) - DAY_MS, int(day[-1]) - 1
    while start < end:
        page = get(f"{REST}/fapi/v1/klines?symbol={quote(symbol)}&interval=1d&startTime={start}&endTime={end}&limit={LIMIT}")
        for k in page:
            i = (int(k[0]) + DAY_MS - int(day[0])) // DAY_MS
            if 0 <= i < len(day) and float(k[7]) > 0:
                out[i] = [float(k[c]) for c in FIELDS.values()]
        time.sleep(pause)
        if len(page) < LIMIT:
            break
        start = int(page[-1][0]) + DAY_MS
    return out


def load(root, p, get=request_json, progress=None) -> dict[str, np.ndarray]:
    path = os.path.join(root, "xs", f"ohlcv-{'-'.join(str(np.datetime64(int(d), 'ms').astype('datetime64[D]')) for d in p.day[[0, -1]])}.npz")
    if os.path.exists(path):
        z = np.load(path)
        col = {s: j for j, s in enumerate(z["symbols"].tolist())}
        if all(s in col for s in p.symbols):
            k = [col[s] for s in p.symbols]
            return {f: z[f][:, k] for f in FIELDS}
    x = np.full((len(p.day), len(p.symbols), len(FIELDS)), np.nan)
    failed = []
    for j, s in enumerate(p.symbols):
        try:
            x[:, j] = fetch(s, p.day, get)
        except Exception as e:  # request_json has retried already
            log.warning("no daily candles for %s: %r", s, e)
            failed.append(s)
        if progress:
            progress(j + 1, len(p.symbols), s)
    if len(failed) > 0.02 * len(p.symbols):
        raise RuntimeError(f"daily candles failed for {len(failed)} symbols, nothing saved: {failed[:10]}")
    out = {f: x[:, :, i] for i, f in enumerate(FIELDS)}
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, symbols=np.array(p.symbols), meta=json.dumps({"failed": failed}), **out)
    os.replace(tmp, path)
    return out
