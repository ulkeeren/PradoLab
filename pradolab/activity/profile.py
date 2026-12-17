"""The calendar part of activity: intraday and weekly pattern, funding-time event study, burst episodes.

Everything works on relative activity: a minute's trade count divided by its UTC day's median minute, so a busy week
and a quiet week share one scale (the level of activity drifts with the market; its shape repeats).

- profile: the median relative activity of each UTC minute of the day, and the mean of each hour of the week.
- event study: relative activity from -30 to +30 minutes around each funding settlement (00, 08, 16 UTC), against
  the same window around 04, 12, 20 UTC, so the funding effect is told apart from "the top of an hour".
- bursts: a minute is a burst minute when its count is more than `k` times the median of the previous `window`
  minutes. Consecutive burst minutes form one episode. A scheduled release (US CPI at 12:30 or 13:30 UTC, FOMC at
  18:00 or 19:00 UTC) starts on a round minute, so the minute-of-hour histogram of episode starts shows how many
  bursts the calendar could have announced.
"""
import numpy as np

MIN = 60_000
DAY = 1440


def grid(minute, trades, t0=None, t1=None):
    """Counts on a full UTC-day-aligned minute grid; NaN where the recorder has no data (the market is never silent
    for a whole minute, so a zero means a gap)."""
    t0 = (int(minute.min()) // 86_400_000 * 86_400_000) if t0 is None else t0
    t1 = (int(minute.max()) // 86_400_000 + 1) * 86_400_000 if t1 is None else t1
    g = np.full((t1 - t0) // MIN, np.nan)
    i = (minute - t0) // MIN
    k = (i >= 0) & (i < len(g)) & (trades > 0)
    g[i[k]] = trades[k]
    return t0, g


def relative(g):
    """Each minute over its UTC day's median minute (days with under half their minutes recorded are dropped)."""
    d = g.reshape(-1, DAY)
    ok = np.isfinite(d).sum(1) >= DAY // 2
    med = np.full(len(d), np.nan)
    med[ok] = np.nanmedian(d[ok], axis=1)
    return (d / med[:, None]).ravel()


def intraday(rel):
    """Median relative activity of each UTC minute of the day (1440) and its 25/75% band."""
    d = rel.reshape(-1, DAY)
    return {"median": np.nanmedian(d, 0), "q25": np.nanpercentile(d, 25, 0), "q75": np.nanpercentile(d, 75, 0)}


def weekly(rel, t0):
    """Mean relative activity of each hour of the week, Monday 00 UTC first (168)."""
    h = np.nanmean(rel.reshape(-1, 60), 1)
    dow0 = (t0 // 86_400_000 + 3) % 7  # 1970-01-01 was a Thursday: Monday = 0
    how = (np.arange(len(h)) + dow0 * 24) % 168
    out = np.full(168, np.nan)
    for k in range(168):
        v = h[how == k]
        if np.isfinite(v).any():
            out[k] = np.nanmean(v)
    return out


def event_study(rel, t0, hours, half=30, base=(-60, -31)):
    """Mean relative activity from -half to +half minutes around every day's `hours` (UTC), each event scaled by its
    own baseline window so a busy day does not dominate. Returns (offsets, mean, n_events)."""
    off = np.arange(-half, half + 1)
    rows = []
    for day in range(len(rel) // DAY):
        for h in hours:
            c = day * DAY + h * 60
            if c + base[0] < 0 or c + half >= len(rel):
                continue
            b = np.nanmedian(rel[c + base[0]:c + base[1] + 1])
            w = rel[c + off]
            if np.isfinite(b) and b > 0 and np.isfinite(w).all():
                rows.append(w / b)
    if not rows:
        return off, np.full(len(off), np.nan), 0
    return off, np.mean(rows, 0), len(rows)


def bursts(g, t0, k=3.0, window=360, min_ratio_minutes=1, prices=None):
    """Burst episodes: minutes over k x the trailing `window`-minute median, merged when consecutive.
    Each: start (epoch ms), minutes, peak ratio, peak count, total trades, and the price move over it if `prices`
    (last price per minute on the same grid) is given."""
    n = len(g)
    med = np.full(n, np.nan)
    # trailing median on a strided view; a few hundred thousand minutes, fine in memory
    if n > window:
        from numpy.lib.stride_tricks import sliding_window_view
        w = sliding_window_view(g, window)[:-1]
        for a in range(0, len(w), 50_000):  # in chunks: three years at once needs ~5 GB (1.7M x 360 copies)
            med[window + a:window + a + 50_000] = np.nanmedian(w[a:a + 50_000], axis=1)
    ratio = g / med
    hot = np.nan_to_num(ratio, nan=0.0) > k
    out = []
    i = 0
    while i < n:
        if not hot[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and hot[j + 1]:
            j += 1
        if j - i + 1 >= min_ratio_minutes:
            e = {"start": t0 + i * MIN, "minutes": j - i + 1, "peak_ratio": float(np.nanmax(ratio[i:j + 1])),
                 "peak_trades": float(np.nanmax(g[i:j + 1])), "trades": float(np.nansum(g[i:j + 1]))}
            if prices is not None:
                p0 = prices[i - 1] if i > 0 else np.nan
                p1 = prices[j]
                e["move_pct"] = float((p1 / p0 - 1) * 100) if np.isfinite(p0) and np.isfinite(p1) else None
            out.append(e)
        i = j + 1
    return out, ratio


def start_minute_histogram(episodes):
    """How many episodes started at each minute of the hour (60)."""
    h = np.zeros(60, dtype=int)
    for e in episodes:
        h[(e["start"] // MIN) % 60] += 1
    return h
