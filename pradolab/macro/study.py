"""Crypto around scheduled macro announcements: an event study on the per-minute activity cache (TG-44).

For every announcement with a published time (FOMC, CPI, NFP, PCE, GDP, ECB, TCMB; BoJ has none and is studied at
its meeting's end, marked approximate) the minutes from -PRE to +POST are compared with the same clock minutes on
nearby days without any event ("control"): the same weekday class (Mon-Fri or weekend), up to N_CONTROL days within
+-SPAN days. US releases at 08:30 New York fall into an already busy hour, so "busier than an average minute" would
measure the clock, not the news; the control removes that.

Per kind and symbol:
- vol_curve: mean |1-minute log return| at each offset over the controls' mean at the same offset (1 = normal).
- windows: per event, the summed |return| (or USD volume) in a window over the median of its controls; median ratio
  across events and the share of events above their own controls.
- direction: the first 5 minutes' move, then whether minutes 5-60 continue it (same sign) or reverse it.
- duration: minutes until the 5-minute smoothed vol ratio first falls under 1.5 and under 1.2.
- examples: the largest first-5-minute BTC moves, and BTC's minute path around the largest event of each kind.

overlap(): do TG-44's burst starts and TG-47's lag episodes fall on these announcements more than chance says?
"""
import json
import os
import time

import numpy as np

from pradolab.activity import data as act
from pradolab.activity import profile

from . import store

MIN = act.MIN
DAY = 1440
PRE, POST = 60, 180
SPAN, N_CONTROL = 14, 10
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
WINDOWS = {"pre_30": (-30, 0), "first_5": (0, 5), "5_30": (5, 30), "30_60": (30, 60), "60_180": (60, 180)}
KINDS = ("FOMC", "CPI", "NFP", "PCE", "GDP", "ECB", "TCMB", "BOJ")


def announcements(rows) -> list[dict]:
    """One per (kind, time): the US data rows of one release (CPI m/m, core, y/y) share a time."""
    out = {}
    for r in rows:
        k = (r["kind"], r["ts"])
        if k not in out:
            out[k] = {"kind": r["kind"], "ts": r["ts"], "exact": r["exact"], "press_ts": r.get("press_ts"),
                      "titles": [], "rows": []}
        out[k]["titles"].append(r["title"])
        out[k]["rows"].append({c: r.get(c) for c in ("title", "previous", "actual", "unit")})
    return sorted(out.values(), key=lambda a: a["ts"])


def grids(m, t0, t1):
    """Per symbol: log price and USD volume on the minute grid; NaN where the market-wide count says no data."""
    mi, n, usd, _ = m["ALL"]
    total = act.dense(mi, n, t0, t1, fill=np.nan)
    gap = ~(total > 0)
    out = {"ALL": {"usd": np.where(gap, np.nan, act.dense(mi, usd, t0, t1))}}
    for s in SYMBOLS:
        if s not in m:
            continue
        smi, sn, susd, slast = m[s]
        last = act.dense(smi, slast, t0, t1, fill=np.nan)
        lp = np.log(last)
        r = np.full(len(lp), np.nan)
        r[1:] = lp[1:] - lp[:-1]
        out[s] = {"logp": lp, "ret": r, "usd": np.where(gap, np.nan, act.dense(smi, susd, t0, t1))}
    return out, total


def controls(center: int, busy: np.ndarray, n_minutes: int, day0: int) -> list[int]:
    """Same minute of day on nearby days of the same weekday class, nearest first, whose whole window is free of
    events (`busy` marks minutes within reach of any announcement) and inside the data. `day0`: the grid's first
    UTC day since the epoch (a Thursday, hence +3 for Monday = 0)."""
    wd = lambda i: (day0 + i // DAY + 3) % 7 < 5
    out = []
    for k in sorted(range(-SPAN, SPAN + 1), key=abs):
        c = center + k * DAY
        if k == 0 or c - PRE < 0 or c + POST > n_minutes or wd(c) != wd(center):
            continue
        if not busy[c - PRE:c + POST].any():
            out.append(c)
        if len(out) == N_CONTROL:
            break
    return out


def _ratio_windows(x, e, cs):
    """Per window: event value / median control value (x summed over the window)."""
    out = {}
    for w, (a, b) in WINDOWS.items():
        ev = np.nansum(x[e + a:e + b]) if np.isfinite(x[e + a:e + b]).all() else np.nan
        cv = [np.nansum(x[c + a:c + b]) for c in cs if np.isfinite(x[c + a:c + b]).all()]
        out[w] = ev / np.median(cv) if cv and np.median(cv) > 0 and np.isfinite(ev) else np.nan
    return out


def _summ(vals):
    v = np.array([x for x in vals if np.isfinite(x)])
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)), "share_above_1": float((v > 1).mean()),
            "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75))}


def _duration(curve):
    s = np.convolve(np.nan_to_num(curve[PRE:], nan=1.0), np.ones(5) / 5, mode="valid")
    first = lambda lvl: int(np.argmax(s < lvl)) if (s < lvl).any() else None
    return {"peak": float(np.nanmax(curve[PRE:PRE + 10])), "under_1_5": first(1.5), "under_1_2": first(1.2)}


def study_kind(evs, g, busy, t0, n_min) -> dict:
    out = {"n": 0, "symbols": {}, "volume": {}, "examples": []}
    cols = {s: {"vol": [], "ctl": [], "win": [], "uwin": [], "r5": [], "r5_60": [], "c5": []} for s in g if s != "ALL"}
    allv = []
    used = []
    for a in evs:
        e = int((a["ts"] - t0) // MIN)
        if e - PRE < 0 or e + POST > n_min:
            continue
        cs = controls(e, busy, n_min, t0 // 86_400_000)
        if len(cs) < 3 or not np.isfinite(g["BTCUSDT"]["logp"][e - 1:e + 60]).all():
            continue
        used.append(a)
        for s, c in cols.items():
            x = np.abs(g[s]["ret"])
            c["vol"].append(x[e - PRE:e + POST])
            c["ctl"].append(np.nanmean([x[k - PRE:k + POST] for k in cs], axis=0))
            c["win"].append(_ratio_windows(x, e, cs))
            c["uwin"].append(_ratio_windows(g[s]["usd"], e, cs))
            lp = g[s]["logp"]
            c["r5"].append(lp[e + 4] - lp[e - 1])
            c["r5_60"].append(lp[e + 59] - lp[e + 4])
            c["c5"].append(np.nanmedian([abs(lp[k + 4] - lp[k - 1]) for k in cs]))
        allv.append(_ratio_windows(g["ALL"]["usd"], e, cs))
    out["n"] = len(used)
    if not used:
        return out
    for s, c in cols.items():
        curve = np.nanmean(c["vol"], axis=0) / np.nanmean(c["ctl"], axis=0)
        r5, r5_60 = np.array(c["r5"]), np.array(c["r5_60"])
        ok = np.isfinite(r5) & np.isfinite(r5_60) & (r5 != 0)
        out["symbols"][s] = {
            "vol_curve": [None if not np.isfinite(v) else round(float(v), 3) for v in curve],
            "windows": {w: _summ([d[w] for d in c["win"]]) for w in WINDOWS},
            "volume": {w: _summ([d[w] for d in c["uwin"]]) for w in WINDOWS},
            "duration": _duration(curve),
            "direction": {
                "up_first_5": int((r5[ok] > 0).sum()), "down_first_5": int((r5[ok] < 0).sum()),
                "median_abs_first_5_pct": float(np.median(np.abs(r5[np.isfinite(r5)])) * 100),
                "control_median_abs_first_5_pct": float(np.nanmedian(c["c5"]) * 100),
                "continued_5_60": int((np.sign(r5_60[ok]) == np.sign(r5[ok])).sum()),
                "reversed_5_60": int((np.sign(r5_60[ok]) == -np.sign(r5[ok])).sum()),
                "corr_first5_next55": float(np.corrcoef(r5[ok], r5_60[ok])[0, 1]) if ok.sum() > 2 else None,
            },
        }
    out["volume"]["ALL"] = {w: _summ([d[w] for d in allv]) for w in WINDOWS}
    r5 = np.array(cols["BTCUSDT"]["r5"])
    order = np.argsort(-np.nan_to_num(np.abs(r5)))
    for i in order[:5]:
        a, e = used[i], int((used[i]["ts"] - t0) // MIN)
        lp = g["BTCUSDT"]["logp"]
        out["examples"].append({"ts": a["ts"], "titles": a["titles"], "rows": a["rows"],
                                "btc_first_5_pct": float(r5[i] * 100),
                                "btc_60_pct": float((lp[e + 59] - lp[e - 1]) * 100)})
    big, e = used[order[0]], int((used[order[0]]["ts"] - t0) // MIN)
    lp = g["BTCUSDT"]["logp"]
    out["example_path"] = {"ts": big["ts"], "titles": big["titles"], "offsets": [-30, 120],
                           "btc_pct": [None if not np.isfinite(v) else round(float(v), 4)
                                       for v in (lp[e - 30:e + 121] - lp[e - 1]) * 100]}
    out["events"] = [{"ts": a["ts"], "titles": a["titles"]} for a in used]
    return out


def mark_busy(anns, t0, n_min):
    busy = np.zeros(n_min, dtype=bool)
    for a in anns:
        e = int((a["ts"] - t0) // MIN)
        busy[max(0, e - 30):max(0, min(n_min, e + 120))] = True  # +-: a control window must not hold any event
    return busy


def overlap_bursts(anns, total, t0) -> dict:
    """TG-44: burst episodes (minutes over 3x the trailing 6-hour median trade count) and the announcements."""
    eps, _ = profile.bursts(total, t0)
    times = np.array(sorted({a["ts"] for a in anns if a["exact"]}))  # PCE and GDP often share the minute
    starts = np.array([e["start"] for e in eps])
    if not len(starts) or not len(times):
        return {"bursts": int(len(starts))}
    near = lambda t, lo, hi: bool(((times >= t + lo * MIN) & (times <= t + hi * MIN)).any())
    on_round = [s for s in starts if (s // MIN) % 30 == 0]
    hit = [s for s in starts if near(s, -3, 1)]  # the burst starts in the minute of a release or up to 3 later
    big = sorted(eps, key=lambda e: -e["trades"])[:100]
    minutes = (len(total) - np.isnan(total).sum())
    return {
        "bursts": int(len(starts)), "on_00_30": len(on_round),
        "on_00_30_at_release": sum(near(s, -3, 1) for s in on_round),
        "at_release": len(hit), "chance_at_release": float(len(starts) * len(times) * 5 / max(minutes, 1)),
        "releases": int(len(times)),
        "releases_with_burst": int(sum(((starts >= t) & (starts <= t + 3 * MIN)).any() for t in times)),
        "top100_at_release": sum(near(e["start"], -3, 1) for e in big),
    }


def overlap_lag(anns, log_dir) -> dict:
    """TG-47: recorder lag episodes (excess p99 > 500 ms; logs in Istanbul time) and the announcements."""
    from research import feed_health as fh  # the repo root is on sys.path under python -m
    rows, _ = fh.read_logs(log_dir)
    if not rows:
        return {"episodes": 0}
    t, rate, p50, p99, go, base, b, excess, ratio, eps = fh.episodes(rows)
    # the logs are in the machine's local time; timestamp() of a naive datetime reads it in that zone -> UTC
    starts = np.array([int(t[e[0]].timestamp() * 1000) for e in eps])
    lo, hi = int(t[go][0].timestamp() * 1000), int(t[go][-1].timestamp() * 1000)
    times = np.array(sorted({a["ts"] for a in anns if a["exact"] and lo <= a["ts"] <= hi}))
    hit = [s for s in starts if ((times >= s - 10 * MIN) & (times <= s + 2 * MIN)).any()]
    span_min = (hi - lo) / MIN
    return {"episodes": int(len(starts)), "releases": int(len(times)), "at_release": len(hit),
            "chance_at_release": float(len(starts) * len(times) * 12 / max(span_min, 1)),
            "from": lo, "to": hi, "burst_started": int(sum(ratio[e[0]] >= fh.BURST for e in eps)),
            "hits": [{"start": int(s), "kinds": [a["kind"] for a in anns
                                                 if a["exact"] and s - 10 * MIN <= a["ts"] <= s + 2 * MIN]}
                     for s in hit]}


def run(root, exchange="binance_futures_hist", start="2023-09-01", end=None, log=print) -> str:
    anns_all = announcements(store.load(root))
    if not anns_all:
        raise SystemExit(f"no events under {root}/macro (run: python -m pradolab.macro update)")
    m = act.minutes(root, exchange, start, end, log=log)
    if "ALL" not in m or "BTCUSDT" not in m:
        raise SystemExit(f"no minute data for {exchange}")
    t0 = int(m["ALL"][0].min()) // 86_400_000 * 86_400_000
    t1 = (int(m["ALL"][0].max()) // 86_400_000 + 1) * 86_400_000
    n_min = (t1 - t0) // MIN
    g, total = grids(m, t0, t1)
    anns = [a for a in anns_all if t0 <= a["ts"] < t1]
    busy = mark_busy(anns, t0, n_min)
    rep = {"exchange": exchange, "from": t0, "to": t1, "built": int(time.time() * 1000), "pre": PRE, "post": POST,
           "windows": WINDOWS, "kinds": {}}
    for k in KINDS:
        rep["kinds"][k] = study_kind([a for a in anns if a["kind"] == k], g, busy, t0, n_min)
        log(f"{k}: {rep['kinds'][k]['n']} events")
    rep["overlap_bursts"] = overlap_bursts(anns, total, t0)
    live = act.minutes(root, "binance_futures", log=log)
    if "ALL" in live:
        l0 = int(live["ALL"][0].min()) // 86_400_000 * 86_400_000
        _, lt = profile.grid(live["ALL"][0], live["ALL"][1], t0=l0)
        rep["overlap_bursts_live"] = overlap_bursts([a for a in anns_all if l0 <= a["ts"] < l0 + len(lt) * MIN],
                                                    lt, l0)
    rep["overlap_lag"] = overlap_lag(anns_all, os.path.join(root, "logs"))
    path = os.path.join(root, "macro", "study", f"study-{exchange}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    from pradolab.activity.__main__ import jsonable
    with open(path + ".tmp", "w") as f:
        json.dump(jsonable(rep), f)
    os.replace(path + ".tmp", path)
    return path
