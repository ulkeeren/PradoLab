"""python -m pradolab.activity --root E:\\tgdata [--exchange binance_futures] [--start 2026-10-07] [--end 2026-12-07]

Builds the activity report (TG-44) and saves it as ROOT/ml/activity/report-<exchange>.json for the UI's Activity page:
the calendar (intraday and weekly profile, funding event study, burst episodes), HAR forecasts of next-hour activity
and daily volatility, and Hawkes/ACD fits of the largest burst against a calm window. See the package modules for
the methods. binance_futures_hist (the Binance Vision backfill, top symbols only, since 2023) gives years of history
for the forecasts; the first run there builds the minute cache for every day, which takes hours.
"""
import argparse
import glob
import json
import math
import os
import time
import warnings

import numpy as np
import pyarrow.parquet as pq

from . import acd, data, har, hawkes, profile

MIN = 60_000
FUNDING, CONTROL = (0, 8, 16), (4, 12, 20)


def load_ts(root, exchange, symbol, t0, t1) -> np.ndarray:
    """Trade times (ms) of one symbol in [t0, t1), from the hour files."""
    out = []
    for h in range(t0 // 3_600_000, (t1 - 1) // 3_600_000 + 1):
        day = time.strftime("%Y-%m-%d", time.gmtime(h * 3600))
        for p in glob.glob(os.path.join(root, "trades", f"exchange={exchange}", f"date={day}",
                                        f"hour={h % 24:02d}", "*.parquet")):
            t = pq.read_table(p, columns=["symbol", "ts"], filters=[("symbol", "=", symbol)])
            ts = t["ts"].to_numpy()
            out.append(ts[(ts >= t0) & (ts < t1)])
    return np.sort(np.concatenate(out)) if out else np.array([], dtype=np.int64)


def fit_window(root, exchange, symbol, t0, t1, rng):
    """Hawkes (one decay, and several time scales at once) and ACD on one symbol's trades in [t0, t1)."""
    ts = load_ts(root, exchange, symbol, t0, t1)
    if len(ts) < 200:
        return None
    t = hawkes.jitter_ms(ts, rng)
    s0, s1 = t0 / 1000, t1 / 1000
    one = hawkes.fit(t, s0, s1)
    h = hawkes.fit_multi(t, s0, s1)
    res = hawkes.compensator_residuals_multi(t, h["mu"], h["alphas"], h["betas"], s0)
    a = acd.fit(np.diff(t))
    grid = np.arange(s0, s1, 1.0)
    lam = hawkes.intensity_multi(t, h["mu"], h["alphas"], h["betas"], grid)
    counts = np.bincount(((t - s0) // 1).astype(int).clip(0, len(grid) - 1), minlength=len(grid))
    return {"start": t0, "end": t1, "symbol": symbol, "n": int(len(t)), "hawkes": h, "ks": hawkes.ks_exp1(res),
            "hawkes_one_scale": one,
            "ks_one_scale": hawkes.ks_exp1(hawkes.compensator_residuals(t, one["mu"], one["alpha"], one["beta"], s0)),
            "ks_poisson": hawkes.ks_exp1(np.diff(t) * len(t) / (s1 - s0)),  # a constant-rate Poisson process
            "acd": a, "per_second": {"counts": counts.tolist(), "intensity": lam.tolist()}}


def rolling_branching(root, exchange, symbol, t0, t1, step_min, rng):
    """Branching ratio of 5-minute windows across [t0, t1): how self-exciting the market is minute by minute."""
    rows = []
    for a in range(t0, t1, step_min * MIN):
        ts = load_ts(root, exchange, symbol, a, a + step_min * MIN)
        if len(ts) < 200:
            rows.append({"start": a, "n": int(len(ts)), "branching": None, "mu": None, "branching_by_scale": None})
            continue
        h = hawkes.fit_multi(hawkes.jitter_ms(ts, rng), a / 1000, (a + step_min * MIN) / 1000)
        rows.append({"start": a, "n": int(len(ts)), "branching": h["branching"], "mu": h["mu"],
                     "branching_by_scale": h["branching_by_scale"]})
    return rows


def build(root, exchange, start=None, end=None, symbol="BTCUSDT", log=print) -> dict:
    rng = np.random.default_rng(7)
    m = data.minutes(root, exchange, start, end, log=log)
    if "ALL" not in m:
        raise SystemExit(f"no trades under {root} for {exchange}")
    mi, n, usd, _ = m["ALL"]
    t0, g = profile.grid(mi, n)
    rel = profile.relative(g)
    days = len(g) // profile.DAY
    rep = {"exchange": exchange, "t0": t0, "days": days, "minutes_recorded": int(np.isfinite(g).sum()),
           "symbol": symbol, "built": int(time.time() * 1000)}
    day = profile.intraday(rel)
    rep["intraday"] = {k: v.tolist() for k, v in day.items()}
    rep["weekly"] = profile.weekly(rel, t0).tolist()
    off, f_mean, f_n = profile.event_study(rel, t0, FUNDING)
    _, c_mean, c_n = profile.event_study(rel, t0, CONTROL)
    rep["funding"] = {"offsets": off.tolist(), "funding": f_mean.tolist(), "control": c_mean.tolist(),
                      "n_funding": f_n, "n_control": c_n}

    prices = None
    if symbol in m:
        smi, sn, susd, slast = m[symbol]
        prices = data.dense(smi, slast, t0, t0 + len(g) * MIN, fill=np.nan)
    eps, ratio = profile.bursts(g, t0, prices=prices)
    eps.sort(key=lambda e: -e["trades"])
    rep["bursts"] = eps[:200]
    rep["n_bursts"] = len(eps)
    rep["burst_start_minute"] = profile.start_minute_histogram(eps).tolist()

    # next-hour activity
    hours = g.reshape(-1, 60)
    per_hour = np.where(np.isfinite(hours).all(1), hours.sum(1), np.nan)
    how = (np.arange(len(per_hour)) + ((t0 // 86_400_000 + 3) % 7) * 24) % 168
    try:
        ha = har.hourly_activity(per_hour, how)
        s = ha.pop("series")
        rep["har_hourly"] = {**ha, "series": {k: (np.where(np.isfinite(v), v, None).tolist()
                                                  if isinstance(v, np.ndarray) else v) for k, v in s.items()}}
    except ValueError as e:
        rep["har_hourly"] = {"error": str(e)}

    # daily volatility per symbol
    rep["har_daily"] = {}
    for s, (smi, sn, susd, slast) in m.items():
        if s == "ALL":
            continue
        last = data.dense(smi, slast, t0, t0 + len(g) * MIN, fill=np.nan)
        rv = har.realized_variance(har.last_per_block(last, 5))
        try:
            d = har.daily_volatility(rv)
            ser = d.pop("series")
            d["series"] = {"target": np.where(np.isfinite(ser["target"]), ser["target"], None).tolist(),
                           "pred": np.where(np.isfinite(ser["pred"]), ser["pred"], None).tolist(),
                           "split": ser["split"]}
            d["ann_vol_pct"] = [None if not math.isfinite(v) else math.sqrt(v * 365) * 100 for v in rv]
            rep["har_daily"][s] = d
        except ValueError as e:
            rep["har_daily"][s] = {"error": str(e)}

    # Hawkes and ACD: the largest burst against the same clock time a day earlier
    if eps:
        b = eps[0]
        c = b["start"] // MIN * MIN
        log(f"activity: Hawkes on {symbol} around the largest burst ({time.strftime('%Y-%m-%d %H:%M', time.gmtime(c / 1000))} UTC)")
        rep["hawkes_burst"] = fit_window(root, exchange, symbol, c - 10 * MIN, c + 20 * MIN, rng)
        rep["hawkes_calm"] = fit_window(root, exchange, symbol, c - 10 * MIN - 86_400_000,
                                        c + 20 * MIN - 86_400_000, rng)
        rep["branching_timeline"] = rolling_branching(root, exchange, symbol, c - 120 * MIN, c + 120 * MIN, 5, rng)
    return rep


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def report_path(root, exchange):
    return os.path.join(root, "ml", "activity", f"report-{exchange}.json")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", required=True)
    p.add_argument("--exchange", default="binance_futures")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--symbol", default="BTCUSDT", help="symbol for prices, Hawkes and ACD")
    a = p.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # nan-medians of all-gap windows are expected
    rep = jsonable(build(a.root, a.exchange, a.start, a.end, a.symbol))
    path = report_path(a.root, a.exchange)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(rep, f)
    os.replace(path + ".tmp", path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
