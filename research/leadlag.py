"""Lead-lag of BTC price changes between venues, from exchange trade timestamps (no local clock involved).

Last-trade price on a 100 ms grid -> log returns -> cross-correlation vs Binance USDT-M perp for lags
-1.5s..+1.5s. Positive lag = the venue moves AFTER Binance perp by that much.
"""
import gzip
import json

import warnings

import numpy as np

warnings.filterwarnings("ignore")

STEP = 100  # ms
MAXLAG = 15  # steps
SKIP = {"lbank", "dydx", "backpack", "coinbase", "whitebit", "htx"}  # unusable timestamps / stale prints


def grid(trades, t0, t1):
    ts = np.array([t[1] for t in trades], dtype=np.int64)
    px = np.array([t[2] for t in trades], dtype=float)
    o = np.argsort(ts, kind="stable")
    ts, px = ts[o], px[o]
    edges = np.arange(t0, t1, STEP)
    idx = np.searchsorted(ts, edges, side="right") - 1
    g = np.where(idx >= 0, px[np.clip(idx, 0, None)], np.nan)
    g[~(g > 0)] = np.nan
    return g


def main():
    raw = json.load(gzip.open("research/survey_raw.json.gz", "rt", encoding="utf-8"))
    ref_key = "binanceusdm|swap"
    ref = raw[ref_key]["trades"]
    t0 = max(min(t[1] for t in v["trades"]) for k, v in raw.items() if len(v["trades"]) >= 50 and k.split("|")[0] not in SKIP and v["symbol"].startswith("BTC/"))
    t1 = min(max(t[1] for t in v["trades"]) for k, v in raw.items() if len(v["trades"]) >= 50 and k.split("|")[0] not in SKIP and v["symbol"].startswith("BTC/"))
    gr = grid(ref, t0, t1)
    rr = np.diff(np.log(gr))
    out = []
    for k, v in raw.items():
        eid = k.split("|")[0]
        if k == ref_key or eid in SKIP or not v["symbol"].startswith("BTC/") or len(v["trades"]) < 100:
            continue
        g = grid(v["trades"], t0, t1)
        r = np.diff(np.log(g))
        ok = ~(np.isnan(r) | np.isnan(rr))
        best, bestc = None, 0.0
        cs = {}
        for lag in range(-MAXLAG, MAXLAG + 1):
            a = rr[max(0, -lag): len(rr) - max(0, lag)]
            b = r[max(0, lag): len(r) - max(0, -lag)]
            m = ~(np.isnan(a) | np.isnan(b))
            if m.sum() < 200 or a[m].std() == 0 or b[m].std() == 0:
                continue
            c = float(np.corrcoef(a[m], b[m])[0, 1])
            cs[lag] = c
            if c > bestc:
                best, bestc = lag, c
        if best is not None:
            out.append({"venue": k, "lag_ms": best * STEP, "corr": round(bestc, 3), "corr_lag0": round(cs.get(0, float("nan")), 3), "n": len(v["trades"])})
    out.sort(key=lambda x: x["lag_ms"])
    json.dump(out, open("research/leadlag.json", "w"), indent=1)
    for o in out:
        print(o)


main()
