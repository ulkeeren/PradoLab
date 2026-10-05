"""Merge survey runs, sanity-check volumes against measured trade notional, tier the exchanges."""
import gzip
import json
import sys

RUNS = [("research/survey.json", "research/survey_raw.json.gz"), ("research/survey2.json", "research/survey2_raw.json.gz")]


def load():
    ex, raw, pairs = {}, {}, []
    for j, r in RUNS:
        try:
            d = json.load(open(j, encoding="utf-8"))
            raw.update(json.load(gzip.open(r, "rt", encoding="utf-8")))
        except FileNotFoundError:
            continue
        for row in d["exchanges"]:
            if row["ok"] or row["id"] not in ex:
                ex[row["id"]] = row
        pairs += d.get("pairs", [])
    return ex, raw, pairs


def measured_btc_usd_per_day(raw, key, seconds):
    t = raw.get(key)
    if not t or not t["trades"]:
        return None
    return sum(x[2] * x[3] for x in t["trades"]) / seconds * 86400


def main():
    ex, raw, pairs = load()
    secs = {"survey": 240}
    out = []
    for eid, r in sorted(ex.items()):
        row = {"id": eid, "ok": r["ok"], "error": r.get("error")}
        if r["ok"]:
            v = r["volume"]
            row["reported_spot_usd"] = v["spot_usd"]
            row["reported_swap_usd"] = v["swap_usd"]
            feeds = []
            for kind in ("spot", "swap"):
                f = r.get(f"{kind}_feed")
                if not f:
                    continue
                dur = 240 if (eid + "|" + kind) in raw and r is ex[eid] and eid not in ("mexc", "hyperliquid", "phemex", "poloniex", "coinone", "bitrue") else 120
                meas = measured_btc_usd_per_day(raw, f"{eid}|{kind}", dur)
                rep = v.get("btc_spot_usd" if kind == "spot" else "btc_swap_usd")
                p50, cal = f.get("p50"), f.get("calibrated")
                lag_ok = bool(cal and p50 is not None and 0 <= p50 <= 3000)
                feeds.append({"kind": kind, "symbol": f["symbol"], "tps": f["trades_per_s"], "n": f["n"],
                              "p50": p50 if lag_ok else None, "p99": f.get("p99") if lag_ok else None,
                              "jitter": f.get("jitter_ms"), "lag_ok": lag_ok,
                              "reported_btc_usd": rep, "measured_btc_usd_day": meas,
                              "ratio": (meas / rep) if (meas and rep) else None, "error": f.get("error")})
            row["feeds"] = feeds
        out.append(row)
    json.dump({"venues": out, "pairs": pairs}, open("research/survey_clean.json", "w", encoding="utf-8"), indent=1)
    for row in out:
        for f in row.get("feeds", []):
            if f["n"] > 20:
                print(f'{row["id"]:14}{f["kind"]:5} tps={f["tps"]:6} p50={f["p50"]} p99={f["p99"]} jit={f["jitter"]} rep={((f["reported_btc_usd"] or 0)/1e9):.2f}B meas={((f["measured_btc_usd_day"] or 0)/1e9):.2f}B ratio={f["ratio"] and round(f["ratio"],2)}')


main()
