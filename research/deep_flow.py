r"""Order flow at ten levels of the book: how far ahead does it see, how much is that in basis points, and can it tell WHEN to send an order? (TG-97, paper 20)

    python -m research.deep_flow --root E:\tgdata --out E:\tgdata\xs\runs\deepflow-tg97 --cache FOLDER
    needs: the order book record of TG-75 (20 levels, twice a second). FOLDER keeps a small extract of it: the record is read once, file by file, with pauses.

Kolm, Turiel, Westray 2023, "Deep order flow imbalance" (Mathematical Finance 33): on 115 Nasdaq stocks networks fed with what was added to and taken from each of
ten levels (order flow, `activity/moves.py`) forecast mid price moves better than networks fed with the book itself, out to about two average price changes.
No legal copy was found: this rests on its abstract and on two open papers that describe and use its set-up (arXiv 2211.13777, 2112.13213).
Ours: INSTRUMENTS (two coins with a fine price step, one with a coarse one, gold, oil, Nasdaq 100), DAYS; the first day only teaches, each later day is forecast by
models that learned from the days before it. Every event is not recorded, only what changed between two snapshots half a second apart.
Inputs: order flow imbalance of each level over the last 0.5, 2, 10 and 60 s in units of the usual depth; `all` adds the imbalance of the queues, the spread and the
last returns. Models: the line and XGBoost of xs/sampled.py, one per instrument and horizon. Target: the mid price's move over HORIZONS, in bps.
Fixed before the first run:
- Forecast, no verdict: R2 out of sample against "no move", for the best level alone, ten levels, all inputs; the size of the forecasts; what the strongest 1% and
  0.1% of them really brought, against 14 bps for a round trip at the market.
- `send`, 4 trials: an order that must go out within 60 s anyway, one to buy and one to sell every minute. At once, or wait as long as the forecast (line or XGBoost,
  over 10 or 60 s) says the price will come our way, at the latest at 60 s. An order decided on a snapshot pays the other side's best price of the NEXT one. Saved:
  the price against that of sending at once, bps; the fee is the same.
  A trial passes if it saves more than nothing with p < 5% after Holm over the 4 (hours as the unit, stationary bootstrap), on every test day, and more than the same
  rule with the forecasts of an hour earlier (p < 5%), which waits as much and knows nothing.
- Counted nowhere: waiting 60 s always; waiting for a spread not above its median of the last ten minutes, which needs no model.
"""
import argparse
import glob
import json
import logging
import os
import time

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pradolab.activity.moves import flow_imbalance
from pradolab.backtest.compare import paired
from pradolab.backtest.data import DAY_MS, HOUR_MS
from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import sampled
from research.chain_models import holm

log = logging.getLogger("pradolab.deepflow")

INSTRUMENTS, DAYS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XAUUSDT", "BZUSDT", "QQQUSDT"), ("2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31")
LEVELS, WINDOWS, HORIZONS = 10, (1, 4, 20, 120), (0.5, 1, 2, 5, 10, 30, 60)  # levels; snapshots; seconds
SEND, WITHIN, GAP, THIN = (10, 60), 60, 5_000, 4  # forecasts used for sending; seconds; ms without a snapshot; rows that teach: every 4th
HOUR_AGO, ROUND_TRIP = 7200, 14.0  # snapshots; bps
SETS = {"best": lambda n: n.startswith("flow1_"), "ten": lambda n: n.startswith("flow"), "all": lambda n: True}


def extract(root, day: str, symbols, pause: float = 0.1) -> dict:
    """{symbol: {ts, bid, ask, bid_q, ask_q (best level), flow [T x LEVELS], depth_bid, depth_ask (means of LEVELS), deep (imbalance of all 20)}}"""
    parts, last = {s: [] for s in symbols}, {}
    for f in sorted(glob.glob(os.path.join(root, "book", "exchange=binance_futures", f"date={day}", "hour=*", "*.parquet"))):
        b = pq.read_table(f, filters=pc.field("symbol").isin(list(symbols)))
        name, side = np.asarray(b["symbol"].to_numpy(zero_copy_only=False), str), b["bid"].to_numpy(zero_copy_only=False).astype(int)
        for s in symbols:
            on = name == s
            if not on.any():
                continue
            ts, k = np.unique(b["ts"].to_numpy()[on], return_inverse=True)
            book = np.full((2, 2, len(ts), 20), np.nan)
            for n, c in enumerate(("price", "qty")):
                book[n, side[on], k, b["level"].to_numpy()[on]] = b[c].to_numpy()[on]
            full = np.isfinite(book[0, :, :, :LEVELS]).all(axis=(0, 2))
            ts, book = ts[full], book[:, :, full]
            if not len(ts):
                continue
            if s in last:
                ts, book = np.r_[last[s][0], ts], np.concatenate([last[s][1], book], axis=2)
            flow = np.column_stack([flow_imbalance(book[0, 1, :, m], book[1, 1, :, m], book[0, 0, :, m], book[1, 0, :, m]) for m in range(LEVELS)])
            flow[np.diff(ts, prepend=ts[0]) > GAP] = 0
            q = np.nan_to_num(book[1])
            x = {"ts": ts, "bid": book[0, 1, :, 0], "ask": book[0, 0, :, 0], "bid_q": q[1, :, 0], "ask_q": q[0, :, 0], "flow": flow.astype(np.float32),
                 "depth_bid": q[1, :, :LEVELS].mean(1), "depth_ask": q[0, :, :LEVELS].mean(1), "deep": (q[1].sum(1) - q[0].sum(1)) / (q[1].sum(1) + q[0].sum(1))}
            parts[s].append({c: v[int(s in last):] for c, v in x.items()})
            last[s] = ts[-1:], book[:, :, -1:]
        time.sleep(pause)  # the recorder writes to the same disk
    return {s: {c: np.concatenate([p[c] for p in v]) for c in v[0]} for s, v in parts.items() if v}


def total(x, n: int) -> np.ndarray:
    """The sum of the last n rows, fewer at the start."""
    c = np.cumsum(x, axis=0, dtype=float)
    return c - np.concatenate([np.zeros((min(n, len(c)), *c.shape[1:])), c[:-n]])[:len(c)]


def inputs(x: dict) -> tuple[np.ndarray, list[str]]:
    """[T x F], known with each snapshot."""
    mid, n = (x["bid"] + x["ask"]) / 2, np.minimum(np.arange(len(x["ts"])) + 1, 120)
    usual = (total((x["depth_bid"] + x["depth_ask"]) / 2, 120) / n)[:, None]
    f = {f"flow{m + 1}_{w}": v for w in WINDOWS for m, v in enumerate((total(x["flow"], w) / usual).T)}
    f |= {"queue": (x["bid_q"] - x["ask_q"]) / (x["bid_q"] + x["ask_q"]), "depth": (x["depth_bid"] - x["depth_ask"]) / (x["depth_bid"] + x["depth_ask"]), "deep": x["deep"],
          "spread": (x["ask"] - x["bid"]) / mid * 1e4}
    f |= {f"return_{w}": np.log(mid / np.r_[np.full(w, mid[0]), mid[:-w]][:len(mid)]) * 1e4 for w in WINDOWS}
    return np.column_stack(list(f.values())).astype(np.float32), list(f)


def ahead(ts, mid, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """(the move in bps to the first snapshot `seconds` later, NaN across a hole, that snapshot's time)."""
    j = np.searchsorted(ts, ts + int(seconds * 1000))
    k = np.minimum(j, len(ts) - 1)
    ok = (j < len(ts)) & (ts[k] - ts <= seconds * 1000 + GAP)
    return np.where(ok, np.log(mid[k] / mid) * 1e4, np.nan), ts[k]


def forecasts(x: dict, X, names) -> dict:
    """{(model, inputs, seconds): [T] forecasts of the days after the first, each by what the days before it teach}."""
    mid, day, out = (x["bid"] + x["ask"]) / 2, x["ts"] // DAY_MS, {}
    days = np.unique(day)
    for seconds in HORIZONS:
        y, end = ahead(x["ts"], mid, seconds)
        for model, fit, sets in (("line", sampled.line, ("best", "ten", "all")), ("xgb", sampled.booster("cpu", "reg:squarederror"), ("all",))):
            for name in sets:
                columns, p = np.array([i for i, n in enumerate(names) if SETS[name](n)]), np.full(len(y), np.nan)
                for d in days[1:]:
                    learn, ask = np.flatnonzero(np.isfinite(y) & (end < d * DAY_MS))[::THIN], np.flatnonzero(day == d)
                    p[ask] = fit(sampled.Part(X, learn, columns), y[learn], np.ones(len(learn), np.float32))(sampled.Part(X, ask, columns))
                out[model, name, seconds] = p
    return out


def strength(x: dict, p: dict) -> list[dict]:
    """How good each forecast is, and how large."""
    mid, rows = (x["bid"] + x["ask"]) / 2, []
    tested = np.isfinite(next(iter(p.values())))
    changes = (np.diff(mid[tested]) != 0).sum()
    between = tested.sum() / 2 / max(changes, 1)  # seconds from one change of the mid price to the next
    for (model, name, seconds), f in p.items():
        y = ahead(x["ts"], mid, seconds)[0]
        k = np.flatnonzero(np.isfinite(f + y))
        size = np.abs(f[k])
        top = {q: k[size >= np.quantile(size, 1 - q)] for q in (0.01, 0.001)}
        rows.append({"model": model, "inputs": name, "seconds": seconds, "changes": seconds / between, "r2": float(1 - ((y[k] - f[k]) ** 2).sum() / (y[k] ** 2).sum()),
                     "mean_size": float(size.mean()), "largest": float(size.max()), "above_cost": float((size > ROUND_TRIP).mean()),
                     **{f"top_{q:g}": float((np.sign(f[i]) * y[i]).mean()) for q, i in top.items()}})
    return rows


def sent(x: dict, go, start, way: int) -> np.ndarray:
    """The price (bps of the mid at the start) saved by an order that waits until `go` [T], at the latest WITHIN seconds, against one sent at once."""
    T = len(x["ts"])
    nxt = np.minimum.accumulate(np.where(go, np.arange(T), T)[::-1])[::-1]
    last = np.searchsorted(x["ts"], x["ts"][start] + WITHIN * 1000, "right") - 1
    price = x["ask"] if way > 0 else -x["bid"]
    return (price[start + 1] - price[np.minimum(nxt[start], last) + 1]) / x["bid"][start] * 1e4


def starts(ts, day0) -> np.ndarray:
    """The first snapshot of each minute from `day0` on; none that a hole or the end of the record cuts."""
    minutes = np.arange(day0 * DAY_MS, ts[-1] - (WITHIN + 10) * 1000, 60_000)
    i = np.searchsorted(ts, minutes)
    hole = np.r_[0, np.cumsum(np.diff(ts) > GAP)]
    j = np.minimum(np.searchsorted(ts, ts[i] + WITHIN * 1000) + 2, len(ts) - 1)
    return i[(ts[i] - minutes < GAP) & (hole[i] == hole[j])]


def send(x: dict, p: dict) -> dict:
    """{rule: [orders] saved bps, a buy and a sell at each start averaged}, and the hour of each start."""
    first = np.unique(x["ts"] // DAY_MS)[1]
    i, mid = starts(x["ts"], first), (x["bid"] + x["ask"]) / 2
    spread = (x["ask"] - x["bid"]) / mid
    usual = np.array([np.median(spread[max(a - 1200, 0):a + 1]) for a in i])
    both = lambda buy, sell: (sent(x, buy, i, 1) + sent(x, sell, i, -1)) / 2  # noqa: E731
    out = {}
    for model in ("line", "xgb"):
        for seconds in SEND:
            f = np.nan_to_num(p[model, "all", seconds])
            out[f"{model} {seconds} s"] = both(f >= 0, f <= 0)
            old = np.r_[np.zeros(HOUR_AGO), f[:-HOUR_AGO]][:len(f)]
            out[f"{model} {seconds} s, an hour old"] = both(old >= 0, old <= 0)
    never = np.zeros(len(mid), bool)
    out["always 60 s"] = both(never, never)
    level = np.full(len(mid), np.nan)
    level[i] = usual
    filled = level[np.maximum.accumulate(np.where(np.isfinite(level), np.arange(len(mid)), 0))]
    out["narrow spread"] = both(spread <= filled, spread <= filled)
    return {"hour": x["ts"][i] // HOUR_MS, **out}


def judge(saved: dict) -> list[dict]:
    """Over all instruments, hour by hour."""
    hours, names = np.unique(np.concatenate([v["hour"] for v in saved.values()])), [n for n in next(iter(saved.values())) if n != "hour"]
    table = {n: np.nanmean([[v[n][v["hour"] == h].mean() if (v["hour"] == h).any() else np.nan for h in hours] for v in saved.values()], axis=0) for n in names}
    day, rows = hours // 24, []
    for n in names:
        mean, t, p = paired(table[n], np.zeros(len(hours)))
        rows.append({"rule": n, "saved_bps": mean, "t": t, "p": p, "by_day": [float(table[n][day == d].mean()) for d in np.unique(day)],
                     "by_instrument": {s: float(v[n].mean()) for s, v in saved.items()}, "trial": n.endswith(" s") and not n.startswith("always")})
        if rows[-1]["trial"]:
            rows[-1]["over_old"], rows[-1]["t_over_old"], rows[-1]["p_over_old"] = paired(table[n], table[f"{n}, an hour old"])
    trials = [r for r in rows if r["trial"]]
    for r, p in zip(trials, holm([r["p"] for r in trials])):
        r["p_holm"] = float(p)
        r["passes"] = bool(r["saved_bps"] > 0 and p < 0.05 and min(r["by_day"]) > 0 and r["over_old"] > 0 and r["p_over_old"] < 0.05)
    return rows


def run(root, out, cache, symbols=INSTRUMENTS, days=DAYS) -> dict:
    os.makedirs(cache, exist_ok=True)
    for d in days:
        if not all(os.path.exists(os.path.join(cache, f"{d}-{s}.npz")) for s in symbols):
            for s, x in extract(root, d, symbols).items():
                atomic_write(os.path.join(cache, f"{d}-{s}.npz"), lambda f: np.savez_compressed(f, **x))  # noqa: B023
            log.info("%s read", d)
    found, saved = {}, {}
    for s in symbols:
        parts = [dict(np.load(os.path.join(cache, f"{d}-{s}.npz"))) for d in days]
        x = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
        p = forecasts(x, *inputs(x))
        found[s], saved[s] = strength(x, p), send(x, p)
        log.info("%s done, %d snapshots", s, len(x["ts"]))
    got = {"strength": found, "send": judge(saved)}
    atomic_write(os.path.join(out, "result.json"), lambda f: f.write(json.dumps(got, indent=1).encode()))
    atomic_write(os.path.join(out, "saved.npz"), lambda f: np.savez_compressed(f, **{f"{s}|{n}": v for s, t in saved.items() for n, v in t.items()}))
    return got


def show(got: dict):
    print("R2 out of sample, %: " + "".join(f"{h:>8g} s" for h in HORIZONS))
    for s, rows in got["strength"].items():
        print(f"{s}: one price change is {HORIZONS[0] / rows[0]['changes']:.1f} s")
        for model, name in dict.fromkeys((r["model"], r["inputs"]) for r in rows):
            mine = [r for r in rows if (r["model"], r["inputs"]) == (model, name)]
            print(f"  {model:5}{name:12}" + "".join(f"{100 * r['r2']:10.2f}" for r in mine))
            if name == "all":
                for label, key in (("usual size", "mean_size"), ("top 1%", "top_0.01"), ("top 0.1%", "top_0.001")):
                    print(f"     {label:12}" + "".join(f"{r[key]:10.2f}" for r in mine))
    print(f"\nsaved by waiting, bps\n{'':28}{'mean':>7}{'t':>6}{'Holm':>7}  over an hour old   by day / by instrument")
    for r in got["send"]:
        more = f"{r['p_holm']:7.3f}  {r['over_old']:+.3f} (t {r['t_over_old']:+.1f})" if r["trial"] else " " * 24
        print(f"{r['rule']:28}{r['saved_bps']:+7.3f}{r['t']:+6.1f}{more}   " + " ".join(f"{v:+.2f}" for v in r["by_day"]) + " / "
              + " ".join(f"{s[:3]} {v:+.2f}" for s, v in r["by_instrument"].items()) + "  PASSES" * r.get("passes", False))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--cache", required=True)
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    background()
    os.makedirs(a.out, exist_ok=True)
    show(run(a.root, a.out, a.cache))


if __name__ == "__main__":
    main()
