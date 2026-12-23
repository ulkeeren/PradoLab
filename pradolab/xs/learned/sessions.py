"""The clock as information (TG-65): what each coin did in Asian, London and New York hours, as features for the daily
model (`block`, used by context.py), and one intraday use, a forecast at each opening of the return until that session's
close.

The split of a day (`split`): Asia from midnight UTC to London's 08:00, London until New York's 09:30, New York until
the next midnight, daylight saving included. The three returns add up to the day's, weekends too: coins trade around the
clock.
`load` reads the stored 1-minute marks coin by coin (a few minutes) and caches the result; `run` has to put it into
`ctx["sessions"] = {"ret", "vol": [3 x T x N]}`. Row t is the day that ended at day[t]. `vol` is per minute.

`session_open`: at 09:30 in Hong Kong, 08:00 in London and 09:30 in New York, on weekdays, forecast BTC's and ETH's
return until 16:00, 16:30 and 16:00 there (the sessions of `xs/intraday.py`) from the state at that minute (`state`).
One model for all six, refitted like the daily ones on the sessions that had closed. It trades the sign of the forecast,
in at the opening and out at the close, only when the forecast is larger than a round trip costs. London overlaps with
both others, so each opening has a third of the equity, half of it per coin. "How busy the last hour was" is measured by
its volatility: the stored marks have no volume. Needs `ctx["intraday"]` (`intraday.load`); without it the book stays
flat. No paper behind it: intraday predictability from the state at the opening is the user's question.
"""
import math
import os

import numpy as np

from .. import intraday, lab
from ..panel import DAY_MS, FRESH_MS, _at, read_mark
from . import core

PARTS = ("asia", "london", "newyork")
MINUTE_MS = intraday.MINUTE_MS
HOUR, DAY, WEEK = 60, 1440, 7 * 1440
MODELS = {"boost": core.booster, "line": core.ridge}


# --- each coin's day in three parts ----------------------------------------------------------------------------------

def bounds(day) -> np.ndarray:
    """[T x 4] UTC ms: where the three parts of the day that ends at day[t] begin, and its end."""
    start = [int(d) - DAY_MS for d in day]
    return np.array([[d, intraday.to_utc(d, "london", (8, 0)), intraday.to_utc(d, "newyork", (9, 30)), d + DAY_MS]
                     for d in start], dtype=np.int64)


def split(ts, close, edges) -> tuple[np.ndarray, np.ndarray]:
    """([3 x T] log returns, [3 x T] volatility per minute) of one coin's minute closes between the `edges`. NaN where a
    boundary has no price within 10 minutes, or half of the minutes are missing."""
    logc = np.log(close)
    price = np.stack([_at(ts, logc, e, FRESH_MS)[0] for e in edges.T])
    step = np.diff(logc, prepend=logc[:1])
    next_minute = np.diff(ts, prepend=ts[:1]) == MINUTE_MS
    total, n = (np.r_[0.0, np.cumsum(v)] for v in (np.where(next_minute, step ** 2, 0.0), next_minute))
    at = np.searchsorted(ts, edges.T)
    n, minutes = np.diff(n[at], axis=0), np.diff(edges.T, axis=0) // MINUTE_MS
    var = np.divide(np.diff(total[at], axis=0), n, out=np.full(n.shape, np.nan), where=n >= minutes / 2)
    return np.diff(price, axis=0), np.sqrt(np.maximum(var, 0.0))


def load(root, p, path: str | None = None, progress=None) -> dict[str, np.ndarray]:
    """`split` for every symbol of the panel, cached at `path` (default ROOT/xs/sessions-FIRST-LAST.npz)."""
    first, last = (np.datetime64(int(d), "ms").astype("datetime64[D]") for d in p.day[[0, -1]])
    path = path or os.path.join(root, "xs", f"sessions-{first}-{last}.npz")
    if os.path.exists(path):
        z = np.load(path)
        col = {s: j for j, s in enumerate(z["symbols"].tolist())}
        if all(s in col for s in p.symbols):
            k = [col[s] for s in p.symbols]
            return {f: z[f][:, :, k] for f in ("ret", "vol")}
    edges = bounds(p.day)
    out = {f: np.full((3, len(p.day), len(p.symbols)), np.nan, dtype=np.float32) for f in ("ret", "vol")}
    for j, s in enumerate(p.symbols):
        m = read_mark(root, s)
        if m is not None and len(m[0]):
            out["ret"][:, :, j], out["vol"][:, :, j] = split(*m, edges)
        if progress:
            progress(j + 1, len(p.symbols), s)
    np.savez_compressed(path[:-4] + ".tmp.npz", symbols=np.array(p.symbols), **out)
    os.replace(path[:-4] + ".tmp.npz", path)
    return out


def block(p, ctx):
    """({name: [T x N]}, {}) the features of context.py: return and volatility of each part, last day and last week."""
    x = ctx.get("sessions")
    if x is None:
        return None
    f = {}
    for k, name in enumerate(PARTS):
        ret, var = x["ret"][k].astype(float), x["vol"][k].astype(float) ** 2
        f |= {f"{name}_ret_1": ret, f"{name}_ret_7": core._mean(ret, 7, 5), f"{name}_vol_1": np.sqrt(var),
              f"{name}_vol_7": np.sqrt(core._mean(var, 7, 5))}
    return f, {}


# --- the forecast at an opening ------------------------------------------------------------------------------------

def _known(events, now, limit: int = WEEK):
    """(minutes until the next event at or after `now`, minutes since the last one before it), at most `limit`."""
    e = np.r_[-10 ** 9, np.asarray(events, dtype=np.int64), 10 ** 9]
    i = np.searchsorted(e, now, "left")
    return np.minimum(e[i] - now, limit), np.minimum(now - e[i - 1], limit)


def state(p, x) -> dict:
    """The table the models learn from: "X" [T x 6 x F], "y" [T x 6] the return from the opening to the close, "a" and
    "b" [T x 3] their minutes, "mask" [T x 6] and "names". Columns: BTC and ETH in Hong Kong, then London, New York.
    Everything
    in X is known when minute a begins; prices are the close of the minute before."""
    venues, t = list(intraday.SESSIONS.items()), len(p.day)
    a, b = (np.array([[x.at(int(d), city, clock[i]) for city, clock in venues] for d in p.day]) for i in (0, 1))
    live = np.array([(int(d) // DAY_MS + 3) % 7 < 5 for d in p.day]) & ~p.hole
    noon = {x.at(int(d), "newyork", (14, 0)) for d in p.day}
    news = {k: [e for e in x.releases((k,)) if k != "FOMC" or e in noon] for k in intraday.NEWS}  # scheduled ones only
    columns, ys, ok = [], [], []
    for k in range(len(venues)):
        now = a[:, k]
        until = {kind: _known(e, now) for kind, e in news.items()}
        common = {f"hours_to_{kind}": v[0] / HOUR for kind, v in until.items()}
        common |= {"due": np.any([v[0] < b[:, k] - now for v in until.values()], axis=0),
                   "hours_since": np.min([v[1] for v in until.values()], axis=0) / HOUR,
                   "weekday": (p.day // DAY_MS + 3) % 7, "in_london": np.full(t, k == 1),
                   "in_newyork": np.full(t, k == 2)}
        for j, s in enumerate(intraday.SYMBOLS):
            m = x.bars[s]
            with np.errstate(divide="ignore", invalid="ignore"):
                logc = np.log(m["close"])
                heat = np.r_[0.0, np.cumsum(np.nan_to_num(np.diff(logc, prepend=np.nan)) ** 2)]

                def price(i):  # when minute i begins
                    return np.where(i >= 1, logc[np.maximum(i, 1) - 1], np.nan)

                def vol(u, v):  # log volatility per minute over the minutes [u, v)
                    var = (heat[v] - heat[np.maximum(u, 0)]) / (v - u)
                    return np.where((u >= 0) & (var > 0), np.log(np.where(var > 0, var, 1.0)) / 2, np.nan)

                f = {"ret_1h": price(now) - price(now - HOUR), "ret_24h": price(now) - price(now - DAY),
                     "ret_7d": price(now) - price(now - WEEK), "vol_1h": vol(now - HOUR, now),
                     "vol_24h": vol(now - DAY, now), "vol_7d": vol(now - WEEK, now)}
                usual = np.full((t, 1), np.nan)
                usual[live] = core.delay(core._mean(f["vol_1h"][live, None], 20, 10), 1)
                f["busy"] = f["vol_1h"] - usual[:, 0]
                last = [slice(max(n - DAY, 0), n) for n in now]
                f["from_high"] = price(now) - np.log([np.fmax.reduce(m["high"][w], initial=np.nan) for w in last])
                f["from_low"] = price(now) - np.log([np.fmin.reduce(m["low"][w], initial=np.nan) for w in last])
                for q, (city, _) in enumerate(venues):  # its last session that has begun, as far as it has come
                    i = np.searchsorted(a[live, q], now, "left") - 1
                    begin = np.where(i >= 0, a[live, q][np.maximum(i, 0)], 0)
                    end = np.where(i >= 0, np.minimum(b[live, q][np.maximum(i, 0)], now), 1)
                    f[f"{city}_ret"] = np.where(i >= 0, price(end) - price(begin), np.nan)
                    f[f"{city}_vol"] = np.where(i >= 0, vol(begin, end), np.nan)
                paid = x.funding.get(s, {"ts": np.zeros(0, np.int64), "rate": np.zeros(0)})
                i = np.searchsorted((paid["ts"] - x.t0) // MINUTE_MS, now, "left")  # settled before this minute
                total = np.r_[0.0, np.cumsum(paid["rate"])]
                f["funding"] = np.where(i >= 1, total[i] - total[np.maximum(i - 1, 0)], np.nan)
                f["funding_3d"] = np.where(i >= 9, (total[i] - total[np.maximum(i - 9, 0)]) / 9, np.nan)
                ys.append(m["open"][b[:, k]] / m["open"][now] - 1)
            f |= common | {"is_eth": np.full(t, j == 1)}
            columns.append(np.stack(list(f.values()), axis=1).astype(np.float32))
            ok.append(live & np.isfinite(price(now)))
    return {"X": np.stack(columns, axis=1), "y": np.stack(ys, axis=1), "a": a, "b": b, "mask": np.stack(ok, axis=1),
            "names": list(f)}


def forecast(p, ctx, model: str) -> np.ndarray:
    """[T x 6] out-of-sample forecasts for the columns of `state`. All sessions of row s have closed before the first
    opening of row s + 1, so the outcome is complete 0 rows later."""
    if ("session_open", model) not in ctx:
        if "session_state" not in ctx:
            ctx["session_state"] = state(p, ctx["intraday"])
        s = ctx["session_state"]
        ctx[("session_open", model)] = core.walk_forward(s["X"], s["y"], s["mask"], 0, MODELS[model]())
    return ctx[("session_open", model)]


def pool(parts: list[dict]) -> dict:
    """One account out of several `intraday.evaluate` results with equal shares of the equity."""
    out = {k: np.mean([r[k] for r in parts], axis=0) for k in parts[0] if k not in ("metrics", "day", "trades")}
    tr = np.vstack([r["trades"] for r in parts])
    tr = tr[np.argsort(tr[:, 0], kind="stable")]
    gross, paid = (float(tr[:, c].mean()) * 1e4 if len(tr) else math.nan for c in (1, 2))
    out["metrics"] = {**lab.summary(out["net"], out), "ruined": None,
                      "trades_per_year": len(tr) / len(out["net"]) * lab.YEAR,
                      "win_rate": float((tr[:, 3] > 0).mean()) if len(tr) else math.nan,
                      "gross_bps": gross, "funding_bps": paid, "breakeven_bps": (gross - paid) / 2}
    return out | {"day": parts[0]["day"], "trades": tr}


def session_open(p, ctx, model: str) -> dict:
    if "intraday" not in ctx:
        return lab.evaluate(p, np.zeros(p.close.shape), start=ctx.get("start", 0), R=ctx["R"])
    cost = {"fee_bps": 5.0, "slippage_bps": 2.0, **ctx["cost"]}
    guess, s, parts = forecast(p, ctx, model), ctx["session_state"], []
    n = len(intraday.SYMBOLS)
    for k in range(len(intraday.SESSIONS)):
        orders = {}
        for j, symbol in enumerate(intraday.SYMBOLS):
            g = guess[:, k * n + j]
            rows = np.flatnonzero(np.abs(np.nan_to_num(g)) > 2 * (cost["fee_bps"] + cost["slippage_bps"]) / 1e4)
            orders[symbol] = [intraday.Order(int(s["a"][i, k]), int(s["b"][i, k]), 1 if g[i] > 0 else -1) for i in rows]
        parts.append(intraday.evaluate(p, ctx, orders, **cost))
    return pool(parts)


GRID = [("session_open", {"model": m}, session_open) for m in MODELS]
