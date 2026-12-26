"""How much for each sector? Known rules against models that forecast the sectors (TG-81).

    python -m pradolab.xs combos --root E:\\tgdata --only sizing --out RUN
    python -m pradolab.xs combos --root E:\\tgdata --only sizing_controls --out CONTROLS
    python -m pradolab.xs.learned.combos.sizing RUN CONTROLS

What is held inside a sector is fixed; only the split between the sectors is on trial. Every sector of the map has four
`books`, each made of its coins alone:
- `long`: all its coins, equal money. `trend`: strategies.tsmom over 30 days, long or short each coin by its own month.
- `reversal`: yesterday's losers of the sector against its winners (strategies.reversal, 1 day, the one on paper).
- `ml`: the pooled forecast of regimes.py (`all` inputs, `which` coin, 28 days, one model) ranked inside the sector, top fifth
  against bottom fifth. It was the best of its twelve in earlier runs: its level is flattered, the split between sectors not.
A fifth case, `every`, splits the money over the four books of all sectors at once (about 30 streams).
A sector takes part while it has two coins and returns on 81 of the last 90 days: 6 to 9 of the ten do.

Once a week the `size` of each stream is set from the covariance of its last 90 daily returns; every split is then brought to
20% expected volatility a year by the same covariance (gross at most 3), so no rule wins by being bolder. In between the
books trade as they always do, at the lab's costs, coin by coin.
- `equal` money, `inverse_vol`, `equal_risk` (alloc.erc; the one to beat), `hrp`, `min_variance` (long-only, Ledoit & Wolf's
  shrinkage on the correlations), `momentum`: equal risk, but a stream that lost over the last 28 days gets nothing (cash).
- models, one for all streams, XGBoost (scope.py) or its linear twin, refitted every 182 days on the past, that forecast the
  next 7 or 28 days of each stream from its own returns and its sector: momentum, breadth, dispersion, correlation, share of
  volume and of open interest, funding, sessions, and stablecoins, Bitcoin and the market (`features`):
  `tilt_ratio` its return over volatility, `tilt_odds` whether that beats the mean of the streams: the equal-risk weight times
  0 for the worst to 2 for the best, by rank; `vol`: its volatility, put into equal risk in the place of the past one;
  `vol_all`: the same, and the 20% of the whole are reckoned with it too.

The trials, fixed before the first run: 5 cases x (6 rules + 4 uses x 2 models x 2 horizons) = 110.
What counts as a pass, fixed too: a mean gain in Sharpe over `equal_risk`, over the five cases, with a p-value under 5% after
Holm's correction for the 21 sizes, still above zero at double costs. A single trial counts only if it survives the SPA test
over all trials ever run (`joint`).
Controls (sizing_controls.py, 160 runs, no trials): ten random maps, the sector labels dealt out anew among the coins. What
equal risk or a model earns there, it does not earn because it knows sectors.
"""
import json
import logging
import os
import sys
from dataclasses import replace

import numpy as np
import pyarrow.parquet as pq

from ....backtest.hrp import hrp, min_variance_long
from ....record import metrics
from ... import alloc, lab, strategies
from ...classics.alphas import delay
from ...classics.factors import _mean
from .. import context, core, hourly, pooled, sessions
from . import regimes, scope

log = logging.getLogger("pradolab.xs")
KINDS = ("long", "trend", "reversal", "ml")
WINDOW, GAPS, WEEK, MONTH, TARGET, MOST = 90, 9, 7, 28, 0.20, 3.0
RULES = ("equal", "inverse_vol", "equal_risk", "hrp", "min_variance", "momentum")
USES = {"tilt_ratio": "ratio", "tilt_odds": "odds", "vol": "vol", "vol_all": "vol"}


# --- the streams -----------------------------------------------------------------------------------------------------

def _names(p) -> list[str]:
    return [s for s in dict.fromkeys(sorted(p.sector)) if s != "Other"]


def _member(p) -> np.ndarray:
    """[N x K] which sector a coin is in."""
    return np.array([[s == k for k in _names(p)] for s in p.sector], dtype=float)


def apart(p, score) -> np.ndarray:
    """[T x N] in every sector its top fifth against its bottom fifth, each sector with a gross of 1."""
    w, m = lab.long_short(score, p.universe, groups=p.sector), _member(p)
    return w / np.maximum(np.abs(w) @ m @ m.T, 1e-12)


def book(p, ctx, kind: str) -> np.ndarray:
    """[T x N] the book `kind` of every sector side by side."""
    m = _member(p)
    count = lambda ok: np.maximum(ok.astype(float) @ m @ m.T, 1)  # of the coin's sector  # noqa: E731
    if kind == "long":
        return np.where(p.universe, 1 / count(p.universe), 0.0)
    if kind == "trend":
        w = strategies.tsmom(p, ctx, 30)
        return w * (w != 0).sum(axis=1, keepdims=True) / count(w != 0)
    if kind == "reversal":
        return apart(p, -strategies._past(strategies._logc(p), 1))
    if ("sizing", "score") not in ctx:
        ctx["sizing", "score"] = regimes.forecast(p, ctx, "all", "which", MONTH, "one")
    return np.nan_to_num(_mean(apart(p, ctx["sizing", "score"]), MONTH, 1))


def streams(p, ctx, books: str) -> dict:
    """{"w": the books of the case, "known" [T x S] what each stream made in the day up to day[t], funding paid, NaN where it
    had no position, "next" [T x S] what it makes from fill t to fill t + 1, "on" [T x S] whether it takes part}"""
    key = "sizing", "streams", books, p.meta.get("deal")
    if key not in ctx:
        m = _member(p)
        w = [book(p, ctx, k) for k in (KINDS if books == "every" else (books,))]
        two = p.universe.astype(float) @ m >= 2
        paid, r, R = np.nan_to_num(p.funding), np.nan_to_num(ctx["r"]), np.nan_to_num(ctx["R"])
        known, later, on = [], [], []
        for x in w:
            held = np.abs(x) @ m > 0
            y = np.full(held.shape, np.nan)
            y[1:] = np.where(held[:-1], (x[:-1] * (r[1:] - paid[:-1])) @ m, np.nan)
            known.append(y)
            later.append((x * (R - paid)) @ m)
            on.append(held & two & (_mean(np.isfinite(y).astype(float), WINDOW, WINDOW) * WINDOW >= WINDOW - GAPS - 0.5))
        ctx[key] = {"w": w, "known": np.hstack(known), "next": np.hstack(later), "on": np.hstack(on)}
    return ctx[key]


def weeks(p, ctx) -> list[int]:
    """The rows on which the split is set: the first traded one and every seventh; a day without data waits for the next."""
    live = np.flatnonzero(~p.hole)
    return sorted({int(live[np.searchsorted(live, t)]) for t in range(ctx["start"], live[-1] + 1, WEEK)})


def moments(p, ctx, books: str) -> dict:
    """{row: (streams that take part, their covariance, equal-risk weights)} on the rows of `weeks`."""
    key = "sizing", "moments", books, p.meta.get("deal")
    if key not in ctx:
        s, ctx[key] = streams(p, ctx, books), {}
        for t in weeks(p, ctx):
            at = np.flatnonzero(s["on"][t])
            x = np.nan_to_num(s["known"][t - WINDOW + 1:t + 1, at])
            at, x = at[x.std(axis=0) > 1e-9], x[:, x.std(axis=0) > 1e-9]
            cov = np.atleast_2d(np.cov(x, rowvar=False))
            ctx[key][t] = at, cov, alloc.erc(cov) if len(at) > 1 else np.ones(len(at))
    return ctx[key]


# --- what the models know --------------------------------------------------------------------------------------------

def interest(p, ctx) -> np.ndarray:
    """[T x N] open interest in dollars five minutes before each decision; NaN without data."""
    out, root = np.full(p.close.shape, np.nan), ctx.get("root")
    for j in np.flatnonzero(p.universe.any(axis=0)):
        if root is not None and os.path.exists(metrics.path(root, p.symbols[j])):
            x = pq.read_table(metrics.path(root, p.symbols[j]), columns=["ts", "oi_usd"])
            ts, v, when = x["ts"].to_numpy(), x["oi_usd"].to_numpy(), p.day - pooled.DELAY_MS
            i = np.searchsorted(ts, when, "right") - 1
            v = np.where((i >= 0) & (when - ts[np.maximum(i, 0)] < hourly.HOUR_MS), v[np.maximum(i, 0)], np.nan)
            out[:, j] = np.where(v > 0, v, np.nan)
    return out


def sector_features(p, ctx) -> dict[str, np.ndarray]:
    """{name: [T x K] or [T]} the state of each sector, and of the whole market, at day[t]."""
    f, u, m, first = core.coin_features(p, ctx), p.universe, _member(p), [p.sector.index(k) for k in _names(p)]

    def per(x):  # the mean over the sector's coins in the universe
        ok = u & np.isfinite(x)
        n = ok @ m
        return np.divide(np.where(ok, x, 0.0) @ m, n, out=np.full(n.shape, np.nan), where=n > 0)

    of_coin, market = context.sectors(p, ctx)
    out = {k: v[:, first] for k, v in of_coin.items() if k.startswith("sector_")}
    lr = np.log1p(ctx["r"])
    with np.errstate(invalid="ignore", divide="ignore"):
        out |= {"coins": np.log(u.astype(float) @ m), "dispersion": np.sqrt(per(f["ret_7"].astype(float) ** 2) - per(f["ret_7"]) ** 2),
                "correlation": _mean(per(lr) ** 2, 30, 20) / _mean(per(lr ** 2), 30, 20), "funding": per(f["funding_7"]),
                "vol_coins": np.log(per(f["vol_30"]))}
        if ("sizing", "interest") not in ctx:
            ctx["sizing", "interest"] = interest(p, ctx)
        oi, dollars = ctx["sizing", "interest"], _mean(ctx["ohlcv"]["volume"], 7, 5)
        total = np.where(u, np.nan_to_num(oi), 0.0) @ m
        same = u & np.isfinite(oi) & np.isfinite(delay(oi, 30))  # the change of the coins that were there
        out |= {"interest_share": np.log(np.where(total > 0, total, np.nan)) - np.log(np.maximum(total.sum(axis=1), 1.0))[:, None],
                "interest_30": np.log((np.where(same, oi, 0.0) @ m) / (np.where(same, delay(oi, 30), 0.0) @ m)),
                "interest_volume": np.log(total / (np.where(u & np.isfinite(oi), dollars, 0.0) @ m))}
    for name, v in (sessions.block(p, ctx) or ({}, {}))[0].items():
        if name.endswith("_7"):
            out[name] = per(v)
    out |= market | {k: v for k, v in core.market_features(p, ctx).items() if k != "weekday"}
    out |= (context.money(p, ctx) or ({}, {}))[1]
    return out


def features(p, ctx, books: str) -> np.ndarray:
    """[T x S x F + 1] the inputs of the models; the last column is the stream."""
    key = "sizing", "features", books, p.meta.get("deal")
    if key not in ctx:
        s, day = streams(p, ctx, books), len(p.day)
        x, kinds = s["known"], KINDS if books == "every" else (books,)
        with np.errstate(invalid="ignore", divide="ignore"):
            vol = {d: np.sqrt(_mean(x ** 2, d, max(3, d * 2 // 3))) for d in (7, MONTH, WINDOW)}
            own = {f"made_{d}": _mean(x, d, max(3, d * 2 // 3)) * np.sqrt(d) / vol[WINDOW] for d in (7, MONTH, WINDOW)}
            own |= {"vol": np.log(vol[WINDOW]), "vol_7": np.log(vol[7] / vol[WINDOW]), "vol_28": np.log(vol[MONTH] / vol[WINDOW])}
        name = "sizing", "sectors", p.meta.get("deal")
        if name not in ctx:
            ctx[name] = sector_features(p, ctx)
        for k, v in ctx[name].items():
            own[k] = np.tile(v, len(kinds)) if v.ndim == 2 else np.broadcast_to(v[:, None], x.shape)
        if len(kinds) > 1:
            own |= {k: np.broadcast_to(np.repeat([k == q for q in kinds], x.shape[1] // len(kinds)), x.shape) for k in kinds}
        own["stream"] = np.broadcast_to(np.arange(x.shape[1]), (day, x.shape[1]))
        X = np.stack([np.asarray(v, dtype=np.float32) for v in own.values()], axis=2)
        ctx[key] = np.where(np.isfinite(X), X, np.nan), vol[WINDOW]
    return ctx[key]


def target(p, ctx, books: str, ask: str, days: int) -> np.ndarray:
    """[T x S] what is forecast of the days fill t to fill t + `days`."""
    s, vol = streams(p, ctx, books), features(p, ctx, books)[1]
    x, y = s["next"], np.full(s["next"].shape, np.nan)
    ahead = lambda v: np.cumsum(np.vstack([np.zeros((1, v.shape[1])), v]), axis=0)  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        if ask == "vol":
            c = ahead(x ** 2)
            y[:-days] = np.log(np.sqrt((c[days:] - c[:-days])[:-1] / days) / vol[:-days])
            y = np.where(np.isfinite(y), np.clip(y, -3, 3), np.nan)
        else:
            c = ahead(x)
            y[:-days] = np.clip((c[days:] - c[:-days])[:-1] / (vol[:-days] * np.sqrt(days)), -3, 3)
        y = np.where(s["on"], y, np.nan)
        if ask == "odds":
            n = np.isfinite(y).sum(axis=1, keepdims=True)
            y = np.where(np.isfinite(y) & (n > 1), y > np.nansum(y, axis=1, keepdims=True) / np.maximum(n, 1), np.nan)
    return y


def forecast(p, ctx, books: str, ask: str, days: int, model: str) -> np.ndarray:
    key = "sizing", "forecast", books, ask, days, model, p.meta.get("deal")
    if key not in ctx:
        X, _ = features(p, ctx, books)
        ctx[key] = core.walk_forward(X, target(p, ctx, books, ask, days), streams(p, ctx, books)["on"], days,
                                     scope.fit(model, ask == "odds"), every=regimes.daily.EVERY)
    return ctx[key]


# --- the split -------------------------------------------------------------------------------------------------------

def shrunk(x) -> np.ndarray:
    """Covariance with the correlations shrunk towards none by the intensity of Ledoit & Wolf (2004)."""
    from sklearn.covariance import ledoit_wolf
    sd = x.std(axis=0)
    return ledoit_wolf((x - x.mean(axis=0)) / sd)[0] * np.outer(sd, sd)


def split(p, ctx, books: str, size: str, model: str | None = None, days: int | None = None) -> np.ndarray:
    """[T x S] how much of each stream's book is held."""
    s, out = streams(p, ctx, books), np.zeros(streams(p, ctx, books)["on"].shape)
    guess = forecast(p, ctx, books, USES[size], days, model) if size in USES else None
    gross = np.hstack([np.abs(w) @ _member(p) for w in s["w"]])
    rows = sorted(moments(p, ctx, books))
    for t, end in zip(rows, rows[1:] + [len(p.day)]):
        at, cov, risk = moments(p, ctx, books)[t]
        if not len(at):
            continue
        a, seen, keep = risk, cov, 1.0
        x = np.nan_to_num(s["known"][t - WINDOW + 1:t + 1, at])
        if size == "equal":
            a = np.full(len(at), 1 / len(at))
        elif size == "inverse_vol":
            a = 1 / np.sqrt(np.diag(cov))
        elif size == "hrp" and len(at) > 1:
            a = hrp(cov)[0]
        elif size == "min_variance" and len(at) > 1:
            a = min_variance_long(shrunk(x))
        elif size == "momentum":
            keep = x[-MONTH:].sum(axis=0) > 0
        elif guess is not None and np.isfinite(guess[t, at]).all():
            g = guess[t, at]
            if size.startswith("tilt"):
                a = risk * (2 * (np.argsort(np.argsort(g, kind="stable")) + 0.5) / len(at))
            elif len(at) > 1:
                d = np.exp(np.clip(g, -3, 3))
                a = alloc.erc(cov * np.outer(d, d))
                seen = cov * np.outer(d, d) if size == "vol_all" else cov
        a = a / a.sum()
        a = a * TARGET / np.sqrt(max(a @ seen @ a * lab.YEAR, 1e-12))
        a = a * min(1.0, MOST / max(a @ gross[t, at], 1e-12))
        out[t:end, at] = a * keep
    return out


def weights(p, ctx, books: str, size: str, model: str | None = None, days: int | None = None) -> np.ndarray:
    a, m = split(p, ctx, books, size, model, days), _member(p)
    w = streams(p, ctx, books)["w"]
    return sum(x * (part @ m.T) for x, part in zip(w, np.split(a, len(w), axis=1)))


def trial(p, ctx, books: str, size: str, model: str | None = None, days: int | None = None, seed: int | None = None) -> dict:
    if seed is not None:
        p = dealt(p, seed)
    w = weights(p, ctx, books, size, model, days)
    return lab.evaluate(p, w, start=ctx["start"], R=ctx["R"], **ctx["cost"])


def dealt(p, seed: int):
    """The panel with the sector labels of the coins that are ever traded dealt out anew."""
    sector, at = np.array(p.sector, dtype=object), np.flatnonzero(p.universe.any(axis=0))
    sector[at] = np.random.default_rng(seed).permutation(sector[at])
    return replace(p, sector=sector.tolist(), meta={**p.meta, "deal": seed})


CASES = (*KINDS, "every")


def prepare(p, ctx, cases=CASES):
    for books in cases:
        moments(p, ctx, books)
        features(p, ctx, books)


GRID = [[("combo_sizing", {"books": b, "size": s}, trial)] for b in CASES for s in RULES] + \
       [[("combo_sizing", {"books": b, "size": s, "model": m, "days": d}, trial) for s in USES]
        for b in CASES for m in scope.MODELS for d in (WEEK, MONTH)]


# --- the result ------------------------------------------------------------------------------------------------------

def pairs(trials: list[dict], by=lambda q: (q["size"], q.get("model"), q.get("days")), base: str = "equal_risk") -> dict:
    """{by(params): pairs of each trial with `base` on the same books}"""
    case = lambda q: (q["books"], q.get("seed"))  # noqa: E731
    first = {case(m["params"]): i for i, m in enumerate(trials) if m["params"]["size"] == base}
    out = {}
    for i, m in enumerate(trials):
        if m["params"]["size"] != base:
            out.setdefault(by(m["params"]), []).append((i, first[case(m["params"])]))
    return out


def main(run: str, controls: str):
    trials, net, before = scope.load(run, "sizing")
    twice = scope.doubled(net, before)
    got, dear = (scope.against(x, pairs(trials)) for x in (net, twice))
    fair = dict(zip(got, scope.holm([m["p"] for m in got.values()])))
    scope.show("against equal risk, five cases each", got,
               lambda n: f"  after Holm {fair[n]:.2f}, at double costs {dear[n]['gain']:+.2f}")
    kind = lambda q: ("model" if q["size"] in USES else "rule", q["books"])  # noqa: E731
    scope.show("by case", scope.against(net, pairs(trials, kind)))
    for b in CASES:
        print(f"{b:<10}" + "  ".join(f"{m['params']['size']} {m['sharpe']:.2f}" for m in trials
                                     if m["params"]["books"] == b and m["params"]["size"] in RULES))
    ctrl, cnet, _ = scope.load(controls, "sizing_controls")
    seen, cseen = (context.sharpe(v.mean(axis=0), (v ** 2).mean(axis=0)) for v in (net, cnet))
    real = {(m["params"]["books"], m["params"]["size"], m["params"].get("model"), m["params"].get("days")): seen[i]
            for i, m in enumerate(trials)}
    doc = {"sizes": [{"size": n[0], "model": n[1], "days": n[2], **m, "p_holm": fair[n], "gain_double": dear[n]["gain"]}
                     for n, m in got.items()], "controls": []}
    print("\nSharpe on the real map and on ten random ones")
    for name in dict.fromkeys((m["params"]["books"], m["params"]["size"], m["params"].get("model"), m["params"].get("days"))
                              for m in ctrl):
        x = np.array([cseen[i] for i, m in enumerate(ctrl) if tuple(m["params"].get(k) for k in ("books", "size", "model", "days"))
                      == name])
        doc["controls"].append({"case": name, "real": float(real[name]), "chance": float(x.mean()), "low": float(x.min()),
                                "high": float(x.max())})
        print(f"{' '.join(str(v) for v in name if v is not None):<34}{real[name]:>7.2f}   {x.mean():.2f} ({x.min():.2f} to {x.max():.2f})")
    print("\nthe best trials")
    scope.best(trials, net, before)
    with open(os.path.join(run, "sizing.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
