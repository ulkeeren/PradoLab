"""Boosted trees at horizons of 1 to 24 hours, from minute marks, funding and 5-minute positioning data (TG-65).

What is known when: a decision at a full hour H uses candles that ended by H, the open interest and long/short ratios
of the snapshot at H (Binance had it out within 2.6 minutes), taker ratios of the 5-minute rows before H (such a row
covers the 5 minutes after its stamp: record/metrics.py) and funding settled by H. It is filled at H:05 (`LAG_MS`) at
the mark. A model trained at hour T knows only outcomes complete before T; it is refitted every 91 days
(core.walk_forward on hourly rows, so the purge counts hours). The first model has a year of data: it predicts from
2020-12-31.

The trials, fixed before the first run. Each boosted model (core.XGB, core.ROUNDS) has a linear twin on the same
inputs.
- hourly_direction: BTC and ETH, one model for both, every hour: does the price rise over the next 1, 4 or 24 hours?
  Inputs (`price_features`, the other coin's moves, the clock, `positioning_features`) are scaled by the coin's own
  30-day volatility or set against its 30-day mean, so the two coins and the years compare. `positioning=False` leaves
  open interest, long/short ratios and taker ratios out. The nearest published study is Jaquart, Dann & Weinhardt,
  "Short-term bitcoin market prediction via machine learning" (JFDS 2021): boosted trees among others, 1 to 60 minutes
  ahead.
- hourly_barrier: the same inputs, labels by the triple-barrier method (López de Prado, AFML ch. 3; ml/labels.py):
  which comes first, a move of one 24-hour sigma up, one down, or 24 hours? The position lives by the same barriers.
- hourly_rank: every 4 hours the universe's coins are ranked by their predicted next 24 hours. Inputs are the price
  features as ranks across the universe; the target is the return after funding less the universe's mean, in units of
  the coin's own 24-hour sigma and cut at 3 of them (one squeeze must not own the fit). Top fifth long, bottom fifth
  short.

Trading only when it pays. A round trip costs 14 bps (`COST`: 5 fee + 2 slippage, twice).
- Direction: expected move = (2 P(up) - 1) x the mean absolute move over that horizon in the last 30 days. Above +COST
  the coin is held long, below -COST short, in between it keeps what it has, even beyond the horizon. Half of the
  equity each at a trade, not resized until the next one.
- Barrier: the same test opens a position; it ends at a barrier (seen at a full hour, sold at H:05) or after 24 hours.
- Rank: a coin leaves the long or the short side only for one whose predicted return is more than COST better, the
  "buy/hold spread" of Novy-Marx & Velikov, "A Taxonomy of Anomalies and Their Trading Costs" (RFS 2016).

`book` runs `lab.evaluate` on the hourly (or 4-hourly) grid, so fees, slippage, funding and drift are the lab's, and
then adds the rows of each day up. A daily row ends at 01:05 here, 5 minutes after the lab's. Nothing trades on hours
with missing marks; a move across such a hole lands on the first hour after it.
shortcut: fills are the MARK price, a few basis points from the last trade on liquid perps (xs/panel.py) and more on
small ones. Price a winner on trades before believing it.
"""
import argparse

import numpy as np
import pyarrow.parquet as pq

from ...ml.labels import triple_barrier
from ...record import metrics
from ...record.futures import MINUTE_MS, load_funding, mark_path
from .. import lab
from ..classics.alphas import delay, rank
from ..classics.factors import _mean
from ..classics.smc import _ffill
from ..intraday import SYMBOLS, WEIGHT
from ..panel import DAY_MS, EXCHANGE, FRESH_MS, MAX_AGE_MS, DailyPanel, _at
from . import core

HOUR_MS = 60 * MINUTE_MS
LAG_MS = 5 * MINUTE_MS  # from the full hour to the fill
COST = 14e-4
MONTH = 720  # hours
STEP, AHEAD = 4, 24  # hours between two rankings, hours they look ahead
CROWD = ("top_accounts", "top_positions", "all_accounts")


# --- the data ------------------------------------------------------------------------------------------------------

def load(root, p, symbols: list[str], step: int) -> tuple[DailyPanel, dict]:
    """The marks of `symbols` every `step` hours from the lab's first fill to its last: a panel whose `day` is the full
    hour H, `close` the mark at H, `fill` the one at H:05 and `funding` what is settled between two fills; and
    {"high", "low", "var"}: the extremes and the summed squared minute returns of the `step` hours before H."""
    start = int(p.meta.get("lag_min", 60)) * MINUTE_MS
    grid = np.arange(p.day[0] + start, p.day[-1] + start + 1, step * HOUR_MS)
    shape = len(grid), len(symbols)
    close, fill, high, low, var = (np.full(shape, np.nan) for _ in range(5))
    fresh, funding = np.zeros(shape, dtype=bool), np.zeros(shape)
    settled, edges = load_funding(root, EXCHANGE, symbols), np.r_[grid, grid[-1] + step * HOUR_MS] + LAG_MS
    for j, s in enumerate(symbols):
        x = pq.read_table(mark_path(root, EXCHANGE, s), columns=["ts", "high", "low", "close"],
                          filters=[("ts", ">=", int(p.day[0])), ("ts", "<", int(edges[-2]))])
        ts, h, l, c = (x[k].to_numpy() for k in ("ts", "high", "low", "close"))
        if not len(ts):
            continue
        close[:, j], age = _at(ts, c, grid, MAX_AGE_MS)
        fill[:, j], late = _at(ts, c, grid + LAG_MS, MAX_AGE_MS)
        fresh[:, j] = (age <= FRESH_MS) & (late <= FRESH_MS)
        i = np.searchsorted(ts, grid - MINUTE_MS, "right")  # candles that ended by H
        some = np.diff(i) > 0
        high[1:, j] = np.where(some, np.maximum.reduceat(np.r_[h, np.nan], i)[:-1], np.nan)
        low[1:, j] = np.where(some, np.minimum.reduceat(np.r_[l, np.nan], i)[:-1], np.nan)
        var[1:, j] = np.where(some, np.diff(np.r_[0, 0, np.cumsum(np.diff(np.log(c)) ** 2)][i]), np.nan)
        if s in settled:
            total = np.r_[0, np.cumsum(settled[s]["rate"])]
            funding[:, j] = np.diff(total[np.searchsorted(settled[s]["ts"], edges, "right")])
    P = DailyPanel(grid, symbols, [""] * len(symbols), close, fill, fresh, funding, fresh, ~fresh.all(axis=1), p.meta)
    return P, {"high": high, "low": low, "var": var}


def volatility(bars, step: int) -> np.ndarray:
    """Volatility per hour, from the minute returns of the last 30 days."""
    return np.sqrt(_mean(bars["var"], MONTH // step) / step)


def price_features(P, bars, sigma, step: int):
    """(name, [T x N]) from prices and funding; moves in units of the coin's own volatility over as many hours."""
    k, unit = lambda h: h // step, lambda h: sigma * np.sqrt(h)
    logc, high, low = np.log(P.close), np.log(bars["high"]), np.log(bars["low"])
    for h in (1, 4, 12, 24, 72, 168, MONTH):
        if h >= step:
            yield f"ret_{h}", (logc - delay(logc, k(h))) / unit(h)
    yield "vol", np.log(sigma)
    for h in (step, 24, 168):
        yield f"vol_{h}", np.log(_mean(bars["var"], k(h)) / step) / 2 - np.log(sigma)
    for h in (24, 168):
        top, bottom = core.extreme(high, k(h)), core.extreme(low, k(h), np.fmin)
        yield f"range_{h}", (top - bottom) / unit(h)
        yield f"place_{h}", (logc - bottom) / (top - bottom)
    for h in (24, 168, MONTH):
        yield f"ma_{h}", (logc - _mean(logc, k(h))) / unit(h)
    for h in (24, 168):
        yield f"funding_{h}", _mean(delay(P.funding, 1), k(h)) * k(h)


def positioning_features(root, grid):
    """(name, [T x 2]) from open interest, long/short and taker ratios of BTC and ETH at the full hours `grid`."""
    columns = {c: [] for c in ("oi", *CROWD, "taker_ratio")}
    for s in SYMBOLS:
        x = pq.read_table(metrics.path(root, s))
        ts, v = x["ts"].to_numpy(), {c: x[c].to_numpy() for c in columns}
        v = {c: np.log(np.where(a > 0, a, np.nan)) for c, a in v.items()}
        i = np.searchsorted(ts, grid, "right") - 1
        known = (i >= 0) & (grid - ts[np.maximum(i, 0)] < HOUR_MS)
        for c in ("oi", *CROWD):
            columns[c].append(np.where(known, v[c][np.maximum(i, 0)], np.nan))
        ok = np.isfinite(v["taker_ratio"])
        a, b = np.searchsorted(ts, grid - HOUR_MS), np.searchsorted(ts, grid)  # row H itself covers H to H:05: left out
        total, n = (np.r_[0, np.cumsum(y)] for y in (np.where(ok, v["taker_ratio"], 0), ok))
        columns["taker_ratio"].append((total[b] - total[a]) / (n[b] - n[a]))
    x = {c: np.column_stack(v) for c, v in columns.items()}
    for h in (1, 4, 24, 168):
        yield f"oi_{h}", x["oi"] - delay(x["oi"], h)
    for c in CROWD:
        yield c, x[c] - _mean(x[c], MONTH)
        yield f"{c}_24", x[c] - delay(x[c], 24)
    for h in (1, 4, 24):
        yield f"taker_{h}", _mean(x["taker_ratio"], h)


def coins(p, ctx, root):
    """(panel, volatility, price features, positioning features) of BTC and ETH every hour."""
    key = ("hourly", "coins")
    if key not in ctx:
        P, bars = load(root, p, list(SYMBOLS), 1)
        sigma, turn = volatility(bars, 1), 2 * np.pi * P.day / DAY_MS
        with np.errstate(divide="ignore", invalid="ignore"):
            price, more = dict(price_features(P, bars, sigma, 1)), dict(positioning_features(root, P.day))
        price |= {f"other_{h}": price[f"ret_{h}"][:, ::-1] for h in (1, 4, 24)}
        price |= {"day_sin": np.sin(turn), "day_cos": np.cos(turn),
                  "week_sin": np.sin(turn / 7), "week_cos": np.cos(turn / 7)}
        ctx[key] = P, sigma, *({k: np.where(np.isfinite(v), v, np.nan) for k, v in f.items()} for f in (price, more))
    return ctx[key]


def universe(p, ctx, root):
    """(panel, volatility, slots, [T x K x F] ranks of the price features, their names) of the lab's universe every
    4 hours. `slots` [T x K] are the columns of each row's members, padded with others: K = 50 of 387 coins."""
    key = ("hourly", "universe")
    if key not in ctx:
        cols = np.flatnonzero(p.universe.any(axis=0))
        P, bars = load(root, p, [p.symbols[j] for j in cols], STEP)
        row = (P.day - P.day[0]) // DAY_MS  # the lab's row whose fill is the last one by then
        P.universe, P.hole = p.universe[row][:, cols] & P.fresh, p.hole[row]
        slots = np.argsort(~P.universe, axis=1, kind="stable")[:, :P.universe.sum(axis=1).max()]
        sigma, x = volatility(bars, STEP), {}
        with np.errstate(divide="ignore", invalid="ignore"):
            for name, v in price_features(P, bars, sigma, STEP):
                x[name] = np.take_along_axis(rank(v, P.universe) - 0.5, slots, 1).astype(np.float32)
        ctx[key] = P, sigma, slots, np.stack(list(x.values()), axis=2), list(x)
    return ctx[key]


# --- the models ----------------------------------------------------------------------------------------------------

def logistic():
    """The linear model to beat for a yes/no target: scikit-learn's logistic regression at its default penalty."""
    def fit(X, y, day):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        m = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), LogisticRegression(max_iter=1000))
        m.fit(X.astype(float), y)
        return lambda q: m.predict_proba(q.astype(float))[:, 1]
    return fit


def forecast(ctx, key, P, X, y, mask, ahead: int, fit) -> np.ndarray:
    """Out-of-sample predictions of `y`, which is complete `ahead` rows later. Outcomes that begin or end in a data hole
    are not learned. ctx["hourly", *key] keeps (predictions, outcomes)."""
    key = ("hourly", *key)
    if key not in ctx:
        rows = DAY_MS // int(P.day[1] - P.day[0])  # per day
        y = np.where(P.hole[:, None] | np.r_[P.hole[ahead:], np.ones(ahead, bool)][:, None], np.nan, y)
        ctx[key] = core.walk_forward(X, y, mask, ahead, fit, first=core.FIRST * rows, every=core.EVERY * rows), y
    return ctx[key][0]


def expected_move(p, ctx, root, hours: int, model: str, positioning: bool = True, barrier: bool = False) -> np.ndarray:
    """[T x 2] the move BTC and ETH are expected to make over the next `hours`."""
    P, sigma, price, more = coins(p, ctx, root)
    if barrier:
        y = np.full(P.fill.shape, np.nan)
        for j in range(y.shape[1]):
            up, _, _, ret = triple_barrier(P.fill[:, j], sigma[:, j], max_bars=hours)
            y[:, j] = np.where(np.isfinite(ret), up, np.nan)
    else:
        ret = core.outcome(P, hours, funding=False)
        y = np.where(np.isfinite(ret), ret > 0, np.nan)
    X = core.matrix(P, {"coin_features": price | more if positioning else price}, ranks=False)[0]
    up = forecast(ctx, (hours, model, positioning, barrier), P, X, y, P.fresh & (sigma > 0), hours,
                  core.booster({"objective": "binary:logistic"}) if model == "xgb" else logistic())
    logc = np.log(P.close)
    return (2 * up - 1) * _mean(np.abs(logc - delay(logc, hours)), MONTH)


# --- the trades ----------------------------------------------------------------------------------------------------

def follow(move) -> np.ndarray:
    """+1 from a predicted move above COST on, -1 from one below -COST on, 0 before the first."""
    side = np.where(move > COST, 1.0, np.where(move < -COST, -1.0, np.nan))
    return np.nan_to_num(np.column_stack([_ffill(s) for s in side.T]))


def barriers(P, move, width, hours: int) -> np.ndarray:
    """+1/-1 from a predicted move beyond COST until the mark moved `width` (log, as of the entry) or `hours` passed."""
    side, logc, logf = np.zeros(move.shape), np.log(P.close), np.log(P.fill)
    for j in range(move.shape[1]):
        s = entry = wide = end = 0
        for t in np.flatnonzero(~P.hole):
            if s and (abs(logc[t, j] - entry) >= wide or t >= end):
                s = 0
            if not s and abs(move[t, j]) > COST:  # the same side again: the position simply goes on
                s, entry, wide, end = np.sign(move[t, j]), logf[t, j], width[t, j], t + hours
            side[t, j] = s
    return side


def ranked(P, move) -> np.ndarray:
    """The top fifth of `move` long and the bottom fifth short; a coin held needs to be beaten by more than COST."""
    w, side = np.zeros(move.shape), np.zeros(move.shape[1])
    for t in range(len(w)):
        ok = P.universe[t] & np.isfinite(move[t])
        if P.hole[t] or not ok.any():
            w[t] = w[t - 1]
            continue
        w[t] = lab.long_short((move[t] + COST * side)[None], ok[None])[0]
        side = np.sign(w[t])
    return w


def book(p, ctx, P, w) -> dict:
    """What `lab.evaluate` returns, on the lab's days, for the weights `w` on the grid of `P`. A row equal to the one
    before is no trade: the book drifts. Turnover, fees and funding add up over the day, exposure is its average."""
    start = ctx["start"]
    rows = (len(P.day) - 1) // (len(p.day) - 1)  # per day
    live = np.flatnonzero(~P.hole[start * rows:]) + start * rows
    new = live[np.r_[True, (w[live[1:]] != w[live[:-1]]).any(axis=1)]]
    trades = np.full(w.shape, np.nan)
    trades[new] = w[new]
    r = lab.evaluate(P, trades, start=start * rows, **ctx["cost"])
    x = {k: v.reshape(-1, rows) for k, v in r.items() if k not in ("metrics", "day")}
    out = {k: (1 + v).prod(axis=1) - 1 if k in ("net", "before_costs") else v.mean(axis=1) if k in ("gross", "net_exp")
           else v.sum(axis=1) for k, v in x.items()}
    out["metrics"] = {**lab.summary(out["net"], out), "ruined": r["metrics"]["ruined"]}
    out["day"] = p.day[start:len(p.day) - 1]
    return out


# --- the strategies: (panel, context, data root, params) -> (grid panel, weights) -------------------------------------

def direction(p, ctx, root, hours: int, model: str, positioning: bool = True):
    return coins(p, ctx, root)[0], WEIGHT * follow(expected_move(p, ctx, root, hours, model, positioning))


def barrier(p, ctx, root, model: str, hours: int = 24):
    P, sigma, *_ = coins(p, ctx, root)
    move = expected_move(p, ctx, root, hours, model, barrier=True)
    return P, WEIGHT * barriers(P, move, sigma * np.sqrt(hours), hours)


def ranking(p, ctx, root, model: str):
    P, sigma, slots, X, _ = universe(p, ctx, root)
    unit, ahead = sigma * np.sqrt(AHEAD), AHEAD // STEP
    y = np.clip(lab.neutralize(core.outcome(P, ahead), P.universe) / unit, -3, 3)
    fit = core.booster() if model == "xgb" else core.ridge()
    y, mask = (np.take_along_axis(x, slots, 1) for x in (y, P.universe & (sigma > 0)))
    z = np.full(sigma.shape, np.nan)
    np.put_along_axis(z, slots, forecast(ctx, ("rank", model), P, X, y, mask, ahead, fit), 1)
    return P, ranked(P, z * unit)


def data_root(ctx) -> str | None:
    """ctx["root"], else the `--root` this program was started with: the lab does not pass the folder on."""
    flag = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    flag.add_argument("--root")
    return ctx.get("root") or flag.parse_known_args()[0].root


def _trial(rule):
    """The rule as a lab strategy that evaluates itself; a market without minutes (the daily tests) stays flat."""
    def run(p, ctx, **params):
        root = data_root(ctx)
        if root is None and "intraday" not in ctx:
            return lab.evaluate(p, np.zeros(p.close.shape), start=ctx.get("start", 0))
        return book(p, ctx, *rule(p, ctx, root, **params))
    return run


PAIR = ("xgb", "logistic")
GRID = [("hourly_direction", {"hours": h, "model": m}, _trial(direction)) for h in (1, 4, 24) for m in PAIR] + \
       [("hourly_direction", {"hours": h, "model": m, "positioning": False}, _trial(direction))
        for h in (4, 24) for m in PAIR] + \
       [("hourly_barrier", {"model": m}, _trial(barrier)) for m in PAIR] + \
       [("hourly_rank", {"model": m}, _trial(ranking)) for m in ("xgb", "ridge")]
