"""The lab's models on dollar bars, next to the same models on hourly bars of the very same trades (TG-85).

    python -m pradolab.xs.sampled --root E:\\tgdata --out E:\\tgdata\\xs\\runs\\bars-tg85 [--device cuda]
    needs: python -m pradolab.xs.dollar build --root E:\\tgdata

The question. The hourly models (learned/hourly.py, learned/pooled.py) learn from the mark price once an hour: a quiet hour weighs as much as
a wild one. López de Prado (AFML ch. 2) samples by traded dollars instead. Does that help? Only the sampling differs here
(`KINDS`); prices are last trades everywhere, instruments, inputs, labels, settings, refit days and costs are the same.
- dollar: PER_DAY bars a day of that instrument, by its usual day's volume (xs/dollar.py).
- time: hourly bars, put together from the same fine bars.
- cusum: the dollar bars at which a CUSUM filter of 2 standard deviations fires (AFML 2.5): fewer, more different rows.
Fixed before the first run:
- Label: the triple barrier (AFML ch. 3) over HORIZON bars, about a day, one volatility unit up or down. Rows weigh by their
  average uniqueness (AFML ch. 4), since neighbours share most of their label.
- Inputs: ml/features.py and the microstructure of ml/micro.py, brought to units of the instrument's own volatility so that one
  model can read all; longer moves; the clock; Bitcoin's last moves. `more` adds funding, open interest, long/short and taker
  ratios as they were published.
- Refits every 91 days from 2021 on, on all rows whose label was known by then. xgb (core.XGB) and a line on the same inputs.
- A decision at a bar's close is filled at the close of the NEXT fine bar, some minutes later. 7 bps a side, funding as settled.
The strategies:
- direction: one model for all. The move expected is (2 P(up) - 1) x the usual move over HORIZON bars; beyond the round trip's
  cost the instrument is bought or sold and held to its barrier. `own`: a model for each instrument alone, on its own rows.
- family: a model for each family alone, on its members' rows. Families: `sector` (sectors/crypto.toml and tradfi.toml) or `chain`
  (chains.toml). Where a family has fewer than 2,000 rows so far, the model of all answers.
- basket: the direction of the family itself. Its members, weighted by share, make one index with bars of its own, cut by the
  family's dollars; one model reads the indices of all families, and its call is traded in every member.
- rank: on one clock for all, STEPS times a day (dollar: whenever the market has traded a STEPS-th of its usual day), long the
  fifth with the best expected return over a day, short the worst (hourly.ranked).
- meta: a simple rule names the side, the model only the size (AFML 3.6 and ch. 10). Rules: moving averages of 20 and 100 bars;
  against a move of 2 standard deviations from the 50-bar mean.
Coins are held while in the lab's universe (the 50 largest of the months before), stocks, metals, oil and currencies in a book
of their own. shares: 1/volatility, at most CAP each.
What to keep in mind: the maps of families were written in December 2026, with what is known by then. the 100 instruments with years of trades were picked by their size over their whole life, so levels
flatter; the difference between two samplings does not. The recorder has the others since October 2026 only: they are
traded by models that learned from the coins.
"""
import argparse
import json
import logging
import math
import os
import tempfile
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.special import erf

from ..backtest.data import DAY_MS, HOUR_MS, Bars
from ..backtest.indicators import rolling_std, sma
from ..ml import events
from ..ml.features import features, feature_names
from ..ml.labels import triple_barrier
from ..ml.weights import uniqueness
from ..record import metrics
from ..record.backfill import background
from ..record.futures import load_funding
from ..record.store import atomic_write
from . import dollar, lab, sectors
from .learned import core
from .panel import EXCHANGE

log = logging.getLogger("pradolab.bars")

KINDS = ("dollar", "time", "cusum")
PER_DAY, HORIZON, MICRO, STEPS = 25, 25, 50, 6  # dollar bars a day; bars a label looks ahead
PER_SIDE, CAP = 7e-4, 0.10
MIN_DAYS = 15  # of fine bars of an instrument
HOLE = 12 * HOUR_MS  # Binance's monthly files lack days (TG-104); the quietest coin's own longest pause is under 9 hours
FIRST, EVERY = int(np.datetime64("2021-01-01", "ms").astype(np.int64)), 91 * DAY_MS
PUBLISHED_MS = 5 * 60_000  # pooled.DELAY_MS: a positioning row is out within 5 minutes
CROWD = ("top_accounts", "top_positions", "all_accounts")


def asof(ts, values, when, max_age=None) -> np.ndarray:
    """The last value at or before each time; NaN before the first."""
    i = np.searchsorted(ts, when, "right") - 1
    ok = i >= 0
    if max_age is not None:
        ok &= when - ts[np.maximum(i, 0)] <= max_age
    return np.where(ok, values[np.maximum(i, 0)], np.nan) if len(ts) else np.full(len(when), np.nan)


def blocks(fn, n: int, lead: int, size: int = 100_000) -> np.ndarray:
    """fn(slice) over n rows a block at a time, each with the `lead` rows before it: rolling windows copy what they see."""
    return np.concatenate([fn(slice(max(a - lead, 0), a + size))[a - max(a - lead, 0):] for a in range(0, max(n, 1), size)])


def mean_of(x, n: int) -> np.ndarray:
    """sma; long windows by running sums. Only the head may be NaN."""
    if n <= 1000:
        return sma(x, n)
    out, head = np.full(len(x), np.nan), int(np.argmax(np.isfinite(x))) if len(x) else 0
    total = np.r_[0, np.cumsum(x[head:])]
    if len(total) > n:
        out[head + n - 1:] = (total[n:] - total[:-n]) / n
    return out


def std_of(x, n: int) -> np.ndarray:
    if n <= 100:
        return blocks(lambda s: rolling_std(x[s], n), len(x), n)
    return np.sqrt(np.maximum(mean_of(x * x, n) - mean_of(x, n) ** 2, 0))


def back(x, k: int) -> np.ndarray:
    """The change over the last k bars."""
    return x - np.r_[np.full(min(k, len(x)), np.nan), x[:-k]][:len(x)]


def barriers(close, sigma, horizon: int):
    """(label, its last bar, return to there), a block at a time: a year of small bars times its horizon is gigabytes."""
    size, parts = max(2_000_000 // horizon, 1), []
    for a in range(0, max(len(close), 1), size):
        y, t1, _, ret = triple_barrier(close[a:a + size + horizon], sigma[a:a + size + horizon], max_bars=horizon)
        parts.append((y[:size], np.where(t1 >= 0, t1 + a, -1)[:size], ret[:size]))
    return tuple(np.concatenate(c) for c in zip(*parts))


def bars_of(fine: dict, kind: str, grid: int = dollar.PER_DAY, per_day: int = PER_DAY) -> tuple[dict, np.ndarray]:
    """(bars, the time at which each is complete) out of `grid` fine bars a day."""
    if kind == "time":
        hour = fine["t_close"] // HOUR_MS
        cuts = np.flatnonzero(np.r_[True, hour[1:] != hour[:-1]])
        return dollar.join(fine, cuts), (hour[cuts] + 1) * HOUR_MS
    b = dollar.informed(fine, kind, grid, per_day) if kind in dollar.INFORMED else dollar.merge(fine, grid // per_day)
    return b, b["t_close"]


def inputs(symbol: str, b: dict, at, sigma, btc, funding, more, finer: int = 1) -> tuple[np.ndarray, list[str]]:
    """[bars x F]: what is known at each bar's close, in units of the instrument's own volatility. Bars `finer` times as many as
    PER_DAY also get the windows of the usual bars in the same length of time (long_*): they know all that those know."""
    def table(s):
        c = {k: v[s] for k, v in b.items()}
        return features(Bars(symbol, "dollar", 0.0, c["t_open"], c["t_close"], c["open"], c["high"], c["low"], c["close"], c["n"],
                             c["buy"] / c["close"], (c["usd"] - c["buy"]) / c["close"], c["buy"], c["usd"] - c["buy"]), 0.0, MICRO)
    logc, usual = np.log(b["close"]), sma(b["usd"], MICRO)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = dict(zip(feature_names(0.0, MICRO), blocks(table, len(logc), 1000).T))
        for k in (1, 5, 20, 50):
            f[f"ret_{k}"] = f[f"ret_{k}"] / (sigma * math.sqrt(k))
        for k in (20, 100):
            f[f"ma_{k}"] = f[f"ma_{k}"] / (sigma * math.sqrt(k))
        for k in (250, 750):  # 10 and 30 days
            f[f"ret_{k}"] = back(logc, k * finer) / (sigma * math.sqrt(k * finer))
        if finer > 1:
            r, flow = np.diff(logc, prepend=np.nan), 2 * b["buy"] - b["usd"]
            for k in (5, 20, 50):
                f[f"long_ret_{k}"] = back(logc, k * finer) / (sigma * math.sqrt(k * finer))
            for k in (20, 100):
                f[f"long_ma_{k}"] = (logc - np.log(mean_of(b["close"], k * finer))) / (sigma * math.sqrt(k * finer))
                f[f"long_vol_{k}"] = np.log(std_of(r, k * finer) / sigma)
            f["long_imb_20"] = mean_of(flow, 20 * finer) / mean_of(b["usd"], 20 * finer)
        f["vol_20"], f["vol_100"], f["range_1"] = np.log(f["vol_20"] / sigma), np.log(sigma), f["range_1"] / sigma
        for k in ("kyle", "amihud"):  # moved by a bar of the usual size, not by a million dollars
            f[k] = f[k] * usual / 1e6 / sigma
        for k in ("roll", "cs"):
            f[k] = f[k] / sigma
        f["size"] = np.log(usual)
        turn = 2 * np.pi * at / DAY_MS
        f |= {"day_sin": np.sin(turn), "day_cos": np.cos(turn), "week_sin": np.sin(turn / 7), "week_cos": np.cos(turn / 7)}
        now, day = asof(btc["t_close"], btc["log"], at), asof(btc["t_close"], btc["vol"], at)
        for h in (1, 4, 24):
            f[f"btc_{h}"] = (now - asof(btc["t_close"], btc["log"], at - h * HOUR_MS)) / (day * math.sqrt(h / 24))
        f |= dict(published(at, funding, more))
    names, out = sorted(f), np.empty((len(at), len(f)), np.float32)
    for i, n in enumerate(names):  # one after the other: a coin's years of small bars are half a gigabyte
        v = f.pop(n)
        out[:, i] = np.where(np.isfinite(v), v, np.nan)
    return out, names


def published(at, funding, more):
    """(name, [bars]) funding and positioning; NaN where the instrument has none."""
    nothing = np.full(len(at), np.nan)
    if funding is None:
        yield from (("funding", nothing), ("funding_7", nothing))
    else:
        total = np.cumsum(funding["rate"])
        yield "funding", asof(funding["ts"], funding["rate"], at)
        yield "funding_7", asof(funding["ts"], total, at) - asof(funding["ts"], total, at - 7 * DAY_MS)
    get = (lambda c, when: nothing) if more is None else (lambda c, when: asof(more["ts"], more[c], when - PUBLISHED_MS, HOUR_MS))
    for h in (1, 4, 24):
        yield f"oi_{h}", get("oi", at) - get("oi", at - h * HOUR_MS)
    for c in CROWD:
        yield c, get(c, at)
        yield f"{c}_24", get(c, at) - get(c, at - DAY_MS)
    for h in (1, 24):
        yield f"taker_{h}", (get("taker_sum", at) - get("taker_sum", at - h * HOUR_MS)) / h


def positioning(root, symbol: str) -> dict | None:
    path = metrics.path(root, symbol)
    if not os.path.exists(path):
        return None
    t = pq.read_table(path)
    out = {"ts": t["ts"].to_numpy()}
    with np.errstate(divide="ignore", invalid="ignore"):
        for c in ("oi", *CROWD, "taker_ratio"):
            v = np.log(t[c].to_numpy())
            out[c] = np.where(np.isfinite(v), v, np.nan)
    out["taker_sum"] = np.cumsum(np.nan_to_num(out.pop("taker_ratio"))) / 12  # rows of 5 minutes: hourly means add up
    return out


class World:
    """The instruments: fine bars, funding, positioning, daily marks, who may be held, and their shares."""

    def __init__(self, root, symbols=None, folder: str = "dollar"):
        self.root, self.fine, self.folder, self.grid = str(root), {}, folder, dollar.GRIDS[folder]
        with open(os.path.join(root, "bars", "dollar", "kinds.json"), encoding="utf-8") as f:
            kinds = json.load(f)
        day, listed, inside = self.panel()
        recent = {s for s, x in zip(listed, inside[day >= day[-1] - 90 * DAY_MS].T) if x.any()}
        old, *new = (dollar.names(root, e, folder=folder) for e in dollar.EXCHANGES)
        want = {s for s in old.union(*new) if s in old | recent or kinds.get(s, "COIN") != "COIN"}  # a coin that only the recorder has and
        # nobody may hold teaches nothing yet
        for s, x in self.chunks(sorted(want if symbols is None else want & set(symbols))):
            if len(x["close"]) >= MIN_DAYS * self.grid:
                day = (x["t_close"] - 1) // DAY_MS  # the finest bars stay on disk: a day's last one is enough for the marks
                k = slice(None) if folder == "dollar" or s == "BTCUSDT" else np.r_[day[1:] != day[:-1], True]
                self.fine[s] = {"t_close": x["t_close"][k], "close": x["close"][k], "usd": x["usd"][k].astype(np.float32)}
        self.names = list(self.fine)
        self.funding = load_funding(root, EXCHANGE, self.names)
        self.coin = np.array([kinds.get(s, "COIN") == "COIN" for s in self.names])
        end = max(x["t_close"][-1] for x in self.fine.values())
        self.day = np.arange(FIRST - 60 * DAY_MS, end // DAY_MS * DAY_MS + 1, DAY_MS)
        self.mark = np.column_stack([asof(x["t_close"], x["close"], self.day) for x in self.fine.values()])
        alive = np.column_stack([asof(x["t_close"], x["t_close"], self.day) for x in self.fine.values()])
        alive = self.day[:, None] - np.nan_to_num(alive) < 3 * DAY_MS
        r = np.diff(np.log(self.mark), axis=0, prepend=np.nan)
        with np.errstate(invalid="ignore"):
            self.sigma = np.column_stack([np.r_[np.full(30, np.nan), rolling_std(x[1:], 30)[29:]] if len(x) > 30 else x * np.nan for x in r.T])
            recent = np.column_stack([np.r_[np.full(10, np.nan), rolling_std(x[1:], 10)[9:]] if len(x) > 10 else x * np.nan for x in r.T])
        self.sigma = np.where(np.isfinite(self.sigma), self.sigma, recent)
        self.member = alive & (self.sigma > 0) & (~self.coin | self.universe())
        calm = np.where(self.member, 1 / np.where(self.sigma > 0, self.sigma, 1), 0.0)
        self.share = np.zeros(calm.shape)
        for book in (self.coin, ~self.coin):
            if book.any():
                self.share[:, book] = np.minimum(calm[:, book] / np.maximum(calm[:, book].sum(axis=1, keepdims=True), 1e-300), CAP)
        b = self.fine["BTCUSDT"]
        vol = asof(self.day, self.sigma[:, self.names.index("BTCUSDT")], b["t_close"])
        self.btc = {"t_close": b["t_close"], "log": np.log(b["close"]), "vol": vol}

    def chunks(self, names):
        """(symbol, its fine bars): all at once would take 3 GB."""
        n = 40 * dollar.PER_DAY // self.grid
        for i in range(0, len(names), n):
            yield from sorted(dollar.load(self.root, names[i:i + n], folder=self.folder).items())

    def panel(self) -> tuple[np.ndarray, list[str], np.ndarray]:
        path = sorted(f for f in os.listdir(os.path.join(self.root, "xs")) if f.startswith("panel-") and "top50" in f)[-1]
        with np.load(os.path.join(self.root, "xs", path)) as z:
            return z["day"], z["symbols"].tolist(), z["universe"]

    def universe(self) -> np.ndarray:
        """[days x instruments] the lab's universe; its last day goes on."""
        day, symbols, inside = self.panel()
        out, row = np.zeros((len(self.day), len(self.names)), bool), np.clip(np.searchsorted(day, self.day, "right") - 1, 0, len(day) - 1)
        for j, s in enumerate(self.names):
            if s in symbols:
                out[:, j] = inside[row, symbols.index(s)]
        return out


def family_map(world: World, by: str) -> dict[str, list[int]]:
    """{family: its instruments}, families of two or more."""
    maps = [sectors.load(n) for n in (("crypto", "tradfi") if by == "sector" else ("chains",))]
    home = {i: f for m in maps for i, f in m["asset"].items() if f not in m["excluded"]}
    out = {}
    for j, s in enumerate(world.names):
        if (f := home.get(sectors.instrument_id(s))) is not None:
            out.setdefault(f, []).append(j)
    return {f: js for f, js in sorted(out.items()) if len(js) > 1}


class Families:
    """The families as instruments: an index of the members, weighted by their shares, in bars cut by the family's dollars."""

    def __init__(self, world: World, by: str):
        self.world, self.root, self.btc, self.funding = world, world.root, world.btc, {}
        self.fine, self.members, self.grid = {}, [], dollar.PER_DAY
        for name, js in family_map(world, by).items():
            x = self.index(js)
            if len(x["close"]) >= MIN_DAYS * self.grid:
                self.fine[f"family {name}"] = x
                self.members.append(js)
        self.names = list(self.fine)
        self.coin = [world.coin[js].all() for js in self.members]

    def chunks(self, names):
        return ((s, self.fine[s]) for s in names)

    def index(self, js) -> dict:
        world, share = self.world, self.world.share[:, js]
        total, parts = share.sum(axis=1), []
        for c, (s, x) in enumerate(world.chunks([world.names[j] for j in js])):
            d = np.searchsorted(world.day, x["t_close"], "right") - 1
            w = np.where(d >= 0, share[np.maximum(d, 0), js.index(world.names.index(s))] / np.maximum(total[np.maximum(d, 0)], 1e-300), 0.0)
            k = w > 0
            parts.append(np.column_stack([x["t_close"], w * np.diff(np.log(x["close"]), prepend=np.log(x["open"][0])), x["usd"], x["buy"], x["n"]])[k])
        e = np.concatenate(parts)
        e = e[np.argsort(e[:, 0], kind="stable")]
        t, day = e[:, 0].astype(np.int64), (e[:, 0] // DAY_MS).astype(int)
        if not len(t):
            return {"close": t}
        size = dollar.usual(np.bincount(day - day[0], e[:, 2]))[day - day[0]] / dollar.PER_DAY
        e, t, size = (v[np.isfinite(size)] for v in (e, t, size))
        done = np.floor(np.cumsum(e[:, 2] / size))
        last = np.flatnonzero(np.diff(done, prepend=0) > 0)  # the event that fills a bar; what is left at the end is no bar
        if len(last) < 2:
            return {"close": last}
        first, level = np.r_[0, last[:-1] + 1], 100 * np.exp(np.cumsum(e[:, 1]))
        close, start = level[last], np.r_[100.0, level[last[:-1]]]
        add = lambda c: np.add.reduceat(e[:last[-1] + 1, c], first)  # noqa: E731
        return {"t_open": np.r_[t[0], t[last[:-1]]], "t_close": t[last], "open": start, "close": close, "usd": add(2), "buy": add(3), "n": add(4),
                "high": np.maximum(np.maximum.reduceat(level[:last[-1] + 1], first), start),
                "low": np.minimum(np.minimum.reduceat(level[:last[-1] + 1], first), start)}


class Rows:
    """All instruments' bars of one kind, one after the other: inputs, labels, and what a trade from there earns."""

    def __init__(self, world: World, kind: str, per_day: int = PER_DAY, horizon: int = HORIZON):
        self.world, self.kind, self.stats, self.of = world, kind, [], {}
        finer, n = max(per_day // PER_DAY, 1), 0
        shelf = {}  # column: (file, type); gigabytes in memory would take what the live programs need
        for s, fine in world.chunks(world.names):
            j = world.names.index(s)
            b, at = bars_of(fine, kind, world.grid, per_day)
            if not len(at):
                continue
            logc = np.log(b["close"])
            r = np.diff(logc, prepend=np.nan)
            sigma = std_of(r, 4 * horizon)
            sigma = np.where(sigma > 0, sigma, np.nan)
            y, t1, ret = barriers(b["close"], sigma, horizon)
            X, self.names = inputs(s, b, at, sigma, world.btc, world.funding.get(s), positioning(world.root, s), finer)
            usual = mean_of(np.abs(back(logc, horizon)), 30 * PER_DAY * finer)
            fill = np.minimum(np.searchsorted(fine["t_close"], at, "right"), len(at) and len(fine["close"]) - 1)
            ok = (t1 >= 0) & np.isfinite(sigma)
            if world.coin[j]:  # coins trade day and night: this long without a bar is a day that the store does not have; what happened in it is unknown
                holes = np.cumsum(np.diff(b["t_close"], prepend=b["t_close"][0]) > HOLE)
                ok &= holes[t1] == holes
            if kind == "cusum":
                ok &= np.isin(np.arange(len(at)), events.cusum(b["close"], 2 * rolling_std(r, 50)))
            row, w = np.flatnonzero(ok), np.zeros(len(at))
            if len(row) == 0:
                continue
            w[row] = uniqueness(row, t1[row])
            z = (logc - sma(logc, 50)) / std_of(logc, 50)
            fast = sma(logc, 20) - sma(logc, 100)
            side = {"trend": np.sign(np.nan_to_num(fast)), "revert": np.where(np.abs(z) > 2, -np.sign(z), 0.0)}
            for k, v in {"X": X, "j": np.full(len(at), j), "at": at, "end": np.where(t1 >= 0, at[t1], np.iinfo(np.int64).max), "y": y,
                         "ret": ret, "t1": t1, "w": w, "ok": ok, "usual": usual, "price": fine["close"][fill], "filled": fine["t_close"][fill],
                         "sigma": sigma, **side}.items():
                shelf.setdefault(k, (tempfile.TemporaryFile(), v.dtype))[0].write(np.ascontiguousarray(v))
            self.of[j], n = slice(n, n + len(at)), n + len(at)
            self.stats.append(shape(s, r, at))
        for k, (f, dtype) in shelf.items():
            setattr(self, k, np.asarray(np.memmap(f, dtype, "r+", shape=(n, len(self.names)) if k == "X" else n)))

    def columns(self, more: bool = True) -> np.ndarray:
        extra = ("funding", "oi_", "top_", "all_", "taker_")
        return np.array([i for i, n in enumerate(self.names) if more or not n.startswith(extra)])


def shape(symbol: str, r, at) -> dict:
    """How far the bars' returns are from a normal distribution and from each other's independence."""
    r = r[np.isfinite(r)]
    if len(r) < 200 or not r.std() > 0:
        return {"symbol": symbol, "n": len(r)}
    z = (r - r.mean()) / r.std()
    lag = lambda x: float(np.corrcoef(x[1:], x[:-1])[0, 1])  # noqa: E731
    return {"symbol": symbol, "n": len(r), "kurtosis": float((z ** 4).mean() - 3), "skew": float((z ** 3).mean()),
            "autocorrelation": lag(r), "volatility_clustering": lag(np.abs(r))}


# --- models -----------------------------------------------------------------------------------------------------------------

BATCH = 200_000


class Part:
    """Some rows and columns of a table too big to copy, read a batch at a time."""

    def __init__(self, X, rows, columns):
        self.X, self.rows, self.columns = X, rows, columns

    def __len__(self):
        return len(self.rows)

    def batches(self):
        for a in range(0, len(self.rows), BATCH):
            yield slice(a, a + BATCH), self.X[self.rows[a:a + BATCH]][:, self.columns]


def booster(device: str, objective: str = "binary:logistic", **more):
    def fit(X, y, w):
        import xgboost as xgb

        class Feed(xgb.DataIter):
            def __init__(self):
                super().__init__()
                self.parts = X.batches()

            def reset(self):
                self.parts = X.batches()

            def next(self, input_data):
                if (part := next(self.parts, None)) is None:
                    return 0
                input_data(data=part[1], label=y[part[0]], weight=w[part[0]])
                return 1

        d = xgb.QuantileDMatrix(Feed(), nthread=core.XGB["nthread"])
        b = xgb.train({**core.XGB, "objective": objective, "device": device, **more}, d, core.ROUNDS)
        return lambda Q: np.concatenate([b.predict(xgb.DMatrix(q, nthread=core.XGB["nthread"])) for _, q in Q.batches()])
    return fit


def line(X, y, w):
    """Weighted least squares on standardised inputs with core.ridge's penalty; a missing input counts as average."""
    n = total = square = 0.0
    for _, q in X.batches():
        q, ok = q.astype(float), np.isfinite(q)
        n, total, square = n + ok.sum(axis=0), total + np.where(ok, q, 0).sum(axis=0), square + (np.where(ok, q, 0) ** 2).sum(axis=0)
    mean = total / np.maximum(n, 1)
    sd = np.sqrt(np.maximum(square / np.maximum(n, 1) - mean ** 2, 0))
    sd = np.where(sd > 1e-9 * np.abs(mean), sd, 1.0)
    sd = np.where(sd > 0, sd, 1.0)
    scale = lambda q: np.clip(np.nan_to_num((q - mean) / sd), -10, 10)  # noqa: E731
    base, A, b = np.average(y, weights=w), np.zeros((len(X.columns),) * 2), np.zeros(len(X.columns))
    for k, q in X.batches():
        Z = scale(q)
        A += Z.T @ (Z * w[k, None])
        b += Z.T @ (w[k] * (y[k] - base))
    coef = np.linalg.solve(A + w.sum() / 100 * np.eye(len(b)), b)
    return lambda Q: np.concatenate([base + scale(q) @ coef for _, q in Q.batches()])


def walk(rows, y, use, fit, columns, weight=None, min_rows: int = 2000) -> np.ndarray:
    """Out-of-sample predictions of the rows `use`: at each refit day the rows whose label was known by then."""
    out, weight = np.full(len(y), np.nan), rows.w if weight is None else weight
    for t in range(FIRST, int(rows.at[use].max(initial=0)) + 1, EVERY):
        learn, ask = np.flatnonzero(use & (rows.end < t)), np.flatnonzero(use & (rows.at >= t) & (rows.at < t + EVERY))
        if len(learn) < min_rows or not len(ask):
            continue
        model = fit(Part(rows.X, learn, columns), y[learn].astype(np.float32), weight[learn].astype(np.float32))
        out[ask] = model(Part(rows.X, ask, columns))
    return out


def skill(rows, p) -> dict:
    """Does the forecast know anything? Log loss against the base rate of 50%, and the share of rows it orders rightly (AUC)."""
    k = np.flatnonzero(np.isfinite(p))
    if not len(k):
        return {}
    q, y, w = np.clip(p[k], 1e-3, 1 - 1e-3), rows.y[k], rows.w[k]
    order = np.argsort(q)
    down = np.cumsum(np.where(y[order] == 0, w[order], 0))
    auc = (down * np.where(y[order] == 1, w[order], 0)).sum() / max(down[-1] * w[y == 1].sum(), 1e-300)
    loss = -(w * np.where(y == 1, np.log(q), np.log(1 - q))).sum() / w.sum()
    return {"rows": len(k), "auc": float(auc), "log_loss": float(loss), "of_a_coin_toss": math.log(2)}


# --- the books --------------------------------------------------------------------------------------------------------------

def turns(rows, side, may):
    """(instrument, row in, row out, side, goes on): one bet at a time, out at the barrier; if the row of the exit asks for the same side
    again, the position goes on without a trade."""
    for j, s in rows.of.items():
        go, i = np.flatnonzero(may[s]), 0
        while i < len(go):
            a = go[i]
            b = rows.t1[s][a]
            i = np.searchsorted(go, b)
            on = i < len(go) and go[i] == b and side[s][go[i]] == side[s][a]
            yield j, s.start + a, s.start + b, side[s][a], on


def weights(rows, side, size=None) -> np.ndarray:
    """[rows] the share of the capital that a bet from there gets; 0: no bet."""
    share, day = rows.world.share, rows.world.day
    held = np.searchsorted(day, rows.at, "right") - 1
    may = (rows.at >= FIRST) & (held >= 0) & (share[np.maximum(held, 0), rows.j] > 0) & rows.ok & (side != 0)
    return np.where(may, share[np.maximum(held, 0), rows.j] * (1.0 if size is None else size), 0.0)


def bets(rows, side, size=None) -> dict:
    """The bets of each instrument's own rows, filled at the next fine bar's close. `side` [rows], 0: no bet."""
    weight = weights(rows, side, size)
    out = list(turns(rows, side, weight > 0))
    j, a, b, sd, on = (np.array(c) for c in zip(*out)) if out else (np.zeros(0, int),) * 5
    w = weight[a]
    ends = on.astype(bool) if len(on) else np.zeros(0, bool)
    begins = np.r_[False, ends[:-1]] if len(ends) else ends
    return {"j": j, "in": rows.filled[a], "out": rows.filled[b], "p_in": rows.price[a], "p_out": rows.price[b], "side": sd, "w": w,
            "fees": PER_SIDE * (np.where(begins, 0, 1) + np.where(ends, 0, 1))}


def member_bets(rows, side) -> dict:
    """The bets on families, each made in every member that may be held that day, at the member's own next price."""
    world, out = rows.world.world, []
    before = {}  # member -> it is held, and its position goes on
    for f, a, b, sd, on in turns(rows, side, rows.ok & (side != 0) & (rows.at >= FIRST)):
        t, z = rows.at[a], rows.at[b]
        share = world.share[np.searchsorted(world.day, t, "right") - 1]
        for j in rows.world.members[f]:
            x, was = world.fine[world.names[j]], before.pop((f, j), False)
            i, k = (min(np.searchsorted(x["t_close"], v, "right"), len(x["close"]) - 1) for v in (t, z))
            held = share[j] > 0 and k > i
            if was and not held:  # it left the universe while the family's position goes on: the exit it did not pay for yet
                out[was - 1][-1] += PER_SIDE
            if held:
                out.append([j, x["t_close"][i], x["t_close"][k], x["close"][i], x["close"][k], sd, share[j],
                            PER_SIDE * ((0 if was else 1) + (0 if on else 1))])
                if on:
                    before[f, j] = len(out)
    c = np.array(out, float).reshape(-1, 8).T
    return {"j": c[0].astype(int), "in": c[1].astype(np.int64), "out": c[2].astype(np.int64), "p_in": c[3], "p_out": c[4], "side": c[5], "w": c[6],
            "fees": c[7]}


def daily(world: World, b: dict, book) -> dict:
    """The bets of `book` (instruments) as daily returns: marked at each midnight, costs when they trade, funding when settled."""
    start = np.searchsorted(world.day, FIRST)
    n, parts = len(world.day), {k: np.zeros(len(world.day)) for k in ("gain", "fees", "funding", "gross", "net_exp", "turnover")}
    keep = np.flatnonzero(book[b["j"]] & (b["out"] > b["in"])) if len(b["j"]) else np.zeros(0, int)
    if len(keep):
        j, a, z, pa, pz, sw = (b[k][keep] for k in ("j", "in", "out", "p_in", "p_out", "side"))
        w = b["w"][keep]
        sw = sw * w
        d0, d1 = (np.searchsorted(world.day, t, "right") - 1 for t in (a, z))
        many = d1 - d0 + 1
        k = np.repeat(np.arange(len(keep)), many)
        d = d0[k] + np.arange(len(k)) - np.repeat(np.cumsum(many) - many, many)
        p = np.where(d == d0[k], pa[k], world.mark[d, j[k]])
        q = np.where(d == d1[k], pz[k], world.mark[np.minimum(d + 1, n - 1), j[k]])
        t = np.maximum(a[k], world.day[d]), np.minimum(z[k], world.day[d] + DAY_MS)
        paid = np.zeros(len(k))
        for s in np.unique(j):
            if (f := world.funding.get(world.names[s])) is not None:
                m, total = j[k] == s, np.r_[0, np.cumsum(f["rate"])]
                paid[m] = total[np.searchsorted(f["ts"], t[1][m], "right")] - total[np.searchsorted(f["ts"], t[0][m], "right")]
        np.add.at(parts["gain"], d, sw[k] * (q / p - 1)), np.add.at(parts["funding"], d, -sw[k] * paid)
        on = (t[1] - t[0]) / DAY_MS
        np.add.at(parts["gross"], d, np.abs(sw[k]) * on), np.add.at(parts["net_exp"], d, sw[k] * on)
        cost = b["fees"][keep] * w
        np.add.at(parts["fees"], d1, cost), np.add.at(parts["turnover"], d1, cost / PER_SIDE)
    parts = {k: v[start:-1] for k, v in parts.items()}
    before = parts.pop("gain") + parts["funding"]
    return {**parts, "before_costs": before, "net": before - parts["fees"], "day": world.day[start:-1]}


def direction(rows, p) -> np.ndarray:
    move = (2 * p - 1) * rows.usual
    return np.where(np.abs(move) > 2 * PER_SIDE, np.sign(np.nan_to_num(move)), 0.0)


def bet_size(p) -> np.ndarray:
    """AFML 10.3: 2 Phi(z) - 1 of the probability that the bet pays; none below one half."""
    q = np.clip(np.nan_to_num(p, nan=0.5), 1e-6, 1 - 1e-6)
    z = (q - 0.5) / np.sqrt(q * (1 - q))
    return np.maximum(erf(z / math.sqrt(2)), 0.0)


# --- ranking ---------------------------------------------------------------------------------------------------------------

def clock(world: World, kind: str) -> np.ndarray:
    """STEPS decisions a day: every 4 hours, or whenever the coins with a long history traded a STEPS-th of their usual day."""
    start, end = FIRST - 60 * DAY_MS, int(world.day[-1])
    if kind == "time":
        return np.arange(start, end, DAY_MS // STEPS)
    t = np.concatenate([x["t_close"] for x in world.fine.values()])
    usd = np.concatenate([x["usd"] for x in world.fine.values()])
    order = np.argsort(t, kind="stable")
    t, usd = t[order], usd[order]
    first = t[0] // DAY_MS
    per_day = np.bincount((t // DAY_MS - first).astype(int), usd)
    usual = dollar.usual(per_day)
    done = np.nan_to_num(np.cumsum(np.nan_to_num(usd / usual[(t // DAY_MS - first).astype(int)]) * STEPS))
    cuts = np.flatnonzero(np.floor(done[1:]) > np.floor(done[:-1])) + 1
    return t[cuts][(t[cuts] >= start) & (t[cuts] < end)]


class Cross:
    """The rows of all members at common times: each instrument's last bar by then, as ranks."""

    def __init__(self, rows):
        world, at = rows.world, clock(rows.world, rows.kind)
        n, self.world, self.at, self.names = len(world.names), world, at, rows.names
        day = np.searchsorted(world.day, at, "right") - 1
        self.close, self.price, last = (np.full((len(at), n), np.nan) for _ in range(3))
        for j, s in rows.of.items():
            i = np.searchsorted(rows.at[s], at, "right") - 1
            old = at - rows.at[s][np.maximum(i, 0)] > DAY_MS
            last[:, j] = np.where((i >= 0) & ~old, s.start + i, np.nan)
            fine = world.fine[world.names[j]]
            k = np.minimum(np.searchsorted(fine["t_close"], at, "right"), len(fine["close"]) - 1)
            self.price[:, j] = fine["close"][k]
        self.member = world.member[day] & np.isfinite(last) & world.coin
        self.sigma = world.sigma[day]
        t, j = np.nonzero(self.member)
        self.t, self.j = t, j
        order = np.memmap(tempfile.TemporaryFile(), np.float32, "w+", shape=(len(t), rows.X.shape[1]))
        for a, b in zip(*(lambda c: (c[:-1], c[1:]))(np.r_[0, np.cumsum(np.bincount(t, minlength=len(at)))])):  # ranks within one time
            if b > a:
                v = rows.X[last[t[a:b], j[a:b]].astype(int)]
                r = np.argsort(np.argsort(v, axis=0), axis=0).astype(np.float32)
                order[a:b] = np.where(np.isnan(v), np.nan, r / max(b - a - 1, 1) - 0.5)
        self.X, self.w = order, np.ones(len(t))
        with np.errstate(invalid="ignore", divide="ignore"):
            ahead = np.full(self.price.shape, np.nan)
            ahead[:-STEPS] = np.log(self.price[STEPS:] / self.price[:-STEPS])
            ahead = np.where(self.member, ahead, np.nan)
            mean = np.nansum(ahead, axis=1) / np.maximum(np.isfinite(ahead).sum(axis=1), 1)
            self.y = np.clip((ahead - mean[:, None]) / self.sigma, -3, 3)[t, j]
        self.end = np.where(t + STEPS < len(at), at[np.minimum(t + STEPS, len(at) - 1)] + HOUR_MS, np.iinfo(np.int64).max)
        self.at_row, self.grid = at[t], at

    def columns(self, more):
        return Rows.columns(self, more)

    def book(self, p) -> dict:
        world, move = self.world, np.full(self.price.shape, np.nan)
        move[self.t, self.j] = p
        move *= self.sigma
        w, side = np.zeros(move.shape), np.zeros(move.shape[1])
        for t in np.flatnonzero(self.grid >= FIRST):
            ok = np.isfinite(move[t])
            if ok.sum() < 10:
                w[t] = np.where(self.member[t], w[t - 1], 0)
                continue
            w[t] = lab.long_short((move[t] + 2 * PER_SIDE * side)[None], ok[None])[0]
            side = np.sign(w[t])
        r = np.nan_to_num(self.price[1:] / self.price[:-1] - 1)
        paid = np.zeros(r.shape)
        for j, s in enumerate(world.names):
            if (f := world.funding.get(s)) is not None:
                total = np.r_[0, np.cumsum(f["rate"])]
                paid[:, j] = np.diff(total[np.searchsorted(f["ts"], self.grid, "right")])
        turnover = np.abs(np.diff(w, axis=0, prepend=0)).sum(axis=1)[:-1]
        gain, funding = (w[:-1] * r).sum(axis=1), -(w[:-1] * paid).sum(axis=1)
        d = np.searchsorted(world.day, self.grid[:-1], "right") - 1
        add = lambda x: np.bincount(d, x, len(world.day))  # noqa: E731
        start, on = np.searchsorted(world.day, FIRST), np.diff(self.grid) / DAY_MS
        out = {"fees": add(turnover * PER_SIDE), "funding": add(funding), "turnover": add(turnover), "gross": add(np.abs(w[:-1]).sum(axis=1) * on),
               "net_exp": add(w[:-1].sum(axis=1) * on), "before_costs": add(gain + funding)}
        out["net"] = out["before_costs"] - out["fees"]
        return {**{k: v[start:-1] for k, v in out.items()}, "day": world.day[start:-1]}


# --- the run ---------------------------------------------------------------------------------------------------------------

def trials(world: World, device: str):
    """(family, params, {book: daily returns}, skill) one after the other."""
    books = {"coins": world.coin, "other markets": ~world.coin}
    models = {"xgb": booster(device), "line": line}
    for kind in KINDS:
        t, rows = time.time(), Rows(world, kind)
        yield "shape", {"bars": kind}, rows.stats, None
        log.info("%s: %d bars, %d inputs, %.0f s", kind, len(rows.at), len(rows.names), time.time() - t)
        done = lambda side, size=None: (lambda b: {n: daily(world, b, k) for n, k in books.items()})(bets(rows, side, size))  # noqa: E731
        everyone = None
        for more in (True, False):
            for name, fit in models.items():
                p = walk(rows, rows.y, rows.ok, fit, rows.columns(more))
                yield "direction", {"bars": kind, "model": name, "more": more}, done(direction(rows, p)), skill(rows, p)
                everyone = p if name == "xgb" and more else everyone
        if kind == "cusum":
            continue
        p = np.full(len(rows.at), np.nan)
        for j, s in rows.of.items():
            if rows.at[s][-1] - rows.at[s][0] > 730 * DAY_MS:
                mine = np.zeros(len(rows.at), bool)
                mine[s] = rows.ok[s]
                q = walk(rows, rows.y, mine, booster("cpu"), rows.columns(True))
                p[s] = q[s]
        yield "own", {"bars": kind, "model": "xgb", "more": True}, done(direction(rows, p)), skill(rows, p)
        for by in ("sector", "chain"):
            p = everyone.copy()
            for js in family_map(world, by).values():
                q = walk(rows, rows.y, rows.ok & np.isin(rows.j, js), booster(device), rows.columns(True))
                p = np.where(np.isfinite(q), q, p)
            yield "family", {"bars": kind, "by": by, "model": "xgb", "more": True}, done(direction(rows, p)), skill(rows, p)
            group = Rows(Families(world, by), kind)
            for name, fit in models.items():
                p = walk(group, group.y, group.ok, fit, group.columns(False))
                b = member_bets(group, direction(group, p))
                yield "basket", {"bars": kind, "by": by, "model": name}, {n: daily(world, b, k) for n, k in books.items()}, skill(group, p)
        for rule in ("trend", "revert"):
            side = getattr(rows, rule)
            yield "meta", {"bars": kind, "rule": rule, "model": "none"}, done(side), None
            y, on = (side * rows.ret > 2 * PER_SIDE).astype(np.int8), rows.ok & (side != 0)
            for name, fit in models.items():
                p = walk(rows, y, on, fit, rows.columns(True))
                yield "meta", {"bars": kind, "rule": rule, "model": name}, done(side, bet_size(p)), None
        cross = Cross(rows)
        cross_rows = type("R", (), {"X": cross.X, "w": cross.w, "at": cross.at_row, "end": cross.end})
        use = np.isfinite(cross.y)
        for more in (True, False):
            for name, fit in {"xgb": booster(device, "reg:squarederror"), "line": line}.items():
                p = walk(cross_rows, np.nan_to_num(cross.y), use, fit, cross.columns(more))
                yield "rank", {"bars": kind, "model": name, "more": more}, {"coins": cross.book(p)}, None
        del rows, cross, cross_rows


def record(family: str, params: dict, books: dict, known: dict | None) -> dict:
    """One trial's line for trials.json."""
    row = {"family": family, "params": params, "skill": known, "books": {}}
    for name, r in books.items():
        live = np.flatnonzero(r["gross"] > 0)
        if len(live) > 20:
            part = {k: v[live[0]:] for k, v in r.items()}
            row["books"][name] = {**lab.summary(part["net"], part), "yearly": lab.yearly(part["day"], part["net"])}
    x = row["books"].get("coins", {})
    log.info("%s %s: Sharpe %.2f, before costs %.2f, auc %.4f", family, params, x.get("sharpe", math.nan),
             x.get("sharpe_before_costs", math.nan), (known or {}).get("auc", math.nan))
    return row


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="cpu")
    a.add_argument("--symbols")
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    background()
    os.makedirs(a.out, exist_ok=True)
    world = World(a.root, a.symbols.split(",") if a.symbols else None)
    log.info("%d instruments, %d of them not coins", len(world.names), (~world.coin).sum())
    rows, nets, shapes = [], {}, {}
    for family, params, books, known in trials(world, a.device):
        if family == "shape":
            shapes[params["bars"]] = books
            continue
        for name, r in books.items():
            nets[f"{len(rows)}|{name}|net"], nets[f"{len(rows)}|{name}|before"] = r["net"], r["before_costs"]
        rows.append(record(family, params, books, known))
        atomic_write(os.path.join(a.out, "trials.json"), lambda f: f.write(json.dumps({"trials": rows, "shape": shapes}, indent=1).encode()))
    atomic_write(os.path.join(a.out, "nets.npz"), lambda f: np.savez_compressed(f, day=world.day[np.searchsorted(world.day, FIRST):-1], **nets))


if __name__ == "__main__":
    main()
