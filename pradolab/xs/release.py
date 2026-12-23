"""Trading the number itself: rules that react to WHAT a scheduled US release said (TG-67).

`macro/expect.py` gives the surprise of each release; `score` > 0 means the numbers speak for higher interest rates (hot
inflation, strong jobs, falling unemployment). The rules, for BTC and ETH with half of the equity each, their limits
fixed before the first run:
- surprise: |score| >= HOT: short after a hawkish surprise, long after a dovish one.
- surprise_confirmed: the same, only if the coin has moved that way since the release.
- small_surprise_fade: |score| < SMALL: against the coin's first move, which then had no news behind it.
Sources: Pinchuk, "Bitcoin Does Not Hedge Inflation" (arXiv 2301.10117, 2023) finds Bitcoin about 24 bps lower per
standard deviation of inflation surprise. The evidence is split: Benigno & Rosa, "The Bitcoin-Macro Disconnect" (New
York Fed Staff Report 1052, 2023) find intraday Bitcoin prices unrelated to monetary and macro news, and Karau,
"Monetary Policy and Bitcoin" (Bundesbank DP 41/2021), demand for Bitcoin rising after a US tightening. In US Treasuries
the price adjusts within a minute and spreads stay wide for 5 to 15 (Balduzzi, Elton & Green, JFQA 2001), hence the rule
for small surprises, our own. Being long volatility over a release needs options; perpetuals pay the direction only, so
there is no such rule here.

Time: our reader knows the number `lag` seconds after the release: 60, the main case, or 5, the optimistic one. The
order arrives ORDER_MS later, and prices seen at the decision are ORDER_MS old. Out after `hold` minutes: 5 or 60.
Fills are on the stored aggTrades (`binance_futures_hist`, BTC and ETH since 2020-01-01):
- gross return: from the last trade before our order arrives to the last trade before the exit;
- slippage: the worst price any taker on our side paid within the second after each arrival, never under the lab's flat
  rate.
  shortcut: that is a small order's cost; a big one eats the thinned-out book and needs the order book's history.
- A coin without trades there is priced at the mark's open of the next full minute after the arrival, at the flat
  slippage; `trades["real"]` tells the two apart and the metrics give the share (`on_marks`).
A trade is booked on the lab's daily row it falls into; none reaches the next one.

The pool is what `learned/release.py` learns from: per release BTC, ETH and the coins of that day's universe with the
largest 30-day volume, COINS in all. The rules trade its first two columns.
"""
import math
import os
from dataclasses import dataclass, field

import numpy as np
import pyarrow.parquet as pq

from ..backtest.data import hour_trades
from ..macro import expect
from ..record import metrics
from ..record.futures import MINUTE_MS, load_funding, mark_path
from ..record.wal import HOUR_MS, hour_start
from . import lab
from .classics.factors import _mean
from .intraday import SYMBOLS, _sign
from .panel import DAY_MS, EXCHANGE

HOT, SMALL = 1.0, 0.5
LAGS, HOLDS = (5, 60), (5, 60)  # seconds to know the number, minutes to hold
ORDER_MS = 300
COINS = 10
TRADES = "binance_futures_hist"
STALE_MS = 60_000
# where a price is needed, ms after the release: at the release, at each decision (as old as our feed), at each fill
AT = sorted({0} | {s * 1000 - ORDER_MS for s in LAGS}
            | {s * 1000 + ORDER_MS + h * MINUTE_MS for s in LAGS for h in (0, *HOLDS)})
BEFORE = 1440  # minutes of marks before the release
AFTER = 2 + max(HOLDS)  # and after it: the last mark a trade can need opens in this minute


# --- decisions: pure, the same in the backtest and live ---------------------------------------------------------------

def surprise(score: float, move: float) -> int:
    """The side of one coin: `score` from expect.score, `move` the coin's return since the release."""
    return -_sign(score) if abs(score) >= HOT else 0


def surprise_confirmed(score: float, move: float) -> int:
    side = surprise(score, move)
    return side if side * move > 0 else 0


def small_surprise_fade(score: float, move: float) -> int:
    return -_sign(move) if abs(score) < SMALL else 0


def book(rule, score: float, moves) -> list[float]:
    """The signed share of the equity in each of SYMBOLS, given each coin's move since the release."""
    return [rule(score, m) / len(SYMBOLS) for m in moves]


# --- the data ---------------------------------------------------------------------------------------------------------

def quotes(c: dict, at) -> np.ndarray:
    """[times x 3] from one coin's trades `c` (sorted by time): the last price before each time, the highest price a
    buying taker paid within the second after it and the lowest a selling one got (later than that if nobody traded).
    NaN where the nearest trade is more than STALE_MS away."""
    ts, px, out = c["ts"], c["price"], np.full((len(at), 3), np.nan)
    for i, t in enumerate(at):
        k, end = np.searchsorted(ts, (t, t + STALE_MS))
        if k and t - ts[k - 1] <= STALE_MS:
            out[i, 0] = px[k - 1]
        for col, sold, worst in ((1, False, np.max), (2, True, np.min)):
            hit = k + np.flatnonzero(c["is_sell"][k:end] == sold)
            if len(hit):
                out[i, col] = worst(px[hit[ts[hit] <= max(t + 1000, ts[hit[0]])]])
    return out


def _flow(c: dict, start: int, end: int) -> tuple[float, float]:
    """(share of the traded value bought minus sold by takers, traded value) in [start, end)."""
    k = slice(*np.searchsorted(c["ts"], (start, end)))
    usd = c["price"][k] * c["qty"][k]
    total = usd.sum()
    return (float(np.where(c["is_sell"][k], -usd, usd).sum() / total) if total > 0 else math.nan), float(total)


@dataclass
class Releases:
    """Arrays are [releases x COINS x ...]; column 0 is BTC, 1 ETH."""
    ts: np.ndarray  # [R] ms
    info: list  # [R] what each release said: a row of expect.joint
    coins: np.ndarray  # symbol, "" where the universe has fewer
    row: np.ndarray  # [R] the panel row whose midnight is the last one before the release
    quote: np.ndarray  # [... x len(AT) x 3] see quotes
    flow: np.ndarray  # [... x len(LAGS) x 2] see _flow, from the release to each decision
    opens: np.ndarray  # [... x AFTER + 1] the mark's open of each minute from the release's own on
    past: np.ndarray  # [... x 4] from marks before the release: return and volatility of the last hour, then of the day
    crowd: np.ndarray  # [R x 2 x 3] BTC, ETH: a day's log change of open interest, log long/short of all, of the top
    funding: dict = field(default_factory=dict)  # {symbol: {"ts", "rate"}}

    def score(self) -> np.ndarray:
        return np.array([e["score"] for e in self.info])

    def move(self, lag: int) -> np.ndarray:
        """Each coin's return from the release to what we see at the decision; on marks only from 60 seconds on."""
        q = self.quote[:, :, :, 0]
        real = q[:, :, AT.index(lag * 1000 - ORDER_MS)] / q[:, :, AT.index(0)] - 1
        mark = self.opens[:, :, lag // 60] / self.opens[:, :, 0] - 1 if lag >= 60 else np.nan
        return np.where(np.isfinite(real), real, mark)

    def trip(self, lag: int, hold: int) -> dict:
        """What $1 long earns in every coin before costs and funding (`ret`), the measured slippage of a long's and of a
        short's entry and exit (0 on marks), the funding a long pays, and whether real trades priced it."""
        first = lag * 1000 + ORDER_MS
        a, b = (np.moveaxis(self.quote[:, :, AT.index(t)], 2, 0) for t in (first, first + hold * MINUTE_MS))
        real = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
        m = -(-first // MINUTE_MS)
        ret = np.where(real, b[0] / a[0], self.opens[:, :, m + hold] / self.opens[:, :, m]) - 1
        slip = {1: (a[1] / a[0] - 1, 1 - b[2] / b[0]), -1: (1 - a[2] / a[0], b[1] / b[0] - 1)}
        paid = np.zeros(ret.shape)
        for i, j in zip(*np.nonzero(self.coins != "")):
            f = self.funding.get(self.coins[i, j])
            if f is not None:
                t = self.ts[i] + (first if real[i, j] else m * MINUTE_MS)
                paid[i, j] = f["rate"][slice(*np.searchsorted(f["ts"], (t, t + hold * MINUTE_MS), "right"))].sum()
        return {"ret": ret, "slip": {s: [np.where(real, x, 0.0) for x in v] for s, v in slip.items()}, "funding": paid,
                "real": real}


def pool(p, volume, ts) -> tuple[np.ndarray, np.ndarray]:
    """([R x COINS] symbols, [R] panel rows): BTC, ETH, then the largest by mean volume of the 30 days before."""
    rows = np.searchsorted(p.day, ts, "right") - 1
    mean, coins = _mean(volume, 30, 20), np.full((len(ts), COINS), "", dtype="<U24")
    coins[:, :len(SYMBOLS)] = SYMBOLS
    rest = ~np.isin(p.symbols, SYMBOLS)
    for i, t in enumerate(rows):
        while t and p.hole[t]:  # a hole empties the universe of a day; the coins did not change
            t -= 1
        ok = np.flatnonzero(p.universe[t] & rest & np.isfinite(mean[t]))
        best = ok[np.argsort(-mean[t, ok], kind="stable")][:COINS - len(SYMBOLS)]
        coins[i, len(SYMBOLS):len(SYMBOLS) + len(best)] = [p.symbols[j] for j in best]
    return coins, rows


def _read_trades(root, ts: int, coins, quote, flow):
    """Fill one release's `quote` and `flow` from the stored trades of its hours."""
    start, end = ts - STALE_MS, ts + AT[-1] + STALE_MS
    parts = [hour_trades(root, TRADES, h, set(coins) - {""}, start, end, columns=("price", "qty", "is_sell")) or {}
             for h in range(hour_start(start), end, HOUR_MS)]
    for j, s in enumerate(coins):
        got = [g[s] for g in parts if s in g]
        if got:
            c = {k: np.concatenate([g[k] for g in got]) for k in got[0]}
            quote[j] = quotes(c, ts + np.array(AT))
            flow[j] = [_flow(c, ts, ts + lag * 1000 - ORDER_MS) for lag in LAGS]


def _read_marks(root, symbol: str, ts):
    """([n x AFTER + 1] opens, [n x 4] past) of one coin around the releases `ts`."""
    opens, past = np.full((len(ts), AFTER + 1), np.nan), np.full((len(ts), 4), np.nan)
    path = mark_path(root, EXCHANGE, symbol)
    if not os.path.exists(path):
        return opens, past
    t = pq.read_table(path, columns=["ts", "open"],
                      filters=[("ts", ">=", int(ts[0]) - DAY_MS), ("ts", "<=", int(ts[-1]) + DAY_MS)])
    minute, px = t["ts"].to_numpy(), t["open"].to_numpy()
    order = np.argsort(minute, kind="stable")
    minute, px = minute[order], px[order]
    for i, r in enumerate(ts):
        a, b = np.searchsorted(minute, (r - BEFORE * MINUTE_MS, r + AFTER * MINUTE_MS + 1))
        w = np.full(BEFORE + AFTER + 1, np.nan)
        w[(minute[a:b] - r) // MINUTE_MS + BEFORE] = px[a:b]
        opens[i] = w[BEFORE:]
        log = np.log(w[:BEFORE + 1])  # the last one is the open of the release's own minute: before the number
        for k, n in enumerate((60, BEFORE)):
            step = np.diff(log[-1 - n:]) ** 2
            with np.errstate(invalid="ignore"):
                past[i, 2 * k:2 * k + 2] = log[-1] - log[-1 - n], np.sqrt(np.nansum(step) / np.isfinite(step).sum())
    return opens, past


def _read_crowd(root, ts) -> np.ndarray:
    out = np.full((len(ts), len(SYMBOLS), 3), np.nan)
    for j, s in enumerate(SYMBOLS):
        if os.path.exists(metrics.path(root, s)):
            t = pq.read_table(metrics.path(root, s),
                              columns=["ts", "oi", "all_accounts", "top_positions"]).sort_by("ts")
            when, oi, every, top = (t[c].to_numpy() for c in t.column_names)
            now, old = (np.searchsorted(when, ts - d, "right") - 1 for d in (5 * MINUTE_MS, DAY_MS + 5 * MINUTE_MS))
            ok = (old >= 0) & (ts - when[now] < HOUR_MS) & (ts - DAY_MS - when[old] < HOUR_MS)
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.log(np.column_stack([oi[now] / oi[old], every[now], top[now]]))
            out[ok, j] = np.where(np.isfinite(x), x, np.nan)[ok]
    return out


def load(root, p, volume, cache=None, progress=None) -> Releases:
    """Every US release in the panel's days. Reading the trades takes minutes, so prices are kept in `cache` (ROOT/xs/);
    a new release or another pool of coins reads them all again. shortcut: extend the file once this runs daily."""
    info = [e for e in expect.joint(expect.surprises(root)) if p.day[0] <= e["ts"] < p.day[-1]]
    ts = np.array([e["ts"] for e in info], dtype=np.int64)
    if not len(ts):
        raise SystemExit(f"no US releases under {root}/macro (run: python -m pradolab.macro update)")
    coins, row = pool(p, volume, ts)
    r, n = coins.shape
    first, last = (np.datetime64(int(d), "ms").astype("datetime64[D]") for d in p.day[[0, -1]])
    path = os.path.join(cache or os.path.join(root, "xs"), f"releases-{first}-{last}.npz")
    data = None
    if os.path.exists(path):
        z = np.load(path)
        if np.array_equal(z["ts"], ts) and np.array_equal(z["coins"], coins) and z["at"].tolist() == AT:
            data = {k: z[k] for k in ("quote", "flow", "opens", "past", "crowd")}
    if data is None:
        data = {"quote": np.full((r, n, len(AT), 3), np.nan), "flow": np.full((r, n, len(LAGS), 2), np.nan),
                "opens": np.full((r, n, AFTER + 1), np.nan), "past": np.full((r, n, 4), np.nan),
                "crowd": _read_crowd(root, ts)}
        for i in range(r):
            _read_trades(root, int(ts[i]), coins[i], data["quote"][i], data["flow"][i])
            if progress:
                progress(i + 1, r, "releases")
        for s in np.unique(coins[coins != ""]):
            at = np.nonzero(coins == s)
            data["opens"][at], data["past"][at] = _read_marks(root, str(s), ts[at[0]])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path[:-4] + ".tmp.npz", ts=ts, coins=coins, at=AT, **data)
        os.replace(path[:-4] + ".tmp.npz", path)
    symbols = [str(s) for s in np.unique(coins[coins != ""])]
    return Releases(ts, info, coins, row, **data, funding=load_funding(root, EXCHANGE, symbols))


def data(p, ctx) -> Releases:
    if "release" not in ctx:
        ctx["release"] = load(ctx["root"], p, ctx["ohlcv"]["volume"])
    return ctx["release"]


# --- booking ----------------------------------------------------------------------------------------------------------

def mean_se(x, group) -> tuple[float, float]:
    """The mean of x and its standard error when the values of one `group` move together (cluster-robust)."""
    if not len(x):
        return math.nan, math.nan
    g = np.unique(group, return_inverse=True)[1]
    m, n = float(np.mean(x)), g.max() + 1
    return m, float(np.sqrt((np.bincount(g, x - m) ** 2).sum() * n / (n - 1))) / len(x) if n > 1 else math.nan


def evaluate(p, ctx, w, lag: int, hold: int, *, fee_bps: float = 5.0, slippage_bps: float = 2.0) -> dict:
    """What `lab.evaluate` returns, for the shares of equity `w` [releases x COINS] bought (below 0: sold) `lag` seconds
    after each release and closed `hold` minutes later. Metrics per trade (one coin, in and out) as in
    `intraday.evaluate`, plus releases, net_bps, the standard errors clustered by release, slippage_bps per side and
    on_marks."""
    x, start = ctx["release"], ctx["start"]
    edge = p.day[start:] + int(p.meta.get("lag_min", 60)) * MINUTE_MS  # row k holds [edge[k], edge[k + 1])
    out = {k: np.zeros(len(edge) - 1)
           for k in ("net", "before_costs", "turnover", "fees", "funding", "gross", "net_exp")}
    k = np.searchsorted(edge, x.ts, "right") - 1
    t = x.trip(lag, hold)
    i, j = np.nonzero((np.nan_to_num(w) != 0) & np.isfinite(t["ret"]) & ((k >= 0) & (k < len(edge) - 1))[:, None])
    size, side, ratio = np.abs(w[i, j]), np.sign(w[i, j]), 1 + t["ret"][i, j]
    slip = [np.maximum(np.where(side > 0, up[i, j], down[i, j]), slippage_bps / 1e4)
            for up, down in zip(t["slip"][1], t["slip"][-1])]  # at the entry, at the exit
    gross, paid = side * t["ret"][i, j], side * t["funding"][i, j]
    cost = fee_bps / 1e4 * (1 + ratio) + slip[0] + slip[1] * ratio
    for name, v in (("net", gross - paid - cost), ("before_costs", gross - paid), ("turnover", 1 + ratio),
                    ("fees", cost), ("funding", paid), ("gross", np.full(len(i), hold / 1440)),
                    ("net_exp", side * hold / 1440)):
        np.add.at(out[name], k[i], size * v)
    net = gross - paid - cost
    (g, g_se), (n, n_se) = mean_se(gross, i), mean_se(net, i)
    mean = lambda v: float(np.mean(v)) if len(i) else math.nan  # noqa: E731
    out["metrics"] = {**lab.summary(out["net"], out), "ruined": None,  # minutes at a gross of 1: no day loses all
                      "trades_per_year": len(i) / len(out["net"]) * lab.YEAR, "win_rate": mean(net > 0),
                      "gross_bps": g * 1e4, "funding_bps": mean(paid) * 1e4,
                      "breakeven_bps": mean(gross - paid) / 2 * 1e4,
                      "releases": len(np.unique(i)), "trades": len(i), "gross_se_bps": g_se * 1e4, "net_bps": n * 1e4,
                      "net_se_bps": n_se * 1e4, "slippage_bps": mean(slip) * 1e4, "on_marks": mean(~t["real"][i, j])}
    out["day"] = p.day[start:len(p.day) - 1]
    out["trades"] = {"release": i, "coin": j, "gross": gross, "net": net, "real": t["real"][i, j]}
    return out


def _trial(rule):
    def run(p, ctx, lag, hold):
        x = data(p, ctx)
        w = np.zeros(x.coins.shape)
        w[:, :len(SYMBOLS)] = [book(rule, s, m) for s, m in zip(x.score(), x.move(lag)[:, :len(SYMBOLS)])]
        return evaluate(p, ctx, w, lag, hold, **ctx["cost"])
    return run


GRID = [("surprise", {"lag": lag, "hold": hold}, _trial(surprise)) for lag in LAGS for hold in HOLDS] + \
       [(rule.__name__, {"lag": 60, "hold": hold}, _trial(rule)) for rule in (surprise_confirmed, small_surprise_fade)
        for hold in HOLDS]
