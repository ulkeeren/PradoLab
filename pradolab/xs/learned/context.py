"""Does anything besides a coin's own past help the forecast? An ablation (TG-65): the same model, target and
rebalancing, once with the features of `core.matrix` (the coin's and the market's own history) and once with a block of
others added.

Blocks (`BLOCKS`), each a function (p, ctx) -> ({name: [T x N]} per coin, {name: [T]} for the whole market), or None
when its data are missing: the trial then equals the one without the block, and a warning says so.
- `sectors`, from our own candles and sector map: the sector's share of the traded dollars and its change over 7 and 30
  days, its index return (equal weights) over 1, 7 and 30 days, the share of its coins that rose this week, how
  concentrated it is (Herfindahl), the coin's share of it; for the market the concentration across sectors and BTC's
  share. Shares compare 7-day averages of today's universe with the same coins earlier, so a new month's universe moves
  nothing. The map was drawn in December 2026: which story a coin would belong to was not always known at the time.
- `money`, `ctx["outside"]["stablecoins"]` and `["tvl"]`: growth of the dollar stablecoins over 7 and 30 days; for layer
  1 and 2 coins the growth of the dollars locked on their chain, and the same less the coin's own return (the inflow).
- `macro`, `ctx["outside"]["macro"]` and `["releases"]`: interest rates, expected inflation, dollar and the days to the
  next and since the last FOMC, CPI and payrolls (at most 30). Only the date of a release is used, never its result.
  Runs from before 2026-12-25 also had VIX, Nasdaq and oil (outside.py says why they are gone).
- `attention`, `ctx["outside"]["views"]`: page views of the coin's Wikipedia article, last day and last week against the
  last 30 days; for the market those of Bitcoin, Ethereum and Cryptocurrency.
- `sessions`, `ctx["sessions"]`: return and volatility in Asian, London and New York hours (sessions.py).
`run` has to fill ctx: `ctx["outside"] = outside.load(root)` and `ctx["sessions"] = sessions.load(root, p)`.

The model predicts each coin's rank among the day's universe by its return over the next 7 days, funding included. Ranks
keep one coin that rises 80-fold from deciding a fit. The book is the lab's top fifth against bottom fifth, held 7 days:
each day a seventh of it is renewed (Jegadeesh & Titman 1993), so no weekday is favoured. A coin's features enter as
ranks of the day. A number for the whole market cannot rank coins by itself, so it enters twice: as it is (a tree can
switch on it) and times the coin's beta rank (a line can use that too). shortcut: this asks which coins do better, never
whether the market will rise; a market-neutral book cannot use the second. Test that apart, with 300 independent weeks
at most.

Interactions of the market's state with a coin's traits follow Gu, Kelly & Xiu (RFS 2020). `ablation` is the result:
the daily rank correlation of forecast and outcome (information coefficient) and the Sharpe, with and without each
block, and the error of the difference from redrawing the same runs of days for both (stationary bootstrap,
`backtest/reality.py`).
"""
import logging
import math

import numpy as np

from .. import intraday, lab, outside
from ..panel import DAY_MS
from ..sectors import instrument_id
from . import core, sessions
from .core import _mean, delay

log = logging.getLogger("pradolab.xs")
H = 7
MODELS = {"boost": core.booster, "line": core.ridge}


def _log(x) -> np.ndarray:
    """log, NaN where there is none."""
    x = np.asarray(x, dtype=float)
    return np.log(np.where(x > 0, x, np.nan))


def _grow(x, days: int) -> np.ndarray:
    """Log growth over the last `days` rows of a [T] or [T x N] series."""
    x = _log(x)
    return x - delay(x, days)


def sectors(p, ctx):
    names, g = np.unique(p.sector, return_inverse=True)
    member = np.eye(len(names))[g]  # [N x sectors]
    u, week = p.universe, _mean(ctx["ohlcv"]["volume"], 7, 1)
    dollars = [np.where(u, np.nan_to_num(week if not d else delay(week, d)), 0.0) for d in (0, 7, 30)]
    size = [d @ member for d in dollars]
    share = [_log(s) - _log(s.sum(axis=1, keepdims=True)) for s in size]

    def average(x):  # over each sector's members in the universe
        ok = u & np.isfinite(x)
        n = ok @ member
        return np.divide(np.where(ok, x, 0.0) @ member, n, out=np.full(n.shape, np.nan), where=n > 0)

    index = np.log1p(np.maximum(average(ctx["r"]), -0.99))
    rose = core.coin_features(p, ctx)["ret_7"]
    f = {"sector_share": share[0], "sector_share_7": share[0] - share[1], "sector_share_30": share[0] - share[2],
         "sector_ret_1": index, "sector_ret_7": _mean(index, 7, 5), "sector_ret_30": _mean(index, 30, 20),
         "sector_breadth": average(np.where(np.isfinite(rose), rose > 0, np.nan)),
         "sector_hhi": np.exp(_log(dollars[0] ** 2 @ member) - 2 * _log(size[0]))}
    f = {k: v[:, g] for k, v in f.items()} | {"share_of_sector": _log(dollars[0]) - _log(size[0])[:, g]}
    b = p.symbols.index("BTCUSDT") if "BTCUSDT" in p.symbols else 0
    btc = [_log(d[:, b]) - _log(d.sum(axis=1)) for d in dollars]
    return f, {"sectors_hhi": np.nansum(np.exp(2 * share[0]), axis=1), "btc_share": btc[0],
               "btc_share_30": btc[0] - btc[2]}


def money(p, ctx):
    x = ctx.get("outside", {})
    if "stablecoins" not in x or "tvl" not in x:
        return None
    tvl, col = np.full(p.close.shape, np.nan), {instrument_id(s): j for j, s in enumerate(p.symbols)}
    for chain, coins in outside.CHAINS.items():
        for c in coins:
            if c in col and chain in x["tvl"]:
                tvl[:, col[c]] = outside.aligned(x["tvl"][chain], p.day)
    own = delay(core.coin_features(p, ctx)["ret_30"].astype(float), outside.DEFAULT_LAG)  # over the same 30 days
    supply = outside.aligned(x["stablecoins"]["USD"], p.day)
    return ({"tvl_7": _grow(tvl, 7), "tvl_30": _grow(tvl, 30), "tvl_flow_30": _grow(tvl, 30) - own},
            {"stablecoins_7": _grow(supply, 7), "stablecoins_30": _grow(supply, 30)})


def macro(p, ctx):
    x = ctx.get("outside", {})
    if set(x.get("macro", ())) != set(outside.MACRO) or "releases" not in x:  # a file from before TG-73 is not used
        return None
    v = {s: outside.aligned(d, p.day, outside.LAG.get(s, outside.DEFAULT_LAG)) for s, d in x["macro"].items()}
    inflation = v["us10y"] - v["real10y"]  # what the bond market expects over ten years
    f = {"us2y_30": v["us2y"] - delay(v["us2y"], 30), "curve": v["us10y"] - v["us2y"],
         "us10y_30": v["us10y"] - delay(v["us10y"], 30), "inflation_30": inflation - delay(inflation, 30),
         "fedfunds_90": v["fedfunds"] - delay(v["fedfunds"], 90), "dollar_30": _grow(v["dollar"], 30)}
    for kind in outside.NEWS:
        ts = np.array([-1e18] + [t for t, k in x["releases"] if k == kind and (k != "FOMC" or _scheduled(t))] + [1e18])
        i = np.searchsorted(ts, p.day, "right")
        f[f"to_{kind}"], f[f"since_{kind}"] = (np.minimum(d / DAY_MS, 30) for d in (ts[i] - p.day, p.day - ts[i - 1]))
    return {}, f


def _scheduled(ts: int) -> bool:
    """The Fed announces at 14:00 New York; the emergency cuts of March 2020 came at other times."""
    return ts == intraday.to_utc(ts - ts % DAY_MS, "newyork", (14, 0))


def attention(p, ctx):
    x = ctx.get("outside", {}).get("views")
    if x is None:
        return None

    def unusual(name):
        v = outside.aligned(outside.views(x, name), p.day)[:, None]
        v = np.where(v > 0, v, np.nan)
        return _log(v) - _log(_mean(v, 30, 20)), _log(_mean(v, 7, 5)) - _log(_mean(v, 30, 20))

    f = {k: np.full(p.close.shape, np.nan) for k in ("views_1", "views_7")}
    for j, s in enumerate(p.symbols):
        if instrument_id(s) in outside.ARTICLES:
            f["views_1"][:, [j]], f["views_7"][:, [j]] = unusual(instrument_id(s))
    return f, {f"views_{n}_7": unusual(n)[1][:, 0] for n in ("BTC", "ETH", "Cryptocurrency")}


BLOCKS = {"sectors": sectors, "money": money, "macro": macro, "attention": attention, "sessions": sessions.block}


def slots(p) -> tuple[np.ndarray, np.ndarray]:
    """([T x K] column of the k-th coin of each day's universe, [T x K] whether there is one). The tables hold these 50
    slots instead of all 400 coins: an eighth of the memory, the same training rows in the same order."""
    n = p.universe.sum(axis=1)
    mask = np.arange(max(n.max(), 1)) < n[:, None]
    col = np.zeros(mask.shape, dtype=int)
    col[mask] = np.nonzero(p.universe)[1]
    return col, mask


def table(p, ctx, name: str) -> tuple[np.ndarray, list[str]] | None:
    """([T x K x F], names) of one block, or of `core.matrix` for the name "core"; None when its data are missing."""
    key = ("context", "table", name)
    if key not in ctx:
        col = slots(p)[0]
        if name == "core":
            X, names = core.matrix(p, ctx, market=True)
            ctx[key] = X[np.arange(len(col))[:, None], col], names
            return ctx[key]
        made = BLOCKS[name](p, ctx)
        if made is None:
            log.warning("no data for the block %s: its trials equal the ones without it", name)
            ctx[key] = None
            return None
        beta = core.xs_rank(core.coin_features(p, ctx)["beta"], p.universe) - 0.5
        columns = {k: core.xs_rank(v, p.universe) - 0.5 for k, v in made[0].items()}
        columns |= {k: np.broadcast_to(v[:, None], beta.shape) for k, v in made[1].items()}
        columns |= {f"{k} x beta": v[:, None] * beta for k, v in made[1].items()}
        X = np.stack([np.take_along_axis(v, col, axis=1) for v in columns.values()], axis=2).astype(np.float32)
        ctx[key] = np.where(np.isfinite(X), X, np.nan), list(columns)
    return ctx[key]


def inputs(p, ctx, add: str) -> tuple[np.ndarray, list[str]]:
    """The core table with the blocks of `add` ("none", a name, or "all") beside it."""
    extra = {"none": (), "all": tuple(BLOCKS)}.get(add, (add,))
    got = [t for t in (table(p, ctx, n) for n in ("core", *extra)) if t is not None]
    return np.concatenate([X for X, _ in got], axis=2), [n for _, names in got for n in names]


def target(p, ctx) -> np.ndarray:
    """[T x K] rank of each coin's next 7 days among the day's universe, -0.5 to 0.5."""
    if ("context", "target") not in ctx:
        rank = core.xs_rank(core.outcome(p, H), p.universe) - 0.5
        ctx["context", "target"] = np.take_along_axis(rank, slots(p)[0], axis=1)
    return ctx["context", "target"]


def forecast(p, ctx, model: str, add: str) -> np.ndarray:
    """[T x K] out-of-sample forecasts of `target`."""
    if ("context", model, add) not in ctx:
        X, y, mask = inputs(p, ctx, add)[0], target(p, ctx), slots(p)[1]
        ctx["context", model, add] = core.walk_forward(X, y, mask, H, MODELS[model]())
    return ctx["context", model, add]


def book(p, ctx, model: str, add: str) -> np.ndarray:
    col, mask = slots(p)
    score = np.full(p.close.shape, np.nan)
    t, k = np.nonzero(mask)
    score[t, col[t, k]] = forecast(p, ctx, model, add)[t, k]
    w = lab.long_short(score, p.universe)
    w[~np.isfinite(score).any(axis=1)] = np.nan  # before the first model, and on a data hole
    return np.nan_to_num(_mean(w, H, 1))


GRID = [("context", {"model": m, "add": a}, book) for a in ("none", *BLOCKS, "all") for m in MODELS]


# --- the result ----------------------------------------------------------------------------------------------------

def daily_ic(guess, y) -> np.ndarray:
    """[T] rank correlation between forecast and outcome across each day's coins (NaN with fewer than 10)."""
    ok = np.isfinite(guess) & np.isfinite(y)
    a, b = (np.where(ok, core.xs_rank(np.where(ok, v, np.nan), ok), np.nan) for v in (guess, y))
    enough = ok.sum(axis=1) >= 10
    out = np.full(len(y), np.nan)
    a, b = (v[enough] - np.nanmean(v[enough], axis=1, keepdims=True) for v in (a, b))
    with np.errstate(divide="ignore", invalid="ignore"):
        out[enough] = np.nansum(a * b, axis=1) / np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    return out


def paired(x, base, stat, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(difference, its standard error, two-sided p-value) of `stat` between two daily series on the same days. Every
    redrawn
    history copies the same runs of days from both: what they share cancels. `stat(mean, mean of squares)`."""
    from ...backtest.reality import block_length, day_counts
    both = np.column_stack([x, base])
    block = max(block_length(both[:, 0] - both[:, 1]), 2.0 * H)  # outcomes overlap for a week
    c = day_counts(len(both), block, n_boot, np.random.default_rng(seed)) / len(both)
    value = lambda m, s: stat(m[..., 0], s[..., 0]) - stat(m[..., 1], s[..., 1])  # noqa: E731
    diff, luck = value(both.mean(axis=0), (both ** 2).mean(axis=0)), value(c @ both, c @ both ** 2)
    return float(diff), float(luck.std()), float((np.sum(np.abs(luck - diff) >= abs(diff)) + 1) / (n_boot + 1))


def sharpe(mean, square):
    var = square - mean ** 2
    sd = np.sqrt(np.maximum(var, 0))
    return np.divide(mean, sd, out=np.zeros(np.shape(mean)), where=sd > 0) * math.sqrt(lab.YEAR)


def ablation(p, ctx, trials: list[dict], net) -> list[dict]:
    """One row per model and block: the information coefficient and the Sharpe after costs with the block, and what the
    block
    changed, each as (difference, standard error, p-value). `trials` and `net` come from `lab.run_trials` over GRID."""
    y, rows = target(p, ctx), []
    col = {(m["params"]["model"], m["params"]["add"]): i for i, m in enumerate(trials) if m["family"] == "context"}
    for (model, add), i in col.items():
        ic, base = (daily_ic(forecast(p, ctx, model, a), y)[ctx["start"]:] for a in (add, "none"))
        ok = np.isfinite(ic) & np.isfinite(base)
        zero, only = np.zeros(ok.sum()), lambda m, s: m  # noqa: E731
        mean, se, _ = paired(ic[ok], zero, only)
        rows.append({"model": model, "add": add, "ic": mean, "ic_t": mean / se, "sharpe": trials[i]["sharpe"]})
        if add != "none":
            rows[-1] |= {"d_ic": paired(ic[ok], base[ok], only),
                         "d_sharpe": paired(net[:, i], net[:, col[model, "none"]], sharpe)}
    return rows
