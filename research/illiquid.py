r"""Where do our gains come from, easy coins or difficult ones? Avramov, Cheng and Metzker's question to our own models and rules (TG-94).

    python -m research.illiquid --root E:\tgdata --out E:\tgdata\xs\runs\illiquid-tg94 --cache FOLDER [--rules]
    needs: FOLDER with the forecasts-*.pkl of research/hold_spread.py. --rules: the daily coin rules of signals.catalogue() as well.

"Machine Learning vs. Economic Restrictions" (Management Science 2023): without microcaps and distressed stocks a neural net's spread loses half of its return or
more, and costs take the rest. Ours: `direction` of xs/sampled.py (TG-85), 25 and 175 bars ahead, and every daily rule. Nothing is trained here.
Each midnight the instruments that may be held are cut in thirds by what is known by then:
- volume: dollars a day, mean of the 30 days before. spread: a proxy from 30 days of bars, Corwin-Schultz or Roll, whichever ranks the instruments more like their true
  spreads (looked up before any return was). age: days since the first trade (the store begins in 2020: what is older is equally old).
Fixed before the first run:
- Trials: XGBoost, 2 horizons x 3 traits = 6 pairs, a book that trades the EASIEST third only against the book of all, 7 bps a side, coins, 2021 on.
- It pays to keep to easy coins if the mean gain in Sharpe over the 6 is above zero with p < 5% (blocks of 20 days, the same days for all) AND so at double costs;
  a single pair with p < 5% after Holm and a gain at double costs.
- The paper's claim holds for us if the easiest third's Sharpe is below the hardest third's, mean of the 6, p < 5%. The gains survive in easy coins if the mean Sharpe
  of the 6 easy books is above zero with p < 5%, also at double costs.
- Counted nowhere: 200 random thirds (a third of the coins is a worse book than all, whichever third it is); the line; fall (how far below the year's best price, for the
  paper's distressed firms); days of high and low volatility of Bitcoin (its VIX); the daily rules; other markets, which have a year of trades.
What a trade costs, instead of 7 bps for all: the fee of 5, half the spread, and what the order moves the price.
- Half the spread: measured in our own record of trades, three hours of one day in every quarter since 2021: the usual gap between a trade that hit the ask and the next
  that hit the bid within a second. Against the top of our own order book record the same number comes out. A line through the logs on dollars a day and volatility
  gives it for every coin and day.
- Moving the price: IMPACT x a day's volatility x sqrt(order / dollars a day), the square-root law (Toth and others 2011). IMPACT 0.5: walking through our book record
  of 20 instruments with orders of 10 to 300 thousand dollars costs 0 to 0.8 times that root, 0.5 is above most of them.
The line of costs is drawn through all years at once: it prices the trades, no rule reads it.
Added after the first run, counted nowhere: `hindsight` (--panel FILE alone). The coins with years of dollar bars were picked by their size over their whole life. Did the
young ones that were picked do better than the young ones that were not, and would a plain trend have earned more in them?
"""
import argparse
import json
import logging
import os
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq

from pradolab.backtest.data import DAY_MS
from pradolab.ml import micro
from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import dollar, lab, sampled
from pradolab.xs.panel import DailyPanel
from pradolab.xs.sectors import OTHER
from research.chain_models import HORIZONS, alone, holm, p_of
from research.coin_cap import BLOCK, COST, DRAWS, limited, sharpe
from research.coin_cap import world as daily_world
from research.hold_spread import forecasts

log = logging.getLogger("pradolab.illiquid")

TRAITS, MORE = ("volume", "spread", "age"), ("fall",)
PARTS = ("easy", "middle", "hard")
FEE, IMPACT, CAPITAL = 5.0, 0.5, (1e4, 1e5, 1e6, 1e7)  # bps a side; of the square root; dollars
RANDOM, WINDOW = 200, 750  # random thirds; 30 days of 25 bars


# --- what is known about an instrument at midnight --------------------------------------------------------------------------

def known(root, world) -> dict:
    """{trait: [days x instruments]}: dollars a day, both spread proxies, age in days, price over the year's best; NaN where not known yet."""
    out = {k: np.full((len(world.day), len(world.names)), np.nan) for k in ("volume", "cs", "roll", "age", "fall")}
    first = listed(root)
    for s, x in world.chunks(world.names):
        j, b = world.names.index(s), sampled.bars_of(x, "dollar", world.grid)[0]
        day = (x["t_close"] - 1) // DAY_MS
        grid = np.arange(day[0], max(day[-1], world.day[-1] // DAY_MS) + 1)
        row = world.day // DAY_MS - grid[0]
        ok = row >= 0
        out["volume"][ok, j] = dollar.usual(np.bincount(day - day[0], x["usd"], len(grid)))[row[ok]]
        bars = SimpleNamespace(high=b["high"], low=b["low"], close=b["close"])
        out["cs"][:, j], out["roll"][:, j] = (sampled.asof(b["t_close"], f(bars, WINDOW), world.day) for f in (micro.corwin_schultz, micro.roll))
        born = min(first.get(s, np.inf), x["t_open"][0])
        out["age"][:, j] = np.where(world.day > born, (world.day - born) / DAY_MS, np.nan)
        price = sampled.asof(x["t_close"], x["close"], grid * DAY_MS)
        out["fall"][ok, j] = (price / best(price, 365))[row[ok]]
    return out


def listed(root) -> dict:
    """{coin: the first midnight after a day with trades}, of the lab's daily candles."""
    path = sorted(f for f in os.listdir(os.path.join(root, "xs")) if f.startswith("ohlcv-"))[-1]
    start = int(np.datetime64(path[6:16], "ms").astype(np.int64))
    with np.load(os.path.join(root, "xs", path)) as z:
        some = z["volume"] > 0
        return {s: start + int(some[:, j].argmax()) * DAY_MS for j, s in enumerate(z["symbols"].tolist()) if some[:, j].any()}


def best(x, n: int) -> np.ndarray:
    """The highest of the last n values, this one included."""
    return np.array([np.nanmax(x[max(i + 1 - n, 0):i + 1], initial=-np.inf) for i in range(len(x))])


def thirds(x, member, easy_is_high: bool = True) -> np.ndarray:
    """[days x instruments] 0 the easiest third of those that may be held that day, 1, 2 the hardest; -1 not held or not known."""
    out = np.full(x.shape, -1, np.int8)
    for d in range(len(x)):
        k = np.flatnonzero(member[d] & np.isfinite(x[d]))
        k = k[np.argsort(-x[d, k] if easy_is_high else x[d, k], kind="stable")]
        out[d, k] = np.arange(len(k)) * 3 // max(len(k), 1)
    return out


# --- what a trade costs -----------------------------------------------------------------------------------------------------

def half_spread(ts, price, sell) -> float:
    """Half the usual gap, in bps, between a trade that hit the ask and its neighbour that hit the bid within a second; NaN with fewer than 20."""
    k = np.flatnonzero((sell[1:] != sell[:-1]) & (np.diff(ts) <= 1000))
    gap = 1e4 * (np.where(sell[k], price[k + 1] / price[k], price[k] / price[k + 1]) - 1)
    return float(np.median(gap[gap > 0]) / 2) if (gap > 0).sum() >= 20 else np.nan


def measured(root, names) -> list:
    """[(day in ms, symbol, half the spread in bps)]: the middle one of three hours of one day a quarter."""
    out = []
    for date in (f"{y}-{m:02d}-15" for y in range(2021, 2027) for m in (2, 5, 8, 11)):
        found = {}
        for exchange in ("binance_futures_hist", "binance_futures_hist_tradfi"):
            for hour in ("02", "10", "18"):
                path = os.path.join(root, "trades", f"exchange={exchange}", f"date={date}", f"hour={hour}", "part-0.parquet")
                if not os.path.exists(path):
                    continue
                t = pq.ParquetFile(path, read_dictionary=["symbol"]).read(columns=["symbol", "ts", "price", "is_sell"])
                s = t["symbol"].combine_chunks()
                code, symbols = s.indices.to_numpy(), s.dictionary.to_pylist()
                order = np.argsort(code, kind="stable")
                ends = np.r_[np.flatnonzero(np.diff(code[order], prepend=-1)), len(order)]
                columns = [t[c].to_numpy() for c in ("ts", "price", "is_sell")]
                for a, b in zip(ends[:-1], ends[1:]):
                    found.setdefault(symbols[code[order[a]]], []).append(half_spread(*(c[order[a:b]] for c in columns)))
        out += [(int(np.datetime64(date, "ms").astype(np.int64)), s, float(np.nanmedian(v))) for s, v in found.items() if s in names and np.isfinite(v).any()]
    return out


def line_of(half, volume, sigma) -> dict:
    """log(half) on a constant, the log of dollars a day and of volatility; `lift`: what makes the mean right, not only the median."""
    X = lambda v, s: np.column_stack([np.ones(len(v)), np.log(v / 1e8), np.log(s / 0.05)])  # noqa: E731
    y = np.log(half)
    b = np.linalg.lstsq(X(volume, sigma), y, rcond=None)[0]
    e = y - X(volume, sigma) @ b
    return {"b": b.tolist(), "lift": float(np.exp(e).mean()), "r2": float(1 - e.var() / y.var()), "n": len(y)}


def half_of(line: dict, volume, sigma) -> np.ndarray:
    a, v, s = line["b"]
    return line["lift"] * np.exp(a) * (volume / 1e8) ** v * (sigma / 0.05) ** s


def a_side(half, sigma, volume, order) -> np.ndarray:
    """The cost of one trade of `order` dollars, as a share of it."""
    return (FEE + half) / 1e4 + IMPACT * sigma * np.sqrt(order / volume)


# --- the models on dollar bars ----------------------------------------------------------------------------------------------

def part(rows, side, third, which) -> dict:
    """The bets of a book that trades only what is in the third `which` at that moment."""
    day = np.maximum(np.searchsorted(rows.world.day, rows.at, "right") - 1, 0)
    return sampled.bets(rows, np.where(third[day, rows.j] == which, side, 0.0))


def dearer(world, b: dict, half, volume, capital: float) -> dict:
    """The same bets, each at the cost of its own instrument on its own day."""
    d = np.searchsorted(world.day, b["in"], "right") - 1
    cost = a_side(half[d, b["j"]], world.sigma[d, b["j"]], volume[d, b["j"]], b["w"] * capital)
    return {**b, "fees": b["fees"] / sampled.PER_SIDE * np.where(np.isfinite(cost), cost, sampled.PER_SIDE)}


def numbers(world, b: dict, book, half, volume) -> tuple[dict, dict]:
    """(daily returns, what a table needs) of the bets of `book`."""
    r = sampled.daily(world, b, book)
    k = np.flatnonzero(book[b["j"]] & (b["out"] > b["in"]))
    n = b["fees"][k] / sampled.PER_SIDE
    made, d = b["side"][k] * (b["p_out"][k] / b["p_in"][k] - 1), np.searchsorted(world.day, b["in"][k], "right") - 1
    row = {"sharpe": alone(r["net"]), "before": alone(r["before_costs"]), "double": alone(r["net"] - r["fees"]), "profit": float(r["net"].sum()),
           "profit_before": float(r["before_costs"].sum()), "fees": float(r["fees"].sum()), "gross": float(r["gross"].mean()), "vol": float(r["net"].std() * np.sqrt(lab.YEAR)),
           "bets": int(n.sum() / 2), "per_bet": float(2e4 * (b["w"][k] * made).sum() / max((b["w"][k] * n).sum(), 1e-300)),
           "half_spread": float(np.nanmean(half[d, b["j"][k]])) if len(k) else np.nan, "yearly": lab.yearly(r["day"], r["net"])}
    for c in (0.0, *CAPITAL):
        x = sampled.daily(world, dearer(world, b, half, volume, c), book)
        row[f"at {c:.0e}"] = alone(x["net"])
        row[f"cost {c:.0e}"] = float(1e4 * x["fees"].sum() / max(r["turnover"].sum(), 1e-300))  # bps a side
    return r, row


def models(root, out, cache):
    table, nets, spare = [], {}, None
    for h, rows in forecasts(root, HORIZONS, "cpu", cache):
        world = rows.world
        if spare is None:
            spare = known(root, world)
            lines = priced(root, out, world, spare)
        half = np.column_stack([half_of(lines.get("coins" if c else "other markets", lines["coins"]), spare["volume"][:, j], world.sigma[:, j]) for j, c in enumerate(world.coin)])
        for book, mine in (("coins", world.coin), ("other markets", ~world.coin)):
            member = (world.share > 0) & mine
            cut = {t: thirds(spare[t], member) for t in ("volume", "age", "fall")}
            cut["spread"] = thirds(spare[lines["proxy"]], member, False)
            for model, p in rows.p.items():
                side = np.where(mine[rows.j], sampled.direction(rows, p), 0.0)
                todo = {("all", "all"): sampled.bets(rows, side)} | {(t, name): part(rows, side, cut[t], i) for t in (*TRAITS, *MORE) for i, name in enumerate(PARTS)}
                for (trait, name), b in todo.items():
                    r, row = numbers(world, b, mine, half, spare["volume"])
                    nets |= {f"{book}|{h}|{model}|{trait}|{name}|{k}": r[k] for k in ("net", "fees", "before_costs")}
                    table.append({"book": book, "horizon": h, "model": model, "trait": trait, "part": name, **row})
                log.info("%s %d %s: all %+.2f, by volume %s", book, h, model, table[-13]["sharpe"], [round(x["sharpe"], 2) for x in table[-12:-9]])
                if book == "coins" and model == "xgb":
                    luck = []
                    for i in range(RANDOM):
                        x = np.broadcast_to(np.random.default_rng(i).random(len(world.names)), member.shape)
                        luck.append(alone(sampled.daily(world, part(rows, side, thirds(x, member), 0), mine)["net"]))
                    nets[f"random|{h}"] = np.array(luck)
        nets["day"] = world.day[np.searchsorted(world.day, sampled.FIRST):-1]
        btc = world.sigma[:, world.names.index("BTCUSDT")]
        usual = np.array([np.nanmedian(btc[max(i - 365, 0):i + 1]) if i > 30 else np.nan for i in range(len(btc))])
        nets["wild"] = (btc > usual)[np.searchsorted(world.day, sampled.FIRST):-1]
        del rows
    atomic_write(os.path.join(out, "nets.npz"), lambda f: np.savez_compressed(f, **nets))
    return table, nets, lines


def priced(root, out, world, spare) -> dict:
    """The line of half-spreads for coins and for the others, and which proxy ranks the instruments more like the spreads that were measured."""
    path = os.path.join(out, "spreads.json")
    if not os.path.exists(path):
        found = measured(root, set(world.names))
        atomic_write(path, lambda f: f.write(json.dumps(found).encode()))
    with open(path, encoding="utf-8") as f:
        found = json.load(f)
    at = [(np.searchsorted(world.day, t, "right") - 1, world.names.index(s), v) for t, s, v in found]
    at = [(d, j, v) for d, j, v in at if world.share[d, j] > 0 and np.isfinite(spare["volume"][d, j])]
    d, j, v = (np.array(c) for c in zip(*at))
    lines = {name: line_of(v[k], spare["volume"][d[k], j[k]], world.sigma[d[k], j[k]]) for name, k in (("coins", world.coin[j]), ("other markets", ~world.coin[j])) if k.sum() > 20}
    agree = {}
    for name in ("volume", "cs", "roll"):
        x = spare[name][d, j]
        each = [np.corrcoef(*(np.argsort(np.argsort(c[k])) for c in (x, v)))[0, 1] for q in np.unique(d)
                if (k := (d == q) & world.coin[j] & np.isfinite(x)).sum() >= 10]
        agree[name] = float(np.mean(each))
    lines |= {"agree": agree, "proxy": max(("cs", "roll"), key=agree.get)}
    log.info("half-spreads: %s", lines)
    third = thirds(spare["volume"], (world.share > 0) & world.coin)[d, j]
    lines["by third"] = {name: [float(np.median(v[third == i])), float(np.mean(v[third == i])), float(np.quantile(v[third == i], 0.95))] for i, name in enumerate(PARTS)}
    return lines


# --- the daily rules --------------------------------------------------------------------------------------------------------

def pieces(b, held, R, funding, mask) -> tuple[np.ndarray, np.ndarray]:
    """([days] what the part `mask` of the books `b` [days x coins] earns before costs, [days x coins] what it trades). `held`: what each row has become by the next."""
    w, was = b * mask, np.vstack([np.zeros(b.shape[1]), (held * mask)[:-1]])
    return (w * (R - funding)).sum(axis=1), np.abs(w - was)


def rules(root, out, lines) -> dict:
    """Every daily rule cut the same way; the Sharpe ratios [rules x parts] and, for the bootstrap, the daily returns."""
    from pradolab.xs import signals
    p, start, _, ctx = daily_world(root)
    ctx.update(start=start, cost=COST)
    v, rows = ctx["ohlcv"], slice(start, len(p.day) - 1)
    volume = np.column_stack([dollar.usual(x) for x in np.nan_to_num(v["volume"]).T])
    born = np.where((v["volume"] > 0).any(axis=0), (v["volume"] > 0).argmax(axis=0), len(p.day))
    bars = [SimpleNamespace(high=a, low=c) for a, c in zip(v["high"].T, v["low"].T)]
    sigma = np.column_stack([sampled.rolling_std(np.nan_to_num(x), 30) for x in ctx["r"].T])
    proxy = np.column_stack([micro.corwin_schultz(x, 30) for x in bars])
    cut = {"volume": thirds(volume, p.universe), "spread": thirds(proxy, p.universe, False),
           "age": thirds(np.arange(len(p.day))[:, None] - born.astype(float), p.universe),
           "fall": thirds(p.close / np.column_stack([best(x, 365) for x in p.close.T]), p.universe)}
    half = half_of(lines["coins"], volume, sigma)[rows]
    R, funding = np.nan_to_num(ctx["R"][rows]), np.nan_to_num(p.funding[rows])
    names, net, table = [], [], []
    todo = [("all", "all", np.ones(R.shape, bool))] + [(t, n, cut[t][rows] == i) for t in (*TRAITS, *MORE) for i, n in enumerate(PARTS)]
    for s in signals.catalogue():
        if s.model != "rule" or s.group.startswith("learned"):
            continue
        w = np.asarray(s.fn(p, ctx, **s.params), float)
        b = limited(p, w, ctx["R"], start)
        flat = lab.evaluate(p, b, start=start, R=ctx["R"], **COST)
        b = b[rows]
        if flat["metrics"]["ruined"] or not b.any():
            log.info("%s left out: %s", s.name, flat["metrics"]["ruined"])
            continue
        held, mine, row = b * (1 + R) / (1 + flat["net"][:, None]), [], {"name": s.name}
        for trait, name, mask in todo:
            gain, trade = pieces(b, held, R, funding, mask)
            fees = trade.sum(axis=1) * sampled.PER_SIDE
            cost = {c: np.nansum(trade * a_side(half, sigma[rows], volume[rows], trade * c), axis=1) for c in (0.0, *CAPITAL)}
            mine.append(gain - fees)
            row[f"{trait}|{name}"] = {"sharpe": alone(gain - fees), "before": alone(gain), "double": alone(gain - 2 * fees), "profit": float((gain - fees).sum()),
                                      "turnover": float(trade.sum() / len(trade) * lab.YEAR), **{f"at {c:.0e}": alone(gain - x) for c, x in cost.items()}}
        names.append(s.name)
        net.append(np.column_stack(mine))
        table.append(row)
        if len(names) % 20 == 0:
            log.info("%d rules", len(names))
    atomic_write(os.path.join(out, "rules.npz"), lambda f: np.savez_compressed(f, day=p.day[rows], net=np.array(net, np.float32), names=names,
                                                                                parts=[f"{t}|{n}" for t, n, _ in todo]))
    atomic_write(os.path.join(out, "rules.json"), lambda f: f.write(json.dumps(table, indent=1).encode()))
    return {"parts": [f"{t}|{n}" for t, n, _ in todo], "net": np.array(net), "table": table}


# --- were the coins picked with hindsight? ----------------------------------------------------------------------------------

def hindsight(p, have, born, start: int, days=(1, 5, 30)) -> list[dict]:
    """For each third by age, the coins that `have` [coins] dollar bars and the others: how much of the universe they are, what one made a day from fill to fill, and what
    going with the move of the last 1, 5 and 30 days made before costs (bps a day; coins weigh by 1 / volatility)."""
    third, r, out = thirds(p.day[:, None] - born, p.universe), lab.signal_returns(p), []
    vol = np.vstack([np.full((29, r.shape[1]), np.nan), np.std(np.lib.stride_tricks.sliding_window_view(r, 30, axis=0), axis=-1)])
    R, rows = lab.hold_returns(p) - np.nan_to_num(p.funding), slice(start, len(p.day) - 1)
    for i, name in enumerate(PARTS):
        for picked in (True, False):
            k = (third == i) & (have == picked) & np.isfinite(R) & (vol > 0)
            row = {"age": name, "picked": picked, "share": float(k[rows].sum() / (third[rows] == i).sum()), "made": float(1e4 * R[rows][k[rows]].mean())}
            w = np.where(k, 1 / np.where(vol > 0, vol, 1), 0)
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
            for n in days:
                side = np.zeros(R.shape)
                side[n:] = np.nan_to_num(np.sign(p.close[n:] / p.close[:-n] - 1))
                x = (w * side * np.where(k, R, 0)).sum(axis=1)[rows][k[rows].any(axis=1)]
                row[f"trend {n}"], row[f"sharpe {n}"] = float(1e4 * x.mean()), alone(x)
            out.append(row)
    return out


# --- the verdicts -----------------------------------------------------------------------------------------------------------

def drawn(x, seed: int = 0) -> np.ndarray:
    """[DRAWS x k] the Sharpe ratios of the columns of x on drawn blocks of days, the same days for all and in every call."""
    rng, n = np.random.default_rng(seed), len(x)
    return np.array([sharpe(x[((rng.integers(n, size=n // BLOCK + 1)[:, None] + np.arange(BLOCK)) % n).ravel()[:n]]) for _ in range(DRAWS)])


def verdict(value, draws) -> dict:
    """The mean of the columns, and how sure it is."""
    mean = draws.mean(axis=1)
    return {"mean": float(np.mean(value)), "interval": np.quantile(mean, [0.025, 0.975]).tolist(), "p": float(p_of(mean[:, None])[0])}


def judge(nets, model: str = "xgb", book: str = "coins") -> dict:
    """The easiest third against all and against the hardest, and alone: 2 horizons x 3 traits."""
    keys = [(h, t) for h in HORIZONS for t in TRAITS]
    get = lambda name, k: np.column_stack([nets[f"{book}|{h}|{model}|{'all' if name == 'all' else t}|{name}|{k}"] for h, t in keys])  # noqa: E731
    net = {n: get(n, "net") for n in ("all", "easy", "hard")}
    double, draws = {n: sharpe(x - get(n, "fees")) for n, x in net.items()}, {n: drawn(x) for n, x in net.items()}
    out = {"easy alone": {**verdict(sharpe(net["easy"]), draws["easy"]), "double": float(double["easy"].mean())}, "pairs": [{"horizon": h, "trait": t} for h, t in keys]}
    for name in ("all", "hard"):
        gain, d, twice = sharpe(net["easy"]) - sharpe(net[name]), draws["easy"] - draws[name], double["easy"] - double[name]
        out[f"against {name}"] = {**verdict(gain, d), "double": float(twice.mean())}
        for x, *v in zip(out["pairs"], gain, p_of(d), holm(p_of(d)), twice):
            x[name] = dict(zip(("gain", "p", "holm", "double"), map(float, v)))
    a, alone_, hard = out["against all"], out["easy alone"], out["against hard"]
    out["it pays to keep to easy coins"] = a["mean"] > 0 and a["p"] < 0.05 and a["double"] > 0
    out["the gains come from the hard ones"] = hard["mean"] < 0 and hard["p"] < 0.05
    out["the gains survive in the easy ones"] = alone_["mean"] > 0 and alone_["p"] < 0.05 and alone_["double"] > 0
    return out


def report(table, nets, lines, got):
    print(f"half-spreads, a line through {lines['coins']['n']} coin-days: {np.round(lines['coins']['b'], 2)}, R2 {lines['coins']['r2']:.2f}; agreement of ranks with the true ones: "
          f"{ {k: round(v, 2) for k, v in lines['agree'].items()} }; the proxy is {lines['proxy']}")
    print(f"half the spread, bps (median, mean, 95%) by thirds of volume: { {k: np.round(v, 2).tolist() for k, v in lines['by third'].items()} }")
    for book in dict.fromkeys(t["book"] for t in table):
        mine = [t for t in table if t["book"] == book]
        costs = [f"at {c:.0e}" for c in (0.0, *CAPITAL)]
        print(f"\n{book}; 'at': Sharpe with each coin's own costs, for an account of so many dollars\n{'ahead':>5} {'model':<5}{'trait':<8}{'part':<7}{'Sharpe':>7}{'before':>7}{'x2':>7}"
              f"{'profit':>8}{'bets':>7}{'bps a bet':>10}{'half-sp.':>9}" + "".join(f"{c:>9}" for c in costs) + f"{'cost@1e5':>9}")
        for t in mine:
            whole = next(x for x in mine if (x["horizon"], x["model"], x["part"]) == (t["horizon"], t["model"], "all"))
            print(f"{t['horizon']:>5} {t['model']:<5}{t['trait']:<8}{t['part']:<7}{t['sharpe']:>+7.2f}{t['before']:>+7.2f}{t['double']:>+7.2f}{t['profit'] / whole['profit']:>8.0%}{t['bets']:>7}"
                  f"{t['per_bet']:>10.1f}{t['half_spread']:>9.2f}" + "".join(f"{t[c]:>+9.2f}" for c in costs) + f"{t['cost 1e+05']:>9.1f}")
    for model, g in got.items():
        print(f"\n{model}{', the trials' if model == 'xgb' else ', counted nowhere'}")
        for x in g["pairs"]:
            print(f"{x['horizon']:>5} {x['trait']:<8}" + "".join(f"  easy - {n}: {x[n]['gain']:+.2f} (p {x[n]['p']:.3f}, Holm {x[n]['holm']:.3f}, x2 {x[n]['double']:+.2f})" for n in ("all", "hard")))
        for name in ("against all", "against hard", "easy alone"):
            x = g[name]
            print(f"  {name:<13} {x['mean']:+.2f}, 95% [{x['interval'][0]:+.2f}, {x['interval'][1]:+.2f}], p {x['p']:.3f}, at double costs {x['double']:+.2f}")
        print("  " + "; ".join(f"{k}: {'YES' if v else 'no'}" for k, v in g.items() if isinstance(v, bool)))
    for h in HORIZONS:
        luck, x, wild = nets[f"random|{h}"], nets[f"coins|{h}|xgb|all|all|net"], nets["wild"]
        print(f"\n{h} bars, xgb: a random third makes {luck.mean():+.2f} (5% to 95%: {np.quantile(luck, 0.05):+.2f} to {np.quantile(luck, 0.95):+.2f}); better than so many of them: "
              + ", ".join(f"{t['trait']} {t['part']} {(luck < t['sharpe']).mean():.0%}" for t in table
                          if (t["book"], t["horizon"], t["model"]) == ("coins", h, "xgb") and t["part"] in ("easy", "hard")))
        print(f"  all coins on days after high volatility {alone(x[wild]):+.2f} ({wild.mean():.0%} of days, {x[wild].sum() / x.sum():.0%} of the profit), after low {alone(x[~wild]):+.2f}")


def report_rules(got) -> dict:
    """The mean rule, and the 20 that did best (chosen afterwards, so their level flatters; where it comes from is the question)."""
    net, parts = got["net"], got["parts"]
    level = np.array([sharpe(x) for x in net])
    best_ = np.argsort(-level[:, 0])[:20]
    out = {}
    for name, k in (("all rules", np.arange(len(net))), ("best 20", best_)):
        print(f"\n{len(k)} daily rules, {name}: mean Sharpe\n{'':<15}{'Sharpe':>7}{'before':>7}{'x2':>7}{'profit':>8}{'turnover':>9}" + "".join(f"{f'at {c:.0e}':>9}" for c in (0.0, *CAPITAL)))
        mean = lambda p, c: np.nanmean([got["table"][i][p][c] for i in k])  # noqa: E731, B023
        for p in parts:
            print(f"{p:<15}{mean(p, 'sharpe'):>+7.2f}{mean(p, 'before'):>+7.2f}{mean(p, 'double'):>+7.2f}{mean(p, 'profit') / mean('all|all', 'profit'):>8.0%}{mean(p, 'turnover'):>9.0f}"
                  + "".join(f"{mean(p, f'at {c:.0e}'):>+9.2f}" for c in (0.0, *CAPITAL)))
        draws = np.nanmean([drawn(net[i]) for i in k], axis=0)
        for t in TRAITS + MORE:
            a, b = parts.index(f"{t}|easy"), parts.index(f"{t}|hard")
            x = verdict(np.nanmean(level[k, a] - level[k, b]), (draws[:, a] - draws[:, b])[:, None])
            out[f"{name}|{t}"] = x
            print(f"  {t}: easy - hard {x['mean']:+.2f}, 95% [{x['interval'][0]:+.2f}, {x['interval'][1]:+.2f}], p {x['p']:.3f}")
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--cache")
    a.add_argument("--rules", action="store_true")
    a.add_argument("--panel")
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    background()
    os.makedirs(a.out, exist_ok=True)
    if a.panel:
        p = DailyPanel.load(a.panel)
        p.universe &= np.array([s != OTHER for s in p.sector])
        first, have = listed(a.root), dollar.names(a.root, dollar.HISTORY)
        got = hindsight(p, np.array([s in have for s in p.symbols]), np.array([first.get(s, np.inf) for s in p.symbols]), int(np.searchsorted(p.day, sampled.FIRST)))
        for x in got:
            print(f"{x['age']:<7}{'picked' if x['picked'] else 'others':<7}{x['share']:>5.0%} of the third, {x['made']:+6.1f} bps a day; "
                  + ", ".join(f"trend of {n} days {x[f'trend {n}']:+.1f} ({x[f'sharpe {n}']:+.2f})" for n in (1, 5, 30)))
        return atomic_write(os.path.join(a.out, "hindsight.json"), lambda f: f.write(json.dumps(got, indent=1).encode()))
    table, nets, lines = models(a.root, a.out, a.cache)
    got = {model: judge(nets, model) for model in ("xgb", "line")}
    report(table, nets, lines, got)
    if a.rules:
        got["rules"] = report_rules(rules(a.root, a.out, lines))
    atomic_write(os.path.join(a.out, "trials.json"), lambda f: f.write(json.dumps(table, indent=1).encode()))
    atomic_write(os.path.join(a.out, "result.json"), lambda f: f.write(json.dumps({"costs": lines, **got}, indent=1).encode()))


if __name__ == "__main__":
    main()
