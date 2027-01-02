r"""Tomorrow's winners out of past returns alone: the statistical arbitrage of Krauss, Do and Huck on our coins (TG-94).

    python -m research.rank_arb --root E:\tgdata --panel E:\tgdata\xs\panel-2020-01-01-2026-12-15-top50-map1.npz --out E:\tgdata\xs\runs\rankarb-tg94 --cache FOLDER [--device cuda]
    needs: python -m pradolab.xs.dollar build.

"Deep neural networks, gradient-boosted trees, random forests: Statistical arbitrage on the S&P 500" (EJOR 2017): more than 0.45% a day before costs from nothing but
returns over the last 1 to 240 days, fading after 2001. Ours, the same set-up:
- Inputs: the returns over the last 1, 2 ... 20, 40, 60 ... 240 days, 31 numbers; missing where a coin is younger. Target: does the coin beat the median coin over the day
  of holding that follows? Learnt on at most the three years before, every 91 days (the paper: every year), on days whose holding had ended by then.
- trees: 100 boosted trees of depth 3, a step of 0.1, half of the inputs at each split. forest: 1,000 trees of depth 10, sqrt(inputs) at each split (the depth that Ghosh and others
  2021 found best for this set-up; the paper's settings are from memory, its text could not be opened). net: scikit-learn's, 31-10-5 cells (the paper's shape without its dropout), stopped early.
  three: the mean of the chances.
- Every day long the fifth of the coins with the highest chance, short the fifth with the lowest, equal money (of 50 coins 10 each, the paper's number). 7 bps a side, funding.
Two kinds of day, fixed like the rest before the first run:
- day: the calendar's. The lab's panel, the 50 largest coins of the months before (408 in all, dead ones included); MARK prices at midnight, filled an hour later.
- dollar day: one each time the market has traded the dollars of a usual day (`clock` of xs/sampled.py), out of the last trades of our dollar bars; filled at the next fine bar.
  These are 100 coins picked by their size over their whole life, so their level flatters.
Trials: (trees, forest, three) x (day, dollar day) = 6. It passes if the mean Sharpe ratio of the 6 after costs is above zero with p < 5% (bootstrap of blocks of 20
days, the same days for all) AND above zero at double costs; a single one with p < 5% after Holm and above zero at double costs.
Counted nowhere: net alone; reversal: no model, yesterday's losers against yesterday's winners; same close: filled at the very price that the inputs end with, as in
the paper, which nobody can have; markets: the same on the 25 markets of xs/markets.py (stocks, bonds, currencies, gold) from 1990 on, returns in units of each market's volatility,
filled at the next close, 1 to 2 bps a side, learnt anew once a year as in the paper (a forest takes 45 s; changed from 91 days before any result was seen).
Single US stocks are not in our store.
"""
import argparse
import json
import logging
import os
from types import SimpleNamespace

import numpy as np

from pradolab.backtest.data import DAY_MS
from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import lab, markets, sampled, turns
from pradolab.xs.panel import DailyPanel
from pradolab.xs.sectors import OTHER
from research.chain_models import holm, p_of
from research.coin_cap import sharpe
from research.illiquid import drawn, verdict

log = logging.getLogger("pradolab.rankarb")

LAGS = np.r_[1:21, 40:241:20]
MODELS, TRIALS = ("trees", "forest", "net"), ("trees", "forest", "three")
EVERY, LEARN = 91, 3 * 365  # days
TREES = {"objective": "binary:logistic", "eta": 0.1, "max_depth": 3, "colsample_bynode": 0.5, "tree_method": "hist", "seed": 7, "nthread": 2}
FOREST = {"objective": "binary:logistic", "eta": 1.0, "max_depth": 10, "num_parallel_tree": 1000, "subsample": 0.63, "colsample_bynode": 1 / np.sqrt(len(LAGS)),
          "tree_method": "hist", "seed": 7, "nthread": 2}


def table(p) -> tuple[np.ndarray, np.ndarray]:
    """([days x instruments x lags] what is known at each close, [days x instruments] 1: beat the median of that day's members from fill to fill, 0: did not, NaN)."""
    X = np.full((*p.close.shape, len(LAGS)), np.nan, np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i, k in enumerate(LAGS):
            X[k:, :, i] = p.close[k:] / p.close[:-k] - 1
        r = np.where(p.universe, lab.hold_returns(p), np.nan)
        y = np.where(np.isfinite(r), r > np.nanmedian(np.where(np.isfinite(r).any(1, keepdims=True), r, 0.0), axis=1, keepdims=True), np.nan)
    return X, y


def boosted(settings: dict, rounds: int, device: str):
    def fit(X, y):
        import xgboost as xgb
        b = xgb.train({**settings, "device": device}, xgb.QuantileDMatrix(X, y, nthread=2), rounds)
        return lambda Q: b.predict(xgb.DMatrix(Q, nthread=2))
    return fit


def net(X, y):
    from sklearn.neural_network import MLPClassifier
    mean, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
    scale = lambda Q: np.clip(np.nan_to_num((Q - mean) / sd), -5, 5)  # noqa: E731
    m = MLPClassifier((31, 10, 5), early_stopping=True, random_state=7).fit(scale(X), y)
    return lambda Q: m.predict_proba(scale(Q))[:, 1]


def walk(p, fit, start: int, learn: int = LEARN, every: int = EVERY) -> np.ndarray:
    """[days x instruments] the chance to beat the median, out of sample: at each refit the days whose holding was over by that close."""
    X, y = table(p)
    out = np.full(y.shape, np.nan)
    for t in range(start, len(y), every):
        a, b = max(t - learn, 0), t - 1  # day t - 2 ends at the fill of day t - 1
        know = np.isfinite(y[a:b]) & np.isfinite(X[a:b, :, 0])
        ask = p.universe[t:t + every] & np.isfinite(X[t:t + every, :, 0])
        if know.sum() >= 1000 and ask.any():
            part = np.full(ask.shape, np.nan)
            part[ask] = fit(X[a:b][know], y[a:b][know])(X[t:t + every][ask])
            out[t:t + every] = part
    return out


def earned(p, score, start: int) -> dict:
    """The fifth with the best score against the fifth with the worst, as daily returns by the calendar."""
    w = lab.long_short(score, p.universe)
    r = lab.evaluate(p, w, start=start)
    day = r["day"] // DAY_MS
    at = np.arange(day[0], day[-1] + 1)
    out = {k: np.bincount(day - day[0], r[k], len(at)) for k in ("net", "before_costs", "fees", "turnover")}
    return {**out, "day": at * DAY_MS, "steps": len(day)}


def dollar_days(world) -> SimpleNamespace:
    """The coins' dollar bars as a panel whose rows are days of the market's dollars instead of days of the calendar."""
    at = sampled.clock(world, "dollar")[::sampled.STEPS]
    coins = [s for s, c in zip(world.names, world.coin) if c]
    close, fill, funding = (np.zeros((len(at), len(coins))) for _ in range(3))
    alive = np.zeros(close.shape, bool)
    for j, s in enumerate(coins):
        x = world.fine[s]
        close[:, j] = sampled.asof(x["t_close"], x["close"], at)
        alive[:, j] = at - np.nan_to_num(sampled.asof(x["t_close"], x["t_close"], at)) < DAY_MS
        fill[:, j] = x["close"][np.minimum(np.searchsorted(x["t_close"], at, "right"), len(x["close"]) - 1)]
        if (f := world.funding.get(s)) is not None:
            total = np.r_[0, np.cumsum(f["rate"])][np.searchsorted(f["ts"], at, "right")]
            funding[:-1, j] = np.diff(total)
    day = np.searchsorted(world.day, at, "right") - 1
    member = (world.share > 0)[np.maximum(day, 0)][:, world.coin] & (day >= 0)[:, None] & alive
    return SimpleNamespace(day=at, symbols=coins, close=close, fill=np.where(np.isfinite(close), fill, np.nan), funding=funding, universe=member,
                           hole=np.zeros(len(at), bool))


def other_markets(root) -> tuple[SimpleNamespace, np.ndarray, int]:
    """(the 25 markets as a panel: the price that a signal sees is today's close, the fill is the next one; their costs; the first day traded). Returns in units of a 1% day, by the
    volatility known before."""
    m = markets.load(root)
    r, unit = np.nan_to_num(m.r), np.full(m.r.shape, np.nan)
    for i in range(len(m.name)):
        on = np.flatnonzero(np.isfinite(m.r[:, i]))
        v = turns.volatility(m.r[on, i])
        unit[on[1:], i] = 0.01 / v[:-1]
    live = np.isfinite(m.r)
    open_ = live.sum(1) >= 10  # days on which most of the world is closed are no days
    r, unit, live = (r * np.nan_to_num(unit))[open_], unit[open_], live[open_]
    level = np.cumprod(1 + r, axis=0)
    first = np.array([np.argmax(np.isfinite(u)) for u in unit.T])
    member = live & (np.arange(len(r))[:, None] >= first + 260)
    fill = np.vstack([level[1:], level[-1:]])
    size = np.nan_to_num(unit)
    return (SimpleNamespace(day=m.day[open_], symbols=list(m.name), close=level, fill=fill, funding=np.zeros(r.shape), universe=member, hole=np.zeros(len(r), bool)),
            np.array([turns.COST[k] for k in m.kind]) / 1e4 * size, int(np.searchsorted(m.day[open_], np.datetime64("1990-01-01", "ms").astype(np.int64))))


def market_book(p, cost, score, start: int) -> dict:
    """The same book in the other markets: a unit is a 1% day, each at its own cost for what one unit takes."""
    w = np.nan_to_num(lab.long_short(score, p.universe))
    R = np.nan_to_num(lab.hold_returns(p))
    before, fees = (w * R).sum(1), (np.abs(np.diff(w, axis=0, prepend=0)) * cost).sum(1)
    return {"day": p.day[start:-1], "before_costs": before[start:-1], "fees": fees[start:-1], "net": (before - fees)[start:-1], "steps": len(p.day) - 1 - start}


def chances(p, start: int, device: str, cache, name: str, learn: int = LEARN, every: int = EVERY) -> dict:
    """{model: chances}, `three` their mean; what the folder `cache` has is not trained again."""
    out = {}
    for model, fit in (("trees", boosted(TREES, 100, device)), ("forest", boosted(FOREST, 1, device)), ("net", net)):
        path = os.path.join(cache, f"{name.replace(' ', '-')}-{model}.npy")
        if not os.path.exists(path):
            x = walk(p, fit, start, learn, every)
            atomic_write(path, lambda f: np.save(f, x))  # noqa: B023
            log.info("%s: %s is learned", name, model)
        out[model] = np.load(path)
    return out | {"three": np.mean([out[m] for m in MODELS], axis=0)}


def right(p, score, start: int) -> float:
    """How often the chance and the day after agree on which side of the median a coin ends."""
    y = table(p)[1][start:]
    k = np.isfinite(y) & np.isfinite(score[start:])
    return float(((score[start:] > np.nanmedian(np.where(k.any(1, keepdims=True), score[start:], 0.0), axis=1, keepdims=True))[k] == (y[k] > 0)).mean())


def run(root, panel, out, cache, device: str) -> dict:
    os.makedirs(out, exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    p = DailyPanel.load(panel)
    p.universe &= np.array([s != OTHER for s in p.sector])
    first = lambda x: int(np.searchsorted(x.day, sampled.FIRST))  # noqa: E731
    worlds, books, rows = {"day": p}, {}, []
    world = sampled.World(root)
    worlds["dollar day"] = dollar_days(world)
    del world
    for name, x in worlds.items():
        start, score = first(x), chances(x, first(x), device, cache, name)
        score["reversal"] = -table(x)[0][:, :, 0].astype(float)
        for model, s in score.items():
            books[name, model] = earned(x, s, start), right(x, s, start)
        same = SimpleNamespace(**{**{k: getattr(x, k) for k in ("day", "symbols", "close", "funding", "universe", "hole")}, "fill": x.close})
        for model in ("three", "reversal"):
            books[name, f"{model}, same close"] = earned(same, score[model], start), right(same, score[model], start)
    x, cost, start = other_markets(root)
    score = chances(x, start, device, cache, "markets", 3 * 252, 252)
    score["reversal"] = -table(x)[0][:, :, 0].astype(float)
    for model, s in score.items():
        books["markets", model] = market_book(x, cost, s, start), right(x, s, start)
    for (name, model), (r, hit) in books.items():
        year = 365 if name != "markets" else 252
        level = lambda v: float(v.mean() / v.std(ddof=1) * np.sqrt(year))  # noqa: E731, B023
        rows.append({"days": name, "model": model, "sharpe": level(r["net"]), "before": level(r["before_costs"]), "double": level(r["net"] - r["fees"]), "right": hit,
                     "a_day": float(1e4 * r["before_costs"].mean()), "a_day_net": float(1e4 * r["net"].mean()), "fees": float(1e4 * r["fees"].mean()), "steps": r["steps"],
                     "counted": name != "markets" and model in TRIALS, "by_year": by_year(r["day"], r["before_costs"])})
    got = judge(books)
    report(rows, got)
    atomic_write(os.path.join(out, "nets.npz"), lambda f: np.savez_compressed(f, **{f"{a}|{b}|{k}": r[k] for (a, b), (r, _) in books.items() for k in ("day", "net", "before_costs", "fees")}))
    atomic_write(os.path.join(out, "trials.json"), lambda f: f.write(json.dumps(rows, indent=1).encode()))
    atomic_write(os.path.join(out, "result.json"), lambda f: f.write(json.dumps(got, indent=1).encode()))
    return got


def by_year(day, x) -> dict:
    """{year: what a day brought on average, in bps}"""
    year = day.astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    return {int(y): float(1e4 * x[year == y].mean()) for y in np.unique(year)}


def judge(books) -> dict:
    """The six trials against nothing, and, to see whether the models add anything, against the plain reversal of the same days."""
    keys = [(d, m) for d in ("day", "dollar day") for m in TRIALS]
    first, last = max(books[k][0]["day"][0] for k in keys), min(books[k][0]["day"][-1] for k in keys)
    get = lambda keys, what: np.column_stack([(r := books[k][0])[what][(r["day"] >= first) & (r["day"] <= last)] for k in keys])  # noqa: E731
    net_, fees, plain = get(keys, "net"), get(keys, "fees"), get([(d, "reversal") for d, _ in keys], "net")
    level, draws, double = sharpe(net_), drawn(net_), sharpe(net_ - fees)
    out = {"all": {**verdict(level, draws), "double": float(double.mean())},
           "over reversal": verdict(level - sharpe(plain), draws - drawn(plain)),
           "trials": [{"days": d, "model": m, "sharpe": float(s), "p": float(p), "holm": float(q), "double": float(x), "passes": bool(q < 0.05 and s > 0 and x > 0)}
                      for (d, m), s, p, q, x in zip(keys, level, p_of(draws), holm(p_of(draws)), double)]}
    out["passes"] = bool(out["all"]["mean"] > 0 and out["all"]["p"] < 0.05 and out["all"]["double"] > 0)
    return out


def report(rows, got):
    print(f"{'days':<12}{'model':<22}{'right':>7}{'bps a day':>10}{'fees':>7}{'net':>7}{'Sharpe':>8}{'before':>8}{'x2':>7}{'holdings':>9}")
    for t in rows:
        print(f"{t['days']:<12}{t['model']:<22}{t['right']:>7.1%}{t['a_day']:>10.1f}{t['fees']:>7.1f}{t['a_day_net']:>7.1f}{t['sharpe']:>+8.2f}{t['before']:>+8.2f}{t['double']:>+7.2f}{t['steps']:>9}"
              + "  trial" * t["counted"])
    print("before costs, bps a day, by year")
    for t in rows:
        if t["model"] in ("three", "reversal"):
            print(f"{t['days']:<12}{t['model']:<12}" + " ".join(f"{str(y)[2:]}:{v:+.0f}" for y, v in t["by_year"].items()))
    for t in got["trials"]:
        print(f"{t['days']:<12}{t['model']:<8}{t['sharpe']:>+6.2f}, p {t['p']:.3f}, Holm {t['holm']:.3f}, at double costs {t['double']:+.2f}" + "  PASSES" * t["passes"])
    a, b = got["all"], got["over reversal"]
    print(f"mean of the 6: Sharpe {a['mean']:+.2f}, 95% [{a['interval'][0]:+.2f}, {a['interval'][1]:+.2f}], p {a['p']:.3f}, at double costs {a['double']:+.2f}; "
          f"over plain reversal {b['mean']:+.2f} (p {b['p']:.3f})")
    print("it passes" if got["passes"] else "it does not pass")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--root", "--panel", "--out", "--cache"):
        a.add_argument(name, required=True)
    a.add_argument("--device", default="cpu")
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    background()
    run(a.root, a.panel, a.out, a.cache, a.device)


if __name__ == "__main__":
    main()
