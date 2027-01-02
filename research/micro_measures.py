r"""Do the old microstructure measures say anything about the week to come, and is it worth money? (TG-97, paper 18)

    python -m research.micro_measures --root E:\tgdata --out E:\tgdata\xs\runs\micro-tg97 [--part signs|day|trade]
    needs: python -m pradolab.xs.dollar build

Easley, López de Prado, O'Hara, Zhang 2021, "Microstructure in the Machine Age" (RFS 34): on dollar bars of 87 futures a random forest reads Roll,
Roll impact, Kyle, Amihud, VPIN and the VIX and says with 0.45 to 0.61 accuracy whether spread, volatility, Jarque-Bera, autocorrelation, |skewness|
and kurtosis will be higher a week later. What they leave out: a statistic that is high today falls towards its mean, and today's level is known.
Instruments: the COINS coins and the OTHERS stocks, metals, energy and currencies with the most traded dollars of those with MIN_DAYS days of bars.
Fixed before the first run:
- `signs`, the paper once more, counted nowhere: 50 dollar bars a day, W = 50 and 250, 250 bars ahead, every 25th bar a row, one forest per instrument
  (100 trees, 2 inputs a split, balanced classes, depth 5, which changes nothing in their Table 4), 10 folds, purged by the label AND the window. Ours knows who
  crossed the spread, so VPIN needs no guess. No VIX (its licence forbids it, xs/outside.py): Bitcoin's volatility stands in for it, `market`.
  Against it: `falls` (above the median of the training rows: down), `both`, a forest on the statistic's own level and the six measures, and `level`, the same
  forest with the measures' rows shuffled: a forest on one input alone is a worse forest, whatever the others say (seen on simulated noise, before any real run).
  The measures know something of their own where `both` beats `falls` AND `level`, days in pairs, the larger p < 5% after Holm over the 12.
- `day`, 4 trials: the variance of the next 25 bars of 25 a day (about a day, sum of squared fine bars), one model for all, walk-forward from 2021, a refit every
  91 days. `plain`: as many times the variance of the last 100 bars as the past says. `own`: volatility over 5, 20, 100, 500 bars, range, clock, size, Bitcoin's
  volatility. `with`: the same and the five measures over 50 and 250 bars. XGBoost (gamma loss, which is QLIKE) and a line on the logarithm; coins and others.
  Passes: QLIKE of `with` below that of `own` AND of `plain`, each with p < 5% after Holm over the 4.
- `trade`, 2 trials: xs/sampled.py's `direction` (triple barrier, 25 bars ahead, 7 bps a side, the next fine bar's close, funding) for the coins, with all
  its inputs and without MICRO; XGBoost and the line. Passes: mean gain in Sharpe of the two pairs > 0 with p < 5% (blocks of 20 days) and > 0 at double costs.
  The other markets have a year of trades: the same table, no verdict.
Every THIN-th bar teaches the pooled models (neighbours share their label; this PC has four cores), all bars are forecast.
"""
import argparse
import glob
import json
import logging
import os
from types import SimpleNamespace

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pradolab.backtest.compare import paired, qlike
from pradolab.backtest.data import DAY_MS
from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import dollar, sampled
from research.chain_models import bootstrap, holm, p_of
from research.coin_cap import sharpe
from research.hold_spread import record

log = logging.getLogger("pradolab.micro")

COINS, OTHERS, MIN_DAYS = 30, 20, 200
WINDOWS, AHEAD, STEP, FOLDS = (50, 250), 250, 25, 10
NAMES = ("roll", "roll_impact", "kyle", "amihud", "vpin", "market")
TARGETS = ("spread", "volatility", "jarque_bera", "autocorrelation", "skewness", "kurtosis")
MODELS = ("falls", "measures", "level", "both")
DAY, THIN = 25, 4
MICRO = ("roll", "cs", "kyle", "amihud", "vpin")


def mean(x, w: int) -> np.ndarray:
    """The mean of the last w values; NaN where one of them is missing."""
    ok, x = np.isfinite(x), np.nan_to_num(np.asarray(x, float))
    total, n, out = np.cumsum(np.r_[0.0, x]), np.cumsum(np.r_[0, ok]), np.full(len(x), np.nan)
    if len(x) >= w:
        out[w - 1:] = np.where(n[w:] - n[:-w] == w, (total[w:] - total[:-w]) / w, np.nan)
    return out


def returns(b: dict) -> np.ndarray:
    return np.diff(np.log(b["close"]), prepend=np.nan)


def measures(b: dict, w: int) -> dict:
    """The paper's measures at each bar over the last w (pages 20-21), from log returns: a coin's price changes by a factor of ten."""
    r, flow, p = returns(b), 2 * b["buy"] - b["usd"], np.log(b["close"])
    before = np.r_[np.nan, r[:-1]]
    roll = 2 * np.sqrt(np.abs(mean(r * before, w) - mean(r, w) * mean(before, w)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"roll": roll, "roll_impact": roll / b["usd"], "kyle": (p - np.r_[np.full(w, np.nan), p[:-w]][:len(p)]) / (mean(flow, w) * w),
                "amihud": mean(np.abs(r) / b["usd"], w), "vpin": mean(np.abs(flow) / b["usd"], w)}


def statistics(b: dict, w: int) -> dict:
    """What is to be forecast, over the last w bars (pages 21-22). The spread as in AFML 19.1: only the one-bar ranges are averaged, never below 0."""
    r = returns(b)
    r = r / np.nanstd(r)
    m, m2, m3, m4 = (mean(r ** k, w) for k in (1, 2, 3, 4))
    var = np.maximum(m2 - m ** 2, 1e-12)
    skew, kurt = (m3 - 3 * m * m2 + 2 * m ** 3) / var ** 1.5, (m4 - 4 * m * m3 + 6 * m ** 2 * m2 - 3 * m ** 4) / var ** 2
    before, hl = np.r_[np.nan, r[:-1]], np.log(b["high"] / b["low"]) ** 2
    beta, gamma = mean(hl + np.r_[np.nan, hl[:-1]], w), np.log(np.fmax(b["high"], np.r_[np.nan, b["high"][:-1]]) / np.fmin(b["low"], np.r_[np.nan, b["low"][:-1]])) ** 2
    den = 3 - 2 * np.sqrt(2)
    a = np.maximum((np.sqrt(2 * beta) - np.sqrt(beta)) / den - np.sqrt(gamma / den), 0)
    return {"spread": 2 * (np.exp(a) - 1) / (1 + np.exp(a)), "volatility": np.sqrt(var), "jarque_bera": w / 6 * (skew ** 2 + (kurt - 3) ** 2 / 4),
            "autocorrelation": (mean(r * before, w) - m * mean(before, w)) / var, "skewness": np.abs(skew), "kurtosis": kurt}


def largest(root) -> tuple[list[str], list[str]]:
    """(coins, others) with the most traded dollars in Binance's history, of those with MIN_DAYS days of bars."""
    with open(os.path.join(root, "bars", "dollar", "kinds.json"), encoding="utf-8") as f:
        kinds, usd, bars = json.load(f), {}, {}
    for e in (dollar.HISTORY, dollar.TRADFI):
        for path in glob.glob(dollar.out_path(root, e, "*")):
            with pq.ParquetFile(path) as f:
                for i in range(f.metadata.num_row_groups):  # each is one symbol
                    g = f.metadata.row_group(i)
                    if g.num_rows:
                        s = g.column(0).statistics.min
                        usd[s], bars[s] = usd.get(s, 0) + pc.sum(f.read_row_group(i, columns=["usd"])["usd"]).as_py(), bars.get(s, 0) + g.num_rows
    order = sorted((s for s in usd if bars[s] >= MIN_DAYS * dollar.PER_DAY and s not in dollar.TWINS), key=usd.get, reverse=True)
    coin = [s for s in order if kinds.get(s, "COIN") == "COIN"]
    return coin[:COINS], [s for s in order if s not in coin][:OTHERS]


# --- signs: the paper ---------------------------------------------------------------------------------------------------------

def forest(X, y):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(100, max_features=2, max_depth=5, class_weight="balanced", random_state=0, n_jobs=2).fit(X, y)


def folds(at, gap: int):
    """(learn, test) in FOLDS stretches of time; no row within `gap` bars of the test stretch teaches."""
    for test in np.array_split(np.arange(len(at)), FOLDS):
        yield np.flatnonzero((at < at[test[0]] - gap) | (at > at[test[-1]] + gap)), test


def signs_of(X, level, later, at, w: int, rng) -> dict:
    """One instrument, one statistic: who was right at each row, what always naming the commoner side gets, and the importances."""
    X = X / np.maximum(np.median(np.abs(X), axis=0), 1e-300)  # scikit-learn takes values closer than 1e-7 for equal: Amihud's are 1e-10
    y, right = later > level, {m: np.zeros(len(at), bool) for m in (*MODELS, "commoner")}
    mdi, mda = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for learn, test in folds(at, AHEAD + w):
        right["commoner"][test] = (y[learn].mean() > 0.5) == y[test]
        right["falls"][test] = (level[test] < np.median(level[learn])) == y[test]
        for name, Z in (("measures", X), ("level", np.column_stack([rng.permutation(X), level])), ("both", np.column_stack([X, level]))):
            model = forest(Z[learn], y[learn])
            right[name][test] = model.predict(Z[test]) == y[test]
            if name == "measures":
                mdi += model.feature_importances_ / FOLDS
                base = right[name][test].mean()
                for i in range(X.shape[1]):
                    Q = X[test].copy()
                    Q[:, i] = rng.permutation(Q[:, i])
                    mda[i] += (base - (model.predict(Q) == y[test]).mean()) / max(base, 1e-9) / FOLDS
    return {"right": right, "mdi": mdi, "mda": mda}


def signs(root, out, groups: dict) -> list[dict]:
    btc = next(iter(dollar.load(root, ["BTCUSDT"], k=4).values()))
    found, parts = [], {}
    for group, symbols in groups.items():
        for s in symbols:
            b, rng = dollar.load(root, [s], k=4)[s], np.random.default_rng(0)
            for w in WINDOWS:
                market = sampled.asof(btc["t_close"], statistics(btc, w)["volatility"], b["t_close"])
                X, now = np.column_stack([*measures(b, w).values(), market]), statistics(b, w)
                for target, v in now.items():
                    later = np.r_[v[AHEAD:], np.full(AHEAD, np.nan)][:len(v)]
                    at = np.arange(0, len(v), STEP)
                    at = at[np.isfinite(X[at]).all(axis=1) & np.isfinite(v[at] + later[at])]
                    same = later[at] == v[at]
                    at = at[~same]
                    if len(at) < 200:
                        continue
                    got = signs_of(X[at], v[at], later[at], at, w, rng)
                    parts.setdefault((group, w, target), []).append((b["t_close"][at] // DAY_MS, got, float(same.mean())))
            log.info("%s %s: %d bars", group, s, len(b["close"]))
    for (group, w, target), got in parts.items():
        day, at = np.unique(np.concatenate([d for d, *_ in got]), return_inverse=True)
        of = {m: np.concatenate([g["right"][m] for _, g, _ in got]) for m in (*MODELS, "commoner")}
        daily = {m: np.bincount(at, v) / np.bincount(at) for m, v in of.items()}
        found.append({"group": group, "window": w, "target": target, "instruments": len(got), "rows": len(at), "days": len(day), "ties": float(np.mean([t for *_, t in got])),
                      **{m: float(np.mean([g["right"][m].mean() for _, g, _ in got])) for m in of},
                      "mdi": dict(zip(NAMES, np.mean([g["mdi"] for _, g, _ in got], axis=0).tolist())), "mda": dict(zip(NAMES, np.mean([g["mda"] for _, g, _ in got], axis=0).tolist())),
                      **{k: dict(zip(("gain", "t", "p"), paired(daily[a], daily[b]))) for k, a, b in
                         (("over_level", "both", "level"), ("over_falls", "both", "falls"), ("measures_over_falls", "measures", "falls"))}})
    for group in groups:
        mine = [r for r in found if r["group"] == group]
        for r, p in zip(mine, holm([max(r["over_level"]["p"], r["over_falls"]["p"]) for r in mine])):
            r["p_holm"], r["passes"] = float(p), bool(p < 0.05 and r["over_level"]["gain"] > 0 and r["over_falls"]["gain"] > 0)
    atomic_write(os.path.join(out, "signs.json"), lambda f: f.write(json.dumps(found, indent=1).encode()))
    return found


def show_signs(found):
    for r in found:
        best = max(r["mda"], key=r["mda"].get)
        print(f"{r['group']:7}{r['window']:>4} {r['target']:16}" + "".join(f"{r[m]:8.3f}" for m in ("commoner", *MODELS))
              + f"   both over level {r['over_level']['gain']:+.3f} t {r['over_level']['t']:+5.1f}, over falls {r['over_falls']['gain']:+.3f} t {r['over_falls']['t']:+5.1f}, Holm {r['p_holm']:.3f}"
              f"  best out of sample {best} {r['mda'][best]:+.3f}, ties {r['ties']:.0%}" + "  OWN KNOWLEDGE" * r["passes"])


# --- day: the variance of the next day ------------------------------------------------------------------------------------------

def day_rows(world) -> SimpleNamespace:
    """All instruments' bars, 25 a day: `X`, and the variance of the next DAY bars as a multiple of that of the last 100."""
    k, parts, of, n, names = dollar.PER_DAY // DAY, [], {}, 0, None
    for s, fine in world.chunks(world.names):
        b = dollar.merge(fine, k)
        r = returns(b)
        sigma = sampled.std_of(r, 100)
        sigma = np.where(sigma > 0, sigma, np.nan)
        usual, at, turn = mean(b["usd"], 50), b["t_close"], 2 * np.pi * b["t_close"] / DAY_MS
        f = {f"own_vol_{w}": np.log(np.sqrt(mean(r ** 2, w)) / sigma) for w in (5, 20, 500)}
        f |= {"own_vol_100": np.log(sigma), "own_range": np.log(mean(np.log(b["high"] / b["low"]), 20) / sigma), "own_size": np.log(usual), "own_day_sin": np.sin(turn),
              "own_day_cos": np.cos(turn), "own_week_sin": np.sin(turn / 7), "own_week_cos": np.cos(turn / 7),
              "own_market": np.log(sampled.asof(world.btc["t_close"], world.btc["vol"], at))}
        for w in WINDOWS:
            m = measures(b, w)
            f |= {f"roll_{w}": m["roll"] / sigma, f"roll_impact_{w}": m["roll_impact"] * usual / sigma, f"kyle_{w}": np.arctan(m["kyle"] * usual / sigma),
                  f"amihud_{w}": np.log(m["amihud"] * usual / sigma), f"vpin_{w}": m["vpin"]}
        total = np.r_[0.0, np.cumsum(np.diff(np.log(fine["close"])) ** 2)]
        i = np.arange(len(at)) * k + k - 1  # each bar's last fine bar
        j = np.minimum(i + DAY * k, len(total) - 1)
        y = (total[j] - total[i]) / (DAY * sigma ** 2)
        ok = (i + DAY * k < len(total)) & (y > 0) & np.isfinite(sigma)
        if world.coin[world.names.index(s)]:
            holes = np.cumsum(np.diff(fine["t_close"], prepend=fine["t_close"][0]) > sampled.HOLE)
            ok &= holes[j] == holes[i]
        names = names or list(f)
        with np.errstate(invalid="ignore"):
            X = np.column_stack([np.where(np.isfinite(v), v, np.nan) for v in f.values()]).astype(np.float32)
        parts.append({"X": X, "y": np.where(ok, y, np.nan), "at": at, "end": np.where(ok, fine["t_close"][j], np.iinfo(np.int64).max), "ok": ok,
                      "j": np.full(len(at), world.names.index(s)), "sigma2": DAY * sigma ** 2})
        of[world.names.index(s)], n = slice(n, n + len(at)), n + len(at)
    return SimpleNamespace(**{c: np.concatenate([p[c] for p in parts]) for c in parts[0]}, of=of, names=names, w=np.ones(n, np.float32))


def thin(fit):
    """The same fit, taught by every THIN-th row."""
    return lambda X, y, w: fit(sampled.Part(X.X, X.rows[::THIN], X.columns), y[::THIN], w[::THIN])


def constant(X, y, w):
    k = float(y.mean())
    return lambda Q: np.full(len(Q), k)


def log_line(X, y, w):
    """The line on the logarithm, times what its exponential was wrong by on average."""
    model = sampled.line(X, np.log(y), w)
    k = float(np.mean(y / np.exp(model(X))))
    return lambda Q: k * np.exp(model(Q))


def judge(rows, p: dict, mine) -> dict:
    """QLIKE of each forecast over the same rows, its days against `plain`'s and, for `with`, against `own`'s."""
    k = np.flatnonzero(mine & np.all([v > 0 for v in p.values()], axis=0))
    day, at = np.unique(rows.at[k] // DAY_MS, return_inverse=True)
    of = {m: np.bincount(at, qlike(rows.y[k], v[k])) / np.bincount(at) for m, v in p.items()}
    out = {"rows": len(k), "days": len(day), **{m: {"qlike": float(v.mean())} for m, v in of.items()}}
    for m in p:
        corr = np.corrcoef(np.log(p[m][k] * rows.sigma2[k]), np.log(rows.y[k] * rows.sigma2[k]))[0, 1]
        out[m]["r2_log"] = float(corr ** 2)
        for other in ("plain", "own"):
            if m in ("own", "with") and m != other:
                out[m][f"over_{other}"] = dict(zip(("gain", "t", "p"), paired(of[other], of[m])))
    return out


def day(root, out, groups: dict, device: str = "cpu") -> list[dict]:
    world = sampled.World(root, [s for g in groups.values() for s in g])
    rows = day_rows(world)
    coin, own = world.coin[rows.j], np.array([n.startswith("own_") for n in rows.names])
    log.info("%d instruments, %d rows", len(world.names), len(rows.at))
    found, plain = [], sampled.walk(rows, rows.y, rows.ok, constant, np.arange(1))
    for model, fit in (("xgb", sampled.booster(device, "reg:gamma")), ("line", log_line)):
        p = {"plain": plain, "own": sampled.walk(rows, rows.y, rows.ok, thin(fit), np.flatnonzero(own)),
             "with": sampled.walk(rows, rows.y, rows.ok, thin(fit), np.arange(len(own)))}
        log.info("%s done", model)
        found += [{"group": g, "model": model, **judge(rows, p, mine & rows.ok)} for g, mine in (("coins", coin), ("others", ~coin))]
    for other in ("own", "plain"):
        for r, q in zip(found, holm([r["with"][f"over_{other}"]["p"] for r in found])):
            r["with"][f"over_{other}"]["p_holm"] = float(q)
    for r in found:
        r["passes"] = all(r["with"][f"over_{o}"]["gain"] > 0 and r["with"][f"over_{o}"]["p_holm"] < 0.05 for o in ("own", "plain"))
    atomic_write(os.path.join(out, "day.json"), lambda f: f.write(json.dumps(found, indent=1).encode()))
    return found


def show_day(found):
    for r in found:
        w = r["with"]
        print(f"{r['group']:7}{r['model']:5} {r['days']} days  QLIKE " + " ".join(f"{m} {r[m]['qlike']:.4f} (R2 {r[m]['r2_log']:.3f})" for m in ("plain", "own", "with"))
              + "  with " + ", ".join(f"over {o} {w[f'over_{o}']['gain']:+.4f} t {w[f'over_{o}']['t']:+.1f} Holm {w[f'over_{o}']['p_holm']:.3f}" for o in ("own", "plain"))
              + f", own over plain {r['own']['over_plain']['gain']:+.4f}" + "  PASSES" * r["passes"])


# --- trade: the direction, with and without the measures ------------------------------------------------------------------------

def trade(root, out, groups: dict, device: str = "cpu") -> dict:
    world = sampled.World(root, [s for g in groups.values() for s in g])
    rows = sampled.Rows(world, "dollar")
    everything = rows.columns()
    without = np.array([i for i in everything if rows.names[i] not in MICRO])
    log.info("%d instruments, %d rows, %d inputs", len(world.names), len(rows.at), len(everything))
    trials, nets = [], {}
    for model, fit in (("line", sampled.line), ("xgb", sampled.booster(device))):
        for name, columns in (("without", without), ("with", everything)):
            p = sampled.walk(rows, rows.y, rows.ok, thin(fit), columns)
            b = sampled.bets(rows, sampled.direction(rows, p))
            for group, mine in (("coins", world.coin), ("others", ~world.coin)):
                r = sampled.daily(world, b, mine)
                keep = slice(None) if group == "coins" else np.flatnonzero(np.cumsum(r["turnover"]) > 0)
                nets |= {f"{group}|{model}|{name}|{k}": r[k][keep] for k in ("day", "net", "fees")}
                it = {c: v[mine[b["j"]]] for c, v in b.items()}
                trials.append({"group": group, "model": model, "inputs": name, "auc": sampled.skill(rows, np.where(mine[rows.j], p, np.nan)).get("auc"),
                               **record({c: v[keep] for c, v in r.items()}, it)})
                log.info("%s %s %s: Sharpe %+.2f, AUC %.4f", group, model, name, trials[-1]["sharpe"], trials[-1]["auc"])
    got = {}
    for group in ("coins", "others"):
        days = np.unique(np.concatenate([nets[f"{group}|{m}|{i}|day"] for m in ("line", "xgb") for i in ("without", "with")]))
        at = lambda i, k: np.column_stack([np.bincount(np.searchsorted(days, nets[f"{group}|{m}|{i}|day"]), nets[f"{group}|{m}|{i}|{k}"], len(days)) for m in ("line", "xgb")])  # noqa: E731, B023
        old, new = at("without", "net"), at("with", "net")
        gain, draws = bootstrap(old, new)
        double = sharpe(new - at("with", "fees")) - sharpe(old - at("without", "fees"))
        x = draws.mean(axis=1)
        got[group] = {"days": len(days), "gain": dict(zip(("line", "xgb"), gain.tolist())), "p_each": dict(zip(("line", "xgb"), p_of(draws).tolist())), "mean": float(gain.mean()),
                      "interval": np.quantile(x, [0.025, 0.975]).tolist(), "p": float(p_of(x[:, None])[0]), "double_costs": float(double.mean())}
        got[group]["passes"] = bool(group == "coins" and gain.mean() > 0 and got[group]["p"] < 0.05 and double.mean() > 0)
    atomic_write(os.path.join(out, "trade.json"), lambda f: f.write(json.dumps({"trials": trials, "result": got}, indent=1).encode()))
    atomic_write(os.path.join(out, "trade-nets.npz"), lambda f: np.savez_compressed(f, **nets))
    return {"trials": trials, "result": got}


def show_trade(found):
    for t in found["trials"]:
        print(f"{t['group']:7}{t['model']:5}{t['inputs']:8} AUC {t['auc']:.4f} Sharpe {t['sharpe']:+.2f}, before costs {t['sharpe_before_costs']:+.2f}, double {t['sharpe_double_costs']:+.2f}, "
              f"{t['turnover_per_year']:.0f} trades a year")
    for g, r in found["result"].items():
        print(f"{g}: {r['days']} days, mean gain {r['mean']:+.3f} [{r['interval'][0]:+.3f}, {r['interval'][1]:+.3f}] p {r['p']:.3f}, double costs {r['double_costs']:+.3f}" + "  PASSES" * r["passes"])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--part", choices=("signs", "day", "trade"))
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    background()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "instruments.json")
    if not os.path.exists(path):
        atomic_write(path, lambda f: f.write(json.dumps(dict(zip(("coins", "others"), largest(a.root)))).encode()))
    with open(path) as f:
        groups = json.load(f)
    for name, part, show in (("signs", signs, show_signs), ("day", day, show_day), ("trade", trade, show_trade)):
        if a.part in (None, name):
            show(part(a.root, a.out, groups))


if __name__ == "__main__":
    main()
