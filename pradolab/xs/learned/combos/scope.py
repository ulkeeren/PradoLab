"""Who shares a model: all coins, a sector, the coins that move together, or every coin alone? (TG-81)

    python -m pradolab.xs combos --root E:\\tgdata --only scope --out RUN [--device cuda]
    python -m pradolab.xs combos --root E:\\tgdata --only scope_controls --out CONTROLS [--device cuda]
    python -m pradolab.xs.learned.combos.scope RUN CONTROLS

A model of its own fits a coin better and has a fiftieth of the days to learn from. `scope` says how that is settled:
- `all`: one model for all coins; the one to beat (regimes.py's `one`).
- `sector`: a model per sector of the map. `coin`: a model per coin. `kin`: a model per group of coins that moved together,
  ten groups by k-means on the correlations of the last 365 days of what BTC does not explain (López de Prado's ONC without
  its search for the number of groups), redrawn every 91 days from the days before.
- `all+sector`, `all+kin`, `all+coin`: the model of all coins, corrected by a small second model on what it left over in the
  group (50 trees, or a line with a hundred times the penalty). Partial pooling: a group with little to say stays near the rest.
A group with fewer than 2,000 rows so far (a coin: 500) has no model of its own: the one of all coins answers for it.

The trials, fixed before the first run, 204:
- `combo_scope`, 168 on daily bars: the 7 scopes x inputs `coin` or `all` (regimes.INPUTS) x `which` or `direction` x 1, 7 or
  28 days (daily.py) x XGBoost (core.XGB, 200 trees) or its linear twin on the same inputs (`_line`).
- `combo_scope_hourly`, 36 on hourly bars, decided at a full hour and filled 5 minutes later: `all`, `coin` or `all+coin` x 1, 4
  or 24 hours x XGBoost or linear x two groups of coins. `pair` is BTC and ETH with the inputs of hourly.py. `big` are the
  coins among the 20 biggest of the month that had been so on at least 182 days before (5 to 14 a day, 60 in all, chosen with
  what was known that day), inputs of pooled.py. Question, expected move and books are theirs too: the coin is traded only
  when the expected move pays for the round trip. `big` learns from every fourth hour. A coin's own model needs a year.
One setting is different from the older grids: a leaf holds at least 2% of the rows (20 to 100), or a coin's model could
not split at all. For the model of all coins that is the 100 it always had.

What counts as a pass, fixed too: a scope is worth having if its mean gain in Sharpe over `all`, over all its cases, has a
p-value under 5% after Holm's correction for the six scopes, AND its gain is above 95% of its controls. A single trial counts
only if it survives the SPA test over all trials ever run (`joint`) and beats `all` at double costs.
Controls (scope_controls.py, 120 runs, no trials): the same scopes on shuffled groups. `sector` and `kin` with their
labels dealt out anew among the coins, `coin` with every coin asking another coin's model.
"""
import json
import math
import os
import sys

import numpy as np

from ... import lab
from ...classics.alphas import delay
from ...classics.factors import _mean
from ...panel import _month, monthly_universe
from .. import context, core, hourly, pooled
from . import daily, regimes

SCOPES = ("all", "sector", "kin", "coin", "all+sector", "all+kin", "all+coin")
MODELS = ("xgb", "line")
GROUPS, LOOKBACK, REDRAW, COMMON = 10, 365, 91, 90
MIN_ROWS = {"sector": 2000, "kin": 2000, "coin": 500}
YEAR_H, THIN, SMALL, SEASONED = 8760, 4, 20_000, 182


# --- the models ------------------------------------------------------------------------------------------------------

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _line(X, y, odds: bool, strength: float, weight=None, start=0.0):
    """Least squares, or logistic regression for `odds` (Newton's method), on standardised inputs on top of the scores
    `start`; L2 penalty of `strength` times the number of rows / 100 as in core.ridge. A missing input counts as average."""
    X = X.astype(float)
    some = np.isfinite(X).any(axis=0)
    mean, sd = np.zeros((2, X.shape[1]))
    mean[some], sd[some] = np.nanmean(X[:, some], axis=0), np.nanstd(X[:, some], axis=0)
    scale = lambda q: np.c_[np.nan_to_num((q - mean) / np.where(sd > 0, sd, 1.0)), np.ones(len(q))]  # noqa: E731
    Z, w = scale(X), np.ones(len(y)) if weight is None else weight * len(y) / weight.sum()
    fine = np.full(Z.shape[1], strength * len(y) / 100)
    if np.ndim(start) == 0:
        fine[-1] = 1e-9  # the first model keeps its mean, a correction has to earn one
    b = np.zeros(Z.shape[1])
    for _ in range(8 if odds else 1):
        m = start + Z @ b
        p = sigmoid(m) if odds else m
        h = w * p * (1 - p) if odds else w
        b += np.linalg.solve((Z * h[:, None]).T @ Z + np.diag(fine), Z.T @ (w * (y - p)) - fine * b)
    return lambda q: scale(q.astype(float)) @ b


def teach(X, y, model: str, odds: bool = False, weight=None, base=None):
    """X -> scores (log odds for `odds`) of a model taught on (X, y); with `base` a small one that corrects its scores."""
    if model == "line":
        own = _line(X, y, odds, 1.0 if base is None else 100.0, weight, 0.0 if base is None else base(X))
        return own if base is None else lambda q: base(q) + own(q)
    import xgboost as xgb
    settings = {**core.XGB, "min_child_weight": min(core.XGB["min_child_weight"], max(len(y) / 50, 20))}
    settings |= {"objective": "binary:logistic"} if odds else {}
    settings |= {"device": "cpu"} if len(y) < SMALL else {}  # the graphics card is slower on so few rows
    data = lambda q, **more: xgb.DMatrix(q, nthread=core.XGB["nthread"], **more,  # noqa: E731
                                         **({} if base is None else {"base_margin": base(q)}))
    b = xgb.train(settings, data(X, label=y, weight=weight), core.ROUNDS if base is None else regimes.CORRECTION)
    return lambda q: b.predict(data(q), output_margin=True).astype(float)


def fit(model: str, odds: bool = False, groups=None, least: int = 0, correct: bool = False, shuffle=None, alike=None):
    """A `fit` for core.walk_forward on inputs whose last column is the unit of the row, a coin or a market.
    `groups(row)` -> [units] the group of each as known at that row, -1 for none; without it one model for all.
    `alike` [units]: a class of each unit; every class weighs the same in what is taught.
    `shuffle`, the controls: the group labels are dealt out anew among the units ("deal", seed), or every group asks the
    model of another ("swap", seed)."""
    def even(unit):
        if alike is None:
            return None
        c = alike[unit]
        return (len(c) / (len(np.unique(c)) * np.bincount(c)[c])).astype(float)

    def train(X, y, day):
        unit, X = X[:, -1].astype(int), X[:, :-1]
        base = teach(X, y, model, odds, even(unit))
        if groups is None:
            return lambda q: base(q[:, :-1])
        label, own = np.array(groups(int(day[-1]))), {}
        rng = np.random.default_rng(None if shuffle is None else shuffle[1])
        if shuffle and shuffle[0] == "deal":
            seen = np.unique(unit)
            seen = seen[label[seen] >= 0]
            label[seen] = rng.permutation(label[seen])
        for g in np.unique(label[unit]):
            rows = label[unit] == g
            if g >= 0 and rows.sum() >= least and np.ptp(y[rows]) > 0:
                own[g] = teach(X[rows], y[rows], model, odds, even(unit[rows]), base if correct else None)
        if shuffle and shuffle[0] == "swap" and len(own) > 1:
            turn = 1 + rng.integers(len(own) - 1)  # nobody keeps its own
            order = rng.permutation(list(own))
            own = {g: own[h] for g, h in zip(order, np.roll(order, turn))}

        def predict(q):
            mine, q = label[q[:, -1].astype(int)], q[:, :-1]
            out = base(q)
            for g, m in own.items():
                if (mine == g).any():
                    out[mine == g] = m(q[mine == g])
            return out
        return predict
    return train


# --- the groups ------------------------------------------------------------------------------------------------------

def kin(p, ctx, row: int) -> np.ndarray:
    """[N] the group of each coin by the closes up to the last multiple of REDRAW rows; -1 with under COMMON days."""
    row = row // REDRAW * REDRAW
    key = "scope", "kin", row
    if key not in ctx:
        from sklearn.cluster import KMeans
        a = max(0, row - LOOKBACK + 1)
        e = (ctx["r"] - ctx["beta"] * np.asarray(ctx["market"])[:, None])[a:row + 1]
        ok, out = np.isfinite(e), np.full(e.shape[1], -1)
        sd = np.sqrt((np.where(ok, e, 0) ** 2).sum(axis=0) / np.maximum(ok.sum(axis=0), 1))
        keep = np.flatnonzero((ok.sum(axis=0) >= COMMON) & (sd > 1e-9))
        if len(keep) >= GROUPS:
            z, n = np.clip(np.where(ok, e, 0)[:, keep] / sd[keep], -4, 4), ok[:, keep].astype(float)
            both, c = n.T @ n, z.T @ z
            size = np.sqrt(np.diag(c) / np.diag(both))
            c = np.where(both >= COMMON, c / np.maximum(both, 1) / np.outer(size, size), 0.0)
            out[keep] = KMeans(GROUPS, n_init=10, random_state=0).fit_predict(c)
        ctx[key] = out
    return ctx[key]


def groups_of(p, ctx, kind: str):
    """`groups` for `fit`: row -> [N] labels."""
    if kind == "kin":
        return lambda row: kin(p, ctx, row)
    label = np.arange(len(p.symbols)) if kind == "coin" else np.unique(p.sector, return_inverse=True)[1]
    return lambda row: label


def way(p, ctx, scope: str, seed: int | None = None, least: int | None = None) -> dict:
    """What `fit` needs for a scope."""
    if scope == "all":
        return {}
    kind = scope.removeprefix("all+")
    return {"groups": groups_of(p, ctx, kind), "least": least or MIN_ROWS[kind], "correct": "+" in scope,
            "shuffle": None if seed is None else ("swap" if kind == "coin" else "deal", seed)}


# --- daily -----------------------------------------------------------------------------------------------------------

def forecast(p, ctx, inputs: str, ask: str, days: int, model: str, scope: str, seed: int | None = None) -> np.ndarray:
    """[T x N] out-of-sample scores around 0; NaN before the first model."""
    X, at = daily.table(p, ctx, ask == "which", skip=("world",))
    col, mask = context.slots(p)
    X = np.concatenate([X[:, :, [i for name in regimes.INPUTS[inputs] for i in at[name]]],
                        col[:, :, None].astype(np.float32)], axis=2)
    s = core.walk_forward(X, daily.target(p, ctx, ask, days), mask, days, fit(model, **way(p, ctx, scope, seed)),
                          every=daily.EVERY)
    out = np.full(p.close.shape, np.nan)
    t, k = np.nonzero(mask)
    out[t, col[t, k]] = s[t, k]
    return out


def trial(p, ctx, inputs: str, ask: str, days: int, model: str, scope: str, seed: int | None = None) -> dict:
    return daily.judged(p, ctx, forecast(p, ctx, inputs, ask, days, model, scope, seed), ask, days)


# --- hourly ----------------------------------------------------------------------------------------------------------

def seasoned(p, ctx, root) -> np.ndarray:
    """[T x N] the coins among the TOP biggest of the month that had been so on more than SEASONED days by then."""
    with open(os.path.join(root, "meta", "backfill-inventory.json"), encoding="utf-8") as f:
        inventory = json.load(f)
    months = monthly_universe(inventory, {s: g for s, g in zip(p.symbols, p.sector) if s in inventory}, pooled.TOP,
                              p.meta["trailing"], p.meta["excluded"])
    big = p.universe & np.array([np.isin(p.symbols, months.get(_month(d), [])) for d in p.day])
    return big & (np.cumsum(big, axis=0) > SEASONED)


def market(p, ctx, root, which: str):
    """(panel every hour, volatility, slots, [T x K x F + 1] inputs, the last one the column of the coin)."""
    key = "scope", "hours", which
    if key in ctx:
        return ctx[key]
    if which == "pair":
        P, sigma, price, more = hourly.coins(p, ctx, root)
        slots, f = np.tile(np.arange(2), (len(P.day), 1)), price | more
        X = np.stack([np.broadcast_to(v if v.ndim == 2 else v[:, None], sigma.shape) for v in f.values()], axis=2)
        X = np.concatenate([X.astype(np.float32), slots[:, :, None].astype(np.float32)], axis=2)
    else:
        member = seasoned(p, ctx, root)
        cols = np.flatnonzero(member.any(axis=0))
        names = [p.symbols[j] for j in cols]
        P, bars = hourly.load(root, p, names, 1)
        row = (P.day - P.day[0]) // hourly.DAY_MS  # the lab's row whose fill is the last one by then
        P.universe, P.hole = member[row][:, cols] & P.fresh, p.hole[row]
        slots = np.argsort(~P.universe, axis=1, kind="stable")[:, :max(P.universe.sum(axis=1).max(), 1)]
        take = lambda v: np.take_along_axis(np.where(np.isfinite(v), v, np.nan), slots, 1).astype(np.float32)  # noqa: E731
        sigma, turn, X, btc = hourly.volatility(bars, 1), 2 * np.pi * P.day / hourly.DAY_MS, [], {}
        with np.errstate(divide="ignore", invalid="ignore"):
            for name, v in hourly.price_features(P, bars, sigma, 1):
                X.append(take(v))
                if name in ("ret_4", "ret_24"):
                    btc[name] = np.broadcast_to(v[:, [names.index("BTCUSDT")]], slots.shape).astype(np.float32)
            X += btc.values()
            X += [np.broadcast_to(g(x)[:, None], slots.shape).astype(np.float32) for x in (turn, turn / 7)
                  for g in (np.sin, np.cos)]
            grid, more = P.day - pooled.DELAY_MS, {}
            for j, s in enumerate(names):  # coin by coin, straight into the slots
                t, k = np.nonzero((slots == j) & np.take_along_axis(P.universe, slots, 1))
                for name, v in hourly.positioning_features(root, grid, [s]):
                    more.setdefault(name, np.full(slots.shape, np.nan, np.float32))[t, k] = v[t, 0]
        X = np.stack([*X, *(np.where(np.isfinite(v), v, np.nan) for v in more.values()), slots.astype(np.float32)], axis=2)
    ctx[key] = P, sigma, slots, X
    return ctx[key]


def trade(p, ctx, root, coins: str, hours: int, model: str, scope: str):
    P, sigma, slots, X = market(p, ctx, root, coins)
    ret, thin = core.outcome(P, hours, funding=False), THIN if coins == "big" else 1
    y = np.where(np.isfinite(ret) & ((np.arange(len(ret))[:, None] + np.arange(ret.shape[1])) % thin == 0), ret > 0, np.nan)
    y, mask = (np.take_along_axis(v, slots, 1) for v in (y, P.universe & (sigma > 0)))
    s = np.full(sigma.shape, np.nan)
    np.put_along_axis(s, slots, hourly.forecast(ctx, ("scope", coins, hours, model, scope), P, X, y, mask, hours,
                                                fit(model, True, **way(P, ctx, scope, least=YEAR_H // thin))), 1)
    logc = np.log(P.close)
    move = (2 * sigmoid(s) - 1) * _mean(np.abs(logc - delay(logc, hours)), hourly.MONTH)
    return P, hourly.WEIGHT * hourly.follow(move) if coins == "pair" else pooled.sized(P, sigma, move)


def prepare(p, ctx, clock: bool = True):
    for ask in ("which", "direction"):
        daily.table(p, ctx, ask == "which", skip=("world",))
        for days in daily.DAYS:
            daily.target(p, ctx, ask, days)
    for row in range(REDRAW, len(p.day), REDRAW):
        kin(p, ctx, row)
    ctx.pop("votes", None)  # the tables hold them now
    if clock and ctx.get("root"):
        for which in ("pair", "big"):
            market(p, ctx, ctx["root"], which)


GRID = [[("combo_scope", {**c, "model": m, "scope": s}, trial)] for m in MODELS for c in regimes.CASES for s in SCOPES] + \
       [[("combo_scope_hourly", {"coins": g, "hours": h, "model": m, "scope": s}, hourly._trial(trade))]
        for g in ("pair", "big") for h in (1, 4, 24) for m in MODELS for s in ("all", "coin", "all+coin")]


# --- the result ------------------------------------------------------------------------------------------------------

def against(net, pairs: dict, n_boot: int = 2000, seed: int = 0, year: float = lab.YEAR) -> dict:
    """{name: {"trials", "gain", "se", "p"}}: the mean change of the yearly Sharpe over the pairs (i, j) of columns of
    `net`, its standard error and two-sided p-value from redrawn histories (the same days for all); `year` rows a year."""
    from ....backtest.reality import block_length, day_counts
    used = sorted({i for v in pairs.values() for pair in v for i in pair})
    at, r = {i: n for n, i in enumerate(used)}, net[:, used]
    c = day_counts(len(r), max(block_length(x) for x in r.T), n_boot, np.random.default_rng(seed)) / len(r)
    seen, luck = (context.sharpe(a, b) * math.sqrt(year / lab.YEAR)
                  for a, b in ((r.mean(axis=0), (r ** 2).mean(axis=0)), (c @ r, c @ r ** 2)))
    out = {}
    for name, v in pairs.items():
        a, b = ([at[i] for i in side] for side in zip(*v))
        d, drawn = (seen[a] - seen[b]).mean(), (luck[:, a] - luck[:, b]).mean(axis=1)
        out[name] = {"trials": len(v), "gain": float(d), "se": float(drawn.std()),
                     "p": float((np.sum(np.abs(drawn - d) >= abs(d)) + 1) / (n_boot + 1))}
    return out


def holm(p: list[float]) -> list[float]:
    order, out, worst = np.argsort(p), [0.0] * len(p), 0.0
    for k, i in enumerate(order):
        worst = max(worst, min(1.0, p[i] * (len(p) - k)))
        out[i] = worst
    return out


def rivals(trials: list[dict], key: str, base: str, split: tuple = ()) -> dict:
    """{(value of `key`, *values of `split`): pairs of trials that differ from the `base` one in `key` only}"""
    case = lambda m: (m["family"], *sorted((k, str(v)) for k, v in m["params"].items() if k != key))  # noqa: E731
    first = {case(m): i for i, m in enumerate(trials) if m["params"][key] == base}
    out = {}
    for i, m in enumerate(trials):
        if m["params"][key] != base and case(m) in first:
            out.setdefault((m["params"][key], *(m["params"].get(k) for k in split)), []).append((i, first[case(m)]))
    return out


def doubled(net, before):
    """The returns at twice the fees and slippage."""
    return 2 * net - before


def show(title: str, got: dict, more=lambda name: ""):
    print(f"\n{title}\n{'':<34}{'trials':>7}{'gain in Sharpe':>17}{'p':>7}")
    for name, m in sorted(got.items(), key=lambda x: -x[1]["gain"]):
        print(f"{' '.join(str(v) for v in name if v is not None):<34}{m['trials']:>7}{m['gain']:>+9.2f} +- {m['se']:.2f}"
              f"{m['p']:>8.2f}{more(name)}")


def best(trials, net, before, n: int = 5):
    """The best trials with their years and what is left at twice the costs."""
    twice = context.sharpe(*(f(doubled(net, before)) for f in (lambda x: x.mean(axis=0), lambda x: (x ** 2).mean(axis=0))))
    for i in np.argsort([-m["sharpe"] for m in trials])[:n]:
        m = trials[i]
        print(f"{m['sharpe']:.2f} (at double costs {twice[i]:.2f}) {m['family']} {m['params']}\n    "
              + " ".join(f"{y}: {v:.1f}" for y, v in m["yearly"].items()))


def load(folder: str, name: str):
    from . import gather
    folder = os.path.join(folder, name)
    return gather([os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".npz")])


def main(run: str, controls: str):
    trials, net, before = load(run, "scope")
    doc = {}
    for family in ("combo_scope", "combo_scope_hourly"):
        at = [i for i, m in enumerate(trials) if m["family"] == family]
        mine, x = [trials[i] for i in at], net[:, at]
        got = against(x, rivals(mine, "scope", "all"))
        fair = dict(zip(got, holm([m["p"] for m in got.values()])))
        show(f"{family}: against one model for all, all cases", got, lambda n: f"  after Holm {fair[n]:.2f}")
        doc[family] = [{"scope": n[0], **m, "p_holm": fair[n]} for n, m in got.items()]
        for by in ("model", "ask" if family == "combo_scope" else "coins"):
            show(f"{family} by {by}", against(x, rivals(mine, "scope", "all", (by,))))
    ctrl, cnet, _ = load(controls, "scope_controls")
    seen, cseen = (context.sharpe(v.mean(axis=0), (v ** 2).mean(axis=0)) for v in (net, cnet))
    case = lambda m: tuple(m["params"].get(k) for k in ("inputs", "ask", "days", "model"))  # noqa: E731
    real = {(m["params"]["scope"], case(m)): seen[i] for i, m in enumerate(trials) if m["family"] == "combo_scope"}
    print("\nthe same splits on groups that mean nothing (Sharpe against one model for all, mean over the control cases)")
    doc["controls"] = []
    for s in SCOPES[1:]:
        runs = {}
        for i, m in enumerate(ctrl):
            if m["params"]["scope"] == s:
                runs.setdefault(m["params"]["seed"], []).append((cseen[i] - real["all", case(m)], real[s, case(m)] - real["all", case(m)]))
        chance, mine = (np.array([np.mean([x[k] for x in v]) for v in runs.values()]) for k in (0, 1))
        doc["controls"].append({"scope": s, "chance": float(chance.mean()), "low": float(np.quantile(chance, 0.05)),
                                "high": float(np.quantile(chance, 0.95)), "real": float(mine[0]), "seeds": len(chance)})
        print(f"{s:<14} shuffled {chance.mean():+.2f} ({np.quantile(chance, 0.05):+.2f} to {np.quantile(chance, 0.95):+.2f}), "
              f"real {mine[0]:+.2f}")
    print("\nthe best trials")
    best(trials, net, before)
    with open(os.path.join(run, "scope.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else v)


if __name__ == "__main__":
    main(*sys.argv[1:])
