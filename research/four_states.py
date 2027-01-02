r"""Bear, bear rally, bull correction, bull: do four hidden states of weekly returns trade 36 markets better than a year of trend? (TG-95)

    python -m research.four_states --root E:\tgdata --coins E:\tgdata\xs\panel-2020-01-01-2026-12-15-top50-map1.npz --out E:\tgdata\xs\runs\fourstates-tg95

Maheu, McCurdy, Song 2012, "Components of bull and bear markets: bull corrections and bear rallies" (JBES 30; read as working paper 402 of the University of
Toronto). Weekly log returns are normal in each of four hidden states: bear (mean < 0) and bear rally (> 0) make the bear regime, which loses in the long run,
bull correction (< 0) and bull (> 0) the bull regime, which gains. A rally cannot turn into a correction or back, and the bear cannot either: bear -> rally or
bull, bull -> correction or bear. One market (US stocks 1885-2010), no trading rule, no costs; its use is a value at risk for 2007-2010.

Ours: weeks from Wednesday to Wednesday on the bench of TG-76 (xs/turns.py: 36 markets, decided at a close, traded at the NEXT one, its costs). The model is fitted
on the weeks so far, after 3 years and then once a year, and read every Wednesday: the chance of each state NEXT week from the filter, never the smoother. The paper
draws from the posterior; we take its highest point with the same priors by EM (variances and chances in logs, returns brought to the 2.40% a week of the paper's
index), from two starts, the bear or the bull as the wildest state, and keep the better one; each later fit of both goes on from the year before. Before 3 years
the trend stands in, as for every method there.

Fixed before the first run, 3 trials:
- `regime`: long if the bull regime (correction or bull) has more than half of next week's chance, else short: corrections are sat through, rallies not bought.
- `expected`: long if next week's expected return is above zero, else short: corrections and rallies are traded.
- `with trend`: half `regime`, half the 12-month trend: nothing where they disagree.
Pass, each of the 3: `passed` of the bench (p < 5% after counting all 33 methods, its 30 and these, better than the trend in 3 kinds of market and in both halves) and
a gain at double costs. The idea passes if the mean gain of the 3 is above zero with p < 5% (bootstrap of blocks of 4 weeks) and at double costs.

Controls, counted nowhere:
- `two states`, `two states with trend`: a bear and a bull, the paper's own comparison: do the corrections and rallies add anything?
- `calm`: long while the volatility is below its own average so far, else short: are the states only volatility?
- `whole sample`, `smoothed`: fitted on all weeks, read by the filter or the smoother: how much of the paper's pictures is hindsight? Nobody can trade these.
- No money: the estimates for US stocks until January 2010 next to Table 4, October 2008 as seen then, the density of the next week (4 states less 2) and
  the 5% value at risk against the paper's yardstick (normal, all weeks so far) and ours (normal, the volatility of the last months).
Added after the first run, and deciding nothing: what the next week brought after a Wednesday in the bull and in the bear regime, and each kind of market's gain alone.
`--strict` does it all again with fits that go on ten times as far (result-strict.json): the verdict is that of the first run.
"""
import argparse
import glob
import json
import logging
import math
import os
import pickle
from dataclasses import dataclass
from functools import lru_cache
from unittest.mock import patch

import numpy as np
from scipy.stats import norm

from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import markets, turns
from pradolab.xs.turning import methods
from pradolab.xs.turning.__main__ import world
from research.chain_models import p_of
from research.stop_loss import PERIODS, gains, worst

log = logging.getLogger("pradolab.states")

FIRST, REFIT, UNIT = 156, 52, 2.40  # weeks, weeks, the deviation of the paper's weekly returns in %
ROUNDS, MORE, CLOSE = 300, 40, 0.01  # steps of EM for a first fit and for a later one; done when a step gains less than CLOSE in log posterior


@dataclass(frozen=True)
class Model:
    mean: tuple  # of the normal priors with variance 1; the sign is a restriction
    rows: tuple  # Dirichlet priors of the chances to go from state to state, 0: no way
    starts: tuple  # deviations to start from, in those of the market (ours)


FOUR = Model((-0.7, 0.2, -0.2, 0.3), ((8, 1.5, 0, 0.5), (1.5, 8, 0, 0.5), (0.5, 0, 8, 1.5), (0.5, 0, 1.5, 8)), ((2, 1, 1, 0.5), (0.5, 1, 1, 2)))
TWO = Model((-0.7, 0.3), ((8, 2), (2, 8)), ((2, 0.7), (0.7, 2)))  # its priors are not in the paper: ours, like those of the four


# --- the model ------------------------------------------------------------------------------------------------------------------

def long_run(go) -> np.ndarray:
    """[B x K] the share of time in each state."""
    k = go.shape[1]
    A = np.swapaxes(go, 1, 2) - np.eye(k)
    A[:, -1] = 1
    return np.linalg.solve(A, np.broadcast_to(np.eye(k)[-1][:, None], (len(go), k, 1)))[..., 0]


def walk(x, n, mean, var, go, back: bool = False):
    """The filter over the columns of x [T x B], the longest first, n[b] weeks long: (log likelihood [B], chances of the states given the weeks so far
    [T x B x K]) and with `back` (.., given all weeks [T x B x K], expected moves from state to state [B x K x K])."""
    f = -0.5 * (x[:, :, None] - mean) ** 2 / var - 0.5 * np.log(2 * math.pi * var)
    top = f.max(axis=2)
    f = np.exp(f - top[:, :, None])
    live = (np.arange(len(x))[:, None] < n).sum(axis=1)
    a, c, p = np.zeros(f.shape), np.ones(x.shape), long_run(go)
    for t, k in enumerate(live):
        q = np.einsum("bi,bij->bj", p[:k], go[:k]) * f[t, :k]
        c[t, :k] = s = q.sum(axis=1)
        a[t, :k] = p = q / s[:, None]
    like = ((np.log(c) + top) * (np.arange(len(x))[:, None] < n)).sum(axis=0)
    if not back:
        return like, a
    g, b, moved = np.zeros(f.shape), np.ones(mean.shape), np.zeros(go.shape)
    for t in range(len(x) - 1, -1, -1):
        k = live[t]
        g[t, :k] = a[t, :k] * b[:k]
        if t:
            e = f[t, :k] * b[:k] / c[t, :k, None]
            moved[:k] += a[t - 1, :k, :, None] * e[:, None, :]
            b[:k] = np.einsum("bij,bj->bi", go[:k], e)
    return like, a, g, moved * go


def better(x, g, moved, var, model: Model):
    """(mean, var, go): the next parameters from what the states seem to have been, with the paper's priors and within its restrictions."""
    m0, rows = np.array(model.mean), np.array(model.rows, dtype=float)
    go = moved + rows
    go /= go.sum(axis=2, keepdims=True)
    w = g.sum(axis=0)
    sure = w / var + 1
    mean = ((g * x[:, :, None]).sum(axis=0) / var + m0) / sure
    mean = np.sign(m0) * np.maximum(np.sign(m0) * mean, 0)
    if len(m0) == 4:
        share = long_run(go)
        for i, sign in ((0, -1), (2, 1)):  # a bear regime that gains, or a bull one that loses, goes to the nearest that does neither
            pi, s = share[:, i:i + 2], sure[:, i:i + 2]
            total = (pi * mean[:, i:i + 2]).sum(axis=1)
            push = np.where(sign * total < 0, total / (pi * pi / s).sum(axis=1), 0)
            mean[:, i:i + 2] -= push[:, None] * pi / s
    var = ((g * (x[:, :, None] - mean) ** 2).sum(axis=0) + 0.1) / (w + 1)
    return mean, np.maximum(var, (UNIT / 10) ** 2), go


def prior(mean, var, go, model: Model) -> np.ndarray:
    rows = np.array(model.rows, dtype=float)
    return (-0.5 * (mean - model.mean) ** 2 - 0.5 * np.log(var) - 0.05 / var).sum(axis=1) + (rows * np.log(np.where(rows > 0, go, 1))).sum(axis=(1, 2))


def climb(x, n, found, model: Model, rounds: int):
    """(log posterior, mean, var, go) of each column of x, in units of 2.40%, going on from `found`, the same four."""
    score, mean, var, go = np.full(len(n), -np.inf), *(v.copy() for v in found[1:])
    on = np.arange(len(n))
    for _ in range(rounds):
        like, _, g, moved = walk(x[:, on], n[on], mean[on], var[on], go[on], back=True)
        new = like + prior(mean[on], var[on], go[on], model)
        going = new - score[on] > CLOSE
        score[on] = new
        on, g, moved = on[going], g[:, going], moved[going]
        if not len(on):
            break
        mean[on], var[on], go[on] = better(x[:, on], g, moved, var[on], model)
    return score, mean, var, go


def begin(model: Model, count: int) -> list[tuple]:
    """What `climb` starts from, for each of the starts."""
    rows = np.array(model.rows) / np.sum(model.rows, axis=1, keepdims=True)
    return [(np.zeros(count), np.tile(model.mean, (count, 1)), np.tile(np.square(UNIT * np.array(sd)), (count, 1)), np.tile(rows, (count, 1, 1))) for sd in model.starts]


def best(tries: list[tuple]) -> list[np.ndarray]:
    pick = np.argmax([t[0] for t in tries], axis=0)
    return [np.stack(v)[pick, np.arange(len(pick))] for v in list(zip(*tries))[1:]]


def look(weeks: list[np.ndarray], model: Model, whole: bool = False) -> list[dict]:
    """For each market's weekly returns: `next` [W x K] the chances of the states next week as known at each week's end, and the `mean` and `sd` of the states then.
    With `whole` everything is fitted on all weeks; `smooth` are the chances then, and `go` the moves."""
    k, size = len(model.mean), np.array([len(x) for x in weeks])
    out = [{key: np.full((len(x), k), np.nan) for key in ("next", "mean", "sd", "smooth")} for x in weeks]
    order, tries = np.argsort(-size, kind="stable"), begin(model, len(weeks))
    for e in [size.max()] if whole else range(FIRST, size.max() + 1, REFIT):
        on = order if whole else order[size[order] >= e]
        n, seen = np.minimum(size[on], e), np.minimum(size[on], e + REFIT - 1)
        x, unit = np.zeros((seen[0], len(on))), np.array([weeks[i][:e].std() / UNIT for i in on])
        for b, i in enumerate(on):
            x[:seen[b], b] = weeks[i][:seen[b]] / unit[b]
        for j, t in enumerate(tries):
            got = climb(x[:n[0]], n, [v[on] for v in t], model, ROUNDS if whole or e == FIRST else MORE)
            for v, new in zip(t, got):
                v[on] = new
        mean, var, go = best([[v[on] for v in t] for t in tries])
        _, a, *more = walk(x, seen, mean, var, go, back=whole)
        for b, i in enumerate(on):
            at = slice(0 if whole else e - 1, seen[b])
            out[i]["next"][at], out[i]["mean"][at], out[i]["sd"][at] = a[at, b] @ go[b], mean[b] * unit[b], np.sqrt(var[b]) * unit[b]
            if whole:
                out[i] |= {"smooth": more[0][:seen[b], b], "go": go[b]}
        if whole or e % 520 == 0:
            log.info("%d states: %d weeks, %d markets", k, e, len(on))
    return out


# --- from weeks to the bench and back ----------------------------------------------------------------------------------------------

def weeks_of(m, i: int) -> tuple[np.ndarray, np.ndarray]:
    """(log return of each week from Wednesday to Wednesday, the place of its last open day among the market's open days). A last week that is not over is left out."""
    rows = np.flatnonzero(np.isfinite(m.r[:, i]))
    week = m.day[rows] // turns.WEEK_MS  # 1 January 1970 was a Thursday
    last = np.flatnonzero(np.r_[week[1:] != week[:-1], (m.day[rows[-1]] // 86_400_000) % 7 == 6])
    total = np.cumsum(np.log1p(m.r[rows, i]))[last]
    return np.diff(total, prepend=0.0), last


def held(days: int, last, x) -> np.ndarray:
    """[days] the answer of the last week that had ended by each open day, NaN before the first."""
    at = np.searchsorted(last, np.arange(days), side="right") - 1
    return np.where(at >= 0, x[np.maximum(at, 0)], np.nan)


def side(p) -> np.ndarray:
    return np.where(np.isnan(p), np.nan, np.where(p > 0.5, 1.0, -1.0))


def bull(p) -> np.ndarray:
    return p[:, p.shape[1] // 2:].sum(axis=1)


def quantile(s: dict, q: float) -> np.ndarray:
    """[W] the q quantile of next week's return, by halving."""
    lo, hi = (s["mean"] - 10 * s["sd"]).min(axis=1), (s["mean"] + 10 * s["sd"]).max(axis=1)
    for _ in range(50):
        mid = (lo + hi) / 2
        low = (s["next"] * norm.cdf((mid[:, None] - s["mean"]) / s["sd"])).sum(axis=1) < q
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return (lo + hi) / 2


def density(s: dict, x) -> np.ndarray:
    """[W - 1] log density of each week's return as seen a week before."""
    return np.log((s["next"][:-1] * norm.pdf(x[1:, None], s["mean"][:-1], s["sd"][:-1])).sum(axis=1))


def forecasts(m, weeks, lasts, four, two) -> dict:
    """{kind: how the next week's distribution was forecast}: the gain in log density per week over two states, and the 5% value at risk of three models."""
    out = {}
    for kind in dict.fromkeys(m.kind):
        rows = []
        for i in np.flatnonzero(np.array(m.kind) == kind):
            x, on = weeks[i], np.arange(FIRST - 1, len(weeks[i]) - 1)
            if not len(on):
                continue
            n = np.arange(1, len(x) + 1)
            flat = np.sqrt(np.cumsum(x * x) / n - (np.cumsum(x) / n) ** 2)
            r = m.r[np.flatnonzero(np.isfinite(m.r[:, i])), i]
            now = turns.volatility(r)[lasts[i]] * math.sqrt(len(r) / len(x))
            var = {"four states": quantile(four[i], 0.05), "normal, all weeks": np.cumsum(x) / n + norm.ppf(0.05) * flat, "normal, last months": norm.ppf(0.05) * now}
            hit = {k: x[on + 1] < v[on] for k, v in var.items()}
            loss = {k: ((0.05 - hit[k]) * (x[on + 1] - v[on])).mean() / x.std() for k, v in var.items()}
            d = density(four[i], x)[on] - density(two[i], x)[on]
            rows.append([d.mean(), *[h.mean() for h in hit.values()], *loss.values()])
        got = np.mean(rows, axis=0)
        names = ["four states", "normal, all weeks", "normal, last months"]
        out[str(kind)] = {"markets": len(rows), "log density over two states": float(got[0]), "better in": int(np.sum(np.array(rows)[:, 0] > 0)),
                          "hits of 5%": dict(zip(names, got[1:4].tolist())), "loss": dict(zip(names, got[4:].tolist()))}
    return out


def after(m, weeks, said) -> dict:
    """{model: {kind: the week after a bull and after a bear regime}}: the mean in standard deviations of the market, the t of the difference and the ratio of volatilities.
    shortcut: weeks of markets that move together count as if they did not, so the t is too large."""
    out = {}
    for name, seen in said.items():
        chance = [bull(s["smooth" if name == "whole" else "next"]) for s in seen]
        for kind in dict.fromkeys(m.kind):
            some = [i for i, k in enumerate(m.kind) if k == kind]
            p = np.concatenate([chance[i][:-1] for i in some])
            x = np.concatenate([weeks[i][1:] / weeks[i].std() for i in some])
            up, down = x[p > 0.5], x[p <= 0.5]
            if min(len(up), len(down)) > 1:
                t = (up.mean() - down.mean()) / math.sqrt(up.var() / len(up) + down.var() / len(down))
                out.setdefault(name, {})[str(kind)] = {"bull": float(up.mean()), "bear": float(down.mean()), "t": float(t), "volatility bear/bull": float(down.std() / up.std()), "share bull": len(up) / (len(up) + len(down))}
    return out


def like_the_paper(m, weeks, lasts, four) -> dict:
    """US stocks 1926 to January 2010, next to its Table 4, and the autumn of 2008 as seen at the time."""
    i = m.name.tolist().index("US stocks")
    end = m.day[np.flatnonzero(np.isfinite(m.r[:, i]))[lasts[i]]].astype("datetime64[ms]").astype("datetime64[D]")
    x = weeks[i][end <= np.datetime64("2010-01-20")]
    got = look([x], FOUR, whole=True)[0]
    p = bull(four[i]["next"])
    autumn = (end >= np.datetime64("2007-07-01")) & (end <= np.datetime64("2009-12-31"))
    return {"weeks": len(x), "mean_%": (100 * got["mean"][0]).tolist(), "sd_%": (100 * got["sd"][0]).tolist(), "stay": np.diag(got["go"]).tolist(),
            "share of time": long_run(got["go"][None])[0].tolist(), "bull regime next week": {str(d): float(v) for d, v in zip(end[autumn], p[autumn])}}


# --- the study -----------------------------------------------------------------------------------------------------------------------

def exposures(m, weeks, lasts) -> tuple[dict, dict, dict]:
    """(what the trials want after each open day, the same of the controls, what the models said)."""
    said = {"four": look(weeks, FOUR), "two": look(weeks, TWO), "whole": look(weeks, FOUR, whole=True)}
    trend = turns.exposures(m, turns.Method(turns.trend12))
    of = lambda by_week: [held(len(t), last, v) for t, last, v in zip(trend, lasts, by_week)]  # noqa: E731
    half = lambda x: [(a + b) / 2 for a, b in zip(x, trend)]  # noqa: E731
    regime, two = (of([side(bull(s["next"])) for s in said[k]]) for k in ("four", "two"))
    trials = {"regime": regime, "with trend": half(regime),
              "expected": of([np.where(np.isnan(s["next"][:, 0]), np.nan, np.where((s["next"] * s["mean"]).sum(axis=1) > 0, 1.0, -1.0)) for s in said["four"]])}
    late = lambda by_week: [np.r_[np.full(FIRST - 1, np.nan), v[FIRST - 1:]] for v in by_week]  # noqa: E731
    calm = []
    for i, t in enumerate(trend):
        vol = turns.volatility(m.r[np.isfinite(m.r[:, i]), i])
        mean = np.nancumsum(vol) / np.maximum(np.cumsum(np.isfinite(vol)), 1)
        calm.append(np.where(np.arange(len(t)) < lasts[i][FIRST - 1], np.nan, np.where(vol < mean, 1.0, -1.0)))
    controls = {"two states": two, "two states with trend": half(two), "calm": calm,
                "whole sample": of(late([side(bull(s["next"])) for s in said["whole"]])), "smoothed": of(late([side(bull(s["smooth"])) for s in said["whole"]]))}
    return {k: trials[k] for k in ("regime", "expected", "with trend")}, controls, said


def cached(root: str) -> dict:
    """{name: exposures} of the bench's 30 methods, from the last run of `pradolab.xs.turning`."""
    out = {}
    for k in methods():
        with open(max(glob.glob(os.path.join(root, "markets", "exposures", f"{k}-????????????????.pkl")), key=os.path.getmtime), "rb") as f:
            out[k] = pickle.load(f)
    return out


def study(root: str, coins: str, out: str, name: str = "result") -> dict:
    m = world(root, coins)
    weeks, lasts = zip(*[weeks_of(m, i) for i in range(len(m.name))])
    trials, controls, said = exposures(m, weeks, lasts)
    log.info("the states are known")
    fast = lru_cache(None)(lambda raw, slow=turns.volatility: slow(np.frombuffer(raw)))
    with patch.object(turns, "volatility", lambda r, com=60.0: fast(r.tobytes())):
        rows, nets = turns.run(m, methods() | {k: turns.Method(None, "Maheu, McCurdy, Song 2012") for k in trials}, markets.phases_of, cached(root) | trials)
        turns.show(rows)
        base = turns.exposures(m, turns.Method(turns.trend12))
        full = {k: [np.where(np.isfinite(a), a, b) for a, b in zip(x, base)] for k, x in ({"trend12": base, "hold": [np.ones(len(b)) for b in base]} | trials | controls).items()}
        by_kind = {k: turns.together(m, turns.weekly(m, x)) for k, x in full.items()}
        with patch.dict(turns.COST, {k: 2 * v for k, v in turns.COST.items()}):
            double = {k: turns.together(m, turns.weekly(m, x))[0] for k, x in full.items()}
    net = {k: v[0] for k, v in by_kind.items()}
    bench = {r["method"]: r for r in rows}
    year = (np.arange(len(nets)) * turns.WEEK_MS + m.day[0]).astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    books = {}
    for k, x in net.items():
        others = np.isin(year, range(1990, 2027))
        gain, draws = gains(net["trend12"][:, None], x[:, None], 4, turns.WEEKS)
        books[k] = {"sharpe": turns.sharpe(x), "gain": float(gain[0]), "gain_95": np.quantile(draws[:, 0], (0.025, 0.975)).tolist(), "p": float(p_of(draws)[0]) if k != "trend12" else None,
                    "gain_double_costs": turns.sharpe(double[k]) - turns.sharpe(double["trend12"]), "drawdown_same_vol": worst(x),
                    "gain_by_period": {f"{a}-{z}": turns.sharpe(x[on]) - turns.sharpe(net["trend12"][on]) for a, z in PERIODS for on in [(year >= a) & (year <= z)]},
                    "since 1990": turns.sharpe(x[others]), "kinds": {str(i): turns.sharpe(v) for i, v in by_kind[k][1].items()},
                    "with hold": float(np.corrcoef(x, net["hold"])[0, 1]), "with trend12": float(np.corrcoef(x, net["trend12"])[0, 1]),
                    "long": {str(i): float(np.nanmean(np.concatenate([np.where(np.isfinite(v), v > 0, np.nan) for v, c in zip(full[k], m.kind) if c == i]))) for i in dict.fromkeys(m.kind)}}
    names = list(trials)
    gain, draws = gains(np.column_stack([net["trend12"]] * 3), np.column_stack([net[k] for k in names]), 4, turns.WEEKS)
    extra = float(np.mean([books[k]["gain_double_costs"] for k in names]))
    verdict = {"mean gain": float(gain.mean()), "95": np.quantile(draws.mean(axis=1), (0.025, 0.975)).tolist(), "p": float(p_of(draws.mean(axis=1)[:, None])[0]), "double costs": extra}
    alone = {}
    for kind, base_kind in by_kind["trend12"][1].items():
        on = np.isfinite(base_kind)
        gain_kind, drawn = gains(np.column_stack([base_kind[on]] * 3), np.column_stack([by_kind[k][1][kind][on] for k in names]), 4, turns.WEEKS)
        alone[str(kind)] = {k: {"gain": float(g), "p": float(q)} for k, g, q in zip(names, gain_kind, p_of(drawn))}
    verdict["passed"] = bool(verdict["mean gain"] > 0 and verdict["p"] < 0.05 and extra > 0)
    for k in names:
        keep = ("caught", "caught12", "caught_bull", "caught_bear", "delay", "missed", "flips", "kinds_better", "halves", "p_adj", "p", "candidate", "passed")
        books[k]["bench"] = {a: bench[k][a] for a in keep}
        books[k]["passed"] = bool(bench[k]["passed"] and books[k]["gain_double_costs"] > 0)
    same = [np.sign(a) == np.sign(b) for a, b in zip(trials["regime"], controls["calm"])]
    agree = float(np.mean(np.concatenate([v[np.isfinite(b)] for v, b in zip(same, controls["calm"])])))
    got = {"together": verdict, "books": books, "bench": {r["method"]: r["sharpe"] for r in rows}, "kinds alone": alone, "the week after": after(m, weeks, said), "calm agrees": agree, "forecasts": forecasts(m, weeks, lasts, said["four"], said["two"]),
           "like the paper": like_the_paper(m, weeks, lasts, said["four"])}
    atomic_write(os.path.join(out, f"{name}.json"), lambda f: f.write(json.dumps(got, indent=1, default=float).encode()))
    np.savez_compressed(os.path.join(out, f"nets-{name}.npz"), day=np.arange(len(nets)) * turns.WEEK_MS + m.day[0], **net)
    return got


def show(got: dict):
    print(f"\n{'':<24}{'Sharpe':>8}{'gain':>7}{'95%':>16}{'p':>6}{'x2 costs':>10}{'worst':>7}  by period; passed")
    for k, b in got["books"].items():
        print(f"{k:<24}{b['sharpe']:>8.2f}{b['gain']:>+7.2f}{b['gain_95'][0]:>+9.2f}..{b['gain_95'][1]:<+5.2f}{b['p'] if b['p'] is not None else math.nan:>6.3f}{b['gain_double_costs']:>+10.2f}"
              f"{b['drawdown_same_vol']:>7.0%}  " + " ".join(f"{v:+.2f}" for v in b["gain_by_period"].values()) + f"  {b.get('passed', '')}")
    print("the three together:", json.dumps(got["together"]))
    for k in ("kinds alone", "the week after", "calm agrees", "forecasts"):
        print(f"{k}:", json.dumps(got[k]))


def main():
    p = argparse.ArgumentParser(prog="python -m research.four_states")
    p.add_argument("--root", required=True)
    p.add_argument("--coins", required=True, help="the daily coin panel (.npz) that `pradolab.xs` built")
    p.add_argument("--out", required=True)
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    background()
    os.makedirs(a.out, exist_ok=True)
    atomic_write(os.path.join(a.out, "plan.txt"), lambda f: f.write(__doc__.encode()))
    if a.strict:
        global ROUNDS, MORE, CLOSE
        ROUNDS, MORE, CLOSE = 1000, 150, 0.001
    show(study(a.root, a.coins, a.out, "result-strict" if a.strict else "result"))


if __name__ == "__main__":
    main()
