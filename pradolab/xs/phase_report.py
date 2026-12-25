"""What the saved strategies made in each regime, and whether switching between them by regime would have paid (TG-74).

    python -m pradolab.xs phases RUN_DIR --root E:\\tgdata --out DIR

Reads the daily returns of a finished run, trains nothing. Row i of a run is the holding day that starts at row start + i of
the panel, and so is state[i] here: a detector's state at that row was known when the day's trade was made, the hindsight
state was not and only describes.

- `by_state`: every trial's Sharpe on the days of each state, its error from whole phases (`phases.split`).
- `luck`: with thousands of trials some differ between bullish and bearish days whatever "bullish" means. So the same
  count is made for random regimes with the detector's own shares and lengths of stay (`phases.chain`).
- `route`: `combos.follow` with a regime: every 91 days the best trial (or the best 5%) so far ON THE DAYS OF EACH STATE,
  held while that state lasts. Fixed before the first run: ten detectors x two ways to pick = 20 accounts, all counted as
  trials. The question is not whether an account makes money but whether it beats `follow` without a regime and the same
  account under random regimes. As with `follow`, nothing undoes that we knew in 2026 which strategies to list.
"""
import json
import math

import numpy as np

from . import classics, lab, phases, strategies
from .learned.combos import LOOK, SWITCH, TOP, follow
from .learned.context import paired, sharpe

ROUTED = (*phases.DIRECTION, *phases.STRESS)
PICKS = ("best", "best 5%")
MIN_DAYS = 60  # days of a state before anything is picked for it


def representatives(trials: list[dict]) -> dict[str, int]:
    """{family: column} the first trial in the GRID of every textbook family, its newest version if it was corrected."""
    first, out = {}, {}
    for family, params, _ in strategies.GRID + classics.grid():
        first.setdefault(family, json.dumps(params, sort_keys=True))
    for i, m in enumerate(trials):
        if json.dumps({k: v for k, v in m["params"].items() if k != "run"}, sort_keys=True) == first.get(m["family"]):
            out[m["family"]] = i
    return out


def by_state(net, state, n_boot: int = 2000, seed: int = 0) -> dict:
    """`phases.split` of every column of `net` [T x N] at once: {state: {days, phases, sharpe [N], se [N], mean [N]}}."""
    run, rng, out = phases.episodes(state), np.random.default_rng(seed), {}
    ratio = lambda n, a, b: a / n / np.sqrt(np.maximum(b / n - (a / n) ** 2, 1e-18)) * math.sqrt(lab.YEAR)  # noqa: E731
    for s in np.unique(state[np.isfinite(state)]):
        rows = np.flatnonzero(state == s)
        first = np.flatnonzero(np.r_[True, np.diff(run[rows]) > 0])
        parts = [np.add.reduceat(v, first, axis=0) for v in (np.ones((len(rows), 1)), net[rows], net[rows] ** 2)]
        k, drawn = len(first), np.zeros((n_boot, len(first)))
        np.add.at(drawn, (np.arange(n_boot)[:, None], rng.integers(0, k, (n_boot, k))), 1)
        out[float(s)] = {"days": len(rows), "phases": k, "sharpe": ratio(*(v.sum(axis=0) for v in parts)),
                         "se": ratio(*(drawn @ v for v in parts)).std(axis=0) if k > 1 else np.full(net.shape[1], np.nan),
                         "mean": net[rows].mean(axis=0) * lab.YEAR}
    return out


def gap(net, states) -> np.ndarray:
    """[M x N] each trial's mean day in state 1 less its mean day in state -1, for each of the regimes [M x T]."""
    up, down = (states == 1).astype(float), (states == -1).astype(float)
    n = [on.sum(axis=1, keepdims=True) for on in (up, down)]
    return np.where((n[0] > 0) & (n[1] > 0), up @ net / np.maximum(n[0], 1) - down @ net / np.maximum(n[1], 1), 0.0)


def luck(net, state, n: int = 1000, seed: int = 0) -> dict:
    """The gap of every trial between state 1 and -1 against `n` random regimes: `p` [N] two-sided for one trial taken alone,
    and `hits`, how many trials are below 5%, next to how many the random regimes reach (`usual` = 5% to 95% of them)."""
    rng = np.random.default_rng(seed)
    d = gap(net, np.stack([state] + [phases.chain(state, rng) for _ in range(n)]))
    size = np.abs(d)
    p = np.column_stack([(n + 1 - np.searchsorted(np.sort(x), x)) / (n + 1) for x in size.T])  # all rows judged alike
    hits = (p <= 0.05).sum(axis=1)
    return {"gap": d[0] * lab.YEAR, "p": p[0], "hits": int(hits[0]), "usual": np.percentile(hits[1:], [5, 95]).tolist(),
            "median": float(np.median(hits[1:])), "p_hits": float((np.sum(hits[1:] >= hits[0]) + 1) / (n + 1))}


def _cost(held, new) -> float:
    """`follow`'s price of a switch; to or from cash is half of it."""
    if not len(held) or not len(new):
        return SWITCH / 2 if len(held) or len(new) else 0.0
    return SWITCH * (1 - len(np.intersect1d(held, new)) / len(new))


def route(net, state, square=None, before=None) -> tuple[np.ndarray, np.ndarray]:
    """([T x 2] after costs, [T x 2] before) of the accounts that hold, in each state, the best trial or the best 5% on the
    past days of that state. In cash before the first look, in an unknown state and in one with too few days so far."""
    square, before = net ** 2 if square is None else square, net if before is None else before
    codes = np.unique(state[np.isfinite(state)])
    now = np.where(np.isfinite(state), np.searchsorted(codes, np.nan_to_num(state)), -1)
    n, a, b = np.zeros((len(codes), 1)), np.zeros((len(codes), net.shape[1])), np.zeros((len(codes), net.shape[1]))
    out, plain, held, seen = np.zeros((len(net), 2)), np.zeros((len(net), 2)), [(), ()], 0
    for t in range(4 * LOOK, len(net), LOOK):
        on = (now[seen:t - 1] == np.arange(len(codes))[:, None]).astype(float)  # row t - 1 is not complete at the decision of t
        n, a, b, seen = n + on.sum(axis=1, keepdims=True), a + on @ net[seen:t - 1], b + on @ square[seen:t - 1], t - 1
        best = {k: np.argsort(-sharpe(a[k] / n[k], b[k] / n[k]), kind="stable") for k in range(len(codes)) if n[k] >= MIN_DAYS}
        end = min(t + LOOK, len(net))
        for i, top in enumerate((1, max(1, round(TOP * net.shape[1])))):
            for k, order in best.items():
                rows = t + np.flatnonzero(now[t:end] == k)
                for into, x in ((out, net), (plain, before)):
                    into[rows, i] = x[np.ix_(rows, order[:top])].mean(axis=1)
            for u in [t, *(t + 1 + np.flatnonzero(np.diff(now[t:end])))]:
                new = best[now[u]][:top] if now[u] in best else ()
                out[u, i] -= _cost(held[i], new)
                held[i] = new
    return out, plain


def accounts(net, before, day, states: dict, n: int = 200, seed: int = 0) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """(trials, net, before costs) of the 20 accounts; each trial also says how it did against no regime and against chance."""
    square, trials, cols, plain = net ** 2, [], [], []
    base = [follow(net), follow(net, TOP)]
    score = lambda x: sharpe(x.mean(axis=0), (x ** 2).mean(axis=0))  # noqa: E731
    for name in ROUTED:
        rng = np.random.default_rng(seed)
        got, raw = route(net, states[name], square, before)
        fake = np.array([score(route(net, phases.chain(states[name], rng), square)[0]) for _ in range(n)])
        for i, pick in enumerate(PICKS):
            diff, se, p = paired(got[:, i], base[i], sharpe)
            trials.append({"family": "phase_router", "params": {"state": name, "pick": pick}, **lab.summary(got[:, i]),
                           "sharpe_before_costs": lab.summary(raw[:, i])["sharpe"], "ruined": None,
                           "yearly": lab.yearly(day, got[:, i]), "no_regime": float(score(base[i])),
                           "gain": diff, "gain_se": se, "gain_p": p, "random": np.percentile(fake[:, i], [5, 50, 95]).tolist(),
                           "random_p": float((np.sum(fake[:, i] >= score(got[:, i])) + 1) / (n + 1))})
        cols.append(got)
        plain.append(raw)
    return trials, np.hstack(cols), np.hstack(plain)


# --- the pages -------------------------------------------------------------------------------------------------------

def _names(state: str) -> dict:
    return {1.0: "calm", -1.0: "wild"} if state in phases.STRESS else phases.NAMES


def print_detectors(p, states: dict) -> dict:
    """What each detector says how often, and how late it is."""
    dated, out = phases.swing_states(phases.bitcoin(p))[1], {}
    first = len(p.day) - 1 - len(states["stage"])
    print(f"\n{'detector':<11}{'states: share of days in so many phases':<66}{'right':>7}{'median delay':>14}{'missed':>9}")
    for name, s in states.items():
        run = phases.episodes(s)
        kind = [s[np.argmax(run == k)] for k in range(run.max() + 1)]
        share = {_names(name)[c]: {"days": float(np.mean(s == c)), "phases": int(np.sum(np.equal(kind, c)))}
                 for c in np.unique(s[np.isfinite(s)])}
        late = phases.delay(s, dated[first:-1]) if name in phases.DIRECTION and name != "stages4" else {}
        out[name] = {"states": share, **late}
        print(f"{name:<11}" + f"{', '.join(f'{k} {v['days']:.0%} in {v['phases']}' for k, v in share.items()):<66}" + (
            f"{late['agree']:>7.0%}{late['median_delay']:>11.0f} d.{late['missed']:>5} / {late['phases']}" if late else ""))
    print("right = share of days on which the live state is the one that was dated afterwards")
    return out


def print_split(title: str, rows: dict, parts: dict, names: dict):
    print(f"\n{title}\n{'Sharpe on the days of a state':<44}" + "".join(
        f"{f'{names[s]} ({v['days']} d., {v['phases']} ph.)':>28}" for s, v in parts.items()))
    for name, i in rows.items():
        print(f"{name[:43]:<44}" + "".join(f"{f'{v['sharpe'][i]:.2f} +- {v['se'][i]:.2f}':>28}" for v in parts.values()))


def report(p, ctx, start: int, trials: list[dict], net, before, label) -> tuple[dict, list[dict], np.ndarray, np.ndarray, dict]:
    """Prints everything; returns (what goes into phases.json, the accounts' trials, net, before, arrays for splits.npz)."""
    span = slice(start, start + len(net))
    states = {k: phases.detect(p, ctx, k)[span] for k in ROUTED} | {"hindsight": phases.hindsight(p)[span]}
    doc, arrays = {"detectors": print_detectors(p, states)}, {}
    reps = representatives(trials)
    best = np.argsort(-np.nan_to_num([m["sharpe"] for m in trials]), kind="stable")[:10]
    shown = {**{f: i for f, i in sorted(reps.items())}, **{label(trials[i]): int(i) for i in best}}
    parts = {k: by_state(net, s) for k, s in states.items()}
    average = net[:, list(reps.values())].mean(axis=1)
    print(f"\nAll {len(reps)} textbook families in equal parts, Sharpe by live state (hindsight: description only)")
    doc["average"] = {}
    for name, s in states.items():
        got = doc["average"][name] = {_names(name)[k]: v for k, v in phases.split(average, s).items()}
        print(f"  {name:<11}" + "  ".join(f"{k} {v['sharpe']:.2f} +- {v['se']:.2f}" for k, v in got.items()))
    print_split("BY LIVE STATE of `swing`, known at the trade", shown, parts["swing"], phases.NAMES)
    print_split("BY HINDSIGHT DATES, description only: nobody could trade this", shown, parts["hindsight"], phases.NAMES)
    print(f"\nTrials whose bullish and bearish (or calm and wild) days differ at 5%, of {net.shape[1]:,}, and what random "
          f"regimes give\n{'':<13}{'trials':>8}{'random 5-95%':>16}{'chance':>9}   of the {len(reps)} textbook families")
    doc["luck"] = {}
    for name, s in states.items():
        got = luck(net, s)
        few = np.sum(got["p"][list(reps.values())] <= 0.05)
        doc["luck"][name] = {k: got[k] for k in ("hits", "usual", "median", "p_hits")} | {"families": int(few)}
        print(f"  {name:<11}{got['hits']:>8,}{got['usual'][0]:>8,.0f}-{got['usual'][1]:<7,.0f}{got['p_hits']:>9.1%}{few:>6}")
        arrays |= {f"{name}/gap": got["gap"], f"{name}/p": got["p"]}
        arrays |= {f"{name}/{s:g}/{k}": v[k] for s, v in parts[name].items() for k in ("sharpe", "se", "mean")}
    routed, out, plain = accounts(net, before, p.day[span], states)
    print(f"\n{'accounts that switch by regime':<34}{'Sharpe':>8}{'no regime':>11}{'gain':>17}{'p':>7}{'random 5-95%':>16}"
          f"{'as good by chance':>19}")
    for m in routed:
        print(f"{m['params']['state'] + ', ' + m['params']['pick']:<34}{m['sharpe']:>8.2f}{m['no_regime']:>11.2f}"
              f"{f'{m['gain']:+.2f} +- {m['gain_se']:.2f}':>17}{m['gain_p']:>7.2f}"
              f"{f'{m['random'][0]:.2f} to {m['random'][2]:.2f}':>16}{m['random_p']:>19.0%}")
    doc["representatives"] = {f: {"trial": label(trials[i]), **{
        name: {_names(name)[s]: {k: float(v[k][i]) for k in ("sharpe", "se", "mean")} for s, v in parts[name].items()}
        | {"gap": float(arrays[f"{name}/gap"][i]), "p": float(arrays[f"{name}/p"][i])} for name in states}}
        for f, i in shown.items()}
    return doc, routed, out, plain, arrays
