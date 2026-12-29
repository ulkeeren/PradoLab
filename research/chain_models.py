r"""Does what happens on a coin's blockchain tell where its price goes? The dollar bar models with the chain's own numbers (TG-87).

    python -m research.chain_models --root E:\tgdata --out E:\tgdata\xs\runs\chain-tg87 [--device cuda] [--scopes three,own,tokens]
    needs: python -m pradolab.xs.chain (blocks of Bitcoin, Ethereum and BNB Chain) and python -m pradolab.xs.dollar build

The model is `direction` of xs/sampled.py: triple-barrier labels on 25 dollar bars a day, all inputs it had (price, flow, funding, positioning), a
refit every 91 days from 2021 on, filled at the next fine bar, 7 bps a side, funding. Here it also gets `NAMES`, 12 numbers of the chain
the coin lives on: transactions, gas or block weight used, how full the blocks are, fees, coins moved, mining, and the price against the use.
- Known when? The sums of a UTC day count from `DELAY` hours after its end: AWS had the blocks 0.5 h (BTC) and about 4 h (ETH, BNB) after it.
  A block never changes once it is final, so a file that AWS wrote again later says the same.
- Fees: Bitcoin's as paid, Ethereum's base fee (it exists since August 2021), BNB Chain's is always 0 and left out.
Fixed before the first run, 24 trials, 12 pairs with and without the chain:
- scopes: `three`: one model for BTC, ETH and BNB. `own`: a model for each. `tokens`: one model for all coins that chains.toml puts on one of the three
  chains and that may be held (the 50 largest of the months before).
- labels over 25 bars (about a day) or 175 (about a week). XGBoost or the line on the same inputs.
What counts: the chain helps if the mean gain in Sharpe over the 12 pairs is above zero with p < 5% (bootstrap of blocks of 20 days, the same days
for all). A single pair counts only with p < 5% after Holm's correction for the 12, a higher AUC, a gain at double costs too, and more than
19 of 20 controls: the same model with the chain's days shifted by a year or more. Then, and only then, it goes to the SPA test with all older trials.
"""
import argparse
import json
import logging
import os
import tempfile

import numpy as np

from pradolab.backtest.data import DAY_MS, HOUR_MS
from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import chain, lab, sampled, sectors
from research.coin_cap import BLOCK, DRAWS, sharpe

log = logging.getLogger("pradolab.chain")

CHAINS = {"Bitcoin": "btc", "Ethereum": "eth", "BNBChain": "bnb"}
DELAY = {"btc": 1, "eth": 5, "bnb": 5}  # hours
NAMES = ["txs_1", "txs_7", "used_1", "used_7", "full_7", "full_1", "fee_1", "fee_7", "moved_7", "work_30", "blocks_7", "price_to_use"]
HORIZONS, CONTROLS = (25, 175), 20


def mean(x, k: int) -> np.ndarray:
    """Of the last k days; NaN where one of them is."""
    out = np.full(len(x), np.nan)
    if len(x) >= k:
        out[k - 1:] = np.lib.stride_tricks.sliding_window_view(x, k).mean(axis=1)
    return out


def table(root, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(when the row is known in ms, [days x NAMES]); the last column is what the price's growth is held against."""
    x = chain.days(root, name)
    n, nothing = len(x["day"]), np.full(len(x["day"]), np.nan)
    full = x["used"] / x["room"] if "used" in x else x["used_weight"] / (4e6 * x["blocks"])
    used, fee, moved = x.get("used", x.get("used_weight")), nothing, nothing
    if name == "btc":
        f = chain.days(root, "btc_fees")
        at = np.searchsorted(f["day"], x["day"])
        ok = (at < len(f["day"])) & (f["day"][np.minimum(at, len(f["day"]) - 1)] == x["day"])
        put = lambda v: np.where(ok, v[np.minimum(at, len(v) - 1)], np.nan)  # noqa: E731
        fee, moved = put(f["fees"]) / used, put(f["moved"])
    elif name == "eth":
        fee = np.where(x["burned"] > 0, x["burned"], np.nan) / used
    work = np.where(x["work"] > 0, x["work"], np.nan) / x["blocks"] if "work" in x else nothing
    with np.errstate(divide="ignore", invalid="ignore"):
        now = lambda v: np.log(v / mean(v, 30))  # noqa: E731
        slow = lambda v: np.log(mean(v, 7) / mean(v, 90))  # noqa: E731
        out = np.column_stack([now(x["txs"]), slow(x["txs"]), now(used), slow(used), mean(full, 7), full - mean(full, 30), now(fee), slow(fee), slow(moved),
                               np.log(work / np.r_[np.full(30, np.nan), work[:-30]]) if n > 30 else nothing, slow(x["blocks"].astype(float)), slow(x["txs"])])
    return (x["day"] + 1) * DAY_MS + DELAY[name] * HOUR_MS, np.where(np.isfinite(out), out, np.nan)


def homes(world) -> dict[int, str]:
    """{instrument: its chain's table}"""
    m = sectors.load("chains")["asset"]
    return {j: CHAINS[c] for j, s in enumerate(world.names) if (c := m.get(sectors.instrument_id(s))) in CHAINS}


def chain_inputs(rows, tables: dict, home: dict[int, str], shift=None) -> np.ndarray:
    """[rows x NAMES] what each bar's own chain was known to do. `shift` (a generator): its days turned by a year or more, the controls."""
    out, turn = np.full((len(rows.at), len(NAMES)), np.nan, np.float32), {}
    for j, s in rows.of.items():
        if j not in home:
            continue
        when, x = tables[home[j]]
        if shift is not None:
            k = turn.setdefault(home[j], int(shift.integers(365, len(x) - 365)))
            x = np.roll(x, k, axis=0)
        i = np.searchsorted(when, rows.at[s], "right") - 1
        ok = (i >= 0) & (rows.at[s] - when[np.maximum(i, 0)] < 3 * DAY_MS)
        out[s] = np.where(ok[:, None], x[np.maximum(i, 0)], np.nan)
        mark = rows.world.mark[:, j]
        with np.errstate(divide="ignore", invalid="ignore"):
            grown = np.log(mark / mean(mark, 90))
        d = np.searchsorted(rows.world.day, rows.at[s], "right") - 1
        out[s, -1] = np.where(d >= 0, grown[np.maximum(d, 0)], np.nan) - out[s, -1]
    return out


def bootstrap(a, b, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """([k] gain in Sharpe of the columns of b over a, [DRAWS x k] the same on drawn blocks of days)."""
    rng, n = np.random.default_rng(seed), len(a)
    draws = np.empty((DRAWS, a.shape[1]))
    for i in range(DRAWS):
        k = ((rng.integers(n, size=n // BLOCK + 1)[:, None] + np.arange(BLOCK)) % n).ravel()[:n]
        draws[i] = sharpe(b[k]) - sharpe(a[k])
    return sharpe(b) - sharpe(a), draws


def alone(x) -> float:
    return float(sharpe(x[:, None])[0])


def p_of(draws) -> np.ndarray:
    """Two-sided: how often the drawn gain is on the other side of zero; a model that never trades gains nothing and counts for both."""
    d = np.nan_to_num(draws)
    return np.minimum(2 * np.minimum((d <= 0).mean(axis=0), (d >= 0).mean(axis=0)) + 1 / len(draws), 1)


def holm(p) -> np.ndarray:
    order, out = np.argsort(p), np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate(np.asarray(p)[order] * (len(p) - np.arange(len(p)))), 1)
    return out


class Study:
    def __init__(self, root, scope: str, horizon: int, device: str, symbols=None):
        self.scope, self.horizon = scope, horizon
        m = sectors.load("chains")["asset"]
        if scope == "tokens" and symbols is None:
            with open(os.path.join(root, "bars", "dollar", "kinds.json"), encoding="utf-8") as f:
                symbols = [s for s in json.load(f) if m.get(sectors.instrument_id(s)) in CHAINS]
        self.world = sampled.World(root, symbols or ["BTCUSDT", "ETHUSDT", "BNBUSDT"])
        self.home = homes(self.world)
        self.rows = sampled.Rows(self.world, "dollar", horizon=horizon)
        self.tables = {c: table(root, c) for c in set(self.home.values())}
        self.plain = self.rows.columns(True)
        old, n = self.rows.X, len(self.plain)
        X = np.memmap(tempfile.TemporaryFile(), np.float32, "w+", shape=(len(old), n + len(NAMES)))
        for a in range(0, len(old), 500_000):
            X[a:a + 500_000, :n] = old[a:a + 500_000]
        self.rows.X, self.with_chain = X, np.arange(n + len(NAMES))
        self.put(None)
        self.fits = {"xgb": sampled.booster("cpu" if scope == "own" else device), "line": sampled.line}
        log.info("%s, %d bars ahead: %d instruments, %d rows, chain known on %.0f%% of them", scope, horizon, len(self.world.names), len(X),
                 100 * np.isfinite(X[:, n]).mean())

    def put(self, shift):
        self.rows.X[:, len(self.plain):] = chain_inputs(self.rows, self.tables, self.home, shift)

    def one(self, model: str, columns) -> tuple[dict, dict]:
        rows, fit = self.rows, self.fits[model]
        if self.scope == "own":
            p = np.full(len(rows.at), np.nan)
            for s in rows.of.values():
                mine = np.zeros(len(rows.at), bool)
                mine[s] = rows.ok[s]
                p[s] = sampled.walk(rows, rows.y, mine, fit, columns)[s]
        else:
            p = sampled.walk(rows, rows.y, rows.ok, fit, columns)
        return sampled.daily(self.world, sampled.bets(rows, sampled.direction(rows, p)), self.world.coin), sampled.skill(rows, p)


def run(root, out, scopes, device: str, symbols=None, horizons=HORIZONS, controls: int = CONTROLS) -> dict:
    os.makedirs(out, exist_ok=True)
    trials, nets, day = [], {}, None
    path = os.path.join(out, "trials.json")

    def save():
        atomic_write(os.path.join(out, "nets.npz"), lambda f: np.savez_compressed(f, day=day, **nets))
        atomic_write(path, lambda f: f.write(json.dumps(trials, indent=1).encode()))
    for scope in scopes:
        for h in horizons:
            s = Study(root, scope, h, device, symbols)
            for model in s.fits:
                pair = {}
                for inputs, columns in (("plain", s.plain), ("chain", s.with_chain)):
                    r, known = s.one(model, columns)
                    day, pair[inputs] = r["day"], r
                    key = f"{scope}|{h}|{model}|{inputs}"
                    nets[key + "|net"], nets[key + "|before"] = r["net"], r["before_costs"]
                    m = lab.summary(r["net"], r)
                    trials.append({"scope": scope, "horizon": h, "model": model, "inputs": inputs, "skill": known, **m, "yearly": lab.yearly(day, r["net"])})
                    log.info("%-34s Sharpe %+.2f, before costs %+.2f, AUC %.4f, %.0f trades a year", key, m["sharpe"], m["sharpe_before_costs"],
                             known.get("auc", np.nan), m["turnover_per_year"])
                a, b = pair["plain"], pair["chain"]
                gain, draws = bootstrap(a["net"][:, None], b["net"][:, None])
                t = trials[-1]
                t["gain"], t["p"] = float(gain[0]), float(p_of(draws)[0])
                t["gain_auc"] = t["skill"].get("auc", np.nan) - trials[-2]["skill"].get("auc", np.nan)
                t["gain_double_costs"] = alone(b["net"] - b["fees"]) - alone(a["net"] - a["fees"])
                if gain[0] > 0 and t["p"] < 0.05:
                    t["controls"] = []
                    for i in range(controls):
                        s.put(np.random.default_rng(1000 + i))
                        t["controls"].append(alone(s.one(model, s.with_chain)[0]["net"]) - alone(a["net"]))
                    s.put(None)
                    log.info("controls: %d of %d below the real gain", sum(c < t["gain"] for c in t["controls"]), controls)
                save()
            del s
    return report(trials, nets)


def report(trials, nets) -> dict:
    pairs = [t for t in trials if "gain" in t]
    key = lambda t, x: f"{t['scope']}|{t['horizon']}|{t['model']}|{x}|net"  # noqa: E731
    a, b = (np.column_stack([nets[key(t, x)] for t in pairs]) for x in ("plain", "chain"))
    gain, draws = bootstrap(a, b)
    together = np.nanmean(draws, axis=1)
    fixed = holm([t["p"] for t in pairs])
    print(f"{'scope':<8}{'ahead':>6} {'model':<6}{'Sharpe':>8}{'+chain':>8}{'gain':>8}{'p':>7}{'Holm':>7}{'AUC':>9}{'+chain':>9}{'gain x2 costs':>15}  controls below")
    for t, q in zip(pairs, fixed):
        twin = trials[trials.index(t) - 1]
        c = f"{sum(x < t['gain'] for x in t['controls'])} of {len(t['controls'])}" if "controls" in t else "-"
        t["holm"] = float(q)
        t["passes"] = bool(q < 0.05 and t["gain"] > 0 and t["gain_auc"] > 0 and t["gain_double_costs"] > 0 and "controls" in t
                           and sum(x < t["gain"] for x in t["controls"]) >= 0.95 * len(t["controls"]))
        print(f"{t['scope']:<8}{t['horizon']:>6} {t['model']:<6}{twin['sharpe']:>+8.2f}{t['sharpe']:>+8.2f}{t['gain']:>+8.2f}{t['p']:>7.3f}{q:>7.3f}"
              f"{twin['skill'].get('auc', np.nan):>9.4f}{t['skill'].get('auc', np.nan):>9.4f}{t['gain_double_costs']:>+15.2f}  {c}{'  PASSES' if t['passes'] else ''}")
    p = float(p_of(together[:, None])[0])
    out = {"mean_gain": float(np.nanmean(gain)), "interval": np.quantile(together, [0.025, 0.975]).tolist(), "p": p, "passes": bool(p < 0.05 and np.nanmean(gain) > 0)}
    print(f"all {len(pairs)} pairs: mean gain {out['mean_gain']:+.3f}, 95% [{out['interval'][0]:+.3f}, {out['interval'][1]:+.3f}], p {p:.3f}: "
          f"{'the chain helps' if out['passes'] else 'no proof that the chain helps'}")
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="cpu")
    a.add_argument("--scopes", default="three,own,tokens")
    a.add_argument("--merge", help="folders of runs of some scopes each, judged together instead of a run")
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    background()
    if a.merge:
        trials, nets = [], {}
        for folder in a.merge.split(","):
            with open(os.path.join(folder, "trials.json"), encoding="utf-8") as f, np.load(os.path.join(folder, "nets.npz")) as z:
                trials += json.load(f)
                nets |= {k: z[k] for k in z.files}
        os.makedirs(a.out, exist_ok=True)
        got = report(trials, nets)
        atomic_write(os.path.join(a.out, "trials.json"), lambda f: f.write(json.dumps(trials, indent=1).encode()))
        atomic_write(os.path.join(a.out, "nets.npz"), lambda f: np.savez_compressed(f, **nets))
    else:
        got = run(a.root, a.out, a.scopes.split(","), a.device)
    atomic_write(os.path.join(a.out, "result.json"), lambda f: f.write(json.dumps(got).encode()))


if __name__ == "__main__":
    main()
