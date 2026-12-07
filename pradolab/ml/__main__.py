"""python -m pradolab.ml dataset|train|tune|runs|show|register|mlflow-ui|dashboard|meta|etf|fracdiff

  dataset   --root E:\\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 [--start .. --end ..] [-s max_bars=20]
  train     (same data options) --model xgboost,lightgbm [--experiment NAME] [-s learning_rate=0.05 -s max_depth=3 ..]
  tune      (same data options) --model xgboost [--study NAME] [--trials 30] [--timeout MINUTES]
  runs      --root E:\\tgdata [--experiment NAME]
  show      --root E:\\tgdata RUN_ID
  register  --root E:\\tgdata RUN_ID [--name NAME] [--alias champion]
  mlflow-ui --root E:\\tgdata [--port 5000]      MLflow's own UI on http://127.0.0.1:5000
  dashboard --root E:\\tgdata [--port 8080]      optuna-dashboard on http://127.0.0.1:8080
  meta      (same data options) --primary sma_cross:fast=10,slow=30 [--primary zscore:n=50,entry=2 ..] [--step 0.1]
  meta      --panel --root E:\\tgdata --start 2026-10-07 --end 2026-10-18 [--top 40 --every 5]
            --primary pairs:entry=2,n_pairs=5 --primary pca:k=1,window=400     (TG-8 rules on ETF-trick series)
  etf       --root E:\\tgdata --start 2026-10-07 --end 2026-10-18 [--top 40 --every 5 --pairs 5 --pca k=1,window=400]

`-s name=value` sets any setting of pradolab/ml/config.py (`-s help` lists them). Everything but `dataset` needs the
packages in requirements-ml.txt: run it from the project venv (see README). Runs are tracked in MLflow
(<root>/ml/mlflow.db), studies in Optuna (<root>/ml/optuna.db); `tune` with an existing study name resumes it, and
Ctrl+C stops it after saving the finished trials. The web UI (python -m pradolab.ui) shows the same runs.
`meta` trains a meta-labeling model on a primary's bets (pradolab/ml/meta.py) and compares the primary alone, filtered
and sized by it; `etf` turns the TG-8 pairs and PCA residual portfolios into ETF-trick series (pradolab/backtest/etf.py)
and saves them as CSV under <root>/ml/etf/.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

import numpy as np

from ..backtest.data import KINDS, LoadStats, load_bars
from ..backtest.market import market_for
from ..replay.__main__ import parse_ts
from . import config, dataset, tracking
from .features import FEATURES


def pct(v, d=1):
    return "-" if v is None else f"{v * 100:.{d}f}%"


def num(v, d=4):
    return "-" if v is None else f"{v:.{d}f}"


def settings(items, args) -> dict:
    req = {}
    for item in items:
        if item == "help":
            for p in config.PARAMS:
                print(f"{p.name:<22}{'auto' if p.default is None else f'{p.default:g}':<8}[{p.group}] {p.doc}")
            raise SystemExit(0)
        name, sep, value = item.partition("=")
        if not sep or name.strip() not in config.BY_NAME:
            raise SystemExit(f"bad -s {item!r}: expected name=value with a name from `-s help`")
        req[name.strip()] = value.strip()
    req.update(symbol=args.symbol, kind=args.bars, experiment=getattr(args, "experiment", None),
               weights=weightings(args)[0], sampling=samplings(args)[0])
    try:
        return config.resolve(req)
    except ValueError as e:
        raise SystemExit(str(e)) from None


def weightings(args) -> list:
    out = [w.strip() for w in args.weights.split(",") if w.strip()] or ["none"]
    bad = [w for w in out if w not in config.WEIGHTS]
    if bad or (args.cmd == "tune" and len(out) > 1):
        raise SystemExit(f"--weights takes {', '.join(config.WEIGHTS)} (tune: one of them), got {args.weights!r}")
    return out


def samplings(args) -> list:
    out = [w.strip() for w in args.sampling.split(",") if w.strip()] or ["every"]
    bad = [w for w in out if w not in config.SAMPLINGS]
    if bad or (args.cmd != "train" and len(out) > 1):
        raise SystemExit(f"--sampling takes {', '.join(config.SAMPLINGS)} (a list for train only), got {args.sampling!r}")
    return out


def load(args):
    """Bars sized without looking at the holdout (dataset.bar_size); info["holdout_from"] = where it starts."""
    t0 = time.perf_counter()
    start, end = parse_ts(args.start), parse_ts(args.end)
    try:
        threshold, cut = dataset.bar_size(args.root, args.exchange, args.symbol, start, end, args.bars,
                                          args.bars_per_day, args.threshold)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    stats = LoadStats()
    bars = load_bars(args.root, args.exchange, args.symbol, start, end, args.bars, threshold=threshold, stats=stats)
    print(f"{len(bars):,} {args.bars} bars of {bars.symbol} (threshold {bars.threshold:,.6g}{'' if args.threshold else ', sized on the time before the holdout'}) "
          f"from {stats.trades:,} aggTrades in {stats.hours} h; {stats.gaps} gap(s); {time.perf_counter() - t0:.1f} s")
    return bars, {"exchange": args.exchange, "trades": stats.trades, "hours": stats.hours, "gaps": stats.gaps,
                  "holdout_from": cut}


def print_dataset(s: dict):
    t = s["touch"]
    if s.get("events") is not None:
        print(f"{s['sampling']}: {s['events']:,} CUSUM events in {s['bars']:,} bars")
    print(f"{s['samples']:,} samples from {s['bars']:,} bars, {s['features']} features; label up {pct(s['up_share'])} "
          f"(barrier hit: upper {pct(t['upper'])}, lower {pct(t['lower'])}, vertical {pct(t['vertical'])}); "
          f"{s['mean_bars_to_touch']:.1f} bars to the touch on average; average uniqueness {num(s.get('uniqueness'), 3)} "
          f"(1 = no two labels share a bar)")
    if "dev" in s:
        print(f"development {s['dev']:,} / holdout {s['holdout']:,} (up {pct(s['holdout_up_share'])}),"
              f" {s['purged']} purged at the boundary; folds (train/test): "
              + ", ".join(f"{f['train']:,}/{f['test']:,}" for f in s["folds"]))


def print_run(r: dict, details: bool = False):
    c, d = r["config"], r["dataset"]
    print(f"\n{r['run_type']} run {r['id']} ({r['name']})  {r['model']}  experiment {r['experiment']!r}; "
          f"DSR counts {r['trials']} tries on these data, holdout looked at {r['holdout_looks']} time(s)"
          f"{'' if r['registered'] is None else '; registered as ' + r['registered']}")
    st = r["study"]
    if r["run_type"] == "study":
        print(f"study: {st['n_trials']:.0f} complete trials, {st['pruned']:.0f} pruned (both count as tries), best CV log loss "
              f"{num(st['best_value'], 5)}; PBO across the trials {pct(st['pbo'])}; best trial's out-of-fold DSR "
              f"{pct(r['strategy']['dev']['dsr'])} (as one try: {pct(r['dev_psr'])})")
    print(f"{r['data']['symbol']} {r['data']['kind']} bars, {time.strftime('%Y-%m-%d %H:%M', time.gmtime(r['data']['start'] / 1000))}"
          f" .. {time.strftime('%Y-%m-%d %H:%M', time.gmtime(r['data']['end'] / 1000))} UTC; {d['samples']:,} samples "
          f"(dev {d['dev']:,}, holdout {d['holdout']:,}); labels pt {c['pt']:g} sl {c['sl']:g} max_bars {c['max_bars']}, sampling {c.get('sampling', 'every')}; "
          f"weights {c.get('weights', 'none')} (decay {c.get('decay', 1):g}); "
          f"final model {r['final']['trees']} trees; {r.get('seconds', '-')} s")
    print(f"{'':<14}{'':<10}{'log loss':>10}{'AUC':>8}{'Brier':>8}{'accuracy':>10}")
    for seg, label in (("cv", "CV (fold mean)"), ("holdout", "holdout"), ("cv_u", "CV by uniq."),
                       ("holdout_u", "holdout uniq.")):
        for k, name in (("model", r["model"]), ("logistic", "logistic"), ("majority", "majority")):
            s = r.get(seg, {}).get(k)  # runs from before TG-26 have no _u scores
            if s:
                print(f"{label if k == 'model' else '':<14}{name:<10}{num(s['logloss']):>10}{num(s['auc'], 3):>8}"
                      f"{num(s['brier']):>8}{pct(s['accuracy']):>10}")
    print("(every run is scored unweighted and by uniqueness, whatever its training weights)")
    if r.get("cpcv"):
        cp = r["cpcv"]
        sh = sorted(x["sharpe"] for x in cp["paths"])
        print(f"CPCV {cp['n_groups']} groups, {cp['k']} tested: {cp['splits']} splits, {len(sh)} backtest paths; Sharpe "
              f"after costs per path {', '.join(f'{v:.1f}' for v in sh)}; log loss "
              f"{', '.join(num(x['logloss']) for x in cp['paths'])}")
    print(f"strategy (band {c['band']:g}, fee {c['fee_bps']:g} bps, slippage {c['slippage_bps']:g} bps):")
    for seg in tracking.SEGMENTS:
        s = r["strategy"][seg]
        m = s["metrics"]
        print(f"  {seg:<8} return {m['total_return'] * 100:+.2f}% (buy & hold {m['benchmark_return'] * 100:+.2f}%, before "
              f"costs {m['return_before_costs'] * 100:+.2f}%), Sharpe {num(m['sharpe'], 2)}, DSR {pct(s['dsr'])}, "
              f"{m['trades']:,} trades, funding {'in' if m['funding_data'] else 'left out (no data)'}")
    if details:
        imp = r["importance"]
        order = sorted(range(len(r["features"])), key=lambda i: -imp["shap"][i])
        print(f"{'feature':<12}{'SHAP':>9}{'gain':>8}{'perm.':>9}")
        for i in order:
            print(f"{r['features'][i]:<12}{imp['shap'][i]:>9.4f}{imp['gain'][i] * 100:>7.1f}%{imp['permutation'][i]:>9.5f}")
        print("folds:", "  ".join(f"#{f['fold']} AUC {num(f['scores']['model']['auc'], 3)} vs logistic "
                                  f"{num(f['scores']['logistic']['auc'], 3)} ({f['trees']} trees)" for f in r["folds"]))


def print_runs(rows):
    print(f"{'run':<34}{'type':<7}{'model':<10}{'experiment':<22}{'samples':>9}{'CV AUC':>8}{'CV loss':>9}{'major.':>8}"
          f"{'hold AUC':>9}{'Sharpe':>8}{'DSR':>7}{'trials':>7}{'PBO':>7}")
    for x in rows:
        print(f"{x['id']:<34}{x['run_type']:<7}{x['model'] or '-':<10}{x['experiment'][:21]:<22}"
              f"{x['samples'] or 0:>9,.0f}{num(x['cv_auc'], 3):>8}{num(x['cv_logloss']):>9}"
              f"{num(x['cv_logloss_majority']):>8}{num(x['holdout_auc'], 3):>9}{num(x['dev_sharpe'], 2):>8}"
              f"{pct(x['dev_dsr'], 0):>7}{x['dsr_trials'] or 0:>7.0f}{pct(x['pbo'], 0):>7}"
              + ("" if x["status"] == "FINISHED" else f"  {x['status'].lower()}"))


def require():
    from . import models
    try:
        models.require()
    except ValueError as e:
        raise SystemExit(str(e)) from None


def main():
    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--root", required=True, help="data root (recorded and/or imported trades)")
    data.add_argument("--exchange", default="binance_futures")
    data.add_argument("--symbol", default="BTCUSDT")
    data.add_argument("--start", help="UTC ISO time (default: oldest recorded hour)")
    data.add_argument("--end", help="UTC ISO time, exclusive (default: newest recorded hour)")
    data.add_argument("--bars", default="dollar", choices=sorted(KINDS))
    size = data.add_mutually_exclusive_group()
    size.add_argument("--bars-per-day", type=float, default=1000.0)
    size.add_argument("--threshold", type=float, help="explicit bar threshold (time bars: seconds)")
    data.add_argument("-s", "--set", action="append", default=[], metavar="NAME=VALUE", help="a setting; -s help")
    data.add_argument("--sampling", default="every",
                      help="which bars become samples (classifier) or bets (meta): every bar / the primary's entries, "
                      "or CUSUM events cusum_vol / cusum_fixed (-s cusum_k=2 / -s cusum_h=0.005); train takes a comma "
                      "list and compares the runs on the event bars they all predicted")
    data.add_argument("--weights", default="none", help="sample weights (AFML ch. 4): none, uniqueness, return or "
                      "seqboot; train and meta take a comma list and run each (time decay: -s decay=0.5)")
    root = argparse.ArgumentParser(add_help=False)
    root.add_argument("--root", required=True)
    p = argparse.ArgumentParser(prog="pradolab.ml", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dataset", parents=[data], help="samples and label balance")
    t = sub.add_parser("train", parents=[data], help="train, evaluate and track runs in MLflow")
    t.add_argument("--model", default="xgboost", help="xgboost, lightgbm or both: xgboost,lightgbm")
    t.add_argument("--experiment", help="MLflow experiment; its train runs count as DSR trials (default SYMBOL-bars)")
    u = sub.add_parser("tune", parents=[data], help="Optuna study (resumes an existing one of the same name)")
    u.add_argument("--model", default="xgboost", choices=config.MODELS)
    u.add_argument("--study", help="study and MLflow experiment name (default SYMBOL-bars-model)")
    u.add_argument("--trials", type=int, default=20, help="trials to add in this session")
    u.add_argument("--timeout", type=float, help="stop starting new trials after this many minutes")
    r = sub.add_parser("runs", parents=[root], help="list train and study runs")
    r.add_argument("--experiment")
    s = sub.add_parser("show", parents=[root], help="one run in detail")
    s.add_argument("run_id")
    g = sub.add_parser("register", parents=[root], help="add a run's model to the Model Registry with an alias")
    g.add_argument("run_id")
    g.add_argument("--name", help="registered model name (default pradolab-SYMBOL-bars-model)")
    g.add_argument("--alias", default="champion")
    m = sub.add_parser("mlflow-ui", parents=[root], help="MLflow's UI on 127.0.0.1")
    m.add_argument("--port", type=int, default=tracking.MLFLOW_PORT)
    b = sub.add_parser("dashboard", parents=[root], help="optuna-dashboard on 127.0.0.1")
    b.add_argument("--port", type=int, default=tracking.DASHBOARD_PORT)
    fd = sub.add_parser("fracdiff", parents=[data], help="smallest d making the log close stationary (FFD + ADF)")
    fd.add_argument("--step", type=float, default=0.05, help="grid step of d")
    panel = argparse.ArgumentParser(add_help=False)
    panel.add_argument("--top", type=int, default=40, help="panel universe: top N by dollar volume on the first day")
    panel.add_argument("--every", type=int, default=5, help="trade on every k-th panel bar (TG-8: 5)")
    panel.add_argument("--max-fill-delay", type=float, default=60.0, help="seconds (statarb --max-fill-delay)")
    panel.add_argument("--no-funding", action="store_true")
    e = sub.add_parser("meta", parents=[data, panel], help="meta-labeling on a primary's bets, tracked in MLflow")
    e.add_argument("--primary", action="append", required=True, metavar="NAME[:k=v,..]",
                   help="a rule strategy (sma_cross, zscore, ..), or pairs / pca with --panel; repeat for several")
    e.add_argument("--panel", action="store_true", help="the TG-8 cross-sectional panel instead of one symbol's bars")
    e.add_argument("--model", default="xgboost", choices=config.MODELS)
    e.add_argument("--step", type=float, default=0.0, help="round bet sizes to multiples of this (0 = no rounding)")
    e.add_argument("--label", default="take", choices=("take", "profit"),
                   help="meta label 1 = profit take hit first after costs (take) / in profit at the exit (profit, AFML 3.7)")
    e.add_argument("--experiment", help="MLflow experiment (default meta-SYMBOL-bars or meta-panel-statarb)")
    f = sub.add_parser("etf", parents=[data, panel], help="TG-8 pairs and PCA residuals as ETF-trick series (CSV)")
    f.add_argument("--pairs", type=int, default=5, help="pairs per fold")
    f.add_argument("--pca", default="k=1,window=400,entry=1.25,exit=0.5", help="PCA settings (re-hedged at entries)")
    f.add_argument("--out", help="folder (default ROOT/ml/etf/START-END)")
    args = p.parse_args()
    sys.stdout.reconfigure(errors="replace")

    if args.cmd == "mlflow-ui":
        require()
        tracking.ml_dir(args.root).mkdir(parents=True, exist_ok=True)
        print(f"MLflow UI on http://127.0.0.1:{args.port} (Ctrl+C to stop)", flush=True)
        return subprocess.call([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", tracking.tracking_uri(args.root),
                                "--artifacts-destination", str(tracking.artifact_root(args.root)),
                                "--host", "127.0.0.1", "--port", str(args.port)])
    if args.cmd == "dashboard":
        require()
        from optuna_dashboard import run_server
        tracking.ml_dir(args.root).mkdir(parents=True, exist_ok=True)
        print(f"optuna-dashboard on http://127.0.0.1:{args.port} (Ctrl+C to stop)", flush=True)
        return run_server(tracking.optuna_uri(args.root), host="127.0.0.1", port=args.port)
    if args.cmd in ("runs", "show", "register"):
        require()
        try:
            if args.cmd == "runs":
                return print_runs(tracking.list_runs(args.root, args.experiment))
            if args.cmd == "show":
                return print_run(tracking.load(args.root, args.run_id), details=True)
            out = tracking.register(args.root, args.run_id, args.name, args.alias)
            return print(f"registered {out['name']} version {out['version']} as @{out['alias']}: load it with "
                         f"mlflow.xgboost/lightgbm.load_model('{out['uri']}') or tracking.load_model(root, '{out['uri']}')")
        except ValueError as e:
            raise SystemExit(str(e)) from None

    if args.cmd in ("meta", "etf") and (args.panel if args.cmd == "meta" else True):
        return panel_command(args)
    cfg = settings(args.set, args)
    if args.cmd not in ("dataset", "fracdiff"):
        require()
    bars, info = load(args)
    if args.cmd == "fracdiff":
        return print_fracdiff(bars, info, args.step)
    cfg = {**cfg, "holdout_from": info["holdout_from"]}
    try:
        ds, sp = dataset.prepare(bars, cfg)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if args.cmd == "dataset":
        print_dataset(dataset.summary(ds, sp, bars))
        print("features:\n" + "\n".join(f"  {n:<12}{doc}" for n, doc in FEATURES))
        return
    market = market_for(args.root, args.exchange, bars)
    show = lambda msg, frac, info=None: print(f"  {frac * 100:3.0f}% {msg}", flush=True)  # noqa: E731
    if args.cmd == "tune":
        from . import tune
        try:
            out = tune.run_study(bars, config.resolve({**cfg, "model": args.model}), args.root, args.study, args.trials,
                                 args.timeout * 60 if args.timeout else None, info, market, show)
        except KeyboardInterrupt:
            raise SystemExit("stopped: finished trials are saved; run the same command to resume the study") from None
        except ValueError as e:
            raise SystemExit(str(e)) from None
        return print_run(out, details=True)
    if args.cmd == "meta":
        from . import meta
        cfg = {**config.resolve({**cfg, "model": args.model}), "step": args.step, "label_rule": args.label}
        try:
            prims = [meta.make_primary(*meta.parse_primary(sp), cfg, bars=bars, market=market) for sp in args.primary]
            data = {"source": "bars", "exchange": args.exchange, "symbol": bars.symbol, "kind": bars.kind,
                    "threshold": bars.threshold, "start": int(bars.t_open[0]), "end": int(bars.t_close[-1])}
            return print_meta(meta.run(prims, cfg, args.root, data, show, args.experiment, weightings(args)))
        except ValueError as e:
            raise SystemExit(str(e)) from None
    from . import train
    ids = []
    for model in [m.strip() for m in args.model.split(",") if m.strip()]:
        for w in weightings(args):
            for smp in samplings(args):
                r = train.run(bars, config.resolve({**cfg, "model": model, "weights": w, "sampling": smp}), args.root,
                              info, market, show)
                print_run(r, details=True)
                ids.append(r["id"])
    if len(ids) > 1:
        print(f"\nPBO across these {len(ids)} runs' out-of-fold returns: {pct(train.log_pbo(args.root, ids))} "
              f"(logged on each run); their DSR counts every run on these data, see `runs`.")
    ev = [m for m in samplings(args) if m != "every"]
    if len(ids) > 1 and ev:
        from .events import sample
        common = train.log_common(args.root, ids, sample(bars.close, {**cfg, "sampling": ev[0]}))
        print(f"common yardstick: log loss on the {ev[0]} event bars every run predicted (logged as common_*):")
        for rid, x in common.items():
            print(f"  {rid}  out of fold {num(x['dev']['model'])} (base rate {num(x['dev']['majority'])}, n {x['dev']['n']:,})"
                  f"  holdout {num(x['holdout']['model'])} (base rate {num(x['holdout']['majority'])}, n {x['holdout']['n']:,})")


def panel_command(args):
    """`meta --panel` and `etf`: the TG-8 panel (statarb.py setup), its pairs and PCA residuals as ETF series."""
    from . import meta
    start, end = parse_ts(args.start), parse_ts(args.end)
    if start is None or end is None:
        raise SystemExit("the panel needs --start and --end (its universe and clock come from the first day)")
    t0 = time.perf_counter()
    pd = meta.load_panel(args.root, args.exchange, start, end, args.top, args.bars_per_day or 1000.0, args.every,
                         args.max_fill_delay, funding=not args.no_funding)
    print(f"panel: {pd.info['rows']:,} rows x {pd.info['symbols']} symbols, {len(pd.folds)} folds, {pd.info['gaps']} gap "
          f"row(s), funding {'in' if pd.info['funding'] else 'left out (no data)'}; {time.perf_counter() - t0:.0f} s")
    cut = meta.holdout_from(pd)
    cfg = settings(args.set, args)
    cfg = {**cfg, "holdout_from": cut}
    try:
        if args.cmd == "meta":
            require()
            cfg = {**config.resolve({**cfg, "model": args.model}), "holdout_from": cut, "step": args.step,
                   "label_rule": args.label}
            prims = [meta.make_primary(*meta.parse_primary(sp), cfg, panel=pd) for sp in args.primary]
            show = lambda msg, frac, info=None: print(f"  {frac * 100:3.0f}% {msg}", flush=True)  # noqa: E731
            return print_meta(meta.run(prims, cfg, args.root, {"source": "panel", **pd.info}, show, args.experiment,
                                       weightings(args)))
        pairs = meta.make_primary("pairs", {"n_pairs": args.pairs}, cfg, panel=pd)
        pca = meta.make_primary(*meta.parse_primary("pca:" + args.pca), cfg, panel=pd)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    out = args.out or os.path.join(args.root, "ml", "etf", f"{_day(start)}-{_day(end)}")
    os.makedirs(out, exist_ok=True)
    for pr, what in ((pairs, f"pairs: each fold's first {args.pairs}, $1/(1+b) long against $b/(1+b) short, held through "
                              "the fold"), (pca, f"PCA residuals ({pr_label(pca)}): $1 of the symbol minus its factor "
                                                 "hedge, re-hedged when a bet opens")):
        print(f"\n{what}")
        print(f"{'series':<34}{'from':>18}{'rows':>7}{'final':>9}{'return':>9}{'max dd':>9}{'bets':>6}")
        for m, name in enumerate(pr.instruments):
            v = pr.value[:, m]
            live = np.flatnonzero(np.isfinite(v))
            if not len(live):
                continue
            seg = v[live]
            dd = float(np.min(seg / np.maximum.accumulate(seg) - 1))
            print(f"{name:<34}{time.strftime('%Y-%m-%d %H:%M', time.gmtime(pr.t[live[0]] / 1000)):>18}{len(live):>7}"
                  f"{seg[-1]:>9.4f}{(seg[-1] / seg[0] - 1) * 100:>+8.2f}%{dd * 100:>+8.2f}%{int((pr.inst == m).sum()):>6}")
        path = os.path.join(out, f"{pr.kind}.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["t_close_ms", *pr.instruments])
            for i in range(len(pr.t)):
                w.writerow([int(pr.t[i]), *("" if not np.isfinite(x) else f"{x:.8g}" for x in pr.value[i])])
        print(f"saved {path}")


def print_fracdiff(bars, info, step):
    """FFD of the log close for d on a grid, on the bars before the holdout only (d is then a fair choice)."""
    from .fracdiff import THRESHOLD, min_d
    dev = bars.t_close < info["holdout_from"]
    out = min_d(np.log(bars.close[dev]), step=step)
    print(f"\nFFD of log(close) on the {int(dev.sum()):,} bars before the holdout (weights down to {THRESHOLD:g}); "
          f"ADF with a constant, one lag, 5% value:")
    print(f"{'d':>6}{'ADF':>10}{'5% value':>10}{'corr with log price':>21}{'window':>8}")
    for r in out["table"]:
        print(f"{r['d']:>6.2f}{r['adf']:>10.2f}{r['critical']:>10.2f}{r['corr']:>21.3f}{r['window']:>8}")
    print("smallest stationary d: " + ("none up to 1" if out["d"] is None else
          f"{out['d']:.2f} (train with -s ffd_d={out['d']:.2f})"))


def pr_label(pr) -> str:
    return " ".join(f"{k}={v:g}" for k, v in pr.params.items())


def _day(ms) -> str:
    return time.strftime("%Y%m%d", time.gmtime(ms / 1000))


def print_meta(r: dict):
    """A meta run in plain rows: per primary its bets and the three ways to trade them, then the overfitting summary."""
    c = r["config"]
    print(f"\nmeta run {r['id']} ({r['name']}): label rule {c.get('label_rule', 'take')}, pt {c['pt']:g} sl {c['sl']:g} max {c['max_bars']} rows, "
          f"{c['folds']} folds, fee {c['fee_bps']:g} + slippage {c['slippage_bps']:g} bps, model {c['model']}")
    for p in r["primaries"]:
        print(f"\n{p['name']}: {p['bets']:,} bets, {p['labelled']:,} with labels and features (dev {p['dev']:,}, holdout "
              f"{p['holdout_bets']:,}); {pct(p['winners'])} won (label 1); barrier hit: profit take "
              f"{pct(p['touch']['upper'])}, stop {pct(p['touch']['lower'])}, time {pct(p['touch']['vertical'])}")
        print(f"  meta model ({p['trees']} trees): CV AUC {num(p['cv']['model']['auc'], 3)} (logistic "
              f"{num(p['cv']['logistic']['auc'], 3)}), holdout AUC {num(p['holdout']['model']['auc'], 3)}; by uniqueness "
              f"CV log loss {num(p.get('cv_u', {}).get('model', {}).get('logloss'))} vs majority "
              f"{num(p.get('cv_u', {}).get('majority', {}).get('logloss'))}")
        print(f"  {'':<9}{'':<9}{'bets':>6}{'precision':>11}{'recall':>8}{'F1':>7}{'return':>10}{'before costs':>14}"
              f"{'Sharpe':>8}{'DSR':>6}")
        rows = {(t["primary"], t["variant"]): t for t in r["trials"]}
        for seg in ("dev", "holdout"):
            for v in ("primary", "filter", "sized"):
                m, t = p["segments"][seg][v], rows[(p["name"], v)]
                print(f"  {seg if v == 'primary' else '':<9}{v:<9}{m['bets']:>6}{pct(m['precision']):>11}"
                      f"{pct(m['recall']):>8}{num(m['f1'], 2):>7}{m['total_return'] * 100:>+9.2f}%"
                      f"{m['return_before_costs'] * 100:>+13.2f}%{num(m['sharpe'], 1):>8}{pct(t[f'{seg}_dsr'], 0):>6}")
    for sk in r["skipped"]:
        print(f"\nskipped {sk['name']}: {sk['reason']}")
    print(f"\n{r['n_trials']} trials in this run; the DSR counts all {r['dsr_trials']} tried on these data (any primary, "
          f"setting, label or cost), the holdout's {r['holdout_looks']} looks at it (classifier runs included). "
          f"PBO across this run's trials: dev {pct(r['pbo_dev'])}, holdout {pct(r['pbo_holdout'])} (before costs "
          f"{pct(r['pbo_dev_gross'])} / {pct(r['pbo_holdout_gross'])}). {r['seconds']} s.")


if __name__ == "__main__":
    main()
