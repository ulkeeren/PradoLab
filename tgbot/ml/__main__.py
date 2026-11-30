"""python -m tgbot.ml dataset|train|tune|runs|show|register|mlflow-ui|dashboard

  dataset   --root E:\\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 [--start .. --end ..] [-s max_bars=20]
  train     (same data options) --model xgboost,lightgbm [--experiment NAME] [-s learning_rate=0.05 -s max_depth=3 ..]
  tune      (same data options) --model xgboost [--study NAME] [--trials 30] [--timeout MINUTES]
  runs      --root E:\\tgdata [--experiment NAME]
  show      --root E:\\tgdata RUN_ID
  register  --root E:\\tgdata RUN_ID [--name NAME] [--alias champion]
  mlflow-ui --root E:\\tgdata [--port 5000]      MLflow's own UI on http://127.0.0.1:5000
  dashboard --root E:\\tgdata [--port 8080]      optuna-dashboard on http://127.0.0.1:8080

`-s name=value` sets any setting of tgbot/ml/config.py (`-s help` lists them). Everything but `dataset` needs the
packages in requirements-ml.txt: run it from the project venv (see README). Runs are tracked in MLflow
(<root>/ml/mlflow.db), studies in Optuna (<root>/ml/optuna.db); `tune` with an existing study name resumes it, and
Ctrl+C stops it after saving the finished trials. The web UI (python -m tgbot.ui) shows the same runs.
"""
import argparse
import subprocess
import sys
import time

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
    req.update(symbol=args.symbol, kind=args.bars, experiment=getattr(args, "experiment", None))
    try:
        return config.resolve(req)
    except ValueError as e:
        raise SystemExit(str(e)) from None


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
    print(f"{s['samples']:,} samples from {s['bars']:,} bars, {s['features']} features; label up {pct(s['up_share'])} "
          f"(barrier hit: upper {pct(t['upper'])}, lower {pct(t['lower'])}, vertical {pct(t['vertical'])}); "
          f"{s['mean_bars_to_touch']:.1f} bars to the touch on average")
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
          f"(dev {d['dev']:,}, holdout {d['holdout']:,}); labels pt {c['pt']:g} sl {c['sl']:g} max_bars {c['max_bars']}; "
          f"final model {r['final']['trees']} trees; {r.get('seconds', '-')} s")
    print(f"{'':<14}{'':<10}{'log loss':>10}{'AUC':>8}{'Brier':>8}{'accuracy':>10}")
    for seg, label in (("cv", "CV (fold mean)"), ("holdout", "holdout")):
        for k, name in (("model", r["model"]), ("logistic", "logistic"), ("majority", "majority")):
            s = r[seg][k]
            print(f"{label if k == 'model' else '':<14}{name:<10}{num(s['logloss']):>10}{num(s['auc'], 3):>8}"
                  f"{num(s['brier']):>8}{pct(s['accuracy']):>10}")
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
    root = argparse.ArgumentParser(add_help=False)
    root.add_argument("--root", required=True)
    p = argparse.ArgumentParser(prog="tgbot.ml", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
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
    g.add_argument("--name", help="registered model name (default tgbot-SYMBOL-bars-model)")
    g.add_argument("--alias", default="champion")
    m = sub.add_parser("mlflow-ui", parents=[root], help="MLflow's UI on 127.0.0.1")
    m.add_argument("--port", type=int, default=tracking.MLFLOW_PORT)
    b = sub.add_parser("dashboard", parents=[root], help="optuna-dashboard on 127.0.0.1")
    b.add_argument("--port", type=int, default=tracking.DASHBOARD_PORT)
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

    cfg = settings(args.set, args)
    if args.cmd != "dataset":
        require()
    bars, info = load(args)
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
    from . import train
    for model in [m.strip() for m in args.model.split(",") if m.strip()]:
        print_run(train.run(bars, config.resolve({**cfg, "model": model}), args.root, info, market, show), details=True)


if __name__ == "__main__":
    main()
