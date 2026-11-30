"""python -m tgbot.ml dataset|train|runs|show

  dataset --root E:\\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 [--start .. --end ..] [-s max_bars=20]
  train   (same data options) --model xgboost,lightgbm [--experiment NAME] [-s learning_rate=0.05 -s max_depth=3 ..]
  runs    --root E:\\tgdata [--experiment NAME]
  show    --root E:\\tgdata RUN_ID

`-s name=value` sets any setting of tgbot/ml/config.py (`-s help` lists them). `train` needs the ML packages:
run it from the project venv (see README). Runs land in <root>/ml/runs/; the web UI (python -m tgbot.ui) shows them.
"""
import argparse
import sys
import time

from ..backtest.data import KINDS, LoadStats, load_bars
from ..backtest.market import market_for
from ..replay.__main__ import parse_ts
from . import config, dataset, registry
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
                print(f"{p.name:<22}{p.default:<8g}[{p.group}] {p.doc}")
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
    t0 = time.perf_counter()
    stats = LoadStats()
    bars = load_bars(args.root, args.exchange, args.symbol, parse_ts(args.start), parse_ts(args.end), args.bars,
                     threshold=args.threshold, bars_per_day=None if args.threshold else args.bars_per_day, stats=stats)
    print(f"{len(bars):,} {args.bars} bars of {bars.symbol} (threshold {bars.threshold:,.6g}) from {stats.trades:,} "
          f"aggTrades in {stats.hours} h; {stats.gaps} gap(s); {time.perf_counter() - t0:.1f} s")
    return bars, {"exchange": args.exchange, "trades": stats.trades, "hours": stats.hours, "gaps": stats.gaps}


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
    print(f"\nrun {r['id']}  {r['model']}  experiment {r['experiment']!r} ({r['trials']} run(s) = DSR trials)")
    print(f"{r['data']['symbol']} {r['data']['kind']} bars, {time.strftime('%Y-%m-%d %H:%M', time.gmtime(r['data']['start'] / 1000))}"
          f" .. {time.strftime('%Y-%m-%d %H:%M', time.gmtime(r['data']['end'] / 1000))} UTC; {d['samples']:,} samples "
          f"(dev {d['dev']:,}, holdout {d['holdout']:,}); labels pt {c['pt']:g} sl {c['sl']:g} max_bars {c['max_bars']}; "
          f"final model {r['final']['trees']} trees; {r.get('seconds', '-')} s")
    print(f"{'':<10}{'':<10}{'log loss':>10}{'AUC':>8}{'Brier':>8}{'accuracy':>10}")
    for seg, label in (("oof", "CV (OOF)"), ("holdout", "holdout")):
        for k, name in (("model", r["model"]), ("logistic", "logistic"), ("majority", "majority")):
            s = r[seg][k]
            print(f"{label if k == 'model' else '':<10}{name:<10}{num(s['logloss']):>10}{num(s['auc'], 3):>8}"
                  f"{num(s['brier']):>8}{pct(s['accuracy']):>10}")
    print(f"strategy (band {c['band']:g}, fee {c['fee_bps']:g} bps, slippage {c['slippage_bps']:g} bps):")
    for seg in registry.SEGMENTS:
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
    p = argparse.ArgumentParser(prog="tgbot.ml", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dataset", parents=[data], help="samples and label balance")
    t = sub.add_parser("train", parents=[data], help="train, evaluate and register runs")
    t.add_argument("--model", default="xgboost", help="xgboost, lightgbm or both: xgboost,lightgbm")
    t.add_argument("--experiment", help="runs of one experiment count as DSR trials (default SYMBOL-bars)")
    r = sub.add_parser("runs", help="list registered runs")
    r.add_argument("--root", required=True)
    r.add_argument("--experiment")
    s = sub.add_parser("show", help="one run in detail")
    s.add_argument("--root", required=True)
    s.add_argument("run_id")
    args = p.parse_args()
    sys.stdout.reconfigure(errors="replace")

    if args.cmd == "runs":
        runs = registry.list_runs(args.root, args.experiment)
        print(f"{'run':<26}{'model':<10}{'experiment':<20}{'samples':>9}{'CV AUC':>8}{'logit':>7}{'CV loss':>9}"
              f"{'major.':>8}{'hold AUC':>9}{'Sharpe':>8}{'DSR':>7}{'trials':>7}")
        for x in runs:
            st = x["strategy"]["dev"]
            print(f"{x['id']:<26}{x['model']:<10}{x['experiment'][:19]:<20}{x['dataset']['samples']:>9,}"
                  f"{num(x['oof']['model']['auc'], 3):>8}{num(x['oof']['logistic']['auc'], 3):>7}"
                  f"{num(x['oof']['model']['logloss']):>9}{num(x['oof']['majority']['logloss']):>8}"
                  f"{num(x['holdout']['model']['auc'], 3):>9}{num(st['metrics']['sharpe'], 2):>8}{pct(st['dsr'], 0):>7}"
                  f"{x['trials']:>7}")
        return
    if args.cmd == "show":
        try:
            return print_run(registry.load(args.root, args.run_id), details=True)
        except ValueError as e:
            raise SystemExit(str(e)) from None

    cfg = settings(args.set, args)
    if args.cmd == "train":
        from . import models, train
        try:
            models.require()
        except ValueError as e:
            raise SystemExit(str(e)) from None
    bars, info = load(args)
    try:
        ds = dataset.build(bars, **cfg)
        sp = dataset.split(ds.t0, ds.t1, cfg["folds"], cfg["embargo"])
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if args.cmd == "dataset":
        print_dataset(dataset.summary(ds, sp, bars))
        print("features:\n" + "\n".join(f"  {n:<12}{doc}" for n, doc in FEATURES))
        return
    market = market_for(args.root, args.exchange, bars)
    for model in [m.strip() for m in args.model.split(",") if m.strip()]:
        run_cfg = config.resolve({**cfg, "model": model})
        out = train.run(bars, run_cfg, args.root, info, market,
                        progress=lambda msg, frac: print(f"  {frac * 100:3.0f}% {msg}", flush=True))
        print_run(out, details=True)


if __name__ == "__main__":
    main()
