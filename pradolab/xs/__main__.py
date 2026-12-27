"""python -m pradolab.xs panel --root E:\\tgdata [--start 2020-01-01] [--end 2026-12-15] [--top 50]
python -m pradolab.xs strategies --root E:\\tgdata [--since 2021-01-01] [--fee-bps 5] [--slippage-bps 2]
python -m pradolab.xs classics --root E:\\tgdata [--only trend,sessions,news,fomc,positioning,release] [--out DIR]
python -m pradolab.xs learned --root E:\\tgdata [--only rank,meta] [--out DIR]
python -m pradolab.xs metrics --root E:\\tgdata
python -m pradolab.xs combos --root E:\\tgdata [--only daily,meta,hourly] [--out DIR] [--device cuda]
python -m pradolab.xs joint RUN_DIR [RUN_DIR ...] --out DIR
python -m pradolab.xs phases RUN_DIR --root E:\\tgdata --out DIR
python -m pradolab.xs alloc --root E:\\tgdata [--since 2021-01-01]
python -m pradolab.xs books run|status --root E:\\tgdata [--once] [--log-file E:\\tgdata\\logs\\paper-books.log]

`panel` builds (or loads from ROOT/xs/) the daily sector panel and prints its coverage: universe size per year, names
per sector, and the universe symbols the sector map does not list yet. `strategies` runs every trend and
mean-reversion trial (strategies.GRID) from `--since`, with the benchmarks and the overfitting checks, and saves
the report under ROOT/xs/runs/. `classics` does it for the textbook strategies of well-known authors (classics/) and
the 1-minute clock and news strategies (intraday.GRIDS: sessions, news), the Fed cycle (fomc), the open interest rules
(positioning.py) and the rules on what a release said (release.py; needs `python -m pradolab.macro.expect` once) on top
of those trials, so the overfitting checks count them all; `--only` runs some modules alone. `learned` adds the gradient
boosting strategies (learned/) to all of those; it needs the environment of requirements-ml.txt and, for its context
trials, the files of outside.py. All of it in one process takes hours and most of 16 GB: run the modules apart with
`--only` and let `joint` count their saved trials together. `phases` splits a saved run by market regime and tests accounts
that switch by it (phase_report.py). `alloc` does the same for the long-only allocation rules (alloc.GRID) and adds each
rule's mean weight and risk share per sector. `books` trades three of the strategies and the releases on paper accounts,
live (pradolab/xs/books.py). Coins the map does not list are left out of the analysis universe (no sector).
Runs at Windows' idle CPU and lowest disk priority: the recorder shares both.
"""
import argparse
import json
import logging
import math
import os
import sys
from collections import Counter

if sys.argv[1:2] == ["books"]:  # day and night with little to compute: numpy reserves 28 MB for each thread
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from ..control import background
from . import intraday, lab, ohlcv, positioning, release
from . import sectors as sec
from .classics import calendar
from .panel import DailyPanel, build


def day_ms(s: str) -> int:
    return int(np.datetime64(s, "ms").astype(np.int64))


def panel_path(root, args) -> str:
    v = sec.load()["version"]
    return os.path.join(root, "xs", f"panel-{args.start}-{args.end}-top{args.top}-map{v}.npz")


def _progress(i: int, n: int, s: str):
    if i % 10 == 0 or i == n:
        print(f"\r{i}/{n} {s:<20}", end="" if i < n else "\n", flush=True)


def get_panel(args) -> DailyPanel:
    path = panel_path(args.root, args)
    if os.path.exists(path) and not getattr(args, "rebuild", False):
        return DailyPanel.load(path)
    p = build(args.root, day_ms(args.start), day_ms(args.end), top=args.top,
              progress=_progress)
    print()
    p.save(path)
    print(f"saved {path}")
    return p


def add_panel_args(p):
    p.add_argument("--root", required=True)
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-12-15", help="exclusive UTC day")
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--rebuild", action="store_true")


def coverage(p: DailyPanel):
    years = np.array([str(np.datetime64(int(d), "ms").astype("datetime64[Y]")) for d in p.day])
    n = p.universe.sum(axis=1)
    print(f"{len(p.day):,} days x {len(p.symbols)} symbols (map v{p.meta['map_version']}, top {p.meta['top']})")
    for y in np.unique(years):
        k = years == y
        print(f"  {y}: universe {n[k].min()}-{n[k].max()} names, mean {n[k].mean():.0f}")
    print(f"  data holes (most symbols' marks missing, no trading): "
          f"{', '.join(str(np.datetime64(int(d), 'ms').astype('datetime64[D]')) for d in p.day[p.hole]) or 'none'}")
    ever = p.universe.any(axis=0)
    print("names per sector (ever in the universe):",
          ", ".join(f"{s} {c}" for s, c in Counter(np.array(p.sector)[ever]).most_common()))
    other = [s for s, g, e in zip(p.symbols, p.sector, ever) if e and g == sec.OTHER]
    if other:
        print(f"not in the sector map ({len(other)}): {' '.join(other)}")


def analysis_panel(args) -> tuple[DailyPanel, int]:
    p = get_panel(args)
    p.universe &= np.array([s != sec.OTHER for s in p.sector])
    return p, int(np.searchsorted(p.day, day_ms(args.since)))


def add_run_args(p):
    add_panel_args(p)
    p.add_argument("--since", default="2021-01-01", help="first traded day (earlier rows only feed the signals)")
    p.add_argument("--fee-bps", type=float, default=5.0)
    p.add_argument("--slippage-bps", type=float, default=2.0)
    p.add_argument("--out", help="result folder (default ROOT/xs/runs/<command>-SINCE-END)")


COLS = [("sharpe", "Sharpe", "f"), ("sharpe_before_costs", "pre-cost", "f"), ("cagr", "CAGR", "%"),
        ("vol", "vol", "%"), ("max_drawdown", "maxDD", "%"), ("turnover_per_year", "turn/yr", "x"),
        ("fees_per_year", "fees/yr", "%"), ("funding_per_year", "fund/yr", "%"), ("dsr", "DSR", "%"),
        ("sharpe_se", "Sharpe SE", "f"), ("p_adj", "p (all)", "%")]


def _cell(v, kind) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    return {"f": f"{v:.2f}", "%": f"{v * 100:.1f}%", "x": f"{v:.0f}x"}[kind]


def label(m: dict) -> str:
    return m["family"] + " " + ",".join(f"{k}={v}" for k, v in m["params"].items())


def print_report(rep: dict, bench: dict, rows: int = 300):
    shown = rep["trials"]
    if len(shown) > rows:
        shown = sorted(shown, key=lambda m: -np.nan_to_num(m["sharpe"]))[:30]
        print(f"\nthe best {len(shown)} of {len(rep['trials']):,} trials; report.json has all")
    print(f"\n{'trial':<44}" + "".join(f"{h:>10}" for _, h, _ in COLS))
    for m in shown + [{"family": k, "params": {}, **v} for k, v in bench.items()]:
        print(f"{label(m):<44}" + "".join(f"{_cell(m.get(c), k):>10}" for c, _, k in COLS))
    if any("gross_bps" in m for m in rep["trials"]):
        print(f"\n{'per trade (one coin, in and out)':<44}{'trades/yr':>10}{'win rate':>10}{'gross bp':>10}{'fund. bp':>10}"
              f"{'break-even bp per side':>24}")
    for m in shown:
        if "gross_bps" in m:
            print(f"{label(m):<44}{m['trades_per_year']:>10.0f}{_cell(m['win_rate'], '%'):>10}{m['gross_bps']:>10.1f}"
                  f"{m['funding_bps']:>10.1f}{m['breakeven_bps']:>24.1f}")
    for m in shown:
        if m["ruined"] is not None:
            print(f"lost everything on {np.datetime64(m['ruined'], 'ms').astype('datetime64[D]')}: {label(m)}")
    print(f"\nPBO {_cell(rep['pbo'], '%')} (before costs {_cell(rep['pbo_before_costs'], '%')}); "
          f"best DSR {_cell(max(m['dsr'] for m in rep['trials']), '%')}")
    real, kept = rep["reality"], [label(m) for m in rep["trials"] if m["p_adj"] <= 0.05]
    print(f"Chance that the best of {len(rep['trials'])} trials without any edge does as well as the best one here: "
          f"SPA {_cell(real['spa_p'], '%')} (bounds {_cell(real['spa_lower_p'], '%')} to "
          f"{_cell(real['spa_upper_p'], '%')}), Reality Check {_cell(real['reality_check_p'], '%')} "
          f"({real['n_boot']:,} redrawn histories, runs of {real['block']:.1f} days)")
    print(f"Trials that beat zero at 5% after counting all of them: {'; '.join(kept) or 'none'}")
    print("CPCV, picking the best parameters on the training rows (annualised Sharpe of the test paths):")
    for name, cv in rep["cpcv"].items():
        print(f"  {name:<14} median {cv['median_sharpe']:.2f}, paths above 0: {cv['share_positive'] * 100:.0f}%")


def save(rep: dict, bench: dict, bench_net: dict, out: str, args):
    os.makedirs(out, exist_ok=True)
    clean = lambda v: None if isinstance(v, float) and not math.isfinite(v) else v  # noqa: E731
    deep = lambda x: {k: deep(v) for k, v in x.items()} if isinstance(x, dict) else (  # noqa: E731
        [deep(v) for v in x] if isinstance(x, list) else clean(x))
    doc = {"args": {k: v for k, v in vars(args).items()}, "map_version": sec.load()["version"],
           "trials": deep(rep["trials"]), "benchmarks": deep(bench), "pbo": clean(rep["pbo"]),
           "pbo_before_costs": clean(rep["pbo_before_costs"]), "cpcv": deep(rep["cpcv"]),
           "reality": deep(rep["reality"])}
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    np.savez_compressed(os.path.join(out, "returns.npz"), day=rep["day"], net=rep["net"],
                        before_costs=rep["before_costs"], trials=np.array([label(m) for m in rep["trials"]]),
                        **{f"bench_{k}": v for k, v in bench_net.items()})
    print(f"\nsaved {out}")


def setup(args, name: str, candles: bool = False):
    """(panel, first traded row, costs, the context with everything the strategies of `name` read)."""
    p, start = analysis_panel(args)
    cost = {"fee_bps": args.fee_bps, "slippage_bps": args.slippage_bps}
    ctx = lab.context(p)
    if candles:
        ctx["ohlcv"] = ohlcv.load(args.root, p, progress=_progress)
        ctx["intraday"] = intraday.load(args.root, p)
        ctx["fomc"] = calendar.fomc_days(args.root)
        ctx["metrics"] = positioning.load(args.root, p)
        ctx["root"] = args.root  # release.py reads its trades only when one of its trials runs
        if name == "learned":
            from . import outside
            from .learned import sessions
            ctx["outside"], ctx["sessions"] = outside.load(args.root), sessions.load(args.root, p)
    return p, start, cost, ctx


def run(args, specs, bench_weights, name: str, candles: bool = False):
    p, start, cost, ctx = setup(args, name, candles)
    rep = lab.run_trials(p, specs, start=start, ctx=ctx, **cost)
    bench, bench_net = {}, {}
    for k, w in bench_weights(p, ctx).items():
        res = lab.evaluate(p, w, start=start, R=ctx["R"], **cost)
        bench[k] = {**res["metrics"], "yearly": lab.yearly(res["day"], res["net"])}
        bench_net[k] = res["net"]
    print_report(rep, bench)
    out = args.out or os.path.join(args.root, "xs", "runs", f"{name}-{args.since}-{args.end}")
    save(rep, bench, bench_net, out, args)
    return out, rep, ctx


def combos(args):
    """Train what is still missing of the mixtures of learned/combos, then judge all of them together."""
    from .learned import combos as grid
    p, start, cost, ctx = setup(args, "learned", candles=True)
    ctx.update(start=start, cost=cost)
    out = args.out or os.path.join(args.root, "xs", "runs", f"combos-{args.since}-{args.end}")
    paths = [x for m in args.only.split(",") for x in grid.train(p, ctx, m, out, args.workers, args.device)]
    trials, net, before = grid.gather(paths)
    rep = lab.checks(trials, net, before, p.day[start:len(p.day) - 1])
    print_report(rep, {})
    save(rep, {}, {}, out, args)
    with open(os.path.join(out, "combos.json"), "w", encoding="utf-8") as f:
        json.dump(grid.report(trials, net, rep["day"]), f, indent=1)


def joint(folders: list[str], out: str):
    """The overfitting checks over the trials of several saved runs together; a trial that is in two counts once,
    unless its returns differ: then the rule was changed in between, and both versions were tried."""
    trials, columns, day = {}, {}, None
    for folder in folders:
        with open(os.path.join(folder, "report.json"), encoding="utf-8") as f:
            doc = json.load(f)
        z = np.load(os.path.join(folder, "returns.npz"))
        same = {k: doc["args"][k] for k in ("since", "end", "top", "fee_bps", "slippage_bps")}
        if day is None:
            day, first = z["day"], same
        if not np.array_equal(day, z["day"]) or same != first:
            raise SystemExit(f"{folder} covers other days or costs: {same}, not {first}")
        for m, net, before in zip(doc["trials"], z["net"].T, z["before_costs"].T):
            if label(m) in trials and not np.allclose(columns[label(m)][0], net, atol=1e-7):
                m = {**m, "params": {**m["params"], "run": os.path.basename(os.path.normpath(folder))}}
            if label(m) not in trials:
                trials[label(m)], columns[label(m)] = m, (net, before)
    net, before = (np.column_stack(c) for c in zip(*columns.values()))
    rep = lab.checks(list(trials.values()), net, before, day)
    print_report(rep, {})
    save(rep, {}, {}, out, argparse.Namespace(runs=folders, **first))


def by_phase(args):
    """What the trials of a saved run made in each market regime, and the accounts that switch between them by regime."""
    from . import phase_report
    with open(os.path.join(args.run, "report.json"), encoding="utf-8") as f:
        doc = json.load(f)
    for k in ("since", "end", "top", "fee_bps", "slippage_bps"):
        setattr(args, k, doc["args"][k])
    p, start = analysis_panel(args)
    z = np.load(os.path.join(args.run, "returns.npz"))
    if not np.array_equal(z["day"], p.day[start:len(p.day) - 1]):
        raise SystemExit(f"{args.run} covers other days than the panel")
    ctx = lab.context(p)
    ctx["ohlcv"] = ohlcv.load(args.root, p, progress=_progress)
    doc, trials, net, before, arrays = phase_report.report(p, ctx, start, doc["trials"], z["net"], z["before_costs"], label)
    rep = lab.checks(trials, net, before, z["day"])
    print_report(rep, {})
    save(rep, {}, {}, args.out, args)
    with open(os.path.join(args.out, "phases.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    np.savez_compressed(os.path.join(args.out, "splits.npz"), trials=z["trials"], **arrays)


def alloc_sectors(out: str, rep: dict, ctx: dict):
    """Print and save every allocation rule's mean weight and risk share per sector."""
    from .alloc import sector_summary
    rows = {f"{m['family']} {m['params']['lookback']}d": sector_summary(ctx[("alloc", m["family"], m["params"]["lookback"])])
            for m in rep["trials"]}
    sectors = sorted({s for v in rows.values() for s in v["risk"]})
    print(f"\nrisk share per sector (mean over the monthly rebalances), effective number of sectors by risk")
    print(f"{'rule':<24}" + "".join(f"{s[:8]:>9}" for s in sectors) + f"{'eff.':>7}")
    for k, v in rows.items():
        print(f"{k:<24}" + "".join(f"{v['risk'].get(s, 0) * 100:>8.0f}%" for s in sectors) + f"{v['effective_sectors']:>7.1f}")
    with open(os.path.join(out, "sectors.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


def main():
    ap = argparse.ArgumentParser(prog="pradolab.xs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_panel_args(sub.add_parser("panel", help="build the daily panel and show its coverage"))
    add_run_args(sub.add_parser("strategies", help="trend and mean-reversion trials with the overfitting checks"))
    add_run_args(sub.add_parser("alloc", help="long-only allocation rules (sector tree, HRP, NCO, ...) compared"))
    for name, what, where in (("classics", "textbook strategies of well-known authors",
                               "classics, or sessions, news, fomc, positioning, release"),
                              ("learned", "gradient boosting strategies", "learned")):
        c = sub.add_parser(name, help=f"{what}, with every trial counted")
        add_run_args(c)
        c.add_argument("--only", help=f"modules of pradolab/xs/{where}, comma-separated; only these are counted then")
    add_panel_args(sub.add_parser("metrics", help="fetch the open interest and long/short ratios learned/pooled.py reads"))
    m = sub.add_parser("combos", help="gradient boosting on every mixture of inputs; a stopped run goes on")
    add_run_args(m)
    m.add_argument("--only", default="daily,meta,hourly", help="modules of pradolab/xs/learned/combos, comma-separated")
    m.add_argument("--workers", type=int, default=3, help="models trained at the same time")
    m.add_argument("--device", help="cuda trains on the graphics card")
    j = sub.add_parser("joint", help="count the trials of several saved runs together in the overfitting checks")
    j.add_argument("runs", nargs="+", help="folders written by the commands above")
    j.add_argument("--out", required=True)
    r = sub.add_parser("phases", help="what a saved run's trials made in bullish, neutral and bearish markets")
    r.add_argument("run", help="folder written by a command above, best the one of `joint`")
    r.add_argument("--root", required=True)
    r.add_argument("--start", default="2020-01-01", help="first day of the panel")
    r.add_argument("--rebuild", action="store_true", help="build the panel anew")
    r.add_argument("--out", required=True)
    b = sub.add_parser("books", help="paper accounts that trade the trend and mean-reversion strategies every day")
    b.add_argument("action", choices=("run", "status"))
    b.add_argument("--root", required=True)
    b.add_argument("--once", action="store_true", help="run: one tick, then exit")
    b.add_argument("--log-file", help="run: log here, rotated (needed under pythonw)")
    args = ap.parse_args()
    if sys.stdout is not None:  # None under pythonw.exe
        sys.stdout.reconfigure(errors="replace")
    background()
    if args.cmd == "panel":
        coverage(get_panel(args))
    elif args.cmd == "metrics":
        from ..record import metrics
        from .learned import pooled
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        coins = pooled.symbols(args.root, get_panel(args))
        print(f"{len(coins)} coins; a stopped run goes on where it was")
        # 12 KB a file: 16 small-window connections stay far below the speed limit, the round trips set the pace
        metrics.run(args.root, coins, workers=16)
    elif args.cmd == "combos":
        combos(args)
    elif args.cmd == "joint":
        joint(args.runs, args.out)
    elif args.cmd == "phases":
        by_phase(args)
    elif args.cmd == "strategies":
        from .strategies import GRID, benchmarks
        run(args, GRID, benchmarks, "strategies")
    elif args.cmd in ("classics", "learned"):
        from . import classics, learned
        from .strategies import GRID, benchmarks
        clock = {**intraday.GRIDS, "fomc": calendar.FOMC, "positioning": positioning.GRID, "release": release.GRID}
        textbook = lambda names: [t for n in names for t in clock.get(n) or classics.grid([n])]  # noqa: E731
        if args.only:
            specs = (textbook if args.cmd == "classics" else learned.grid)(args.only.split(","))
        else:
            specs = GRID + textbook([*classics.modules(), *clock]) + (learned.grid() if args.cmd == "learned" else [])
        run(args, specs, benchmarks, args.cmd, candles=True)
    elif args.cmd == "alloc":
        from .alloc import GRID
        from .strategies import benchmarks
        alloc_sectors(*run(args, GRID, lambda p, ctx: {"btc_long": benchmarks(p, ctx)["btc_long"]}, "alloc"))
    elif args.cmd == "books":
        from . import books
        sys.exit(books.status(args.root) if args.action == "status" else books.run(args.root, args.once, args.log_file))


if __name__ == "__main__":
    main()
