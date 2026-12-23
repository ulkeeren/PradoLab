"""Local web UI over the recorded data: bar charts, backtests and gradient-boosting runs (the ML tab).

Stdlib HTTP server bound to 127.0.0.1 (not reachable from other machines). `Api` holds the logic and is what the
tests call; the handler only moves JSON. Bars built only from Parquet segments are cached (segments never change);
anything that touched a WAL hour is rebuilt on every request, so the newest hour stays fresh. ML training runs as a
background job (pradolab/ml/jobs.py) that the page polls; the ML packages are imported only by that job, so the server
starts without them and the ML tab explains how to set up the venv.
"""
import json
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np

from .. import venues
from ..backtest.data import DAY_MS, KINDS, LoadStats, exchanges, load_bars, load_bars_all, recorded_range, recorded_symbols
from ..backtest import hrp
from ..backtest.engine import EXECUTIONS, MARGINS, backtest
from ..backtest.market import load_markets, market_for
from ..backtest.scan import scan
from ..backtest.strategies import SIDES, STRATEGIES
from ..ml import config as ml_config, dataset as ml_dataset, models as ml_models, tracking as ml_tracking
from ..ml import tune as ml_tune
from ..ml import micro as ml_micro
from ..ml.features import FEATURES
from ..ml.jobs import Jobs
from ..paper.core import COSTS
from ..paper.core import Paper as PaperAccount
from ..paper.server import _rows
from ..risk.loop import read_status, write_kill
from ..xs.books import BOOKS, NEWS
from .correlation import correlation_view

log = logging.getLogger("pradolab.ui")

STATIC = Path(__file__).with_name("static")
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/ml.js": ("ml.js", "text/javascript; charset=utf-8"),
    "/meta.js": ("meta.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/panel.html": ("panel.html", "text/html; charset=utf-8"),
    "/panel.js": ("panel.js", "text/javascript; charset=utf-8"),
    "/hrp.html": ("hrp.html", "text/html; charset=utf-8"),
    "/hrp.js": ("hrp.js", "text/javascript; charset=utf-8"),
    "/loop.html": ("loop.html", "text/html; charset=utf-8"),
    "/paper.html": ("paper.html", "text/html; charset=utf-8"),
    "/activity.html": ("activity.html", "text/html; charset=utf-8"),
    "/activity.js": ("activity.js", "text/javascript; charset=utf-8"),
}


def jsonable(v):
    """numpy -> lists, NaN/inf -> None (JSON has neither)."""
    if isinstance(v, np.ndarray):
        if v.dtype.kind == "f":
            return [x if math.isfinite(x) else None for x in v.tolist()]
        return v.tolist()
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _num(req: dict, key: str, default=None):
    v = req.get(key, default)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number, got {v!r}") from None


class Api:
    def __init__(self, root, cache_size: int = 16):
        self.root = root
        self._cache: OrderedDict = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()
        self.jobs = Jobs()
        self.loop_dir = os.path.join(root, "paper", "loop")  # the paper loop's status and kill file (TG-38)

    def meta(self) -> dict:
        ex = {}
        for e in exchanges(self.root):
            start, end = recorded_range(self.root, e)
            ex[e] = {"start": start, "end": end, "symbols": recorded_symbols(self.root, e)}
        return {
            "root": str(self.root),
            "exchanges": ex,
            "kinds": ["time", "tick", "volume", "dollar", "tick_run", "volume_run", "dollar_run", "tick_imbalance",
                      "volume_imbalance", "dollar_imbalance"],
            "sides": list(SIDES),
            "executions": list(EXECUTIONS),
            "margins": list(MARGINS),
            "venues": {k: {"label": v.label, "taker_bps": v.taker_bps} for k, v in venues.VENUES.items()},
            "strategies": [
                {"name": s.name, "label": s.label, "family": s.family, "doc": s.doc,
                 "params": [{"name": p.name, "default": p.default, "int": p.is_int, "min": p.min, "max": p.max}
                            for p in s.params]}
                for s in STRATEGIES.values()
            ],
        }

    def _spec(self, req: dict) -> tuple:
        """(exchange, start, end, kind, size mode, size) of a request, validated."""
        exchange = req.get("exchange") or "binance_futures"
        kind = req.get("kind") or "dollar"
        if kind not in KINDS:
            raise ValueError(f"unknown bar kind {kind!r}")
        start, end = _num(req, "start"), _num(req, "end")
        start, end = (None if start is None else int(start)), (None if end is None else int(end))
        mode = req.get("size_mode") or "bars_per_day"
        size = _num(req, "size")
        if size is None or size <= 0:
            raise ValueError("bar size must be a positive number")
        if mode not in ("bars_per_day", "threshold"):
            raise ValueError(f"unknown size mode {mode!r}")
        return exchange, start, end, kind, mode, size

    def _cached(self, key, build):
        """build() -> (value, info, cacheable); results read only from segments are kept in a small LRU."""
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit[0], {**hit[1], "cached": True}
        value, info, cacheable = build()
        if cacheable:
            with self._lock:
                self._cache[key] = (value, info)
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return value, info

    def bars(self, req: dict):
        """(Bars, info) for the request's data fields, from the cache when possible."""
        exchange, start, end, kind, mode, size = self._spec(req)
        symbol = (req.get("symbol") or "").strip().upper()
        if not symbol:
            raise ValueError("symbol is required")

        def build():
            t0 = time.perf_counter()
            stats = LoadStats()
            bars = load_bars(self.root, exchange, symbol, start, end, kind,
                             threshold=size if mode == "threshold" else None,
                             bars_per_day=size if mode == "bars_per_day" else None, stats=stats)
            info = {"exchange": exchange, "symbol": symbol, "kind": kind, "threshold": bars.threshold,
                    "bars": len(bars), "trades": stats.trades, "hours": stats.hours, "gaps": stats.gaps,
                    "missing_hours": len(stats.missing_hours), "wal_hours": stats.wal_hours,
                    "seconds": round(time.perf_counter() - t0, 3), "cached": False}
            log.info("%s %s %s bars: %d from %d trades in %.2f s", exchange, symbol, kind, len(bars), stats.trades,
                     info["seconds"])
            return bars, info, stats.from_segments_only and "_hist" not in exchange  # a backfill rewrites history

        return self._cached((exchange, symbol, start, end, kind, mode, size), build)

    def bars_all(self, req: dict):
        """({SYMBOL: Bars}, info) for every recorded symbol, or the request's comma separated `symbols`."""
        exchange, start, end, kind, mode, size = self._spec(req)
        symbols = sorted({s.strip().upper() for s in (req.get("symbols") or "").split(",") if s.strip()}) or None

        def build():
            t0 = time.perf_counter()
            stats = LoadStats()
            bars = load_bars_all(self.root, exchange, symbols, start, end, kind,
                                 threshold=size if mode == "threshold" else None,
                                 bars_per_day=size if mode == "bars_per_day" else None, stats=stats)
            info = {"exchange": exchange, "kind": kind, "symbols": len(bars), "trades": stats.trades,
                    "hours": stats.hours, "gaps": stats.gaps, "missing_hours": len(stats.missing_hours),
                    "seconds": round(time.perf_counter() - t0, 3), "cached": False,
                    "per_symbol": {s: {"trades": st.trades, "gaps": st.gaps} for s, st in stats.symbols.items()}}
            log.info("%s all symbols, %s bars: %d symbols from %d trades in %.2f s", exchange, kind, len(bars),
                     stats.trades, info["seconds"])
            return bars, info, stats.from_segments_only and "_hist" not in exchange  # a backfill rewrites history

        return self._cached((exchange, tuple(symbols or ()), start, end, kind, mode, size, "all"), build)

    def _venue(self, req: dict) -> str | None:
        venue = req.get("venue") or None
        if venue and venue not in venues.VENUES:
            raise ValueError(f"unknown venue {venue!r}")
        return venue

    def _engine_opts(self, req: dict) -> dict:
        return dict(fee_bps=_num(req, "fee_bps", 5.0), slippage_bps=_num(req, "slippage_bps", 1.0),
                    execution=req.get("execution") or "next_open", capital=_num(req, "capital", 10_000.0),
                    leverage=_num(req, "leverage", 1.0), size=_num(req, "size_pct", 100.0) / 100,
                    margin=req.get("margin") or "cross")

    def scan(self, req: dict) -> dict:
        """The request's strategy on every symbol: one row of metrics per symbol plus a summary."""
        name = req.get("strategy")
        if name not in STRATEGIES:
            raise ValueError(f"unknown strategy {name!r}")
        bars, info = self.bars_all(req)
        t0 = time.perf_counter()
        nonempty = [b for b in bars.values() if len(b)]
        markets = load_markets(self.root, info["exchange"], list(bars),
                               min((int(b.t_open[0]) for b in nonempty), default=0),
                               max((int(b.t_close[-1]) for b in nonempty), default=0),
                               req.get("funding", True) is not False, self._venue(req))
        info = {**info, "not_listed": len(bars) - len(markets)}
        bars = {s: b for s, b in bars.items() if s in markets}
        out = scan(bars, STRATEGIES[name], req.get("params") or {}, req.get("side") or "long_short",
                   int(_num(req, "min_bars", 50)), markets=markets, **self._engine_opts(req))
        per_symbol = info.pop("per_symbol")
        for r in out["rows"]:
            r["agg_trades"] = per_symbol[r["symbol"]]["trades"]
            r["gaps"] = per_symbol[r["symbol"]]["gaps"]
        info["backtest_seconds"] = round(time.perf_counter() - t0, 3)
        return jsonable({"info": info, **out})

    def run(self, req: dict) -> dict:
        """Bars, plus the strategy's signal and backtest when `strategy` is set."""
        bars, info = self.bars(req)
        out = {
            "info": info,
            "bars": {"t": bars.t_open, "tc": bars.t_close, "o": bars.open, "h": bars.high, "l": bars.low,
                     "c": bars.close, "v": bars.volume, "n": bars.n_trades},
            "signal": None,
            "result": None,
        }
        name = req.get("strategy")
        if name:
            if name not in STRATEGIES:
                raise ValueError(f"unknown strategy {name!r}")
            if len(bars) < 2:
                raise ValueError("not enough bars for a backtest: widen the range or make the bars smaller")
            strat = STRATEGIES[name]
            params = strat.resolve(req.get("params") or {})
            sig = strat.run(bars, params, req.get("side") or "long_short")
            market = market_for(self.root, info["exchange"], bars, req.get("funding", True) is not False, self._venue(req))
            res = backtest(bars, sig.position, market=market, **self._engine_opts(req))
            out["signal"] = {"overlays": sig.overlays, "panel": sig.panel, "levels": list(sig.levels),
                             "params": params}
            out["result"] = {"equity": res.equity, "benchmark": res.benchmark, "position": res.position,
                             "trades": res.trade_rows(), "metrics": res.metrics}
        return jsonable(out)

    # --- ML tab -----------------------------------------------------------------------------------------------------

    def ml_meta(self) -> dict:
        gone = ml_models.missing()
        root = ml_tracking.ml_dir(self.root)
        return jsonable({
            "missing": gone, "setup": ml_models.SETUP, "versions": None if gone else ml_tracking.versions(),
            "models": list(ml_config.MODELS), "params": ml_config.meta(), "features": list(FEATURES), "feature_docs": [*FEATURES, *ml_micro.DOCS.items()],
            "weights": [{"name": k, "doc": ml_config.WEIGHT_DOCS[k]} for k in ml_config.WEIGHTS],
            "samplings": [{"name": k, "doc": ml_config.SAMPLING_DOCS[k]} for k in ml_config.SAMPLINGS],
            "holdout": ml_config.HOLDOUT, "valid": ml_config.VALID, "jobs": self.jobs.active(),
            "space": ml_tune.space_meta(), "startup_trials": ml_tune.STARTUP_TRIALS, "warmup_folds": ml_tune.WARMUP_FOLDS,
            "links": {"mlflow": f"http://127.0.0.1:{ml_tracking.MLFLOW_PORT}",
                      "dashboard": f"http://127.0.0.1:{ml_tracking.DASHBOARD_PORT}"},
            "commands": {"mlflow": rf".venv\Scripts\python -m pradolab.ml mlflow-ui --root {self.root}",
                         "dashboard": rf".venv\Scripts\python -m pradolab.ml dashboard --root {self.root}"},
            "stores": {"mlflow": str(root / "mlflow.db"), "optuna": str(root / "optuna.db")}})

    def _ml_bars(self, req: dict, cfg: dict):
        """(bars, info, cfg with holdout_from): a bars-per-day size comes from the time before the holdout only
        (dataset.bar_size), and the bars are then built and cached by that explicit threshold."""
        exchange, start, end, kind, mode, size = self._spec(req)
        symbol = (req.get("symbol") or "").strip().upper()
        if not symbol:
            raise ValueError("symbol is required")
        threshold, cut = ml_dataset.bar_size(self.root, exchange, symbol, start, end, kind,
                                             size if mode == "bars_per_day" else None,
                                             size if mode == "threshold" else None)
        bars, info = self.bars({**req, "size_mode": "threshold", "size": threshold})
        return bars, info, {**cfg, "holdout_from": cut}

    def ml_dataset(self, req: dict) -> dict:
        """Sample count, label balance and split sizes for the request's data and label settings."""
        bars, info, cfg = self._ml_bars(req, ml_config.resolve(req))
        ds, sp = ml_dataset.prepare(bars, cfg)
        return jsonable({"info": info, "dataset": ml_dataset.summary(ds, sp, bars), "experiment": cfg["experiment"],
                         "holdout_from": cfg["holdout_from"]})

    def _ml_job(self, req: dict, task, **info) -> dict:
        """Validate the request now (400 on bad input), then run task(cfg, bars, data, market, progress, stop) as a
        background job that first builds the bars."""
        cfg = ml_config.resolve(req)
        self._spec(req)
        if not (req.get("symbol") or "").strip():
            raise ValueError("symbol is required")
        ml_models.require()

        def work(progress, stop):
            progress("building bars", 0.01)
            bars, binfo, bcfg = self._ml_bars(req, cfg)
            market = market_for(self.root, binfo["exchange"], bars)
            data = {k: binfo[k] for k in ("exchange", "trades", "hours", "gaps")}
            return task(bcfg, bars, data, market, progress, stop)

        return {"job": self.jobs.submit(work, model=cfg["model"], experiment=cfg["experiment"], **info)}

    def ml_train(self, req: dict) -> dict:
        """Start a training job; returns {"job": id} at once (poll /api/ml/job)."""
        from ..ml import train

        def task(cfg, bars, data, market, progress, stop):
            return train.run(bars, cfg, self.root, data, market, progress)["id"]
        return self._ml_job(req, task, kind="train")

    def ml_tune(self, req: dict) -> dict:
        """Start (or resume) an Optuna study as a job: `study` name, `n_trials`, `timeout` in minutes (0 = none)."""
        n_trials = int(_num(req, "n_trials", 20))
        timeout = _num(req, "timeout", 0) * 60 or None
        study = (req.get("study") or "").strip() or None
        if not 1 <= n_trials <= 1000 or (timeout or 0) < 0:
            raise ValueError("n_trials must be in [1, 1000] and the timeout >= 0")
        if study and not ml_tune.NAME.match(study):
            raise ValueError(f"bad study name {study!r}: letters, digits, . _ - only")

        def task(cfg, bars, data, market, progress, stop):
            return ml_tune.run_study(bars, cfg, self.root, study, n_trials, timeout, data, market, progress, stop)["id"]
        return self._ml_job(req, task, kind="tune", study=study or "")

    def ml_stop(self, req: dict) -> dict:
        """Stop a study after its running trial (a training job has no point to stop at)."""
        jid = str(req.get("job"))
        if self.jobs.get(jid).get("kind") != "tune":
            raise ValueError("only a study can be stopped (after its running trial); a training run finishes")
        return jsonable(self.jobs.stop(jid))

    def ml_job(self, jid) -> dict:
        return jsonable(self.jobs.get(jid))

    def ml_runs(self) -> dict:
        if ml_models.missing():  # runs live in MLflow
            return {"runs": []}
        return jsonable({"runs": ml_tracking.list_runs(self.root)})

    def ml_run(self, run_id) -> dict:
        if not isinstance(run_id, str) or not ml_tracking.RUN_ID.match(run_id):
            raise ValueError(f"bad run id {run_id!r}")
        ml_models.require()
        return jsonable(ml_tracking.load(self.root, run_id))

    def ml_register(self, req: dict) -> dict:
        """Register a run's model in the MLflow Model Registry and point an alias (default champion) at it."""
        ml_models.require()
        return ml_tracking.register(self.root, str(req.get("run_id")), req.get("name"), req.get("alias") or "champion")

    # --- ML tab, meta-labeling mode (pradolab/ml/meta.py) -----------------------------------------------------------

    def ml_metalabel(self, req: dict) -> dict:
        """Start a meta-labeling job for one primary: a rule strategy on the request's symbol bars (family "rule",
        `strategy`, `params`), or the TG-8 pairs / PCA rules on the top-N panel via ETF series (family "pairs" / "pca",
        `params`, `top`, `every`). Returns {"job": id}; the result is the MLflow run id of meta.load."""
        from ..ml import meta
        cfg = {**ml_config.resolve(req), "step": _num(req, "step", 0.0), "label_rule": req.get("label_rule") or "take"}
        if not 0 <= cfg["step"] < 1 or cfg["label_rule"] not in meta.LABEL_RULES:
            raise ValueError(f"step must be in [0, 1) and label_rule one of {meta.LABEL_RULES}")
        family = req.get("family") or "rule"
        params = req.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError("params must be an object")
        params = {str(k): _num(params, k) for k in params}
        exchange, start, end, *_ = self._spec(req)
        if family == "rule":
            name = req.get("strategy") or ""
            if name not in STRATEGIES:
                raise ValueError(f"unknown strategy {name!r}")
            STRATEGIES[name].resolve(params)  # 400 now on bad parameters
            if not (req.get("symbol") or "").strip():
                raise ValueError("symbol is required")
        elif family in meta.PANEL:
            name = family
            top, every = int(_num(req, "top", 40)), int(_num(req, "every", 5))
            if start is None or end is None or not 0 < end - start <= 31 * DAY_MS:
                raise ValueError("the panel needs a start and an end, at most 31 days apart")
            if not (5 <= top <= 60 and 1 <= every <= 50):
                raise ValueError("top must be in [5, 60] and every in [1, 50]")
            if set(params) - set(meta.PANEL[family]):
                raise ValueError(f"{family} takes {sorted(meta.PANEL[family])}")
        else:
            raise ValueError(f"unknown family {family!r}: rule, pairs or pca")
        ml_models.require()

        def work(progress, stop):
            if family == "rule":
                progress("building bars", 0.01)
                bars, binfo, bcfg = self._ml_bars(req, cfg)
                market = market_for(self.root, binfo["exchange"], bars)
                prims = [meta.make_primary(name, params, bcfg, bars=bars, market=market)]
                data = {"source": "bars", "exchange": exchange, "symbol": bars.symbol, "kind": bars.kind,
                        "threshold": bars.threshold, "start": int(bars.t_open[0]), "end": int(bars.t_close[-1])}
            else:
                progress("building the panel (cached per day under ROOT/ml/panel)", 0.01)
                pd = meta.load_panel(self.root, exchange, start, end, top, _num(req, "panel_bars_per_day", 1000.0), every)
                bcfg = {**cfg, "holdout_from": meta.holdout_from(pd)}
                progress("primary: pairs and hedges from each fold's formation days", 0.03)
                prims = [meta.make_primary(name, params, bcfg, panel=pd)]
                data = {"source": "panel", **pd.info}
            return meta.run(prims, bcfg, self.root, data, progress)["id"]

        return {"job": self.jobs.submit(work, kind="meta", model=cfg["model"], experiment=name)}

    def ml_metalabel_runs(self) -> dict:
        from ..ml import meta
        return {"runs": [] if ml_models.missing() else jsonable(meta.list_runs(self.root))}

    def ml_metalabel_run(self, run_id) -> dict:
        from ..ml import meta
        if not isinstance(run_id, str) or not ml_tracking.RUN_ID.match(run_id):
            raise ValueError(f"bad run id {run_id!r}")
        ml_models.require()
        return jsonable(meta.load(self.root, run_id))

    def correlation(self, req: dict) -> dict:
        """Correlation heatmap of the top-N symbols on a common dollar clock (pradolab/ui/correlation.py)."""
        return correlation_view(self, req)

    def hrp_runs(self) -> dict:
        """Saved HRP comparisons (python -m pradolab.backtest.hrp), newest first."""
        return {"runs": hrp.list_runs(self.root)}

    def hrp_run(self, run_id) -> dict:
        return jsonable(hrp.load_run(self.root, run_id))

    def activity(self, exchange) -> dict:
        """The saved activity report (python -m pradolab.activity, TG-44) of one exchange."""
        if exchange not in ("binance_futures", "binance_futures_hist"):
            raise ValueError(f"unknown exchange {exchange!r}")
        path = os.path.join(self.root, "ml", "activity", f"report-{exchange}.json")
        if not os.path.exists(path):
            raise ValueError(f"no report yet: python -m pradolab.activity --root {self.root} --exchange {exchange}")
        with open(path) as f:
            return json.load(f)

    def loop_status(self) -> dict:
        return read_status(self.loop_dir) or {"state": "not started"}

    def paper(self) -> dict:
        """Every paper account under the root with what its trading cost, from the files the accounts write."""
        base, accounts, latest = os.path.join(self.root, "paper"), [], []
        places = [("server", v.label, os.path.join(base, "" if k == "binance_futures" else k)) for k, v in venues.VENUES.items()]
        places += [("book", name, os.path.join(base, "books", name)) for name in [*BOOKS, *NEWS]]
        for kind, name, folder in places:
            path = os.path.join(folder, "state.json")
            try:
                with open(path, encoding="utf-8") as f:
                    state = json.load(f)
                updated = os.path.getmtime(path)
            except FileNotFoundError:
                continue
            a = PaperAccount(state.get("account", state)).account()
            try:
                with open(os.path.join(folder, "fills.jsonl"), encoding="utf-8", errors="replace") as f:
                    fills = _rows(f)  # shortcut: the whole log every time; keep running totals when it gets slow
            except FileNotFoundError:
                fills = []
            total = lambda k: sum(r[k] for r in fills if k in r)  # noqa: E731
            costs = {"fee": total("commission"), **{k: total(k) if any(k in r for r in fills) else None for k in COSTS},
                     "funding": a["funding"], "liquidation": a["liquidationFees"]}
            pnl = a["realizedPnl"] + a["totalUnrealizedProfit"] - a["fees"] - a["funding"] - a["liquidationFees"]
            accounts.append({"kind": kind, "name": name, "updated": updated * 1000, "equity": a["totalMarginBalance"],
                             "pnl": pnl, "before_costs": pnl + sum(v or 0.0 for v in costs.values()), "costs": costs, "fills": len(fills),
                             "volume": total("quoteQty"), "no_spread": sum("touchPrice" in r and "spread" not in r for r in fills)})
            latest += [{**r, "account": name} for r in fills[-40:]]
        return {"accounts": accounts, "fills": sorted(latest, key=lambda r: -r["time"])[:40]}

    def loop_kill(self, req: dict) -> dict:
        write_kill(self.loop_dir, "UI button")
        return {"ok": True}


class Handler(BaseHTTPRequestHandler):
    api: Api = None  # set by make_server

    def log_message(self, fmt, *args):
        log.debug("%s " + fmt, self.address_string(), *args)

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj, allow_nan=False).encode(), "application/json")

    def _refused(self) -> bool:
        """403 unless the request is addressed to this server by name (no DNS rebinding), comes from its own page when
        a browser says where from (Origin), and, for a POST, is JSON (a plain form post from any page is not)."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        why = ("unknown Host" if self.headers.get("Host") not in hosts
               else "foreign Origin" if origin is not None and origin not in {f"http://{h}" for h in hosts}
               else "POST must be application/json" if self.command == "POST"
               and (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json"
               else None)
        if why:
            self._json(403, {"error": f"forbidden: {why}"})
        return why is not None

    def do_GET(self):
        if self._refused():
            return
        path, _, query = self.path.partition("?")
        q = {k: v[-1] for k, v in parse_qs(query).items()}
        routes = {"/api/meta": lambda: jsonable(self.api.meta()), "/api/ml/meta": self.api.ml_meta,
                  "/api/ml/runs": self.api.ml_runs, "/api/ml/job": lambda: self.api.ml_job(q.get("id")),
                  "/api/ml/run": lambda: self.api.ml_run(q.get("id")),
                  "/api/ml/metalabel/runs": self.api.ml_metalabel_runs,
                  "/api/ml/metalabel/run": lambda: self.api.ml_metalabel_run(q.get("id")),
                  "/api/hrp/runs": self.api.hrp_runs, "/api/hrp/run": lambda: self.api.hrp_run(q.get("id")),
                  "/api/activity": lambda: self.api.activity(q.get("exchange", "binance_futures")),
                  "/api/loop": self.api.loop_status, "/api/paper": self.api.paper}
        if path in routes:
            return self._answer(routes[path])
        if path in FILES:
            name, ctype = FILES[path]
            return self._send(200, (STATIC / name).read_bytes(), ctype)
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self._refused():
            return
        routes = {"/api/run": self.api.run, "/api/scan": self.api.scan, "/api/ml/dataset": self.api.ml_dataset,
                  "/api/ml/train": self.api.ml_train, "/api/ml/tune": self.api.ml_tune, "/api/ml/stop": self.api.ml_stop,
                  "/api/ml/register": self.api.ml_register, "/api/correlation": self.api.correlation,
                  "/api/ml/metalabel": self.api.ml_metalabel, "/api/loop/kill": self.api.loop_kill}
        if self.path not in routes:
            return self._json(404, {"error": "not found"})
        self._answer(lambda: routes[self.path](
            json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")))

    def _answer(self, fn):
        try:
            self._json(200, fn())
        except ValueError as e:
            self._json(400, {"error": str(e)})
        except Exception as e:  # keep serving; the traceback goes to the console
            log.exception("request failed")
            self._json(500, {"error": f"{type(e).__name__}: {e}"})


def make_server(root, host: str = "127.0.0.1", port: int = 8050) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"api": Api(root)})
    return ThreadingHTTPServer((host, port), handler)
