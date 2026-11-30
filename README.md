# TGBot

Binance USDT-perpetual `aggTrade` feed -> tick / volume / dollar bars (López de Prado, AFML ch. 2) -> TimescaleDB.

```
websocket shards (asyncio, 1 conn per ~200 symbols)
        │  parse once, route by crc32(symbol) % N
        ▼
worker threads (N, each owns a fixed set of symbols, builds bars)
        │  closed bars
        ▼
sink thread (batched) -> log | TimescaleDB
```

- `tgbot/bars.py` – pure bar builders (reference implementation, unit tested)
- `tgbot/feed.py` – websocket shards, reconnect with backoff, feed-lag stats
- `tgbot/workers.py` – per-symbol state, agg-trade-id gap detection (drops partial bars after lost trades)
- `tgbot/symbols.py` – universe + thresholds from 24h stats (`volume / bars_per_day`)
- `tgbot/sink.py` – log / TimescaleDB sink
- `tgbot/record/` – append-only WAL for raw trades (row-oriented, zstd frames) and hourly Parquet segments
- `tgbot/replay/` – replays recorded trades into the same worker queues as the live feed (deterministic order)
- `stress/` – shm capacity, CPU scaling and live ramp tests; `research/` – exchange survey and storage probe; `docs/` – decisions

## Run

```bash
pip install -r requirements.txt
python -m pytest
python -m tgbot --top 50                 # log bars for the 50 most liquid symbols
python -m tgbot --quiet-bars             # whole universe, only the 10s monitor line
```

With the DB (`DB_PASSWORD` required; `DB_HOST/PORT/USER/NAME` optional):

```bash
docker compose up -d timescaledb
python -m tgbot --db
```

Thresholds are computed once at startup; restart to refresh them.

## Bars

`--bars` picks the kinds: `tick,volume,dollar` (default), the run bars `tick_run,volume_run,dollar_run`
(López de Prado, AFML 2.3.2.2: close when the longer buy/sell run exceeds its EWMA expectation; the first bar is a warm-up)
and the imbalance bars `tick_imbalance,volume_imbalance,dollar_imbalance` (AFML 2.3.2.1: close when the signed
buy-minus-sell flow exceeds its EWMA expectation; same warm-up). Run and imbalance bars adapt their expected length
E[T], clamped to 0.1-10x the initial one; on real data it often drifts to a bound (AFML warns about this).

## Charts and backtests

```bash
python -m tgbot.ui --root E:\tgdata --open          # http://127.0.0.1:8050: bar charts, strategies, backtests
python -m tgbot.backtest --list                    # strategies and their parameters
python -m tgbot.backtest --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --strategy sma_cross -p fast=10 -p slow=40
python -m tgbot.backtest --root E:\tgdata --symbol BTCUSDT --strategy rsi -p n=7,14 -p lower=20,30   # grid, sorted by Sharpe
python -m tgbot.backtest --root E:\tgdata --symbol all --strategy ema_cross                         # every recorded symbol
```

- `tgbot/backtest/data.py` – recorded trades -> the live bar builders (plus time bars), one pass per hour for all symbols
- `tgbot/backtest/strategies.py` – SMA/EMA crossover, MACD, Donchian breakout (trend); Bollinger, RSI, z-score
  (mean reversion). A strategy returns a target position per bar; tests re-run each one on truncated bars to prove it
  never looks ahead.
- `tgbot/backtest/engine.py` – fills a signal at the next bar's open, fee and slippage per fill, flips as two trades,
  funding at every settlement, liquidation at Binance's maintenance margin (cross or isolated, on the mark price),
  position limits of the leverage tier. `scan.py` runs one strategy on every symbol.
- Bar size is an explicit threshold or a bars-per-day target; the target is derived from the selected range itself
  (mild look-ahead), use a threshold when that matters.
- The UI is a stdlib server bound to 127.0.0.1; the chart library (lightweight-charts) loads from unpkg.

Funding and liquidation need Binance's funding settlements, 1-minute mark prices and maintenance-margin brackets for
the backtested range (`tgbot/record/futures.py`; stored under `<root>/futures/`, reruns only fetch what is missing):

```bash
python -m tgbot.record futures --root E:\tgdata                                  # the recording's range and symbols
python -m tgbot.record futures --root E:\tgdata --exchange binance_futures_hist  # the imported history
python -m tgbot.backtest --root E:\tgdata --symbol all --strategy ema_cross --leverage 10 --size 0.2 --margin isolated
```

Without that data funding is left out, liquidations are checked on trade prices with a 2.5% maintenance rate, and
the output says so. "Before costs" in the results adds fees, slippage, funding and liquidation losses back.

Three hours of recordings are too little for most strategies. Binance publishes every day's aggTrades; this imports
them into `exchange=binance_futures_hist` (same layout, checked against the published SHA-256, about 15 MB/day for BTC):

```bash
python -m tgbot.record vision --root E:\tgdata --symbols BTCUSDT,ETHUSDT --start 2026-09-01 --end 2026-10-01
python -m tgbot.backtest --root E:\tgdata --exchange binance_futures_hist --symbol BTCUSDT --strategy donchian
```

## Gradient boosting (ML tab)

XGBoost and LightGBM classifiers on our own bars, for learning and for research. They need packages the live recorder
does not, so they live in a project virtual environment. **Never `pip install` them into the global
`C:\Python314`**: the supervisor and the hourly compaction run on it. Once, in the repository folder (Python 3.14;
`py -3.13` works too):

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-ml.txt
```

Then start the UI from the venv and open the ML tab (the global Python still serves the UI, but its ML tab can only
build datasets):

```powershell
.venv\Scripts\python -m tgbot.ui --root E:\tgdata --open
.venv\Scripts\python -m pytest -q
```

The same from the command line (runs are tracked in MLflow, studies in Optuna, both under `<root>\ml\`):

```bash
python -m tgbot.ml dataset --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --start 2026-11-09 --end 2026-11-30
python -m tgbot.ml train   --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --start 2026-11-09 --end 2026-11-30 --model xgboost,lightgbm -s max_depth=3
python -m tgbot.ml tune    --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --start 2026-11-09 --end 2026-11-30 --model xgboost --trials 30
python -m tgbot.ml runs --root E:\tgdata
python -m tgbot.ml show --root E:\tgdata <run_id>
python -m tgbot.ml register --root E:\tgdata <run_id> --alias champion
python -m tgbot.ml train ... -s help          # every setting with its explanation
```

MLflow and Optuna each have their own web UI; both bind to 127.0.0.1 only and the ML tab links to them:

```powershell
.venv\Scripts\python -m tgbot.ml mlflow-ui --root E:\tgdata      # http://127.0.0.1:5000
.venv\Scripts\python -m tgbot.ml dashboard --root E:\tgdata      # http://127.0.0.1:8080
```

- **MLflow** keeps every run: its settings (params), where the data came from (tags: symbol, bars, range, git commit,
  package versions), its scores (metrics: per fold with step = fold, CV means, holdout, backtest, the learning curve
  with step = boosting round) and its files (artifacts: config, importance, backtest summary, out-of-fold predictions,
  and the model in XGBoost JSON / LightGBM text). Store: `<root>\ml\mlflow.db` (SQLite) and `<root>\ml\mlartifacts\`.
  One experiment per topic or study. Logging is explicit (no autolog). The **Model Registry** keeps chosen models
  under a name with versions and aliases: `register` (or the button on a run in the ML tab) points `@champion` at a
  run's model, and `mlflow.xgboost.load_model("models:/<name>@champion")` loads whichever version holds the alias.
- **Optuna** searches hyperparameters (`tgbot/ml/tune.py`, search space per model in `SPACE`). TPE (fixed seed)
  proposes settings, the objective is the mean purged-CV log loss and the holdout is never seen during the search.
  After each fold a trial reports its running mean, and the MedianPruner stops trials that are worse than the median
  of earlier ones. The study lives in `<root>\ml\optuna.db`, so running `tune` again with the same `--study` resumes
  it (with a different sampler seed, so the first session's random startup trials are not replayed; changed data,
  settings or sample code refuse to resume). Each trial is a nested MLflow run under the study's parent run. When a
  session completed new trials, the best settings are evaluated once with the holdout on the parent run, which also
  gets the honest numbers: the Deflated Sharpe counting every try on these data (pruned trials included) and the PBO
  across all trials' out-of-fold returns. The dashboard shows the optimisation history, parameter importance and
  slices; the ML tab does not redraw them.

- `tgbot/ml/features.py` – 16 causal features (returns, volatility, flow, aggressor imbalance, bar speed, distance from
  moving averages, RSI, stochastic); a test rewrites future bars and checks that no past feature changes.
- `labels.py` – triple-barrier labels (AFML ch. 3): profit take / stop loss in units of rolling volatility over the
  horizon, vertical barrier in bars; label 1 = the price went up first. Each label keeps its window [t0, t1].
- `dataset.py` – time-ordered splits, never shuffled: the holdout is the last 20% of the requested time range, and a
  bars-per-day bar size is derived from the activity before it only (`bar_size`), so nothing upstream sees the
  holdout; purged k-fold with embargo (default max(100, vol_span) bars) on the rest (`purged_kfold` from TG-4), and
  inside each training set a purged time-ordered validation block for early stopping.
- `train.py` – per fold: the boosted model against a majority-class and a logistic-regression baseline (log loss, AUC,
  Brier, accuracy), TreeSHAP (the libraries' own `pred_contribs`/`pred_contrib`), gain and permutation importance on
  the test block, learning curves. Then a final model on all development samples, scored once on the holdout, and a
  strategy check: the predictions as long / short / flat through `tgbot/backtest/engine.py` with fees, slippage and
  funding. Its Deflated Sharpe counts every model tried on the same data and labels (train runs and study trials,
  grouped by a data fingerprint, not by experiment name); the holdout's DSR counts every look at that holdout.
- `tracking.py` – MLflow logging and reading (the UI's run table is `MlflowClient.search_runs`), the Model Registry.
  `tune.py` – Optuna studies. Fixed seeds: the same data and settings give the same model.
- Training and studies run as background jobs in the UI server (one at a time, a second is refused; on half the CPU
  cores, so the recorder keeps its share); a study stops after the running trial when asked. On startup the UI marks
  runs and trials a killed process left RUNNING as FAILED. The server answers only requests addressed to
  127.0.0.1/localhost on its port, from its own page, and POSTs only as JSON (no cross-site or DNS-rebinding calls). Not in this version: sample weights by label
  uniqueness, a CUSUM event filter and meta-labelling (AFML ch. 3-4) would sharpen the labels.

## Record and replay

```bash
python -m tgbot --record C:\tgdata --tradfi --quiet-bars    # raw trades -> WAL, thresholds -> meta/
python -m tgbot.record compact --root C:\tgdata             # closed hours -> Parquet segments
python -m tgbot.replay --root C:\tgdata --symbols BTCUSDT,ETHUSDT --start 2026-10-05T19:00 --end 2026-10-05T21:00 \
       --thresholds C:\tgdata\meta\exchange=binance_futures\thresholds-<time>.json --bars tick,volume,tick_run --speed 0
```

Keep the data directory outside OneDrive. Why files and not a database server: `docs/db_decision.md`; sizes and cloud cost: `docs/storage_cost.md`.

## Running the recorder long term

```bash
python -m tgbot.supervisor --root E:\tgdata -- --tradfi --quiet-bars      # keeps one recorder alive, restarts on crash
python -m tgbot.ctl status --root E:\tgdata                              # heartbeat of every recorder process
python -m tgbot.ctl reload --root E:\tgdata                              # after a code update: zero-gap handover
python -m tgbot.ctl stop   --root E:\tgdata                              # graceful stop (flushes queues and the WAL)
python -m tgbot.record compact --root E:\tgdata                          # closed hours (+5 min grace) -> Parquet
```

- The symbol universe is re-read every 30 min (`--refresh-min`); new listings get their own websocket connection,
  symbols missing twice in a row are dropped on the next reconnect. Changes are appended to
  `meta/exchange=<id>/universe-changes.jsonl` and a fresh `thresholds-*.json` is written.
- `reload` starts a second recorder next to the running one (separate tagged WAL file), waits until all its
  connections are up and trades are being written, then stops the old one gracefully. The overlap is de-duplicated on
  compaction and replay. Tested: no `agg_id` gaps across a handover.
- Taking over an older recorder that has no control channel: `--retire-pid <pid>` on the supervisor.
- Control files live in `<root>/control/` (`stop`, `stop-<pid>`, `supervisor-stop`, `reload`, `status-<pid>.json`).

### Go listener (`gofeed/`)

`gofeed/tgfeed.exe` records the same feed into the same WAL files (byte-identical rows, checked by `go test`), with the
same flags and control files, so the supervisor, `ctl`, compaction, replay, backtest and UI work unchanged. It builds
no bars (samplers read the recorded trades) and re-measures the clock offset every 10 min, so its lag figures stay
honest on a drifting PC clock.

```bash
cd gofeed && go test ./... && go build -o tgfeed.exe .                                   # Go 1.23+
gofeed\tgfeed.exe --record E:\tgdata --writer-tag G --tradfi                              # standalone
python -m tgbot.supervisor --root E:\tgdata --feed-exe gofeed\tgfeed.exe -- --tradfi      # supervised; reload works
```

### Autostart and automatic compaction (Windows Task Scheduler)

`powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1` registers `TGBot Recorder` (supervisor at logon)
and `TGBot Compact` (hourly; closed hours + 5 min grace become Parquet; a WAL is deleted 48 h after its hour, only if
its segment reads back with the same row count). Compaction log: `E:\tgdata\logs\compact.log`. Remove with
`Unregister-ScheduledTask -TaskName 'TGBot Recorder' -Confirm:$false` (same for `TGBot Compact`).
The tasks run while you are logged on (no admin rights needed); the machine must not sleep. `-Go` makes the recorder
task run the Go listener. The recorder task runs at normal priority: Task Scheduler's default (below normal) let
Windows throttle it into seconds of lag and disconnects.
