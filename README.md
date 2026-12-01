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

### Years of history (backfill)

`tgbot/record/backfill.py` fills the research lab with years of data from data.binance.vision, delisted symbols
included (it lists every symbol Vision has, not today's exchangeInfo):

- funding: every settlement since Sep 2019 (REST, all symbols in one paged call) -> `futures/.../funding.parquet`;
- 1-minute mark prices: Vision's monthly files for every symbol (daily files for a finished month whose monthly file
  is not out yet, ~9 days after it ends), REST for the current month -> `futures/.../mark_1m/`;
- aggTrades: Vision's monthly files -> `trades/exchange=binance_futures_hist`. Symbols are ranked by the total size of
  their files (about their number of trades over their life). Wave 1 = the top 20 over their whole history, wave 2 =
  ranks 21-100, newest month first, until the disk budget (300 GB for all of it, and always 200 GB left free on the
  drive). Wave 1's months that the live recording also covers go first, so `qc` can run early. Daily files cover
  the current month.

```bash
pythonw -m tgbot.record backfill --root E:\tgdata --log-file E:\tgdata\logs\backfill.log   # detached, resumable
echo stop > E:\tgdata\meta\backfill.stop     # clean stop at the next chunk; start the same command to resume
python -m tgbot.record coverage --root E:\tgdata --symbols BTCUSDT,ETHUSDT   # first/last/missing days, disk use
python -m tgbot.record qc --root E:\tgdata   # live recording vs Binance's history on the days both have
```

- It protects the live recorder: all downloads share one token bucket (`--rate-mbit 20`), the process runs at below
  normal priority, and it pauses while the recorder's newest `logs/tgbot-*.log` line shows feed lag p99 above 2 s or
  more gaps or reconnects than the last reading, resuming after 3 quiet minutes. Every pause is logged.
- The average rate alone is not enough: with Windows' autotuned TCP windows, six parallel downloads at 20 Mbit/s on
  average still arrived in line-rate bursts and pushed the recorder's feed lag p99 to 4-7 s. Each download connection
  now has a 128 KB receive buffer (so at most that much per connection is ever in flight) and is kept alive between
  files; with that the lag stays at its normal ~130 ms (p99 under ~0.5 s).
- Disk too: `E:` is a USB hard disk that also holds the recorder's WAL. Rewriting hundreds of mark files in a row
  pushed the recorder's write queue from its usual <250 to 20,000. The backfill now runs in Windows background mode
  (low I/O priority), pauses while the recorder's `queue=` is above 5000 (it holds 131,072; spikes of a few thousand
  during merges were harmless), and its Parquet merges wait at the same gate as the downloads.
- Progress is in `logs/backfill.log` (a line per month or group of symbols, and every 5 minutes). Finished work is
  kept in `meta/backfill-state.json`, `meta/backfill-funding.json` and the import manifest; a cut download resumes
  where it stopped. `meta/backfill.pid` holds the running process id.
- Every file is checked against its published SHA-256 and its Content-Length (a short body resumes, it is never
  kept); one that cannot be fetched intact is skipped, not counted as done, and asked for again on the next run. Each
  month's hour files are written once for all symbols of a wave (about 30 s for 40 M trades).
- Every file it writes is fsynced before its rename, so a power cut leaves the old or the new file. An hour file
  that still cannot be read is replaced, and the months it held for other symbols are imported again. Mark months
  that Vision never published (40 days after they ended) are not asked for again (`mark_missing` in the state).
- A stale stats line pauses it too while `control/status-*.json` says the recorder runs. It also takes a margin
  bracket snapshot (public endpoint, no API key). `tgbot.replay` refuses a `+` exchange: replay reads one source.

Live and history as one: use the exchange `binance_futures+binance_futures_hist` (the UI lists it when both exist).
Per symbol and hour it takes every trade once by agg_id; where both sources have a trade the live row wins (the first
listed source wins), and the history fills the trades the recorder missed. Live first is the default because it is
what the live pipeline saw; `binance_futures_hist+binance_futures` prefers Binance's final aggregates instead (they
differ only in qty/last_id of an aggregate the live feed caught before Binance's final record: 717 of 368 M trades
over Oct 6-Nov 30 2026, 673 of them in one hour). Funding and mark prices come from the `binance_futures` venue
either way.

What `qc` found for the top 20 symbols over Oct 6-Nov 30 2026: the recorder missed 1.5% of the trades (5.7 M of
374 M) in short gaps on 36 days, plus 47 hours with no live data at all (Oct 7, Nov 11, Nov 21, Nov 25 ...). It has
no trade Binance lacks, and prices, times and sides match everywhere. Full report: `meta/backfill-qc.json`.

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
