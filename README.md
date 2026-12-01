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

#### Connections and line sharing (TG-14)

Each websocket connection carries `--streams-per-conn` symbols (default 100: 8 connections for ~770 symbols). Symbols
are spread by their 24 h trade count, heaviest first onto the lightest connection, so every connection carries about
the same msg/s. A universe refresh puts each new symbol on the lightest live connection with a live `SUBSCRIBE` (no
reconnect, nothing else moves) and `UNSUBSCRIBE`s removed ones (also those added or dropped while a connection was
being dialed). Any reply other than `{"result":null}` makes that connection reconnect with its full list; note that
Binance accepts unknown streams (a nonexistent symbol, a typo) with `result:null` and simply sends nothing for them.
A restart or `reload` rebalances everything. The 10 s
log line ends with `msg/s/p99ms` per connection, so a connection that falls behind stands out.

Why: data was lost to *sharing* the line, not to its speed. The NIC links at 100 Mbps and a burst needs 12-18 Mbit/s,
but any bulk download fills the link for seconds. Binance (AWS Tokyo, ~290 ms RTT) then loses out to the download's
short-RTT flows: its TCP flow stalls, its send buffer at Binance grows, and Binance closes a connection whose buffer
overflows. How fast that buffer grows is the connection's own load, and the old layout (contiguous slices of the
volume ranking) put the 200 most liquid symbols on one connection.

Per-connection load replayed from recorded trades (`python -m stress.shard_load`):

| aggTrades, busiest connection | old 4x200 contiguous | new 4x200 | new 8x100 | new 16x50 |
|---|---|---|---|---|
| 23.11 burst (13-16 UTC): share of all msgs | 80% | 27% | 15% | 9% |
| 23.11 burst: 1 s p99 / max msg/s | 6508 / 19263 | 2406 / 7882 | 1597 / 6670 | 1204 / 5228 |
| 30.11 full day: share of all msgs | 80% | 36% | 30% | 30% |
| 30.11: 1 s p99 / max msg/s | 2776 / 12073 | 1835 / 11492 | 1701 / 11465 | 1674 / 11465 |

Weighting by USD volume instead balances badly (one connection 7%, another 35% on 23.11): BTC and ETH dominate
volume but not message count. One hot symbol caps what sharding can do: EVAAUSDT alone was 30% of all trades on 30.11.

Line-sharing experiment (`stress/burst/load.ps1 -conns N`: 50 symbols' depth20@100ms, ~400 msg/s / 3.5 Mbit/s
decompressed in total, plus a 4 x 25 MB download that holds the NIC at 100 Mbit/s for ~9 s), 01.12, quiet market:

| connections | outcome | worst lag over baseline |
|---|---|---|
| 1 (two runs) | Binance closed it (1006) right after the download, both times | 8.2 s, 8.1 s |
| 4 (two runs) | all survived | 3.3 s, 4.0 s |
| 8 | all survived | 3.7 s |

Ping to 1.1.1.1 rose only from 53 to 63 ms, so the bottleneck queue is short: this is not bufferbloat, it is the long-RTT
flow losing packets and recovering slowly. Every connection stalls for a few seconds; a light one catches up, a heavy
one overflows Binance's buffer. Three full-universe aggTrade listeners ran alongside (old 4x200, new 4x200, new 8x100,
no `--record`): in a quiet market none disconnected, and their lag during the downloads (2-10 s) did not separate the
layouts, because at ~1000 msg/s no connection is heavy. Production went through the same downloads at p99 lag 1.6-4.6 s,
0 gaps, 0 reconnects.

Choice of 100 per connection: against the old layout it cuts the busiest connection's burst load 4x (p99), against 4
balanced connections by a third; going to 16 gains little more because single hot symbols dominate. Connections cost
nothing measurable: Binance compresses each message on its own (`client_no_context_takeover`), and the limits (1024
streams per connection, 300 connections per 5 min per IP) are far away.

Sharding alone does not make a burst safe against any download: at 23.11's burst p99 the busiest of 8 connections
carries 1597 msg/s x 201 bytes = 2.6 Mbit/s decompressed, between what survived (0.9) and what was dropped (3.5) in the
experiment. So the line itself should be fixed too:
- **Cable or port.** The Realtek GbE adapter links at 100 Mbps (`Get-NetAdapter Ethernet`), and the download held it at
  100 Mbit/s: the link is the bottleneck. Try a Cat5e/Cat6 cable (100 Mbps on a gigabit NIC usually means a broken or
  missing pair) and a gigabit port on the modem, then check `LinkSpeed` again.
- **Modem QoS / SQM.** Smart queue management (fq_codel or CAKE, with the shaper set a little below the line rate) gives
  every flow its own queue, so a download cannot starve the Binance flows whatever their RTT. If the ISP modem offers
  only priority QoS, prioritise this PC; if it offers neither, a small router with SQM behind it does.
- **Windows Update Delivery Optimization.** Settings > Windows Update > Advanced options > Delivery Optimization >
  Advanced options: set absolute limits for background and foreground downloads (e.g. 10 Mbit/s), and turn off
  "Allow downloads from other PCs". Other bulk downloaders (OneDrive, Steam, browsers) have their own limits;
  `stress/burst/spikes.ps1` shows which process fills the line.

### Autostart and automatic compaction (Windows Task Scheduler)

`powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1` registers `TGBot Recorder` (supervisor at logon)
and `TGBot Compact` (hourly; closed hours + 5 min grace become Parquet; a WAL is deleted 48 h after its hour, only if
its segment reads back with the same row count). Compaction log: `E:\tgdata\logs\compact.log`. Remove with
`Unregister-ScheduledTask -TaskName 'TGBot Recorder' -Confirm:$false` (same for `TGBot Compact`).
The tasks run while you are logged on (no admin rights needed); the machine must not sleep. `-Go` makes the recorder
task run the Go listener. The recorder task runs at normal priority: Task Scheduler's default (below normal) let
Windows throttle it into seconds of lag and disconnects.
