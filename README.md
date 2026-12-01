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

## Paper trading

A local mock of Binance USDT-M futures: orders over a local HTTP API (Binance REST paths and field names, so a testnet
client can replace it later), filled against live public market data. No API key; nothing goes to Binance but public
websocket subscriptions, and only for symbols with open orders or positions.

```bash
python -m tgbot.paper serve --root E:\tgdata --balance 10000       # http://127.0.0.1:8060; --taker-bps 5 --maker-bps 2
python -m tgbot.paper order BTCUSDT BUY 0.002                       # market
python -m tgbot.paper order BTCUSDT SELL 0.002 --price 95000        # limit (GTC); --reduce-only on any type
python -m tgbot.paper order BTCUSDT BUY 0.002 --callback-rate 0.5 --activation-price 58000   # trailing stop
python -m tgbot.paper orders [--all] | positions | account | fills [--symbol BTCUSDT]
python -m tgbot.paper cancel BTCUSDT 7
python -m tgbot.paper leverage BTCUSDT 10                           # default 20x
python -m tgbot.paper margin BTCUSDT isolated                       # or cross (default); only while flat
```

- Market orders walk the live `depth20@100ms` book: the fill price is the VWAP of the levels taken, `slippage` is that
  against the best price at arrival (USDT). An order larger than the 20 visible levels is **rejected whole**: we cannot
  price what we cannot see. On BTCUSDT those levels span only a few dollars and one side often holds under 1 BTC.
- Limit orders take the book as taker up to their price, the rest rests. A limit priced past the last visible level
  must fit in the visible levels (else rejected whole, like a market order). A resting order fills as maker only when a
  public trade prints strictly through its price (no queue position), at most that trade's size, so partial fills happen.
- Trailing stops (`TRAILING_STOP_MARKET`, `--callback-rate` 0.1-10 %, on trade prices): a BUY waits until a trade is at or
  below `--activation-price` (none: active at once), then follows the lowest trade and fires on a rebound of the callback
  from it; SELL mirrors it (trailing exit with `--reduce-only`). A fired stop takes what the visible book holds, never
  better than the trade that fired it, and the rest from the next books, so it does not vanish on a thin or stale book.
  It expires (`expireReason`, see `orders --all`) only without margin at the trigger or with nothing left to reduce.
- Fees, funding (`markPrice@1s` rate at each funding time, > 0 = paid), initial margin, the leverage tier's position
  limit and liquidation (maintenance margin of the Binance brackets in `<root>/futures/`) match the backtest engine.
- State in `<root>/paper/`: `state.json` (rewritten atomically after every change and every 5 s; a restart resumes,
  trailing stops included), `fills.jsonl`, `funding.jsonl`, `orders.jsonl` (orders that left the book). `--balance`
  only seeds a new account. Delete the folder to start over.
- Not modelled: tick/lot size, minimum notional, IOC/FOK/post-only, ADL, latency and queue position (TG-10). Funding
  settlements missed while the server is down are charged once, at the last rate it saw.

## Execution layer and testnet

`tgbot/exec/` puts the paper server and Binance USDⓈ-M futures **testnet** behind one interface (`place`, `cancel`,
`order`, `open_orders`, `positions`, `account`; fills arrive on a queue). Live trading is not wired up: the client
refuses every host except the testnet's (`demo-fapi.binance.com`, `testnet.binancefuture.com`, https only) and the
local paper server, never follows a redirect, and keys only ever go to a testnet host.

```bash
$env:BINANCE_TESTNET_API_KEY = "..."; $env:BINANCE_TESTNET_API_SECRET = "..."   # testnet keys only, never mainnet
python -m tgbot.exec status                          # paper server up? testnet keys set and accepted?
python -m tgbot.exec probe --symbol BTCUSDT          # public testnet endpoints, no keys: time, exchangeInfo, depth
python -m tgbot.exec ladder --backend paper --root E:\tgdata --symbol BTCUSDT --sizes 0.002,0.02,0.2,1
python -m tgbot.exec report --root E:\tgdata [--backend testnet] [--symbol ORDIUSDT] [--slippage-bps 1]
```

- Signed requests: HMAC-SHA256, `recvWindow` 5000, `timestamp` on the server clock (offset from `/fapi/v1/time`,
  resynced on -1021; this PC's offset drifted between +0.6 and +3.5 s). Rate limits come from exchangeInfo
  (testnet: 6000 weight/min); used weight and order count are read from every reply and the client waits for the
  next window near a limit. Only sure failures are retried (429, -1008, 503 "Service Unavailable"); a 418 ban blocks
  every request until it ends. Any other 5xx, a timeout, a broken or unreadable reply or a redirect raises
  `ExecutionUnknown` and is never resent: every order carries a `newClientOrderId`, so
  `order(symbol, client_id=...)` finds out what happened. Error codes map to typed errors (`InsufficientMargin`,
  `OrderRejected`, `UnknownOrder`, `RateLimited`, `ClockSkew`, `AuthError`, `ExecutionUnknown`...).
- Testnet orders are rounded to the symbol's exchangeInfo filters: quantity down to the lot step, a limit price
  toward the passive side of the tick (never more aggressive than asked).
- Fills: testnet from the user-data stream (listenKey kept alive every 30 min, recreated on -1125; the stream thread
  reconnects on any error and `start` waits until it is connected); paper by polling `userTrades`. A fill the stream
  missed is backfilled from `userTrades` when an order's fills do not add up in time. Keys are read from the
  environment only (trimmed, alphanumeric) and never logged; without them the testnet backend says it is disabled
  and everything else works.
- `ladder` sends a market BUY and a reduce-only market SELL per size and records the depth20 book seen at send, the
  latency and the fills in `<root>/exec/<backend>.jsonl`. It runs only from a flat position in one-way mode
  (`status` warns about hedge mode), so what it closes at the end is what it opened. `report` compares, per symbol
  and size bucket (notional, and % of the best level's quantity), the engine's flat `--slippage-bps`, walking that
  book snapshot, and the fills; failed sends are counted as `rejected` or `unknown`.
- The testnet book is thin and unrealistic (BTCUSDT: 0.005 BTC at the best bid, thousands of BTC spread over $100),
  so testnet slippage is not live slippage: testnet checks signing, fills and latency, not costs. Its websocket host
  ignores the `/public`, `/market`, `/private` routes mainnet now requires, and `/private/ws/<key>` accepts any key
  without error, so only real keys can prove the user stream.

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
