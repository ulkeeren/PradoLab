# PradoLab

A personal quant research lab for crypto perpetual futures, built step by step on Marcos López de Prado's
*Advances in Financial Machine Learning* (AFML). It records every trade on Binance USDⓈ-M futures, rebuilds years
of history, and runs the book's methods end to end, with the statistical checks that keep a backtest honest.

It is a learning lab: each chapter of the book becomes working, tested code run on real market data, and every
result goes through the same overfitting checks, so what it reports can be trusted, whatever the answer.

## Highlights

- **Live market data in Go.** A sharded Go websocket listener records every aggregated trade of the whole USDⓈ-M
  universe (about 1,000 messages per second, sub-second p99 feed lag) into a write-ahead log, compacted
  nightly into hourly Parquet. A supervisor swaps listener versions with no gap in the data (A/B handover), and its
  status files survive power cuts.
- **Years of history, checked against the live feed.** A resumable backfill pulls Binance Vision archives for 1,081
  symbols, including 261 delisted ones to avoid survivorship bias: aggregated trades, 1-minute mark prices, and every
  funding settlement since 2019 (3.2M). Downloads are throttled and pause on their own whenever the live recorder
  lags. The listener counts every trade it misses (a hole in the trade ids, mostly around reconnects); comparing
  the two sources showed the recorder had missed 1.5% of trades, and the history now fills those gaps.
- **AFML research stack.**
  - Bars: tick, volume, dollar, run and imbalance bars.
  - Labels and validation: triple-barrier labels, purged k-fold CV with an embargo, and an untouched time-based
    holdout.
  - Meta-labeling with probability-based bet sizing.
  - The ETF trick for multi-leg baskets.
  - Sample weights by label uniqueness and the sequential bootstrap; CUSUM event sampling; fractional
    differencing.
  - Microstructure features: order flow imbalance, Roll, Corwin–Schultz, Kyle's and Amihud's lambda, VPIN.
  - Hierarchical Risk Parity against equal weight, inverse volatility, minimum variance and mean-variance.
- **Backtest hygiene.**
  - Combinatorial purged CV, which turns one history into many backtest paths.
  - Deflated Sharpe Ratio that counts every trial, pruned ones included.
  - Probability of Backtest Overfitting, and a counter of holdout looks.
  - Experiments tracked in MLflow; hyperparameters searched with Optuna; XGBoost and LightGBM models.
- **Multi-asset research.**
  - A cross-sectional panel on a common dollar-bar clock.
  - A multi-leg backtest engine with cross and isolated margin and funding.
  - Pairs (Engle–Granger) and PCA-residual (Avellaneda–Lee) stat-arb, tested walk-forward.
  - A hand-curated sector map and a daily panel since 2020 (delisted coins included) with sector- and
    beta-neutral residuals, sector risk parity against HRP and NCO, and textbook momentum and reversal strategies.
- **Execution layer.** Paper and Binance futures testnet backends with idempotent client order IDs. An order whose
  outcome is unknown is never resent. A paper-trading loop sizes positions by volatility target, enforces
  per-symbol, total and daily-loss limits, and has a kill switch that cancels and flattens.
- **News service.** A separate process collects central bank, news, Telegram and Bluesky sources into one schema
  with arrival-time latency, deduplication across sources, symbol and topic tagging, a swappable sentiment scorer,
  full-text search and a live stream.
- **Web UI.** Charts, strategy backtests, a correlation panel, and ML and meta-labeling runs from the browser.

## Results so far

- **Stat-arb** (pairs and PCA residuals, top 40 symbols, Oct 7–18 2026): promising before costs, no edge after fees
  and slippage.
- **Meta-labeling on BTCUSDT** (November 2026): the second model raised precision from 43% to 46% and cut losses,
  mostly by trading less. The Deflated Sharpe Ratio shows no evidence of an edge.
- **Hierarchical Risk Parity** (top 40 symbols, Oct 10 – Nov 1 2026, 22 daily walk-forward folds, costs and funding
  included):
  - With the TradFi perps in the universe, HRP had lower out-of-sample volatility than equal weight and inverse
    volatility (17% a year against 52% and 39%), but long-only minimum variance was lower still (13%).
  - HRP's low volatility came from putting 85–97% into gold, oil, gas, silver and chip-stock perps on every day,
    weekends included. Those perps barely move with crypto.
  - On crypto alone, HRP did not win: 66–68% against 67% for equal weight and 59% for inverse volatility. It moved
    into thin altcoins whose stale prices make them look less correlated with the rest than they are.
  - Every portfolio rule lost money but one (mean-variance, +0.1%). The second universe was chosen after seeing the first, so both runs count
    together: across all 22 trials the best Deflated Sharpe is 14% (an unconstrained mean-variance book) and PBO
    is 23%.
- **Momentum and reversal, 2021–2026** (top 50 crypto perps a month, daily, costs and funding included): only
  time-series momentum survived costs (Sharpe 0.69, 12% a year at 18% volatility), and even it is not evidence
  after 22 trials (Deflated Sharpe 22%). Reversal is eaten by fees; residual mean reversion loses before costs.
- **Market regimes, 2021–2026:** separate models for bullish, neutral and bearish markets are no better than one model for
  all. Knowing the regime without delay would add up to 1.0 to the Sharpe; every detector sees it weeks late.
- **Seeing a turn earlier, 1926–2026, 36 markets:** 30 detectors, most of them from papers since 2000, against the sign of the
  last twelve months (Sharpe 0.71). None beats it after counting the tries; the best makes 0.82 (54% luck).
- **Sector risk parity, 2021–2026:** spreads the risk over about 8 sectors (HRP and 1/N about 4–5). Minimum
  variance and NCO had the lowest volatility by holding mostly BTC-like coins and BNB; HRP had the highest.
- **Next:**
  - Rerun the intraday studies on the multi-year history.
  - News and sentiment features.

## Architecture

```
Binance websocket ─► gofeed (Go, sharded) ─► WAL (zstd frames) ─► nightly compaction ─► hourly Parquet ◄─┐
Binance Vision archives ─► backfill (throttled, resumable, checked against live) ───────────────────────┘
                                                                                                         │
bars: tick · volume · dollar · run · imbalance ◄───────────────────────────────────────────────────────┘
  ├─► backtests (single and multi-leg, funding, margin) ─► Deflated Sharpe · PBO
  ├─► triple-barrier labels ─► purged CV ─► XGBoost / LightGBM ─► meta-labeling, bet sizing
  └─► web UI · MLflow · Optuna
```

## Stack

Python 3.14 (NumPy, pandas, PyArrow, XGBoost, LightGBM, MLflow, Optuna), Go, Parquet, TimescaleDB (optional),
Windows Task Scheduler.

## Developer guide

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

- `pradolab/bars.py` – pure bar builders (reference implementation, unit tested)
- `pradolab/feed.py` – websocket shards, reconnect with backoff, feed-lag stats
- `pradolab/workers.py` – per-symbol state, agg-trade-id gap detection (drops partial bars after lost trades)
- `pradolab/symbols.py` – universe + thresholds from 24h stats (`volume / bars_per_day`)
- `pradolab/sink.py` – log / TimescaleDB sink
- `pradolab/record/` – append-only WAL for raw trades (row-oriented, zstd frames) and hourly Parquet segments
- `pradolab/replay/` – replays recorded trades into the same worker queues as the live feed (deterministic order)
- `stress/` – shm capacity, CPU scaling and live ramp tests; `research/` – exchange survey, storage probe and what is new in the finance journals we follow, Q1 but for two (`journals.py`); `docs/` – decisions
- `shmfeed/` – shared-memory ring buffer prototype (not used by production): seqlock ring, benchmark vs Queue/Pipe, live demo; see [shmfeed/README.md](shmfeed/README.md)

## Run

```bash
pip install -r requirements.txt
python -m pytest
python -m pradolab --top 50                 # log bars for the 50 most liquid symbols
python -m pradolab --quiet-bars             # whole universe, only the 10s monitor line
```

With the DB (`DB_PASSWORD` required; `DB_HOST/PORT/USER/NAME` optional):

```bash
docker compose up -d timescaledb
python -m pradolab --db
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
python -m pradolab.ui --root E:\tgdata --open          # http://127.0.0.1:8050: bar charts, strategies, backtests
python -m pradolab.backtest --list                    # strategies and their parameters
python -m pradolab.backtest --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --strategy sma_cross -p fast=10 -p slow=40
python -m pradolab.backtest --root E:\tgdata --symbol BTCUSDT --strategy rsi -p n=7,14 -p lower=20,30   # grid, sorted by Sharpe
python -m pradolab.backtest --root E:\tgdata --symbol all --strategy ema_cross                         # every recorded symbol
```

- `pradolab/backtest/data.py` – recorded trades -> the live bar builders (plus time bars), one pass per hour for all symbols
- `pradolab/backtest/strategies.py` – SMA/EMA crossover, MACD, Donchian breakout (trend); Bollinger, RSI, z-score
  (mean reversion). A strategy returns a target position per bar; tests re-run each one on truncated bars to prove it
  never looks ahead.
- `pradolab/backtest/engine.py` – fills a signal at the next bar's open, fee and slippage per fill, flips as two trades,
  funding at every settlement, liquidation at the exchange's maintenance margin (cross or isolated, on the mark price),
  position limits of the leverage tier. `scan.py` runs one strategy on every symbol.
- Bar size is an explicit threshold or a bars-per-day target; the target is derived from the selected range itself
  (mild look-ahead), use a threshold when that matters.
- The UI is a stdlib server bound to 127.0.0.1; the chart library (lightweight-charts) loads from unpkg.

Funding and liquidation need Binance's funding settlements, 1-minute mark prices and maintenance-margin brackets for
the backtested range (`pradolab/record/futures.py`; stored under `<root>/futures/`, reruns only fetch what is missing):

```bash
python -m pradolab.record futures --root E:\tgdata                                  # the recording's range and symbols
python -m pradolab.record futures --root E:\tgdata --exchange binance_futures_hist  # the imported history
python -m pradolab.backtest --root E:\tgdata --symbol all --strategy ema_cross --leverage 10 --size 0.2 --margin isolated
```

Without that data funding is left out, liquidations are checked on trade prices with a 2.5% maintenance rate, and
the output says so. "Before costs" in the results adds fees, slippage, funding and liquidation losses back.

### Rules of Bybit, OKX and Hyperliquid (`pradolab/venues.py`, TG-63)

`--venue` (in the UI: "Rules of") asks what a strategy would have made at another exchange: prices stay Binance's, while the
taker fee, funding settlements, margin tiers, position limits and the liquidation rule are the other exchange's.

```bash
python -m pradolab.record futures --root E:\tgdata --exchange bybit_futures --symbols BTCUSDT,ETHUSDT --start 2021-01-01
python -m pradolab.backtest --root E:\tgdata --symbol BTCUSDT --strategy ema_cross --leverage 10 --venue bybit_futures
python -m pradolab.backtest.multileg ... --venue okx_futures      # also hrp and statarb
```

| | Taker / maker, bps | Funding | Margin tiers | At a liquidation |
|---|---|---|---|---|
| Binance | 5 / 2 | 1, 4 or 8 h | in USDT | the rest of the maintenance margin is lost |
| Bybit | 5.5 / 2 | 1 to 8 h, public back to 2020 | in USDT, closing fee added | same |
| OKX | 5 / 2 | 1 to 8 h, public for 3 months only | in contracts, the rate holds for the whole position, closing fee added | same |
| Hyperliquid | 4.5 / 1.5 | every hour | in USDC, half the initial margin | closed in its book, the rest stays with the trader |

- The first command stores the tiers of every contract and the funding of the given symbols. A range that the funding does not
  cover (OKX beyond three months, a coin listed later) runs without funding, and the output says so.
- Contracts are matched by ticker (`1000PEPEUSDT` = `kPEPE` = `PEPE-USDT-SWAP` x 1000). A live price comparison found a few tickers
  that mean something else on each side (ON, CAT, BB, QNT, JD, OPENAI); they are left out, like coins the exchange does not list.
- Not modelled: the price gap between exchanges (median 5 bps on 2026-12-23), Hyperliquid's liquidator vault, volume discounts.
- `tests/test_venues.py` holds the exchanges' own examples, such as OKX's liquidation price of 51,226.5.

### Multi-leg backtests (pairs, baskets)

`pradolab/backtest/multileg.py` backtests several symbols in one account: `backtest_legs(t, symbols, price, weights)`
takes an aligned panel (`price[T x N]`, NaN while a symbol is not tradable) and target weights per grid point (share
of equity used as margin per leg, sign = side, a row's |weights| add up to at most 1). Results: equity, per-leg PnL,
gross/net exposure, turnover, fees, funding and the one-run PSR (deflate across trials in the caller).

- Fills: a target is filled at the next grid point's price, a full grid step after the signal (the single-leg engine
  fills at the next bar's open). Fees, slippage, funding and brackets work as in the single-leg engine; with one leg
  on bars whose open is the close it gives the same results (tested on every strategy). Funding settled between two
  grid points hits the position held before the later fill.
  `fill_price` (T x N) fills a target decided at row i at its own price instead, e.g. the first trade after that
  close; NaN there waits.
- Resizing: when any target in a row changes, every priced leg is resized to its weight on the same equity, so hedge
  ratios hold. In between, quantities are held and drift with prices; `rebalance=x` (`--rebalance`) also resizes when
  a leg drifts more than x from its weight x leverage.
- Margin at the fill: increases are cut to the margin available (cross: equity minus every position's notional /
  leverage; isolated: the wallet not locked in a leg) and counted in `orders_capped`. An isolated leg's unrealised
  profit cannot fund another leg.
- `--margin cross`: one wallet. The account is liquidated when equity falls to the sum of the legs' maintenance
  margins; then all legs close and the account is gone. Profit on one leg backs the other, so a hedge whose legs offset
  survives moves that would liquidate either leg on its own.
- `--margin isolated`: each leg has its own margin. A liquidated leg loses only that margin, and the other legs stay
  open, now unhedged.
- Liquidation is checked on the grid prices, not on the wicks between them, so use a fine grid. Mark candles are not
  used. While a held leg has no price the cross check waits, and `stale_bars` counts those grid points (their equity
  marks a leg at an old price).
- Orders are sized on equity marked at the grid point where the fill is booked. With `fill_price` the fill itself
  happens earlier, just after the previous close (a known, small inconsistency).

```bash
python -m pradolab.backtest.multileg --root E:\tgdata --long ETHUSDT --short BTCUSDT --start 2026-10-07 --end 2026-10-18 --leverage 10 --margin isolated
```

That demo holds long ETH / short BTC (equal notional) on a 1-minute grid built from time bars (demo only; the real
panel is TG-2). Over 7–18 Oct 2026, at 10x: cross ended at -21% with no liquidation; isolated lost the ETH leg to
liquidation, carried the BTC short alone (net exposure -2.3x) and ended at -37%. Rebalancing cross whenever a leg
drifted 0.5 from its 5x weight (`--rebalance 0.5`) kept net exposure near 0 (0.02 vs -0.13) for 29% more fees, and
ended at the same -21%.

Three hours of recordings are too little for most strategies. Binance publishes every day's aggTrades; this imports
them into `exchange=binance_futures_hist` (same layout, checked against the published SHA-256, about 15 MB/day for BTC):

```bash
python -m pradolab.record vision --root E:\tgdata --symbols BTCUSDT,ETHUSDT --start 2026-09-01 --end 2026-10-01
python -m pradolab.backtest --root E:\tgdata --exchange binance_futures_hist --symbol BTCUSDT --strategy donchian
```

### Years of history (backfill)

`pradolab/record/backfill.py` fills the research lab with years of data from data.binance.vision, delisted symbols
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
pythonw -m pradolab.record backfill --root E:\tgdata --log-file E:\tgdata\logs\backfill.log   # detached, resumable
echo stop > E:\tgdata\meta\backfill.stop     # clean stop at the next chunk; start the same command to resume
python -m pradolab.record coverage --root E:\tgdata --symbols BTCUSDT,ETHUSDT   # first/last/missing days, disk use
python -m pradolab.record qc --root E:\tgdata   # live recording vs Binance's history on the days both have
```

- It protects the live recorder: all downloads share one token bucket (`--rate-mbit 20`), the process runs at below
  normal priority, and it pauses while the recorder's newest `logs/pradolab-*.log` line shows feed lag p99 above 2 s or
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
  bracket snapshot (public endpoint, no API key). `pradolab.replay` refuses a `+` exchange: replay reads one source.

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

### Order books (`gofeed/book.go`, TG-75 and TG-88)

```
cd gofeed; go build -o tgbook.exe .                # once, and after a change
python -m pradolab.record.book --root E:\tgdata   # starts it; runs until stopped; as a service: scripts\install_tasks.ps1 -Book
```

The best 20 bids and asks of 20 perps (the busiest of 2026-12-25, gold and the Nasdaq 100 among them), twice a second, since
2026-12-25: real slippage, spread and depth, which trades alone do not show. It is a program and a connection of its own
beside the trade recorder, writes a Parquet file every five minutes under `<root>/book/` and stops writing when less than
20 GB is free. Until 2026-12-27 it was a Python program; the files are the same. Ten minutes of listening gave about 0.25 GB a day; every change of the best bid and ask would be 1.7 GB and
every change of every level 3.1 GB a day.

### Options (`gofeed/options.go`, TG-99)

```powershell
cd gofeed; go build -o tgoptions.exe .            # once, and after a change
.\tgoptions.exe options --root E:\tgdata          # runs until stopped; as a service: scripts\install_options.ps1
```

Bid, ask, mark price, implied volatility, Greeks, index price and the day's trades of every option on Binance (1,568 on
2026-12-27), every five minutes since 2026-12-27 19:40 (Istanbul). Binance's own free history has only an hourly summary of May to October 2023, so
what is not recorded is gone. One Parquet file per snapshot under `<root>/options/`, 90 KB each, 9 GB a year; the log says how
many of the day's 288 snapshots are there. Fill at bid and ask, never at the mark price: outside BTC and ETH the spread is up to a quarter of the price.

### Daily copy to the other disk (`scripts/backup.py`, TG-110)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_backup.ps1       # the task 'PradoLab Backup', every day at 06:30; no admin needed
python scripts\backup.py E:\tgdata $env:USERPROFILE\tgdata-yedek --check   # reads both sides again and compares them
```

Copies what cannot be downloaded again: order books, options, news, the live accounts, dated exchange data. Not trades, bars and funding. Only what is
new or changed, nothing is deleted from the copy, and a log or database that has shrunk keeps its old copy beside the new one. It stops before the
other disk has less than 20 GB left; with the order books' 0.3 GB a day that takes some eight months. One line a run in `backup.log` there. The first
copy, 29 December 2026: 2,783 files, 1.5 GB, 61 s, read again and equal. Same computer: it helps against a broken disk, not against theft or fire.

### The same copy outside the house (`scripts/offsite.py`, TG-114)

```powershell
python scripts\offsite.py $env:USERPROFILE\tgdata-yedek $env:USERPROFILE\tgdata-b2.json             # sends what is new or changed
python scripts\offsite.py $env:USERPROFILE\tgdata-yedek $env:USERPROFILE\tgdata-b2.json --check     # compares, and reads 20 files back
python scripts\offsite.py D:\empty $env:USERPROFILE\tgdata-b2.json --restore                        # brings everything back
```

To a private Backblaze B2 bucket, after the daily copy and in the same task once the key file is there (run `install_backup.ps1` again). The key file is
`{"keyID": "...", "applicationKey": "..."}`, written by its owner; the key must be made for that one bucket (with "Allow List All Bucket Names"), and a
public bucket is refused. What is there is asked of the bucket, by size, time and SHA-1. Nothing is deleted; the bucket's lifecycle should keep older
versions for 7 days. 1 MB a second at most, for the recorder's sake. Why B2: $6.95 per TB and month against $18.50 at Cloudflare R2 (1 January 2027),
the first 10 GB free, and no extra charge for many small files. The first copy, 1 January 2027: 4,479 files, 2.5 GB, 76 minutes, the recorder's delay
unchanged (median p99 147 ms against 139); all equal afterwards. Downloads go through B2's S3 address, because the other one cannot be reached from here.

### Open interest and long/short ratios (`pradolab/record/metrics.py`, TG-62)

```powershell
python -m pradolab.record metrics --root E:\tgdata --symbols BTCUSDT,ETHUSDT   # a rerun fetches only missing days
```

One row every 5 minutes from Binance's daily metrics files (BTCUSDT since 2020-09, ETHUSDT since 2021-12): open interest,
the long/short ratio of the "top traders" by accounts and by position size, the same ratio over all accounts, and taker
buy over sell volume. Stored in `ROOT/futures/exchange=binance_futures/metrics/`. The taker ratio is stamped with the start of
its 5 minutes, so it may be used one row late at the earliest.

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
.venv\Scripts\python -m pradolab.ui --root E:\tgdata --open
.venv\Scripts\python -m pytest -q
```

The same from the command line (runs are tracked in MLflow, studies in Optuna, both under `<root>\ml\`):

```bash
python -m pradolab.ml dataset --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --start 2026-11-09 --end 2026-11-30
python -m pradolab.ml train   --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --start 2026-11-09 --end 2026-11-30 --model xgboost,lightgbm -s max_depth=3
python -m pradolab.ml tune    --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --start 2026-11-09 --end 2026-11-30 --model xgboost --trials 30
python -m pradolab.ml runs --root E:\tgdata
python -m pradolab.ml show --root E:\tgdata <run_id>
python -m pradolab.ml register --root E:\tgdata <run_id> --alias champion
python -m pradolab.ml train ... -s help          # every setting with its explanation
```

MLflow and Optuna each have their own web UI; both bind to 127.0.0.1 only and the ML tab links to them:

```powershell
.venv\Scripts\python -m pradolab.ml mlflow-ui --root E:\tgdata      # http://127.0.0.1:5000
.venv\Scripts\python -m pradolab.ml dashboard --root E:\tgdata      # http://127.0.0.1:8080
```

- **MLflow** keeps every run: its settings (params), where the data came from (tags: symbol, bars, range, git commit,
  package versions), its scores (metrics: per fold with step = fold, CV means, holdout, backtest, the learning curve
  with step = boosting round) and its files (artifacts: config, importance, backtest summary, out-of-fold predictions,
  and the model in XGBoost JSON / LightGBM text). Store: `<root>\ml\mlflow.db` (SQLite) and `<root>\ml\mlartifacts\`.
  One experiment per topic or study. Logging is explicit (no autolog). The **Model Registry** keeps chosen models
  under a name with versions and aliases: `register` (or the button on a run in the ML tab) points `@champion` at a
  run's model, and `mlflow.xgboost.load_model("models:/<name>@champion")` loads whichever version holds the alias.
- **Optuna** searches hyperparameters (`pradolab/ml/tune.py`, search space per model in `SPACE`). TPE (fixed seed)
  proposes settings, the objective is the mean purged-CV log loss and the holdout is never seen during the search.
  After each fold a trial reports its running mean, and the MedianPruner stops trials that are worse than the median
  of earlier ones. The study lives in `<root>\ml\optuna.db`, so running `tune` again with the same `--study` resumes
  it (with a different sampler seed, so the first session's random startup trials are not replayed; changed data,
  settings or sample code refuse to resume). Each trial is a nested MLflow run under the study's parent run. When a
  session completed new trials, the best settings are evaluated once with the holdout on the parent run, which also
  gets the honest numbers: the Deflated Sharpe counting every try on these data (pruned trials included) and the PBO
  across all trials' out-of-fold returns. The dashboard shows the optimisation history, parameter importance and
  slices; the ML tab does not redraw them.

- `pradolab/ml/features.py` – 16 causal features (returns, volatility, flow, aggressor imbalance, bar speed, distance from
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
  strategy check: the predictions as long / short / flat through `pradolab/backtest/engine.py` with fees, slippage and
  funding. Its Deflated Sharpe counts every model tried on the same data and labels (train runs and study trials,
  grouped by a data fingerprint, not by experiment name); the holdout's DSR counts every look at that holdout,
  meta-labeling trials on the same bars and holdout window included.
- `tracking.py` – MLflow logging and reading (the UI's run table is `MlflowClient.search_runs`), the Model Registry.
  `tune.py` – Optuna studies. Fixed seeds: the same data and settings give the same model.
- Training and studies run as background jobs in the UI server (one at a time, a second is refused; on half the CPU
  cores, so the recorder keeps its share); a study stops after the running trial when asked. On startup the UI marks
  runs and trials a killed process left RUNNING as FAILED. The server answers only requests addressed to
  127.0.0.1/localhost on its port, from its own page, and POSTs only as JSON (no cross-site or DNS-rebinding calls). Not in this version: sample weights by label
  uniqueness and a CUSUM event filter (AFML ch. 3-4) would sharpen the labels. Meta-labeling has its own section below.

### Sample weights and the sequential bootstrap (`pradolab/ml/weights.py`, AFML ch. 4)

Triple-barrier labels overlap: a label decided at bar t0 and ended at t1 is built from bars t0+1 .. t1, and its
neighbours use many of the same bars. Without weights the model sees one price move several times, grows
overconfident, and CV scores come out optimistic.

```powershell
.venv\Scripts\python -m pradolab.ml train --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --start 2026-11-09 --end 2026-11-30 --weights none,uniqueness,return,seqboot
.venv\Scripts\python -m pradolab.ml meta  --root E:\tgdata --symbol BTCUSDT ... --primary sma_cross --weights none,uniqueness -s decay=0.5
```

- Concurrency c_t = labels using bar t. Average uniqueness of a label = mean of 1/c_t over its bars (1 = it shares
  no bar). `dataset` prints it, and the ML tab shows it as a card.
- `--weights uniqueness`: each sample weighs its uniqueness. `return`: |sum of its bars' returns, each split among
  the open labels| (big, rarely shared moves count most). `seqboot`: each training set is a sequential bootstrap
  (draws favour samples overlapping the drawn ones least; each fold has its own seeded draw). `-s decay=x`: linear
  time decay over cumulative uniqueness, 1 for the newest; x = 1 none, x < 0 drops the oldest |x| share. The decay
  and the scaling to mean 1 are applied within each training set, so `min_child_weight` keeps its meaning and no
  later sample (holdout included) shapes an earlier model's weights. Meta-labeling weighs and bootstraps per
  instrument.
- The weights change training only: the boosters, both baselines and the early-stopping block. Every run, whatever
  its weighting, is scored the same two ways, so weightings compare on one yardstick: unweighted (`cv_*`,
  `holdout_*`, as before; also the Optuna objective) and by uniqueness (`cv_*_u`, `holdout_*_u`). MLflow logs
  `weights` / `decay` as params and the mean uniqueness and the training weights' effective sample size
  ((sum w)^2 / sum w^2) as metrics.
- A weighting is a model choice: weighted and unweighted runs on the same data share one DSR family. `train` with
  several weightings (or models) logs the PBO across that command's runs on each of them. Meta runs with several
  weightings count each as trials of the run (DSR and PBO). A study keeps one weighting.

Real data (BTCUSDT dollar bars 9-30 Nov, xgboost defaults, 20-bar labels; Dec 2026). The mean uniqueness is 0.068:
each label shares its bars with ~15 others, so only ~1,200 of 17,853 labels are independent. Log loss on the two
common yardsticks (lower is better; majority = the base rate, trained with the run's weights):

| training weights | CV unweighted (majority) | CV by uniqueness (majority) | holdout unweighted (majority) |
|---|---|---|---|
| none | 0.6889 (0.6906) | 0.6890 (0.6907) | 0.7001 (0.6979) |
| uniqueness | 0.6912 (0.6906) | 0.6905 (0.6908) | 0.6999 (0.6977) |
| return | 0.6922 (0.6906) | 0.6920 (0.6907) | 0.7122 (0.6963) |
| seqboot | 0.6893 (0.6905) | 0.6882 (0.6905) | 0.6984 (0.6974) |

- The unweighted model keeps its small CV edge on both yardsticks. Weighting by uniqueness or by return made the
  model worse; the sequential bootstrap is about as good as no weights (a little better by uniqueness). The gaps are
  0.001-0.003: noise-sized. On the holdout no model beats the base rate.
- (An earlier version of this section said weighting removed a false edge: it compared each run on its own weights,
  i.e. on different yardsticks. It did not.)
- After costs the weighted models trade about twice as often and lose more (development -65% to -68% vs -43%). PBO
  across the four is 0% (a stable ranking, unweighted least bad, not a profitable one); DSR 0% (38 tries on these data).
- Meta-labeling (SMA 10/30, label "profit"): with uniqueness weights the meta model's CV AUC is 0.560 vs 0.547
  unweighted, but its log loss by uniqueness is still above the base rate's (0.6913 vs 0.6897) and the holdout is
  worse (10 bets taken, 30% precision vs 29 bets, 55%).

### Event sampling: the CUSUM filter (`pradolab/ml/events.py`, AFML 2.5.2.1)

Asking the model about every bar mostly asks about quiet, nearly identical bars. The symmetric CUSUM filter sums the
bar log returns both ways (S+ = max(0, S+ + r), S- = min(0, S- + r)) and fires an event when one side passes the
threshold h, then restarts that side. A slow drift fires as surely as one jump; back-and-forth noise never adds up.

```powershell
.venv\Scripts\python -m pradolab.ml train --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --start 2026-11-09 --end 2026-11-30 --sampling cusum_vol -s cusum_k=2
.venv\Scripts\python -m pradolab.ml meta  --root E:\tgdata --symbol BTCUSDT ... --primary sma_cross --sampling cusum_vol
```

- `--sampling every` (default): every bar is a sample; in meta-labeling every entry or flip of the primary is a bet.
- `cusum_vol`: h = `cusum_k` x the rolling volatility of bar log returns (`vol_span`), so a quiet and a busy market
  give events at the same rate per unit of risk. `cusum_fixed`: h = `cusum_h` as a log return. Causal: an event at
  bar t uses returns and h up to t.
- The classifier labels only event bars (triple barrier as before); its strategy check then holds each event's bet
  until its barrier, overlapping bets averaged, instead of re-deciding every bar. In meta-labeling a bet is a CUSUM
  event of the instrument's own series (close or ETF value) while the primary holds a position, with its side.
- Sampling is a choice: runs with different samplings share the DSR family of their data. `train --sampling
  every,cusum_vol` trains one run per sampling and, since their log losses come from different sample sets, scores
  all of them on the event bars every run predicted (out of fold and on the holdout), logged as `common_*`.

Real data, from `train --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --start 2026-11-09 --end
2026-11-30 --sampling every,cusum_vol -s cusum_k=2` (xgboost defaults, 20-bar labels; Dec 2026): 3,915 CUSUM events
in 17,973 bars (22%).
- Classifier, scored on the same samples (the 3,401 development and 497 holdout event bars both runs predicted):
  trained on every bar, log loss 0.6890 vs the base rate's 0.6913 out of fold; trained on the events only, 0.6913 vs
  0.6912. On the holdout's event bars both are worse than the base rate (0.7028 and 0.7040 vs ~0.699). Sampling the
  events did not make the predictions better: the every-bar model had 4.6x more samples to learn from.
- What changed is the trading: holding each event's bet until its barrier trades half as often (292 vs 631 trades in
  development) and loses far less after costs (-16% vs -43%; holdout -2.6% vs -6.7%). Before costs both make money
  (+16% and +12%). DSR 0% with 47 tries on these data. (PBO across two candidates says little.)
- Meta-labeling, SMA 10/30 (label "profit"): CUSUM events while the SMA holds a position give 3,914 bets instead of
  677 entries. The primary on those bets loses -41% in development (+2.8% before costs); the meta filter keeps 277
  of them at 45.8% vs 44.3% precision and fails on the holdout (29% precision). No edge (DSR 0%, 30 trials).

### Fractional differencing (`pradolab/ml/fracdiff.py`, AFML ch. 5)

Prices are not stationary; returns (d = 1) are, but they forget the price level. Differencing by a fraction d keeps
part of the memory: x~_t = sum_k w_k x_{t-k} with w_0 = 1, w_k = -w_{k-1} (d - k + 1) / k (for d = 0.4: 1, -0.4,
-0.12, -0.064, ...). FFD keeps the weights down to 1e-4, so every value uses the same fixed window of past prices.

```powershell
.venv\Scripts\python -m pradolab.ml fracdiff --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --start 2026-11-09 --end 2026-11-30
.venv\Scripts\python -m pradolab.ml train    --root E:\tgdata --symbol BTCUSDT ... -s ffd_d=0.2
```

- `fracdiff` walks d up a grid (0.05) on the bars before the holdout and stops at the smallest d whose FFD of the log
  close passes the ADF test with a constant and one lag at MacKinnon's 5% value; it prints each d's ADF statistic,
  window and correlation with the log price.
- `-s ffd_d=d` (0 = off) adds the feature `ffd`; the default embargo then covers its window too (~280-530 bars for
  d = 0.1-0.4), since a sample's ffd still holds that many earlier prices.

Real data (BTCUSDT dollar bars 9-30 Nov, the 15,690 bars before the holdout): d = 0.20 is the smallest stationary d
(ADF -3.55 vs -2.86; window 497 bars), and that series still correlates 0.992 with the log price. With the feature
(same samples for both runs, the first 396 lose the warm-up):
- out of fold log loss 0.6887 vs 0.6892 without (base rate 0.6908); holdout 0.6942 vs 0.7001 (base rate 0.6977): the
  first holdout log loss below the base rate in these runs, with AUC 0.539. ffd tops the SHAP ranking but its
  permutation importance is tiny (0.0001): the trees use it mostly as a price-level (regime) marker.
- One look among 43 at this holdout, and after costs the strategy still loses (holdout -1.7%, 21 trades; development
  -20% vs -43%). DSR 0% (42 tries on these data); PBO across the two runs 8%. Worth re-testing on the multi-year
  history before trusting it.

### Combinatorial purged CV (`pradolab/backtest/overfit.py`, AFML ch. 12)

Walk-forward tests one history: one ordering of train and test blocks, one Sharpe ratio, lucky or not. CPCV cuts
the samples into N groups and tests every choice of k of them (C(N, k) splits), training on the rest with purging
and embargo around each test group. Each group is tested in C(N-1, k-1) splits, and taking the j-th of them for
every group rebuilds C(N-1, k-1) complete backtest paths, each testing every sample exactly once: a distribution of
Sharpe ratios instead of one number. N = 6, k = 2: 15 splits, 5 paths.

```powershell
.venv\Scripts\python -m pradolab.ml train --root E:\tgdata --symbol BTCUSDT ... -s cpcv_groups=6 -s cpcv_k=2
.venv\Scripts\python -m pradolab.backtest.statarb all --root E:\tgdata --start 2026-10-07 --end 2026-10-18 --top 40 --cpcv 9,2
```

- ML (`train.cpcv_paths`): a model per split on the development samples, then per path its out-of-sample log loss,
  AUC and the strategy's Sharpe after costs; MLflow `cpcv_*` metrics and a chart of the path Sharpes in the ML tab.
  After an Optuna study the paths come from settings chosen on the same samples: they are out of sample for the model
  fit, not for that choice, so the run labels them and gives each path's Deflated Sharpe for the study's tries.
  C(N, k) is capped at 100 splits (models).
- Stat-arb (`overfit.cpcv_select`): the procedure "pick the trial with the best Sharpe on the training rows" is
  cross-validated on the trials' per-row returns; each path's out-of-sample Sharpe is that procedure's, choices
  included. Information flows forward (positions carry to the fold's end, later folds form on the test days), so
  each test group is followed by an embargo of formation + trading rows; with 9 trading days use N = 9.

Real data (N = 6, k = 2: 15 splits, 5 paths):
- BTCUSDT classifier (dollar bars 9-30 Nov, defaults): the strategy's Sharpe after costs on the 5 paths is -47, -45,
  -28, -20, -17 (the single out-of-fold number was -28); before costs every path makes +7% to +19%. Log loss per
  path 0.6880-0.6908 against the base rate's ~0.6906: 3 of 5 paths beat it, so the small CV edge is not on every
  history.
- TG-8 stat-arb (Oct 7-18 panel, the 24 trials; N = 9, k = 2: 36 splits, 8 paths, embargo 827 rows = 3 days):
  picking the best trial on the training rows gives an out-of-sample Sharpe per row of -0.038 to -0.010 on all 8
  paths after costs, and +0.011 to +0.055 before costs (about 3-17 a year on this clock). Before costs the pick is
  the same PCA trial (k = 3, entry 1.25) in 19 of 36 splits: the pre-cost edge holds on every path, costs remove it
  on every path.

### Microstructure features (`pradolab/ml/micro.py`, AFML ch. 19)

Every recorded trade says whether the buyer or the seller crossed the spread. `-s micro_window=w` (0 = off, at most
100) adds five rolling estimates over the last w bars to the classifier's features:

- `roll`: Roll's spread, 2 sqrt(-cov(r_t, r_{t-1})): trades bouncing between bid and ask make consecutive price
  changes negatively correlated.
- `cs`: the Corwin-Schultz spread from the high-low ranges of one and of two bars (two bars hold twice the
  volatility but the spread once).
- `kyle`: Kyle's lambda, the return per $1M of net aggressor buying (slope of the bar return on buy - sell dollars).
- `amihud`: Amihud illiquidity, the mean |return| per $1M traded.
- `vpin`: sum |buy - sell| / sum volume: the share of the flow that was one-sided (on dollar bars each bar is about
  one volume bucket).
- Order flow imbalance itself has been in the features since TG-17: `imb_1` and `imb_20`, (buy - sell) / (buy +
  sell) over 1 and 20 bars.

Real data (BTCUSDT dollar bars 9-30 Nov, window 50, same 17,853 samples with and without): no microstructure
feature beats noise. Out of fold the log loss is 0.6884 with vs 0.6889 without (base rate 0.6906), a gap smaller
than the spread between folds, and on the holdout the model gets worse (0.7039 vs 0.7001; base 0.6979). The strategy
trades more (785 vs 631 trades) and loses more after costs (-52% vs -43% in development). DSR 0% over 45 tries on
these data. The permutation importances of the five features differ by 1e-4 to 1e-3, three shuffles each, so they
do not rank them. `vpin` is VPIN only on dollar bars like these.

## Cross-sectional panel (common dollar-bar clock)

Beta, correlation and stat-arb need every symbol's price at the same instants. Each symbol's own bars close at their
own times, so `pradolab/backtest/panel.py` puts all symbols on one clock: a bar closes when the summed dollar volume of
the chosen symbols crosses the next multiple of the threshold (the live dollar bars' carry rule, at millisecond
resolution). At each close every symbol gets its previous-tick price, its last trade at or before the close.

```bash
python -m pradolab.backtest.panel --root E:\tgdata --start 2026-11-30 --top 50 --bars-per-day 1000 --save
python -m pradolab.backtest.panel --root E:\tgdata --start 2026-11-30T00:00 --end 2026-12-01 --symbols BTCUSDT,ETHUSDT,SOLUSDT --threshold 5e7
```

```python
from pradolab.backtest.panel import Panel, build_panel, corr
p = build_panel(root, "binance_futures", None, start_ms, end_ms, top=50, bars_per_day=1000)  # or Panel.load(path)
p.t_close    # [T] int64 ms          p.symbols    # [N], biggest dollar volume first
p.price      # [T, N] float64, NaN before a symbol's first trade
p.staleness  # [T, N] ms since that trade        p.returns    # [T, N] log returns, row 0 and gap rows NaN
p.next_price # [T, N] first trade strictly after the close (p.next_ts: its ms); NaN if none in the range
p.gap        # [T] the bar spans a recording outage (an unrecorded hour, or > 30x the median bar length)
p.every(10)  # the clock that closes every 10th bar
corr(p.returns)                 # pairwise-complete correlation, NaN below max(30, T/10) shared rows
corr(p.returns, complete=True)  # only rows where every symbol exists: positive semi-definite, for PCA
```

- `price` is a mark for signals, not a fill price: for a thin symbol it is often a trade printed long before the
  close (and `price[t+1]` is often the same trade). Fill a decision taken at close t at `next_price[t]` or later.
  The clock runs on exchange event time; a live system sees trades after a network delay, so even that is
  optimistic on a fine clock.
- Trades stream hour by hour (reading only the columns the panel needs), so memory is one hour of the chosen
  symbols plus the T x N arrays: about 0.65 GB for the busiest recorded hour (7M aggTrades, every symbol).
- `--save` writes `.npz` (default `ROOT/panel/panel-START-END-nN.npz`); `Panel.load` reads it back.
- Look-ahead: `--top` ranks symbols over the whole range and `--bars-per-day` sizes the threshold from the whole
  range's dollar volume. For backtests pass explicit `--symbols` and `--threshold` picked on earlier data.
- Stale prices bias correlations toward zero (the Epps effect): a thin symbol's price barely moves on a fast clock,
  so most of its returns are zero and its moves land a bar late. The CLI and the UI page (`/panel.html`, linked from
  the main page) show each symbol's median staleness and the correlation again on a coarser clock.
- The UI endpoint runs on the recorder's machine, so it takes at most 31 days and 10 million T x N cells and builds
  one panel at a time.

### Stat-arb: pairs and PCA residuals (`pradolab/backtest/statarb.py`)

```bash
python -m pradolab.backtest.statarb all --root E:\tgdata --start 2026-10-07 --end 2026-10-18 --top 40   # or pairs / pca
```

- Panel: built one UTC day at a time (cached in `ROOT/statarb/panel/<exchange>/`). The universe (top N by dollar volume) and
  the clock size come from the first day only, which is never traded. Strategies trade on every 5th panel bar.
- Fills: at the first trade after each decision's close (`next_price`), when it comes within `--max-fill-delay` (60 s)
  and before the next close; otherwise the fill waits a row. Never at the previous-tick `price`, which for a thin
  symbol can be the trade the decision already saw.
- Recording gaps: the return across an outage is NaN. Such rows never open or close a position, and they are left out
  of ADF regressions, volatilities, betas and PCA windows. PCA fits only rows where every symbol has a return.
- Walk-forward: 2 formation days, then 1 trading day, rolling daily. A fold's universe, pairs and hedge ratios come
  from its formation rows only. Each fold starts flat. Tests check that changing trading-window data leaves the
  formation choices and earlier targets unchanged.
- Pairs: Engle-Granger in formation (OLS hedge ratio; our own ADF, lags by AIC up to Schwert's maximum, against
  MacKinnon's 5% value, both directions), z-score entry/exit bands and a stop. Taking the better of two directions
  lets unrelated random walks pass 8-16% of the time in simulation, so the gate barely filters: selection is
  effectively the top n pairs by ADF statistic. One fixed lag would be worse with noisy levels (about 18% one-way).
- PCA residuals (Avellaneda-Lee): rolling PCA of standardized returns, residuals against the top k eigenportfolios,
  AR(1) s-scores, positions hedged to be factor-neutral when they open, $1 each out of the fold's universe size. A
  long closes once s >= -exit, a short once s <= exit.
- Costs and margin: the multi-leg engine's fees, slippage and funding, cross margin, 1x by default. Targets change only
  when positions open or close. The engine then resizes every leg, so hedge ratios hold at each change and drift in
  between (`--rebalance` resizes on drift). Every run is flat on the last row, and its exits pay costs.
- Overfitting: every parameter combination (12 pairs + 12 PCA) is a trial. DSR counts all of them, and PBO runs on
  their aligned per-bar returns. All metrics use the same sample, the trading span. Baselines (equal weight long;
  alts long against BTC short by formation beta) are not trials.
- After costs every Sharpe here is <= 0, so DSR is ~0 by construction and says nothing. The report therefore also
  deflates the same trials run without fees and slippage (funding kept).
- Output: a trial table (after- and before-cost return, Sharpe, one-trial PSR, DSR, turnover, fees, funding, gross
  exposure, realized beta to BTC and to the first principal component), PBO, a falling-market breakdown, and the
  BTC-hedged baseline's formation vs realized beta per day. Saved to `ROOT/statarb/run-START-END-WHICH/`
  (`report.json`, `trials.csv`, `returns.npz`).

Run on 7–18 Oct 2026: top 40 by dollar volume on 7 Oct, trading 9–17 Oct (9 folds), 278 bars/day, 1x cross, 5 bps fee
+ 1 bps slippage, funding included. One gap row; 0.15% of fills waited a row.

- After costs no trial makes money. The best by Sharpe (PCA k=1, window 400, entry 1.25) lost 0.41%, and the
  smallest loss was 0.19%. Every DSR is 0.0%.
  PBO is 29% (pairs 23%, PCA 3%; PCA's low value only says the low-turnover variants keep losing least).
- Before fees and slippage, 17 of 24 trials made money (all 12 PCA, 5 of 12 pairs). The best (PCA k=3, window 400,
  entry 1.25) had Sharpe 19.1 and a deflated DSR of 84%. That is below 95% over 24 trials on 9 days: suggestive, not
  evidence. Pre-cost PBO is 25%. Pairs were weaker (best pre-cost DSR 9%). Turnover of 19–167x gives all of it to
  fees.
- Both strategies stayed neutral: realized beta to BTC and to the first principal component was within ±0.03.

Why a beta-neutral portfolio can lose while the market falls, from this run. BTC fell on 4 of the 9 days (−5.20%).
The BTC-hedged baseline (alts long, BTC short by the formation beta) had a realized bar-level beta of −0.05 on those
days, yet lost 5.4%. Per $1 of alt basket, the hedged return on those days was −11.8%:
- +0.4% came from the beta drifting (formation vs realized bar beta);
- −12.2% was residual: the basket fell 18.1% against BTC's 5.20%.

The basket's beta to BTC depends on the horizon (`horizon_betas`; non-overlapping UTC buckets, gap buckets dropped,
95% t intervals):

| horizon | n | beta | 95% CI |
|---|---|---|---|
| bar (~5 min) | 2,326 | 1.20 | 1.16–1.24 |
| bar, Dimson ±2 bars | 2,318 | 1.31 | 1.22–1.41 |
| 1 h | 213 | 1.44 | 1.31–1.57 |
| 4 h | 53 | 1.56 | 1.25–1.86 |
| 1 day | 8 | 2.32 | 1.49–3.15 |

- About half of the step from the bar beta to the hourly one is asynchrony on the common clock: stale prices and
  moves a few bars apart, which the Dimson beta adds back. The hourly beta is higher still.
- 8 daily points support only that the daily beta exceeds the bar beta (the intervals do not overlap). They do not
  pin it down (anything from 1.5 to 3.1 fits), and half of those days were sell-offs, so a crash beta may be mixed in.
- Either way, a hedge sized on bar returns covers less than a day's co-movement, and on falling days the long alt
  side loses more than the BTC short gains.
- Hedging against the eigenportfolios instead (the PCA strategy, with the alt factor in them) lost 0.8% on those days
  for the best trial.
- The per-day drift table uses the mean of the alts' log returns, not the held basket (a small Jensen difference),
  and leaves out moves across recording outages.

## Sectors: a daily cross-section since 2020 (`pradolab/xs`)

Compare coins with each other, inside their sector or across all, and test any strategy the same way (TG-52).

- **Sector map** (`pradolab/xs/sectors/crypto.toml`): there is no official crypto sector standard, so the map is
  hand-curated and versioned: Currency, L1, L2, DeFi, Exchange, Meme, AI, Gaming, Infra and RWA, plus TradFi, Index
  and Stable, which are left out of the crypto universe. Keys are instrument ids (the symbol without its quote), so
  an equity map with tickers would plug into the same code.
- **Daily panel** (`python -m pradolab.xs panel --root E:\tgdata`, about a minute, cached in `ROOT/xs/`): 2,540 days
  from 1-minute mark prices, delisted coins included. Signals see the midnight close; trades fill an hour later;
  funding is summed per holding day. The universe is the month's top 50 USDT perps by trading activity over the
  three months before (Vision's archive sizes), so it never knows which coins survived. Days when Binance's own
  mark files are missing for every symbol are flagged and not traded.
- **Lab** (`pradolab/xs/lab.py`): cross-sectional ranks and z-scores (overall or per sector), rolling betas to BTC,
  and the residual return of each coin after its sector and its beta (a per-day regression on sector dummies and
  beta; applied to a weight vector, the same projection is the hedge). A strategy is any function that returns
  weights; `evaluate` charges fees, slippage and funding and matches the multi-leg engine (exactly without costs);
  `run_trials` adds the Deflated Sharpe, PBO and CPCV over the trials.

### Trend and mean reversion (`pradolab/xs/strategies.py`, TG-53)

`python -m pradolab.xs strategies --root E:\tgdata` runs 22 trials of four textbook strategies, fixed in advance:
time-series momentum scaled to 40% volatility per coin (Moskowitz–Ooi–Pedersen 2012; 30–365-day lookbacks),
cross-sectional momentum (top fifth long, bottom fifth short, weekly; 7–56 days; overall or inside each sector),
short-term reversal (the same book on the last 1–7 days, daily) and residual mean reversion (Avellaneda–Lee 2010:
an Ornstein–Uhlenbeck fit to each coin's sector- and beta-neutral residual, s-score entries at 1.25 or 2, the book
hedged against sectors and beta). Costs: 5 bps fee + 2 bps slippage per side, funding included.

Results, 2021-01-01 to 2026-12-14 (2,173 days, top 50 crypto perps a month):
- Only trend following held up. Time-series momentum with a 30-day lookback made 11.7% a year at 18.5% volatility
  (Sharpe 0.69, worst drawdown −18%), against BTC's −1.9% a year after funding at 58% volatility. CPCV picked
  it on training years and it stayed positive on every test path (median Sharpe 0.69). But its Deflated Sharpe over
  the 22 trials is 21%, far from the 95% that would count as evidence, and the 180-day version lost money.
- Cross-sectional momentum paid only in 2021 and 2025. Picking its best parameters on past years lost on every CPCV
  path (median −0.34). Its best setting (28 days, inside sectors, 4× over the period) owes that to one short squeeze:
  RAVE rose eightfold in three days in April 2026 while the book held it long. Without its five best days, all in
  March–April 2026, it ends at 0.8×; trend following still ends at 1.5×.
- Short-term reversal is real before costs (Sharpe 0.58 for one-day reversal inside sectors), but it turns its book
  over 240–560 times a year, and fees of 17–40% a year turn it into a loss.
- Residual mean reversion lost even before costs: at daily frequency, crypto residuals over weeks trend rather than
  revert.
- PBO over all trials is 29%.

### Textbook strategies (`pradolab/xs/classics/`, TG-59, TG-71)

`python -m pradolab.xs classics --root E:\tgdata [--only trend,indicators]` runs 73 trials after well-known authors, one
module per theme: 51 from TG-59, which were checked together with the 22 above, and 22 that TG-71 took from the authors'
own free texts. Parameters are the published ones, fixed before the first run; each module's docstring names its sources
and every deviation. The first run downloads daily candles (`pradolab/xs/ohlcv.py`, about 8 minutes, then cached).
`tests/test_classics.py` checks every trial for look-ahead by cutting the future off.

| Module | Authors | Best Sharpe after costs |
|---|---|---|
| `trend` | Carver (EWMAC, breakout), Clenow, the Turtles | 1.12 (Turtle 55/20, one unit), 0.73 (Clenow), 0.30 (Carver) |
| `carver` | Carver's current system: ten rules, a speed limit, less trend in wild markets | 0.27 (the whole system) |
| `indicators` | Wilder, Connors, Bollinger, Kaufman, Appel, Faber | 0.27 (KAMA) |
| `noise` | Kaufman: trend rules for the less noisy coins, exits on volatility and on losses | 0.30 (volatility exit) |
| `factors` | carry, betting against beta, idiosyncratic volatility, MAX, Amihud, value and momentum | 0.20 (one-year carry) |
| `alphas` | Kakushadze's formulaic alphas, combined as Grinold and Kahn | −0.59 |
| `blend` | nine slow signals in one book: Grinold and Kahn, Garleanu and Pedersen | 1.15 (weighted by IC and correlation) |
| `meanrev` | Khandani and Lo, Chan (half-life, Kalman, Johansen, simulated thresholds), Gatev pairs | −0.17 (Kalman) |
| `regimes` | Hamilton and Baum (HMM), Lo and MacKinlay, Moreira and Muir, Kelly and Thorp | 0.56 (volatility-managed trend; 0.69 without) |

Whether the best of them is luck is tested in `pradolab/backtest/reality.py` (White's Reality Check, Hansen's SPA,
Romano and Wolf's survivors, Lo's standard error of a Sharpe ratio), which the reports now include. Until 2026-12-24 the
SPA measured each trial's error once, as Hansen does, and called luck an edge far too often (a test at 5% did so in 25% to
67% of histories without any edge); now every redrawn history measures its own, and the numbers below are the new ones:
- The Turtle rule is not established. Its Deflated Sharpe over the first 73 trials is 27% (10% over the 4,598 of TG-71)
  and the SPA p-value 45%; no trial survives at 5%. The older Reality Check gives 4.5%, but it compares raw means, so the
  most volatile trial decides it, and this one runs at 116% volatility and lost 86% at its worst. 73 independent trials
  without any edge would show a best Sharpe of about 1.0.
- The 30-day trend strategy's Deflated Sharpe falls from 21% to 5% now that 73 trials are counted. PBO is 36%.
- Many rules are one bet: ADX and KAMA correlate 0.84 and 0.74 with 30-day trend, RSI(14) and Bollinger reversion
  about −0.8. The 73 trials amount to about 17 independent ones.
- Five trials lost everything on a single short: RAVE rose 84-fold in 17 days in April 2026, MYX 12-fold in three days
  in September 2025. `lab.evaluate` ends an account there; an exchange would have liquidated it earlier.
- The flat 2 bps slippage flatters every rule that traded RAVE on those days, the Turtles above all.

**Is one better than the other, and how many of the many (TG-102).** `pradolab/backtest/compare.py` has the yardsticks of the finance
journals that the lab lacked: out-of-sample R² against a forecast known at the time, pinball loss for quantiles, QLIKE for variances,
the paired test of two series (Diebold and Mariano), the test of two Sharpe ratios (Ledoit and Wolf 2008) and the false discovery rate
(Benjamini and Hochberg). `pradolab/activity/moves.py` measures how prices move: leverage effect, leaps (bipower variation), volatility
spillover (Diebold and Yilmaz), what a filled limit order loses, order flow imbalance. `python -m research.concepts --root E:\tgdata`
prints them on our data:
- Of 5,511 trials 616 pass at 5% each alone after costs (276 would by luck) and **none** at a false discovery rate of 10%; before costs 710 do.
- A fall raises the volatility of the next day more than a rise of the same size in US stocks (t −7.8), BTC (−3.7) and ETH (−3.0); not in gold.
- In half-hour bars 6–11% of a coin's variance comes in leaps, in dollar bars of the same trades none: a leap becomes many small bars.
- 80% of the error in forecasting a coin's volatility comes from the other seven; between stocks, bonds, gold, the euro and BTC 17%.
- On 26 December 2026 a filled limit order in BTC stood 0.57 bps under water ten seconds later, before the fee; order flow explained 41% of
  the same ten seconds and 0.3% of the next. One Saturday, and snapshots twice a second.

**Against the authors' own texts (TG-71).** The rules above were compared with what the authors or their publishers put
online for free ([Kaufman](https://media.wiley.com/product_data/excerpt/50/11196053/1119605350-40.pdf),
[Carver](https://github.com/robcarver17/pysystemtrade),
[Clenow](https://www.followingthetrend.com/the-trading-system/trading-system-rules/), [Chan](https://epchan.blogspot.com),
[Grinold and Kahn](https://rpc.cfainstitute.org/-/media/documents/book/rf-publication/2018/future-of-investment-management-kahn.pdf)).
17 trials changed and 22 are new; the old results stay counted.
- **Corrected:** Carver's breakout and volatility start as early as in his code (breakout 0.34 to 0.30, EWMAC unchanged).
  KAMA's filter counts the move since its last turn, not one day's (0.25 to 0.27). Alpha #12 was sized by volatility twice
  (−0.49 to −0.82, and the two sums of all seven with it). Nine mixes of rules moved by 0.01 at most.
- **The best new one is `blend`,** 1.15 after costs: nine slow signals weighted by their past IC and by how much they
  repeat each other (0.83 by IC alone). It correlates 0.26 with 30-day trend, falls 23% at its worst, trades 95 times its
  capital a year and keeps 0.93 without its five best days. Going only part of the way each day trades a third less at the
  same Sharpe (1.14). Not established: its Deflated Sharpe is 19% within its own run and 11% over all trials.
- **Carver's current system** makes 0.27 and is mostly his EWMAC again (correlation 0.96). The best of its six new rules
  makes 0.25. Relative momentum is net long on 99% of the days and long-run reversion is never: mostly bets on the market.
- **Exits and guards** changed little or did harm where there is a rule to compare with. Monthly resizing takes Clenow
  from 0.73 to 0.61; Chan's time limit and stop give −0.64 instead of −0.68 (half-life) and −0.80 instead of −0.69 (Johansen).
- Clenow's pullback entry makes 0.13, Chan's thresholds from simulated spreads −0.19. A Kalman filter fitted to each pair
  gains before costs (0.36 to 0.56) and not after (−0.20).
- Not found for free: Kaufman's own words for KAMA's entry, the scalar of Carver's fastest EWMAC and his multipliers, and
  whether Clenow's channel is of closes or of highs.

### Popular indicators, session opens and news (TG-61)

`classics` also runs 17 trials of what trading sites teach, at their usual settings, so the checks now count 90:
- **Daily** (`classics/popular.py`): Supertrend, Parabolic SAR, Ichimoku, golden cross, Stochastic, CCI, Aroon. The best is
  Ichimoku (Sharpe 0.53); Supertrend makes 0.35. Supertrend, Ichimoku, Aroon and the 30-day trend rule correlate 0.83 to
  0.92 with each other, so three of them agreeing is about one confirmation.
- **On 1-minute candles of BTC and ETH** (`intraday.py`; `--only sessions,news`): opening range breakouts at the Hong Kong,
  London and New York opens (with daylight saving), the London breakout, intraday momentum, Bitcoin's evening hours, the
  drift before Fed decisions, following or fading the first five minutes after FOMC, CPI and payrolls, and the retail
  straddle. A decision fills at the next minute's open, stops fill at their level or worse, and funding and costs are charged.

| | Trades a year | Gross bps per trade | Break-even cost per side (we pay 7) | Sharpe before, after costs |
|---|---|---|---|---|
| Opening range, Hong Kong / London / New York | 518 | 4.9 / 2.5 / 6.5 | 2.4 / 1.2 / 3.3 | 1.15, −2.14 / 0.58, −2.69 / 1.03, −1.16 |
| London breakout | 246 | 7.7 | 3.8 | 0.76, −0.62 |
| Bitcoin 21:00-23:00 UTC | 363 | 5.1 | 2.6 | 1.16, −1.99 |
| Before FOMC | 16 | 25.7 | 11.8 | 0.21, 0.09 |
| Straddle on FOMC, CPI, payrolls | 62 | 20.9 | 10.4 | 0.89, 0.30 |

- Nothing survives. The clock rules may have a small edge before costs, but less than half of what they cost to trade.
- The straddle's profit comes from the mark price, whose wicks are shorter: on real trades of the same 190 releases it
  makes about 7 bps a trade before costs and loses after them. Price a rule with stops on trades before believing it.
- With 90 trials the SPA p-value of the best one is 46% (no trial survives at 5%). Its Deflated Sharpe falls from 27% to 2%,
  mostly because that formula reads the spread of all Sharpes as luck, and rules that surely lose (down to −4.5) widen
  it. With the spread that pure noise has it would be 60%. Lead with the SPA here; 95% is out of reach either way.
- Not tested: trading the surprise of a release (no licensed consensus history, TG-57) and unscheduled headlines (the news
  archive is too short).

### Smart money concepts (`pradolab/xs/classics/smc.py`, TG-62)

Five trials on daily candles bring the count to 95: market structure (break of structure, swings of 50 and 5 days), order
block, fair value gap and liquidity sweep, with the usual indicators' default lengths. A swing counts only once
its later days have closed.
- Sharpe after costs: 0.10 (structure 50), 0.37 (structure 5), 0.14 (order block), 0.21 (fair value gap), −0.45 (sweep), each
  +/- 0.38. The best four are trend following under another name: structure 5, order block and gap correlate 0.71 to 0.93
  with 30-day trend and Supertrend.
- Drawing the swing on the day it happened instead of the day it was known (repainting) lifts structure 5 from 0.37 to 0.85.
- Gaps do get filled: 84.0% of them, against 83.1% on a random walk. After a sweep the price tends to go on, not turn.
- With 95 trials the SPA p-value of the best rule overall is 46%, PBO 36.9%; no trial survives at 5%.

### Strategy catalogue: 69 more trials (TG-66)

All of them were fixed before their first run and are counted in every overfitting check of
`python -m pradolab.xs classics`. Sharpe ratios are after costs, 2021-01-01 to 2026-12-14, each with a standard error of
about 0.4; the 30-day trend rule makes 0.69 on the same days. **Nothing survives the count.** What the four groups showed:

**Anomalies of the stock literature** (`classics/anomalies.py`, 18): refined momentum (52-week high, residual, frog in the
pan, volatility target, crash protection, trend factor, acceleration), sector and factor momentum, lead-lag, skewness,
downside beta, coskewness, salience and volume, rebuilt weekly.
- Best: 0.87 (short coins whose turnover jumped), 0.69 (six-month sector momentum), 0.61 (trend factor), with drawdowns of
  37-54%. All three are nearly uncorrelated with the 30-day trend rule; without their five best days they make 0.58, 0.38 and
  0.34.
- Rules that need a year of prices never held RAVE; two rules without that need were wiped out by shorting it. Part of the
  ranking is therefore probably history length, not signal. The sector rules use a sector map written in December 2026.
- Low skewness, salience and downside risk did not pay. Following BTC's move of the day before loses even before costs.

**Calendar, events and positioning** (`classics/calendar.py`, `classics/events.py`, `positioning.py`, 18): days of the
week, turn of the month, option expiry week, the Fed cycle; jumps, crashes, volume bursts, young listings, extreme funding;
open interest and long/short ratios of BTC and ETH.
- The best, 30-day trend without positions on the crowded side of funding (0.83), earns no more than plain trend; it only
  holds less. Fading small accounts against top traders makes 0.49, all of it on BTC. Fading open interest flushes makes 0.36
  and loses without its five best days. The open interest table of the futures books makes 0.12 and -0.48.
- No calendar window beats the other days (all t about 1 or less). Shorting young perps lost everything in April 2026.

**Structural breaks, entropy, filters and patterns** (`classics/breaks.py`, `classics/signals.py`, 17): López de Prado's
chapters 17-18 as rules (SADF, Chow-type Dickey-Fuller, CUSUM; plug-in, Lempel-Ziv and Kontoyiannis entropy), Ehlers'
trendline, a DFA switch, SSA, a one-sided Hodrick-Prescott trend, nearest-neighbour analogs, candlesticks, NR7 and inside
days, Heikin-Ashi and Keltner's ten-day rule.
- Trading the 30-day trend only in low-entropy coins makes 0.66-0.69 against 0.62 in all of them: no significant difference.
  These three trials are copies of the trend rule (correlation 0.95).
- SADF calls 5.6% of coin-days explosive at the 5% level, about what random walks give. Riding those regimes makes 0.29, and
  less than zero without the five best days; fading them afterwards loses.
- Patterns lose before costs too: engulfing and hammer -0.07, NR7 -0.62, inside days -0.88.
- SADF, Chow, CUSUM and the entropies are plain functions `(close or returns, window) -> [T x N]`, usable as model features.

**Online portfolio selection and the strategy of strategies** (`classics/online.py`, `classics/ensemble.py`, 16): six
long-only algorithms from Li and Hoi's survey on the year's ten most traded coins; and eleven rules of this lab, one per
family, as assets, with ten ways to split the capital monthly from their last 180 days of net returns, traded as one netted
book.
- Follow the leader is the best online rule (0.53, drawdown -95%). The reversal ones (Anticor, PAMR, OLMAR) make nothing; PAMR
  turns its book over 544 times a year and pays 38% a year in fees.
- No mix beats 30-day trend alone: equal capital makes 0.34 (-0.11 without its five best days), inverse volatility 0.13, HRP
  -0.16. All in on the best past Sharpe lost everything in April 2026. Mixing cannot create an edge its parts do not have.
- Netting opposite trades cuts turnover by about a fifth.

### Learned strategies (`pradolab/xs/learned/`, TG-65)

XGBoost models and, for each, the linear model it has to beat, on the same panel, days and costs as the rules above.
`core.py` trains walk-forward: refitted every quarter on all complete outcomes before, with the overlapping ones purged
(López de Prado). Settings were fixed before the first run. They need the environment of `requirements-ml.txt`:

```bash
python -m pradolab.xs learned --root E:\tgdata --only rank --out DIR      # rank meta stack risk regime hourly pooled context sessions release
python -m pradolab.xs metrics --root E:\tgdata                            # positioning data of `pooled`'s coins, once
python -m pradolab.xs joint DIR [DIR ...] --out ALL                       # counts the trials of several runs together
```

89 trials. The Sharpe ratios are after costs, 2021-01-01 to 2026-12-14; 30-day trend makes 0.69.

| Module | Question | Best model | Its linear twin |
|---|---|---|---|
| `rank` | which coins will beat the others (1, 5, 20 days; learning to rank; inside sectors) | 0.76 | 1.42 inside sectors, see below |
| `meta`, `stack` | when is a rule's own signal right (meta-labeling); all rules as inputs of one model | 0.88 trend with a veto | 0.43 |
| `risk`, `regime` | tomorrow's volatility, the chance of a crash or squeeze, which rule suits this week | 0.97 trend sized by the forecast; 1.19 turtle with a guard, at a 75% drawdown (1.12 without a guard) | 0.92 with plain EWMA; 1.07 |
| `hourly` | BTC and ETH, 1 to 24 hours ahead, with open interest and long/short ratios | 0.91 | 1.11 (24 hours) |
| `context`, `sessions` | does anything but the coin's own past help | 0.86 | 0.84 |
| `release` | the hour after a US release, see the next section | 0.85 | -0.11 |

- **Nothing survives the count.** Over all 261 trials of this lab (classics, catalogue, learned) the best one, `ml_sector`
  ridge, gets SPA 51%, Reality Check 6.8% and a Deflated Sharpe of 7.6%.
- That best one was partly lucky: its book is renewed every five days, and started on another day of the five it makes
  0.35 to 0.87 instead of 1.42; all five together 0.94. Without its 20 best days 0.24.
- Trees against straight lines: ahead in all 8 pairs of `meta` and `stack`, in 11 of the 19 of `rank`, `hourly` and
  `context`; yet the two best books of those 19 pairs (1.42 and 1.11) are linear. Each Sharpe has a standard error of 0.4, so most
  of these gaps mean nothing.
- Nearly all of the ranking skill (rank correlation 0.12 for 5 days) is one old fact, calm coins do better than wild
  ones: minus the 7-day range alone has 0.11.
- **What else a model can learn from** (`context.py`, one block at a time beside the coin's own past): sector size and
  rotation, stablecoin supply and the money locked on a coin's chain, rates, dollar, VIX, Nasdaq and the days to the next
  release, Wikipedia page views, returns and volatility by session. No block changed the forecast (rank correlation 0.129
  with none, 0.129 to 0.134 with one, 0.132 with all). Twenty columns of random numbers moved the Sharpe by +0.06, as much
  as the best block (+0.08).
- What helped on this one history: sizing trend by volatility (0.69 to 0.92 with plain EWMA, 0.97 with the model's
  forecast, whose R2 is 0.49 against 0.47 for HAR and 0.32 for EWMA), a model's veto on trend signals (0.88), and open
  interest and long/short ratios for BTC and ETH a day ahead (linear 1.11 with them, -0.09 without). Chosen among many:
  candidates for paper, not results.
- Trading the opens of London and New York with a model lost 16% to 23% a year: 1.8 bp per trade before costs of 14.
- Quantile sizing lost everything in April 2026 when RAVE rose 80-fold: a model that never saw such a move sizes for the
  ones it saw.
- `pooled` (TG-68) asks whether the positioning result holds beyond BTC and ETH: one model over all L1, L2 and big coins
  (260, `metrics` above fetches their data), 8 trials. It does not, or not clearly: a linear model gains from it (-0.24 to
  0.23 for direction), XGBoost loses (1.00 to 0.82), and each Sharpe has an error of 0.4. Ranking the coins every four
  hours makes 1.1 before costs with XGBoost and loses it all to fees (75% a year).
- `context` needs `ROOT/outside/` (`outside.py`: DefiLlama, U.S. Treasury, New York Fed, Federal Reserve Board, Wikimedia;
  personal use, do not republish). The runs above, and those of `combos` below, had FRED's series in the block `macro`, VIX,
  Nasdaq and oil among them, which FRED's terms do not allow. The 1,876 trials that read it were trained again on 2026-12-27 on the
  official sources, without VIX, Nasdaq and oil (TG-73, run folders `*-tg73`), and **no conclusion changes**: the best daily
  combination goes from 1.04 to 1.09 (another one: it made 0.71 before), the median from 0.11 to 0.15, and the outside world still adds nothing (0.00 +/- 0.12).
  One trial alone says little: a small update of the release calendar (one wrong date of 2020 out, those of 2027 in) moved one from 0.80 to 0.66.
  Run `combos` again with another `--out`: its old files count as finished, whatever data they were trained on.

### Every combination at once (`pradolab/xs/learned/combos/`, TG-70)

4,290 XGBoost trials from 3,774 models, all listed before the first run, to ask which kind of input helps rather than which
model won:
- `daily` (3,306 trials): every mixture of nine blocks of inputs x two questions (which coins, which direction) x 1, 7 or 28
  days; then tree depth, number of trees, loss and training window; then other ways to trade the same forecast.
- `meta` (480): meta-labels for each of 24 rules with each block of inputs, to size its bets or to veto them.
- `hourly` (504): every mixture of six blocks for the L1, L2 and big coins, 4 to 72 hours ahead.

```bash
python -m pradolab.xs combos --root E:\tgdata --device cuda --workers 3   # goes on where it stopped; about 6 hours here
```

- **Nothing survives.** Together with the 269 trials from before and the 39 of TG-71 (4,598 in all) the best one is still
  `ml_sector` ridge at 1.42: SPA 43%, Reality Check 23%, Deflated Sharpe 30%, PBO 38%. The best combination makes 1.24
  (hourly, below). The Reality Check compares raw means, so one wild trial (`carry` sized by a model on all inputs, 446%
  volatility a year) set it: in the later count of 5,511 trials it falls from 23% to 7.8% without that one. Read the SPA.
- **Yesterday's winner is not tomorrow's.** The best 5% of the trials in the first half of the years had a Sharpe of 1.19
  there and 0.21 in the second half, all trials 0.25. An account that every 91 days moved to the best trial so far made 0.08;
  one that held the best 5% so far 0.41, about the same as holding all of them (0.31, each +/- 0.4).
- **Which inputs help a daily model:** the votes of the 24 textbook rules, +0.17 +/- 0.04 on the Sharpe over 1,530 pairs of
  trials with and without them. Volume and past prices may add 0.07 (+/- 0.04); sectors, sessions, risk, the outside world,
  funding and positioning add nothing that can be told from zero. This was read after nine blocks were tried on one history.
- The longer horizons do better when ranking coins (0.04 for a day, 0.40 for a week, 0.51 for four weeks on average): fewer
  trades, lower costs. Forecasting each coin's direction from daily bars makes nothing at a week or longer.
- Tree depth, number of trees and training on two years instead of all of them hardly matter.
- **Meta-labeling** lifts the average rule by 0.14 (veto) to 0.18 (size), mostly bad rules that become less bad. Not a clean
  comparison: those books also close every bet after 7 days and hold nothing before their first model. The best is 0.95.
- **Hourly:** the direction books average 0.6 at 12 to 72 hours, and the best, 1.24, falls 53% at its worst and pays 35% a
  year in fees. The ranking books lose at every horizon.
- These models and `learned/stack.py` learned from the votes `ewmac` and `kaufman_kama` had before TG-71 corrected them. Of these
  only the 1,008 daily mixtures with both the votes and the block `macro` were trained again (TG-73); the votes still add 0.17.

### Bullish, neutral, bearish: does knowing the regime pay? (`pradolab/xs/phases.py`, TG-74)

Eleven detectors say every day, from what was known at that close, which regime the market is in: a 60-day return, Weinstein's
stages (three or four of them, also per coin), the same with market breadth, bull and bear markets after Lunde and Timmermann,
two statistical jump models, an XGBoost nowcast, and two that say calm or wild (volatility; the price impact of a dollar,
Kyle's lambda). `phases.hindsight` dates the regimes afterwards: it describes and measures, no trade may use it. All 599 trials
below were listed before the first run.

```bash
python -m pradolab.xs classics --root E:\tgdata --only phased                          # 27 rules, another book per regime
python -m pradolab.xs combos --root E:\tgdata --only regimes --device cuda --out RUN    # 552 models, 75 minutes here
python -m pradolab.xs combos --root E:\tgdata --only controls --device cuda --out CTRL  # 432 controls, not trials
python -m pradolab.xs.learned.combos.regimes RUN CTRL                                   # the comparison
python -m pradolab.xs phases RUN_DIR --root E:\tgdata --out DIR                         # any saved run split by regime
```

- **A model per regime is no better than one model for all.** Change of the yearly Sharpe against one model that knows of no
  regime, averaged over 12 cases (two sets of inputs x which coin or which direction x 1, 7 or 28 days):

  | how the regime is used | 11 real detectors | regime known without delay | the same, 13 days late |
  |---|---|---|---|
  | as one more input | +0.01 +/- 0.03 | +0.96 +/- 0.18 | +0.23 +/- 0.10 |
  | a model of its own for each | -0.09 +/- 0.09 | +0.79 +/- 0.24 | +0.26 +/- 0.19 |
  | all days, other regimes at half weight | -0.00 +/- 0.04 | +0.35 +/- 0.07 | +0.09 +/- 0.05 |
  | one model, then a correction per regime | +0.01 +/- 0.04 | +0.69 +/- 0.15 | +0.19 +/- 0.10 |

  The last two columns are not tradable. They say that regimes matter a lot and that seeing them in time is the hard part.
- **Splitting the data has a price.** On two of the cases the same models were trained on 42 random regimes: a model for each cost
  0.32 of the Sharpe, on the seven real detectors 0.24. No detector was above 95% of the random regimes, in any of the four ways.
- **Detectors are late.** They agree with the dates set afterwards on 35% to 59% of the days and see a turn 13 to 80 days after it
  (median; a phase that ends unnoticed counts as endless).
- **Rules:** the best of the 27 makes 0.83 (SPA 50% among them). A 30-day trend that goes only long in bullish and only short in bearish
  markets makes 0.44 to 0.74 with the seven detectors, the same trend without a regime 0.69. A book that shorted the coins with the
  highest funding in neutral markets lost everything in April 2026: RAVE rose 66 times in a week.
- **Switching among the saved trials:** 20 accounts that hold the best trial so far of each regime; 13 of them do worse than the same account
  without a regime, the best 0.87 against 0.40 (p 0.09, the best of 20).
- **Trend rules earn in bullish markets** (30-day trend 1.22 +/- 0.32, 0.03 +/- 0.63 in bearish ones), but there have been only 9 bearish
  phases by that detector, and phases, not days, are the sample.
- **All 5,197 trials together** (the 4,598 before and these 599): the best is still `ml_sector` ridge at 1.42. SPA 50%, Reality Check
  23%, Deflated Sharpe 31%, PBO 42%. The best regime model makes 1.15 (Deflated Sharpe 13%). Nothing is established.

### Every market, and 30 ways to see a turn (`pradolab/xs/markets.py`, `turns.py`, `turning/`, TG-72, TG-76)

`markets.load` puts US stocks and five industries (since 1926), four Treasuries (1961), 14 currencies (1971), gold (2020) and, with
`with_coins`, the 11 coins listed since January 2020 into one daily panel of returns in excess of financing. The raw files (Ken French's
library, the Federal Reserve's curve and H.10, Binance's PAXGUSDT) lie in `ROOT/markets/raw`; nothing downloads them.
What is not exact is listed at the top of the module: currencies lack the interest difference, oil, silver and copper are missing.

`turns` judges a detector by what it makes of a turn: the share of a bull or bear phase it catches, its delay, its false alarms, and the
Sharpe ratio after costs. It has to beat the simplest rule known to work, long after a year of gains and short after a year of
losses. The list of methods, their settings and what counts as a pass were fixed before the first run. Each module in `turning/` holds a
family: `known` (TG-74), `alarms` (CUSUM and explosive starts), `states` (hidden states), `trends`, `macro` (the yield curve and
market-wide stress) and `learned` (XGBoost).

```bash
python -m pradolab.xs.turning --root E:\tgdata --coins E:\tgdata\xs\panel-2020-01-01-2026-12-15-top50-map1.npz   # about an hour of CPU the first time
```

| method | net Sharpe | delay, days | sign changes a year |
|---|---|---|---|
| last 12 months (the yardstick) | 0.71 | 108 | 5 |
| `pooled`: one XGBoost for all markets | 0.82 | 36 | 19 |
| `pooled_own`: one per kind of market, own closes only | 0.80 | 40 | 19 |
| `fastslow`: Goulding, Harvey & Mazzoleni 2023 | 0.79 | 47 | 2 |
| `forward`: Engstrom & Sharpe 2018, stocks only | 0.77 | never, by the median | 0.3 |
| `cusum1`, `cusum3`: one false alarm a year, one in three | 0.72, 0.75 | 38, 78 | 18, 12 |
| `shu_ml`: Shu, Yu & Mulvey 2024 | 0.66 | 22 | 9 |
| always long | 0.59 | never, by the median | 0 |
| `hmm`, `jump_cv`, `dueker` | 0.49, 0.48, 0.39 | 27, 56, 27 | 5, 2, 6 |

- **Nothing passes.** The chance that the best of 30 methods without any edge looks as good as `pooled` is 54%; alone it has p = 0.09. Counting
  the 5,197 trials before would only raise the bar.
- **What `pooled` adds is old.** Against the yardstick: 0.80 to 0.66 before 1945 and 1.20 to 0.90 in 1971–1984, but 0.30 to 0.57 in 2000–2009,
  0.79 to 0.65 in the 2010s and 0.30 to 0.54 since 2020. Two other seeds give the same 0.82; at double costs it makes 0.73 against 0.68.
- **Quicker is possible, but it has not paid.** Many methods halve the delay, and none earns more than luck can explain. In theory, with a yearly
  Sharpe of +2 before a turn and -2 after it, 63 days pass before the drift is as large as one standard deviation of luck.
- **Markets that move apart are worth more than a better detector.** The twelve-month rule since 2021: 0.37 on coins, 0.23 on the other
  markets, 0.41 on both at equal risk (correlation 0.06). Six years leave an error of about 0.4 on each.
- Where the panel has the paper's market, its numbers were checked. Sharpe, paper and ours: `fastslow` 0.52 and 0.52, `month1` 0.51 and 0.50,
  `forward` 0.32 and 0.28, `highrate` 0.165 and 0.144 (monthly). Not matched: `shu_ml` on stocks (0.79 and 0.63), `jump_cv` changes sides
  more often than published, `explosive` finds bitcoin's 2020 start three days late.

#### Is the 12-month trend there at all? (`research/trend_there.py`, TG-95)

After Huang, Li, Wang and Zhou (2020), of which only the abstract and the appendix could be opened. Same 36 markets, five trials fixed in advance, none beats the yardstick:

| net Sharpe | 1926-2026 | 1985-2015 | 2016-2026 |
|---|---|---|---|
| sign of the last 12 months (the yardstick) | 0.71 | 0.82 | 0.30 |
| sign of the mean of all the past | 0.65 | 0.94 | 0.69 |
| always long | 0.59 | | 0.55 |

- Made-up histories with the same means and volatilities but no trend give the yardstick 0.32 on average and never 0.71 (300 draws, p 0.003). Over the century the
  trend is there, and a bit under half of the 0.71 is only that markets rise. Since 1985 it is not shown at 5% (p 0.06).
- The 12-month rule is not proven better than the mean of all the past (Ledoit-Wolf p 0.59) or than being long (p 0.33).
- Separate thresholds for entering and leaving make 0.71 to 0.74: costs take only 0.02 of this rule's Sharpe, there is nothing to save.
- The number is flattered: 1 to 2 bps a side for stock indices of the 1920s that nobody could trade.

#### Stops, four states and one trend number for coins (`research/stop_loss.py`, `four_states.py`, `coin_trend.py`, TG-95)

Three papers, their trials and pass rules written down before the first run, everything after costs and filled at the next price.

**When does a stop-loss pay?** Lo and Remorov (2017): only where returns follow themselves by more than 1.25 x (mean + cost) / volatility. On the 12-month trend
of the 36 markets (Sharpe 0.71):

| Out of a position after a loss of | Sharpe | gain | p (Holm, 6) | gain since 1990 |
|---|---|---|---|---|
| 0.75 volatilities in a day | 0.47 | -0.23 | 0.003 | -0.45 |
| 1.67 volatilities in ten days | 0.80 | +0.09 | 0.046 | -0.01 |
| 2.4 volatilities in ten days | 0.76 | +0.06 | 0.023 | +0.01 |

- The two slow stops pass alone; the three together do not (-0.03, p 0.32), and nothing is left of the gain since 1990. No live rule gets one.
- Filled at the close that sets it off, which nobody gets, the daily stop gains 0.58 instead of losing 0.23. A backtest that fills there shows the opposite of the truth.
- The formula works: what it predicts for the 36 markets correlates 0.91 with what happened. Only 3 of 126 coins have dollar bars that follow themselves enough.
- The losing barrier of our dollar bar models stays where it is: half as wide -0.11 Sharpe, twice as wide -0.05, none -0.10 (coins, means of 4 models, none beyond luck).

**Bear, rally, correction, bull.** The four-state model of Maheu, McCurdy and Song (2012), fitted on the past only and read by the filter, makes 0.52 as a
regime, 0.60 as a forecast and 0.71 mixed with the trend: none of the three passes among now 33 methods. The states see volatility, not direction: US stocks earned
more in the week after a bear week than after a bull one. For risk they are no better than the plain average of past volatility.

**One trend number per coin.** Fieberg and others (2025) join 28 price and volume indicators by an elastic net. On our 47 coins a week from 2021: Sharpe 0.47
(equal weights) and 0.87 (by dollars) against -0.09 and 0.04 for plain 21-day momentum, mean gain +0.67 over four pairs, p 0.22: not passed. One alpha over
market, size and momentum passes the rule (t 2.59), and we do not trust it: t is 0.47 before 2026, and -1.67 to 2.77 on the other six days of the week. The paper
leaves out funding and cuts off the 1% most extreme returns with hindsight; on our coins that cut alone turns momentum from -1.15% to +1.66% a week.

### A model per coin, per sector, per market; and how much for each sector (`learned/combos/scope.py`, `sizing.py`, `world.py`, TG-81)

464 trials and 340 controls, all listed before the first run (settings and pass rules at the top of each module).

```bash
python -m pradolab.xs combos --root E:\tgdata --only scope --device cuda --out RUN      # also scope_controls, sizing, sizing_controls
python -m pradolab.xs.learned.combos.scope RUN CONTROLS                                 # the comparison; the same for sizing
python -m pradolab.xs.learned.combos.world train --root E:\tgdata --coins PANEL.npz --out RUN --device cuda
```

- **Nothing passes.** Counted with all trials on coins so far (5,511, those that had read FRED's data trained again), the best one is still
  `ml_sector` ridge at 1.42: SPA 50%, Reality Check 8%, Deflated Sharpe 30%, PBO 45%.
- **A model of its own does not pay for the data it loses.** Change of the yearly Sharpe against one model for all coins, 24 daily cases each:

  | who shares a model | real groups | p | groups that mean nothing (4 of the cases) | real, same cases |
  |---|---|---|---|---|
  | all coins, corrected per group that moves together | +0.04 +/- 0.05 | 0.45 | -0.07 | +0.00 |
  | the coins that move together (10 groups) | +0.02 +/- 0.08 | 0.84 | -0.16 | -0.21 |
  | all coins, corrected per sector | -0.04 +/- 0.08 | 0.64 | -0.18 | -0.10 |
  | all coins, corrected per coin | -0.05 +/- 0.04 | 0.18 | +0.03 | -0.05 |
  | every coin alone | -0.09 +/- 0.07 | 0.18 | -0.03 | -0.06 |
  | every sector alone | -0.16 +/- 0.12 | 0.20 | -0.41 | -0.35 |

  Trees suffer more than the linear twin: a boosted model per sector costs 0.23, a linear one 0.09. Hourly models per coin: -0.06 +/- 0.08.
- The best trial is a linear model per group of coins that move together, all inputs, ranking for 7 days: 1.31, 1.15 at double costs. It is the
  second best of 5,511, with a Deflated Sharpe of 22%: what the best of many looks like.
- **How much for each sector:** nothing beats equal risk with a p-value under 5% after counting the 21 ways. Forecasting the volatility of each
  sector helps a little (linear, a week ahead: +0.11 +/- 0.05, p 0.04 alone, 0.88 after Holm; XGBoost +0.03 to +0.07). Forecasting which sector will do
  better does not (-0.16 to +0.08), and dropping the sectors that lost last month costs 0.20.
- **All markets since 1926** (stocks, bonds, currencies, gold, coins): the best of 150 models makes 0.63, twelve months of trend 0.71. A model per kind of
  market gains 0.03 +/- 0.01 over one for all (p 0.24 after Holm).

### Splitting the risk over all markets (`pradolab/xs/portfolio.py`, TG-77, TG-82, TG-91)

Which rule should divide capital between stocks, Treasuries, currencies, gold and coins? Two books give the direction (`hold`: long what pays
a premium; `trend`: the sign of the last twelve months) and 26 rules only divide the risk: four plain ones and 22 from the literature, from
equal risk contribution and HRP to "enhanced" optimisation (EPO), least tail loss (CVaR), least drawdown (CDaR), two that look at the regime and
three that learn from the past. One setting each, monthly, traded at the next close, after costs, every book at 10% volatility. The list and the pass rule were written on the cards before their first run.

```bash
python -m pradolab.xs.portfolio --root E:\tgdata --coins E:\tgdata\xs\panel-2020-01-01-2026-12-15-top50-map1.npz
```

**No rule passed.** Stocks, bonds and currencies, June 1962 to October 2026, Sharpe ratio after costs:

| book | best plain rule | best of the 22 | p, counting all 22 |
|---|---|---|---|
| hold | 0.59 (inverse volatility) | 0.77 (Markowitz on the last year's mean) | .28 |
| trend | 0.78 (equal risk per kind) | 0.97 (the same) | .32 |

- `brake` came closest: the book with equal risk per kind, made smaller the further it is below its peak of the last year. Held: 0.74 against 0.59,
  a shallower worst fall (-38% against -53%) and every other condition met, but p is .22. In the trend book it loses (0.71 against 0.78).
- Least CVaR and least CDaR are no better than inverse volatility (0.57 and 0.59 held): long only, they end up in short bonds at the borrowing limit.
  Estimating them on past days like today (US stocks calm or not, moving with bonds or not) changes nothing (0.56; minimum variance 0.55 for 0.54).
- Learning adds nothing (TG-91). Next month's volatility forecast by one regression over all markets instead of last year's volatility: 0.59 for 0.59 held,
  0.78 for 0.78 with the trend (`har`, `kinds_har`). Weights fitted directly to the past return after costs (`learned`): 0.56 and 0.72, both below the plain
  rule, at seven and two times its turnover.
- US stocks and Treasuries since 2008, against the abstract of a 2026 preprint on 11 ETFs: 60/40 0.63 (0.62 there) and HRP 0.33 (0.37) agree,
  CVaR 0.33 (0.57) and equal risk contribution 0.82 (0.50) do not.
- Correlations without shrinkage and with shorts (`epo0`) ruin both books: 0.11 and 0.05.
- Gold and coins have data since 2020 only. That table is printed, but six years cannot decide anything.
- Checks: US stocks sized by last month's variance make 0.42 -> 0.52 (published 0.51). A 60/40 mix cut to 7% volatility over 11 days makes
  0.62 -> 0.73 in the years its paper studied and 0.48 -> 0.45 in 1962-2005, which it did not.
- `carry.py` (TG-78) rebuilds the Treasury carry of Koijen et al.: 1.08 in their years, but nearly all of it is the half-year bond.
  Without it 0.28, and below zero since 2012.

**A finer covariance does not beat our simple one on coins (TG-112).** `minvar` moves all correlations halfway to their mean (`half`). Ledoit and
Wolf's nonlinear shrinkage QIS (`pradolab/backtest/shrink.py`, equal to the authors' code to rounding) corrects every eigenvalue by itself. 32 trials
and the pass rule were on the card before the run: `python -m research.covariances E:\tgdata E:\tgdata\xs\runs\shrink-tg112`. Yearly volatility
that the minimum-variance portfolio then had, before costs; lower is better:

| | long only: half | linear (2004) | QIS | long and short: half | linear | QIS |
|---|---|---|---|---|---|---|
| 25 markets since 1973, 252 days | 1.84% | 1.84% | 1.84% | 1.54% | 1.30% | **1.25%** |
| 100 coins since 2021, 252 days | **57.3%** | 57.6% | 58.2% | **51.4%** | 53.5% | 51.6% |
| 100 coins, 120 days | **58.5%** | 59.9% | 60.5% | **56.9%** | 66.0% | 58.2% |
| 100 coins, 60 days | **58.7%** | 62.0% | 62.1% | **59.9%** | 65.7% | 60.7% |

- **Not passed.** QIS had to be calmer than both others in three of four cases. Long and short it is in one, the markets; long only in none. `half` stays.
- With shorts QIS beats linear shrinkage everywhere (three of four beyond luck), as its authors say. It does not beat `half`, whose guess that all
  coins move together about equally is nearly true. On 25 markets that guess is wrong, and there QIS is 19% calmer.
- No Sharpe ratio after costs is reliably better: of eight differences to `half` one has p .02, about what luck gives.
- Bitcoin alone had 57.7%. A long-only minimum-variance book of coins puts some 60% into one coin and is no calmer than that.
- When the true covariance is known (simulated), QIS wins with more days than instruments and not with fewer.

**One coin can empty an account; a limit on its share costs nothing (TG-113).** The rules open equal positions and let them drift until they trade
again, so a short that doubles keeps growing. On 26-29 December 2026 MAGMA rose 7.6-fold: 35 of the 101 paper accounts beyond 10% either way owed it most
of their result, and it cost `contrarian` 74 of the 100% it lost. `python -m research.coin_cap --root E:\tgdata --out E:\tgdata\xs\runs\cap-tg113` runs the
220 daily rules on coins since 2021 (before MAGMA) with 8 limits, looked at once a day; limits and pass rule were fixed before the run:

| | none | both sides 5% | 10% | 20% | shorts only 5% | 10% | 20% | closed after a loss of 2% | 5% |
|---|---|---|---|---|---|---|---|---|---|
| accounts emptied, of 220 | **10** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| rules with a day below -20% | 62 | 17 | 46 | 51 | 41 | 58 | 61 | 38 | 42 |
| mean change of Sharpe | | +0.02 | +0.01 | +0.01 | +0.04 | +0.02 | +0.01 | +0.05 | +0.03 |
| the same for the 210 that lived | | 0.00 | 0.00 | 0.00 | +0.02 | +0.01 | 0.00 | +0.02 | +0.01 |

- **It is insurance, not profit.** No change of Sharpe is beyond luck (smallest p 0.25). The pass rule asked for a Sharpe that is no lower and a smaller
  drawdown in both halves; only `loss 5%` met it, by a hair, the others missed by as little.
- The ten were emptied by two coins: MYX in September 2025 and RAVE in April 2026. So the 0 against 10 rests on two events, now three with MAGMA.
- Seen once a day a limit does not stop a jump within the day, and an exchange liquidates before -100%, which the lab does not show.
- The 25 other markets do not have the problem: positions are resized every day, and the worst week of one market cost 2.8% (1940), 1.2% in the last 36 years.
- The live accounts still run without a limit.

**Costs inside the optimisation (`research/cost_aware.py`, TG-96).** Hautsch and Voigt (2019) put the trading cost into the portfolio problem and find that it
does the work of shrinking the covariances. Four more rules (`markowitz` and `minvar`, quadratic and proportional charge), 26 in all: none passes. Against the
same rule without the charge the Sharpe ratio moves by -0.012 to +0.020. There is little to save: at 1 to 2 bps all costs together take 0.003 to 0.040. At the
50 bps of the paper our code shows its effect too (trend `markowitz` -0.56 without, +0.30 with), and there plain 1/N beats them all.

**Learned mixes and learned shrinkage (`research/currency_mix.py`, `research/learned_shrinkage.py`, TG-96).** Barroso and Santa-Clara (2015) learn how much carry, momentum and
value to hold in currencies. On our five currency books since 1998 learned weights make 0.46, the equal mix 0.69 (difference p 0.01): before 1998 the past favoured
momentum, afterwards carry. De Nard and Kostovic (2026) learn how far to shrink the covariances from the state of the market; only the abstract could be read, so
this tests the idea. No gain for the portfolios of the bench (0.55 to 0.56 held against 0.59, 0.81 to 0.84 with the trend against 0.78, p over 0.9 among 28 rules), and the state of the market adds
nothing: the share that was best so far does as well. Worth knowing: on 25 markets with shorts allowed our `half` shrinks far too much (volatility 1.54% a year
against 1.24% without any); long only, as we use it, it makes no difference.

### Positions, currencies and mood: free official data (`fundamentals.py`, `cot.py`, `value.py`, TG-78)

`fundamentals.py` downloads 47 files (101 MB) from the CFTC, BIS, World Bank, Bank of Canada, Federal Reserve and Philadelphia Fed and two uncertainty
indices, one file at a time and slowly. 20 rules use them, one setting each, frozen in `ROOT/fundamentals/plan-*.md` before the first run.
Every number counts only from the day it was out.

```bash
python -m pradolab.xs.fundamentals --root E:\tgdata
python -m pradolab.xs.cot --root E:\tgdata --coins PANEL.npz      # who is long and who is short in the futures: 9 rules
python -m pradolab.xs.value --root E:\tgdata                      # interest, real exchange rates, commodities, mood: 11 rules
```

- **Positions forecast nothing here.** The best of nine makes 0.24, the median -0.02. As the New York Fed published, speculators' positions and
  the exchange rate move together in the same week (67% to 76% of the weeks) and say nothing about the next one (47% to 52%). The markets this
  literature is about, oil, metals and grains, are in the files, but we have no price history for them.
- **Three currency rules pass** the conditions set before the run, also when all 20 are counted together:

  | rule | net Sharpe | of it spot only | p, counting all 20 | since 2010, p |
  |---|---|---|---|---|
  | `fx_cvm`: interest, cheapness and momentum, a third each (1973) | 0.60 | -0.12 | .002 | 0.46, .46 |
  | `fx_ratechange`: currencies whose central bank raised most in 12 months (1973) | 0.55 | 0.37 | .003 | 0.57, .18 |
  | `all`: the mean of seven books (1971) | 0.59 | 0.21 | .021 | 0.35 |

- **What that is worth.** All of `fx_cvm` is interest, and we have central bank rates, not the forward rates a trader gets: half a point a year worse on
  each side costs 0.13 to 0.19 of the Sharpe. `fx_ratechange` earns two thirds of its return on the exchange rate itself, so it leans on that least.
  Neither can be told from luck on the years since 2010 alone. Both lift the twelve-month trend rule a little (0.96 to 1.02 and 1.08).
- Switching between stocks and bonds on policy uncertainty or geopolitical risk lost in all four parts (-0.31, -0.35). Between stocks and gold, the claim of a
  2026 paper, six years of gold cannot decide it: 0.78 against 0.65 for stocks, with an error of 0.41.
- Carry after costs, 1983 to 2009: 0.66, against 0.54 published on 37 currencies with real forward prices. Ours is probably flattered.

### Joining the data: ten strategies (`pradolab/xs/blends.py`, TG-83)

Does joining several kinds of data pay more than each of them alone? 21 sources and 5 kinds of market make 7,700 combinations of two or three.
Those without a claim about the market, without enough common history, or built on a source that had already failed alone were struck out, which
left 590. Ten were picked by mechanism, one setting each, and written with the pass rule in `ROOT/blends/plan.md` before the first run.
`mix` is the mean of the ten books.

```bash
python -m pradolab.xs.blends --root E:\tgdata --coins E:\tgdata\xs\panel-2020-01-01-2026-12-15-top50-map1.npz
```

Sharpe ratio after costs. A strategy passes if the luck test over all trials (these, their first version, and the 20 of TG-78) gives p < .05, three of
four parts are above zero, it survives double costs, it improves the trend rule, and it beats its best single ingredient:

| strategy | from | Sharpe | best ingredient alone | since 2010 | |
|---|---|---|---|---|---|
| `mix` | 1927 | 1.03 | 0.79 (`trend_carry`) | 0.86 | passed |
| `trend_carry`: the trend where the interest agrees | 1962 | 1.00 | 0.82 (carry) | 0.45 | passed |
| `commodity`: raw materials up: their exporters, industry, short bonds | 1973 | 0.85 | 0.67 (bond) | 0.43 | passed |
| `everywhere`: value, momentum and carry in every market | 1927 | 0.43 | 0.37 (momentum) | -0.05 | passed, dead since 2010 |
| `macro`: votes of jobs, inflation, rates, dollar and stocks | 1965 | 0.56 | 0.57 (rates) | 0.03 | |
| `fx_brake`: five currency books, smaller under stress | 1973 | 0.49 | 0.78 (no brake) | 0.63 | |
| `coins_calm`: coin trend without the crowded ones | 2020 | 0.06 | 0.07 (trend) | 0.06 | |
| `coins_world`: coins by dollar, yields and stocks | 2020 | -0.66 | 0.41 (stocks) | -0.66 | |
| `stock_votes`: five votes on how much US stocks, gain over holding | 1978 | +0.06 | +0.07 (credit) | -0.07 | |
| `hedge`: bonds or trend beside stocks, gain over always bonds | 1972 | +0.27 | +0.28 (trend) | -0.04 | |
| `model`: every market and every source in one XGBoost, refitted each January | 1973 | 0.81 | 1.06 (ridge regression) | 0.47 | |

- **The model lost to a straight line.** A ridge regression on the same table makes 1.06 (0.69 since 2010), the trees 0.81: 0.24 less, with an error of 0.14. The
  model meets every other condition, but its trees add nothing to a plain sum of the same columns.
- **The gain comes from putting unlike things side by side, not from conditions between them.** Trend and carry half and half make 1.02, the same as holding
  the trend only where carry agrees (1.00). The brake on currencies and three macro votes on coins did harm.
- For comparison, the twelve-month trend rule alone makes 0.68 since 1927, 0.86 since 1962, 0.96 since 1973 and 0.55 since 2010.
- **These are candidates, not proof.** Trend, carry and the currency books were already known to work on this history. Beating the best ingredient by 0.18 to 0.24
  has an error of 0.12 to 0.14. On the years since 2010 alone, `trend_carry` and `commodity` cannot be told from luck (p .30), nor can `model`
  (p .11); `mix` can (p .02).
- A month later, `mix` and `trend_carry` still make 0.83 and `commodity` 0.58. Without the interest on currencies: 0.80, 0.60 and 0.78.
- Two faults showed in the first run and are logged in the plan. Short coins resized once a month grew while they lost: XRP in November 2024 cost
  `coins_world` 165% of its account in one day. Positions now return to size every five days. And `reality_check` read the zeros before a short trial's start as
  data, took blocks of four years and gave everything p = .3; `blends.luck` takes the block length from each trial's own life.
- A third fault was found on 27 December while putting the rules live (TG-86): they read the funding of the 24 hours after the decision. Without it
  `coins_calm` falls from 0.18 to 0.06; nothing else moves by more than 0.02 and the same four pass. The table shows the corrected run.

### Trading a US release (`pradolab/xs/release.py`, `newsbooks.py`, TG-67)

What was published against what was expected, for US CPI, payrolls, PCE and GDP. Hotter than expected (z-scores of the
release's series, averaged; at least one usual miss) sells BTC and ETH, softer buys them.

**How fast it has to be.** 250 releases since 2020 on real trades: the move from the moment of the order to five minutes
after the release, in basis points per usual miss. A round trip costs about 14.

| Seconds after the release | 0 | 2 | 5 | 10 | 30 | 60 |
|---|---|---|---|---|---|---|
| BTC | -27 | -23 | -18 | -13 | -7 | -1 |
| ETH | -39 | -36 | -28 | -21 | -10 | -5 |

- Rules (8 trials): reading the number within 5 seconds makes Sharpe 0.60 (held 5 minutes) and 0.48 (an hour), about +40 bp
  a trade before costs; 60 seconds late -1.01 and -0.04. Fading small surprises loses.
- XGBoost over everything known at the release (`learned/release.py`, 6 trials): 0.85 after 5 seconds, 0.31 after 60. After
  60 seconds it does as well without the number (0.35).
- Over these 14 trials alone the SPA p-value is 9%: not proof, and all of it assumes a source that answers in 5 seconds.
- A long and a short opened a minute before the release, one of them closed at the news (12 variants, not in the lab's
  count): closing the wrong leg by the number earns what entering one side at that moment earns, minus about 14 bp for
  opening the pair (25 seconds late: -12 bp a trade). Resting stops of 10 to 40 bp instead, which need no reading, lose 25
  to 34 bp; at 10 bp both are hit within five minutes in 54% of the releases.

**How fast the sources are** (`pradolab/macro/live.py`; every answer is logged in `ROOT/macro/readings.jsonl`). First live
measurement, PCE and GDP on 2026-12-23: we read bea.gov after 25 and 32 seconds, news desks on Bluesky after 35 seconds to
4 minutes, FRED after 13 minutes. Too late for the table above, but most of bea.gov's delay was its cache, not its speed:

- Its pages (and "not found") are kept for 60 seconds, so for a minute we could be shown the page from before the release.
  The PCE page was in fact written 7 seconds after 08:30, and the RSS file, which is not cached, had GDP after 7 seconds.
- Since then PCE is asked under a fresh address each time, GDP is read from the RSS file, and every source is asked once a
  second over three connections that take turns, so one hanging answer holds up nothing. In a rehearsal on the real sites
  every source was read within a second of the pretended release. So 7 to 8 seconds is the floor for bea.gov if it
  publishes as it did that day; not seen live yet, and still later than the 5 seconds that paid.
- CPI and payrolls, the releases that move the market most, come from the BLS API, which is not cached. Its speed is
  unknown until we measure the first release of January 2027. Without a key it may be asked 25 times a day, so only at a
  dozen moments; with a key (data.bls.gov/registrationEngine, 500 a day, renewed every year) as `BLS_API_KEY=...` in the
  git-ignored `.env` it is asked once a second as well.
- Paid feeds do not start earlier for these releases: since 2020 the agencies no longer give the figures to news desks in a
  lock-up beforehand, so everybody waits for the same servers. The one seller with a public log of its own
  (fxmacrodata.com, 50 USD a month) shows 6 seconds for payrolls on 2026-12-04, 8 for PCE and 19 for GDP on 2026-12-23,
  and 88 for CPI on 2026-12-10. Faster claims came without a log (looked up on 2026-12-24).

**Paper accounts.** `books run` also trades two accounts of 10,000 USDT, `news_60m` and `news_5m` (the rule above, closed
after an hour or five minutes): read the source, fetch the order book after the decision, trade as a taker. From the figure
to the book takes about 0.5 seconds from this PC. The model is not on paper: its 5 seconds are not reachable with these
sources. The Fed's decisions are not traded either: no free source that may be stored says what was expected.

### Bars instead of the clock (`pradolab/xs/sampled.py`, `barkinds.py`, `limits.py`, `research/bars.py`, `research/queue_fill.py`, TG-85, TG-90, TG-108, TG-111)

The same models once on dollar bars (about 25 a day for each instrument) and once on hourly bars of the very same trades: 404
instruments, 251 of them stocks, metals, energy and FX; 46 trials fixed before the first run; 2021 to December 2026, a refit every
91 days, 7 bps a side, funding, filled at the next fine bar. `python -m research.bars E:\tgdata\xs\runs\bars-tg85 bars=time`.

**Dollar bars are the better-behaved data, and they earn no more.** Coins, 21 pairs of twins:

| | Dollar bars | Hourly bars |
|---|---|---|
| Kurtosis of a bar's return (median of 125 instruments; normal: 3) | 19 | 31 |
| Autocorrelation of the returns | -0.005 | -0.024 |
| AUC of the direction, XGBoost for all | 0.536 | 0.527 |
| Sharpe after costs, XGBoost for all, all inputs | 1.21 | 1.04 |
| Sharpe after costs, XGBoost for all, without the positioning data | 1.06 | 1.53 |
| Better than its twin | 10 of 21 | 11 of 21 |

- Mean difference of the Sharpe ratios: -0.05 after costs, 0.00 before. One difference survives a false discovery rate of 10%, and it
  speaks against dollar bars: the plain moving-average rule, -0.64 against 0.43.
- The AUC is higher in all 11 pairs, but the two are not the same exam: dollar bars put more rows into wild days, and their label
  spans another time.
- Other markets have a year of trades: 14 pairs, 5 better, nothing beyond luck; most of these models lose after costs.
- CUSUM-picked rows are no better than hourly ones either (4 pairs).

**None of the 46 is ready for an account.** The best, XGBoost sizing the bets of a mean-reversion rule on dollar bars, shows a Sharpe of
1.78, but a deflated one of 0.80 (0.95 is the bar), 1% of the capital invested, and 19% of its profit from one day, the crash of
10 October 2025, at an assumed 2 bps of slippage that is not realistic there. The XGBoost of all coins falls from 1.21 to 0.56 at
15 bps a side and to 0.16 at 20. The instruments were chosen by their size over their whole life, so every level here is flattered;
the difference between twins is not.

**The other ways to cut the same trades do not help either (TG-90).** One model, XGBoost for all with all inputs, on twelve kinds of bars
of about 25 a day: 302 instruments, 94 of them coins, the same costs and fills.
`python -m research.bars E:\tgdata\xs\runs\bars-tg90-kinds bars=dollar`. Coins, Sharpe after costs:

| Bars | Sharpe | p against dollar | | Bars | Sharpe | p against dollar |
|---|---|---|---|---|---|---|
| hourly | 1.33 | 0.83 | | volume imbalance | 1.09 | 0.31 |
| dollar | 1.27 | | | volume | 1.05 | 0.20 |
| tick imbalance | 1.25 | 0.92 | | range | 0.88 | 0.10 |
| tick | 1.24 | 0.85 | | tick run | 0.84 | 0.020 |
| dollar imbalance | 1.20 | 0.71 | | dollar run | 0.83 | 0.008 |
| volume run | 1.19 | 0.63 | | CUSUM | 0.66 | 0.006 |

- Only hourly bars are above dollar bars, within luck. Tick runs, dollar runs and CUSUM are worse, also after a false discovery rate of 10%.
- That is not all the kind's doing: the kinds that came out with more bars did worse (rank correlation -0.80, 4.0 to 5.4 million bars), and
  25 of more bars are a shorter bet.
- Which kind was best so far says nothing about which is best next (PBO 0.53). The deflated Sharpe of 0.99 counts these 12 trials alone,
  not the thousands before them; 2022 and 2023 earned almost nothing, and ten days made 38% to 54% of the profit of the best eight.
- At 15 bps a side the hourly model keeps 0.72 and the dollar one 0.63; at 23 to 24 bps nothing is left.
- Other markets, 342 days: nothing beyond luck.
- Two papers have range and CUSUM bars win. With slippage, funding and a fill after the signal they come last here.

**Smaller bars see more and earn less (TG-90).** The same model on dollar bars of 25, 100, 200 and 500 a day, for the 30 coins and 10
other instruments with the most traded dollars. `python -m research.bars E:\tgdata\xs\runs\bars-tg90-sizes per_day=25 horizon=25`. Coins:

| Bars a day | Label over | Sharpe before costs | after 7 bps a side | Costs a year | AUC |
|---|---|---|---|---|---|
| 25 | 1 day | 1.87 | **1.31** | 30% | 0.537 |
| 100 | 6 hours | 2.42 | -0.05 | 115% | 0.538 |
| 200 | 3 hours | 3.20 | -0.76 | 168% | 0.539 |
| 500 | 1.2 hours | 3.48 | -1.21 | 164% | 0.539 |
| 100 | 1 day | 1.46 | 0.86 | 33% | 0.542 |
| 200 | 1 day | 1.61 | 1.00 | 34% | 0.545 |
| 500 | 1 day | 1.51 | 0.90 | 34% | 0.545 |

- Shorter bets: the forecast is worth more before costs, and the costs take all of it. They break even at 5 to 7 bps a side; a market order
  costs 7. Part of the gain before costs may be the bounce between bid and ask, which nobody can earn; not measured.
- The same bet of a day from more rows: a little more AUC, not more money. Neighbouring rows share most of their label.
- 25 a day is the best of the seven in every split (PBO 0.00), but its deflated Sharpe is 0.46 here and 0.99 among the twelve kinds: the
  same model, judged by how far apart the trials beside it lie. Neither number is a licence to trade.
- Other markets, 342 days: nothing beyond luck.

**Whether limit orders help depends on the fill rule, and smaller bars earn no more either way (TG-108).** The same forecasts and signals, market order (7 bps)
against a resting one (maker, 2 bps). The order rests at the close of the fine bar after the signal and counts as filled only once the price
trades at least 1 bp beyond it. An entry that waited in vain is dropped, an exit goes to the market. Twelve trials fixed before the run.
`python -m pradolab.xs.limits --root E:\tgdata --out E:\tgdata\xs\runs\limits-tg108`, then `python -m research.bars <out> order=market wait=0`
(its columns at 10, 15 and 20 bps hold for market orders only). Coins, orders that wait one bar:

| Bars a day | Market | Limit | Limit, before costs | Limit since 2025 | Gone if a side costs more by | Entries filled | Filled made | Missed would have made |
|---|---|---|---|---|---|---|---|---|
| 25 | 1.27 | **1.51** | 1.68 | 1.80 | 18.8 bps | 98% | 20 bps | 116 bps |
| 100 | 0.02 | 1.08 | 1.82 | 0.09 | 3.0 bps | 97% | 5 bps | 72 bps |
| 200 | -1.08 | 0.73 | 2.02 | -1.31 | 1.2 bps | 96% | 4 bps | 52 bps |
| 500 (40 largest) | -1.21 | 0.85 | 2.28 | 0.45 | 1.2 bps | 94% | 4 bps | 38 bps |

- Under this rule better than the market order in all 16 pairs, 14 of them beyond luck at 5%. Of the 5 bps the order saves, 2 go to the bets that ran away
  and to fills just before the price went on against them. A backtest that fills every order at the maker's fee would not show that.
- The random-side control says the same: before costs it earns nothing with market orders and loses with resting ones (-0.3 at 25 a day,
  -2.1 at 100, -3.8 at 200). The simulation gives resting orders nothing for free.
- 25 a day stays. The others live on 1 to 3 bps, which one tick of a small coin can take, and at 100 and 200 nothing was left since 2025.
- Waiting five bars instead of one changes nothing (p 0.86 at 25 a day).
- Not proven: the deflated Sharpe of the best is 0.49 with these twelve alone. Ten days made 39% of its profit; without 3 February and
  10 October 2025 its Sharpe is 1.40.
- **The rule decides.** The same forecasts, filled only once the price trades 5 or 10 bps beyond (`python -m research.limits_fill`, coins):

  | Filled at | 25 a day: Sharpe | entries filled | 100 a day: Sharpe | entries filled |
  |---|---|---|---|---|
  | market order | 1.27 | all | 0.02 | all |
  | 1 bp beyond | 1.51 | 98% | 1.08 | 97% |
  | 5 bps beyond | 1.22 | 95% | -0.30 | 90% |
  | 10 bps beyond | 0.87 | 90% | -1.85 | 82% |

  At about 4 bps the gain is gone. Few more orders are missed, but each of them would have made about 100 bps. Trades alone cannot say
  which rule is right; the order book can, see below.
- Other markets, 342 days: better than with market orders, nothing beyond luck.

**The right rule is about 2 bps, not 5 (TG-111).** 54,926 orders placed on paper into our own order book record, 20 instruments, 26 to 28
December 2026: a buy and a sell at the last price, 500 times a day. An order gets its turn once those who stood before it at that price
have traded or left. `python -m research.queue_fill E:\tgdata 2026-12-26,2026-12-27,2026-12-28 E:\tgdata\xs\runs\queue-tg111`

| Entry and exit together, bps | waits 1/25 of a day | 1/100 | 1/500 | filled (1/25) |
|---|---|---|---|---|
| market order, as in the backtests | 14 | 14 | 14 | all |
| market order, with the slippage seen here | 11.0 | 11.0 | 11.0 | all |
| **limit order, by its place in the queue** | **7.9** | **8.2** | **8.3** | 98% |
| limit, rule of 1 bp beyond | 6.8 | 7.2 | 7.1 | 95% |
| limit, rule of 2 bps beyond | 8.4 | 8.8 | 8.5 | 93% |
| limit, rule of 5 bps beyond | 13.2 | 12.9 | 11.1 | 84% |

- The rule of 1 bp was too kind by about 0.55 bps a side. With that added, the coins' Sharpe ratios above become 1.47 at 25 bars a day, 0.90
  at 100, 0.39 at 200 and 0.45 at 500. The order of the four stays, and so does 25 a day.
- Half of the orders pay the taker's fee: at the last price one side of the two always stands on the other's quote. An order that joins its
  own side's best price would not. Not tried.
- The market order was judged too harshly here as well: its slippage was 0.5 bps, the backtests take 2. So on these 20 the limit order is
  about 1.5 bps a side better, not 3.
- By day the queue costs 7.6 to 8.2 bps, by instrument mostly 7.4 to 9. An event-by-event walk written apart gives the same fill for 1,000
  of 1,000 orders.
- Only the 20 most traded instruments, three days between holidays, random sides instead of the model's (its forecasts end before the
  record begins), a small order, 0 to 0.5 s on the way. Small coins have coarser prices and thinner books: not known.

#### A strict entry and a loose exit (`research/hold_spread.py`, TG-93)

Novy-Marx and Velikov (2016) save 42% of the costs of 23 stock sorts by entering on a strong signal and leaving only on a much weaker one. On our dollar bar models
(25 and 175 bars ahead, XGBoost and the line, their three widths, 12 pairs fixed in advance) it fails: mean Sharpe -0.15 (95%: -0.42 to +0.12, p 0.28), -0.54 at
double costs. Against one plain threshold the idea works as in the paper (a third to 60% fewer trades), but today's rule holds to a barrier and trades less than
that already. The best pair, in at the strongest 10% and out when the forecast changes sides, makes 1.30 against 1.01 (p 0.15 alone); going in on strong
forecasts with today's exit gains as much, so what helps, if anything, is the choice of forecasts. That is a new test, not a result.

#### Costs known while learning (`research/cost_taught.py`, TG-94)

Jensen, Kelly, Malamud and Pedersen (RFS 2026) let the model put out the position and fit it to return minus cost minus risk, instead of subtracting the cost
from a finished forecast: Sharpe 1.33 against 0.81 after costs, 1981-2020, with price impact as the only cost. On our dollar bar models (XGBoost, 25 and 175
bars ahead, three ways, 6 pairs fixed in advance, coins from 2021) **it fails**: mean gain +0.15 Sharpe (95%: -0.10 to +0.39, p 0.21).

| coins, after costs (before) | 25 bars | 175 bars |
|---|---|---|
| today: learns the direction, the cost is subtracted after | 1.21 (1.77) | 0.54 (0.61) |
| each bet: learns the net result of every bet | 1.56 (1.82) | 0.80 (0.85) |
| changes: pays only when the position changes, as in the paper | 1.52 (1.80) | 0.77 (0.82) |
| weighted: today's model, rows weighted by what is left after the cost | 0.92 (1.47) | 0.52 (0.60) |
| control, blind: learns the size of the move without costs, the cost is subtracted after | 1.61 (1.87) | 0.75 (0.80) |
| control, sized: today's forecast, larger bets on stronger ones | 1.05 (1.39) | 0.56 (0.61) |

The control says more than the trials: a model that knows nothing of costs gains just as much as the two that do. What helps, if anything, is to learn the
**size** of the move instead of its direction; over a day it gains by trading half as much, over a week by better bets. That was seen after the fact
(p 0.04 alone, two horizons, no correction), on data that is used up. It is a candidate for a forward test, not a result.

#### Where the gains come from, and what flatters them (`research/illiquid.py`, TG-94)

**The coins with years of dollar bars were picked with hindsight.** They were chosen by their size over their whole life: 87 of the 401 coins that were ever among the
50 largest since 2021, 62% of the coin-days, 32% of those of 2026. The same plain rules on the daily panel, after costs, 2021-2026, show what that is worth:

| Sharpe | all coins of the time | only those with bars | difference |
|---|---|---|---|
| long everything | 0.21 | 0.38 | +0.17 (p 0.004) |
| trend of 5 / 10 / 30 / 90 days | -0.22 / 0.18 / 0.68 / 0.18 | 0.06 / 0.35 / 0.81 / 0.31 | mean +0.18 (95%: +0.07 to +0.30, p 0.002) |

So every level on the dollar bars of coins (TG-85, TG-90, TG-93, TG-94, TG-105, TG-108) is too high, for these plain rules by about 0.2 Sharpe; for the models it can be
more, because they earn most on young coins, where the choice was worst (bars for 40% of the coin-days). Differences between twins on the same coins stand. The daily
lab uses the coins of the time and does not have the problem.

**Avramov, Cheng and Metzker (2023): do the gains of machine learning sit in what is hard to trade?** Yes, on average: XGBoost makes 0.59 Sharpe less on the third
of the coins that is easiest to trade than on the hardest (p 0.004). Keeping to the easy third does not pay (-0.40 against all, p 0.001). Our flat 7 bps a side are
about right for an account of 100,000 dollars (6.7 measured: 5.6 easy, 8.3 hard); with each coin's own costs the 1.21 of 25 bars becomes 1.23 at 100,000, 1.05 at a million and
0.46 at ten million dollars. For stocks, metals and oil 7 bps are too kind (8.7, in the hardest third 11.7).

**Labels at lows and highs only (`research/minmax_labels.py`).** Han, Kim and Enke (2023) teach XGBoost the local lows and highs alone. Here it does harm: mean Sharpe
-1.76 over six pairs (p 0.002). The model tells its own lows from its own highs almost perfectly (AUC 0.98 to 1.00), because the bars before a low already show the fall;
it learns to buy what fell, and orders the future worse than a coin toss (AUC 0.46).

**Ranking coins by past returns alone (`research/rank_arb.py`).** The set-up of Krauss, Do and Huck (2017), boosted trees and random forests, long the best fifth, short the
worst, a day's holding: right in 52% of the cases, -3 to +3 bps a day before costs against 6 to 7 of costs, mean Sharpe -0.45. What was there in 2021 (+25 bps a day) is
gone. Single US stocks are not in the store, so the paper's own claim is untested.

### What happens on the chain (`pradolab/xs/chain.py`, `research/chain_models.py`, TG-87)

```powershell
python -m pradolab.xs.chain --root E:\tgdata                          # blocks of Bitcoin, Ethereum, BNB Chain since 2020: 2.75 GB, fetches what is missing
python -m research.chain_models --root E:\tgdata --out E:\tgdata\xs\runs\chain-tg87 --device cuda     # 24 trials, half an hour
```

`chain.days` adds the blocks up by UTC day (371 thousand, 17.5 million and 142 million blocks to 26 December 2026) and refuses if a day or a block is
missing; none is. Twelve numbers go to the dollar bar models of TG-85: transactions, gas or weight used, how full the blocks are, fees, coins moved,
mining, and the price against the use, each known 1 h (Bitcoin) or 5 h (the others) after its day ended. The same models with and without them, fixed before
the run, 2021 to 13 December 2026, after 7 bps a side and funding, Sharpe:

| | about a day ahead: XGBoost | linear | about a week ahead: XGBoost | linear |
|---|---|---|---|---|
| one model for BTC, ETH, BNB | 0.48 → 0.62 | 0.99 → 0.79 | 0.85 → 0.81 | 0.84 → 1.17 |
| a model for each of the three | 0.58 → 0.56 | 0.61 → -0.12 | 0.61 → 0.61 | 0.67 → 0.57 |
| one model for the 41 coins on the three chains | 0.95 → 0.86 | 0.61 → 0.62 | 0.98 → 1.02 | 0.93 → 1.03 |

- **No help.** Mean change -0.05 (95%: -0.27 to +0.20). No pair counts on its own; the smallest p, 0.29 after Holm, belongs to a loss.
- The forecasts got worse, not better: the AUC fell in 11 of 12 pairs, by 0.001 to 0.031. In the twelfth (own, a week, XGBoost) the trees never split.
- Chain data moved to wrong dates does the same harm (a check afterwards, 6 shifts of the first row's linear models): AUC -0.002 to -0.006 a day ahead against
  -0.004 with the right dates, 0.000 to -0.019 a week ahead against -0.013. To these models it is noise. The +0.33 a week ahead is above its six
  shifts, but it was picked out of twelve and its own p is 0.24.
- Not tried: active addresses, flows to exchanges, token transfers. Our tables do not have them. The card had fixed that the other 20 to 50 GB are not
  downloaded if the first step adds nothing, so they are not.

### The worst 5% of the next day (`research/worst_day.py`, TG-105)

```powershell
python -m research.worst_day --root E:\tgdata --out E:\tgdata\xs\runs\worst-tg105 --device cuda     # 25 minutes, 404 instruments, 5.7 million bars
```

XGBoost with the quantile loss against a line at a multiple of the last 100 bars' volatility, 25 dollar bars ahead, out of sample from 2021 on. Gain in pinball
loss over the line whose multiple is learned from the past, days in pairs, p after Holm over the 8 comparisons:

| | days | beyond the forecast | volatility inputs alone | all inputs |
|---|---|---|---|---|
| coins, worst 5% | 2,186 | 5.1% | +0.8% (p < 0.001) | +1.3% (p < 0.001) |
| coins, best 5% | 2,186 | 4.8% | +1.2% (p < 0.001) | +1.4% (p < 0.001) |
| others, worst 5% | 370 | 4.4% | +0.9% (p < 0.001) | +0.7% (p = 0.005) |
| others, best 5% | 370 | 5.0% | +1.2% (p = 0.005) | +1.0% (p < 0.001) |

All pass the rule set before the run, and the gain is small: 63.1 bps of loss become 62.1. Most of it is a better volatility, not price, flow or
positioning. The plain 1.645 volatilities are already right at this tail (5.1% of the days fall below). So this can size positions and stops, and it
will not change a result by itself; no live account uses it.

### One volatility for every market (`research/risk_everywhere.py`, TG-96)

```powershell
python -m research.risk_everywhere --root E:\tgdata --out E:\tgdata\xs\runs\riskeverywhere-tg96     # 7 minutes
```

Bollerslev, Hood, Huss and Pedersen (2018): measured in multiples of its own long-run mean, volatility behaves alike everywhere, so one regression on four averages
of the daily realised variance (1, 5, 25 and 125 days) serves all markets. Realised variance here is the sum of the squared moves of about 200 dollar bars a day.
Two of six trials fixed in advance **pass: coins, one week ahead**, with and without the average of all markets (Holm p 0.005 and below against both rivals):

| the next week's volatility of the lab's coins, 2021-2026 | typical miss | QLIKE | correlation |
|---|---|---|---|
| `forecast(rv, 7)` | 29.5% | 0.286 | 0.75 |
| mean of the last 21 days | 32.5% | 0.349 | 0.71 |
| daily squared returns, decay 0.94 | 33.6% | 0.340 | 0.72 |
| last 100 bars, which our models use | 37.0% | 0.389 | 0.68 |

- It is a better forecast of risk, not more money: no Sharpe ratio moves beyond luck. The paper's own gain is a utility that takes the Sharpe ratio as given.
- One day ahead it beats the last 100 bars but not the daily average in utility. Stocks, metals and oil have eight months: no verdict. On the 36 markets with daily prices only it is no better.
- The small bars, the model and the pooling each help; the smooth averages are no better than plain steps of 1, 5 and 20 days (`steps=True`).
- The first run gave the rivals a wrong level in a market's first days and made them look bad. It was repaired in their favour and run again; the same two passed.

`forecast(rv, ahead)` takes daily variances [days x markets] and gives the expected variance a day; a market needs 125 days. No live account uses it.

### Microstructure, the last half hour, and when to send an order (`research/micro_measures.py`, `last_half_hour.py`, `deep_flow.py`, TG-97)

```powershell
python -m research.micro_measures --root E:\tgdata --out E:\tgdata\xs\runs\micro-tg97          # about 2 hours
python -m research.last_half_hour --root E:\tgdata --out E:\tgdata\xs\runs\lasthour-tg97 --coins E:\tgdata\xs\runs\micro-tg97\instruments.json
python -m research.deep_flow --root E:\tgdata --out E:\tgdata\xs\runs\deepflow-tg97 --cache FOLDER   # needs the order book record
```

Three papers, trials fixed before the first run. None of them makes money here.

- **Roll, Kyle, Amihud, VPIN** (Easley, López de Prado, O'Hara, Zhang 2021). The paper forecasts with 45 to 61% accuracy whether volatility, skewness and the like will be higher
  a week later. On 30 coins and 20 stocks, metals and oil the measures reach 51 to 54%, and the rule "above its usual level, so it will fall", which the paper does not
  show, 72%. They add nothing to it in 24 of 24 cases. As extra inputs they lower the error of the next day's variance in two of four trials (coins with XGBoost, QLIKE
  1.0396 to 1.0375; the others with the line, 1.1605 to 1.1550): a thirteenth of what several past volatilities bring over one, and for the others two more volatility windows
  bring most of it. The direction of the trade gains nothing (+0.02 Sharpe, p 0.81).
- **The last half hour goes the way of the day** (Baltussen, Da, Lammers, Martens 2021). Sharpe 0.87 to 1.73 in the paper, before costs; that is 0.3 to 2.7 bps a trade
  against our 14 for a round trip. Here all six trials fail:

| bps a day | days | with the day, before / after costs | against it for two days, before / after costs |
|---|---|---|---|
| 8 metals and energy | 248 | -0.9 / -14.9 | +3.3 / -0.1 |
| 174 stocks and ETFs | 223 | -2.2 / -16.2 | +4.8 / +1.2 (p 0.90) |
| 30 coins since 2021 | 1,485 | +0.6 / -13.4 | +2.2 / -1.4 |

  One year of stocks and metals is too short to refute the paper (it takes 3 to 5), but no sample changes the costs.
- **Order flow at ten levels of the book** (Kolm, Turiel, Westray 2023). No legal copy could be opened, so this tests the idea from its abstract. BTC, ETH, SOL, gold, Brent and QQQ,
  three test days (29 to 31 December 2026): the forecast explains 4 to 8% of the next half second, 1 to 5% of ten seconds and nothing from 30 seconds on. Its strongest 1% is worth 0.2 to 1.4 bps:
  no trade. It can choose **when to send** an order that must go out within a minute anyway: 0.11 to 0.16 bps saved, all four trials pass. But no model is needed: waiting
  while the larger queue at the best price stands against the order saves as much (0.15 to 0.16, counted twice with separate code), half of it if the order arrives two
  seconds late. That is 2% of our 7 bps a side; a limit order saves about ten times as much (TG-111). Not built into the engine.

### What our returns are pay for (`research/coin_factors.py`, TG-106)

```powershell
python -m research.coin_factors --root E:\tgdata --panel E:\tgdata\xs\panel-2020-01-01-2026-12-15-top50-map1.npz --runs E:\tgdata\xs\runs\joint5511-tg73-2021-01-01-2026-12-15 --out E:\tgdata\xs\runs\alpha-tg106 --luck 500
```

The three coin factors of Liu, Tsyvinski and Wu (market, small minus big, three-week winners minus losers), built every week from the 50 coins that could be
traded at the time, by dollars traded since we have no market values. 2021-2026, Sharpe after costs: market 0.24, size 0.51, momentum 0.02. The paper's 3-4% a week
comes from 1,707 mostly tiny coins, before any cost.

- Of the 622 trials that look good alone, the factors explain 14% of the movement (median) and none of the earnings: alpha is 115% of the return, because most
  lean slightly against a market that rose. The exception is trend (Turtle, beta 0.44 to the market, 0.34 to size): alpha 109% of its 130% a year.
- That does not make the alpha real. At a false discovery rate of 10%, 147 trials pass, but they are worth 2 independent ones, and with errors over 30 days
  instead of 10 a single one is left. The SPA test over the alphas of all 5,511 gives p = 0.34.
- IPCA (Kelly, Pruitt and Su), betas and alphas out of 11 traits, refit every 13 weeks, six trials: the best makes 1.03 after costs with 49 turnovers a year and
  -55% at worst, p = 0.12. Without an alpha of the traits' own it makes -0.04 to 0.70. Not passed.

**How much our luck tests miss (`research/missed.py`, TG-93).** Good methods of the size we see were planted in our own histories. At 5% the SPA rule turns down
68 to 77% of them among 30 methods, 53 to 73% among 22 rules and 95 to 98% among 4,290 trials; it finds four in five only from a gain of 0.24 to 0.33 in
Sharpe. So a "no" here is weak evidence against an idea and a "yes" is strong, and fewer, better argued trials help more than a softer test. Choosing trials
month by month with FDR+ (Bajgrowicz and Scaillet 2012) makes -0.48 after costs: it holds nothing in 92% of the months. The default block length of
`reality_check` is now what 95% of the trials need, not the longest of all; no decision changed.

### Paper books (`pradolab/xs/books.py`, TG-58)

Three of these strategies trade around the clock on paper, each on its own account of 10,000 USDT:

| Book | Strategy | Sharpe after costs, 2021–2026 | Before costs |
|---|---|---|---|
| `trend` | time-series momentum, 30 days | 0.69 (Deflated Sharpe 21% over the 22 trials) | 0.78 |
| `reversal` | one-day reversal inside sectors | −0.49 (it turns its book over about 540× a year) | 0.58 |
| `residual_mr` | residual mean reversion, 90 days, entry at 1.25 | −0.52 | −0.24 |

They run to compare live paper with the backtest, not because they are expected to earn: two of them lost money in the
backtest after costs, and the trend result is not evidence of an edge.

```bash
python -m pradolab.xs books run --root E:\tgdata [--once]     # one process per root; --log-file under pythonw
python -m pradolab.xs books status --root E:\tgdata           # equity, PnL, costs, exposure, last decision per book
```

- Once a day, as in the backtest: the signal uses the close of 00:00 UTC and trades at 01:00 UTC. If the PC was off, it
  trades as soon as it is back the same day and records how late it was; a day missed completely is skipped.
- Market orders against a fresh 100-level book through the paper core below: 5 bps taker fee, real slippage, lot steps
  and minimum notionals. Public REST polls once a minute, no websocket, no API key, no path to a real order.
- Funding and liquidation as in the paper server, but settlements missed while the PC was off are charged at their real
  rates.
- State and logs in `ROOT/paper/books/<name>/` (`state.json`, `fills.jsonl`, `events.jsonl`, `equity.jsonl`). A
  rebalance is saved as a whole: after a power cut in the middle of one, the book is as before and decides again. A
  corrupt `state.json` stops that book; delete its folder to start over.
- `scripts\install_tasks.ps1 -Paper` starts it with Windows, like the recorder.

### Allocation across sectors (`pradolab/xs/alloc.py`, TG-51)

`python -m pradolab.xs alloc --root E:\tgdata` compares long-only books, rebalanced monthly from the past 90 or 180
days of returns, on the same universe, costs and funding:
- the sector tree: inverse variance (or equal risk) inside each sector, equal risk contribution across sectors;
- the same rule on clusters found in the data (average linkage, as many clusters as sectors);
- HRP on the data tree, NCO (minimum variance inside and across groups) on sectors and on data clusters;
- 1/N, inverse variance, long-only minimum variance.

Results, 2021–2026 (17 trials):
- The sector tree spreads the risk: about 8 sectors' worth of risk (inverse of the summed squared risk shares)
  against 4–5 for 1/N, inverse variance and HRP, and 2 for minimum variance and NCO, which put 60–70% of the risk
  in the currency coins (BTC, XRP, LTC...) and about 25% in BNB.
- Out-of-sample volatility: minimum variance and NCO were lowest (62–70% a year), then inverse variance (80–83%),
  the sector tree (81–92%) and 1/N (88%). HRP on the data tree was the highest (94–97%) and the sector rule on
  data clusters close to it (93–97%): in crypto the tree found in the data did not reduce risk.
- Returns: long-only altcoin books mostly lost to BTC. With 90-day windows the sector tree made 19–22% a year
  against −27% for 1/N and −11% for HRP, because 1/N puts most money in the sectors with the most coins (DeFi, L1,
  Infra). That gap is one history, not a law: the best Deflated Sharpe (minimum variance, 90 days) is 78%.

## Trading activity: calendar, self-excitation, forecasts (`pradolab/activity`, TG-44)

When do bursts of trading happen, how much of a burst feeds itself, and how far ahead can it be seen? The recorder
lost most of its trades in such bursts (TG-14), so this measures them on our own data. Numpy only.

```powershell
python -m pradolab.activity --root E:\tgdata                                  # live recording since 2026-10-06
python -m pradolab.activity --root E:\tgdata --exchange binance_futures_hist  # Vision backfill, since 2023, top symbols
```

The report lands in `ROOT/ml/activity/report-<exchange>.json` and the UI's Activity page draws it. Per-minute counts
are cached by day under `ROOT/ml/activity/minutes` (a day of the live recording takes ~20 s the first time).

- **Calendar** (`profile.py`): activity relative to its day's median minute. Intraday shape, hour of the week, an
  event study around funding settlements (00/08/16 UTC) against 04/12/20 UTC, and burst episodes (over 3x the
  trailing 6-hour median) with the minute of the hour they started on.
- **Self-excitation** (`hawkes.py`): Hawkes process, the intensity jumps after each trade and decays. `fit` has one
  decay (EM with the decay chosen by profile likelihood); `fit_multi` carries six decays at once (half-lives 0.7 ms
  to 69 s, a sum of exponentials standing in for the power-law kernel real order flow has) and splits the branching
  ratio by time scale. Fit checked by time rescaling (KS of the compensator increments against Exp(1)).
- **Durations** (`acd.py`): ACD(1,1), the GARCH of the time between trades.
- **Forecasts** (`har.py`): HAR on log counts per hour (1, 6, 24 hours, with and without the hour-of-week pattern)
  and HAR-RV on daily realized variance (1, 5, 22 days), walk-forward with expanding refits, against naive.

First results (live recording, 64 days to 2026-12-08):
- The busiest minutes of the day are 14:30-16:00 and 00:00 UTC (US open, funding); 22:30-23:00 UTC is the quietest,
  half the daily median. Weekends are only ~5% quieter than weekdays.
- Funding minutes are 2.0x their quiet baseline, against 1.6x at other round hours: most of the jump is "the top of
  an hour", a part is funding.
- 457 burst episodes; 30% started at :00 or :30 (3% expected by chance), the minutes scheduled releases use.
- In the largest burst (2026-11-23 13:55 UTC, BTC +3.5%) the outside rate of BTC trades was 14x the same time the
  day before, while the branching ratio was ~0.99 in both: the market is always near critical, and a burst is
  mostly more outside news, not a change in how trades feed on each other. Most of the branching sits under 0.1 s
  (one order's fills and reflex algos); a constant outside rate over a 30-minute window also pushes it up.
- An hour ahead, "this hour again" (R2 0.68 on log counts) beats HAR (0.64) and the hour-of-week pattern (0.13);
  the busiest 5% of hours are caught half the time. 64 days are too few for daily HAR-RV; the history report covers it.

History (Vision backfill, 1,187 days from 2023-09-01, top symbols):
- Same calendar: 14:00-16:00 UTC busiest (2.1x the daily median), 21:30-22:30 UTC quietest (0.6x); weekends ~5%
  quieter. Funding minutes 1.75x against 1.64x at other round hours.
- 26,342 burst episodes, 10% started at :00 or :30, a third of the live share: over three years most bursts are not
  scheduled releases.
- An hour ahead, with three years to learn from, HAR with the hour-of-week pattern (R2 0.70) and plain HAR (0.67)
  beat "this hour again" (0.62). The live result reversed because 64 days could not fit the pattern.
- Daily volatility a day ahead: HAR-RV R2 0.32-0.43 on log realized variance across BTC, ETH, SOL, XRP and DOGE,
  against 0.11-0.32 for "yesterday again". The weekly and monthly averages carry real information.
- The largest burst (2025-10-10 21:00 UTC crash, BTC -2.8%, 28x the trailing median) went the other way from the
  live one: the outside rate was the same as the calm day before (1.9 vs 2.0 per second) and the branching ratio
  rose from 0.81 to 0.99. That burst fed itself (liquidations triggering liquidations). Bursts have both causes;
  one example does not settle which dominates.

## Macro calendar and event study (`pradolab/macro`, TG-54)

Scheduled announcements (Fed decisions, US inflation and jobs data) move markets at known minutes. This keeps their
calendar with time, previous, expected and actual values, and measures how crypto trades around them. It uses only
stdlib, numpy and pyarrow, so it runs on the recorder's Python.

```powershell
python -m pradolab.macro update --root E:\tgdata      # all sources; writes a new version only when something changed
python -m pradolab.macro upcoming --root E:\tgdata    # next 30 days in Istanbul and UTC time, plus Fed probabilities
python -m pradolab.macro study --root E:\tgdata       # event study -> ROOT/macro/study/study-binance_futures_hist.json
```

Storage is versioned: every update that changes a table writes a new snapshot and never rewrites an old one, so
older files show what was known when (an upcoming meeting before its decision, a first print before its revision).

```
ROOT/macro/events/events-<UTC yyyymmddTHHMMSSZ>.parquet     id, kind, country, title, ts (UTC ms), utc, istanbul,
                                                           exact, press_ts, previous, expected, actual, surprise,
                                                           revised, unit, expected_src, url, source
ROOT/macro/fed_probs/fed_probs-<stamp>.parquet             date, period_start, p_cut, p_hike, current_range
```

| Events | Dates and time | Actual | Source terms |
|---|---|---|---|
| FOMC | federalreserve.gov calendar (2021 on) and the 2020 history page; the time is read from each statement's "For release at" line (2:00 p.m. ET; the unscheduled 2020 meetings 10:00 a.m. and 5:00 p.m.); press conference +30 min | target range from the statement | public domain, cite the Board |
| ECB | decision archive per year and the Governing Council calendar; 13:45 CET until 2022-07-20, 14:15 CET since (press conference 14:30, then 14:45) | deposit facility rate from the ECB Data Portal | reuse with the source acknowledged |
| BoJ | statements per year (time = end of the meeting on decision day, the statement follows within minutes, so marked approximate `~`) and the meeting schedule | call-rate target from the statement | non-commercial copies, credit the Bank of Japan |
| TCMB PPK | yearly PPK page, 14:00 Istanbul | one-week repo rate from the decision press release | quoting with the source; commercial use needs permission |
| US GDP, PCE | bea.gov: list of news releases (day and time, 10:00 a.m. ET now and then) and `release_dates.json` for the coming ones | the figure in each release's own text: real GDP, PCE/core m/m | free to use, name the Bureau of Economic Analysis |
| US CPI, payrolls | `BLS_DAYS` in `sources.py`: the White House's yearly schedule, corrected where the shutdown of 2025 moved a release; 08:30 ET | first release: CPI/core m/m and payrolls from the Philadelphia Fed's Real-Time Data Set, unemployment from its quarterly snapshots, the newest month from the BLS API; `revised` = today's value | BLS: public domain; Philadelphia Fed: information, education and research only |

No key is needed. Nothing is read from FRED: its terms (fred.stlouisfed.org/legal, read 2026-12-25) forbid storing the data,
building software on it and machine learning, for personal use too. bls.gov answers scripts with 403, so its own schedule
and its old releases are out of reach; only its API is asked. BLS.gov cannot vouch for the data or analyses derived from
these data after the data have been retrieved from BLS.gov.

What that leaves empty:
- the unemployment rate first published for each November (the quarterly snapshots cannot tell it from the revision of
  January), until an update sees such a release while it is the newest;
- payrolls and unemployment first published for September 2025, in the shutdown: the Philadelphia Fed has no figure;
- `revised` for GDP and PCE;
- `previous` is what the release before it said, not that figure as revised on the day.

By hand: once a year, in the autumn, the White House's next schedule goes into `BLS_DAYS` (`update` warns 60 days before the
list ends), and a CPI or payroll release that is moved has to be moved there too (`update` says when one did not come).

**Expectations.**
- Fed: what the market prices comes from the Atlanta Fed Market Probability Tracker: the "probability of a 25 bp cut
  or hike by" each of the next four quarterly SOFR periods, derived from SOFR futures options. CME data is used with
  CME's permission, so this is for personal research only; do not republish the numbers.
- Kalshi and Polymarket would give per-meeting odds, but both refuse connections from Turkey (TLS reset). That block
  is not bypassed here.
- No free consensus source for the data releases allows storing its forecasts. ForexFactory's terms forbid copying
  its calendar, including forecasts, and Investing.com, Trading Economics and MarketWatch forbid scraping. Telegram's
  licence forbids collecting anything from it. So `expected` and `surprise` stay empty in the calendar. Two stand-ins
  live beside it (TG-67):
  - `expect.py`: the Cleveland Fed's nowcast of CPI and PCE (non-commercial, with attribution) and, for payrolls,
    unemployment and GDP, a forecast from their own last values. `python -m pradolab.macro.expect --root E:\tgdata`.
  - `headlines.py`: released figures and economists' forecasts from the Bluesky posts of FinancialJuice and LiveSquawk,
    since April 2025; only the figures, the time and the post's address are stored, and only a post whose figure equals
    the official first print counts. `python -m pradolab.macro.headlines --root E:\tgdata`.
  - Against those real forecasts the stand-in's surprise has a correlation of 0.90-0.96 for CPI, core CPI, payrolls and
    unemployment, but only 0.53-0.66 for PCE, core PCE and GDP.
- For the same reason the news service's `macro_calendar` source (TG-20, ForexFactory's weekly feed) and its Telegram
  channels are switched off (`enabled = false`).

A source that fails during an update keeps its rows from the last snapshot. Past decisions are fetched once; later
updates reuse them.

**Event study** (`study.py`). It uses the per-minute cache of TG-44 (BTC, ETH, SOL; Vision history since
2023-09-01; earlier dates build the cache first, which takes hours of disk reads). Each announcement's minutes from
-60 to +180 are compared with the same clock minutes on up to 10 nearby days of the same weekday class with no event
in the window. US releases at 08:30 New York time fall into an hour that is busy anyway, so comparing with an
average minute would measure the clock, not the news. Per kind and symbol it reports:
- the volatility curve (event over control, 1 = normal);
- per-event window ratios for volatility and USD volume, with the share of events above their own controls;
- the first 5 minutes' direction and whether minutes 5-60 continue or reverse it;
- how long volatility stays above 1.5x and 1.2x of normal;
- the largest moves.

It also checks whether TG-44's burst starts and TG-47's recorder lag episodes fall on these minutes more often than
chance.
Untracked releases (jobless claims, PPI, retail sales) can sit in the control days, which makes the measured effects
slightly smaller, not larger.

October 2025 was never collected (the shutdown), so November 2025's CPI m/m and October 2026's CPI y/y stay empty.

**Results** (Binance USD-M history, September 2023 to December 2026, 247 announcements, the US ones with days from FRED's
calendar, not run again since; the full explanation with charts is the "Makro açıklamalar ve kripto" page). In the
first 5 minutes BTC volatility against the same minutes on quiet days, median per event:
- CPI 4.1x, payrolls 3.8x, FOMC 3.3x. Every CPI and FOMC announcement and 38 of 39 payroll releases moved more than
  their controls. Top-100 USD volume is 6-9x. ETH and SOL react about as much. Volatility drops below 1.5x after
  about 15-20 minutes. At FOMC a second bump comes with the press conference at +30 minutes, and volatility stays
  above 1.2x for about two hours.
- PCE 1.9x and GDP 1.6x, gone within minutes. The two often share the minute (15 of 39).
- ECB 1.2x, BoJ 1.1x (approximate times), TCMB 0.9x: crypto barely notices them.
- The first 5 minutes' direction is split about evenly. Minutes 5-60 continue it in 38-56% of events by kind, which
  is within what coin flips give for 27-39 events. The size of the move is predictable, its direction is not without
  the surprise.
- TG-44 bursts: 144 of 17,668 bursts start in the minute of a release or within 3 minutes after it, against about 12
  by chance, and 124 of 226 releases are followed by one. But only 115 of the 2,152 bursts on :00/:30 are releases,
  so the :00/:30 rhythm mostly comes from elsewhere.
- TG-47 lag: in the 18 days of recorder logs, 3 of 543 lag episodes start right after a release (payrolls on 4
  December, FOMC on 9 December), against about 1 by chance.

## Meta-labeling and the ETF trick

### ETF trick (`pradolab/backtest/etf.py`, AFML §2.4.1)

`etf(t, price, weights)` turns a multi-leg position into one total-return series: what $1 put into the basket is
worth after every row. Models can then treat a pair or a basket like a single symbol's price.

- `weights[i]` = dollar weight of each leg per $1 of basket value, decided after row i and filled at the next row's
  price (or at `fill_price[i]`, as in `multileg.backtest_legs`).
- Holdings are re-set only on rebalance rows: by default where the target row changes, or the rows of `rebalance`.
  In between, units are held and weights drift.
- Costs: fee + slippage bps of every traded notional, taken from the value on the fill row. Funding (`markets` from
  `market.load_markets`) hits the units held before each settlement; longs pay positive rates.
- A leg without a price is marked at its last one, never trades and keeps its units; its target fills at its next price.
- Legs are sized on the prices known at the fill: each leg's fill price, else its last price before the fill.
- Without costs and without `fill_price` it matches `multileg.backtest_legs` at 1x to rounding. With costs the two
  differ in the second order: multileg sizes new positions on the equity left after a row's closing fees, the ETF
  trick on the value before costs. With `fill_price` multileg sizes on the next close, after the fill (a small
  look-ahead), so the two differ by the moves in between (tests/test_etf.py bounds both gaps).
- `pair_baskets`: each TG-8 pair as a spread series ($1/(1+b) long against $b/(1+b) short, the fold's formation hedge,
  re-set to those weights at each entry as TG-8 sizes it, held in between). `residual_baskets`: each symbol's
  factor-neutral PCA residual portfolio, re-hedged when a bet opens. Both pay funding. `python -m pradolab.ml etf` saves
  both as CSV under `<root>\ml\etf\`.

### Meta-labeling (`pradolab/ml/meta.py`, AFML §3.6-3.7 and ch. 10)

A primary model picks the side; a second model learns which of its bets to take and how big.

```powershell
.venv\Scripts\python -m pradolab.ml meta --root E:\tgdata --symbol BTCUSDT --bars dollar --bars-per-day 1000 --start 2026-11-09 --end 2026-11-30 --primary sma_cross --primary zscore
.venv\Scripts\python -m pradolab.ml meta --panel --root E:\tgdata --start 2026-10-07 --end 2026-10-18 -s max_bars=50 --primary pairs:entry=1.5 --primary pca:k=1,window=400,entry=1.25
.venv\Scripts\python -m pradolab.ml etf --root E:\tgdata --start 2026-10-07 --end 2026-10-18
```

The ML tab has a Meta-labeling mode with the same choices, a confusion matrix of primary vs meta, the three equity
curves after costs and a histogram of bet sizes.

- Primaries: any rule strategy on one symbol's bars (`sma_cross`, `zscore`, ...), or on the TG-8 panel
  (`--panel`, cached per day under `<root>\ml\panel\<exchange>\`): `pairs` and `pca` (`statarb.py` rules, defaults as there),
  each pair or residual portfolio one ETF-trick series. A bet starts where the primary opens or flips a position.
- Labels: triple barrier in the bet's direction (a short's profit take is below the entry), barriers in volatility
  units as in `labels.py`, a pair's bets end with its trading day. `--label take` (default): 1 = the profit take was
  hit first and the return there beats the round-trip costs; a bet that runs out of time is a 0. `--label profit`
  (AFML Snippet 3.7): 1 = the bet made money after costs when it ended, whichever barrier ended it.
- Features at the decision close: the 16 bar features (or the price-only ones on an ETF series), the primary's own
  state (z or s-score, distance from its moving averages), the side and the rows since its previous bet. Same purged
  k-fold, embargo and time holdout as the classifier; the holdout bets reach only the final model's predictions.
- Three ways to trade the same bets, each a trial: every bet at size 1 (primary), only those with p > 0.5 (filter),
  every bet at max(0, 2 Phi(z) - 1) with z = (p - 0.5) / sqrt(p (1 - p)) (sized). A bet is held until its barrier
  touch; overlapping bets on one instrument are averaged, and `--step` rounds that average (AFML ch. 10). Backtests with fees, slippage and funding
  (`engine.backtest` for a symbol, `etf` for baskets).
- Reported per segment (out-of-fold development, holdout): precision, recall and F1 of "take the bet", bets taken,
  return after and before costs, Sharpe, and the Deflated Sharpe counting every trial on the same data across runs,
  whatever its primary, settings, label rule, barriers or costs (MLflow child runs `meta_trial`, grouped by a
  fingerprint of the data only); the holdout's DSR also counts the classifier's looks at the same holdout. PBO across
  the run's trials. Panel parameters are range-checked and the panel's T x N x N arrays are capped (25M cells).

Real data (Dec 2026, after costs, xgboost, pt = sl = 1):
- BTCUSDT dollar bars, 9-30 Nov (17,973 bars), SMA cross 10/30 and z-score 50/2, 20-bar barrier: both primaries lose
  (development -53% and -32%). With the strict label only 24-29% of bets win and the meta model almost never says
  p > 0.5, so "filter" and "sized" take next to nothing. With `--label profit` (37-44% win) the SMA meta filter keeps
  151 of 590 development bets: precision 45.7% vs 43.2%, recall 27%, -17% instead of -53%, mostly because it trades
  less. Holdout: 29 of 84 bets, +1.4% vs -1.5%. Meta AUC 0.55 in CV and 0.46 on the holdout; no DSR above 5%.
- TG-8 panel, 7-18 Oct, 50-row barrier: the pair rules give too few bets for a second model (13 for the best pair,
  89 for five pairs at entry 1.5) and are skipped. PCA residuals give ~800 bets; the meta model has no skill (CV AUC
  0.43-0.51) and takes almost nothing. The best DSR is 29% (PCA k=1 alone, holdout): not evidence of an edge.

## Paper trading

A local mock of Binance USDT-M futures: orders over a local HTTP API (Binance REST paths and field names, so a testnet
client can replace it later), filled against live public market data. No API key; nothing goes to an exchange but public
websocket subscriptions, and only for symbols with open orders or positions.

```bash
python -m pradolab.paper serve --root E:\tgdata --balance 10000       # http://127.0.0.1:8060; --taker-bps 5 --maker-bps 2
python -m pradolab.paper order BTCUSDT BUY 0.002                       # market
python -m pradolab.paper order BTCUSDT SELL 0.002 --price 95000        # limit (GTC); --reduce-only on any type
python -m pradolab.paper order BTCUSDT BUY 0.002 --callback-rate 0.5 --activation-price 58000   # trailing stop
python -m pradolab.paper orders [--all] | positions | account | fills [--symbol BTCUSDT]
python -m pradolab.paper cancel BTCUSDT 7
python -m pradolab.paper leverage BTCUSDT 10                           # default 20x
python -m pradolab.paper margin BTCUSDT isolated                       # or cross (default); only while flat
python -m pradolab.paper serve --root E:\tgdata --exchange bybit_futures --port 8061   # or okx_futures, hyperliquid_futures
```

- One server is one account at one exchange (`pradolab/paper/feeds.py`): its live book, trades, mark price and funding, its fees and
  margin tiers, state in `<root>/paper/<exchange>/`. Symbols keep Binance's spelling everywhere, and so do the order types: an
  exchange's own ones are not imitated. It needs the tiers from `record futures --exchange ...` first. Hyperliquid shows 5
  levels a side at 0.5 s, so larger market orders are refused there.

- **Costs (TG-64).** Every fill lists what it cost in USDT: `commission`, `spread` (mid to best price), `slippage` (best price to
  the VWAP) and `delay` (how far the mid moved while the order travelled). Together they are the distance from the mid at which
  you sent it. `paper account` has the totals, and `paper.html` in the UI shows them for every account, the daily books included.
- An order meets the book of one round trip after it was sent, measured on the open connection (about 290 ms from home, 350 to
  580 ms to Hyperliquid, Dec 2026); so does a cancel. The exchange's own matching time is not in it.
- The exchange's lot step, tick, smallest quantity and smallest value are enforced (read at start): a wrong order is rejected here
  as it would be there. The server hands them out as `/fapi/v1/exchangeInfo`, and `exec`'s paper backend rounds to them.
- The fee is that of an account without a volume tier. Set `--taker-bps` / `--maker-bps` to your own (Binance takes 10% off when
  fees are paid in BNB). Stock and commodity perps can have other fees, which no public endpoint gives.
- Market orders walk the live `depth20@100ms` book: the fill price is the VWAP of the levels taken. An order larger than the
  20 visible levels is **rejected whole**: we cannot price what we cannot see. On BTCUSDT those levels span only a few dollars and one side often holds under 1 BTC.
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
- Funding settlements missed while the server was down are charged at their real rates when it starts, on the last mark it saw.
- Not modelled: IOC/FOK/post-only, ADL and queue position (TG-10).

### The live simulation: every signal on its own account (`engine/desk`, `engine/view`, TG-79, TG-80)

`desk` (Rust) is a simulated exchange on Binance's live public data for any number of paper accounts, `view` shows them in the terminal,
and three runners feed it. There is no path to a real order: nothing here has a key. How an order is filled, and what is left out
(queue position, trailing stops, isolated margin), is in [engine/desk/PROTOCOL.md](engine/desk/PROTOCOL.md); any strategy in any language
connects by posting its target weights.

```bash
powershell -ExecutionPolicy Bypass -File engine/desk/build.ps1        # tests, then bin/desk.exe; the same for engine/view
engine/desk/bin/desk.exe run --root E:\tgdata                         # 127.0.0.1:8071; `desk stop` ends it
engine/view/bin/view.exe                                             # ? lists the keys; --demo 500 shows it without desk
python -m pradolab.xs.deskrun  run --root E:\tgdata                   # daily signals on coins, traded at 01:00 UTC
python -m pradolab.xs.deskfast run --root E:\tgdata                   # hourly models, session opens, news and releases
python -m pradolab.xs.tradfi   run --root E:\tgdata                   # stocks, bonds, gold, silver, copper, oil, gas, currencies
```

- `scripts\install_desk.ps1` makes all four start at logon as scheduled tasks, without a window, and start again within minutes when they
  die. Tested by killing `desk`: back in a minute with the same accounts, fills and balances. The tasks run from the folder the script
  lies in: use a worktree of its own, so that switching branches does not change what runs.
- Each runner has `status`, says when it decides at the top of its module, and calls the code of the backtest: `deskrun` 335 signals on 472
  accounts, `deskfast` 552 on 564, `tradfi` about 145 accounts. 574 of the coin signals are XGBoost models.
- `joined` (TG-86), run by `tradfi`, follows the monthly rules of `value.py` and `blends.py` in two ways. **On paper accounts** `blends:NAME` and `value:NAME`,
  with only the 18 markets of the 35 that have a contract: four currencies instead of 14, one bond instead of four, no industries, at most twice the capital
  instead of five times. **On official closes**, all markets, about two months late: `python -m pradolab.xs.joined --root E:\tgdata`. Every decision is
  written once with the day it was made and the last day of each series it knew. The first month that counts there is December 2026.
- `joined.weekly` downloads the official files that still change after every Saturday 06:00 UTC, 42 MB, and swaps them in only if every reader still works and
  no series ends earlier than before. What happened is in `ROOT/tradfi/weekly`.
- A signal with a target regime has two accounts, NAME and NAME@trend, @neutral, @bull or @bear; the second one trades only while
  that regime is on. The targets were written down before the first decision (card TG-80, `signals.TARGET`).
- **Same decisions as the backtest**, checked on stored days: the 339 accounts of rules and 40 of models on three days each,
  34 methods on 18 markets, and of the intraday signals eight days with 144 orders and all books. The only difference: one or two
  of 18 coins in `hourly_rank`, where equal funding rates tie.
- **Read the table with its size in mind.** The best of a thousand accounts looks good without any edge.

### Training that never stops (`pradolab/xs/trainer.py`, TG-84)

The live models are refitted by their own runners: the daily ones every 91 days, the daily combinations every 182, hourly models and session opens every 91, the
release models every 12 releases, the other markets each January. `trainer` adds a second set beside the daily ones and compares the two.

```bash
powershell -File scripts\install_train.ps1 -Python <ml-venv>\Scripts\pythonw.exe    # the task 'PradoLab Train', from a worktree of its own
python -m pradolab.xs.trainer status --root E:\tgdata                               # jobs, next refits, challengers against champions
```

- **Challengers:** the same 115 daily signals, data and settings, refitted every 28 days. They decide each day beside the live models (the champions) into
  `ROOT/train/decisions` and trade no account. `score.npz` holds what both would have earned after costs.
  Their first decision was made on 2026-12-27. Both sets happened to be refitted on 24 December, so they differ in earnest only from 21 January 2027 on.
- **No model replaces a live one by itself.** Every 180 days a family of signals is proposed if its weekly gain has t > 3, both halves are above zero and it
  survives double costs; then a person decides. The first look can only find a very large gain (a Sharpe ratio about 1.8 higher).
- **When:** one job at a time at idle priority, never from 02:50 to 04:20 Istanbul time (the live decisions need the memory) nor half an hour around a US release,
  only with 3 GB of RAM and 3.7 GB of commit free, and ended when commit falls below 1.5 GB. Finished models are files, so a stopped job goes on where it was.
  Each of the seven families of signals is a process of its own, 2.2 GB at most; all in one took over 4 and once made the hourly signals miss a decision.
- **Only planned trials.** A job is a line of `JOBS` in committed code, and its trials are counted in `ROOT/train/ledger.jsonl` before they run. Searching every night
  until something looks good would only find luck. shortcut: `joint` does not read the ledger; name the run folder (`ROOT/train/refit`) to count its trials.
- **Refitting more often does not measurably help.** Eight XGBoost cases, 2021 to 2026, plan frozen first: against every 182 days, the Sharpe ratio changes by
  -0.06 at 91 days, +0.05 at 28 and +0.07 at 7, each with an error of 0.13 to 0.17 (p .67 to .74). Only a difference of about 0.45 would have shown. The
  pace of 28 days is therefore no improvement but the thing being tested.

### US stocks and other markets (TG-56)

US stocks come from Binance itself: 216 `TRADIFI_PERPETUAL` contracts with `underlyingType` `EQUITY` (NVDA, AAPL,
TSLA, SPY, QQQ, ...), plus HK/KR/TW/CN equities, commodities and FX. The recorder already writes them with `--tradfi`
(the scheduled task does), and the paper server takes them like any symbol
(`python -m pradolab.paper order NVDAUSDT BUY 0.1`; tried live on 18 Dec 2026: bought and closed 0.1 NVDA). They are USDT-margined perps, not the shares: they trade 24/7
(no US session or holidays), pay funding, have no SEC fee or short-sale rules, and their volume is Binance's own.
When the US market is closed the price is set by Binance traders alone, so it can jump at the open.

Sources checked in December 2026, if the real market rules are ever needed:
- **US shares:** Alpaca is free: real-time IEX trades and quotes for 30 symbols, plus a paper API (email signup).
  The full market (SIP) costs $99/month. Massive (formerly Polygon) charges $199/month for real-time trades and quotes.
- **Borsa Istanbul:** automated use counts as non-display, and that needs a data agreement signed directly with Borsa
  Istanbul. IBKR has no BIST access. AlgoLab (Deniz Yatırım) needs a live brokerage account and has no sandbox. Free
  15-minute delayed sites, Yahoo/yfinance included, forbid scraping or storing the data, or leave it unclear.

## Execution layer and testnet

`pradolab/exec/` puts the paper server and Binance USDⓈ-M futures **testnet** behind one interface (`place`, `cancel`,
`order`, `open_orders`, `positions`, `account`; fills arrive on a queue). Live trading is not wired up: the client
refuses every host except the testnet's (`demo-fapi.binance.com`, `testnet.binancefuture.com`, https only) and the
local paper server, never follows a redirect, and keys only ever go to a testnet host.

```bash
$env:BINANCE_TESTNET_API_KEY = "..."; $env:BINANCE_TESTNET_API_SECRET = "..."   # testnet keys only, never mainnet
python -m pradolab.exec status                          # paper server up? testnet keys set and accepted?
python -m pradolab.exec probe --symbol BTCUSDT          # public testnet endpoints, no keys: time, exchangeInfo, depth
python -m pradolab.exec ladder --backend paper --root E:\tgdata --symbol BTCUSDT --sizes 0.002,0.02,0.2,1
python -m pradolab.exec report --root E:\tgdata [--backend testnet] [--symbol ORDIUSDT] [--slippage-bps 1]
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

## Paper loop with risk limits (`pradolab/risk/`)

A strategy from `pradolab/backtest/strategies.py` runs on its own against the paper server (or the testnet, once keys
exist): closed klines from the public market stream -> the strategy's last position -> a volatility-targeted size
-> the limits -> one market order per symbol through `pradolab/exec`.

```bash
python -m pradolab.paper serve --root E:\tgdata --port 8062
python -m pradolab.risk run --root E:\tgdata --port 8062 --symbols BTCUSDT,ETHUSDT --strategy sma_cross --params '{"fast":3,"slow":10}' --lookback 20
python -m pradolab.risk status --root E:\tgdata
python -m pradolab.risk kill --root E:\tgdata          # or the Kill switch button at http://127.0.0.1:8050/loop.html
```

- Size: `target_vol x equity / sigma` USDT per symbol, sigma = std of the last `--lookback` bar log returns,
  annualised. No position until that much history has streamed in (no REST warm-up). The target is only traded when
  its sign changes or it moves more than `--band` (25 %), so vol targeting does not trade every bar. Quantities are
  rounded down to the lot step; an order under `--min-notional` (100 USDT) or refused for it (-4164) is skipped, not
  a halt (closing to zero is reduce-only and always sent).
- Limits: each target is cut to `--symbol-limit`, then all are scaled to fit `--total-limit` (pre-trade). The book
  after the trades must fit too: a reduction inside the band is made anyway when skipping it would overfill, an
  increase shrinks to the room symbols without a new bar leave, and reductions are sent first. A held
  position more than 10 % past either cap (the price moved, a fill nobody sized) halts, and so does a loss of
  `--daily-loss` since 00:00 UTC (the day's start equity survives a restart).
- Halts: the kill file `<root>/paper/loop/KILL` (CLI or UI), no market data for `--stale-s`, an order whose outcome
  is unknown (its clientOrderId is in the reason), a rejected order, an unreadable account, any exception. A halt
  cancels the loop's open orders, closes its symbols with reduce-only market orders, writes the reason to
  `status.json` and `events.jsonl` and exits. A kill file left in place halts the next start at once. An unknown
  order is first looked up by its clientOrderId for up to 30 s; if it stays unknown the state is
  `halted-unreconciled` and the order is named (it may still fill: look it up before restarting). The kill file is
  also checked right before every order. The day's start equity is kept across any number of restarts.
- Dashboard: `loop.html` in the UI reads `status.json` every 2 s: equity, PnL today and this run, positions,
  signals, order ack latency, market data age, and stays readable after a halt. It only sees `<root>/paper/loop`;
  a loop run with `--dir` elsewhere is stopped from the CLI (`kill --dir`).

## Record and replay

```bash
python -m pradolab --record C:\tgdata --tradfi --quiet-bars    # raw trades -> WAL, thresholds -> meta/
python -m pradolab.record compact --root C:\tgdata             # closed hours -> Parquet segments
python -m pradolab.replay --root C:\tgdata --symbols BTCUSDT,ETHUSDT --start 2026-10-05T19:00 --end 2026-10-05T21:00 \
       --thresholds C:\tgdata\meta\exchange=binance_futures\thresholds-<time>.json --bars tick,volume,tick_run --speed 0
```

Keep the data directory outside OneDrive. Why files and not a database server: `docs/db_decision.md`; sizes and cloud cost: `docs/storage_cost.md`.

## Running the recorder long term

```bash
python -m pradolab.supervisor --root E:\tgdata -- --tradfi --quiet-bars      # keeps one recorder alive, restarts on crash
python -m pradolab.ctl status --root E:\tgdata                              # heartbeat of every recorder process
python -m pradolab.ctl reload --root E:\tgdata                              # after a code update: zero-gap handover
python -m pradolab.ctl stop   --root E:\tgdata                              # graceful stop (flushes queues and the WAL)
python -m pradolab.record compact --root E:\tgdata                          # closed hours (+5 min grace) -> Parquet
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
cd gofeed && go test ./... && go build -o tgfeed.exe .                                   # Go 1.25+ (go 1.21+ downloads it itself)
gofeed\tgfeed.exe --record E:\tgdata --writer-tag G --tradfi                              # standalone
python -m pradolab.supervisor --root E:\tgdata --feed-exe gofeed\tgfeed.exe -- --tradfi      # supervised; reload works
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

### Feed health dashboard (`monitoring/`, TG-48)

Prometheus and Grafana run on a Raspberry Pi 4 on the home network, not on this PC: the PC only serves its metrics on
its LAN address, and the Pi scrapes them every 5 s, keeps 5 years (a few MB a month) and shows the dashboard. A
healthchecks.io check watches the whole chain from outside.

**On the PC** (both PC and Pi need fixed LAN addresses: a DHCP reservation in the modem)
1. Firewall, once, in an admin PowerShell (`<PI_IP>` is the Pi's address):
   ```powershell
   New-NetFirewallRule -DisplayName 'PradoLab metrics for the Pi' -Direction Inbound -Action Allow -Protocol TCP -LocalPort 9101,9102 -RemoteAddress <PI_IP> -Profile Any
   ```
   If Windows then asks whether `tgfeed.exe` or `pythonw.exe` may use the network, allow private networks: Cancel adds
   a block rule, and block rules beat this one.
2. Until a gofeed with metrics goes live, the log tail exports the running recorder's status lines (from the repo
   root; it does not start at logon): `pythonw -m monitoring.logtail --addr <PC_IP>:9102`
3. gofeed with `--metrics-addr <PC_IP>:9101` serves `/metrics` itself (off without the flag; only loopback or private
   LAN addresses are accepted). Going live with it needs the user's approval, like any production exe change.

**On the Pi** (Raspberry Pi OS or Debian, arm64; Prometheus from Debian, Grafana from apt.grafana.com)
1. From the PC, copy the folder and a fresh history file (status lines since 2026-10-06, ~20 MB gzipped):
   ```powershell
   python -m monitoring.history
   ```
   ```powershell
   scp -r monitoring <user>@<PI_IP>:~/
   ```
   ```powershell
   scp E:\monitoring\history.om.gz <user>@<PI_IP>:~/monitoring/pi/
   ```
2. On the Pi: `cd ~/monitoring/pi && cp config.env.example config.env && nano config.env` (PC address, healthchecks
   ping URL, optional Telegram token and chat id; `config.env` is git-ignored), then `sudo bash install.sh`. It
   installs and starts everything, loads the history once (promtool), and prints the scrape targets; run it again
   after changing `config.env`.
3. Open `http://<PI_IP>:3000`: the dashboard "PradoLab · Feed sağlığı" is the home page and needs no login; sign in as
   `admin` / `admin` once and change the password. Grafana loads only its Prometheus plugin and downloads nothing.

**On this PC until the Pi is ready**: the same dashboard, alert rules and history on 127.0.0.1 only, from the
Prometheus 3.17.0 and Grafana OSS 13.4.0 Windows zips (SHA-256 checked) unpacked in `E:\monitoring`, data there too.
It reads the running recorder's log through the log tail; nothing starts at logon, and there is no healthchecks
watchdog or Telegram here. The first start loads `E:\monitoring\history.om.gz` (`python -m monitoring.history`).
```powershell
powershell -ExecutionPolicy Bypass -File monitoring\windows\start.ps1
```
```powershell
powershell -ExecutionPolicy Bypass -File monitoring\windows\stop.ps1
```
Then open http://127.0.0.1:3000 (no login needed to view).

**healthchecks.io**: create a check with period 1 minute and grace 3 minutes, put its ping URL in `config.env`, and
add an email or Telegram integration there. Every minute the Pi pings it if Prometheus has a non-zero msg/s from the
PC, and pings `/fail` (an alert at once) if not: recorder dead, PC off, or Prometheus down. A dead Pi or a dead home
internet sends nothing, and healthchecks.io alerts when the ping is late.

Two sources, picked with "Kaynak":
- `gofeed-log`: the log tail (msg/s and p99 lag per connection, queue, gaps, reconnects, disconnects). The history
  carries the same labels (`instance="pc"`), so past and live are one series. Lag lines of the Python recorder are
  often negative (its clock correction was off); excess lag, p99 minus the trailing 6 h median of p50, cancels a
  steady clock error.
- `gofeed`: the new endpoint, adding per connection the wire bytes (TLS, compressed), our ping's round trip (a ping
  every 5 s; the pong queues behind the data Binance has not sent yet) and TCP stats read with `SIO_TCP_INFO`
  (Windows 10 1703+, no admin rights): smoothed and minimum RTT, receive window, bytes that arrived out of order (a
  lost packet ahead of them), retransmission timeouts. The byte, ping and TCP panels always read this source, so they
  stay empty until it is live.

Panels, as listed in TG-47: excess lag per connection, its slope (ms per second: a growing queue at Binance, the
earliest warning; ~1000 means the data stopped), total msg/s against excess lag (both up = load; lag up at a normal
rate = the line or Binance), msg/s per connection, bytes/s, ping round trip, TCP, writer queue, gaps and disconnects.
While `research/netprobe.ps1` writes `E:\tgdata\logs\netprobe.csv`, the log tail also exports its pings (modem,
1.1.1.1, 8.8.8.8: highest per scrape and unanswered ones) and the PC's TCP segments resent and received (panels 9, 10).

Macro announcements (TG-54) show as yellow markers on every graph (toggle "Makro açıklamalar"), five minutes wide,
titled with the release (FOMC, CPI, NFP, PCE, GDP, ECB, TCMB; BoJ once its time is known). The log tail exports an
announcement for five minutes from its time (`--macro-root`, default `E:\tgdata`, newest snapshot of
`python -m pradolab.macro update`). `start.ps1` loads the ones since its last start into Prometheus (the first start:
the last 90 days), and `python -m monitoring.history` puts those of its log period in the history file for the Pi.
Labels carry no values, so updating the events does not add a second marker.

Alerts (Grafana > Alerting): "Bir bağlantının gecikmesi büyüyor" (a connection's p99 lag grows faster than 50 ms/s for
30 s) and "Bütün bağlantılar geride" (even the best connection over 1 s behind the baseline for 30 s). For Telegram:
talk to `@BotFather`, send `/newbot` and copy the token; send the new bot any message, open
`https://api.telegram.org/bot<TOKEN>/getUpdates` and take the number at `"chat":{"id":...}`; put both in `config.env`
and run `install.sh` again.

### Autostart and automatic compaction (Windows Task Scheduler)

`powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1` registers `PradoLab Recorder` (supervisor at logon)
and `PradoLab Compact` (hourly; closed hours + 5 min grace become Parquet; a WAL is deleted 48 h after its hour, only if
its segment reads back with the same row count). Compaction log: `E:\tgdata\logs\compact.log`. Remove with
`Unregister-ScheduledTask -TaskName 'PradoLab Recorder' -Confirm:$false` (same for `PradoLab Compact`).
Add `-Paper` for a third task, `PradoLab Paper`: the paper books (log: `E:\tgdata\logs\paper-books.log`).
Add `-AtBoot` (from an admin PowerShell) to start at boot whether or not anyone signs in: a Windows Update restart
that waits at the sign-in screen otherwise stops the recording until someone signs in (2026-12-10: 18 hours lost).
The tasks run while you are logged on (no admin rights needed); the machine must not sleep. `-Go` makes the recorder
task run the Go listener. The recorder task runs at normal priority: Task Scheduler's default (below normal) let
Windows throttle it into seconds of lag and disconnects.

## News and sentiment (`pradolab/news`)

A separate long-running process that collects news and posts from many keyless sources, normalizes them into one
schema, merges copies of the same story, tags topics and our symbols, scores sentiment, and serves a live stream.

```
sources (RSS/Atom, Bluesky Jetstream, GDELT, HTML lists, calendars, X*, Telegram MTProto*, JSON APIs*)
   │  async iterators of raw items, each with its own health, backoff and conditional GET
   ▼
raw archive (<root>/news/raw/raw-YYYY-MM-DD.jsonl.gz) → normalize → dedup → topics, symbols, sentiment
   ▼
SQLite WAL + FTS5 (<root>/news/news.db) → HTTP API + SSE on 127.0.0.1:8070 → page, `tail`, other processes
                                                                     (* need credentials, off by default)
```

It writes only under `<root>/news/` and never touches `control/` or the WAL files, so it runs next to the recorder.
Its dependencies live in a project venv, never in the global `C:\Python314` that runs the recorder:

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-news.txt
.venv\Scripts\python -m pradolab.news serve --root E:\tgdata          # http://127.0.0.1:8070 ; monitor line every 30 s
.venv\Scripts\pythonw -m pradolab.news serve --root E:\tgdata --log-file E:\tgdata\logs\news.log   # without a window, all day
.venv\Scripts\python -m pradolab.news sources                         # validate news_sources.toml
.venv\Scripts\python -m pradolab.news sources --test coindesk --root E:\tgdata   # fetch one source once, print items
.venv\Scripts\python -m pradolab.news tail --topic fed_rates          # follow the live stream in the terminal
.venv\Scripts\python -m pradolab.news search "rate decision" --root E:\tgdata --symbol BTCUSDT
```

API: `GET /api/news?since&until&topic&symbol&source&q&limit` (times in UTC ms or ISO 8601, `q` is an FTS5 query),
`GET /api/news/stream` (Server-Sent Events, same filters, resumes after `Last-Event-ID`), `GET /api/sources`
(status, last success, errors, items/h, p50/p95 latency, newest item's age, stale), `GET /api/events?from&to`
(calendar), `GET /api/topics`.
The server answers only when the Host header is `127.0.0.1:<port>` or `localhost:<port>` (no DNS rebinding). A
stream client that falls 1000 items behind is disconnected; its EventSource reconnects with `Last-Event-ID` and gets
the gap from the database.

Each item has `id, source_id, source_type, url (canonical), title, text, author, lang, published_at, received_at`
(UTC ms; latency = received − published), `symbols, topics, sentiment {score, label, model}, dedup_key,
first_seen_source, also_seen_in, raw`. Items from a source's first poll are marked `backfill` and left out of latency
figures. `url` is always http(s) or empty. A `published_at` more than 5 min after `received_at` (a poster's clock, a
local time read as UTC) is set to null.

- **Dedup:** the canonical URL (or the source's post id) is a unique key forever. Inside a 24 h window, a title from
  another source with the same normalized words, or a Jaccard similarity of at least 0.6, is the same story; both
  need identical numbers, each kept whole (TCMB "(2025-63)" vs "(2024-70)", CPI "3.2%" vs "2.3%"). The first copy
  keeps its time and `first_seen_source`; later sources are listed in `also_seen_in`. When a later copy comes from a
  source with a higher `trust` (official feeds 90, RSS 60, Telegram 40, Bluesky 20 by default), it takes over
  `source_id`, title, text, author, links and sentiment, so a random post linking to a CoinDesk article cannot stand
  in for CoinDesk. Simhash was dropped: on 10-word headlines one changed word flips ~10 of 64 bits.
- **Symbols:** from the newest `meta/exchange=binance_futures/thresholds-*.json` (reloaded when the recorder writes a
  new one): `$BTC`, pairs (`BTC/USDT`), tickers in capitals of 3+ letters, `(GS)` in parentheses, and names from
  `[symbols.aliases]` (`bitcoin = "BTC"`). Tickers that are words (ONE, OPEN, HOME, TRUMP …) link only as `$X` or a
  pair, and mostly-capitals lines ("TRUMP SAYS …") are skipped.
- **Topics:** rules in `[topics.<name>]`: `keywords` match whole words in any language, ignoring case and accents
  (Turkish ı/İ fold to i, a trailing `*` is a prefix), `regex` entries run case-insensitively.
- **Sentiment:** a pluggable scorer. Default `lexicon-v1`: a small finance/crypto/Turkish word list with negation,
  score = Σw / (Σ|w| + 1). `scorer = "finbert"` uses ProsusAI/finbert only if `transformers` and the model are
  already installed (it never downloads); otherwise it falls back to the lexicon. Each item records its scorer.

### Adding sources (no code changes)

Add a `[[source]]` table to `news_sources.toml` (unique `id`, `type`, optional `interval` in seconds, `lang`,
`enabled = false` to park it), then check it with `sources --test <id>`.

```toml
[[source]]                      # RSS or Atom; ETag/If-Modified-Since, per-host politeness and backoff are automatic
id = "my_feed"
type = "rss"
url = "https://example.com/feed.xml"
interval = 60

[[source]]                      # Telegram through https://t.me/s/<channel>: off, its licence forbids collecting (TG-67)
id = "tg_example"
type = "telegram_web"
channel = "channelname"
interval = 20

[[source]]                      # Bluesky Jetstream: handles/DIDs filter on the server, keywords on our side
id = "bsky_example"
type = "bluesky"
handles = ["reuters.com"]
keywords = ["$BTC", "FOMC"]

[[source]]                      # GDELT DOC 2.0 article search
id = "gdelt_example"
type = "gdelt"
query = '(stablecoin OR CBDC) sourcelang:english'
interval = 600

[[source]]                      # any site without a feed: CSS selectors (link, title, text, time are inside `item`)
id = "site_example"
type = "html"
url = "https://example.com/news"
item = "article.news"
link = "a"
time = "time"                   # optional; `time_attr` defaults to datetime
tz = 3                          # optional: hours east of UTC for times without an offset (here Istanbul)
trust = 60                      # optional: 0..100, the most trusted copy of a story wins
timeout = 10                    # optional: seconds per request (default 30, GDELT 60)
max_age = "2d"                  # optional: flagged stale when the newest item is older ("90m", "6h", "3d")

[[source]]                      # calendar: "fomc_html" (Fed meetings), "tcmb_ppk_html" (TCMB rate decisions;
                                # its url takes {year}), "ff_json" (a weekly macro JSON with forecasts)
id = "calendar_example"
type = "calendar"
format = "fomc_html"
url = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"

[[source]]                      # any JSON news API; ${VAR} comes from the environment or .env
id = "api_example"
type = "json_api"
url = "https://newsapi.org/v2/everything?q=bitcoin&apiKey=${NEWSAPI_KEY}"
items_path = "articles"
fields = { id = "url", text = "description", author = "source.name", published = "publishedAt" }
```

A calendar source stores events (`/api/events`) and emits an item when an event's `actual` appears; for the FOMC
calendar, the actual is the statement link on decision day, and for TCMB's PPK page the decision's press release link
(announced 14:00 Istanbul time).

**Staleness:** a feed that answers 200 but has nothing new is not healthy. Each source's health has `newest_at` (the
newest item's publish time, or receive time when the source gives none; copies of other sources' stories count) and
`newest_age_s`; with no item yet, the age counts from the source's start. When the age passes `max_age` the source is
`stale`: in `/api/sources`, in the page's health table and in the monitor line (`19 up / 3 down / 1 stale [...]`).
Defaults by type: rss 7d, html 3d, json_api 2d, Telegram 2d, gdelt/x/bluesky 1d; calendars are exempt. The seed
config sets tighter values per source (crypto RSS 12h, Bluesky 6-12h, Fed press 21d, TCMB speeches 60d).

### Enabling X and Telegram MTProto later

Both adapters are built and unit-tested with fakes, but **not live-tested**. Credentials go in the environment or in
`.env` (gitignored); the service reads `.env` only when an enabled source needs a variable, and never logs values.

- **X:** set `X_BEARER_TOKEN`, then uncomment the `type = "x"` block and list rules (`from:federalreserve`,
  `(FOMC OR Powell) lang:en`). Rules tagged `pradolab:<id>` are synced with X at start. The filtered stream needs a paid
  X API tier with streaming access. X is never scraped.
- **Telegram MTProto:** create an app at my.telegram.org, set `TG_API_ID` and `TG_API_HASH`, install `telethon` into
  the venv, run `python -m pradolab.news telegram-login --root E:\tgdata` once (it asks for the phone number, the code
  and the 2FA password in your terminal and saves a session file under `<root>/news/`), then uncomment the
  `type = "telegram_mtproto"` block. Posts get the same ids and URLs as `telegram_web`, so both dedupe together.

### Limits and choices

- Bloomberg's own feed needs a Terminal / B-PIPE licence, and Reuters/Dow Jones wires need contracts. This service
  uses public sources only.
- GDELT asks for at most one request per 5 s and refreshes every 15 min. On 2026-11-30 it refused this IP even 10 s
  apart (a "Please limit requests" text with HTTP 200, later plain HTTP 429). Both count as 429 here, and a 429 without
  Retry-After waits at least one poll interval.
- The weekly macro calendar feed (ForexFactory, `macro_calendar`) is switched off: its terms forbid copying the
  calendar, forecasts included (TG-54). It had no `actual` either. The `ff_json` code handles `actual` for any feed
  of that shape that has one.
- Binance's robots.txt disallows `/bapi/`, so Binance announcements come from its official Telegram channel.
- `t.me/s` works only for public channels with the web preview enabled, and it is polled (about 20 s), not pushed.
- The ECB's certificate chains to a root that the Windows store here lacks; `certifi` is loaded next to the system
  store to fix it.
- Resmî Gazete's index gives no time per entry, so its items have no latency. Bluesky authors are DIDs, not handles.
- resmigazete.gov.tr leaves about half of all connections hanging with no response (one IP, any User-Agent, home
  page and static day pages alike; measured 2026-11-30), while the rest answer in 0.1 s. The source uses
  `timeout = 10`, so a hung attempt fails fast and the backoff retries in ~30 s; `sources --test resmi_gazete` is a
  single attempt and fails about half the time.
- TCMB's `RSS/PPK+Kararlari` feed stopped at the December 2025 decision. Rate decisions come from the press feed
  (`tcmb_press`) and the yearly PPK page (`tcmb_ppk` calendar).
- Every fetch is capped at `[service] max_response_mb` (10 MB, measured after decompression), and redirects are
  followed by hand (at most 5), only to public http(s) hosts: a feed cannot make the service fetch 127.0.0.1 or the
  LAN. A failing raw-archive write (a locked file, a missing disk) is logged and retried; it never stops the sources.
- The lexicon scorer is fast but crude (unigrams, no sarcasm or context); use it as a tag, not a signal, until it is
  checked against price moves.
- Sources that ask for a contact User-Agent (SEC EDGAR) need `[service] user_agent` set by you; the default is the
  generic `PradoLab-news/0.1`.
