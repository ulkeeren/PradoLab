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

`--bars` picks the kinds: `tick,volume,dollar` (default) and the run bars `tick_run,volume_run,dollar_run`
(López de Prado, AFML 2.3.2.2: close when the longer buy/sell run exceeds its EWMA expectation; the first bar is a warm-up).

## Record and replay

```bash
python -m tgbot --record C:\tgdata --tradfi --quiet-bars    # raw trades -> WAL, thresholds -> meta/
python -m tgbot.record compact --root C:\tgdata             # closed hours -> Parquet segments
python -m tgbot.replay --root C:\tgdata --symbols BTCUSDT,ETHUSDT --start 2026-10-05T19:00 --end 2026-10-05T21:00 \
       --thresholds C:\tgdata\meta\exchange=binance_futures\thresholds-<time>.json --bars tick,volume,tick_run --speed 0
```

Keep the data directory outside OneDrive. Why files and not a database server: `docs/db_decision.md`; sizes and cloud cost: `docs/storage_cost.md`.
