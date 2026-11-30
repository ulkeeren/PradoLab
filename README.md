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

### Autostart and automatic compaction (Windows Task Scheduler)

`powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1` registers `TGBot Recorder` (supervisor at logon)
and `TGBot Compact` (hourly; closed hours + 5 min grace become Parquet; a WAL is deleted 48 h after its hour, only if
its segment reads back with the same row count). Compaction log: `E:\tgdata\logs\compact.log`. Remove with
`Unregister-ScheduledTask -TaskName 'TGBot Recorder' -Confirm:$false` (same for `TGBot Compact`).
The tasks run while you are logged on (no admin rights needed); the machine must not sleep. `-Go` makes the recorder
task run the Go listener. The recorder task runs at normal priority: Task Scheduler's default (below normal) let
Windows throttle it into seconds of lag and disconnects.

## News and sentiment (`tgbot/news`)

A separate long-running process that collects news and posts from many keyless sources, normalizes them into one
schema, merges copies of the same story, tags topics and our symbols, scores sentiment, and serves a live stream.

```
sources (RSS/Atom, t.me/s, Bluesky Jetstream, GDELT, HTML lists, calendars, X*, Telegram MTProto*, JSON APIs*)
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
.venv\Scripts\python -m tgbot.news serve --root E:\tgdata          # http://127.0.0.1:8070 ; monitor line every 30 s
.venv\Scripts\python -m tgbot.news sources                         # validate news_sources.toml
.venv\Scripts\python -m tgbot.news sources --test coindesk --root E:\tgdata   # fetch one source once, print items
.venv\Scripts\python -m tgbot.news tail --topic fed_rates          # follow the live stream in the terminal
.venv\Scripts\python -m tgbot.news search "rate decision" --root E:\tgdata --symbol BTCUSDT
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

[[source]]                      # public Telegram channel through https://t.me/s/<channel> (no login)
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

[[source]]                      # calendar: "ff_json" (weekly macro JSON), "fomc_html" (Fed meetings),
                                # "tcmb_ppk_html" (TCMB rate decisions; its url takes {year})
id = "calendar_example"
type = "calendar"
format = "ff_json"
url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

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
  `(FOMC OR Powell) lang:en`). Rules tagged `tgbot:<id>` are synced with X at start. The filtered stream needs a paid
  X API tier with streaming access. X is never scraped.
- **Telegram MTProto:** create an app at my.telegram.org, set `TG_API_ID` and `TG_API_HASH`, install `telethon` into
  the venv, run `python -m tgbot.news telegram-login --root E:\tgdata` once (it asks for the phone number, the code
  and the 2FA password in your terminal and saves a session file under `<root>/news/`), then uncomment the
  `type = "telegram_mtproto"` block. Posts get the same ids and URLs as `telegram_web`, so both dedupe together.

### Limits and choices

- Bloomberg's own feed needs a Terminal / B-PIPE licence, and Reuters/Dow Jones wires need contracts. This service
  uses public sources only.
- GDELT asks for at most one request per 5 s and refreshes every 15 min. On 2026-11-30 it refused this IP even 10 s
  apart (a "Please limit requests" text with HTTP 200, later plain HTTP 429). Both count as 429 here, and a 429 without
  Retry-After waits at least one poll interval.
- The weekly macro calendar feed has time, country, impact, forecast and previous, but no `actual`, so it does not
  emit release items. The code handles `actual` for any feed that has one.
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
  generic `TGBot-news/0.1`.
