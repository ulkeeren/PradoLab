# desk: one live, simulated exchange for every strategy (TG-79)

`desk` (Rust) holds paper accounts and fills their orders against Binance's live public USDⓈ-M data: coins and the TradFi
perpetuals (SPY, QQQ, gold, silver, copper, oil, gas, EUR, GBP, JPY, single stocks). A strategy in any language connects by HTTP
on 127.0.0.1:8071 (`desk run --root E:/tgdata [--port 8071] [--dir DIR]`, `desk stop`; build: `engine/desk/build.ps1`). `view` (Rust, Ratatui) shows it in a terminal. There is no path to a real order: desk has no key and only reads.

All times are epoch ms UTC, all money USDT. Weights are signed fractions of the account's equity (0.1 = 10% long). JSON in and out.
An error is `{"error": "..."}` with status 400, 403 (not from this PC), 404, 409 (no order rules or fresh mark yet: send it
again) or 500 (not on the disk yet: send it again). An answer to PUT, POST and DELETE comes after the change is on the disk.

## Calls

`GET /health` -> `{"now", "started", "accounts", "symbols", "feed": {"connected", "last_ms", "lag_p50", "lag_p99", "reconnects", "bytes"},
"latency": {"order_ms", "measured": bool}, "pending"}`; `order_ms` = one way from here to the exchange.

`PUT /accounts/{name}` creates the account, or changes only its description if it exists (never its money):
`{"group": "trend", "strategy": "supertrend", "params": {}, "model": "rule" | "xgboost" | "ridge" | ..., "regime": null | "trend" |
"neutral" | "bull" | "bear", "market": "crypto" | "tradfi" | "all", "every": "day" | "hour" | "event", "balance": 10000, "leverage": 3,
"taker_bps": 5, "maker_bps": 2}`. A name is 1 to 80 of `A-Za-z0-9_.:=,@+-`. Everything but `group` and `strategy` has the default above.

`POST /targets` `{"batch": [{"account", "id", "decided_ms", "weights": {"BTCUSDT": 0.1}, "hold": false, "state": 1, "active": true}]}`
-> `{"accepted": [...], "duplicate": [...], "rejected": [{"account", "error"}]}`. desk trades the account to these weights with market
orders; a held symbol that is not named is closed; `hold: true` records the decision and trades nothing. `id` is the caller's key: the same
`id` twice for an account does nothing the second time (its last 200 are known). A new decision replaces the orders of the last one that are
still on their way. A change below the symbol's smallest order value is left alone. What reduces goes first where the margin needs it. `state` (-1, 0, 1 or null) and `active` (is the target regime on?) are kept for the view.

`POST /orders` `{"account", "id", "symbol", "side": "BUY" | "SELL", "type": "MARKET" | "LIMIT" | "STOP_MARKET" | "TAKE_PROFIT_MARKET",
"quantity" or "weight", "price", "stop_price", "reduce_only", "expires_ms", "group_id", "decided_ms"}` -> `{"id", "status": "accepted" | "duplicate"}`; what became of it is in the fills and events.
Stops trigger on the last trade price; one that would trigger on arrival is rejected. A reduce-only stop may wait for its position. Orders with the same `group_id` cancel each other once one fills
(one-cancels-other). `DELETE /accounts/{name}/orders/{id}` cancels, `order_ms` later: until
then it can still fill.

`GET /accounts` -> a list of rows: the description above plus `{"name", "created", "equity", "balance", "pnl", "pnl_day", "ret", "max_dd", "gross", "net",
"fees", "funding", "delay", "spread", "slippage", "fills", "positions", "orders", "decided_ms", "state", "active", "error"}`. Costs are > 0 when paid. `ret` and `max_dd` are
fractions (0.05 = 5%), `gross` and `net` are multiples of equity; the row also has `leverage`.
`positions` and `orders` are counts here.

`GET /accounts/{name}` -> the row, with `"positions": [{"symbol", "qty", "entry", "mark", "upnl", "weight", "liquidation"}]`, `"orders": [{"id", "symbol", "side", "type", "qty",
"filled", "price", "stop_price", "reduce_only", "status": "sent" | "open" | "armed" | "triggered", "time", "expires_ms", "group_id"}]`,
`"recent": [last 50 fills]`, `"equity_hourly": [[ms, equity], ...]`.

`GET /fills?after=SEQ&limit=500` and `GET /events?after=SEQ&limit=500` -> rows with a growing `seq`. A fill: `{"seq", "time", "account", "symbol", "side", "qty",
"price", "fee", "maker", "delay", "spread", "slippage", "realized", "decided_ms", "order_id"}`, for a liquidation also `"liquidation"` (the margin it took).
`order_id` is the `id` of the order or of the decision. An event: `{"seq", "time", "account", "kind", "text"}`, kinds
`decision`, `reject`, `funding`, `liquidation`, `expired` (also cancelled), `gap` (its `account` can be null), `gone` (delisted, closed at the last mark).

`GET /marks` -> `{"BTCUSDT": {"mark", "rate", "next_funding", "time"}}`.

`GET /ws`: a WebSocket for live strategies. Send `{"symbols": ["BTCUSDT"], "channels": ["trade", "book", "mark"]}`, receive
`{"channel", "symbol", "time", "local", ...}`: trade `price, qty, buyer_maker`; book `bids, asks` (20 levels, `[[price, qty], ...]`); mark `mark, rate, next_funding`.
A new message replaces the subscription; at most 100 books and trade streams for one client. A slow client loses messages and is told so.

## What makes it real

- An order leaves at the local time of the call, reaches the exchange `order_ms` later and meets the first book whose exchange time is not
  older than that. When the symbol's book was not open yet, the first book desk gets counts as what the caller saw, and `order_ms` runs from
  there; a strategy that must be fast keeps the book open with /ws. The mid moving meanwhile is `delay`, half the bid-ask spread is `spread`, eating deeper levels is `slippage`; with the fee they are the
  whole distance from the mid at the decision.
- Lot step, tick, minimum quantity and value from `exchangeInfo`; margin tiers and liquidation as in `pradolab/paper/core.py`; funding at the rate and mark of
  each settlement. A resting limit fills only when a trade prints strictly through it, up to that trade's size.
- An order for more than the stream's 20 levels waits for a REST book of 100 or 500; more than that is rejected.
- Books are open for at most 100 symbols at once, the orders of others wait (60 accounts x 150 symbols: half filled in 2 s, all in 14 s,
  the last ones in quiet symbols whose stream says nothing until REST is asked).
- Accounts do not compete with each other for the same book: each is its own what-if.
- Nothing is sized or filled on a book or mark older than 5 seconds (10 for the mark of the margin check). An order that was on its way when desk
  stopped meets the first book after the restart; `gap` says so. Trades printed while desk was off fill nothing. After a gap (sleep, power cut) funding settlements missed are charged at their real rates, liquidations
  are checked, and events say so.

Files: `ROOT/desk/` (or DIR): `state.json` (replaced atomically), `fills.jsonl`, `events.jsonl`, `equity.jsonl` (hourly, all accounts). A restart goes on where it was.
