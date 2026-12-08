# engine: Go vs Rust vs C++ tick-to-order (TG-42)

The same hot path written three times, measured against one local mock exchange, to choose the language of
PradoLab's execution desk on numbers instead of reputation.

**Hot path (identical in all three):** read a Binance `bookTicker` from a WebSocket, parse bid/ask into int64 fixed
point, strategy (buy at the ask when the mid rises, sell at the bid when it falls), risk check (worst-case position
with orders in flight, notional per order), build a Binance WS API `order.place`, sign it with HMAC-SHA256, send it.
Acks come back on a second thread and release the order's reserved position. No allocation on the hot path.

| | WebSocket | HMAC | Clock |
|---|---|---|---|
| Go (`cmd/goeng`) | gorilla/websocket | crypto/hmac | QueryPerformanceCounter (`clock/`) |
| Rust (`rust/`) | tungstenite 0.26 | hmac 0.12 + sha2 | `Instant` (QPC) |
| C++ (`cpp/`) | hand-written over Winsock | hand-written SHA-256 | `steady_clock` (QPC) |

**mockex (`cmd/mockex`):** sends one tick, waits for the order it triggers, records the time between the two
(tick-to-order: tick write → loopback → engine → loopback → order read), verifies the signature, acks, then sends the
next tick. Nothing ever queues, so the number is pure latency. `engine_internal` is the engine's own time from a
fully read tick to its `send` returning.

```powershell
.\build.ps1          # Go, Rust (rustup, x86_64-pc-windows-gnu), C++ (g++ 16)
.\bench.ps1 -Runs 3  # 10k warmup + 100k measured ticks per run
```

## Results (2026-12-08, this PC, Windows 11, recorder and backfill running alongside)

Tick-to-order in µs, three interleaved runs of 100,000 ticks each (range across runs):

| | p50 | p90 | p99 | p99.9 | engine internal p50 |
|---|---|---|---|---|---|
| Go | 28–36 | 40–54 | 62–83 | 92–125 | 15–19 |
| Rust | 29–39 | 40–56 | 62–83 | 94–123 | 15–20 |
| C++ | 29–37 | 41–54 | 63–82 | 99–126 | 15–21 |

The three are indistinguishable: the run-to-run spread (about 8 µs at p50) is larger than any gap between
languages. Every signature checked out (`bad = 0`). The maxima (0.6–1.7 ms) are Windows scheduling, in every language.

**Against the network:** a TCP round trip from this PC to Binance's order and stream hosts (`ws-fapi`, `fstream`,
in Tokyo) is ~285–290 ms (p50 of 15 connects; `fapi.binance.com` answers in 15 ms only because it is a CDN edge,
the order still travels to Tokyo). The whole engine is ~30 µs of that: 0.01%. A language switch moves less than
a millisecond; a server next to Binance in Tokyo would cut ~280 ms.

**What this does not cover:** TLS (real Binance needs it; it adds a few µs per message in every language), JSON
heavier than one bookTicker, many symbols at once, and GC under a large live heap (Go's pauses would show in p99.9
there, not in this allocation-free loop).
