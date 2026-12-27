"""python -m pradolab.record.book --root E:\\tgdata [--log-file E:\\tgdata\\logs\\book.log]

Records the best 20 bids and asks of 20 perps, twice a second, day and night (TG-75). Since TG-88 the recorder is the Go
program gofeed/book.go; this starts it and stays with it, so that the scheduled task and its stop work as before. Build it with
`cd gofeed; go build -o tgbook.exe .`: the trade recorder's program under a name of its own, so that either can be built while
the other runs.

Layout: ROOT/book/exchange=binance_futures/date=YYYY-MM-DD/hour=HH/part-<first ts>.parquet, a file every five minutes, so a
power cut costs five minutes at most. One row per level, sorted by symbol, time, side and level:
    symbol, ts (the exchange's time of the snapshot, UTC ms), bid (True: a bid), level (0 = best), price, qty
Read a day with `pyarrow.parquet.read_table(".../date=2026-12-26", filters=[("symbol", "=", "BTCUSDT")])`.

- Measured on 2026-12-25: 36 messages and 0.12 Mbit a second, about 0.25 GB a day.
- shortcut: 288 small files a day; join them per day when reading gets slow.
"""
import subprocess
import sys
from pathlib import Path

EXE = Path(__file__).resolve().parents[2] / "gofeed" / "tgbook.exe"


def main() -> int:
    # its standard input is a pipe from here: when this process ends in any way, the recorder sees it close, writes what it
    # holds and ends too, so that two of them never run
    return subprocess.Popen([EXE, "book", *sys.argv[1:], "--with-parent"], stdin=subprocess.PIPE,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).wait()


if __name__ == "__main__":
    sys.exit(main())
