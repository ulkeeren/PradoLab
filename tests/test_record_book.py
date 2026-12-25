"""The order book recorder (pradolab/record/book.py, TG-75): what goes to disk, and what happens when things break."""
import asyncio
import json
import os

import pyarrow.parquet as pq
import pytest
from websockets.asyncio.server import serve

from pradolab.record import book

T0 = 1_798_156_800_000  # 2026-12-25 00:00 UTC


def message(symbol, ts, bid=100.0):
    side = lambda step: [[str(bid + step * k), str(k + 1)] for k in range(3)]  # noqa: E731
    asks = [[str(bid + 0.5 + k), "2.5"] for k in range(3)]
    return json.dumps({"stream": f"{symbol.lower()}@depth20@500ms", "data": {
        "e": "depthUpdate", "E": ts + 3, "T": ts, "s": symbol, "b": side(-1), "a": asks}})


def files(root):
    return sorted(os.path.join(d, f) for d, _, names in os.walk(root) for f in names)


def test_a_snapshot_becomes_one_row_per_level_sorted_by_symbol_and_time(tmp_path):
    rows = [book.snapshot(message(s, T0 + ms, b)) for s, ms, b in (("ETHUSDT", 500, 10), ("BTCUSDT", 700, 100),
                                                                 ("ETHUSDT", 0, 9))]
    path = book.write(tmp_path, rows)
    assert os.path.relpath(path, tmp_path).replace("\\", "/") == \
        f"book/exchange=binance_futures/date=2026-12-25/hour=00/part-{T0 + 500}.parquet"
    t = pq.ParquetFile(path).read().to_pydict()
    assert list(zip(t["symbol"], t["ts"]))[::6] == [("BTCUSDT", T0 + 700), ("ETHUSDT", T0), ("ETHUSDT", T0 + 500)]
    assert t["bid"][:6] == [True] * 3 + [False] * 3 and t["level"][:6] == [0, 1, 2, 0, 1, 2]
    assert t["price"][:6] == [100, 99, 98, 100.5, 101.5, 102.5] and t["qty"][:6] == [1, 2, 3, 2.5, 2.5, 2.5]


def test_an_empty_side_is_no_row(tmp_path):
    m = json.loads(message("QQQUSDT", T0))
    m["data"]["b"] = []
    t = pq.ParquetFile(book.write(tmp_path, [book.snapshot(json.dumps(m))])).read()
    assert t["bid"].to_pylist() == [False] * 3


def test_a_new_file_starts_every_five_minutes(tmp_path):
    b = book.Book(tmp_path)
    assert not b.add(book.snapshot(message("BTCUSDT", T0 + 1000)))
    assert not b.add(book.snapshot(message("BTCUSDT", T0 + 299_999)))
    assert b.add(book.snapshot(message("BTCUSDT", T0 + 300_000)))
    b.flush()
    assert [os.path.basename(f) for f in files(tmp_path)] == [f"part-{T0 + 1000}.parquet"] and len(b.rows) == 1


def test_what_the_disk_refuses_is_written_later_and_the_oldest_goes_when_it_lasts(tmp_path, monkeypatch):
    b, free = book.Book(tmp_path), book.MIN_FREE
    monkeypatch.setattr(book, "MIN_FREE", 1 << 60)  # a full disk
    for k in range(book.KEEP + 3):
        if b.add(book.snapshot(message("BTCUSDT", T0 + k * 300_000))):
            b.flush()
    assert files(tmp_path) == [] and len(b.waiting) == book.KEEP
    monkeypatch.setattr(book, "MIN_FREE", min(free, 1))
    b.flush()
    assert len(files(tmp_path)) == book.KEEP and not b.waiting
    assert files(tmp_path)[-1].endswith(f"part-{T0 + (book.KEEP + 1) * 300_000}.parquet")  # the newest complete one


def test_it_connects_again_after_nonsense_and_after_a_silence_and_keeps_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(book, "MIN_FREE", 1)

    async def run():
        visits, third = [], asyncio.Event()

        async def feed(ws):
            visits.append(1)
            await ws.send(message("BTCUSDT", T0 + len(visits) * 1000))
            if len(visits) == 1:
                await ws.send('{"error": {"code": 1}}')  # not a book: a new connection, not the end
                await asyncio.sleep(5)
            elif len(visits) == 2:
                await asyncio.sleep(5)  # says nothing more, but stays connected
            elif len(visits) == 3:
                third.set()
                await asyncio.sleep(5)

        async with serve(feed, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            job = asyncio.create_task(book.record(tmp_path, f"ws://127.0.0.1:{port}/", silent_s=0.3, wait_s=0.01))
            await asyncio.wait_for(third.wait(), 10)
            await asyncio.sleep(0.1)
            job.cancel()
            with pytest.raises(asyncio.CancelledError):
                await job

    asyncio.run(run())
    (path,) = files(tmp_path)  # stopping writes what is in memory
    assert sorted(set(pq.ParquetFile(path).read()["ts"].to_pylist())) == [T0 + 1000, T0 + 2000, T0 + 3000]


def test_the_address_asks_for_twenty_levels_of_twenty_symbols():
    assert len(set(book.SYMBOLS)) == 20 and book.URL.count("@depth20@500ms") == 20 and "btcusdt@depth20@500ms" in book.URL
