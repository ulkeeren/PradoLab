import hashlib
import io
import json
import urllib.error
import zipfile

import numpy as np
import pytest

from tgbot.backtest.data import LoadStats, exchanges, hour_trades, iter_trades, recorded_range, recorded_symbols
from tgbot.record import backfill
from tgbot.record.backfill import PauseRule, Stopped, Throttle, fetch, hour_tables, parse_signal
from tgbot.record.quality import compare, overlap_qc
from tgbot.record.store import compact_hour
from tgbot.record.vision import load_manifest, write_hour
from tgbot.record.wal import HOUR_MS, WalWriter

T0 = 1_700_000_000_000 // HOUR_MS * HOUR_MS  # 2023-11-14 22:00 UTC


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


# --- throttle ------------------------------------------------------------------------------------------------------

def test_throttle_holds_the_average_rate_after_one_burst():
    clock = FakeClock()
    th = Throttle(1000, clock=clock, sleep=clock.sleep)  # 1000 B/s, burst 1000 B
    for _ in range(50):
        th.take(100)
    assert clock.t == pytest.approx(4.0)  # 5000 B: the first 1000 free, the rest at 1000 B/s
    clock.t += 100  # idle time refills only up to the burst
    th.take(3000)
    assert clock.t == pytest.approx(106.0)


# --- pause rule ----------------------------------------------------------------------------------------------------

def sig(p99=150, gaps=0, reconnects=0, file="tgbot-A-1.log", queue=0):
    return {"file": file, "p99_ms": p99, "gaps": gaps, "reconnects": reconnects, "queue": queue}


def test_signal_line_is_parsed():
    line = ("2026/12/01 17:34:51.573807 1569 msg/s | feed lag p50=133ms p99=2135ms | queue=0 | recorded=153457322 "
            "failed=0 gaps=7 reconnects=2 bad=0 | shards 4/4")
    assert parse_signal(line) == {"p99_ms": 2135, "gaps": 7, "reconnects": 2, "queue": 0}
    py = ("1569 msg/s | feed lag p50=133ms p99=210ms | backlog=[3, 1200] | bars=5 gaps=0 reconnects=0 | sink written=1")
    assert parse_signal(py) == {"p99_ms": 210, "gaps": 0, "reconnects": 0, "queue": 1203}
    assert parse_signal("2026/12/01 local clock is 1989ms behind Binance") is None


def test_pause_rule_pauses_on_lag_gaps_and_reconnects_and_resumes_after_quiet():
    r = PauseRule(max_p99_ms=2000, quiet_s=60)
    assert r.update(sig(), 0) is None and not r.paused
    assert "lag" in r.update(sig(p99=2500), 10) and r.paused
    assert r.update(sig(), 40) is None and r.paused  # quiet for 30 s only
    assert "resum" in r.update(sig(), 70) and not r.paused
    assert "gaps" in r.update(sig(gaps=3), 80) and r.paused
    assert r.update(sig(gaps=3), 100) is None and r.paused
    assert r.update(sig(gaps=3), 140) and not r.paused  # counters stopped growing 60 s ago
    assert "reconnects" in r.update(sig(gaps=3, reconnects=1), 150) and r.paused
    r.update(sig(gaps=3, reconnects=1), 300)
    assert not r.paused
    # a new recorder process (new log) restarts its counters at 0: a new baseline, not a reason to pause
    assert r.update(sig(gaps=0, file="tgbot-A-2.log"), 310) is None and not r.paused
    assert r.update(sig(gaps=1, file="tgbot-A-2.log"), 320) and r.paused
    assert r.pauses == 4
    r.update(None, 400)  # no fresh recorder line: no evidence of harm, the quiet clock keeps running
    assert not r.paused
    assert "write queue" in r.update(sig(gaps=1, file="tgbot-A-2.log", queue=5000), 410) and r.paused


def test_gate_waits_while_paused_and_stops_on_the_stop_file(tmp_path):
    clock = FakeClock()
    signals = iter([sig(p99=5000), sig(p99=5000), sig(), sig(), sig(), sig()])
    gate = backfill.Gate(tmp_path, Throttle(10**9), PauseRule(quiet_s=20), tmp_path / "stop", min_free=0, poll_s=10,
                         signal=lambda root: next(signals), clock=clock, sleep=clock.sleep)
    gate.take(10)
    assert clock.t == pytest.approx(30)  # bad readings at 0 and 10, resumed 20 s after the last one
    assert gate.downloaded == 10
    (tmp_path / "stop").write_text("")
    with pytest.raises(Stopped):
        clock.t += 60
        gate.take(10)


# --- download and SHA check ----------------------------------------------------------------------------------------

class FakeResponse(io.BytesIO):
    def __init__(self, data, status=200):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class FakeServer:
    """Serves `files` like data.binance.vision (with .CHECKSUM files and Range requests); the first transfer of a
    file can be cut after `cut` bytes."""

    def __init__(self, files, cut=None):
        self.files, self.cut, self.ranges = files, cut, []

    def __call__(self, req, timeout=None):
        url = req.full_url
        if url.endswith(".CHECKSUM"):
            body = self.files.get(url[: -len(".CHECKSUM")])
            if body is None:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return FakeResponse(f"{hashlib.sha256(body).hexdigest()}  x.zip\n".encode())
        if url not in self.files:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        body, rng = self.files[url], req.get_header("Range")
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        self.ranges.append(start)
        if self.cut:
            cut, self.cut = self.cut, None

            class Cut(FakeResponse):
                def read(self, n=-1):
                    if self.tell() >= cut:
                        raise ConnectionResetError("cut")
                    return super().read(min(n, cut - self.tell()) if n and n > 0 else cut - self.tell())
            return Cut(body[start:], 206 if start else 200)
        return FakeResponse(body[start:], 206 if start else 200)


class NoGate:
    downloaded = 0

    def check(self):
        pass

    def take(self, n):
        self.downloaded += n


def test_fetch_verifies_sha_resumes_a_cut_transfer_and_reports_404(tmp_path, monkeypatch):
    monkeypatch.setattr(backfill.time, "sleep", lambda s: None)
    body = bytes(range(256)) * 1000
    srv = FakeServer({"https://x/a.zip": body}, cut=70_000)
    assert fetch("https://x/a.zip", tmp_path / "a.zip", NoGate(), opener=srv, chunk=4096)
    assert (tmp_path / "a.zip").read_bytes() == body and srv.ranges[0] == 0 and srv.ranges[1] > 0  # resumed
    assert not fetch("https://x/missing.zip", tmp_path / "m.zip", NoGate(), opener=srv)

    class Corrupt(FakeServer):
        def __call__(self, req, timeout=None):
            r = super().__call__(req, timeout)
            return r if req.full_url.endswith(".CHECKSUM") else FakeResponse(b"x" + r.read()[1:])
    with pytest.raises(ValueError, match="SHA-256"):
        fetch("https://x/a.zip", tmp_path / "b.zip", NoGate(), opener=Corrupt({"https://x/a.zip": body}))
    assert not (tmp_path / "b.zip").exists() and not (tmp_path / "b.zip.part").exists()


# --- monthly file parser ------------------------------------------------------------------------------------------

def agg_zip(rows, header=True, micros=False) -> bytes:
    lines = ["agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker"] if header else []
    for agg, ts, price in rows:
        lines.append(f"{agg},{price},0.5,{agg * 10},{agg * 10 + 1},{ts * 1000 if micros else ts},{str(agg % 2 == 0).lower()}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("X-aggTrades-2023-11.csv", "\n".join(lines) + "\n")
    return buf.getvalue()


def month_rows(n=3000, hours=3, first_agg=1, t0=T0):
    return [(first_agg + i, t0 + i * (hours * HOUR_MS // n), 100.0 + i % 7) for i in range(n)]


@pytest.mark.parametrize("header,micros", [(True, False), (False, True)])
def test_hour_tables_streams_a_monthly_file_hour_by_hour(tmp_path, header, micros):
    rows = month_rows()
    rows.insert(10, rows[9])  # a duplicated trade is dropped
    path = tmp_path / "m.zip"
    path.write_bytes(agg_zip(rows, header, micros))
    got = list(hour_tables(path, block_size=4096))  # many small blocks: hours span several batches
    assert [h for h, _ in got] == [T0, T0 + HOUR_MS, T0 + 2 * HOUR_MS]
    assert sum(len(t) for _, t in got) == 3000
    agg = np.concatenate([t["agg_id"].to_numpy() for _, t in got])
    assert (np.diff(agg) == 1).all()
    assert all((t["ts"].to_numpy() // HOUR_MS * HOUR_MS == h).all() for h, t in got)
    assert got[0][1]["is_sell"].to_pylist()[:2] == [False, True] and got[0][1]["last_id"].to_pylist()[0] == 11


# --- resume -------------------------------------------------------------------------------------------------------

def test_trades_backfill_resumes_after_an_interruption(tmp_path):
    inv = {"AAA": {"2023-11": 1, "2023-12": 1}, "BBB": {"2023-12": 1}}
    data = {("AAA", "2023-11"): month_rows(600, 2, 1, T0), ("AAA", "2023-12"): month_rows(600, 2, 601, T0 + 30 * 24 * HOUR_MS),
            ("BBB", "2023-12"): month_rows(300, 2, 5, T0 + 30 * 24 * HOUR_MS)}
    calls = []

    def fake_fetch(url, dest, gate, stop_at=None):
        sym, month = url.rsplit("/", 1)[1].removesuffix(".zip").split("-aggTrades-")
        calls.append((sym, month))
        if (sym, month) == stop_at:
            raise Stopped("stop file")
        with open(dest, "wb") as f:
            f.write(agg_zip(data[sym, month]))
        return True

    state = {}
    with pytest.raises(Stopped):
        backfill.backfill_trades(tmp_path, inv, ["AAA", "BBB"], NoGate(), state, budget=10**12, min_free=0,
                                 fetch=lambda u, d, g: fake_fetch(u, d, g, stop_at=("AAA", "2023-11")))
    assert state["trades"] == {"AAA": ["2023-12"], "BBB": ["2023-12"]}  # newest month first, saved before the stop
    saved = json.loads((tmp_path / "meta" / "backfill-state.json").read_text())
    assert saved["trades"] == state["trades"]
    calls.clear()
    state = backfill.load_state(tmp_path)
    backfill.backfill_trades(tmp_path, inv, ["AAA", "BBB"], NoGate(), state, budget=10**12, min_free=0, fetch=fake_fetch)
    assert calls == [("AAA", "2023-11")]
    stats = LoadStats()
    n = {s: 0 for s in ("AAA", "BBB")}
    for groups in iter_trades(tmp_path, backfill.HIST, stats=stats):
        for s, c in groups.items():
            n[s] += len(c["agg_id"])
    assert n == {"AAA": 1200, "BBB": 300}
    assert load_manifest(tmp_path)["AAA"][0] == "2023-11-14"
    assert not list((tmp_path / "meta" / "backfill-tmp").glob("*.zip"))  # merged months' zips are removed


# --- quality check and union ---------------------------------------------------------------------------------------

def trade(sym, agg, ts, price=100.0, qty=1.0, sell=False):
    return (sym, agg, price, qty, agg * 10, agg * 10, ts, sell)


def cols(rows):
    return {"agg_id": np.array([r[1] for r in rows]), "price": np.array([r[2] for r in rows]),
            "qty": np.array([r[3] for r in rows]), "first_id": np.array([r[4] for r in rows]),
            "last_id": np.array([r[5] for r in rows]), "ts": np.array([r[6] for r in rows]),
            "is_sell": np.array([r[7] for r in rows])}


def test_compare_finds_recorder_gaps_extras_and_field_mismatches():
    hist = cols([trade("A", i, T0 + i) for i in range(1, 11)])
    live = [trade("A", i, T0 + i) for i in range(1, 11) if i not in (4, 5)] + [trade("A", 99, T0 + 99)]
    live[0] = trade("A", 1, T0 + 1, price=100.5)
    assert compare(cols(live), hist) == {"live": 9, "hist": 10, "missing": 2, "extra": 1, "differ": 1}
    assert compare(None, hist) == {"live": 0, "hist": 10, "missing": 10, "extra": 0, "differ": 0}


def write_pair(root):
    """Live 'ex' with a gap (agg 4-5) and a different price for agg 1; complete history 'ex_hist' a day longer."""
    live = [trade("AAA", i, T0 + 24 * HOUR_MS + i * 1000) for i in range(1, 11) if i not in (4, 5)]
    live[0] = trade("AAA", 1, T0 + 24 * HOUR_MS + 1000, price=101.0)
    WalWriter(root, "ex", fsync=False).write(live)
    compact_hour(root, "ex", T0 + 24 * HOUR_MS)
    import pyarrow as pa

    def table(rows):
        c = cols(rows)
        return pa.table({k: pa.array(c[k]) for k in ("agg_id", "price", "qty", "first_id", "last_id", "ts", "is_sell")})
    write_hour(root, T0, {"AAA": table([trade("AAA", 1000 + i, T0 + i * 1000) for i in range(10)])}, "ex_hist")
    write_hour(root, T0 + 24 * HOUR_MS, {"AAA": table([trade("AAA", i, T0 + 24 * HOUR_MS + i * 1000) for i in range(1, 11)])},
               "ex_hist")
    (root / "meta" / "exchange=ex_hist").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "exchange=ex_hist" / "imported.json").write_text(json.dumps({"AAA": ["2023-11-14", "2023-11-15"]}))


def test_overlap_qc_reports_gap_hours_and_mismatches(tmp_path):
    write_pair(tmp_path)
    rep = overlap_qc(tmp_path, "ex", "ex_hist", T0, T0 + 48 * HOUR_MS)
    assert rep["totals"] == {"hours": 1, "live": 8, "hist": 10, "missing": 2, "extra": 0, "differ": 1}
    assert rep["gap_hours"] == [{"hour": "2023-11-15 22:00", "missing": 2, "symbols": {"AAA": 2}}]
    assert rep["symbols"]["AAA"]["missing"] == 2 and rep["differ"][0]["symbol"] == "AAA"


def test_union_of_history_and_live_has_no_duplicates_and_prefers_live(tmp_path):
    write_pair(tmp_path)
    ex = "ex+ex_hist"
    assert ex in exchanges(tmp_path) and recorded_symbols(tmp_path, ex) == ["AAA"]
    assert recorded_range(tmp_path, ex) == (T0, T0 + 25 * HOUR_MS)
    g = hour_trades(tmp_path, ex, T0 + 24 * HOUR_MS)["AAA"]
    assert g["agg_id"].tolist() == list(range(1, 11))  # history filled the recorder's gap, nothing twice
    assert g["price"][0] == 101.0  # live wins where both have the trade
    assert hour_trades(tmp_path, "ex_hist+ex", T0 + 24 * HOUR_MS)["AAA"]["price"][0] == 100.0  # listed first wins
    stats = LoadStats()
    total = sum(len(c["agg_id"]) for groups in iter_trades(tmp_path, ex, stats=stats) for c in groups.values())
    assert total == 20 and stats.hours == 2 and len(stats.missing_hours) == 23  # the day between: neither source


def test_download_connections_use_the_small_receive_window():
    # http.client sets _create_connection on the instance in __init__; a class attribute alone was silently ignored
    assert backfill._Conn("example.invalid")._create_connection is backfill._small_window


def test_mark_backfill_retries_months_vision_has_not_published(tmp_path):
    def mark_zip(t0):
        rows = "\n".join(f"{t0 + i * 60_000},1.0,2.0,0.5,1.5,0,{t0 + i * 60_000 + 59_999},0,1,0,0,0" for i in range(3))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("X-1m.csv", "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
                                   "taker_buy_volume,taker_buy_quote_volume,ignore\n" + rows + "\n")
        return buf.getvalue()

    published = {"2023-10": T0 - 40 * 24 * HOUR_MS}
    published.update({f"2023-09-{d:02d}": T0 - (80 - d) * 24 * HOUR_MS for d in range(1, 31)})  # dailies only

    def fake_fetch(url, dest, gate):
        month = url.rsplit("-1m-", 1)[1].removesuffix(".zip")
        if month not in published:
            return False
        with open(dest, "wb") as f:
            f.write(mark_zip(published[month]))
        return True

    inv, state = {"AAA": {"2023-09": 1, "2023-10": 1, "2023-11": 1}}, {}
    backfill.backfill_mark(tmp_path, ["AAA"], inv, NoGate(), state, fetch=fake_fetch)
    assert state["mark"] == {"AAA": ["2023-09", "2023-10"]}  # September from its daily files; November not there yet
    published["2023-11"] = T0
    backfill.backfill_mark(tmp_path, ["AAA"], inv, NoGate(), state, fetch=fake_fetch)
    assert state["mark"] == {"AAA": ["2023-09", "2023-10", "2023-11"]}
    m = backfill.futures.load_mark(tmp_path, backfill.VENUE, "AAA")
    assert len(m["ts"]) == 3 * 30 + 6 and m["high"].max() == 2.0
