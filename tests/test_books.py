import json
import os
import signal
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from pradolab.paper.core import Paper
from pradolab.record.store import atomic_write
from pradolab.xs import books
from pradolab.xs.books import BALANCE, DAY_MS, HOUR_MS, MINUTE_MS, Runner
from pradolab.xs.panel import DailyPanel

D0 = 20_000 * DAY_MS  # a midnight
CN = "\u5e01\u5b89USDT"  # Binance lists perps with Chinese names


class Crash(BaseException):
    """A power cut: nothing in books.py may catch it."""


class Venue:
    """Binance's public GETs. Funding every 8 h: `rate` is what premiumIndex shows, `real` what a settlement charges
    ({time: (rate, mark)}, "" for a settlement without a mark)."""

    def __init__(self, **marks):
        self.now, self.marks, self.rate, self.real = D0, {"BTCUSDT": 50_000.0, **marks}, 0.0001, {}
        self.status, self.step, self.size, self.calls, self.down = {}, "0.001", 1e6, [], ()
        self.settled = lambda t: t % (8 * HOUR_MS) == 0

    def get(self, url):  # no body argument: anything but a GET would fail here
        u = urlsplit(url)
        path, q = u.path.rsplit("/", 1)[1], {k: v[0] for k, v in parse_qs(u.query).items()}
        self.calls.append((path, q.get("symbol")))
        assert u.netloc == "fapi.binance.com" and "signature" not in q
        if path in self.down:
            raise OSError(f"{path} is down")
        if path == "premiumIndex":
            nxt = next(t for t in range(self.now // HOUR_MS * HOUR_MS + HOUR_MS, self.now + 2 * DAY_MS, HOUR_MS)
                       if self.settled(t))
            return [{"symbol": s, "markPrice": str(m), "lastFundingRate": str(self.rate), "nextFundingTime": nxt}
                    for s, m in self.marks.items()]
        if path == "exchangeInfo":
            return {"symbols": [{"symbol": s, "status": self.status.get(s, "TRADING"), "filters": [
                {"filterType": "LOT_SIZE", "stepSize": self.step}, {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                {"filterType": "MIN_NOTIONAL", "notional": "5"}]} for s in {*self.marks, *self.status}]}
        if path == "depth":
            m = self.marks[q["symbol"]]
            return {k: [[str(m * (1 + x)), "5"], [str(m * (1 + 2 * x)), str(self.size)]]  # 5 at the touch
                    for k, x in (("bids", -0.001), ("asks", 0.001))}
        if path == "fundingRate":
            start = -(-int(q["startTime"]) // HOUR_MS) * HOUR_MS
            return [{"symbol": q["symbol"], "fundingTime": t + 3, "fundingRate": str(self.real[t][0]),
                     "markPrice": str(self.real[t][1])} for t in range(start, self.now + 1, HOUR_MS) if t in self.real]
        raise AssertionError(url)


class World:
    """Runners on one root, a fake venue and clock, and books whose weights the test sets."""

    def __init__(self, root, monkeypatch, names=("a",), **marks):
        self.root, self.v, self.w, self.built = root, Venue(**marks), {n: {} for n in names}, []
        self.symbols = list(self.v.marks)
        monkeypatch.setattr(books, "BOOKS", {n: (self.strategy, {"name": n}) for n in names})
        self.start()

    def strategy(self, p, ctx, name):
        w = self.w[name]
        if isinstance(w, Exception):
            raise w
        return np.tile([np.nan if w is None else w.get(s, 0.0) for s in p.symbols], (len(p.day), 1))

    def panel(self, root, now):
        self.built.append(now)
        day = now - now % DAY_MS + np.arange(-4, 1) * DAY_MS
        x, ok = np.ones((5, len(self.symbols))), np.ones((5, len(self.symbols)), dtype=bool)
        return DailyPanel(day, self.symbols, ["L1"] * len(self.symbols), x, x, ok, 0 * x, ok.copy(), np.zeros(5, bool))

    def start(self):
        """A new process on the same root."""
        self.r = Runner(self.root, self.v.get, lambda *a: self.panel(*a), lambda: self.v.now)

    def at(self, day, hour, minute=0):
        self.v.now = D0 + day * DAY_MS + hour * HOUR_MS + minute * MINUTE_MS
        self.r.tick()

    def rows(self, log, name="a", kind=None):
        path = self.root / "paper" / "books" / name / f"{log}.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if kind is None or r["type"] == kind]

    def state(self, name="a"):
        return json.loads((self.root / "paper" / "books" / name / "state.json").read_text())

    def held(self, name="a"):
        return {s: p["positionAmt"] for s, p in self.state(name)["account"]["positions"].items() if p["positionAmt"]}


@pytest.fixture(autouse=True)
def no_news(monkeypatch):
    monkeypatch.setattr(books, "NEWS", {})  # tests/test_newsbooks.py


@pytest.fixture
def world(tmp_path, monkeypatch):
    return lambda names=("a",), **marks: World(tmp_path, monkeypatch, names,
                                               **(marks or {"XUSDT": 100.0, "YUSDT": 10.0}))


def test_decides_once_a_day_at_one_utc_and_a_restart_does_not_trade_again(world):
    w = world()
    w.w["a"] = {"XUSDT": 0.5, "YUSDT": -0.5}
    w.at(0, 0, 59)
    assert w.held() == {} and w.built == []
    w.at(0, 1)
    assert w.held() == {"XUSDT": 50.0, "YUSDT": -500.0}  # 5000 / 100, 5000 / 10
    assert w.rows("events", kind="decision")[0]["late_min"] == 0
    w.w["a"] = {}  # any second decision today would close the book
    w.at(0, 1, 1)
    w.start()
    w.at(0, 5)
    assert len(w.held()) == 2 and len(w.rows("fills")) == 2 and len(w.built) == 1
    w.at(1, 0, 59)
    assert len(w.held()) == 2
    w.at(1, 1)
    assert w.held() == {} and len(w.rows("events", kind="decision")) == 2
    assert {p for p, _ in w.v.calls} == {"premiumIndex", "exchangeInfo", "depth", "fundingRate"}


def test_a_crash_between_two_orders_leaves_nothing_and_the_day_is_decided_once(world, monkeypatch):
    w, place, calls = world(), Paper.place, []
    w.w["a"] = {"XUSDT": 0.5, "YUSDT": -0.5}
    w.at(0, 0, 30)
    before = w.state()["account"]

    def cut(self, *a):
        calls.append(1)
        if len(calls) == 2:
            raise Crash
        return place(self, *a)

    monkeypatch.setattr(Paper, "place", cut)
    with pytest.raises(Crash):
        w.at(0, 1)
    assert calls == [1, 1] and w.state()["account"]["balance"] == before["balance"] and w.held() == {}
    monkeypatch.setattr(Paper, "place", place)
    w.start()
    w.at(0, 1, 7)
    assert w.held() == {"XUSDT": 50.0, "YUSDT": -500.0} and [f["id"] for f in w.rows("fills")] == [1, 2]
    assert [e["late_min"] for e in w.rows("events", kind="decision")] == [7]


def test_a_crash_between_the_logs_and_the_state_drops_the_log_rows(world, monkeypatch):
    w = world()
    w.w["a"] = {"XUSDT": 0.5}
    w.at(0, 0, 30)

    def cut(path, write):
        if w.r.books[0].s["decided"]:
            raise Crash
        atomic_write(path, write)

    with monkeypatch.context() as m:
        m.setattr(books, "atomic_write", cut)
        with pytest.raises(Crash):
            w.at(0, 1)
    assert len(w.rows("fills")) == 1 and w.held() == {}  # logged, but the state never heard of it
    with open(w.root / "paper" / "books" / "a" / "fills.jsonl", "a") as f:
        f.write('{"seq": 1, "sym')  # and a torn line
    w.start()
    w.at(0, 1, 5)
    assert w.held() == {"XUSDT": 50.0} and len(w.rows("fills")) == 1 and len(w.rows("events", kind="decision")) == 1
    seq = sorted(r["seq"] for log in ("fills", "events", "equity") for r in w.rows(log))
    assert seq == list(range(w.state()["seq"]))  # the logs and the state agree, nothing twice, nothing missing


def test_late_start_missed_day_and_no_trade_rows(world):
    w = world()
    w.w["a"] = {"XUSDT": 0.5}
    w.at(0, 14, 30)  # the PC was off at 01:00
    assert w.rows("events", kind="decision")[0]["late_min"] == 13.5 * 60 and w.held()
    w.start()
    w.at(3, 0, 30)  # days 1 and 2 are gone; day 2 is not decided now either
    assert len(w.rows("events", kind="decision")) == 1
    w.w["a"] = None  # a NaN row: no trade
    w.at(3, 1)
    assert [e["days"] for e in w.rows("events", kind="missed")] == [2]
    assert w.held() == {"XUSDT": 50.0} and w.rows("events", kind="decision")[1]["trade"] is False


def test_an_unusable_panel_is_tried_again_the_same_day_without_hammering(world):
    w, good = world(), World.panel
    w.w["a"] = {"XUSDT": 0.5}

    def broken(root, now):
        w.built.append(now)
        raise ValueError("no data")

    def yesterday(root, now):
        return good(w, root, now - DAY_MS)

    def hole(root, now):
        p = good(w, root, now)
        p.hole[-1] = True
        return p

    w.panel = broken
    for m in range(25):
        w.at(0, 1, m)
    assert len(w.built) == 3 and w.held() == {}  # 01:00, 01:10, 01:20
    assert [e["error"] for e in w.rows("events", kind="error")] == ["ValueError('no data')"]  # once while it repeats
    for i, bad in enumerate((yesterday, hole)):
        w.panel = bad
        w.at(0, 2 + i)
    assert w.held() == {} and w.state()["decided"] is None and len(w.built) == 5
    w.panel = lambda *a: good(w, *a)
    w.at(0, 4)
    assert w.held() == {"XUSDT": 50.0} and w.rows("events", kind="decision")[0]["late_min"] == 180


def test_reductions_first_lot_step_minimum_notional_and_dropped_coins(world):
    w = world(AUSDT=100.0, BUSDT=100.0, CUSDT=100.0, DUSDT=100.0, EUSDT=100.0, FUSDT=100.0)
    w.v.step = "0.1"
    w.w["a"] = {"BUSDT": 0.2, "CUSDT": 0.2, "DUSDT": 0.1, "EUSDT": 0.1003}
    w.at(0, 1)
    assert w.held() == {"BUSDT": 20.0, "CUSDT": 20.0, "DUSDT": 10.0, "EUSDT": 10.0}  # 10.03 -> 10.0
    assert w.state()["account"]["positions"]["BUSDT"]["leverage"] == books.LEVERAGE
    # A new, B halved, C dropped, D flips, E moves by one lot (10 USDT), F (new) is under the minimum notional
    w.v.step = "0.01"
    w.w["a"] = {"AUSDT": 0.2, "BUSDT": 0.1, "DUSDT": -0.1, "EUSDT": 0.1003, "FUSDT": 0.0004}
    n = len(w.rows("fills"))
    w.at(1, 1, 5)
    fills = [(f["symbol"], f["side"]) for f in w.rows("fills")[n:]]
    assert fills == [("BUSDT", "SELL"), ("CUSDT", "SELL"), ("DUSDT", "SELL"), ("AUSDT", "BUY"), ("DUSDT", "SELL")]
    held = w.held()
    assert set(held) == {"AUSDT", "BUSDT", "DUSDT", "EUSDT"} and held["EUSDT"] == 10.0 and held["DUSDT"] < 0
    e = w.rows("events", kind="decision")[1]
    assert e["small"] == ["EUSDT", "FUSDT"] and e["rejected"] == []
    assert held["AUSDT"] == int(0.2 * e["equity"]) / 100  # down to the 0.01 step


def test_a_thin_book_is_a_logged_reject_and_the_day_still_counts(world):
    w = world(XUSDT=100.0, **{CN: 1.0})
    w.w["a"] = {"XUSDT": 0.5, CN: 0.5}
    w.at(0, 1)
    assert w.held() == {"XUSDT": 50.0, CN: 5000.0}  # Chinese names trade too
    w.v.size = 60.0
    w.w["a"] = {"XUSDT": 0.4, CN: -0.2}
    w.at(1, 1, 5)
    assert [e["symbol"] for e in w.rows("events", kind="reject")] == [CN]  # the flip stops at its refused close
    assert w.held()[CN] == 5000.0 and w.held()["XUSDT"] < 50
    assert w.rows("events", kind="decision")[1]["rejected"] == [CN]
    w.at(1, 1, 30)
    assert len(w.rows("events", kind="reject")) == 1


def test_funding_live_and_missed_settlements_at_their_real_rates(world):
    w = world(XUSDT=100.0)
    w.w["a"] = {"XUSDT": 0.5}  # long 50
    w.at(0, 1)
    w.at(0, 7, 58)
    w.at(0, 8)
    paid = w.state()["account"]["funding"]
    assert paid == pytest.approx(50 * 100 * 0.0001)  # one tick after the rate was seen: the core's own way
    # power cut at 08:00; back the next day at 00:01, then 00:02. 16:00 and 00:00 were missed
    t16, t24 = D0 + 16 * HOUR_MS, D0 + 24 * HOUR_MS
    w.v.real, w.v.marks["XUSDT"], w.v.rate = {t16: (0.002, 104.0), t24: (-0.0005, "")}, 110.0, 0.09
    w.start()
    w.at(1, 0, 1)
    assert w.state()["account"]["funding"] == paid  # the last one may not be published yet
    w.at(1, 0, 2)
    assert w.state()["account"]["funding"] == pytest.approx(paid + 50 * 104 * (0.002 - 0.0005))  # their own mark
    e = w.rows("events", kind="funding")[-1]
    assert [x[:3] for x in e["settled"]] == [["XUSDT", t16, 0.002], ["XUSDT", t24, -0.0005]]
    paid = w.state()["account"]["funding"]
    w.at(1, 0, 3)
    w.start()
    w.at(1, 0, 30)
    assert w.state()["account"]["funding"] == paid  # nothing twice
    w.v.settled = lambda t: t % DAY_MS == 0  # the interval grew while we were off: no settlement at 08:00 or 16:00
    w.at(1, 23, 5)
    assert w.state()["account"]["funding"] == paid and w.state()["decided"] == D0 + DAY_MS


def test_a_coin_that_disappears_is_closed_at_its_last_mark(world):
    w = world(XUSDT=100.0, YUSDT=10.0, ZUSDT=1.0)
    w.w["a"] = {"XUSDT": 0.3, "YUSDT": 0.3, "ZUSDT": 0.3}
    w.at(0, 1)
    w.v.marks["XUSDT"] = 90.0
    w.at(0, 2)
    del w.v.marks["XUSDT"], w.v.marks["YUSDT"]
    w.v.status = {"YUSDT": "TRADING", "ZUSDT": "SETTLING"}
    w.at(0, 3)  # X is in no list; Y is only missing from one answer; Z keeps a frozen mark until the next decision
    assert set(w.held()) == {"YUSDT", "ZUSDT"}
    f = w.rows("fills")[-1]
    assert (f["symbol"], f["price"], f["slippage"]) == ("XUSDT", 90.0, 0) and f["realizedPnl"] < 0
    assert [e["symbol"] for e in w.rows("events", kind="gone")] == ["XUSDT"]
    w.at(1, 1, 5)
    assert set(w.held()) == {"YUSDT"} and [e["symbol"] for e in w.rows("events", kind="gone")] == ["XUSDT", "ZUSDT"]


def test_an_empty_answer_does_not_close_the_book(world):
    w = world()
    w.w["a"] = {"XUSDT": 0.5}
    w.at(0, 1)
    marks, w.v.marks = w.v.marks, {}
    with pytest.raises(ValueError):
        w.at(0, 2)
    w.v.marks = marks
    w.at(0, 3)
    assert w.held() == {"XUSDT": 50.0}


@pytest.mark.parametrize("bad", ["", "\0" * 200, "{}",
                                 '{"seq": 1, "decided": null, "started": 1, "account": {"balance": NaN}}'])
def test_a_corrupt_state_stops_that_book_only(world, bad, caplog):
    w = world(("a", "b"))
    w.w = {n: {"XUSDT": 0.5} for n in "ab"}
    w.at(0, 0, 30)
    path = w.root / "paper" / "books" / "a" / "state.json"
    path.write_text(bad)
    w.start()
    w.at(0, 1)
    assert [b.name for b in w.r.books] == ["b"] and w.held("b") == {"XUSDT": 50.0}
    assert "is corrupt" in caplog.text and path.read_text() == bad  # left as it is, no fresh account
    path.unlink()
    w.start()
    w.at(0, 2)
    assert [b.name for b in w.r.books] == ["b"] and not path.exists()  # its logs say there was an account


def test_one_failing_book_does_not_stop_the_others_and_recovers(world):
    w = world(("a", "b"))
    w.w = {"a": RuntimeError("bug"), "b": {"XUSDT": 0.5}}
    w.at(0, 1)
    assert w.held("b") == {"XUSDT": 50.0} and w.state("a")["decided"] is None
    assert w.rows("events", "a", "error")[0]["error"] == "RuntimeError('bug')"
    w.w["a"] = {"YUSDT": 0.5}
    w.at(0, 1, 5)
    assert w.held("a") == {}
    w.v.down = ("depth",)  # the network fails in the middle of its rebalance
    w.at(0, 1, 10)
    assert w.held("a") == {} and w.state("a")["decided"] is None
    w.v.down = ()
    w.at(0, 1, 20)
    assert w.held("a") == {"YUSDT": 500.0} and len(w.rows("fills", "b")) == 1 and len(w.built) == 1
    snapshot = [c for c in w.v.calls if c[0] == "depth"]
    assert snapshot == [("depth", "XUSDT"), ("depth", "YUSDT"), ("depth", "YUSDT")]


def test_the_books_share_a_snapshot_but_not_its_liquidity(world):
    w = world(("a", "b"))
    w.v.size = 60.0  # enough for one book's 50, not for two
    w.w = {n: {"XUSDT": 0.5} for n in "ab"}
    w.at(0, 1)
    assert w.held("a") == w.held("b") == {"XUSDT": 50.0} and w.v.calls.count(("depth", "XUSDT")) == 1


def test_the_accounting_adds_up_over_a_random_month(world):
    w, rng = world(XUSDT=100.0, YUSDT=10.0, ZUSDT=1.0), np.random.default_rng(1)
    for d in range(30):
        w.w["a"] = dict(zip(w.symbols, rng.normal(0, 0.4, 4)))
        for h in range(0, 24, 4):
            w.v.marks = {s: m * float(np.exp(rng.normal(0, 0.01))) for s, m in w.v.marks.items()}
            w.v.real[D0 + d * DAY_MS + h * HOUR_MS] = (float(rng.normal(0, 0.001)), "")
            w.at(d, h, 5)
        if d % 7 == 3:
            w.start()
    s, a = w.state(), w.state()["account"]
    pos = {k: p for k, p in a["positions"].items() if p["positionAmt"]}
    unrealized = sum(p["positionAmt"] * (a["marks"][k]["markPrice"] - p["entryPrice"]) for k, p in pos.items())
    fills, last = w.rows("fills"), w.rows("equity")[-1]
    assert a["liquidations"] == 0 and len(fills) > 60 and a["funding"] and a["fees"] > 0
    assert last["equity"] == pytest.approx(BALANCE + a["realizedPnl"] + unrealized - a["fees"] - a["funding"])
    assert last["fees"] == pytest.approx(sum(f["commission"] for f in fills))
    assert last["slippage"] == pytest.approx(sum(f["slippage"] for f in fills)) and last["slippage"] > 0
    assert last["funding"] == pytest.approx(sum(e["funding"] for e in w.rows("events", kind="funding")))
    for k in w.symbols:  # the fills alone rebuild the positions
        q = sum(f["qty"] * (1 if f["side"] == "BUY" else -1) for f in fills if f["symbol"] == k)
        assert q == pytest.approx(pos.get(k, {"positionAmt": 0})["positionAmt"], abs=1e-6)
    assert sorted(r["seq"] for x in ("fills", "events", "equity") for r in w.rows(x)) == list(range(s["seq"]))


def test_the_real_strategies_trade_a_real_shaped_panel(tmp_path):
    n, rng = 12, np.random.default_rng(0)
    symbols = ["BTCUSDT"] + [f"S{k}USDT" for k in range(1, n)]
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (400, n)), axis=0))
    v = Venue(**{s: float(p) for s, p in zip(symbols, price[-1])})
    v.now = D0 + HOUR_MS
    ok = np.ones_like(price, dtype=bool)
    sector = ["Currency"] * 4 + ["L1"] * 4 + ["DeFi"] * 3 + ["Other"]  # the last coin is not in the sector map
    r = Runner(tmp_path, v.get, lambda root, now: DailyPanel(
        D0 + np.arange(-399, 1) * DAY_MS, symbols, sector, price, price, ok, 0 * price, ok.copy(), np.zeros(400, bool)),
        lambda: v.now)
    r.tick()
    assert [b.name for b in r.books] == ["trend", "reversal", "residual_mr"] and books.BALANCE == 10_000
    for b in r.books:
        assert b.s["decided"] == D0 and b.paper.symbols() and symbols[-1] not in b.paper.symbols()
        gross = books.summary(b.s, b.paper)["gross"]
        assert 0.9 < gross <= 1.01 if b.name != "trend" else 0.2 < gross < 1.5


def test_one_process_per_root_and_no_stale_lock(world, tmp_path, monkeypatch, capsys):
    w = world()
    w.at(0, 1)
    monkeypatch.setattr(books, "Runner", lambda root: pytest.fail("the second instance must not get here"))
    code = ("import os, sys, time; from pradolab.xs.books import lock; f = lock(sys.argv[1]); "
            "print(f is not None, os.getpid(), flush=True); time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE, text=True)
    got, pid = p.stdout.readline().split()
    try:
        assert got == "True"
        assert books.run(tmp_path, once=True) == 1
        books.status(tmp_path)
        assert "runner: running" in capsys.readouterr().out
    finally:
        os.kill(int(pid), signal.SIGTERM)  # as a power cut: no clean-up. In a venv `p` is only the launcher
        p.wait()
    books.status(tmp_path)
    out = capsys.readouterr().out
    assert "runner: NOT running" in out and "10,000.00" in out
    held = books.lock(tmp_path)
    assert held is not None
    held.close()


def test_background_lowers_cpu_and_disk_priority():
    code = """import ctypes
from pradolab.xs.__main__ import background
background()
me, io = ctypes.c_void_p(-1), ctypes.c_ulong(9)
ctypes.windll.ntdll.NtQueryInformationProcess(me, 33, ctypes.byref(io), 4, None)
print(ctypes.windll.kernel32.GetPriorityClass(me), io.value)"""
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.split() == ["64", "0"]
