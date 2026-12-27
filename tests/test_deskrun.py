"""The daily runner against a small stand-in for desk (TG-80)."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import unquote

import numpy as np
import pytest
from test_classics import DAY, context, cut, market

from pradolab.xs import deskrun, signals
from pradolab.xs.learned import core
from pradolab.xs.panel import DAY_MS

MIN = 60_000
FIRST = 640


class FakeDesk:
    """The calls of engine/desk/PROTOCOL.md that the runner makes."""

    def __init__(self):
        self.accounts, self.sent, self.refuse, self.down = {}, [], set(), False
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "null")
                status, out = (503, {"error": "down"}) if fake.down else fake.handle(self.command, unquote(self.path), body)
                raw = json.dumps(out).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            do_GET = do_PUT = do_POST = answer

            def log_message(self, *a):
                pass
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def handle(self, method, path, body):
        if method == "PUT":
            row = self.accounts.setdefault(path.removeprefix("/accounts/"), {"decided_ms": None, "ids": []})
            row.update(body)
            return 200, {}
        if path == "/accounts":
            return 200, [{"name": n, **a} for n, a in self.accounts.items()]
        got = {"accepted": [], "duplicate": [], "rejected": []}
        for d in body["batch"]:
            a = self.accounts[d["account"]]
            if d["account"] in self.refuse:
                got["rejected"].append({"account": d["account"], "error": "no"})
            elif d["id"] in a["ids"]:
                got["duplicate"].append(d["account"])
            else:
                a["ids"].append(d["id"])
                a["decided_ms"] = d["decided_ms"]
                got["accepted"].append(d["account"])
                self.sent.append(d)
        return 200, got

    def take(self):
        out, self.sent = {d["account"]: d for d in self.sent}, []
        return out


@pytest.fixture
def desk():
    d = FakeDesk()
    yield d
    d.server.shutdown()


def daily(p, ctx, size):
    return np.where(p.universe, size * np.sign(np.nan_to_num(ctx["r"])), 0.0)


def monthly(p, ctx):  # trades on the rows 630, 660, ...
    return np.where(np.arange(len(p.day))[:, None] % 30 == 0, np.where(p.universe, 0.05, 0.0), np.nan)


def broken(p, ctx):
    if ctx["broken"]:
        raise RuntimeError("no luck")
    return np.full(p.close.shape, 0.01)


SIGNALS = [signals.Signal("daily", "a", "daily", {"size": 0.1}, daily, target="trend"),
           signals.Signal("monthly", "b", "monthly", {}, monthly, target="neutral"), signals.Signal("broken", "a", "broken", {}, broken)]


class World:
    """The runner on a random market, at any time after its row FIRST; the decision runs in this process."""

    def __init__(self, tmp_path, desk, monkeypatch):
        self.root, self.desk, (self.p, self.x) = str(tmp_path), desk, market()
        self.p.symbols[2] = "币安USDT"  # Binance lists such names
        self.state, self.broken, self.late, self.days = 1.0, False, 0, []
        monkeypatch.setattr(signals, "state", lambda p, ctx: np.full(len(p.day), self.state))
        self.restart()

    def restart(self):
        self.runner = deskrun.Runner(self.root, deskrun.Desk(self.desk.url), SIGNALS, self.decide, lambda: self.now)

    def world(self, root, now):
        q, y = cut(self.p, self.x, now // DAY + 1 - self.late)
        return q, context(q, y) | {"broken": self.broken}

    def decide(self, root, day):
        self.days.append(day // DAY)
        deskrun.decide(root, self.now, self.world, SIGNALS)

    def at(self, row, minutes):
        self.now = row * DAY + minutes * MIN
        self.runner.tick()
        return self.desk.take()

    def weights(self, row, w):
        return {s: float(v) for s, v in zip(self.p.symbols, w * self.p.universe[row]) if v}


@pytest.fixture
def w(tmp_path, desk, monkeypatch):
    return World(tmp_path, desk, monkeypatch)


def test_a_day_is_decided_after_midnight_and_traded_at_one(w):
    assert w.at(FIRST, 4) == {} and w.days == []
    assert w.at(FIRST, 5) == {} and w.days == [FIRST]
    assert w.at(FIRST, 59) == {}
    got = w.at(FIRST, 60)
    assert got.keys() == {"daily", "daily@trend", "monthly", "monthly@neutral", "broken"}
    r = np.sign(w.p.close[FIRST] / w.p.close[FIRST - 1] - 1)
    assert got["daily"] == {"account": "daily", "id": deskrun._date(FIRST * DAY), "decided_ms": FIRST * DAY, "hold": False,
                            "weights": w.weights(FIRST, 0.1 * r), "state": 1, "active": True}
    assert "币安USDT" in got["daily"]["weights"]
    assert got["daily@trend"]["weights"] == got["daily"]["weights"]
    assert got["monthly@neutral"] == got["daily"] | {"account": "monthly@neutral", "weights": {}, "active": False}
    account = w.desk.accounts["monthly@neutral"]
    assert (account["group"], account["strategy"], account["regime"], account["market"], account["every"], account["leverage"]) == (
        "b", "monthly", "neutral", "crypto", "day", 5)
    assert w.at(FIRST, 61) == {} and w.days == [FIRST]
    w.restart()  # it sends the day again, and desk knows it already
    assert w.at(FIRST, 70) == {} and w.days == [FIRST]


def test_a_new_account_enters_the_book_as_it_stands_then_holds(w):
    assert w.at(FIRST, 60)["monthly"]["weights"] == w.weights(FIRST, np.full(12, 0.05))  # row 640 itself trades nothing
    got = w.at(FIRST + 1, 60)["monthly"]
    assert got["hold"] and got["weights"] == {}
    assert not w.at(FIRST + 3, 60)["monthly"]["hold"]  # a day was missed: whatever it held, this is the book now


def test_the_regime_account_enters_when_its_regime_comes(w):
    w.at(FIRST, 60)
    w.state = 0.0
    got = w.at(FIRST + 1, 60)
    assert got["monthly@neutral"]["active"] and got["daily@trend"] == got["daily"] | {
        "account": "daily@trend", "weights": {}, "active": False}
    w.state = np.nan
    assert w.at(FIRST + 2, 60)["monthly@neutral"]["state"] is None


def test_only_new_and_changed_accounts_are_described(desk):
    calls, real = [], deskrun.Desk(desk.url)
    real.call = lambda method, path, body=None: calls.append((method, path)) or deskrun.Desk.call(real, method, path, body)
    abouts = {"a:x=1": {"group": "g", "params": {"x": (1, 2)}, "leverage": 5}, "b": {"group": "g", "params": {}, "leverage": 5}}
    deskrun.describe(real, abouts)
    assert [c[0] for c in calls] == ["GET", "PUT", "PUT"] and set(desk.accounts) == set(abouts)
    abouts["b"]["group"] = "h"
    deskrun.describe(real, abouts)
    assert calls[3:] == [("GET", "/accounts"), ("PUT", "/accounts/b")] and desk.accounts["b"]["group"] == "h"


def test_a_signal_that_fails_leaves_its_account_alone(w, caplog):
    w.broken = True
    assert w.at(FIRST, 60).keys() == {"daily", "daily@trend", "monthly", "monthly@neutral"}
    with np.load(deskrun.path_of(w.root, FIRST * DAY)) as z:
        assert json.loads(str(z["failed"])) == {"broken": "RuntimeError('no luck')"}
    w.broken = False
    assert "broken" in w.at(FIRST + 1, 60)
    assert core.LIVE is None and core.KEEP is None


def test_a_late_start_decides_and_trades_the_same_day(w):
    assert len(w.at(FIRST, 14 * 60)) == 5 and w.days == [FIRST]


def test_without_a_usable_panel_nothing_trades_and_it_tries_again(w):
    w.late = 1  # the newest day is not there yet
    assert w.at(FIRST, 60) == {} and w.at(FIRST, 65) == {} and w.days == [FIRST]
    w.late = 0
    assert len(w.at(FIRST, 70)) == 5 and w.days == [FIRST] * 2
    w.p.hole[FIRST + 1] = True
    assert w.at(FIRST + 1, 60) == {}


def test_a_desk_that_is_down_gets_the_day_later(w):
    w.desk.down = True
    with pytest.raises(RuntimeError, match="503"):
        w.at(FIRST, 60)
    w.desk.down = False
    assert len(w.at(FIRST, 61)) == 5 and w.days == [FIRST]


def test_a_rejected_account_does_not_stop_the_others(w, caplog):
    w.desk.refuse = {"daily"}
    assert w.at(FIRST, 60).keys() == {"daily@trend", "monthly", "monthly@neutral", "broken"}
    assert "desk rejected daily: no" in caplog.text


def test_a_decision_that_ends_after_midnight_is_not_traded(w):
    decide = w.decide

    def slow(root, day):
        decide(root, day)
        w.now = (FIRST + 1) * DAY + 70 * MIN
    w.runner.decide = slow
    assert w.at(FIRST, 23 * 60 + 50) == {}


def test_the_child_process_reports_its_failure(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(deskrun.subprocess, "run", lambda cmd, **kw: seen.update(cmd=cmd, **kw))
    deskrun.decide_apart(str(tmp_path), FIRST * DAY)
    assert seen["cmd"][2:] == ["pradolab.xs.deskrun", "decide", "--root", str(tmp_path)]
    assert seen["check"] and seen["env"]["OMP_NUM_THREADS"] == "2" and seen["timeout"]


def test_status_without_and_with_a_desk(w, capsys):
    deskrun.status(w.root, deskrun.Desk("http://127.0.0.1:9"))
    assert "NOT running" in capsys.readouterr().out
    w.at(FIRST, 60)
    deskrun.status(w.root, deskrun.Desk(w.desk.url))
    out = capsys.readouterr().out
    assert "5 accounts" in out and "0 signals failed" in out


def test_the_daily_models_read_the_store_and_then_what_was_fetched(tmp_path):
    """The positioning files of the store end days ago: `positions` goes on by REST, and nothing in the store changes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from pradolab.record import metrics
    from pradolab.xs.deskfast import POSITIONING
    day, five = 1_798_243_200_000, 300_000
    old = np.arange(day - 5 * DAY_MS, day - 2 * DAY_MS, five)
    path = metrics.path(tmp_path, "AUSDT")
    os.makedirs(os.path.dirname(path))
    pq.write_table(pa.Table.from_pylist([dict.fromkeys(metrics.SCHEMA.names, 1.0) | {"ts": int(t)} for t in old], metrics.SCHEMA), path)

    def get(url):
        name, q = url.split("/data/")[1].split("?")[0], dict(x.split("=") for x in url.split("?")[1].split("&"))
        fields, late = POSITIONING[name]
        return [{"timestamp": t, **dict.fromkeys(fields.values(), "2.0")}
                for t in range(-(-int(q["startTime"]) // five) * five, int(q["endTime"]) + 1, five)]
    p = SimpleNamespace(day=np.array([day]), symbols=["AUSDT", "NOFILEUSDT"], universe=np.array([[True, True]]))
    t = deskrun.positions(tmp_path, p, get).read_table(path)
    ts, oi = t["ts"].to_numpy(), t["oi"].to_numpy()
    assert (np.diff(ts) == five).all() and ts[-1] == day
    assert (oi[ts <= old[-1]] == 1).all() and (oi[ts > old[-1]] == 2).all()
    assert len(pq.read_table(path)) == len(old)
