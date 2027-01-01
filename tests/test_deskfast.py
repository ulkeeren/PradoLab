"""Signals that decide more often than daily, live on desk (TG-80): stored days go through the live path minute by minute and
must give the backtest's books and orders; desk, Binance and the clock are small fakes."""
import json
import math
import os
import re
import threading
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pyarrow.parquet as pq
import pytest
import test_learned_hourly as lh
from test_learned_hourly import D0, DAYS, EVERY, FIRST, HOUR, MIN, NAMES
from test_learned_pooled import ready, store_metrics

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
from pradolab.macro import store as macro
from pradolab.record import futures, metrics
from pradolab.xs import deskfast as D
from pradolab.xs import intraday, lab, signals
from pradolab.xs.learned import core, hourly, pooled, sessions
from pradolab.xs.panel import DAY_MS, EXCHANGE, DailyPanel

FIVE = 5 * MIN
OPENED = D0 + 62 * DAY_MS + 9 * HOUR  # Sunday 2024-03-03; models are refitted on days 50, 60 and 70
RELEASE = D0 + 64 * DAY_MS + 13 * HOUR + 30 * MIN


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += max(seconds, 1e-3) * 1000


class Desk:
    """Fills a market order at once and keeps the rest."""
    url = "http://desk"

    def __init__(self, price=100.0):
        self.sent, self.price, self.down, self.refuse = [], price, False, ()

    def call(self, method, path, body=None):
        if self.down:
            raise ConnectionRefusedError("desk is down")
        if path == "/targets":
            self.sent += body["batch"]
            return {"accepted": [b["account"] for b in body["batch"]], "duplicate": [], "rejected": []}
        if path == "/orders":
            if body["id"].endswith(self.refuse or "?"):
                return {}  # accepted here, refused by the exchange a moment later
            self.sent.append(body)
            return {}
        if path == "/accounts":
            return []
        if method == "GET":
            own = [b for b in self.sent if b["account"] == unquote(path[len("/accounts/"):]) and "type" in b]
            return {"equity": 10_000.0, "orders": [{"id": b["id"], "status": "armed"} for b in own if b["type"] != "MARKET"],
                    "positions": [{"symbol": b["symbol"], "qty": b["quantity"], "entry": self.price} for b in own
                                  if b["type"] == "MARKET" and not b.get("reduce_only")]}
        return {}

    def of(self, account, **want):
        return [b for b in self.sent if b["account"] == account and all(b.get(k) == v for k, v in want.items())]


class Rest:
    """Binance's answers out of a store; `asked` for something newer than the clock is an error."""

    def __init__(self, root, clock):
        self.root, self.clock, self.urls = root, clock, []

    def __call__(self, url):
        self.urls.append(url)
        q = dict(re.findall(r"(\w+)=([^&]+)", url))
        a, b = int(q.get("startTime", 0)), int(q.get("endTime", 0))
        assert b <= self.clock() + D.STRADDLE_MS + MIN
        if "markPriceKlines" in url:
            t = pq.read_table(futures.mark_path(self.root, EXCHANGE, q["symbol"]), filters=[("ts", ">=", a), ("ts", "<=", b)])
            return [[r["ts"], r["open"], r["high"], r["low"], r["close"]] for r in t.to_pylist()[:int(q["limit"])]]
        if "fundingRate" in url:
            t = pq.read_table(f"{futures.futures_dir(self.root, EXCHANGE)}/funding.parquet", filters=[("ts", ">=", a), ("ts", "<=", b)])
            return [{"symbol": r["symbol"], "fundingTime": r["ts"], "fundingRate": r["rate"], "markPrice": r["mark"]}
                    for r in t.sort_by("ts").to_pylist()[:1000]]
        if "/futures/data/" in url:
            fields, late = D.POSITIONING[re.search(r"data/(\w+)", url)[1]]
            path = metrics.path(self.root, q["symbol"])
            if not os.path.exists(path):
                return []
            t = pq.read_table(path, filters=[("ts", ">=", a), ("ts", "<=", b + late)]).to_pylist()  # as Binance: one too many
            return [{"timestamp": r["ts"] - late, **{name: r[c] for c, name in fields.items()}} for r in t]
        if "exchangeInfo" in url:
            return {"symbols": [{"symbol": s, "filters": [{"filterType": "LOT_SIZE", "stepSize": "0.001"},
                                                         {"filterType": "PRICE_FILTER", "tickSize": "0.01"}]} for s in intraday.SYMBOLS]}
        raise ConnectionError(url)  # the clock's offset: stays 0


def cut(p, k):
    return DailyPanel(p.day[:k], p.symbols, p.sector, *(x[:k] for x in (p.close, p.fill, p.fresh, p.funding, p.universe, p.hole)), p.meta)


SIGS = [s for s in D.catalogue() if s.name in {
    "hourly_direction:hours=1,model=xgb", "hourly_direction:hours=24,model=logistic", "hourly_barrier:model=xgb", "hourly_rank:model=ridge",
    "pooled_direction:model=xgb,positioning=True", "pooled_rank:model=xgb,positioning=True",
    "combo_hourly:direction,4h,trend+positioning", "combo_hourly:rank,4h,trend+positioning",
    "opening_range:venue=newyork", "london_breakout", "overnight_btc", "news_breakout", "news_follow"}]


@pytest.fixture(scope="module")
def replayed(tmp_path_factory):
    """Two days and a half of `test_learned_hourly.world` through `Runner.step`, and what the backtest makes of them."""
    root, patch = tmp_path_factory.mktemp("root"), pytest.MonkeyPatch()
    patch.setattr(core, "FIRST", FIRST), patch.setattr(core, "EVERY", EVERY), patch.setattr(D, "T0", D0)
    patch.setattr(D, "releases", lambda root, before: []), patch.setattr(D, "LOOKBACK", 40 * DAY_MS)
    p, ctx = lh.world(root)
    ready(p, root)
    rng, t5 = np.random.default_rng(1), D0 + np.arange(DAYS * 288) * FIVE
    for s in NAMES[2:8]:
        store_metrics(root, s, t5, **{c: np.exp(rng.normal(0, 0.2, len(t5))) for c in metrics.COLUMNS.values()})
    row = {"country": "US", "title": "", "exact": True}
    macro.save(root, "events", macro.finish([{**row, "id": f"us-cpi-{ts}", "kind": "CPI", "ts": ts} for ts in (
        D0 + 10 * DAY_MS, RELEASE, RELEASE + 6 * DAY_MS)]), macro.EVENTS)

    def world(root, now):
        k = int(np.searchsorted(p.day, now, "right"))
        q = cut(p, k)
        return q, {**lab.context(q), "ohlcv": {"volume": np.ones(q.close.shape)}}
    patch.setattr(D.phases, "detect", lambda p, ctx, name: np.ones(len(p.day)))
    patch.setattr(D.core, "coin_features", lambda p, ctx: dict.fromkeys((*D.learned_release.MONTH, "volume_30"), p.close))
    clock, children = Clock(OPENED), []

    class Child:
        poll = wait = staticmethod(lambda: 0)

    def spawn(root, folder, cmd):
        children.append((cmd, runner.now()))
        D.make_day(root, folder, runner.tail.first, runner.now(), world) if cmd == "day" else \
            D.train(root, folder, runner.now(), SIGS, world)
        return Child
    desk, rest = Desk(), Rest(root, clock)
    runner = D.Runner(root, desk, SIGS, get=rest, clock=clock, sleep=clock.sleep, spawn=spawn, pause=0)
    runner.children(), runner.children(), runner.children()
    after, end = OPENED - 1, D0 + 65 * DAY_MS
    while after < end:
        after = runner.step(after)
    minutes = intraday.load(root, D.minute_panel(D0, D0 + (DAYS + 8) * DAY_MS, p.day, p.hole))
    yield runner, desk, p, {**ctx, "intraday": minutes}, children, end
    patch.undo()


def test_nothing_failed_and_the_models_were_fitted_once(replayed):
    runner, _, _, _, children, _ = replayed
    assert runner.s["errors"] == {} and [c for c, _ in children].count("train") == 1
    assert [t % DAY_MS // MIN for c, t in children if c == "day"][1:] == [40, 40]
    assert not runner.s["held"]


@pytest.mark.parametrize("sig", [s for s in SIGS if s.every == "hour"], ids=lambda s: s.name)
def test_the_hourly_books_are_the_backtests(replayed, sig):
    _, desk, p, ctx, _, end = replayed
    known = {k: v for k, v in ctx.items() if k in ("root", "start", "cost") or k[1] in ("coins", "universe", "market")}
    with D.swapped(*D.HAND_OVER):
        P, _ = sig.fn(p, known, **sig.params)
        forecasts, = (v for k, v in known.items() if k[0] == "hourly" and k[1] not in ("coins", "universe"))
        assert np.isfinite(forecasts[0]).any()
        forecasts[0][P.day < OPENED] = np.nan  # the account was opened then
        P, w = sig.fn(p, known, **sig.params)
    sent, rows, traded = {b["decided_ms"]: b for b in desk.of(sig.name)}, {}, 0
    for k in np.flatnonzero((P.day >= OPENED) & (P.day < end)):
        b = sent[int(P.day[k])]
        rows, traded = rows if b["hold"] else b["weights"], traded + (not b["hold"])
        mine = np.array([rows.get(s, 0.0) for s in P.symbols])
        assert np.allclose(mine, w[k], atol=1e-9), (sig.name, str(np.datetime64(int(P.day[k]), "ms")))
    assert traded or sig.params.get("hours") in (1, 24)


def backtest_orders(sig, p, ctx):
    with D.swapped(*D.HAND_OVER):
        r = sig.fn(D.minute_panel(D0, D0 + (DAYS + 8) * DAY_MS, p.day, p.hole), dict(ctx), **sig.params)
    x, parts = ctx["intraday"], r if isinstance(r, list) else [r]
    return [(s, od, x.t0 + od.start * MIN, x.t0 + od.end * MIN, 1 / len(parts))
            for orders in parts for s, todo in orders.items() for od in todo]


@pytest.mark.parametrize("sig", [s for s in SIGS if s.every == "event"], ids=lambda s: s.name)
def test_the_minute_rules_send_the_backtests_orders(replayed, sig):
    _, desk, p, ctx, _, end = replayed
    want = [o for o in backtest_orders(sig, p, ctx) if OPENED <= o[2] and o[3] < end]
    starts, on = {o[2] for o in want}, sig.accounts()
    assert want
    for account in on:  # the regime is bullish: the twin for trends or bull markets does the same
        assert {b["decided_ms"] for b in desk.of(account) if b["id"].endswith(("-in", "-up"))} >= starts
        for s, od, start, stop, share in want:
            key = f"{D.stamp(start)}-{s}"
            if math.isfinite(od.lo):
                price = ctx["intraday"].bars[s]["close"][od.start - 1]
                size = pytest.approx(math.floor(0.5 * 10_000 / price * 1000) / 1000)
                if od.side is None:
                    up, down = desk.of(account, id=f"{key}-up")[0], desk.of(account, id=f"{key}-down")[0]
                    assert (up["side"], down["side"]) == ("BUY", "SELL") and up["quantity"] == down["quantity"]
                    assert up["quantity"] == size
                    assert 0 <= up["stop_price"] - od.hi < 0.0101 and 0 <= od.lo - down["stop_price"] < 0.0101
                    assert up["expires_ms"] == down["expires_ms"] == stop
                    continue
                order, guard = desk.of(account, id=f"{key}-in")[0], desk.of(account, id=f"{key}-stop")[0]
                level = od.lo if od.side > 0 else od.hi
                assert (order["side"], order["quantity"]) == ("BUY" if od.side > 0 else "SELL", size)
                assert abs(guard["stop_price"] - level) < 0.0101 and guard["expires_ms"] == stop and guard["reduce_only"]
                goal = desk.of(account, id=f"{key}-target")
                assert not goal or (goal[0]["group_id"] == guard["group_id"]
                                    and abs(goal[0]["stop_price"] - 100 - od.reward * (100 - level)) < 0.0101)
            elif not isinstance(share, float) or share == 1:
                assert desk.of(account, id=D.stamp(start) + "-in")[0]["weights"][s] == od.side * 0.5
            assert desk.of(account, id=D.stamp(stop) + "-out")


@pytest.mark.parametrize("model", sessions.MODELS)
def test_one_saved_model_answers_as_the_walk_forward_does(tmp_path, model):
    """With the refit days that session_open leaves to core: rows 365, 456, 547. The outcome of the row being decided is unknown."""
    rng, now = np.random.default_rng(3), 560
    X = rng.normal(size=(600, 6, 5)).astype(np.float32)
    y, mask = X[..., 0] * 0.01 + rng.normal(0, 0.01, (600, 6)), rng.random((600, 6)) > 0.1
    fit, models = sessions.MODELS[model](), D.Models(tmp_path)
    want = core.walk_forward(X, y, mask, 0, fit)
    models.train("s", D0, DAY_MS, D0 + now * DAY_MS)(X, np.where(np.arange(600)[:, None] < now, y, np.nan), mask, 0, fit)
    file, = tmp_path.iterdir()
    assert file.name.endswith(f"-{D0 + 547 * DAY_MS}.pkl")
    rows = np.arange(540, 600)
    got = D.Models(tmp_path).serve("s", D0 + rows * DAY_MS, D0 + 550 * DAY_MS)(X[rows], y[rows], mask[rows], 0, fit)
    assert np.isnan(got[:10]).all() and np.isfinite(got[10:]).any() and np.array_equal(got[10:], want[550:], equal_nan=True)
    exact = D.Models(tmp_path / "exact")  # the data end with the last row the model learns from
    assert exact.train("s", D0, DAY_MS, D0 + now * DAY_MS)(X[:547], y[:547], mask[:547], 0, fit).shape == (547, 6)
    again = exact.serve("s", D0 + rows * DAY_MS, D0 + 550 * DAY_MS)(X[rows], y[rows], mask[rows], 0, fit)
    assert np.array_equal(again, got, equal_nan=True)


# --- the pieces ---------------------------------------------------------------------------------------------------------------

@pytest.fixture
def runner(tmp_path):
    clock = Clock(D0 + 10 * DAY_MS)
    r = D.Runner(tmp_path, Desk(), SIGS, get=Rest(tmp_path, clock), clock=clock, sleep=clock.sleep, spawn=None, pause=0)
    r.day = {"day": np.array([D0]), "state": 0.0, "hole": np.array([False]), "symbols": np.array(NAMES),
             "coins": np.array([*intraday.SYMBOLS, *[""] * (D.release.COINS - 2)])}
    return r


def entry(end, side=1, **levels):
    return {"symbol": "BTCUSDT", "side": side, "weight": 0.5, "end": end, "lo": -math.inf, "hi": math.inf, "reward": math.inf,
            "price": 100.0, **levels}


def test_a_twin_stays_out_of_the_wrong_regime(runner):
    sig, now = next(s for s in SIGS if s.name == "news_follow"), runner.now()
    runner.enter(sig, [entry(now + HOUR)], now)
    a, b = runner.desk.of("news_follow")[0], runner.desk.of("news_follow@trend")[0]
    assert a["weights"] == {"BTCUSDT": 0.5} and a["active"] and not a["hold"]
    assert b["hold"] and not b["active"] and b["state"] == 0 and list(runner.s["held"]) == ["news_follow"]


def test_an_exit_is_made_after_a_restart_and_when_desk_was_away(runner):
    sig, now = next(s for s in SIGS if s.name == "overnight_btc"), runner.now()
    runner.enter(sig, [entry(now + HOUR)], now)
    again = D.Runner(runner.root, Desk(), SIGS, get=runner.tail.get, clock=Clock(now + 3 * HOUR), sleep=lambda s: None)
    assert again.next_exit() == now + HOUR and again.s["opened"] == runner.s["opened"]
    again.desk.down = True
    again.leave(again.now())
    assert again.next_exit() == now + HOUR
    again.desk.down = False
    again.leave(again.now())
    out, = again.desk.sent
    assert (out["weights"], out["id"]) == ({}, D.stamp(now + HOUR) + "-out") and not again.s["held"]


def test_a_position_whose_stop_was_refused_is_closed(runner):
    sig, now = next(s for s in SIGS if s.name == "london_breakout"), runner.now()
    runner.desk.refuse = "-stop"
    runner.enter(sig, [entry(now + HOUR, lo=101.0, hi=110.0, reward=1.5)], now)
    kinds = [b["id"].rsplit("-", 1)[1] for b in runner.desk.of("london_breakout")]
    assert kinds[0] == "in" and kinds[-1] == "out" and runner.desk.sent[-2 if len(runner.desk.sent) > 3 else -1]["account"]


def test_a_corrected_wall_clock_moves_no_decision(tmp_path, monkeypatch):
    """Windows puts the clock forward by 3.7 s at once every morning (TG-107)."""
    began, step = D.time.monotonic(), [0.0]
    wall = lambda: 1.8e9 + D.time.monotonic() - began + step[0]  # noqa: E731
    monkeypatch.setattr(D.time, "time", wall)
    monkeypatch.setattr(D, "STARTED", (wall() - D.time.monotonic()) * 1000)
    r = D.Runner(tmp_path, Desk(), SIGS, get=lambda url: {"serverTime": (wall() + 3.7 - step[0]) * 1000}, spawn=None, pause=0)
    r.measure()
    right = lambda: (wall() - step[0] + 3.7) * 1000  # noqa: E731
    assert abs(r.now() - right()) < 200
    step[0] = 3.7
    assert abs(r.now() - right()) < 200  # before it is measured again
    r.measure()
    assert abs(r.now() - right()) < 200


def test_a_time_slept_through_is_skipped(runner, caplog):
    clock, before = runner.clock, runner.now()
    runner.ready, runner.children, called = True, lambda: None, []
    runner.minutes = lambda m, early=False: called.append(m)
    runner.wait = lambda until: setattr(clock, "t", clock.t + 8 * HOUR)
    after = runner.step(before + 10_000)
    assert not called and after == before + 8 * HOUR - D.LATE_MS and "missed" in caplog.text


def test_a_coin_that_left_the_universe_is_read_to_its_end_and_a_missing_one_stops_nobody(runner):
    day, h = D0 + np.arange(41) * DAY_MS, D0 + 40 * DAY_MS + HOUR
    inside = np.ones((41, 3), bool)
    inside[21:, 1] = False  # S0 left on day 21, S1 is not at the exchange
    runner.day = {"day": day, "symbols": np.array(["BTCUSDT", "S0USDT", "S1USDT"]), "universe": inside, "member": inside & False,
                  "hole": np.zeros(41, bool)}
    runner.tail.first, asked = D0, []

    def marks(symbols, end):
        asked.append((*symbols, end))
        if symbols == ["S1USDT"]:
            raise ConnectionError("no such symbol")
        lh.store_marks(Path(runner.tail.dir), symbols[0], np.array([D0]), np.array([1.0]))
    runner.tail.marks = marks
    runner.collect(h)
    assert sorted(asked) == [("BTCUSDT", h), ("S0USDT", D0 + 26 * DAY_MS), ("S1USDT", h)]
    asked.clear(), runner.collect(h + 4 * HOUR)
    assert sorted(asked) == [("BTCUSDT", h + 4 * HOUR), ("S1USDT", h + 4 * HOUR)]
    assert list(runner.s["errors"]) == ["the data of S1USDT"]
    p, _ = runner.window(h)
    assert p.universe[:21, :2].all() and not p.universe[21:, 1].any() and not p.universe[:, 2].any()


def test_coins_are_read_side_by_side(runner):
    """One by one they took longer than the hourly models wait, and 514 books missed their decision every 4 hours."""
    names = np.array([f"S{i}USDT" for i in range(D.AT_ONCE)])
    runner.day = {"day": D0 + np.arange(41) * DAY_MS, "symbols": names, "universe": np.ones((41, len(names)), bool),
                  "member": np.zeros((41, len(names)), bool), "hole": np.zeros(41, bool)}
    together = threading.Barrier(D.AT_ONCE)
    runner.tail.marks = lambda symbols, end: together.wait(10)  # breaks unless all of them are being read
    runner.collect(D0 + 40 * DAY_MS + HOUR)
    assert not runner.s["errors"] and runner.complete == set(names)


def test_the_tail_begins_in_the_store_and_reads_a_taker_ratio_where_the_files_have_it(tmp_path):
    clock, ts = Clock(D0 + DAY_MS), D0 + np.arange(288) * FIVE
    old = ts < D0 + 12 * HOUR
    for root, keep in ((tmp_path / "store", old), (tmp_path / "exchange", ts >= 0)):
        store_metrics(root, "BTCUSDT", ts[keep], taker_ratio=np.arange(288.0)[keep] + 1, oi=np.arange(288.0)[keep] + 5)
    tail = D.Tail(tmp_path / "store", tmp_path / "store" / "fast", D0, Rest(tmp_path / "exchange", clock), 0)
    assert tail.metrics(["BTCUSDT"], int(ts[-1])) == ts[-1]
    t = pq.read_table(metrics.path(tail.dir, "BTCUSDT"))
    assert t["ts"].to_pylist() == ts.tolist() and t["taker_ratio"].to_pylist() == list(range(1, 289))
    assert t["oi"].to_pylist() == list(range(5, 293))  # nothing already there was emptied
    joined = D.Joined(tmp_path / "store", tail.dir).read_table(metrics.path(tmp_path / "store", "BTCUSDT"))
    assert joined["oi"].to_pylist() == list(range(5, 293))


def test_what_the_paper_books_saw_is_read_only_when_it_is_there(tmp_path):
    assert D.paper_says(tmp_path, RELEASE) is None
    path = tmp_path / "paper" / "books" / "news_60m" / "events.jsonl"
    path.parent.mkdir(parents=True)
    line = {"seq": 3, "type": "release", "release": RELEASE, "score": 1.5, "figures": {"cpi_mm": 0.4},
            "expected": {"cpi_mm": 0.2}, "z": {"cpi_mm": 1.5}}
    path.write_text(json.dumps({"type": "funding"}) + "\n" + json.dumps(line)[:40])
    assert D.paper_says(tmp_path, RELEASE) is None
    path.write_text(json.dumps(line) + "\n" + json.dumps({"type": "decision"}) + "\n")
    assert D.paper_says(tmp_path, RELEASE)["score"] == 1.5 and D.paper_says(tmp_path, RELEASE + 1) is None


def test_a_hawkish_number_is_sold_when_it_is_known(runner, tmp_path, monkeypatch):
    ts = runner.now()
    monkeypatch.setattr(D, "releases", lambda root, before: [
        {"ts": ts - 7 * DAY_MS, "kinds": ["NFP"], "z": {}, "surprise": {}, "score": 0.0, "rate_change": None}])
    monkeypatch.setattr(D, "paper_says", lambda root, t: runner.now() >= ts + 17_000 and {
        "score": 1.5, "z": {"cpi_mm": 1.5}, "figures": {"cpi_mm": 0.4}, "expected": {"cpi_mm": 0.2}, "decided_s": 17.0} or None)
    runner.sigs = [s for s in D.catalogue() if s.strategy == "surprise"]
    for s in intraday.SYMBOLS:
        lh.store_marks(tmp_path, s, np.arange(D0, ts + 5 * MIN, MIN), np.full((ts + 5 * MIN - D0) // MIN, 100.0))
    runner.release(ts)
    got = {b["account"]: b for b in runner.desk.sent}
    assert {k: v["weights"] for k, v in got.items()} == {s.name: {"BTCUSDT": -0.5, "ETHUSDT": -0.5} for s in runner.sigs}
    after = {k: (b["decided_ms"] - ts) / 1000 for k, b in got.items()}
    assert after["surprise:lag=5,hold=5"] == pytest.approx(17, abs=0.5) and after["surprise:lag=60,hold=60"] == pytest.approx(60, abs=0.5)
    ends = {a: r[0]["end"] - r[0]["at"] for a, r in runner.s["held"].items()}
    assert ends == {s.name: s.params["hold"] * MIN for s in runner.sigs}


def test_names_and_targets_fit_desk():
    accounts = [a for s in D.catalogue() for a in s.accounts()]
    assert len(set(accounts)) == len(accounts) and all(re.fullmatch(r"[A-Za-z0-9_.:=,@+-]{1,80}", a) for a in accounts)
    assert {s.target for s in D.catalogue() if s.model != "rule"} == {None} and set(D.TARGET.values()) <= set(signals.REGIMES)
    assert {f for f, _, _ in (*hourly.GRID, *pooled.GRID, *sessions.GRID)} <= {s.strategy for s in D.catalogue()}
