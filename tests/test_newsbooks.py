import json

import pytest

from pradolab.macro import expect, live
from pradolab.xs import books, newsbooks
from pradolab.xs.books import DAY_MS, HOUR_MS, MINUTE_MS, Runner
from tests.test_books import D0, Venue

TS = D0 + 13 * HOUR_MS + 30 * MINUTE_MS
KNOWN = [{"ts": TS, "series": s, "expected": e, "sd": 0.1} for s, e in (("cpi_mm", 0.2), ("core_cpi_mm", 0.3))]


class World:
    """A runner with a fake venue, clock and sources. `say`: [(seconds after the release, source, figures)]."""

    def __init__(self, root, monkeypatch, say=(), known=KNOWN):
        self.root, self.v, self.say = root, Venue(ETHUSDT=2_000.0), say
        monkeypatch.setattr(books, "BOOKS", {})
        monkeypatch.setattr(live, "coming", lambda root, now: (TS, ["CPI"]) if now < TS else None)
        monkeypatch.setattr(expect, "surprises", lambda root: known)
        self.updates = []
        monkeypatch.setattr(newsbooks, "update_calendar", lambda root, log: self.updates.append("calendar"))
        monkeypatch.setattr(expect, "update", lambda root: self.updates.append("nowcast"))
        (root / "macro").mkdir()
        self.start()

    def start(self):
        desk = newsbooks.Desk(self.root, self.read, lambda: self.depth, lambda: 0.0, self.sleep, lambda: self.v.now)
        self.r = Runner(self.root, self.v.get, clock=lambda: self.v.now, desk=desk)

    def sleep(self, s):
        self.v.now += round(s * 1000)

    def depth(self, sym):
        return {k: [[float(p), float(q)] for p, q in v] for k, v in
                self.v.get(f"https://fapi.binance.com/fapi/v1/depth?symbol={sym}&limit=100").items()}

    def read(self, kinds, ts, until_s, clock):
        assert (kinds, ts) == (["CPI"], TS) and clock() < ts - live.READY_S * 1000  # in time for the old pages
        return self.answers(ts, until_s, clock)

    def answers(self, ts, until_s, clock):
        say = list(self.say)
        while clock() < ts + until_s * 1000:
            if say and clock() >= ts + say[0][0] * 1000:
                after, source, values = say.pop(0)
                yield {"source": source, "values": values, "seen": clock(), "took_ms": 1}
            else:
                self.v.now += 200
                yield None

    def tick(self, ms):
        self.v.now = ms
        self.r.tick()
        if self.r.desk.job:
            self.r.desk.job.join()

    def rows(self, name, log="events", kind="release"):
        path = self.root / "paper" / "books" / name / f"{log}.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if r.get("type") == kind] if log == "events" else rows

    def held(self, name):
        s = json.loads((self.root / "paper" / "books" / name / "state.json").read_text())
        return {k: p["positionAmt"] for k, p in s["account"]["positions"].items() if p["positionAmt"]}


@pytest.fixture
def world(tmp_path, monkeypatch):
    return lambda *a, **kw: World(tmp_path, monkeypatch, *a, **kw)


HOT = {"cpi_mm": 0.4, "core_cpi_mm": 0.5}  # two usual misses above what was expected


def test_a_hot_number_is_sold_at_once_and_bought_back_on_time(world):
    w = world([(2, "bls_api", HOT)])
    w.tick(TS - 2 * MINUTE_MS)
    assert w.rows("news_60m") == []
    w.tick(TS - 55_000)
    # half of 10,000 USDT short in each, in lot steps of 0.001
    assert w.held("news_60m") == w.held("news_5m") == {"BTCUSDT": -0.1, "ETHUSDT": -2.5}
    e = w.rows("news_60m")[0]
    assert e["score"] == pytest.approx(2) and e["figures"] == HOT and e["read"] == [["bls_api", 2.0]]
    assert e["after_s"] == 2.0 and e["moves"] == [0, 0]
    assert json.loads((w.root / "macro" / "readings.jsonl").read_text())["source"] == "bls_api"
    w.tick(TS + 5 * MINUTE_MS)
    assert len(w.held("news_5m")) == 2  # five minutes count from the entry, not from the release
    w.start()  # a restart forgets nothing
    w.tick(TS + 6 * MINUTE_MS)
    assert w.held("news_5m") == {} and w.held("news_60m") == {"BTCUSDT": -0.1, "ETHUSDT": -2.5}
    w.tick(TS + 61 * MINUTE_MS)
    assert w.held("news_60m") == {} and len(w.rows("news_60m", kind="release_exit")) == 1
    assert len(w.rows("news_60m", "fills")) == 4


def test_a_soft_number_is_bought_and_a_small_surprise_is_left_alone(world):
    w = world([(1, "bls_api", {"cpi_mm": 0.0, "core_cpi_mm": 0.2})])  # 2 and 1 usual misses below
    w.tick(TS - 55_000)
    assert all(q > 0 for q in w.held("news_60m").values()) and len(w.held("news_60m")) == 2


def test_a_small_surprise_is_logged_but_not_traded(world):
    w = world([(1, "bls_api", {"cpi_mm": 0.2, "core_cpi_mm": 0.35})])
    w.tick(TS - 55_000)
    assert w.held("news_60m") == {} and w.rows("news_60m")[0]["orders"] == []


def test_it_waits_a_moment_for_the_other_series_but_not_for_ever(world):
    w = world([(10, "LiveSquawk", {"cpi_mm": 0.4, "gdp": 9.0}), (12, "bls_api", {"cpi_mm": 0.1, "core_cpi_mm": 0.3})])
    w.tick(TS - 55_000)
    e = w.rows("news_60m")[0]
    assert e["figures"] == {"cpi_mm": 0.4, "core_cpi_mm": 0.3} and e["after_s"] == 12  # the first word on each counts


def test_one_series_alone_is_enough_after_three_seconds(world):
    w = world([(10, "LiveSquawk", {"cpi_mm": 0.4}), (40, "bls_api", HOT)])
    w.tick(TS - 55_000)
    e = w.rows("news_60m")[0]
    assert e["figures"] == {"cpi_mm": 0.4} and 13 <= e["after_s"] < 14


def test_silence_trades_nothing(world):
    w = world([])
    w.tick(TS - 55_000)
    assert w.held("news_60m") == {} and w.rows("news_60m") == [] and TS + 90_000 <= w.v.now < TS + 91_000


def test_a_release_nobody_expected_anything_of_is_not_waited_for(world):
    w = world([(1, "fed", {"fomc": 4.0})], known=[])
    w.tick(TS - 55_000)
    assert w.v.now == TS - 55_000 and w.rows("news_60m") == []


def test_one_account_in_trouble_does_not_stop_the_other(world, monkeypatch):
    w = world([(2, "bls_api", HOT)])
    w.tick(TS - 2 * MINUTE_MS)
    enter = newsbooks.NewsBook.enter
    monkeypatch.setattr(newsbooks.NewsBook, "enter",
                        lambda self, *a: 1 / 0 if self.name == "news_60m" else enter(self, *a))
    w.tick(TS - 55_000)
    assert w.held("news_60m") == {} and len(w.held("news_5m")) == 2


def test_the_calendar_is_refreshed_once_a_day_away_from_a_release(world):
    w = world()
    w.tick(D0 + 5 * HOUR_MS)
    assert w.updates == []
    w.tick(D0 + 6 * HOUR_MS)
    w.tick(D0 + 7 * HOUR_MS)
    assert w.updates == ["calendar", "nowcast"]
    w.tick(D0 + DAY_MS + 6 * HOUR_MS)
    assert len(w.updates) == 4
