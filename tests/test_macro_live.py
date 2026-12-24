import http.client
import json
import logging
import queue
import threading
import time
from datetime import date

import pytest

from pradolab.macro import live

INCOME = ("<title>Personal Income and Outlays, {} 2026 | BEA</title><p>From the preceding month, the PCE price index "
          "for {} {}. Excluding food and energy, the PCE price index {}. From the same month one year ago, the PCE price "
          "index for {} increased 3.8 percent. Excluding food and energy, the PCE price index increased 3.3 percent from "
          "one year ago.</p>")


def income(month, headline, core) -> bytes:
    return INCOME.format(month, month, headline, core, month).encode()


@pytest.mark.parametrize("headline, core, want", [
    ("increased 0.3 percent", "also increased 0.2 percent", (0.3, 0.2)),
    ("decreased 0.1 percent", "was unchanged", (-0.1, 0.0)),
    ("was virtually unchanged", "declined by 0.1 percent", (0.0, -0.1))])
def test_bea_income(headline, core, want):
    assert live.bea_income(income("October", headline, core)) == dict(zip(("pce_mm", "core_pce_mm"), want))


def test_pages_that_do_not_say_it():
    assert live.bea_income(b"<title>Page not found</title>") == {} == live.bea_gdp(b"<html>Q3 2026</html>")
    # an item without its figure must not borrow the next one's
    assert live.bea_gdp(rss("GDP (Advance Estimate), 4th Quarter 2026", "") + rss("Personal Income", "+0.3")) == {}
    assert live.fed_statement(date(2026, 12, 9))(b"<p>The Committee met.</p>") == {}


def rss(title, figure) -> bytes:
    now = f"<percentChange>{figure}</percentChange>" if figure else ""
    return f"<item name='x'> <title>{title}</title> <data> <main> <current> {now} </current> </data> </item>".encode()


def test_gdp_and_fed():
    third = rss("GDP, (Third Estimate), Industries, Corporate Profits, 3rd Quarter 2026", "-0.5")
    feed = rss("GDP by County and Personal Income by County, 2025", "+9.9") + third
    assert live.bea_gdp(feed) == {"gdp": -0.5}
    # the same figure in the next estimate of the same quarter is a new release
    assert live._label(feed) != live._label(feed.replace(b"Third", b"Second"))
    page = b"<p>decided to raise the target range for the federal funds rate to 4 to 4-1/4 percent</p>"
    assert live.fed_statement(date(2026, 12, 9))(page) == {"fomc": 4.25}


def _bls(kind, *values):
    return json.dumps({"Results": {"series": [
        {"seriesID": i, "data": [{"year": "2026", "period": "M11", "value": v[0]}, {"value": v[1]}, {"value": "1"}]}
        for i, v in zip(live.BLS[kind], values)]}}).encode()


def test_bls_levels_become_the_published_figures():
    cpi = live.bls("CPI")(_bls("CPI", ("337.196", "337.500"), ("300.6", "300.0")))
    assert cpi == {"cpi_mm": -0.1, "core_cpi_mm": 0.2}
    assert live.bls("NFP")(_bls("NFP", ("159029", "159000"), ("4.2", "4.1"))) == {"payrolls": 29.0, "unemployment": 4.2}
    assert live.bls("CPI")(b'{"status": "REQUEST_NOT_PROCESSED", "Results": {}}') == {}  # over the daily limit


class Clock:
    """Exchange time that jumps ahead whenever somebody waits."""

    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now

    def wait(self, s):
        self.now += s * 1000
        return False


def run(page, clock, stop=None):
    out = queue.Queue()
    page.run(0, clock, out, stop or clock)
    return out


@pytest.fixture
def one_lane(monkeypatch):
    monkeypatch.setattr(live, "LANES", 1)  # the fake clock cannot serve several


def asked(monkeypatch, page, answers):
    def get():
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(page, "get", get)
    return page


def test_a_page_counts_only_once_it_changed(monkeypatch, one_lane):
    clock, old = Clock(-60_000.0), income("October", "increased 0.3 percent", "increased 0.3 percent")
    new = income("November", "increased 0.3 percent", "increased 0.3 percent")
    answers = [ConnectionError(), old, old, b"", ConnectionError(), old, new]
    page = asked(monkeypatch, live.Page("bea_income", "https://x.test/a", live.bea_income), answers)
    got = run(page, clock).get_nowait()
    # the same figures as last month, but November's page: read at the 5th question after the release
    assert (got.pop("took_ms") >= 0, got) == (True, {"source": "bea_income", "seen": 2000.0,
                                                    "values": {"pce_mm": 0.3, "core_pce_mm": 0.3}})
    assert not answers


def test_old_figures_never_pass_for_new_ones(monkeypatch, one_lane, caplog):
    """The site is down until the release, then shows last month's page: nothing may be read from it."""
    old = income("October", "increased 0.3 percent", "increased 0.3 percent")
    answers = [ConnectionError()] * 17 + [old] * 9
    page = asked(monkeypatch, live.Page("bls_key", "https://x.test/a", live.bea_income), answers)
    assert run(page, Clock(-60_000.0)).empty()
    assert "unknown, not used" in caplog.text
    # a page born with the release has no old state to mistake: missing before, whatever it says counts
    page = asked(monkeypatch, live.Page("bea_income", "https://x.test/a", live.bea_income, born=True), [b"", b"", old])
    assert run(page, Clock(-60_000.0)).get_nowait()["seen"] == 500.0


def test_a_hanging_answer_holds_up_nothing(monkeypatch):
    monkeypatch.setattr(live, "READY_S", 0.4)
    monkeypatch.setattr(live, "TIMEOUT_S", 0.1)
    page, ts, lock, n = live.Page("a", "https://x.test/a", lambda b: {"x": 1.0}, born=True), time.time() + 0.5, \
        threading.Lock(), [0]

    def get():
        if time.time() < ts:
            return b""
        with lock:
            n[0] += 1
            first = n[0] == 1
        if first:
            time.sleep(2)  # hangs; the next lane asks half a second after it
        return b"new"
    monkeypatch.setattr(page, "get", get)
    out = queue.Queue()
    threading.Thread(target=page.run, args=(ts * 1000, lambda: time.time() * 1000, out, threading.Event())).start()
    assert 400 < out.get(timeout=3)["seen"] - ts * 1000 < 1500
    time.sleep(max(0.0, ts + 2.3 - time.time()))
    assert out.empty() and n[0] < 5  # the late answer does not count again, and nobody goes on asking


def test_turns_missed_while_an_answer_hung_are_not_made_up_for(monkeypatch, one_lane):
    """Otherwise a slow BLS API would use up the day's questions."""
    clock, at = Clock(-60_000.0), []

    def get():
        at.append(clock.now / 1000)
        clock.now += 3000
        return b"old"
    page = live.Page("a", "https://x.test/a", lambda b: {"x": 1.0}, at=(0.5, 2, 4, 7))
    monkeypatch.setattr(page, "get", get)
    assert run(page, clock).empty() and at == [-20.0, 0.5, 4.0, 7.0]


def test_times_slow_down():
    t = live.Page("a", "https://x.test/a", None).times()
    t = [next(t) for _ in range(200)]
    assert t[:3] == [0.0, 0.5, 1.0] and sum(x <= 600 for x in t) == 199  # a BLS key has 500 questions a day


def test_get_passes_the_cache_and_refuses_errors(monkeypatch):
    sent, status = [], [200]

    class Conn:
        def __init__(self, host, timeout, context):
            pass

        def request(self, method, path, body, headers):
            sent.append((method, path, body))

        def getresponse(self):
            return type("R", (), {"status": status[0], "read": lambda self: b"page"})()
    monkeypatch.setattr(live.http.client, "HTTPSConnection", Conn)
    page = live.Page("a", "https://x.test/a", None, born=True)
    assert page.get() == page.get() == b"page"
    assert sent[0][1].startswith("/a?") and sent[0][1] != sent[1][1]
    status[0] = 404
    assert page.get() == b""
    status[0] = 503  # overloaded: not the same as "no page"
    with pytest.raises(http.client.HTTPException):
        page.get()
    status[0] = 200
    live.Page("b", "https://x.test/b", None, body="{}").get()
    assert sent[-1] == ("POST", "/b", "{}")


def test_a_bls_key_adds_a_source_and_is_never_logged(monkeypatch, caplog, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("BLS_API_KEY", raising=False)
    names = lambda: [s.name for s in live.sources(["CPI"], 1_798_032_600_000)]  # noqa: E731
    assert names() == ["bls_api", "bluesky"]
    monkeypatch.setenv("BLS_API_KEY", "not-a-real-key")
    assert names() == ["bls_api", "bls_key", "bluesky"]
    page = live.sources(["CPI"], 1_798_032_600_000)[1]
    assert page.path == "/publicAPI/v2/timeseries/data/" and json.loads(page.body)["registrationkey"].startswith("not")
    page.conn = type("C", (), {"request": lambda self, *a: (_ for _ in ()).throw(ConnectionError("dropped"))})()
    monkeypatch.setattr(live, "LANES", 1)
    monkeypatch.setattr(live.Page, "times", lambda self: iter([0.0, 0.5]))
    monkeypatch.setattr(live.http.client, "HTTPSConnection", lambda *a, **k: page.conn)
    with caplog.at_level(logging.DEBUG):
        run(page, Clock(-60_000.0))
    assert "bls_key" in caplog.text and "not-a-real-key" not in caplog.text


def test_read_gives_every_answer_and_stops_the_sources():
    stopped = threading.Event()

    class Source:
        def __init__(self, name):
            self.name = name

        def run(self, ts, clock, out, stop):
            out.put({"source": self.name, "seen": 5.0})
            stop.wait(10)
            stopped.set()
    it = live.read(["CPI"], 0, 60, lambda: 0.0, given=[Source("a")])
    assert next(it)["source"] == "a"
    assert next(it) is None  # nobody else speaks: the caller gets a turn
    it.close()
    assert stopped.wait(2)
    assert list(live.read(["CPI"], 0, 60, lambda: 61_000.0, given=[])) == []


def test_the_page_of_the_month_before_the_release():
    page = live.sources(["PCE"], 1_798_032_600_000)[0]  # 2026-12-23
    assert page.path == "/news/2026/personal-income-and-outlays-november-2026"
    assert live.sources(["PCE"], 1_801_056_600_000)[0].path == "/news/2027/personal-income-and-outlays-december-2026"


def test_offset_uses_the_quickest_answer():
    assert abs(live.offset_ms(lambda: {"serverTime": live.time.time() * 1000 + 915}) - 915) < 50
