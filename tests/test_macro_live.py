import json
import threading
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
    assert live.fed_statement(date(2026, 12, 9))(b"<p>The Committee met.</p>") == {}


def test_gdp_and_fed():
    assert live.bea_gdp(b"<h2>GDP</h2> <span>Q3 2026 (2nd)</span> <b>-0.5%</b> <span>Q2 2026</span><b>+2.2%</b>") == {
        "gdp": -0.5}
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


def test_a_page_counts_only_once_it_changed(monkeypatch):
    clock, old = Clock(-60_000.0), income("October", "increased 0.3 percent", "increased 0.3 percent")
    new = income("November", "increased 0.3 percent", "increased 0.3 percent")
    answers = [old, old, b"", ConnectionError(), old, new]
    page, got = live.Page("bea_income", "https://x.test/a", live.bea_income), []

    def get():
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a, 0.2
    monkeypatch.setattr(page, "get", get)
    page.run(0, clock, type("Out", (), {"put": lambda self, r: got.append(r)})(), clock)
    # the same figures as last month, but November's page: read at the 5th question after the release
    assert got == [{"source": "bea_income", "values": {"pce_mm": 0.3, "core_pce_mm": 0.3}, "seen": 4000.0,
                    "took_ms": 200}]
    assert not answers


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
