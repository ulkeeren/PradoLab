import json
from urllib.parse import parse_qs, urlsplit

from pradolab.macro import headlines as h, store
from pradolab.macro.sources import et_ms, row

JUICE, SQUAWK = h.ACCOUNTS
CPI = ("US CPI (M/M) Oct: 0.4% (est 0.3%; prev 0.6%)\n- Core CPI (M/M):  -0.1 % (est –0.2%; prev 0.3%)\n"
       "- CPI (Y/Y): 3.0% (est 3.1%; prev 2.9%)")


def test_parse_both_desks():
    f = lambda text: {r["series"]: (r["actual"], r["expected"]) for r in h.parse(text)}
    assert f("🔴 ⚠️ BREAKING: US CPI MOM ACTUAL -0.1% (FORECAST -0.1%, PREVIOUS 0.4%) $MACRO") == {"cpi_mm": (-0.1, -0.1)}
    assert f("US NONFARM PAYROLLS ACTUAL -23K (FORECAST -, PREVIOUS 162K) $MACRO") == {"payrolls": (-23.0, None)}
    assert f(CPI) == {"cpi_mm": (0.4, 0.3), "core_cpi_mm": (-0.1, -0.2)}  # the yearly rates are not ours
    assert f("US Change in Nonfarm Payrolls Jan: 130k (est 65K; prev 50K; prev R 48K)\n- Unemployment Rate: 4.3% (est "
             "4.4%; prev 4.4%)\n- Avg Hourly Earnings (M/M): 0.4% (est 0.3%)") == {"payrolls": (130.0, 65.0),
                                                                                "unemployment": (4.3, 4.4)}
    assert f("US GDP Annualised (Q/Q) Q3 S: 4.3% (est 3.5%; prev 3.4%)\n- GDP Price Index: 1.9% (est 2.3%)") == {
        "gdp": (4.3, 3.5)}


def test_parse_leaves_everything_else():
    for text in ("CANADIAN CPI MOM ACTUAL 0.4% (FORECAST 0.3%, PREVIOUS 0.6%) $MACRO", "UK CPI (M/M) Oct: 0.4% (est 0.3%)",
                 "US CORE CPI YOY ACTUAL 2.9% (FORECAST 2.9%, PREVIOUS -) $MACRO", "US CPI came in at 0.4%, est 0.3%", "",
                 "US GOVERNMENT PAYROLLS ACTUAL 22K (FORECAST -, PREVIOUS -16K) $MACRO",
                 "US NONFARM PAYROLLS ACTUAL 0.2M (FORECAST 0.1M, PREVIOUS 0.3M) $MACRO"):  # a unit we do not know
        assert h.parse(text) == []


def _post(did, n, at, text, by=None):
    return {"post": {"author": {"did": by or did}, "uri": f"at://{did}/{n}", "indexedAt": at, "record": {"text": text}}}


class Feed:
    """The public API: two pages for one desk, one for the other."""

    def __init__(self):
        self.calls = []
        self.pages = {(SQUAWK, None): [_post(SQUAWK, 3, "2026-11-10T13:30:36Z", CPI),
                                       _post(SQUAWK, 9, "2026-11-09T09:00:00Z", CPI, by="did:plc:someone")],
                      (SQUAWK, "p2"): [_post(SQUAWK, 1, "2026-10-14T12:31:00Z", "US CPI (M/M) Sep: 0.9% (est 0.6%)")],
                      (JUICE, None): [_post(JUICE, 2, "2026-11-10T13:32:24Z",
                                            "US CPI MOM ACTUAL 0.4% (FORECAST 0.2%, PREVIOUS 0.6%) $MACRO")]}

    def get(self, url):
        q = parse_qs(urlsplit(url).query)
        key = q["actor"][0], q.get("cursor", [None])[0]
        self.calls.append(key)
        return json.dumps({"feed": self.pages[key], **({"cursor": "p2"} if key == (SQUAWK, None) else {})}).encode()


def test_update_and_check_against_the_official_figure(tmp_path):
    feed, ts = Feed(), et_ms(2026, 11, 10)
    assert h.update(tmp_path, feed) and len(feed.calls) == 3
    rows = store.load(tmp_path, "headlines")
    assert [(r["series"], r["account"]) for r in rows] == [
        ("cpi_mm", "LiveSquawk"), ("core_cpi_mm", "LiveSquawk"), ("cpi_mm", "LiveSquawk"), ("cpi_mm", "FinancialJuice")]
    feed.calls.clear()
    assert h.update(tmp_path, feed) is None and (SQUAWK, "p2") not in feed.calls  # stops at what is stored
    store.save(tmp_path, "events", store.finish([
        row("us-cpi_mm-20261110", "CPI", "US", "CPI m/m (Oct 2026)", ts, actual=0.4),
        row("us-core_cpi_mm-20261110", "CPI", "US", "Core CPI m/m (Oct 2026)", ts, actual=0.2),
        row("us-cpi_mm-20261014", "CPI", "US", "CPI m/m (Sep 2026)", et_ms(2026, 10, 14), actual=0.6)]), store.EVENTS)
    # the desks differ on the forecast: the first one posted; a figure the official source does not confirm is left out
    assert h.checked(tmp_path) == {("cpi_mm", ts): {"expected": 0.3, "actual": 0.4, "seen": ts + 36_000}}
