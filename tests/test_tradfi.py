"""The live signals for all markets: splice, signs, clocks, sizes, regimes, and models that equal the bench's (TG-80)."""
import json
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest

from pradolab.backtest.strategies import STRATEGIES
from pradolab.xs import markets, signals, turning, turns
from pradolab.xs import tradfi as t
from test_turning import world as made

DAY = 86_400_000
MONDAY = 20_458 * DAY  # Monday 5 January 2026, 00:00


def official(days: int, end: int) -> markets.Markets:
    """Two stock markets, a bond, a currency and a coin whose last day ends at `end`."""
    rng, day = np.random.default_rng(3), end - np.arange(days)[::-1] * DAY
    week, series = day[t.weekday(day)], []
    for name, kind in (("US stocks", "stocks"), ("10-year bond", "bonds"), ("JPY", "currencies"), ("BTCUSDT", "coins")):
        d = day if kind == "coins" else week
        series.append((name, kind, d, np.r_[np.nan, rng.normal(0, 0.01, len(d) - 1)]))
    return markets._panel(series, day, np.full((days, 6), np.nan))


def candle(first: int, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    return np.column_stack([first + np.arange(n) * DAY, c * 1.01, c * 0.98, c, np.full(n, 0.0001)])


PICKS = (t.Pick("SPYUSDT", "US stocks", "stocks"), t.Pick("TMFUSDT", "10-year bond", "bonds", scale=4.0),
         t.Pick("USDJPYUSDC", "JPY", "currencies", -1), t.Pick("XAGUSDT", "Silver", "commodities"), t.Pick("BTCUSDT", "BTCUSDT", "coins"))


def spliced(n: int = 40, days: int = 400):
    end = MONDAY + 5 * DAY  # Saturday 00:00, the end of a Friday
    m = official(days, end)
    x = {p.symbol: candle(end - 10 * DAY, n, i) for i, p in enumerate(PICKS)}
    return m, x, t.extend(m, x, PICKS)


# --- the world -----------------------------------------------------------------------------------------------------------------

def test_the_official_days_stay_and_the_contract_goes_on_after_them():
    m, x, w = spliced()
    old = len(m.day)
    assert np.array_equal(w.m.day[:old], m.day) and w.m.day[-1] == x["BTCUSDT"][-1, 0]
    for j, name in enumerate(m.name.tolist()):
        assert np.array_equal(w.m.r[:old, w.m.name.tolist().index(name)], m.r[:, j], equal_nan=True)
    at = {n: j for j, n in enumerate(w.m.name.tolist())}
    c = {s: dict(zip(v[:, 0].astype(int).tolist(), v[:, 3])) for s, v in x.items()}
    friday, monday, tuesday = MONDAY + 5 * DAY, MONDAY + 8 * DAY, MONDAY + 9 * DAY  # the midnights that end them
    r = lambda name, day: w.m.r[np.searchsorted(w.m.day, day), at[name]]  # noqa: E731
    assert r("US stocks", monday) == pytest.approx(c["SPYUSDT"][monday] / c["SPYUSDT"][friday] - 1 - 0.0003)  # three days of funding
    assert r("US stocks", tuesday) == pytest.approx(c["SPYUSDT"][tuesday] / c["SPYUSDT"][monday] - 1 - 0.0001)
    assert r("JPY", tuesday) == pytest.approx(c["USDJPYUSDC"][monday] / c["USDJPYUSDC"][tuesday] - 1 + 0.0001)  # a dearer dollar is a cheaper yen
    assert r("10-year bond", tuesday) == pytest.approx((c["TMFUSDT"][tuesday] / c["TMFUSDT"][monday] - 1 - 0.0001) / 4)
    assert r("BTCUSDT", friday + DAY) == pytest.approx(c["BTCUSDT"][friday + DAY] / c["BTCUSDT"][friday] - 1 - 0.0001)
    assert np.isnan(r("US stocks", friday + DAY)) and w.m.kind[at["Silver"]] == "new commodities"


def test_highs_and_lows_turn_over_with_the_quote():
    w = spliced()[2]
    j = {n: k for k, n in enumerate(w.m.name.tolist())}
    assert w.high[-1, j["BTCUSDT"]] == pytest.approx(1.01) and w.low[-1, j["BTCUSDT"]] == pytest.approx(0.98)
    row = np.flatnonzero(np.isfinite(w.m.r[:, j["JPY"]]))[-1]
    assert w.high[row, j["JPY"]] == pytest.approx(1 / 0.98) and w.low[row, j["JPY"]] == pytest.approx(1 / 1.01)
    assert w.high[row, j["10-year bond"]] == pytest.approx(1.0025) and w.high[5, j["US stocks"]] == 1


def test_a_later_day_changes_nothing_before_it():
    m, x, w = spliced()
    cut = {s: v[:25] for s, v in x.items()}
    a = t.extend(m, cut, PICKS)
    n = len(a.m.day)
    assert np.array_equal(a.m.r, w.m.r[:n], equal_nan=True) and np.array_equal(a.high, w.high[:n])
    assert np.array_equal(a.m.day, w.m.day[:n])


def test_a_gap_between_the_official_file_and_the_contract_is_an_error():
    m, x, _ = spliced()
    x["SPYUSDT"] = candle(int(m.day[-1]) + 4 * DAY, 20)
    with pytest.raises(ValueError, match="begins after"):
        t.extend(m, x, PICKS)


def test_candles_are_fetched_once_and_midnight_funding_belongs_to_the_day_that_ends(tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        q = dict(re.findall(r"(\w+)=([^&]+)", url))
        start, end = int(q["startTime"]), int(q["endTime"])
        if "markPriceKlines" in url:
            return [[d, "1", "3", "1", "2"] for d in range(start, end, DAY)]  # Binance gives candles that OPEN in the range
        return [{"fundingTime": k + 3, "fundingRate": "0.001"} for k in range(MONDAY - 3 * DAY, MONDAY + 9 * DAY, DAY // 3) if start <= k + 3 <= end]

    x = t.candles(tmp_path, "XYZ", MONDAY, MONDAY + 2 * DAY, get)
    assert x[:, 0].tolist() == [MONDAY + DAY, MONDAY + 2 * DAY] and np.allclose(x[:, 4], 0.003)
    n = len(calls)
    assert np.array_equal(t.candles(tmp_path, "XYZ", MONDAY, MONDAY + 2 * DAY, get), x) and len(calls) == n
    more = t.candles(tmp_path, "XYZ", MONDAY, MONDAY + 4 * DAY, get)
    assert np.array_equal(more[:2], x) and np.allclose(more[:, 4], 0.003) and len(more) == 4
    assert np.array_equal(t.candles(tmp_path, "XYZ", MONDAY, MONDAY + 2 * DAY, get), x)  # never a day after the one asked for


# --- what the methods say --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["shu_ml", "shu_ml_own", "pooled", "pooled_own", "cusum1", "stage", "network"])
def test_the_quick_answer_is_that_of_the_full_run(name, tmp_path, monkeypatch):
    m = made()
    want = [m.name[0], m.name[2], m.name[4]]
    full = dict(zip(m.name.tolist(), turns.exposures(m, turning.methods()[name])))
    first = t.says(m, name, want, str(tmp_path))
    assert [first[k][1] for k in want] == [np.isfinite(full[k]).any() for k in want]
    assert np.array_equal([first[k][0] for k in want], [full[k][-1] for k in want], equal_nan=True)  # to the last bit
    if name in t.learned.METHODS:
        import xgboost
        monkeypatch.setattr(xgboost, "train", lambda *a, **k: pytest.fail("fitted again"))
        assert t.says(m, name, want, str(tmp_path)) == first  # all from the files
        assert t.learned._fits.__name__ == "_fits" and t.learned._learn.__name__ == "_learn"  # nothing stays swapped


def test_a_simple_rule_is_the_code_of_the_backtest():
    w = spliced(n=300)[2]
    j = w.m.name.tolist().index("BTCUSDT")
    rows, c = turns.closes_of(w.m, j)
    c = c[1:]
    bars = SimpleNamespace(close=c, high=c * w.high[rows, j], low=c * w.low[rows, j])
    assert t.rule(w, "donchian", {"entry": 20, "exit": 10}, j) == STRATEGIES["donchian"].fn(bars, 20, 10).position[-1]
    assert all(t.rule(w, name, params, j) in (-1, 0, 1) for name, params in t.RULES)
    young = t.extend(w.m, {"XAGUSDT": candle(int(w.m.day[-1]) - 60 * DAY, 60)}, [t.Pick("XAGUSDT", "Copper", "commodities")])
    k = young.m.name.tolist().index("Copper")
    assert math.isnan(t.rule(young, "golden_cross", {"fast": 50, "slow": 200}, k))
    assert t.rule(young, "supertrend", {"n": 10, "k": 3.0}, k) in (-1, 1)


def test_the_regime_of_a_market_needs_both_trends():
    up, down = np.linspace(1, 2, 300), np.linspace(2, 1, 300)
    assert t.trends(up) == 1 and t.trends(down) == -1 and math.isnan(t.trends(up[:252]))
    assert t.trends(np.r_[up, np.linspace(2, 1.7, 60)]) == 0


# --- weights and accounts ---------------------------------------------------------------------------------------------------------

def test_kinds_and_markets_share_equally_and_an_idle_share_stays_empty():
    x, size, on = np.array([1.0, -1, 1, math.nan, 1]), np.array([0.5, 1.2, 1.5, 0.2, 0.2]), np.ones(5, dtype=bool)
    w = t.book(PICKS, x, size, on, 2.0)  # four kinds speak, half of the equity each at size 1
    assert w == pytest.approx({"SPYUSDT": 0.25, "TMFUSDT": -0.15, "USDJPYUSDC": -0.75, "BTCUSDT": 0.1})
    on[2] = False
    assert t.book(PICKS, x, size, on, 2.0) == pytest.approx({"SPYUSDT": 0.25, "TMFUSDT": -0.15, "BTCUSDT": 0.1})
    big = t.book(PICKS, x, size * 10, np.ones(5, dtype=bool), 2.0)
    assert sum(map(abs, big.values())) == pytest.approx(t.GROSS) and big["SPYUSDT"] / big["BTCUSDT"] == pytest.approx(2.5)
    assert t.book(PICKS, np.full(5, math.nan), size, on, 2.0) == {}


def test_accounts_stand_in_wait_for_their_regime_and_have_valid_names():
    w = spliced(n=300)[2]
    names = [p.market for p in w.picks]
    say = lambda v, ever=True: dict.fromkeys(names, (v, ever))  # noqa: E731
    said = {"trend12": say(-1.0), "hold": say(1.0), "absorption": say(0.5), "month1": say(math.nan, False) | {"10-year bond": (1.0, True)}}
    ruled = {"donchian": dict.fromkeys(names[:4], 1.0), "wilder_rsi": dict.fromkeys(names[:4], -1.0)}
    a = t.accounts(w, said, ruled, 1.0)
    assert all(re.fullmatch(r"[A-Za-z0-9_.:=,@+-]{1,80}", k) for k in a)
    assert "all:trend12@trend" in a and "tradfi:donchian@trend" in a and "tradfi:wilder_rsi@neutral" in a and "coins:hold@bull" in a
    assert "coins:month1" not in a and "coins:donchian" not in a and "all:absorption@trend" not in a
    whole = a["all:trend12"]["weights"]
    assert whole["SPYUSDT"] < 0 < whole["USDJPYUSDC"] and set(a["coins:trend12"]["weights"]) == {"BTCUSDT"}
    assert "BTCUSDT" not in a["tradfi:trend12"]["weights"]
    assert a["all:absorption"]["weights"] == pytest.approx({k: v / 2 for k, v in whole.items()})  # it scales the yardstick
    assert a["all:month1"]["weights"]["TMFUSDT"] > 0 > a["all:month1"]["weights"]["SPYUSDT"]  # the yardstick stands in
    assert a["coins:hold@bull"]["active"] and a["coins:hold@bull"]["state"] == 1
    off = t.accounts(w, said, ruled, -1.0)["coins:hold@bull"]
    assert off["weights"] == {} and not off["active"]
    unknown = t.accounts(w, said, ruled, math.nan)
    assert "all:trend12@trend" not in unknown and "coins:trend12" in unknown and "tradfi:trend12@trend" in unknown
    for i, p in enumerate(w.picks[:3]):
        state = t.trends(turns.closes_of(w.m, w.m.name.tolist().index(p.market))[1][1:])
        assert (p.symbol in a["tradfi:trend12@trend"]["weights"]) == (state in (1, -1))


def test_every_target_names_something_that_exists():
    assert set(t.TARGET) <= set(t.methods()) and set(t.TARGET.values()) <= set(signals.REGIMES)
    assert len({n for n, _ in t.RULES}) == len(t.RULES) and set(t.RISK) == {"all", "tradfi", "coins"}
    assert len({p.symbol for p in t.PICKS}) == len({p.market for p in t.PICKS}) == len(t.PICKS)


# --- the clock and desk ------------------------------------------------------------------------------------------------------------

H = 3_600_000


def calendar(day):
    s = lambda a, b, kind="REGULAR": {"startTime": day + int(a * H), "endTime": day + int(b * H), "type": kind}  # noqa: E731
    return {"marketSchedules": {"EQUITY": {"sessions": [s(9, 14.5, "PRE_MARKET"), s(14.5, 21)]}, "COMMODITY": {"sessions": [s(-24, 22)]},
                                "FX": {"sessions": [s(-24, 22)]}}}


def test_the_others_wait_until_new_york_has_been_open_for_half_an_hour():
    c = calendar(MONDAY)
    assert [t.liquid(c, MONDAY + int(h * H)) for h in (1, 10, 14.9, 15, 20.9, 21)] == [False, False, False, True, True, False]
    c["marketSchedules"]["COMMODITY"]["sessions"][0]["type"] = "NO_TRADING"
    assert not t.liquid(c, MONDAY + 16 * H)


class Desk:
    url = "fake"

    def __init__(self):
        self.put, self.rows = [], []

    def call(self, method, path, body=None):
        if method == "PUT":
            return self.put.append(path)
        if method == "GET":
            return []
        self.rows += body["batch"]
        return {"accepted": [r["account"] for r in body["batch"]], "duplicate": [], "rejected": []}


def test_the_runner_decides_once_and_sends_each_set_at_its_own_hour(tmp_path):
    now, desk, tries, weeks = [MONDAY], Desk(), [], []

    def weekly(root, at):
        weeks.append(at)
        if len(weeks) == 1:
            raise OSError("no line")
        return "fine"

    def decide(root, at):
        tries.append(at)
        if len(tries) == 1:
            raise OSError("no line")
        path = tmp_path / "tradfi" / "decisions" / "2026-01-05.json"
        path.parent.mkdir(parents=True)
        one = {"about": {"group": "turning", "strategy": "x", "regime": None}, "weights": {"SPYUSDT": 0.1}, "state": None, "active": True}
        path.write_text(json.dumps({"day": MONDAY, "accounts": {"coins:x": one, "all:x": one}, "failed": {}, "seconds": {}}))

    r = t.Runner(tmp_path, desk, decide, lambda: now[0], lambda url: calendar(MONDAY), weekly)
    seen = []
    for h in (0.2, 0.75, 0.8, 1, 1.1, 14.9, 15.1, 15.2, 16, 17, 23.9):
        now[0] = MONDAY + int(h * H)
        r.tick()
        seen.append([x["account"] for x in desk.rows])
    assert len(tries) == 2 and seen[2] == [] and seen[3] == ["coins:x"] == seen[5] and seen[6] == ["coins:x", "all:x"] == seen[-1]
    assert desk.rows[0]["id"] == "2026-01-05" and desk.rows[0]["decided_ms"] == MONDAY and desk.put == ["/accounts/coins%3Ax", "/accounts/all%3Ax"]
    assert weeks == [MONDAY + int(h * H) for h in (14.9, 16)]  # not at night, again after an hour, then not before next Saturday
    assert (tmp_path / "tradfi" / "weekly" / "2026-01-03.txt").read_text() == "fine"


def test_a_decision_from_world_to_file(tmp_path):
    w = spliced(n=300)[2]
    path = t.decide(tmp_path, int(w.m.day[-1]) + H, w, 0.0, names=["trend12", "hold", "stage"], jobs=1)
    with open(path) as f:
        z = json.load(f)
    assert z["day"] == w.m.day[-1] and not z["failed"] and "all:stage" in z["accounts"]
    assert z["accounts"]["coins:hold@bull"]["weights"] == {} and z["accounts"]["coins:hold"]["weights"]["BTCUSDT"] > 0
    with pytest.raises(ValueError, match="after"):
        t.decide(tmp_path, int(w.m.day[-1]) - H, w, 0.0, names=["trend12"], jobs=1)


@pytest.mark.parametrize("name", ["hmm", "jump_cv"])
def test_a_market_too_young_for_the_first_fit_gets_no_answer(name):
    r = np.random.default_rng(0).normal(0, .01, 200)
    assert np.isnan(turning.methods()[name].fn(np.cumprod(1 + r), r)).all()
