"""today.world against the panel `build` makes from the same prices once they are stored."""
import json
import os
import shutil
import time
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pyarrow as pa
import pytest

from pradolab.record import futures, metrics
from pradolab.xs import live, ohlcv, positioning, today
from pradolab.xs import sectors as sec
from pradolab.xs.learned import sessions
from pradolab.xs.panel import DAY_MS, EXCHANGE, build

MINUTE, HOUR = 60_000, 3_600_000
COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "DOGEUSDT", "UNIUSDT"]
TOP = 4  # ADA leaves on 1 December and UNI enters; DOGE never is a member


def ms(s: str) -> int:
    return int(np.datetime64(s, "ms").astype(np.int64))


FIRST, END, NOW = ms("2026-11-01"), ms("2026-11-27"), ms("2026-12-03T00:05")
LAST = NOW // DAY_MS * DAY_MS
INVENTORY = {s: dict.fromkeys(("2026-08", "2026-09", "2026-10"), 100 - i) | {"2026-11": 100 - i}
             for i, s in enumerate(COINS)}
INVENTORY["DOGEUSDT"] = dict.fromkeys(INVENTORY["DOGEUSDT"], 1)
INVENTORY["UNIUSDT"]["2026-11"] = 1000


def mark(s, ts):
    """Close of the minute candle that opens at ts."""
    k = COINS.index(s)
    return (k + 1) * 10 * (1 + 0.1 * np.sin(np.asarray(ts) / MINUTE / (500 + 90 * k)))


def rate(s, ts):
    return 1e-5 * (COINS.index(s) + 1) * (1 + ts // HOUR % 7)


def ratio(name, s, ts):
    return 1 + 0.1 * len(name) + (ts // (5 * MINUTE) % 97) / 100 + COINS.index(s)


class Binance:
    """The public endpoints, with data up to `now`. `end`: delisting times; after them prices are served all the same."""

    def __init__(self, now=NOW, broken=(), end=None, late=()):
        self.now, self.broken, self.end, self.late, self.asked = now, broken, end or {}, late, []

    def __call__(self, url):
        u = urlsplit(url)
        q, name = {k: v[0] for k, v in parse_qs(u.query).items()}, u.path.rsplit("/", 1)[1]
        s = q.get("symbol")
        self.asked.append((name, s, q.get("interval")))
        if s in self.broken or name in self.broken:
            raise OSError("connection reset")
        if name == "exchangeInfo":
            return {"symbols": [{"symbol": c, "status": "SETTLING" if self.end.get(c, 9e15) <= self.now else "TRADING",
                                 "deliveryDate": self.end.get(c, 4133404800000)} for c in COINS]}
        a, b = int(q["startTime"]), min(int(q["endTime"]), self.now)
        limit = int(q["limit"])
        if name == "fundingRate":
            rows = [(t, c) for t in range(-(-a // (8 * HOUR)) * 8 * HOUR, b + 1, 8 * HOUR) for c in COINS]
            return [{"symbol": c, "fundingTime": t, "fundingRate": str(rate(c, t)), "markPrice": "1"} for t, c in rows
                    if t not in self.late][:limit]
        step = {"1m": MINUTE, "1h": HOUR, "1d": DAY_MS}.get(q.get("interval"), 5 * MINUTE)
        opens = range(-(-a // step) * step, b + 1, step)[:limit]
        if name == "markPriceKlines":
            return [[t, "0", "0", "0", repr(float(mark(s, t + step - MINUTE))), "0"] for t in opens]
        if name == "klines":
            c = float(mark(s, FIRST))
            return [[t, c, c + 1, c - 1, c, "0", 0, "0.0" if t > self.end.get(s, 9e15) else str(1e6 + t // DAY_MS), 7, 0,
                     str(5e5)] for t in opens]
        assert min(opens, default=self.now) > self.now - 30 * DAY_MS
        key = {"takerlongshortRatio": "buySellRatio", "openInterestHist": "sumOpenInterest"}.get(name, "longShortRatio")
        return [{"timestamp": t, key: str(ratio(name, s, t))} for t in opens]


def store_marks(root, s, start, end):
    ts = np.arange(start, end, MINUTE)
    c = mark(s, ts)
    futures.store_mark(root, EXCHANGE, s, list(zip(ts.tolist(), *[c.tolist()] * 4)))


def store_rates(root, start, end):
    futures.store_funding(root, EXCHANGE, futures.fetch_funding(start, end, Binance(), 0))


def store_ratios(root, end):
    """The files of data.binance.vision until `end`: the taker ratio is stamped 5 minutes later there than in REST."""
    ts = np.arange(ms("2026-11-20"), end, 5 * MINUTE)
    for s in positioning.SYMBOLS:
        col = {"ts": ts, "oi": ratio("openInterestHist", s, ts), "top_positions": ratio("topLongShortPositionRatio", s, ts),
               "all_accounts": ratio("globalLongShortAccountRatio", s, ts),
               "taker_ratio": ratio("takerlongshortRatio", s, ts - 5 * MINUTE)}
        none = np.full(len(ts), np.nan)
        futures._merge(metrics.path(root, s), pa.table([col.get(f.name, none) for f in metrics.SCHEMA], schema=metrics.SCHEMA),
                       ["ts"], metrics.SCHEMA)


def make(root, end, ratios, coins):
    """A data root with marks and funding until `end`, and its inventory."""
    os.makedirs(root / "meta")
    os.makedirs(root / "xs")
    path = root / "meta" / "backfill-inventory.json"
    path.write_text(json.dumps(INVENTORY), encoding="utf-8")
    for s in coins:
        store_marks(root, s, FIRST - DAY_MS, end)
    store_rates(root, FIRST, end)
    store_ratios(root, ratios)
    return root


@pytest.fixture(scope="module")
def truth(tmp_path_factory):
    """Everything stored until a day after the decision."""
    root = make(tmp_path_factory.mktemp("truth"), LAST + DAY_MS, LAST, COINS)
    p = build(root, FIRST, LAST + 1, top=TOP)
    return p, {"ohlcv": {f: np.stack([ohlcv.fetch(s, p.day, Binance(), 0)[:, i] for s in p.symbols], axis=1)
                         for i, f in enumerate(ohlcv.FIELDS)},
               "sessions": sessions.load(root, p), "metrics": positioning.load(root, p)}


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """What was stored on 27 November: UNI was never in the universe, so it is no column of the panel."""
    root = make(tmp_path_factory.mktemp("stored") / "data", END + 10 * HOUR, ms("2026-11-30T12:00"), COINS)
    p = build(root, FIRST, END, top=TOP)
    assert p.symbols == sorted(["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT"])
    p.save(str(root / "xs" / f"panel-2020-01-01-2026-11-27-top50-map{sec.load()['version']}.npz"))
    ohlcv.load(root, p, Binance())
    sessions.load(root, p)
    return root


@pytest.fixture
def root(stored, tmp_path, monkeypatch):
    monkeypatch.setattr(live, "TOP", TOP)
    monkeypatch.setattr(live, "inventory", lambda *a, **k: pytest.fail("the inventory covers this month"))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    return shutil.copytree(stored, tmp_path / "data")


def same(a, b, rows=slice(None)):
    np.testing.assert_allclose(a[..., rows, :], b[..., rows, :], rtol=1e-6, atol=1e-12)


def test_the_new_days_equal_the_panel_built_from_stored_marks(root, truth):
    p, ctx = today.world(root, NOW, Binance())
    q, want = truth
    assert np.array_equal(p.day, q.day) and p.day[-1] == LAST
    assert {s for s, u in zip(p.symbols, p.universe[-1]) if u} == {"BTCUSDT", "ETHUSDT", "SOLUSDT", "UNIUSDT"}
    assert p.symbols == q.symbols and not p.hole.any()
    same(p.close, q.close)
    same(p.fill, q.fill, slice(None, -1))
    same(p.funding, q.funding, slice(None, -1))
    assert np.array_equal(p.universe, q.universe) and np.array_equal(p.fresh, q.fresh)
    for f in ohlcv.FIELDS:
        same(ctx["ohlcv"][f], want["ohlcv"][f])
    for c in want["metrics"]:
        same(ctx["metrics"][c], want["metrics"][c])
    # UNI came on 1 December: its sessions are there for the week the features look back, ADA's until it left
    member = np.array([[p.universe[t:t + 7, j].any() for j in range(len(p.symbols))] for t in range(len(p.day))])
    for f in ("ret", "vol"):
        same(np.where(member, ctx["sessions"][f], 0), np.where(member, want["sessions"][f], 0))


def test_what_midnight_does_not_know_is_nan(root):
    p, ctx = today.world(root, NOW, Binance())
    assert np.isnan(p.fill[-1]).all() and np.isnan(p.funding[-1]).all() and np.isfinite(p.close[-1]).all()
    assert np.isnan(ctx["R"][-2:]).all()
    j = p.symbols.index("BTCUSDT")
    assert np.isclose(p.funding[-2, j], sum(rate("BTCUSDT", LAST - h * HOUR) for h in (16, 8, 0)))  # midnight's too


def test_a_second_call_asks_only_what_may_have_changed_and_gives_the_same(root):
    first, _ = today.world(root, NOW, Binance())
    later = Binance(NOW + 14 * HOUR)
    p, _ = today.world(root, NOW + 14 * HOUR, later)
    assert {name for name, *_ in later.asked} == {"exchangeInfo", *today.RATIOS}
    for f in today.FIELDS:
        np.testing.assert_array_equal(getattr(p, f), getattr(first, f))


def test_the_next_day_fetches_one_day(root):
    today.world(root, NOW, Binance())
    b = Binance(NOW + DAY_MS)
    p, _ = today.world(root, NOW + DAY_MS, b)
    assert p.day[-1] == LAST + DAY_MS and np.isfinite(p.fill[-2]).all()
    marks = [x for x in b.asked if x[0] == "markPriceKlines"]
    assert len(marks) == len(set(marks)) == 5  # minutes of the four members, hours of ADA


def test_a_coin_that_fails_is_out_today_and_back_tomorrow(root, monkeypatch):
    monkeypatch.setattr(today, "MAX_FAILED", 0.3)
    p, ctx = today.world(root, NOW, Binance(broken=("SOLUSDT",)))
    j = p.symbols.index("SOLUSDT")
    assert not p.universe[-1, j] and np.isnan(ctx["ohlcv"]["volume"][-1, j]) and np.isnan(p.close[-1, j])
    p, _ = today.world(root, NOW + DAY_MS, Binance(NOW + DAY_MS))
    assert p.universe[-9:, j].all() and np.isfinite(p.close[:, j]).all()


@pytest.mark.parametrize("broken", [("BTCUSDT",), ("ETHUSDT", "SOLUSDT")])
def test_too_little_data_gives_no_world(root, broken):
    with pytest.raises(RuntimeError, match="no usable prices"):
        today.world(root, NOW, Binance(broken=broken))


def test_no_decision_before_the_settlement_of_midnight_is_published(root):
    with pytest.raises(RuntimeError, match="not published"):
        today.world(root, NOW, Binance(late=(LAST,)))
    today.world(root, NOW, Binance())


def test_a_delisted_coin_ends_at_its_delivery(root):
    p, _ = today.world(root, NOW, Binance(end={"SOLUSDT": ms("2026-12-01T09:00")}))
    j = p.symbols.index("SOLUSDT")
    assert p.universe[-3:, j].tolist() == [True, False, False]
    assert np.isclose(p.close[-1, j], mark("SOLUSDT", ms("2026-12-01T08:59")))  # carried, as in `build`


def test_ratios_that_cannot_be_fetched_are_nan(root):
    p, ctx = today.world(root, NOW, Binance(broken=("openInterestHist",)))
    j = p.symbols.index("BTCUSDT")
    for x in ctx["metrics"].values():
        assert np.isnan(x[-1, j]) and np.isfinite(x[np.searchsorted(p.day, ms("2026-11-30")), j])


def test_without_a_stored_panel_it_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="pradolab.xs panel"):
        today.world(tmp_path, NOW, Binance())
