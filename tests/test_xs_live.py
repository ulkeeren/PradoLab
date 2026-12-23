import json
import os
import time
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from pradolab.record import backfill
from pradolab.xs import live
from pradolab.xs.live import live_panel

DAY = 86_400_000
MONTHS = ["2026-08", "2026-09", "2026-10", "2026-11"]
ALTS = ["ETHUSDT", "SOLUSDT", "ADAUSDT", "UNIUSDT", "AAVEUSDT", "DOGEUSDT"]


def ms(s: str) -> int:
    return int(np.datetime64(s, "ms").astype(np.int64))


NOW = ms("2026-12-14T00:30")


class FakeBinance:
    """exchangeInfo and markPriceKlines. A candle that opens on day d closes at d (days since 1970) + 0.5 per symbol;
    it ignores endTime, so the candle in progress (price 999) is always served, and `end` is a delisting time."""

    def __init__(self, now=NOW, halted=(), broken=(), end=None):
        self.now, self.halted, self.broken, self.end, self.asked = now, halted, broken, end or {}, []

    def __call__(self, url):
        u = urlsplit(url)
        if u.path.endswith("exchangeInfo"):
            return {"symbols": [{"symbol": s, "status": "SETTLING" if s in self.halted else "TRADING"}
                                for s in ["BTCUSDT", *ALTS]]}
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        s, out = q["symbol"], []
        assert u.path == "/fapi/v1/markPriceKlines" and q["interval"] == "1d"
        self.asked.append(s)
        if s in self.broken:
            raise OSError("connection reset")
        for o in range(int(q["startTime"]), self.now, DAY):
            c = price(o + DAY) if o + DAY <= self.now else 999.0
            if o >= self.end.get(s, self.now):  # delisted: Binance repeats the settlement price
                out.append([o, "7.0", "7.0", "7.0", "7.0", "0", o + DAY - 1])
            else:
                out.append([o, "1.0", str(c + 1), "0.5", str(c), "0", o + DAY - 1])
        return out


def price(midnight: int) -> float:
    return midnight // DAY + 0.5


def inventory(months=MONTHS, symbols=("BTCUSDT", *ALTS), **sizes):
    return {s: {m: sizes.get(s, 100 - i) for m in months} for i, s in enumerate(symbols)}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "PAUSE_S", 0)
    monkeypatch.setattr(live, "inventory", lambda *a, **k: pytest.fail("the inventory covers this month"))
    store(tmp_path, inventory())
    return tmp_path


def store(root, inv):
    os.makedirs(root / "meta", exist_ok=True)
    path = root / "meta" / "backfill-inventory.json"
    path.write_text(json.dumps(inv), encoding="utf-8")
    os.utime(path, (time.time() - 9 * 86_400,) * 2)


def universe(p, t=-1):
    return {s for s, u in zip(p.symbols, p.universe[t]) if u}


def test_rows_are_midnights_and_the_candle_in_progress_is_never_used(root):
    p = live_panel(root, NOW, days=5, get=FakeBinance())
    assert p.day.tolist() == [ms(f"2026-12-{d}") for d in (10, 11, 12, 13, 14)]
    assert p.symbols == sorted(["BTCUSDT", *ALTS]) and p.sector[p.symbols.index("UNIUSDT")] == "DeFi"
    assert (p.close == [[price(d)] for d in p.day]).all()  # row t: the candle that ended at day[t]
    assert np.array_equal(p.fill, p.close) and p.fill is not p.close and not p.funding.any() and not p.hole.any()
    assert p.universe.all()
    at_midnight = live_panel(root, ms("2026-12-14"), days=5, get=FakeBinance(now=ms("2026-12-14")))
    assert np.array_equal(at_midnight.close, p.close) and np.array_equal(at_midnight.day, p.day)


def test_universe_skips_unmapped_excluded_and_unranked_coins_but_btc_is_always_a_column(root):
    inv = inventory(symbols=ALTS + ["NOSUCHCOINUSDT", "XAUUSDT", "ETHUSDC"], NOSUCHCOINUSDT=999, XAUUSDT=999)
    inv["BTCUSDT"] = {"2026-11": 999}  # listed for one month only: not in the universe, still the market
    store(root, inv)
    fake = FakeBinance()
    p = live_panel(root, NOW, days=3, get=fake)
    assert p.symbols == sorted(["BTCUSDT", *ALTS]) and universe(p) == set(ALTS)
    assert fake.asked[0] == "BTCUSDT" and sorted(fake.asked) == p.symbols  # one request a column, nothing else


def test_top_counts_unmapped_coins_like_the_stored_panel(root, monkeypatch):
    monkeypatch.setattr(live, "TOP", 2)
    store(root, inventory(symbols=["NOSUCHCOINUSDT", "ETHUSDT", "SOLUSDT"]))
    assert universe(live_panel(root, NOW, days=2, get=FakeBinance())) == {"ETHUSDT"}


def test_a_coin_that_stops_trading_leaves_the_universe(root):
    # delisted on the 12th: its last real candle ends on the 12th, then the price is frozen
    p = live_panel(root, NOW, days=5, get=FakeBinance(halted=["SOLUSDT"], end={"SOLUSDT": ms("2026-12-12")}))
    j = p.symbols.index("SOLUSDT")
    assert p.universe[:, j].tolist() == [True, True, True, False, False]
    assert p.close[-1, j] == 7.0  # the settlement price is kept, a position can be closed at it
    # halted today: the last candle still looks normal, only exchangeInfo knows
    p = live_panel(root, NOW, days=5, get=FakeBinance(halted=["SOLUSDT"]))
    assert p.universe[:, j].tolist() == [True] * 4 + [False] and np.isfinite(p.close[-1, j])


JAN = ms("2027-01-02T00:05")


def listing(monkeypatch, result):
    """Replace backfill's bucket listing; returns the list of calls."""
    calls = []

    def fake(prefix, gate):
        calls.append(prefix)
        gate.check()
        if isinstance(result, Exception):
            raise result
        return [(f"data/futures/um/monthly/aggTrades/{s}/{s}-aggTrades-{m}.zip", b)
                for s, v in result.items() for m, b in v.items()]
    monkeypatch.setattr(live, "inventory", backfill.inventory)
    monkeypatch.setattr(backfill, "list_keys", fake)
    return calls


def test_month_turnover_uses_the_refreshed_inventory(root, monkeypatch):
    monkeypatch.setattr(live, "TOP", 2)
    new = inventory(MONTHS + ["2026-12"])
    new["DOGEUSDT"]["2026-12"] = 10_000  # December's archive puts DOGE into January's universe, not into December's
    calls = listing(monkeypatch, new)
    p = live_panel(root, JAN, days=4, get=FakeBinance(now=JAN))
    assert [universe(p, t) for t in range(4)] == [{"BTCUSDT", "ETHUSDT"}] * 2 + [{"BTCUSDT", "DOGEUSDT"}] * 2
    live_panel(root, JAN, days=4, get=FakeBinance(now=JAN))
    assert len(calls) == 1  # the cache covers January now


@pytest.mark.parametrize("result", [
    OSError("no network"), backfill.Stopped("recorder busy"), inventory(),  # failed, given up, nothing published yet
    {**inventory(), "DOGEUSDT": dict.fromkeys(MONTHS + ["2026-12"], 94)}])  # December listed for one coin so far
def test_month_turnover_keeps_the_old_universe_until_the_month_is_published(root, monkeypatch, caplog, result):
    monkeypatch.setattr(live, "TOP", 3)
    calls = listing(monkeypatch, result)
    want = universe(live_panel(root, NOW, days=2, get=FakeBinance()))
    assert want == {"BTCUSDT", "ETHUSDT", "SOLUSDT"} and not calls
    p = live_panel(root, JAN, days=4, get=FakeBinance(now=JAN))
    assert [universe(p, t) for t in range(4)] == [want] * 4 and "still on the universe of 2026-12" in caplog.text
    live_panel(root, JAN, days=4, get=FakeBinance(now=JAN))
    assert len(calls) == 1  # one attempt a day, a failed one included
    live._tried[str(root)] -= 1  # the next day; a successful listing is a day old by then
    os.utime(root / "meta" / "backfill-inventory.json", (time.time() - 86_400,) * 2)
    live_panel(root, JAN, days=4, get=FakeBinance(now=JAN))
    assert len(calls) == 2


def test_refresh_gives_up_when_the_recorder_stays_busy(root, monkeypatch, caplog):
    calls = listing(monkeypatch, inventory(MONTHS + ["2026-12"]))
    monkeypatch.setattr(live, "MAX_WAIT_S", -1)
    monkeypatch.setattr(live, "Gate", lambda *a, **k: backfill.Gate(
        *a, **k, signal=lambda root: {"file": "x", "p99_ms": 9000, "gaps": 0, "reconnects": 0}))
    assert universe(live_panel(root, JAN, days=2, get=FakeBinance(now=JAN)))
    assert calls and "could not refresh" in caplog.text


def test_a_failed_symbol_is_left_out_and_logged(root, caplog):
    p = live_panel(root, NOW, days=3, get=FakeBinance(broken=["ADAUSDT"]))
    j = p.symbols.index("ADAUSDT")
    assert np.isnan(p.close[-1, j]) and not p.universe[-1, j] and "ADAUSDT left out" in caplog.text
    assert universe(p) == {"BTCUSDT", *ALTS} - {"ADAUSDT"}

    class LateCandle(FakeBinance):  # TRADING, but the last day's candle is not there yet
        def __call__(self, url):
            page = super().__call__(url)
            return page[:-2] if "symbol=ADAUSDT" in url else page
    p = live_panel(root, NOW, days=3, get=LateCandle())
    assert np.isnan(p.close[-1, j]) and np.isfinite(p.close[-2, j]) and universe(p) == {"BTCUSDT", *ALTS} - {"ADAUSDT"}


def test_too_many_failures_or_no_btc_raise(root):
    with pytest.raises(RuntimeError, match="live panel"):
        live_panel(root, NOW, days=3, get=FakeBinance(broken=["ADAUSDT", "SOLUSDT"]))  # 2 of 7
    fake = FakeBinance(broken=["BTCUSDT"])
    with pytest.raises(RuntimeError, match="BTCUSDT"):
        live_panel(root, NOW, days=3, get=fake)
    assert fake.asked == ["BTCUSDT"]


def test_failures_inside_the_current_universe_count_on_their_own(root):
    # 5 old coins are columns for November only; 2 failures are under 20% of the columns but 40% of today's universe
    inv = {s: dict.fromkeys(["2026-08", "2026-09", "2026-10"], 1) for s in ALTS}
    inv |= {s: dict.fromkeys(MONTHS, 100) for s in ("BTCUSDT", "LTCUSDT", "XRPUSDT", "BCHUSDT", "DOTUSDT")}
    inv |= {s: dict.fromkeys(["2026-08", "2026-09", "2026-10"], 1) for s in ("NEARUSDT", "TRXUSDT", "APTUSDT")}
    inv |= {f"X{i}USDC": {"2026-11": 1} for i in range(9)}  # so November counts as published
    store(root, inv)
    get = FakeBinance(broken=["LTCUSDT", "XRPUSDT"])
    with pytest.raises(RuntimeError, match="2 of 14"):
        live_panel(root, NOW, days=20, get=get)
