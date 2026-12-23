"""Other exchanges' rules in the engine, the paper account and the live feeds, against the exchanges' own examples."""
import json

import numpy as np
import pytest

from pradolab import venues
from pradolab.backtest.engine import Market, liquidation_price
from pradolab.backtest.market import load_markets
from pradolab.paper import feeds
from pradolab.paper.core import Reject
from pradolab.paper.server import Service, now_ms
from pradolab.record import futures

H = venues.HOUR_MS
T0 = 1_760_000_400_000 // H * H


def answers(pages):
    """A stand-in for request_json: the first page whose key is in the url (or the POST body)."""
    asked = []

    def get(url, body=None):
        text = url + (body or b"").decode()
        asked.append(text)
        return next(page for key, page in pages.items() if key in text)
    get.asked = asked
    return get


BYBIT = {"cursor=next": {"retCode": 0, "result": {"nextPageCursor": "", "list": [
    {"symbol": "BTCUSDT", "riskLimitValue": "2600000", "maintenanceMargin": "0.0056", "mmDeduction": "180",
     "maxLeverage": "90"}]}},
         "risk-limit": {"retCode": 0, "result": {"nextPageCursor": "next", "list": [
             {"symbol": "BTCUSDT", "riskLimitValue": "300000", "maintenanceMargin": "0.005", "mmDeduction": "",
              "maxLeverage": "100"},
             {"symbol": "BTCPERP", "riskLimitValue": "1", "maintenanceMargin": "0.1", "mmDeduction": "", "maxLeverage": "1"}]}}}
OKX = {"instruments": {"code": "0", "data": [
    {"instId": "BTC-USDT-SWAP", "ctVal": "0.01", "ctMult": "1", "ctType": "linear", "state": "live"},
    {"instId": "PEPE-USDT-SWAP", "ctVal": "10000000", "ctMult": "1", "ctType": "linear", "state": "live"},
    {"instId": "BTC-USD-SWAP", "ctVal": "100", "ctMult": "1", "ctType": "inverse", "state": "live"}]},
       "position-tiers": {"code": "0", "data": [
           {"instFamily": "BTC-USDT", "maxSz": "5000", "mmr": "0.005", "maxLever": "75"},
           {"instFamily": "BTC-USDT", "maxSz": "1000", "mmr": "0.004", "maxLever": "100"},
           {"instFamily": "PEPE-USDT", "maxSz": "100", "mmr": "0.01", "maxLever": "50"}]}}
HYPERLIQUID = {"meta": {"universe": [
    {"name": "BTC", "maxLeverage": 40, "marginTableId": 56}, {"name": "kPEPE", "maxLeverage": 10, "marginTableId": 10},
    {"name": "OLD", "maxLeverage": 3, "marginTableId": 3, "isDelisted": True}],
    "marginTables": [[56, {"marginTiers": [{"lowerBound": "0.0", "maxLeverage": 40},
                                           {"lowerBound": "150000000.0", "maxLeverage": 20}]}]]}}


def store(root, venue, pages):
    tiers = venues.SOURCES[venue][0](answers(pages))
    futures.store_brackets(root, venue, [{"symbol": s, "brackets": b} for s, b in tiers.items()])
    return tiers


def test_symbols_match_across_exchanges():
    assert venues.coin("BTC-USDT-SWAP") == ("BTC", 1) and venues.coin("1INCHUSDT") == ("1INCH", 1)
    assert venues.coin("1000PEPEUSDT") == venues.coin("kPEPE") == ("PEPE", 1000)
    assert venues.coin("SHIB1000USDT") == ("SHIB", 1000) and venues.coin("1MBABYDOGEUSDT") == ("BABYDOGE", 1e6)
    n = venues.names(["BTC-USDT-SWAP", "PEPE-USDT-SWAP"])
    assert n["BTCUSDT"] == ("BTC-USDT-SWAP", 1) and n["1000PEPEUSDT"] == ("PEPE-USDT-SWAP", 1000)
    assert venues.names(["kPEPE"])["1000PEPEUSDT"] == ("kPEPE", 1)


def test_bybit_tiers_follow_the_cursor_and_include_the_closing_fee(monkeypatch, tmp_path):
    monkeypatch.setattr(venues.time, "sleep", lambda s: None)
    tiers = store(tmp_path, "bybit_futures", BYBIT)
    assert list(tiers) == ["BTCUSDT"] and [b["cap"] for b in tiers["BTCUSDT"]] == [300_000, 2_600_000]
    first, second = tiers["BTCUSDT"]
    assert first["mmr"] == pytest.approx(0.00555)  # 0.5% + the 0.055% taker fee
    # the margin does not jump at the tier's edge: the deduction makes up for the higher rate
    assert 300_000 * first["mmr"] - first["cum"] == pytest.approx(300_000 * second["mmr"] - second["cum"])


def test_okx_liquidates_where_its_own_example_says(monkeypatch, tmp_path):
    monkeypatch.setattr(venues.time, "sleep", lambda s: None)
    store(tmp_path, "okx_futures", OKX)
    m = Market(brackets=venues.brackets(tmp_path, "okx_futures")["BTCUSDT"])
    b = m.bracket(0.5 * 60_996, 60_996)
    assert b["qty"] == 10 and b["max_leverage"] == 100  # 1000 contracts of 0.01 BTC
    # 50 contracts long from 60,996 with 5,000 USDT of margin
    assert liquidation_price(0.5, 5_000 - 0.5 * 60_996, b["mmr"], b["cum"]) == pytest.approx(51_226.5, abs=0.5)
    assert m.max_notional(100, 60_000) == 600_000 and m.max_notional(100, 30_000) == 300_000  # sized in coins
    pepe = venues.brackets(tmp_path, "okx_futures")["1000PEPEUSDT"][0]
    assert pepe["qty"] == 100 * 10_000_000 / 1000


def test_hyperliquid_margin_is_continuous_and_a_liquidation_leaves_the_rest(tmp_path):
    tiers = store(tmp_path, "hyperliquid_futures", HYPERLIQUID)
    assert set(tiers) == {"BTC", "kPEPE"} and tiers["kPEPE"][0]["mmr"] == 0.05
    low, high = tiers["BTC"]
    assert (low["mmr"], high["mmr"], high["cum"]) == (0.0125, 0.025, pytest.approx(150e6 * 0.0125))
    m = Market(brackets=tiers["BTC"], liq_to_book=True)
    assert m.liquidation_loss(100_000, 0.0125, 0, 0.0007) == pytest.approx(70)
    assert Market(brackets=tiers["BTC"]).liquidation_loss(100_000, 0.0125, 0, 0.0007) == pytest.approx(1_250)


def test_a_backtest_takes_the_other_venues_rules_and_only_complete_funding(tmp_path):
    futures.store_brackets(tmp_path, "bybit_futures", [
        {"symbol": s, "brackets": [{"cap": 1e6, "mmr": 0.0055, "cum": 0.0, "max_leverage": 100}]} for s in ("BTCUSDT", "ETHUSDT", "ONUSDT")])
    end = T0 + 48 * H
    futures.store_funding(tmp_path, "bybit_futures", [("BTCUSDT", t, 1e-4, np.nan) for t in range(T0, end + 1, 8 * H)]
                          + [("ETHUSDT", t, 1e-4, np.nan) for t in range(T0 + 24 * H, end + 1, 8 * H)])
    got = load_markets(tmp_path, "binance_futures", ["BTCUSDT", "ETHUSDT", "XYZUSDT", "ONUSDT"], T0, end,
                       venue="bybit_futures")
    assert set(got) == {"BTCUSDT", "ETHUSDT"}  # not listed there, or another coin: left out
    assert got["BTCUSDT"].funding_known and len(got["BTCUSDT"].funding_ts) == 7
    assert not got["ETHUSDT"].funding_known  # listed a day into the range
    assert got["BTCUSDT"].brackets[0]["mmr"] == 0.0055 and not got["BTCUSDT"].liq_to_book
    with pytest.raises(ValueError, match="no margin tiers of okx_futures"):
        load_markets(tmp_path, "binance_futures", ["BTCUSDT"], T0, end, venue="okx_futures")


def test_update_continues_where_the_stored_funding_ends(monkeypatch, tmp_path):
    monkeypatch.setattr(venues.time, "sleep", lambda s: None)
    calls = []

    def funding(s, start, end, get):
        calls.append((s, start, end))
        return [(s, t, 1e-4) for t in range(-(-start // H) * H, end, H)]
    monkeypatch.setitem(venues.SOURCES, "hyperliquid_futures", (venues._hyperliquid_tiers, funding))
    kw = dict(get=answers(HYPERLIQUID), log=lambda m: None)
    first = venues.update(tmp_path, "hyperliquid_futures", ["BTCUSDT", "NOPEUSDT"], T0, T0 + 10 * H, **kw)
    assert first["missing"] == ["NOPEUSDT"] and calls == [("BTC", T0 - 8 * H, T0 + 10 * H)]
    venues.update(tmp_path, "hyperliquid_futures", ["BTCUSDT"], T0, T0 + 12 * H, **kw)
    assert calls[-1] == ("BTC", T0 + 9 * H + 1, T0 + 12 * H)
    assert len(futures.load_funding(tmp_path, "hyperliquid_futures", ["BTC"])["BTC"]["ts"]) == 20


# --- live feeds: messages as the exchanges sent them on 2026-12-23 ---------------------------------------------------

def bybit_feed(tmp_path):
    futures.store_brackets(tmp_path, "bybit_futures", [{"symbol": "BTCUSDT", "brackets": [
        {"cap": 3e5, "mmr": 0.00555, "cum": 0.0, "max_leverage": 100}]}])
    f = feeds.Bybit(tmp_path)
    f.streams(["BTCUSDT"])
    return f


def test_bybit_messages(tmp_path):
    f = bybit_feed(tmp_path)
    assert f.parse({"success": True, "op": "subscribe"}) == []
    snap = {"topic": "orderbook.50.BTCUSDT", "type": "snapshot",
            "data": {"s": "BTCUSDT", "b": [["47357.60", "0.210"], ["47357.50", "0.109"]], "a": [["47357.70", "1"]]}}
    f.parse(snap)
    delta = {"topic": "orderbook.50.BTCUSDT", "type": "delta",
             "data": {"s": "BTCUSDT", "b": [["47357.60", "0"]], "a": [["47359.00", "0.369"]]}}
    assert f.parse(delta) == [{"e": "depthUpdate", "s": "BTCUSDT", "b": [[47357.5, 0.109]],
                               "a": [[47357.7, 1.0], [47359.0, 0.369]]}]
    tick = {"topic": "tickers.BTCUSDT", "data": {"symbol": "BTCUSDT", "markPrice": "47357.60", "fundingRate": "0.0001",
                                                 "nextFundingTime": "1798041600000"}}
    f.parse(tick)
    assert f.parse({"topic": "tickers.BTCUSDT", "data": {"symbol": "BTCUSDT", "markPrice": "47358"}}) == [
        {"e": "markPriceUpdate", "s": "BTCUSDT", "p": 47358.0, "r": 0.0001, "T": 1798041600000}]
    assert f.parse({"topic": "publicTrade.BTCUSDT", "data": [{"T": 5, "s": "BTCUSDT", "S": "Sell", "v": "0.004", "p": "47357.60"}]}) \
        == [{"e": "aggTrade", "s": "BTCUSDT", "p": 47357.6, "q": 0.004, "T": 5}]
    with pytest.raises(ConnectionError, match="crossed"):
        f.parse({**delta, "data": {"s": "BTCUSDT", "b": [["47400", "1"]], "a": []}})


def test_okx_sizes_are_contracts_and_units_follow_our_symbol(monkeypatch, tmp_path):
    monkeypatch.setattr(venues.time, "sleep", lambda s: None)
    store(tmp_path, "okx_futures", OKX)
    f = feeds.Okx(tmp_path, answers(OKX))
    (_, [sub]), = f.streams(["BTCUSDT", "PEPEUSDT", "1000PEPEUSDT"])
    assert len(sub["args"]) == 8  # one contract for the two spellings of PEPE
    arg = lambda c, s="BTC-USDT-SWAP": {"arg": {"channel": c, "instId": s}}  # noqa: E731
    book = {**arg("books"), "action": "snapshot", "data": [{"asks": [["47356.2", "300", "0", "24"]], "bids": [["47356.1", "700", "0", "59"]]}]}
    assert f.parse(book)[0]["b"] == [[47356.1, 7.0]]
    trades = f.parse({**arg("trades", "PEPE-USDT-SWAP"), "data": [{"px": "0.00001", "sz": "2", "ts": "7"}]})
    assert {t["s"]: (pytest.approx(t["p"]), t["q"]) for t in trades} == {
        "PEPEUSDT": (0.00001, 20_000_000), "1000PEPEUSDT": (0.01, 20_000)}
    assert f.parse({**arg("mark-price"), "data": [{"markPx": "47356.9"}]}) == []  # no funding rate yet
    assert f.parse({**arg("funding-rate"), "data": [{"fundingRate": "0.0001", "fundingTime": "1798041600000"}]}) == [
        {"e": "markPriceUpdate", "s": "BTCUSDT", "p": 47356.9, "r": 0.0001, "T": 1798041600000}]


def test_hyperliquid_messages(tmp_path):
    store(tmp_path, "hyperliquid_futures", HYPERLIQUID)
    f = feeds.Hyperliquid(tmp_path)
    f.streams(["BTCUSDT"])
    book, = f.parse({"channel": "l2Book", "data": {"coin": "BTC", "time": 1, "levels": [
        [{"px": "47366.0", "sz": "14.2", "n": 54}], [{"px": "47367.0", "sz": "3.4", "n": 12}]]}})
    assert (book["s"], book["b"], book["a"]) == ("BTCUSDT", [[47366.0, 14.2]], [[47367.0, 3.4]])
    old, new = f.since - 1, f.since + 1
    trades = f.parse({"channel": "trades", "data": [{"coin": "BTC", "side": "B", "px": "47351.0", "sz": "0.1", "time": t} for t in (old, new)]})
    assert [t["T"] for t in trades] == [int(new)]
    mark, = f.parse({"channel": "activeAssetCtx", "data": {"coin": "BTC", "ctx": {"funding": "0.0000125", "markPx": "47367.0"}}})
    assert mark["p"] == 47367 and mark["T"] % H == 0 and 0 < mark["T"] - now_ms() <= H


def test_a_paper_account_per_exchange(tmp_path):
    bybit_feed(tmp_path)
    svc = Service(tmp_path, balance=1_000, venue="bybit_futures")
    assert svc.dir.endswith("bybit_futures") and (svc.paper.taker, svc.paper.maker) == (0.00055, 0.0002)
    with pytest.raises(Reject, match="does not list"):
        svc.order({"symbol": "NOPEUSDT", "side": "BUY", "type": "MARKET", "quantity": "1"})
    svc.handle({"e": "depthUpdate", "s": "BTCUSDT", "b": [[99, 5]], "a": [[100, 5]]})
    svc.handle({"e": "markPriceUpdate", "s": "BTCUSDT", "p": 99.5, "r": 0.0001, "T": now_ms() + H})
    got = svc.order({"symbol": "BTCUSDT", "side": "BUY", "type": "MARKET", "quantity": "1"})
    assert got["fills"][0]["commission"] == pytest.approx(0.055)
    assert json.load(open(f"{svc.dir}/state.json"))["positions"]["BTCUSDT"]["positionAmt"] == 1
    assert Service(tmp_path).paper.positions() == []  # Binance's account is another one


@pytest.mark.parametrize("to_book", [False, True])
def test_paper_liquidation_keeps_the_rest_only_where_the_book_closes_it(tmp_path, to_book):
    venue, pages = ("hyperliquid_futures", HYPERLIQUID) if to_book else ("bybit_futures", None)
    bybit_feed(tmp_path) if pages is None else store(tmp_path, venue, pages)
    svc = Service(tmp_path, balance=100, venue=venue)
    svc.handle({"e": "depthUpdate", "s": "BTCUSDT", "b": [[99.9, 50]], "a": [[100, 50]]})
    svc.handle({"e": "markPriceUpdate", "s": "BTCUSDT", "p": 100, "r": 0, "T": now_ms() + H})
    svc.order({"symbol": "BTCUSDT", "side": "BUY", "type": "MARKET", "quantity": "10"})
    svc.handle({"e": "markPriceUpdate", "s": "BTCUSDT", "p": 80, "r": 0, "T": now_ms() + H})
    assert svc.paper.positions() == []
    assert (svc.paper.s["balance"] > 1) is to_book
