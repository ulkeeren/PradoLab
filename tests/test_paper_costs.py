"""What a paper fill costs (delay, spread, slippage), the exchanges' order rules, missed funding and the UI's page (TG-64)."""
import json
import time

import pytest

from pradolab import venues
from pradolab.exec.backends import filters_from
from pradolab.paper.core import COSTS, Paper, Reject, new_state, parse_order
from pradolab.paper.server import Service, now_ms
from pradolab.record import futures
from pradolab.ui.server import Api

S, H = "XUSDT", venues.HOUR_MS


def order(side, qty, typ="MARKET", **kw):
    return parse_order({"symbol": S, "side": side, "type": typ, "quantity": str(qty), **{k: str(v) for k, v in kw.items()}})


@pytest.mark.parametrize("side,arrival", [("BUY", 99.4), ("BUY", 99.9), ("SELL", 99.9), ("SELL", 99.2)])
def test_the_costs_add_up_to_the_distance_from_the_mid_at_which_the_order_was_sent(side, arrival):
    p, qty = Paper(new_state(10_000)), 3
    book = {"bids": [[99, 1], [98, 5]], "asks": [[100, 1], [102, 5]]}  # mid 99.5
    _, (f,) = p.place({**order(side, qty), "arrivalMid": arrival}, book, 0)
    sign = 1 if side == "BUY" else -1
    assert f["spread"] == pytest.approx(0.5 * qty) and f["delay"] == pytest.approx((99.5 - arrival) * qty * sign)
    assert f["slippage"] == pytest.approx(4 if side == "BUY" else 2)
    assert sum(f[k] for k in COSTS) == pytest.approx((f["price"] - arrival) * qty * sign, abs=1e-6)
    assert {k: p.account()[k] for k in COSTS} == {k: pytest.approx(f[k]) for k in COSTS}
    _, (f,) = p.place(order(side, 1), book, 0)
    assert "delay" not in f and "spread" in f  # sent and filled on one snapshot, as the daily books do


def test_a_maker_fill_only_pays_its_fee_and_an_old_account_still_loads():
    s = new_state(10_000)
    for k in COSTS:
        del s[k]
    p = Paper(s)
    p.place(order("BUY", 1, "LIMIT", price=99), {"bids": [[99, 1]], "asks": [[100, 1]]}, 0)
    f, = p.on_trade(S, 98.5, 5, 1)
    assert f["maker"] and "spread" not in f and all(p.account()[k] == 0 for k in COSTS)


RULES = {S: {"step": 0.01, "min_qty": 0.02, "tick": 0.1, "min_notional": 5.0}}


@pytest.mark.parametrize("req,code", [
    (order("BUY", 0.125), -1111), (order("BUY", 0.01), -4003), (order("BUY", 0.04), -4164),
    (order("BUY", 1, "LIMIT", price=99.95), -4014),
    (order("BUY", 1, "TRAILING_STOP_MARKET", callbackRate=1, activationPrice=99.95), -4014)])
def test_an_order_against_the_exchanges_rules_is_rejected(req, code):
    p = Paper(new_state(10_000), rules=RULES)
    with pytest.raises(Reject) as e:
        p.place(req, {"bids": [[99, 9]], "asks": [[100, 9]]}, 0)
    assert e.value.code == code and p.s["nextOrderId"] == 1


def test_orders_within_the_rules_pass_and_the_last_odd_lot_can_be_closed():
    p, book = Paper(new_state(10_000), rules=RULES), lambda: {"bids": [[99, 9]], "asks": [[100, 9]]}
    p.place(order("BUY", 0.13, "LIMIT", price=99.9), book(), 0)
    p.pos(S)["positionAmt"], p.pos(S)["entryPrice"] = 0.005, 100.0
    p.place(order("SELL", 0.005, reduceOnly="true"), book(), 0)
    assert p.pos(S)["positionAmt"] == 0
    with pytest.raises(Reject, match="does not trade"):
        p.place({**order("BUY", 1), "symbol": "YUSDT"}, book(), 0)


def test_hyperliquid_prices_have_five_digits_unless_they_are_whole():
    p = Paper(new_state(1e6), rules={S: {"step": 1e-5, "min_qty": 1e-5, "tick": 0.1, "min_notional": 10.0, "digits": 5}})
    book = lambda: {"bids": [[47366, 9]], "asks": [[47367, 9]]}  # noqa: E731
    p.place(order("BUY", 0.01, "LIMIT", price=47361), book(), 0)
    with pytest.raises(Reject, match="5 digits"):
        p.place(order("BUY", 0.01, "LIMIT", price=47361.5), book(), 0)


def test_order_rules_in_our_units():
    pages = {"binance.com": {"symbols": [
        {"symbol": "BTCUSDT", "status": "TRADING", "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": "0.10"}, {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
            {"filterType": "MIN_NOTIONAL", "notional": "50"}]},
        {"symbol": "OLDUSDT", "status": "SETTLING", "filters": []}]},
             "instruments-info": {"retCode": 0, "result": {"nextPageCursor": "", "list": [
                 {"symbol": "SHIB1000USDT", "priceFilter": {"tickSize": "0.000001"},
                  "lotSizeFilter": {"qtyStep": "10", "minOrderQty": "10", "minNotionalValue": "5"}}]}},
             "instType=SWAP": {"code": "0", "data": [
                 {"instId": "BTC-USDT-SWAP", "ctVal": "0.01", "ctMult": "1", "ctType": "linear", "state": "live", "lotSz": "0.01",
                  "minSz": "0.01", "tickSz": "0.1"}]},
             "meta": {"universe": [{"name": "kPEPE", "szDecimals": 0}, {"name": "BTC", "szDecimals": 5}]}}
    get = lambda url, body=b"": next(p for k, p in pages.items() if k in url + body.decode())  # noqa: E731
    rule = lambda venue, s: venues.order_rules(venue, get)[s]  # noqa: E731
    assert venues.order_rules("binance_futures", get) == {
        "BTCUSDT": {"step": 0.001, "min_qty": 0.001, "tick": 0.1, "min_notional": 50.0}}
    assert rule("bybit_futures", "1000SHIBUSDT") == {"step": 10, "min_qty": 10, "tick": 1e-6, "min_notional": 5}
    assert rule("bybit_futures", "SHIBUSDT")["step"] == 10_000 and rule("bybit_futures", "SHIBUSDT")["tick"] == 1e-9
    assert rule("okx_futures", "BTCUSDT") == {"step": 0.0001, "min_qty": 0.0001, "tick": 0.1, "min_notional": 0}
    assert rule("hyperliquid_futures", "BTCUSDT") == {"step": 1e-5, "min_qty": 1e-5, "tick": 0.1, "min_notional": 10, "digits": 5}
    assert rule("hyperliquid_futures", "1000PEPEUSDT")["tick"] == 1e-6


def feed(svc, bid, ask):
    svc.handle({"e": "depthUpdate", "s": S, "b": [[bid, 50]], "a": [[ask, 50]]})


def test_an_order_meets_the_book_of_one_round_trip_later(tmp_path):
    svc = Service(tmp_path, rules=RULES)
    svc.handle({"e": "markPriceUpdate", "s": S, "p": 100, "r": 0, "T": now_ms() + H})
    feed(svc, 99, 101)
    svc.pings[0] = None  # connected, the first ping is not back yet
    assert not svc._fresh(S)
    svc.pings[0] = 0.15
    assert svc._fresh(S)

    def move(real=time.sleep):
        def sleep(s):
            feed(svc, 100, 102)  # while the order is on its way
            assert s == 0.15
        return sleep
    from pradolab.paper import server
    server.time.sleep, real = move(), server.time.sleep
    try:
        f, = svc.order({"symbol": S, "side": "BUY", "type": "MARKET", "quantity": "2"})["fills"]
    finally:
        server.time.sleep = real
    assert (f["price"], f["delay"], f["spread"], f["slippage"]) == (102, 2.0, 2.0, 0.0)
    assert svc.routes["GET", "/fapi/v2/account"]({})["latencyMs"] == 150
    assert {k: list(map(float, v)) for k, v in filters_from(svc.exchange_info({})).items()} == {S: [0.01, 0.1]}


def test_funding_missed_while_the_server_was_off_is_charged_at_its_real_rates(tmp_path, monkeypatch):
    monkeypatch.setattr("pradolab.paper.server.PUBLISH_MS", 0)
    svc = Service(tmp_path, balance=1_000)
    due = now_ms() // H * H - 16 * H
    svc.handle({"e": "markPriceUpdate", "s": S, "p": 100, "r": 0.05, "T": due})
    feed(svc, 100, 100.0)
    svc.paper.place(order("BUY", 1), svc.books[S], now_ms())
    svc.commit()

    again = Service(tmp_path)
    again.settle_missed(lambda url: [{"fundingTime": due + i * 8 * H + 5, "fundingRate": r} for i, r in ((1, "0.002"), (0, "0.001"), (2, "-0.0005"))])
    assert again.paper.account()["funding"] == pytest.approx(0.25)  # 100 x (0.1% + 0.2% - 0.05%), not the 5% last seen
    again.handle({"e": "markPriceUpdate", "s": S, "p": 100, "r": 0.01, "T": now_ms() + H})
    assert again.paper.account()["funding"] == pytest.approx(0.25) and again.paper.pos(S)["positionAmt"] == 1
    assert [r["time"] for r in map(json.loads, open(tmp_path / "paper" / "funding.jsonl"))] == [due, due + 8 * H, due + 16 * H]


def test_the_page_lists_every_account_with_its_costs(tmp_path):
    futures.store_brackets(tmp_path, "bybit_futures", [{"symbol": S, "brackets": [{"cap": 1e6, "mmr": 0.01, "cum": 0.0, "max_leverage": 50}]}])
    svc = Service(tmp_path, balance=1_000, venue="bybit_futures")
    svc.handle({"e": "markPriceUpdate", "s": S, "p": 100, "r": 0, "T": now_ms() + H})
    feed(svc, 99, 101)
    svc.order({"symbol": S, "side": "BUY", "type": "MARKET", "quantity": "2"})
    got = Api(str(tmp_path)).paper()
    a, = got["accounts"]
    assert (a["name"], a["kind"], a["fills"], a["volume"]) == ("Bybit", "server", 1, 202)
    assert a["costs"] == {"fee": pytest.approx(202 * 0.00055), "delay": 0, "spread": 2, "slippage": 0, "funding": 0, "liquidation": 0}
    assert a["pnl"] == pytest.approx(a["equity"] - 1_000) and a["before_costs"] == pytest.approx(0)
    assert got["fills"][0]["account"] == "Bybit"
