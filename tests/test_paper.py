import threading

import pytest

from tgbot.paper.__main__ import call
from tgbot.paper.core import Paper, Reject, new_state, parse_order
from tgbot.paper.server import Service, make_server, now_ms

S = "XUSDT"


def book(bids=((99, 1), (98, 1), (97, 2)), asks=((100, 1), (101, 1), (102, 2))):
    return {"bids": [list(map(float, b)) for b in bids], "asks": [list(map(float, a)) for a in asks]}


def place(p, side, qty, price=None, reduce=False, b=None, sym=S):
    params = {"symbol": sym, "side": side, "type": "LIMIT" if price else "MARKET", "quantity": str(qty)}
    if price:
        params["price"] = str(price)
    if reduce:
        params["reduceOnly"] = "true"
    return p.place(parse_order(params), b if b is not None else book(), 0)


def at(price, size=100):
    """A book with one deep level on each side at `price`."""
    return book(bids=[(price, size)], asks=[(price, size)])


def test_market_order_walks_the_book_at_vwap_with_taker_fee_and_slippage():
    p = Paper(new_state(10_000))
    b = book()
    order, fills = place(p, "BUY", 3, b=b)
    f = fills[0]
    assert order["status"] == "FILLED" and order["avgPrice"] == pytest.approx(101)
    assert f["price"] == pytest.approx(101) and f["qty"] == 3 and not f["maker"]
    assert f["commission"] == pytest.approx(303 * 5e-4)
    assert f["touchPrice"] == 100 and f["slippage"] == pytest.approx(3.0)  # (101 - 100) * 3
    assert b["asks"] == [[102.0, 1.0]]  # taken liquidity is gone until the next snapshot
    assert p.s["balance"] == pytest.approx(10_000 - 0.1515)
    assert p.pos(S)["positionAmt"] == 3 and p.pos(S)["entryPrice"] == pytest.approx(101)

    _, fills = place(p, "SELL", 2)  # sells walk the bids: (99 + 98) / 2
    assert fills[0]["price"] == pytest.approx(98.5) and fills[0]["slippage"] == pytest.approx(1.0)


def test_market_order_larger_than_the_visible_book_is_rejected_whole():
    p = Paper(new_state(10_000))
    with pytest.raises(Reject) as e:
        place(p, "BUY", 5)
    assert e.value.code == -2020
    assert p.pos(S)["positionAmt"] == 0 and p.s["nextOrderId"] == 1 and p.s["balance"] == 10_000


def test_resting_limit_fills_as_maker_only_when_traded_through():
    p = Paper(new_state(10_000))
    order, fills = place(p, "BUY", 2, price=99.5)
    assert order["status"] == "NEW" and not fills and p.open_orders(S) == [order]
    assert p.on_trade(S, 99.5, 5, 1) == []  # a touch is not enough
    assert p.on_trade(S, 99.6, 5, 2) == []
    f = p.on_trade(S, 99.4, 0.5, 3)  # through, but only 0.5 traded
    assert len(f) == 1 and f[0]["qty"] == 0.5 and f[0]["price"] == 99.5 and f[0]["maker"]
    assert f[0]["commission"] == pytest.approx(0.5 * 99.5 * 2e-4)
    assert order["status"] == "PARTIALLY_FILLED"
    f = p.on_trade(S, 99.0, 10, 4)
    assert f[0]["qty"] == 1.5 and order["status"] == "FILLED" and order["executedQty"] == 2
    assert p.open_orders() == [] and p.pos(S)["positionAmt"] == 2

    order, _ = place(p, "SELL", 1, price=101)
    assert p.on_trade(S, 101, 1, 5) == []
    assert p.on_trade(S, 101.1, 1, 6)[0]["price"] == 101 and order["status"] == "FILLED"


def test_marketable_limit_takes_as_taker_up_to_its_price_and_rests_the_rest():
    p = Paper(new_state(10_000))
    order, fills = place(p, "BUY", 3, price=101)
    assert fills[0]["qty"] == 2 and fills[0]["price"] == pytest.approx(100.5) and not fills[0]["maker"]
    assert fills[0]["commission"] == pytest.approx(201 * 5e-4)  # taker; the resting part pays maker later
    assert order["status"] == "PARTIALLY_FILLED" and p.open_orders(S) == [order]
    f = p.on_trade(S, 100.9, 5, 1)
    assert f[0]["qty"] == 1 and f[0]["commission"] == pytest.approx(101 * 2e-4)


def test_realised_and_unrealised_pnl_long_short_and_flip():
    p = Paper(new_state(10_000))
    place(p, "BUY", 2, b=at(100))
    p.on_mark(S, 110, 0, 1, 0)
    assert p.positions()[0]["unRealizedProfit"] == pytest.approx(20)
    _, f = place(p, "SELL", 1, b=at(110))
    assert f[0]["realizedPnl"] == pytest.approx(10) and p.pos(S)["entryPrice"] == 100
    assert p.s["balance"] == pytest.approx(10_000 + 10 - (200 + 110) * 5e-4)
    _, f = place(p, "SELL", 3, b=at(120))  # flip: closes 1 long (+20), opens 2 short at 120
    assert f[0]["realizedPnl"] == pytest.approx(20)
    assert p.pos(S)["positionAmt"] == -2 and p.pos(S)["entryPrice"] == 120
    p.on_mark(S, 100, 0, 1, 0)
    assert p.positions()[0]["unRealizedProfit"] == pytest.approx(40)
    _, f = place(p, "BUY", 2, b=at(105))
    assert f[0]["realizedPnl"] == pytest.approx(30) and p.positions() == []
    assert p.s["realizedPnl"] == pytest.approx(60)


def test_reduce_only():
    p = Paper(new_state(10_000))
    with pytest.raises(Reject):
        place(p, "SELL", 1, reduce=True)  # nothing to reduce
    place(p, "BUY", 1, b=at(100))
    with pytest.raises(Reject):
        place(p, "BUY", 1, reduce=True, b=at(100))  # would increase
    order, f = place(p, "SELL", 3, reduce=True, b=at(100))  # cut to the position
    assert f[0]["qty"] == 1 and order["origQty"] == 1 and p.positions() == []

    place(p, "BUY", 1, b=at(100))
    resting, _ = place(p, "SELL", 1, price=105, reduce=True, b=at(100))
    place(p, "SELL", 1, b=at(100))  # flat before the limit is reached
    assert p.on_trade(S, 106, 5, 1) == [] and resting["status"] == "EXPIRED" and p.open_orders() == []


def test_funding_is_paid_by_longs_on_a_positive_rate():
    p = Paper(new_state(10_000))
    place(p, "BUY", 1, b=at(100))
    place(p, "SELL", 2, b=at(100), sym="YUSDT")
    cash = p.s["balance"]
    for sym in (S, "YUSDT"):
        assert p.on_mark(sym, 100, 0.001, 1_000, 0) == ([], [])  # first update: nothing settles
    ev, _ = p.on_mark(S, 100, -0.0005, 2_000, 1_001)  # funding time moved on: 0.001 settled
    assert ev[0]["funding"] == pytest.approx(0.1) and ev[0]["time"] == 1_000
    ev, _ = p.on_mark("YUSDT", 100, 0.0, 2_000, 1_001)
    assert ev[0]["funding"] == pytest.approx(-0.2)  # the short receives
    assert p.s["balance"] == pytest.approx(cash - 0.1 + 0.2) and p.s["funding"] == pytest.approx(-0.1)
    ev, _ = p.on_mark(S, 100, 0.0, 3_000, 2_001)
    assert ev[0]["funding"] == pytest.approx(-0.05)  # negative rate: the long receives


def test_isolated_liquidation_loses_the_isolated_margin_only():
    p = Paper(new_state(10_000))
    p.set_margin_type(S, "ISOLATED")
    p.set_leverage(S, 10)
    place(p, "BUY", 1, b=at(100))
    assert p.pos(S)["isolatedWallet"] == pytest.approx(10)
    cash = p.s["balance"]
    liq = (100 - 10) / (1 - 0.025)  # equity 10 + (P - 100) = 2.5% of P (no bracket data: engine DEFAULT_MMR)
    p.on_mark(S, 100, 0, 1, 0)
    assert p.positions()[0]["liquidationPrice"] == pytest.approx(liq)
    assert p.on_mark(S, liq + 0.01, 0, 1, 1)[1] == []
    _, fills = p.on_mark(S, 92.0, 0, 1, 2)
    assert fills[0]["liquidation"] and fills[0]["price"] == pytest.approx(liq) and fills[0]["commission"] == 0
    assert fills[0]["liquidationFee"] == pytest.approx(0.025 * liq)
    assert p.positions() == [] and p.s["balance"] == pytest.approx(cash) and p.s["liquidations"] == 1


def test_cross_liquidation_uses_the_whole_wallet_and_bracket_tiers():
    tiers = {S: [{"cap": 500, "mmr": 0.01, "cum": 0, "max_leverage": 50},
                 {"cap": 5000, "mmr": 0.02, "cum": 5, "max_leverage": 20}]}
    p = Paper(new_state(100), brackets=tiers)
    with pytest.raises(Reject) as e:
        place(p, "BUY", 30, b=at(100))  # 3000 notional at 20x needs 150
    assert e.value.code == -2019
    p.set_leverage(S, 50)
    with pytest.raises(Reject) as e:
        place(p, "BUY", 10, b=at(100))  # 1000 > the 500 cap of the 50x tier
    assert e.value.code == -2027
    p.set_leverage(S, 20)
    place(p, "BUY", 10, b=at(100))
    wallet = 100 - 1000 * 5e-4
    liq = (1000 - wallet - 5) / (10 * (1 - 0.02))  # second tier: 2%, maintenance amount 5
    p.on_mark(S, 99, 0, 1, 0)
    assert p.positions()[0]["liquidationPrice"] == pytest.approx(liq)
    _, fills = p.on_mark(S, 90, 0, 1, 1)
    assert fills[0]["price"] == pytest.approx(liq) and p.s["balance"] == pytest.approx(0, abs=1e-9)


def service_with_market(root, **kw):
    svc = Service(root, **kw)
    svc.handle({"e": "depthUpdate", "s": S, "b": [["99", "5"]], "a": [["100", "5"]]})
    svc.handle({"e": "markPriceUpdate", "s": S, "p": "99.5", "r": "0.0001", "T": now_ms() + 3_600_000})
    return svc


def test_state_survives_a_restart(tmp_path):
    svc = service_with_market(tmp_path, balance=1_000)
    filled = svc.order({"symbol": S, "side": "BUY", "type": "MARKET", "quantity": "1"})
    resting = svc.order({"symbol": S, "side": "SELL", "type": "LIMIT", "quantity": "0.5", "price": "110"})
    assert filled["status"] == "FILLED" and filled["fills"][0]["commission"] == pytest.approx(0.05)
    assert svc.symbols() == [S]
    before = (svc.paper.positions(), svc.paper.account(), svc.paper.open_orders())

    again = Service(tmp_path, balance=5)  # the balance flag only seeds a new account
    assert (again.paper.positions(), again.paper.account(), again.paper.open_orders()) == before
    assert again.fills({}) == filled["fills"] and again.symbols() == [S]
    assert again.cancel({"symbol": S, "orderId": str(resting["orderId"])})["status"] == "CANCELED"
    assert Service(tmp_path).paper.open_orders() == []


def test_http_api_speaks_binance_paths_and_errors(tmp_path):
    svc = service_with_market(tmp_path)
    server = make_server(svc, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        status, out = call(port, "POST", "/fapi/v1/order", symbol="xusdt", side="BUY", type="MARKET", quantity="2")
        assert status == 200 and out["status"] == "FILLED" and out["executedQty"] == 2
        status, out = call(port, "POST", "/fapi/v1/order", symbol=S, side="BUY", type="MARKET", quantity="-1")
        assert status == 400 and out["code"] == -1100
        status, out = call(port, "DELETE", "/fapi/v1/order", symbol=S, orderId="99")
        assert status == 400 and out["code"] == -2011
        assert call(port, "GET", "/fapi/v2/positionRisk")[1][0]["positionAmt"] == 2
        assert call(port, "GET", "/fapi/v1/userTrades", symbol=S)[1][0]["qty"] == 2
        assert call(port, "GET", "/nope")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def trailing(p, side, qty, rate, activation=None, reduce=False, sym=S):
    params = {"symbol": sym, "side": side, "type": "TRAILING_STOP_MARKET", "quantity": str(qty),
              "callbackRate": str(rate)}
    if activation:
        params["activationPrice"] = str(activation)
    if reduce:
        params["reduceOnly"] = "true"
    return p.place(parse_order(params), book(), 0)


def trades(p, prices, sym=S):
    """Feeds a synthetic trade path, each trade with a deep book at its own price; returns the fills."""
    return [f for i, px in enumerate(prices) for f in p.on_trade(sym, px, 0.01, i, at(px))]


def test_trailing_buy_follows_a_falling_price_and_fills_on_the_rebound():
    p = Paper(new_state(10_000))
    o, fills = trailing(p, "BUY", 2, 1.0)  # no activation price: active at once
    assert o["activated"] and not fills and p.available() == 10_000  # reserves no margin while it waits
    assert trades(p, [100, 99, 98, 97.5, 97]) == []
    assert o["extreme"] == 97 and o["status"] == "NEW"
    assert trades(p, [97.9]) == []  # below 97 * 1.01
    f = p.on_trade(S, 98.0, 0.01, 9, book(asks=[(98, 1), (98.5, 1)]))  # triggers: walks the book like MARKET
    assert f[0]["price"] == pytest.approx(98.25) and f[0]["slippage"] == pytest.approx(0.5) and not f[0]["maker"]
    assert f[0]["commission"] == pytest.approx(196.5 * 5e-4)
    assert o["status"] == "FILLED" and p.open_orders() == [] and p.pos(S)["positionAmt"] == 2
    assert p.closed[-1] is o


def test_trailing_buy_waits_for_its_activation_price():
    p = Paper(new_state(10_000))
    o, _ = trailing(p, "BUY", 1, 1.0, activation=95)
    assert trades(p, [100, 99, 96, 95.5, 101, 120]) == []  # never at or below 95: no trail, whatever the rebound
    assert not o["activated"] and o["extreme"] is None and p.open_orders() == [o]
    assert trades(p, [95]) == [] and o["activated"] and o["extreme"] == 95  # at the price activates
    assert p.cancel(S, o["orderId"], 9)["status"] == "CANCELED" and p.open_orders() == []


def test_trailing_buy_gaps_through_activation_then_jumps_through_the_trigger():
    p = Paper(new_state(10_000))
    o, _ = trailing(p, "BUY", 1, 1.0, activation=95)
    assert trades(p, [100, 94]) == []  # one gap through 95 activates; the low starts at 94, no trigger on it
    assert o["activated"] and o["extreme"] == 94
    f = p.on_trade(S, 96, 0.01, 2, at(95))  # one jump past 94 * 1.01; the book still shows the older ask
    assert f[0]["price"] == 96 and o["status"] == "FILLED"  # never better than the trade that triggered it


def test_trailing_sell_mirrors_it_as_a_reduce_only_exit():
    p = Paper(new_state(10_000))
    place(p, "BUY", 1, b=at(100))
    o, _ = trailing(p, "SELL", 5, 2.0, activation=105, reduce=True)
    assert o["origQty"] == 1  # cut to the position
    assert trades(p, [101, 104.9]) == [] and not o["activated"]
    assert trades(p, [105, 110, 108]) == []  # active at 105, high 110; 108 is above 110 * 0.98
    assert o["extreme"] == 110
    f = trades(p, [107.5])
    assert f[0]["side"] == "SELL" and f[0]["realizedPnl"] == pytest.approx(7.5) and p.positions() == []


def test_trailing_stop_expires_when_it_cannot_fill():
    p = Paper(new_state(10_000))
    with pytest.raises(Reject):
        trailing(p, "SELL", 1, 1.0, reduce=True)  # nothing to reduce
    place(p, "BUY", 1, b=at(100))
    o, _ = trailing(p, "SELL", 1, 1.0, reduce=True)
    place(p, "SELL", 1, b=at(100))  # flat before it triggers
    assert trades(p, [100, 98]) == []
    assert o["status"] == "EXPIRED" and "reduce" in o["expireReason"] and p.open_orders() == []

    o, _ = trailing(p, "BUY", 5, 1.0)
    trades(p, [100])
    assert p.on_trade(S, 102, 0.01, 1, book()) == []  # the asks hold 4 of 5
    assert o["status"] == "EXPIRED" and "too thin" in o["expireReason"]
    o, _ = trailing(p, "BUY", 1, 1.0)
    assert p.on_trade(S, 100, 0.01, 0) == [] and p.on_trade(S, 102, 0.01, 1) == []  # no fresh book
    assert o["status"] == "EXPIRED" and "book" in o["expireReason"]


def test_trailing_parameters_are_validated():
    base = {"symbol": S, "side": "BUY", "type": "TRAILING_STOP_MARKET", "quantity": "1"}
    assert parse_order({**base, "callbackRate": "0.1"})["callbackRate"] == 0.1
    assert parse_order({**base, "callbackRate": "10"})["activationPrice"] is None
    for extra, code in [({"callbackRate": "0.05"}, -1130), ({"callbackRate": "11"}, -1130), ({}, -1102),
                        ({"callbackRate": "1", "price": "100"}, -1106), ({"callbackRate": "1", "activationPrice": "0"},
                                                                         -1100)]:
        with pytest.raises(Reject) as e:
            parse_order({**base, **extra})
        assert e.value.code == code
    with pytest.raises(Reject) as e:
        parse_order({**base, "type": "LIMIT", "price": "1", "callbackRate": "1"})
    assert e.value.code == -1106


def test_trailing_stop_survives_a_restart_and_keeps_its_trail(tmp_path):
    svc = service_with_market(tmp_path)
    svc.order({"symbol": S, "side": "BUY", "type": "TRAILING_STOP_MARKET", "quantity": "1", "callbackRate": "1",
               "activationPrice": "99"})
    for px in ("100", "98", "97"):
        svc.handle({"e": "aggTrade", "s": S, "p": px, "q": "0.1", "T": 1})
    with svc.lock:
        svc.commit()  # what the 5 s save and Ctrl+C do

    again = service_with_market(tmp_path)
    [kept] = again.paper.open_orders()
    assert kept["activated"] and kept["extreme"] == 97
    again.handle({"e": "aggTrade", "s": S, "p": "98", "q": "0.1", "T": 2})  # 98 >= 97 * 1.01: triggers
    assert again.paper.open_orders() == [] and again.paper.pos(S)["positionAmt"] == 1
    assert [o["status"] for o in again.all_orders({})] == ["FILLED"]  # from orders.jsonl
