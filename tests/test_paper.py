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
