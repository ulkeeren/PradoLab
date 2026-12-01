"""Execution layer (TG-10): signing, requests, rate limits, errors, the mainnet refusal, listenKey, slippage math.

No network: the HTTP layer is mocked; the paper backend talks to an in-process paper server on 127.0.0.1."""
import json
import math
import queue
import threading
from types import SimpleNamespace

import pytest

from tgbot.exec import binance as bn
from tgbot.exec import backends  # not `import Testnet`: pytest would try to collect it
from tgbot.exec.backends import Paper, Recorder, fill_from_event
from tgbot.exec.slippage import adverse_bps, analyse, summarize, walk_vwap
from tgbot.paper.server import Service, make_server, now_ms

# Binance's HMAC example (USDⓈ-M futures "General Info", SIGNED endpoint examples for POST /fapi/v1/order)
KEY = "dbefbc809e3e83c283a984c3a1459732ea7db1360ca80c5c2c8867408d28cc83"
SECRET = "2b5eb11e18796d12d88f13dc27dbbd02c2cc51ff7059765ed9821957d82bb4d9"
QUERY = ("symbol=BTCUSDT&side=BUY&type=LIMIT&quantity=1&price=9000&timeInForce=GTC&recvWindow=5000"
         "&timestamp=1591702613943")
SIG = "3c661234138461fcc7a7d8746c6558c9842d4e10870d2ecbedf7777cad694af9"
T0 = 1591702613.943  # the example's timestamp, in seconds


class Clock:
    def __init__(self, t=T0):
        self.t, self.slept = t, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


class FakeHttp:
    """Mocked transport: hands out the queued replies (the last one repeats) and records every call."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, method, url, headers):
        self.calls.append((method, url, dict(headers)))
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, BaseException):
            raise r
        status, hdrs, body = r
        return status, hdrs, json.dumps(body).encode()


def ok(body=None, **headers):
    return 200, {k.replace("_", "-"): str(v) for k, v in headers.items()}, {} if body is None else body


def err(status, code, msg="x", **headers):
    return status, {k.replace("_", "-"): str(v) for k, v in headers.items()}, {"code": code, "msg": msg}


def rest(*replies, base=bn.TESTNET_REST, key=KEY, secret=SECRET, t=T0, **kw):
    clock, http = Clock(t), FakeHttp(*replies)
    return bn.Rest(base, key, secret, http=http, clock=clock, sleep=clock.sleep, **kw), http, clock


def path(call):
    return call[1].split("?")[0].rsplit("/", 1)[1]


# --- signing and request building ----------------------------------------------------------------------------------
def test_signature_matches_the_binance_docs_example():
    assert bn.sign(SECRET, QUERY) == SIG


def test_a_signed_order_reproduces_the_docs_request_byte_for_byte():
    r, http, _ = rest(ok({"orderId": 1}))
    r.request("POST", "/fapi/v1/order", {"symbol": "BTCUSDT", "side": "BUY", "type": "LIMIT", "quantity": 1.0,
                                         "price": 9000, "timeInForce": "GTC"}, signed=True)
    method, url, headers = http.calls[0]
    assert method == "POST" and url == f"{bn.TESTNET_REST}/fapi/v1/order?{QUERY}&signature={SIG}"
    assert headers == {"X-MBX-APIKEY": KEY}


def test_timestamps_follow_the_server_clock_and_recv_window_is_sent():
    r, http, _ = rest(ok({"serverTime": 1591702613943 + 1500}), ok({}), recv_window=2000)
    r.sync_time()
    assert r.offset_ms == 1500
    r.request("GET", "/fapi/v2/account", signed=True)
    assert "recvWindow=2000&timestamp=1591702615443&signature=" in http.calls[1][1]


def test_a_timestamp_error_resyncs_the_clock_once_and_retries():
    r, http, _ = rest(err(400, -1021), ok({"serverTime": 1591702613943 + 3000}), ok({"orderId": 7}))
    assert r.request("POST", "/fapi/v1/order", {"symbol": "BTCUSDT"}, signed=True) == {"orderId": 7}
    assert [path(c) for c in http.calls] == ["order", "time", "order"]
    assert "timestamp=1591702616943" in http.calls[2][1]
    r, http, _ = rest(err(400, -1021), ok({"serverTime": 1591702613943}), err(400, -1021))
    with pytest.raises(bn.ClockSkew):
        r.request("POST", "/fapi/v1/order", {"symbol": "BTCUSDT"}, signed=True)
    assert len(http.calls) == 3


def test_public_requests_carry_no_key_timestamp_or_signature():
    r, http, _ = rest(ok({"bids": []}))
    r.request("GET", "/fapi/v1/depth", {"symbol": "BTCUSDT", "limit": 20})
    assert http.calls[0][1:] == (f"{bn.TESTNET_REST}/fapi/v1/depth?symbol=BTCUSDT&limit=20", {})


def test_paper_requests_get_a_timestamp_but_never_a_key_or_signature():
    r, http, _ = rest(ok({}), base="http://127.0.0.1:8060", key=None, secret=None)
    r.request("POST", "/fapi/v1/order", {"symbol": "BTCUSDT"}, signed=True)
    _, url, headers = http.calls[0]
    assert "recvWindow=5000&timestamp=" in url and "signature" not in url and headers == {}


# --- rate limits ----------------------------------------------------------------------------------------------------
def test_429_waits_for_retry_after_and_retries():
    r, http, clock = rest(err(429, -1003, retry_after=3), ok({"orderId": 1}))
    assert r.request("POST", "/fapi/v1/order", {}, signed=True) == {"orderId": 1}
    assert clock.slept == [3] and len(http.calls) == 2


def test_429_without_retry_after_backs_off_exponentially_then_gives_up():
    r, http, clock = rest(err(429, -1003))
    with pytest.raises(bn.RateLimited):
        r.request("GET", "/fapi/v1/depth")
    assert clock.slept == [1, 2, 4] and len(http.calls) == 4


def test_418_raises_and_blocks_every_request_until_the_ban_ends():
    r, http, clock = rest(err(418, -1003, retry_after=120), ok({}))
    with pytest.raises(bn.IpBanned) as e:
        r.request("GET", "/fapi/v1/depth")
    assert e.value.retry_after == 120
    clock.t += 60
    with pytest.raises(bn.IpBanned):
        r.request("GET", "/fapi/v1/depth")
    assert len(http.calls) == 1  # nothing is sent while banned
    clock.t += 61
    r.request("GET", "/fapi/v1/depth")
    assert len(http.calls) == 2


def test_used_weight_near_the_limit_waits_for_the_next_minute():
    r, http, clock = rest(ok({}, x_mbx_used_weight_1m=2200), t=60 * 20_000_000 + 30.5)
    r.request("GET", "/fapi/v1/depth")
    assert clock.slept == []
    r.request("GET", "/fapi/v1/depth")
    assert clock.slept == [pytest.approx(29.5)]
    clock.t += 60  # a later minute: a count read in an earlier one no longer applies
    r.request("GET", "/fapi/v1/depth")
    assert len(clock.slept) == 1


def test_limits_come_from_exchange_info():
    r, _, clock = rest(ok({"rateLimits": [
        {"rateLimitType": "REQUEST_WEIGHT", "interval": "MINUTE", "intervalNum": 1, "limit": 6000},
        {"rateLimitType": "ORDERS", "interval": "MINUTE", "intervalNum": 1, "limit": 1200},
        {"rateLimitType": "ORDERS", "interval": "SECOND", "intervalNum": 10, "limit": 300}]},
        x_mbx_used_weight_1m=2300))
    assert r.load_limits() == (6000, 300)
    r.request("GET", "/fapi/v1/depth")  # 2300 is far from 6000: no wait
    assert clock.slept == []


def test_order_count_near_the_10s_limit_delays_only_new_orders():
    r, http, clock = rest(ok({}, x_mbx_order_count_10s=290), t=60 * 20_000_000 + 34.0)
    r.request("POST", "/fapi/v1/order", {}, signed=True)
    r.request("GET", "/fapi/v2/account", signed=True)
    assert clock.slept == []
    r.request("POST", "/fapi/v1/order", {}, signed=True)
    assert clock.slept == [pytest.approx(6.0)]


# --- errors ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("status, code, msg, cls", [
    (400, -2019, "Margin is insufficient.", bn.InsufficientMargin),
    (400, -2018, "Balance is insufficient.", bn.InsufficientMargin),
    (400, -2011, "Unknown order sent.", bn.UnknownOrder),
    (400, -2013, "Order does not exist.", bn.UnknownOrder),
    (400, -2021, "Order would immediately trigger.", bn.OrderRejected),
    (400, -2022, "ReduceOnly Order is rejected.", bn.OrderRejected),
    (400, -2020, "Unable to fill.", bn.OrderRejected),
    (400, -4164, "Order's notional must be no smaller than 5.0", bn.OrderRejected),
    (400, -1111, "Precision is over the maximum defined for this asset.", bn.BadRequest),
    (400, -1121, "Invalid symbol.", bn.BadRequest),
    (400, -1022, "Signature for this request is not valid.", bn.AuthError),
    (400, -2014, "API-key format invalid.", bn.AuthError),
    (401, -2015, "Invalid API-key, IP, or permissions for action.", bn.AuthError),
    (400, -1125, "This listenKey does not exist.", bn.ListenKeyExpired),
    (400, -1021, "Timestamp for this request is outside of the recvWindow.", bn.ClockSkew),
    (429, -1003, "Too many requests.", bn.RateLimited),
    (400, -1015, "Too many new orders.", bn.RateLimited),
    (503, -1008, "Request throttled by system-level protection.", bn.RateLimited),
    (418, -1003, "Way too many requests; IP banned until 1.", bn.IpBanned),
    (503, 0, "Unknown error, please check your request or try again later.", bn.ExecutionUnknown),
    (408, -1007, "Timeout waiting for response from backend server.", bn.ExecutionUnknown),
    (500, -1000, "An unknown error occured while processing the request.", bn.ExecutionUnknown),
    (503, 0, "Service Unavailable.", bn.ServerError),
    (500, -1001, "Internal error; unable to process your request. Please try again.", bn.ServerError),
])
def test_binance_error_codes_map_to_typed_errors(status, code, msg, cls):
    e = bn.error_for(status, code, msg)
    assert type(e) is cls and isinstance(e, bn.BinanceError)
    assert (e.status, e.code, e.msg) == (status, code, msg) and str(code) in str(e)


def test_a_rejected_request_raises_its_typed_error():
    r, http, _ = rest(err(400, -2019, "Margin is insufficient."))
    with pytest.raises(bn.InsufficientMargin, match="-2019"):
        r.request("POST", "/fapi/v1/order", {}, signed=True)
    assert len(http.calls) == 1


def test_a_lost_connection_is_execution_unknown_and_never_retried():
    r, http, _ = rest(TimeoutError("timed out"))
    with pytest.raises(bn.ExecutionUnknown):
        r.request("POST", "/fapi/v1/order", {}, signed=True)
    assert len(http.calls) == 1


def test_service_unavailable_is_retried_but_an_unknown_outcome_is_not():
    r, http, clock = rest(err(503, 0, "Service Unavailable."), ok({"orderId": 2}))
    assert r.request("POST", "/fapi/v1/order", {}, signed=True) == {"orderId": 2}
    assert clock.slept == [1]
    r, http, _ = rest(err(503, 0, "Unknown error, please check your request or try again later."), ok({}))
    with pytest.raises(bn.ExecutionUnknown):
        r.request("POST", "/fapi/v1/order", {}, signed=True)
    assert len(http.calls) == 1


# --- keys and hosts -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("base, key, secret", [
    ("https://fapi.binance.com", KEY, SECRET),
    ("https://fapi.binance.com", None, None),  # this client never talks to mainnet at all
    ("https://demo-fapi.binance.com.example.org", KEY, SECRET),
    ("http://127.0.0.1:8060", KEY, SECRET),  # keys only ever go to a testnet host
])
def test_mainnet_and_unknown_hosts_are_refused(base, key, secret):
    with pytest.raises(bn.HostRefused):
        bn.Rest(base, key, secret, http=FakeHttp(ok()))


def test_every_request_rechecks_the_host():
    r, http, _ = rest(ok())
    r.base = "https://fapi.binance.com"
    with pytest.raises(bn.HostRefused):
        r.request("POST", "/fapi/v1/order", {}, signed=True)
    assert http.calls == []


def test_keys_never_show_in_repr_or_errors():
    r, _, _ = rest(err(401, -2015, "Invalid API-key, IP, or permissions for action."))
    with pytest.raises(bn.AuthError) as e:
        r.request("GET", "/fapi/v2/account", signed=True)
    for text in (repr(r), str(e.value)):
        assert KEY not in text and SECRET not in text


def test_without_keys_testnet_is_disabled_and_public_data_still_works(monkeypatch):
    monkeypatch.delenv(bn.KEY_ENV, raising=False)
    monkeypatch.delenv(bn.SECRET_ENV, raising=False)
    with pytest.raises(bn.Disabled, match=bn.KEY_ENV):
        backends.Testnet.from_env()
    r, http, _ = rest(ok({"serverTime": 1}), key=None, secret=None)
    assert r.request("GET", "/fapi/v1/time") == {"serverTime": 1}
    with pytest.raises(bn.Disabled):
        r.request("GET", "/fapi/v2/account", signed=True)
    assert len(http.calls) == 1


def test_testnet_keys_come_from_the_environment(monkeypatch):
    monkeypatch.setenv(bn.KEY_ENV, "k")
    monkeypatch.setenv(bn.SECRET_ENV, "s")
    t = backends.Testnet.from_env()
    assert t.rest.base == bn.TESTNET_REST and "k" not in repr(t.rest).replace("keys", "")


# --- listenKey ------------------------------------------------------------------------------------------------------
class FakeRest:
    def __init__(self):
        self.calls, self.fail = [], {}

    def request(self, method, path, params=None, *, signed=False, api_key=False):
        assert path == "/fapi/v1/listenKey" and api_key and not signed
        self.calls.append(method)
        if method in self.fail:
            raise self.fail.pop(method)
        return {"listenKey": f"key{len(self.calls)}"} if method == "POST" else {}


def test_listen_key_keepalive_schedule():
    clock, r = Clock(0), FakeRest()
    lk = bn.ListenKey(r, every_s=1800, retry_s=60, clock=clock)
    assert lk.open() == "key1" and r.calls == ["POST"]
    clock.t = 1799
    assert lk.tick() is None and r.calls == ["POST"]
    clock.t = 1800
    assert lk.tick() is None and r.calls == ["POST", "PUT"] and lk.due == 3600
    clock.t = 3600
    r.fail["PUT"] = bn.ListenKeyExpired(400, -1125, "This listenKey does not exist.")
    assert lk.tick() == "key4" and r.calls[-2:] == ["PUT", "POST"] and lk.due == 5400  # new key: reconnect
    clock.t = 5400
    r.fail["PUT"] = bn.ServerError(503, 0, "Service Unavailable.")
    assert lk.tick() is None and lk.due == 5460  # retried a minute later, well inside the key's 60 min
    lk.close()
    assert r.calls[-1] == "DELETE"


def test_order_trade_updates_become_fills():
    ev = {"e": "ORDER_TRADE_UPDATE", "E": 1701, "T": 1700,
          "o": {"s": "BTCUSDT", "c": "x", "S": "BUY", "o": "MARKET", "x": "TRADE", "X": "PARTIALLY_FILLED", "i": 8,
                "q": "0.005", "l": "0.002", "z": "0.002", "L": "60000.1", "N": "USDT", "n": "0.06", "T": 1700, "t": 55,
                "m": False, "R": False, "rp": "0"}}
    assert fill_from_event(ev) == {"symbol": "BTCUSDT", "id": 55, "orderId": 8, "side": "BUY", "price": 60000.1,
                                   "qty": 0.002, "commission": 0.06, "commissionAsset": "USDT", "realizedPnl": 0.0,
                                   "maker": False, "time": 1700}
    assert fill_from_event({**ev, "o": {**ev["o"], "x": "NEW"}}) is None
    assert fill_from_event({"e": "ACCOUNT_UPDATE"}) is None


# --- slippage comparison --------------------------------------------------------------------------------------------
BOOK = {"bids": [[99.9, 1.0], [99.5, 2.0], [99.0, 5.0]], "asks": [[100.1, 1.0], [100.5, 2.0], [101.0, 5.0]]}


def order_row(side, qty, sent=1000, **kw):
    return {"kind": "order", "backend": "paper", "symbol": "X", "side": side, "qty": qty, "orderId": 1, "sent": sent,
            "ack": sent + 4, "offset": 0, "book": {**BOOK, "recv": sent - 50}, **kw}


def test_walking_the_snapshot_gives_the_vwap_or_none_when_too_thin():
    assert walk_vwap(BOOK, "BUY", 0.5) == pytest.approx(100.1)
    assert walk_vwap(BOOK, "BUY", 3) == pytest.approx((100.1 + 2 * 100.5) / 3)
    assert walk_vwap(BOOK, "SELL", 2) == pytest.approx((99.9 + 99.5) / 2)
    assert walk_vwap(BOOK, "BUY", 9) is None  # the visible book holds 8


def test_adverse_bps_is_positive_against_you_on_both_sides():
    assert adverse_bps("BUY", 100.3, 100) == pytest.approx(30)
    assert adverse_bps("SELL", 99.7, 100) == pytest.approx(30)
    assert adverse_bps("SELL", 100.1, 100) == pytest.approx(-10)


def test_analyse_compares_the_engine_model_the_book_walk_and_the_fills():
    fills = [{"price": 100.1, "qty": 1.0, "time": 1010}, {"price": 100.5, "qty": 1.0, "time": 1012}]
    a = analyse(order_row("BUY", 2.0), fills, slippage_bps=1.0)
    assert a["notional"] == pytest.approx(200) and a["depth_pct"] == pytest.approx(200)
    assert a["engine_bps"] == 1.0 and a["walk_bps"] == pytest.approx(30) and a["real_bps"] == pytest.approx(30)
    assert a["touch_bps"] == pytest.approx((100.3 / 100.1 - 1) * 1e4)
    assert (a["ack_ms"], a["fill_ms"], a["book_age_ms"], a["filled"]) == (4, 10, 50, 2.0)
    rejected = analyse(order_row("BUY", 9.0, error="-2020 Book too thin"), [], slippage_bps=1.0)
    assert rejected["filled"] == 0 and math.isnan(rejected["real_bps"]) and rejected["walk_bps"] is None


def test_cost_grows_faster_than_size_while_the_engine_model_stays_linear():
    rows = []
    for qty in (0.5, 2.0, 6.0):
        vwap = walk_vwap(BOOK, "BUY", qty)
        rows.append(analyse(order_row("BUY", qty), [{"price": vwap, "qty": qty, "time": 1010}], slippage_bps=1.0))
    by_depth = summarize(rows, "depth_pct", [100, 300])
    assert [b["bucket"] for b in by_depth] == ["<100%", "100-300%", ">=300%"]
    assert [b["n"] for b in by_depth] == [1, 1, 1]
    real = [b["real_bps"] for b in by_depth]
    assert real[0] < real[1] < real[2] and all(b["engine_bps"] == 1.0 for b in by_depth)
    cost = [r["real_bps"] * r["notional"] for r in rows]  # bps x notional ~ USDT paid
    assert cost[2] / cost[0] > 3 * 6.0 / 0.5  # 12x the size costs far more than 12x
    by_notional = summarize(rows + [analyse(order_row("BUY", 12.0, error="-2020"), [], slippage_bps=1.0)],
                            "notional", [100, 1000])
    assert [(b["bucket"], b["n"], b["rejected"]) for b in by_notional] == [
        ("<100", 1, 0), ("100-1k", 2, 0), (">=1k", 0, 1)]


# --- backends -------------------------------------------------------------------------------------------------------
class FakeExec:
    name, offset_ms = "fake", 0

    def __init__(self):
        self.fills, self.next = queue.Queue(), 1

    def place(self, symbol, side, quantity, **kw):
        oid, self.next = self.next, self.next + 1
        self.fills.put({"symbol": symbol, "id": oid, "orderId": oid, "side": side, "price": 100.1, "qty": quantity,
                        "time": 5})
        return {"orderId": oid, "status": "NEW"}


def test_the_recorder_keeps_the_book_seen_at_send_with_each_order_and_its_fills(tmp_path):
    b = {"bids": [[99.9, 1.0]], "asks": [[100.1, 1.0]], "recv": 0}
    out = tmp_path / "fake.jsonl"
    rec = Recorder(FakeExec(), SimpleNamespace(get=lambda s: b), out)
    rec.start()
    try:
        ack = rec.place("X", "BUY", 2.0)
        b["asks"][0][0] = 200.0  # the book moves after the send: the record keeps what was seen
        assert [f["qty"] for f in rec.wait_filled(ack["orderId"], 2.0, timeout=5)] == [2.0]
    finally:
        rec.close()
    rows = {r["kind"]: r for r in map(json.loads, out.read_text().splitlines())}  # the fill may land first
    order, fill = rows["order"], rows["fill"]
    assert order["kind"] == "order" and order["book"]["asks"] == [[100.1, 1.0]] and order["ack"] >= order["sent"]
    assert (order["backend"], order["symbol"], order["side"], order["qty"]) == ("fake", "X", "BUY", 2.0)
    assert fill["kind"] == "fill" and fill["orderId"] == ack["orderId"] and fill["price"] == 100.1


def test_paper_backend_places_queries_cancels_and_streams_fills(tmp_path):
    svc = Service(tmp_path, balance=10_000)
    svc.handle({"e": "depthUpdate", "s": "XUSDT", "b": [["99", "5"]], "a": [["100", "5"]]})
    svc.handle({"e": "markPriceUpdate", "s": "XUSDT", "p": "99.5", "r": "0.0001", "T": now_ms() + 3_600_000})
    server = make_server(svc, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ex = Paper(port=server.server_address[1], poll_s=0.05)
    ex.start()
    try:
        filled = ex.place("XUSDT", "BUY", 1)
        resting = ex.place("XUSDT", "SELL", 0.5, type="LIMIT", price=110)
        assert ex.order("XUSDT", filled["orderId"])["status"] == "FILLED"
        assert ex.order("XUSDT", resting["orderId"])["status"] == "NEW"
        assert [o["orderId"] for o in ex.open_orders("XUSDT")] == [resting["orderId"]]
        assert ex.cancel("XUSDT", resting["orderId"])["status"] == "CANCELED"
        assert ex.positions()[0]["positionAmt"] == 1 and ex.account()["totalWalletBalance"] < 10_000
        fill = ex.fills.get(timeout=5)
        assert (fill["orderId"], fill["qty"], fill["price"]) == (filled["orderId"], 1, 100)
        with pytest.raises(bn.UnknownOrder):
            ex.cancel("XUSDT", 999)
        with pytest.raises(bn.UnknownOrder):
            ex.order("XUSDT", 999)
        with pytest.raises(bn.OrderRejected):  # 6 > the 5 visible: rejected whole (-2020)
            ex.place("XUSDT", "BUY", 6)
    finally:
        ex.close()
        server.shutdown()
        server.server_close()
