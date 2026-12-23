"""Execution layer (TG-10): signing, requests, rate limits, errors, the mainnet refusal, listenKey, slippage math.

No network: the HTTP layer is mocked; the paper backend talks to an in-process paper server on 127.0.0.1."""
import asyncio
import http.client
import json
import math
import queue
import threading
import traceback
import urllib.request
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlsplit

import pytest

from pradolab.exec import binance as bn
from pradolab.exec import backends  # not `import Testnet`: pytest would try to collect it
from pradolab.exec.__main__ import run_ladder
from pradolab.exec.backends import Paper, Recorder, fill_from_event
from pradolab.exec.slippage import adverse_bps, analyse, summarize, walk_vwap
from pradolab.paper.server import Service, make_server, now_ms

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
        return status, hdrs, body if isinstance(body, bytes) else json.dumps(body).encode()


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
    # documented as a failure, but on an order there is no telling: unknown, look it up by clientOrderId
    (500, -1001, "Internal error; unable to process your request. Please try again.", bn.ExecutionUnknown),
    (504, 0, "<html><head><title>504 Gateway Time-out</title></head></html>", bn.ExecutionUnknown),
    (502, 0, "Bad Gateway", bn.ExecutionUnknown),
    (500, 0, "something else", bn.ExecutionUnknown),
    (307, 0, "", bn.ExecutionUnknown),  # a redirect nobody followed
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
    ("http://demo-fapi.binance.com", KEY, SECRET),  # testnet only over https
    ("http://demo-fapi.binance.com", None, None),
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


TRADE = {"e": "ORDER_TRADE_UPDATE", "E": 1701, "T": 1700,
         "o": {"s": "BTCUSDT", "c": "x", "S": "BUY", "o": "MARKET", "x": "TRADE", "X": "PARTIALLY_FILLED", "i": 8,
               "q": "0.005", "l": "0.002", "z": "0.002", "L": "60000.1", "N": "USDT", "n": "0.06", "T": 1700, "t": 55,
               "m": False, "R": False, "rp": "0"}}


def test_order_trade_updates_become_fills():
    ev = TRADE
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
        filled = ex.place("XUSDT", "BUY", 1, newClientOrderId="mine-1")
        resting = ex.place("XUSDT", "SELL", 0.5, type="LIMIT", price=110)
        assert ex.order("XUSDT", client_id="mine-1")["orderId"] == filled["orderId"]
        assert len(ex.order("XUSDT", resting["orderId"])["clientOrderId"]) == 32  # generated by place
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


# --- review findings ------------------------------------------------------------------------------------------------
# 1: never resend an order whose outcome is unknown
def test_an_html_504_on_an_order_is_sent_once_and_its_outcome_is_unknown():
    r, http_, clock = rest((504, {"content-type": "text/html"}, b"<html><h1>504 Gateway Time-out</h1></html>"))
    with pytest.raises(bn.ExecutionUnknown):
        r.request("POST", "/fapi/v1/order", {"symbol": "BTCUSDT"}, signed=True)
    assert len(http_.calls) == 1 and clock.slept == []


@pytest.mark.parametrize("reply", [http.client.IncompleteRead(b'{"orderId"'), http.client.BadStatusLine("HTTP/1.1 2"),
                                   (200, {}, b'{"orderId": 1, "sta')])
def test_a_broken_reply_after_the_send_is_execution_unknown(reply):
    r, http_, _ = rest(reply)
    with pytest.raises(bn.ExecutionUnknown):
        r.request("POST", "/fapi/v1/order", {"symbol": "BTCUSDT"}, signed=True)
    assert len(http_.calls) == 1


def test_service_unavailable_gives_up_after_the_retries():
    r, http_, clock = rest(err(503, 0, "Service Unavailable."))
    with pytest.raises(bn.ServerError):
        r.request("GET", "/fapi/v1/depth")
    assert len(http_.calls) == 4 and clock.slept == [1, 2, 4]


# 2: the ladder only closes what it opened
class LadderExec:
    """Fake backend for the ladder: fills every market order at once, tracks the position."""
    name, offset_ms = "fake", 0

    def __init__(self, position=0.0, hedge=False):
        self.pos, self.hedge, self.placed, self.fills, self.next = position, hedge, [], queue.Queue(), 1

    def hedge_mode(self):
        return self.hedge

    def positions(self):
        return [{"symbol": "X", "positionAmt": str(self.pos)}]

    def place(self, symbol, side, quantity, reduce_only=False, **kw):
        q = min(float(quantity), abs(self.pos)) if reduce_only else float(quantity)
        oid, self.next = self.next, self.next + 1
        self.placed.append((side, q, reduce_only))
        self.pos += q if side == "BUY" else -q
        self.fills.put({"symbol": symbol, "id": oid, "orderId": oid, "side": side, "price": 100.0, "qty": q,
                        "time": 5})
        return {"orderId": oid, "status": "NEW"}

    def cancel(self, symbol, order_id):
        pass

    def trades(self, symbol, order_id):
        return []


def ladder_parts(tmp_path, ex):
    books = SimpleNamespace(get=lambda s: dict(BOOK, recv=0), wait=lambda s, timeout=15: dict(BOOK, recv=0))
    return books, Recorder(ex, books, tmp_path / "fake.jsonl").start()


@pytest.mark.parametrize("ex", [LadderExec(position=0.5), LadderExec(position=-0.5), LadderExec(hedge=True)],
                         ids=["long", "short", "hedge"])
def test_the_ladder_refuses_a_position_it_did_not_open_and_hedge_mode(tmp_path, ex):
    before = ex.pos
    books, rec = ladder_parts(tmp_path, ex)
    try:
        with pytest.raises(SystemExit):
            run_ladder(ex, books, rec, "X", [1.0], pause=0, wait=1, out=lambda *_: None)
    finally:
        rec.close()
    assert ex.placed == [] and ex.pos == before


def test_the_ladder_round_trips_each_size_and_ends_flat(tmp_path):
    ex = LadderExec()
    books, rec = ladder_parts(tmp_path, ex)
    try:
        run_ladder(ex, books, rec, "X", [1.0, 2.0], pause=0, wait=2, out=lambda *_: None)
    finally:
        rec.close()
    assert ex.placed == [("BUY", 1.0, False), ("SELL", 1.0, True), ("BUY", 2.0, False), ("SELL", 2.0, True)]
    assert ex.pos == 0


# 3: a key never shows up in an error or traceback
def test_env_keys_are_stripped_and_must_be_plain(monkeypatch):
    monkeypatch.setenv(bn.KEY_ENV, "abc123\r\n")
    monkeypatch.setenv(bn.SECRET_ENV, " s3cr3t\n")
    r = bn.from_env(http=FakeHttp(ok()))
    assert (r._key, r._secret) == ("abc123", "s3cr3t")
    monkeypatch.setenv(bn.KEY_ENV, "abc 123!")
    with pytest.raises(bn.Disabled) as e:
        bn.from_env()
    assert "abc" not in str(e.value)


def test_an_invalid_header_value_never_echoes_the_key():
    with pytest.raises(bn.BadRequest) as e:  # http.client refuses the header before connecting
        bn.http("GET", "http://127.0.0.1:9/", {"X-MBX-APIKEY": "SECRETKEY\r\n"})
    shown = "".join(traceback.format_exception(e.value))  # (its source lines quote this test, so check the messages)
    assert "SECRETKEY" not in str(e.value) and "Invalid header value" not in shown  # the ValueError held the key


# 4: keys never follow a redirect, testnet only over https, an unfollowed 3xx is not a success
class Redirect(BaseHTTPRequestHandler):
    hits = []

    def do_GET(self):
        Redirect.hits.append((self.path, self.headers.get("X-MBX-APIKEY")))
        if self.path == "/start":
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_address[1]}/landed")
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    def log_message(self, *args):
        pass


def test_redirects_are_never_followed():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        status, _, _ = bn.http("GET", f"http://127.0.0.1:{server.server_address[1]}/start", {"X-MBX-APIKEY": "k"})
    finally:
        server.shutdown()
        server.server_close()
    assert status == 302 and [p for p, _ in Redirect.hits] == ["/start"]  # /landed never saw the key
    for opener in (bn._DIRECT, bn._DEFAULT):
        assert not any(type(h) is urllib.request.HTTPRedirectHandler for h in opener.handlers)


def test_an_unfollowed_redirect_is_an_error_not_a_success():
    r, _, _ = rest((307, {"location": "https://elsewhere.example/x"}, b""))
    with pytest.raises(bn.ExecutionUnknown):
        r.request("DELETE", "/fapi/v1/order", {"symbol": "BTCUSDT", "orderId": 1}, signed=True)


# 5: the user stream keeps going
def test_a_failed_listen_key_recreate_is_retried_not_raised():
    clock, r = Clock(0), FakeRest()
    lk = bn.ListenKey(r, every_s=1800, retry_s=60, clock=clock)
    lk.open()
    clock.t = 1800
    r.fail["PUT"] = bn.ListenKeyExpired(400, -1125, "This listenKey does not exist.")
    r.fail["POST"] = bn.ServerError(503, 0, "Service Unavailable.")
    assert lk.tick() is None and lk.key is None and lk.due == 1860
    clock.t = 1860
    assert lk.tick() == "key4" and r.calls == ["POST", "PUT", "POST", "POST"]


class FakeWS:
    def __init__(self, frames):
        self.frames = list(frames)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def recv(self):
        if self.frames:
            return self.frames.pop(0)
        await asyncio.sleep(3600)


class FakeListen:
    def __init__(self):
        self.key, self.due, self.ticks = "k1", 0.0, 0

    def tick(self):
        self.ticks += 1
        if self.ticks == 1:
            raise RuntimeError("anything at all")

    def close(self):
        pass


def test_the_user_stream_survives_errors_a_refused_handshake_and_bad_frames():
    calls = []

    def connect(url, **kw):
        calls.append(url)
        if len(calls) == 1:
            raise OSError("handshake refused")
        return FakeWS(["not json", json.dumps({"e": "ORDER_TRADE_UPDATE", "o": {"x": "TRADE"}}), json.dumps(TRADE)])

    t = backends.Testnet(SimpleNamespace(offset_ms=0), connect=connect, retry_s=0.01)
    t.listen = FakeListen()
    th = threading.Thread(target=lambda: asyncio.run(t._user_stream()), daemon=True)
    th.start()
    try:
        assert t.fills.get(timeout=5)["id"] == 55
        assert th.is_alive() and len(calls) == 2 and t.listen.ticks >= 3 and t.connected.is_set()
    finally:
        t._stop.set()
        th.join(5)


# 6: a client order id resolves an unknown outcome
def test_an_order_keeps_one_client_id_across_retries_and_can_be_looked_up_by_it():
    r, http_, _ = rest(err(429, -1003, retry_after=1), ok({"orderId": 1}))
    backends.Execution(r).place("BTCUSDT", "BUY", 0.002)
    ids = [dict(parse_qsl(urlsplit(c[1]).query))["newClientOrderId"] for c in http_.calls]
    assert len(ids) == 2 and ids[0] == ids[1] and len(ids[0]) == 32
    backends.Execution(r).order("BTCUSDT", client_id="abc")
    assert dict(parse_qsl(urlsplit(http_.calls[-1][1]).query))["origClientOrderId"] == "abc"


def test_unknown_outcomes_are_recorded_and_counted_apart_from_rejections(tmp_path):
    class Unknown(FakeExec):
        def place(self, *args, **kw):
            raise bn.ExecutionUnknown(504, 0, "Gateway Time-out")

    out = tmp_path / "u.jsonl"
    rec = Recorder(Unknown(), SimpleNamespace(get=lambda s: dict(BOOK, recv=0)), out)
    with pytest.raises(bn.ExecutionUnknown):
        rec.place("X", "BUY", 1.0)
    row = json.loads(out.read_text())
    assert row["unknown"] and len(row["clientOrderId"]) == 32
    s = summarize([analyse(row, [], 1.0), analyse(order_row("BUY", 1.0, error="-2020"), [], 1.0)], "notional", [1000])
    assert (s[0]["rejected"], s[0]["unknown"]) == (1, 1)


# 7: fills the stream missed come from userTrades
def test_fills_missed_by_the_stream_are_backfilled_from_user_trades(tmp_path):
    class Silent(FakeExec):
        def place(self, symbol, side, quantity, **kw):  # the stream never delivers this fill
            self.lost = {"symbol": symbol, "id": 9, "orderId": 1, "side": side, "price": 100.1, "qty": quantity,
                         "time": 5}
            return {"orderId": 1, "status": "NEW"}

        def trades(self, symbol, order_id):
            return [self.lost]

    out = tmp_path / "s.jsonl"
    rec = Recorder(Silent(), SimpleNamespace(get=lambda s: dict(BOOK, recv=0)), out).start()
    try:
        ack = rec.place("X", "BUY", 2.0)
        fills = rec.wait_filled(ack["orderId"], 2.0, timeout=0.2)
    finally:
        rec.close()
    assert [f["qty"] for f in fills] == [2.0]
    assert [r.get("backfill") for r in map(json.loads, out.read_text().splitlines()) if r["kind"] == "fill"] == [True]


def test_user_trades_are_read_as_numbers():
    row = {"symbol": "BTCUSDT", "id": 3, "orderId": 8, "side": "BUY", "price": "60000.1", "qty": "0.002",
           "commission": "0.06", "commissionAsset": "USDT", "realizedPnl": "0", "maker": False, "time": 1700}
    r, http_, _ = rest(ok([row, {**row, "id": 4, "orderId": 9}]))
    got = backends.Execution(r).trades("BTCUSDT", 8)
    assert got == [{**row, "price": 60000.1, "qty": 0.002, "commission": 0.06, "realizedPnl": 0.0}]
    assert "orderId=8" in http_.calls[0][1]


INFO = {"rateLimits": [], "symbols": [{"symbol": "BTCUSDT", "filters": [
    {"filterType": "PRICE_FILTER", "tickSize": "0.10"}, {"filterType": "LOT_SIZE", "stepSize": "0.001"}]}]}


def test_testnet_start_waits_until_the_user_stream_is_connected():
    r, _, _ = rest(ok({"serverTime": 1591702613943}), ok(INFO), ok({"listenKey": "lk"}))
    t = backends.Testnet(r, connect=lambda url, **kw: FakeWS([]), retry_s=0.01)
    t.start(timeout=5)
    try:
        assert t.connected.is_set() and t.filters["BTCUSDT"] == (Decimal("0.001"), Decimal("0.10"))
    finally:
        t.close()

    def refuse(url, **kw):
        raise OSError("refused")

    r, _, _ = rest(ok({"serverTime": 1591702613943}), ok(INFO), ok({"listenKey": "lk"}))
    never = backends.Testnet(r, connect=refuse, retry_s=0.01)
    try:
        with pytest.raises(TimeoutError):
            never.start(timeout=0.3)
    finally:
        never.close()


# 8: a clock resync is not one of the retries
def test_a_clock_resync_on_the_last_attempt_still_returns_the_answer():
    r, _, _ = rest(err(400, -1021), ok({"serverTime": 1591702613943}), ok({"orderId": 7}), retries=0)
    assert r.request("POST", "/fapi/v1/order", {}, signed=True) == {"orderId": 7}
    r, _, _ = rest(err(429, -1003), err(429, -1003), err(429, -1003), err(400, -1021),
                   ok({"serverTime": 1591702613943}), ok({"orderId": 8}))
    assert r.request("POST", "/fapi/v1/order", {}, signed=True) == {"orderId": 8}


# 9: one-way mode and the symbol's step and tick
def test_orders_are_rounded_to_the_symbol_filters():
    r, http_, _ = rest(ok({"orderId": 1}))
    ex = backends.Execution(r, filters=backends.filters_from(INFO))
    ex.place("BTCUSDT", "BUY", 0.0123456, type="LIMIT", price=60000.07)
    ex.place("BTCUSDT", "SELL", 0.0129, type="LIMIT", price=60000.01)  # never more aggressive than asked
    q = [dict(parse_qsl(urlsplit(c[1]).query)) for c in http_.calls]
    assert [(p["quantity"], p["price"]) for p in q] == [("0.012", "60000"), ("0.012", "60000.1")]
    with pytest.raises(bn.BadRequest):
        ex.place("BTCUSDT", "BUY", 0.0004)
    assert len(http_.calls) == 2


def test_hedge_mode_is_read_from_the_account():
    r, http_, _ = rest(ok({"dualSidePosition": True}))
    assert backends.Execution(r).hedge_mode() is True and path(http_.calls[0]) == "dual"
