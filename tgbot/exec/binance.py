"""REST client for Binance USDⓈ-M futures testnet and the local paper server (same paths and error format).

- Hosts (Binance "General Info", checked 2026-12-01): REST https://demo-fapi.binance.com, websocket
  wss://demo-fstream.binance.com; the older testnet.binancefuture.com still answers. Any other host is refused, so
  nothing here can reach mainnet; testnet hosts only over https; keys and signatures only ever go to a testnet host,
  and redirects are never followed (a 3xx is an error), so a key cannot be forwarded elsewhere.
- SIGNED requests: recvWindow + timestamp (local clock + server offset from /fapi/v1/time), HMAC-SHA256 signature
  last. A -1021 (clock skew) resyncs the clock once and retries. The paper server gets the timestamp, no signature.
- Rate limits: X-MBX-USED-WEIGHT-1M and X-MBX-ORDER-COUNT-10S are read from every reply; near the limit the client
  waits for the next window. Only answers that say the request failed for sure are retried (Retry-After or 1, 2,
  4 s): 429, -1008 and 503 "Service Unavailable". A 418 ban blocks every request until it ends. Any other 5xx, a
  timeout, a broken or unreadable reply is `ExecutionUnknown` and never resent: the order may exist, look it up by
  its clientOrderId first.
- Keys come only from BINANCE_TESTNET_API_KEY / BINANCE_TESTNET_API_SECRET and are never logged or printed.
"""
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.request
from decimal import Decimal
from http.client import HTTPException
from urllib.parse import urlencode, urlsplit

TESTNET_REST = "https://demo-fapi.binance.com"
TESTNET_WS = "wss://demo-fstream.binance.com"
TESTNET_HOSTS = frozenset({"demo-fapi.binance.com", "testnet.binancefuture.com"})
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
KEY_ENV, SECRET_ENV = "BINANCE_TESTNET_API_KEY", "BINANCE_TESTNET_API_SECRET"
WEIGHT_LIMIT, ORDERS_10S_LIMIT = 2400, 300  # mainnet defaults; `load_limits` reads the host's (testnet: 6000/min)
NEAR = 0.9  # wait for the next window above this share of a limit
BAN_S = 120.0  # Binance bans last 2 min .. 3 days; used when a 418 has no Retry-After


class HostRefused(Exception):
    """The base URL is not a testnet host (or keys were given for a non-testnet host)."""


class Disabled(Exception):
    """Testnet keys are not set."""


class BinanceError(Exception):
    def __init__(self, status: int, code: int, msg: str, retry_after: float | None = None):
        super().__init__(f"HTTP {status}, code {code}: {msg}")
        self.status, self.code, self.msg, self.retry_after = status, code, msg, retry_after


class RateLimited(BinanceError):
    """429 / -1003 / -1008 / -1015: rejected, safe to resend after backing off."""


class IpBanned(BinanceError):
    """418: the IP is banned for `retry_after` seconds."""


class ClockSkew(BinanceError):
    """-1021: timestamp outside recvWindow."""


class AuthError(BinanceError):
    """Bad key, signature or permissions."""


class InsufficientMargin(BinanceError):
    pass


class OrderRejected(BinanceError):
    """The order was refused (filters, reduce-only, would trigger, unable to fill...)."""


class UnknownOrder(BinanceError):
    pass


class ListenKeyExpired(BinanceError):
    pass


class BadRequest(BinanceError):
    """Malformed request (-1xxx)."""


class ServerError(BinanceError):
    """503 "Service Unavailable": Binance failed the request for sure, safe to resend."""


class ExecutionUnknown(BinanceError):
    """No usable answer: the request may or may not have been executed. Never resend an order blindly."""


# -1001 is documented as a failure, but an order behind it cannot be told apart from one that went through
CODES = {-1000: ExecutionUnknown, -1007: ExecutionUnknown, -1001: ExecutionUnknown,
         -1003: RateLimited, -1008: RateLimited, -1015: RateLimited, -1021: ClockSkew,
         -1022: AuthError, -2014: AuthError, -2015: AuthError, -1125: ListenKeyExpired,
         -2018: InsufficientMargin, -2019: InsufficientMargin, -2011: UnknownOrder, -2013: UnknownOrder}


def error_for(status: int, code: int, msg: str, retry_after: float | None = None) -> BinanceError:
    if status == 418:
        cls = IpBanned
    elif status == 429 or code == -1008:
        cls = RateLimited
    elif status == 503 and "service unavailable" in msg.lower():
        cls = ServerError
    elif status >= 500 or status in (408, 0) or 300 <= status < 400 or "unknown error" in msg.lower():
        cls = ExecutionUnknown  # gateway errors, timeouts, an unfollowed redirect: the request may have run
    elif code in CODES:
        cls = CODES[code]
    elif status == 401:
        cls = AuthError
    elif code <= -2000:
        cls = OrderRejected
    else:
        cls = BadRequest
    return cls(status, code, msg, retry_after)


def sign(secret: str, payload: str) -> str:
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


def _fmt(v) -> str:
    """Binance wants plain decimals: 1.0 -> '1', 0.002 -> '0.002', never 2e-03."""
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, Decimal):
        return format(v.normalize(), "f")
    if isinstance(v, float):
        return f"{v:.10f}".rstrip("0").rstrip(".")
    return str(v)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib would follow a 3xx with the X-MBX-APIKEY header, to any host and down to http: hand back the 3xx."""

    def redirect_request(self, *args, **kw):
        return None


_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)  # localhost: never via a proxy
_DEFAULT = urllib.request.build_opener(_NoRedirect)


def http(method: str, url: str, headers: dict, timeout: float = 10.0) -> tuple[int, dict, bytes]:
    """One HTTP request -> (status, lower-case headers, body). Network failures raise OSError or HTTPException."""
    opener = _DIRECT if urlsplit(url).hostname in LOCAL_HOSTS else _DEFAULT
    try:
        with opener.open(urllib.request.Request(url, method=method, headers=headers), timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()
    except ValueError:  # e.g. "Invalid header value b'<key>\r\n'": the message would print the key
        raise BadRequest(0, 0, "request refused locally: invalid URL or header value") from None


class Rest:
    def __init__(self, base: str = TESTNET_REST, key: str | None = None, secret: str | None = None, *,
                 http=http, clock=time.time, sleep=time.sleep, recv_window: int = 5000, retries: int = 3):
        self.base = base.rstrip("/")
        self._key, self._secret = key, secret
        self._check_host()
        self._http, self.clock, self._sleep = http, clock, sleep
        self.recv_window, self.retries = recv_window, retries
        self.offset_ms = 0  # server clock - local clock
        self.banned_until = 0.0  # local clock, seconds
        self.weight = self.orders_10s = 0
        self.weight_limit, self.orders_10s_limit = WEIGHT_LIMIT, ORDERS_10S_LIMIT
        self._weight_window = self._orders_window = -1

    def __repr__(self):
        return f"Rest({self.base}, keys {'set' if self._key else 'not set'})"

    def _check_host(self) -> str:
        url = urlsplit(self.base)
        host = url.hostname
        if host not in TESTNET_HOSTS | LOCAL_HOSTS:
            raise HostRefused(f"{host} is not a Binance testnet host: this client only trades on testnet "
                              f"({', '.join(sorted(TESTNET_HOSTS))}) or the local paper server")
        if host in TESTNET_HOSTS and url.scheme != "https":
            raise HostRefused(f"{host} only over https, not {url.scheme}")
        if (self._key or self._secret) and host not in TESTNET_HOSTS:
            raise HostRefused(f"API keys only go to a testnet host, not {host}")
        return host

    def now_ms(self) -> int:
        return round(self.clock() * 1000) + self.offset_ms

    def sync_time(self) -> int:
        t0 = self.clock()
        server = self.request("GET", "/fapi/v1/time")["serverTime"]
        self.offset_ms = round(server - (t0 + self.clock()) * 500)  # against the request's midpoint
        return self.offset_ms

    def load_limits(self, info: dict | None = None) -> tuple[int, int]:
        """REQUEST_WEIGHT per minute and ORDERS per 10 s from exchangeInfo (fetched unless given)."""
        for x in (info or self.request("GET", "/fapi/v1/exchangeInfo"))["rateLimits"]:
            window = (x["rateLimitType"], x["intervalNum"], x["interval"])
            if window == ("REQUEST_WEIGHT", 1, "MINUTE"):
                self.weight_limit = x["limit"]
            elif window == ("ORDERS", 10, "SECOND"):
                self.orders_10s_limit = x["limit"]
        return self.weight_limit, self.orders_10s_limit

    def request(self, method: str, path: str, params: dict | None = None, *, signed: bool = False,
                api_key: bool = False):
        """One REST call; returns the decoded JSON or raises a BinanceError subclass."""
        params = {k: _fmt(v) for k, v in (params or {}).items() if v is not None}
        order = method == "POST" and path == "/fapi/v1/order"
        resynced, attempt = False, 0
        while True:
            local = self._check_host() in LOCAL_HOSTS
            headers = {}
            if (signed or api_key) and not local:
                if not (self._key and self._secret):
                    raise Disabled(f"testnet is disabled: set {KEY_ENV} and {SECRET_ENV}")
                headers["X-MBX-APIKEY"] = self._key
            self._throttle(order)
            query = urlencode({**params, "recvWindow": self.recv_window, "timestamp": self.now_ms()}
                              if signed else params)
            if signed and not local:
                query += "&signature=" + sign(self._secret, query)
            try:
                status, hdrs, body = self._http(method, f"{self.base}{path}" + (f"?{query}" if query else ""), headers)
            except (OSError, HTTPException) as e:  # sent, then the connection or the reply broke
                raise ExecutionUnknown(0, -1007, f"{type(e).__name__}: {e}") from None
            self._track(hdrs)
            if 200 <= status < 300:
                try:
                    return json.loads(body) if body else {}
                except ValueError:
                    raise ExecutionUnknown(status, -1007, f"unreadable {len(body)}-byte reply") from None
            e = self._error(status, hdrs, body)
            if isinstance(e, IpBanned):
                self.banned_until = self.clock() + (e.retry_after or BAN_S)
                raise e
            if isinstance(e, ClockSkew) and signed and not resynced:  # not counted as a retry
                resynced = True
                self.sync_time()
                continue
            if isinstance(e, (RateLimited, ServerError)) and attempt < self.retries:
                self._sleep(e.retry_after or 2 ** attempt)
                attempt += 1
                continue
            raise e

    @staticmethod
    def _error(status: int, hdrs: dict, body: bytes) -> BinanceError:
        try:
            d = json.loads(body)
            code, msg = int(d.get("code", 0)), str(d.get("msg", ""))
        except (ValueError, TypeError, AttributeError):  # Binance's 5xx can be plain text or HTML
            code, msg = 0, body[:200].decode(errors="replace").strip()
        retry = hdrs.get("retry-after")
        return error_for(status, code, msg, float(retry) if retry else None)

    def _track(self, hdrs: dict):
        now = self.now_ms() / 1000
        if "x-mbx-used-weight-1m" in hdrs:
            self.weight, self._weight_window = int(hdrs["x-mbx-used-weight-1m"]), int(now // 60)
        if "x-mbx-order-count-10s" in hdrs:
            self.orders_10s, self._orders_window = int(hdrs["x-mbx-order-count-10s"]), int(now // 10)

    def _throttle(self, order: bool):
        if self.clock() < self.banned_until:
            raise IpBanned(418, -1003, "IP banned (earlier 418); not sending", self.banned_until - self.clock())
        now = self.now_ms() / 1000
        if self.weight >= NEAR * self.weight_limit and int(now // 60) == self._weight_window:
            self._sleep(60 - now % 60)
        if order and self.orders_10s >= NEAR * self.orders_10s_limit and int(now // 10) == self._orders_window:
            self._sleep(10 - now % 10)


def from_env(base: str = TESTNET_REST, **kw) -> Rest:
    key, secret = (os.environ.get(name, "").strip() for name in (KEY_ENV, SECRET_ENV))
    if not (key and secret):
        raise Disabled(f"testnet is disabled: set {KEY_ENV} and {SECRET_ENV} (testnet keys, never mainnet)")
    for name, value in ((KEY_ENV, key), (SECRET_ENV, secret)):
        if not (value.isascii() and value.isalnum()):  # the value itself is never echoed
            raise Disabled(f"testnet is disabled: {name} must be a plain alphanumeric key")
    return Rest(base, key, secret, **kw)


class ListenKey:
    """User-data stream key: valid 60 min, a PUT extends it. Kept alive every `every_s`; recreated on -1125."""

    def __init__(self, rest, every_s: float = 1800, retry_s: float = 60, clock=time.time):
        self.rest, self.every, self.retry, self.clock = rest, every_s, retry_s, clock
        self.key, self.due = None, 0.0

    def _call(self, method: str) -> dict:
        return self.rest.request(method, "/fapi/v1/listenKey", api_key=True)

    def open(self) -> str:
        self.key = self._call("POST")["listenKey"]
        self.due = self.clock() + self.every
        return self.key

    def tick(self) -> str | None:
        """Keepalive when due. Returns the new key when it had to be recreated (reconnect the stream), else None.
        Never raises: a failed call is retried after `retry_s`; `key` is None while the key is dead."""
        if self.clock() < self.due:
            return None
        try:
            if self.key is not None:
                self._call("PUT")
                self.due = self.clock() + self.every
                return None
        except ListenKeyExpired:
            self.key = None
        except (BinanceError, Disabled):
            self.due = self.clock() + self.retry
            return None
        try:
            return self.open()
        except (BinanceError, Disabled):
            self.due = self.clock() + self.retry
            return None

    def close(self):
        try:
            self._call("DELETE")
        except (BinanceError, Disabled):
            pass
