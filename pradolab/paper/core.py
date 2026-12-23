"""Paper trading core for USDT perpetuals, with Binance's order types at every venue: matching, fees, positions, margin,
funding, liquidation. No IO.

All state is one JSON-able dict (`Paper.s`), so the server persists it as is. Times are epoch ms.

Matching (we see the top 20 levels and the public trades, never our place in the queue):
- MARKET walks the current book level by level; its fill price is the VWAP of the levels it took, and `slippage` is
  that VWAP against the best price at arrival, in USDT. An order larger than the 20 visible levels is rejected
  whole: we cannot price what we cannot see (Binance would fill it deeper). The taken size is removed from the
  stored book, so two orders inside one 100 ms snapshot do not take the same liquidity.
- LIMIT that is marketable on arrival takes the book as a taker up to its price; the rest rests (GTC). A limit priced
  beyond the last visible level must fit in the visible levels, or it is rejected whole like MARKET: its rest would
  otherwise rest past liquidity we cannot see. A resting order fills as maker at its own price only when a trade
  prints strictly through it (a touch is not enough: we could be last in the queue), for at most that trade's
  quantity, so it can fill partially over several trades.
- Margin and the tier limit are checked at a price the order cannot beat: a BUY at its limit (MARKET: the VWAP it
  would take), a SELL at its limit or the best bid, whichever is higher.
- TRAILING_STOP_MARKET (Binance's, on trade prices = its default CONTRACT_PRICE working type): a BUY is inactive
  until a trade prints at or below `activationPrice` (none: active at once). While active it tracks the lowest trade
  price, starting with the trade that activated it (without an activation price: the next trade), and triggers when
  a trade prints at or above low * (1 + callbackRate / 100); a SELL mirrors it (at or above, highest, 1 - rate). A
  triggered order (`triggered`) takes what the visible book holds as a taker, never better than the trade at hand
  (the book can be older), and the rest on the next books (`on_book`), so a protective stop never vanishes. It
  expires (`expireReason`) only without margin at the trigger or with no position left to reduce. It reserves no
  margin while it waits (as on Binance).
- reduceOnly is rejected when it cannot reduce the position; its quantity is cut to the position at every fill, and
  a resting one expires once the position is gone.
- Orders that leave the book (FILLED, CANCELED, EXPIRED) are collected in `Paper.closed` for the server to log.
- `rules` (venues.order_rules) are the exchange's own limits on an order: the lot step, the tick, the smallest quantity and
  the smallest value. An order that breaks one is rejected, as there.

What a taker fill costs, in USDT, > 0 = paid; the totals are in the account. Together with the fee they are exactly the
distance from the mid price at which the order was sent:
- `delay`: how far the mid moved until the order arrived (only with `req["arrivalMid"]`; it can be a gain);
- `spread`: from the mid to the best price, half of the bid-ask spread;
- `slippage`: from the best price to the fill's VWAP, for eating more than the best level.
A maker fill has none of them: it traded at its own price.

Costs and risk are those of pradolab/backtest/engine.py: fees on traded notional (taker 5 bps, maker 2 bps by default);
funding = positionAmt * mark * rate at each settlement (> 0 means paid: longs pay a positive rate); liquidation when
the mark crosses the price where equity falls to the maintenance margin of the venue's tier (engine
`liquidation_price`, brackets via engine `Market`): the position is closed at that price without a trading fee and
the remaining maintenance margin is lost (`liquidationFee`; Hyperliquid: a taker fee, the rest stays). Cross: the cross wallet plus the other cross positions'
unrealised PnL minus their maintenance margin backs a position; isolated: only its own wallet (notional / leverage
moved out of the cross wallet at each increase; funding is taken from it; fees from the cross wallet).
New exposure needs initial margin (notional / leverage) from the available balance, and a position may not exceed
the bracket limit of its leverage. Not modelled: IOC/FOK/post-only, ADL and queue position (TG-10).
"""
import math
import re

from ..backtest.engine import Market, liquidation_price

SIDES = ("BUY", "SELL")
TRAILING = "TRAILING_STOP_MARKET"
TYPES = ("MARKET", "LIMIT", TRAILING)
TYPE_PARAMS = {"MARKET": (), "LIMIT": ("price",), TRAILING: ("callbackRate", "activationPrice")}
CALLBACK_RATES = (0.1, 10.0)  # percent, Binance's range
MARGIN_TYPES = {"ISOLATED": "isolated", "CROSSED": "cross", "CROSS": "cross"}
DEFAULT_LEVERAGE = 20  # Binance's default for a symbol never traded
COSTS = ("delay", "spread", "slippage")  # besides the fee
DUST = 1e-9  # quantities are rounded to this, so that 0.003 - 0.001 - 0.002 is flat
SYMBOL = re.compile(r"[A-Z0-9]{2,30}")
CLIENT_ID = re.compile(r"[.A-Z:/a-z0-9_-]{1,36}")  # Binance's rule for newClientOrderId


class Reject(ValueError):
    """A request Binance would refuse; `code` follows Binance's error codes."""

    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code


def new_state(balance: float) -> dict:
    return {"balance": float(balance), "positions": {}, "orders": {}, "marks": {}, "nextOrderId": 1,
            "nextTradeId": 1, "fees": 0.0, "funding": 0.0, "realizedPnl": 0.0, "liquidationFees": 0.0,
            "liquidations": 0, **dict.fromkeys(COSTS, 0.0)}


def parse_symbol(v) -> str:
    sym = str(v or "").upper()
    if not SYMBOL.fullmatch(sym):
        raise Reject(-1121, f"Invalid symbol {v!r}.")
    return sym


def _positive(params: dict, key: str) -> float:
    try:
        v = float(params[key])
    except KeyError:
        raise Reject(-1102, f"Mandatory parameter '{key}' was not sent.") from None
    except (TypeError, ValueError):
        raise Reject(-1100, f"Illegal characters found in parameter '{key}'.") from None
    if not (math.isfinite(v) and v > 0):
        raise Reject(-1100, f"'{key}' must be a positive number, got {params[key]!r}.")
    return v


def parse_order(params: dict) -> dict:
    """Validated order request from Binance-style string parameters."""
    side, typ = str(params.get("side", "")).upper(), str(params.get("type", "")).upper()
    if side not in SIDES:
        raise Reject(-1100, f"side must be one of {SIDES}.")
    if typ not in TYPES:
        raise Reject(-1116, f"type must be one of {TYPES}.")
    sent = lambda k: params.get(k) not in (None, "")
    for k in ("price", "callbackRate", "activationPrice"):
        if sent(k) and k not in TYPE_PARAMS[typ]:
            raise Reject(-1106, f"Parameter '{k}' sent when not required.")
    if str(params.get("timeInForce", "GTC")).upper() != "GTC":
        raise Reject(-1115, "Only timeInForce=GTC is supported.")
    reduce = str(params.get("reduceOnly", "false")).lower()
    if reduce not in ("true", "false"):
        raise Reject(-1100, "reduceOnly must be true or false.")
    if _positive(params, "quantity") < DUST:
        raise Reject(-1111, f"quantity must be at least {DUST:g}.")
    callback = _positive(params, "callbackRate") if typ == TRAILING else None
    if callback is not None and not CALLBACK_RATES[0] <= callback <= CALLBACK_RATES[1]:
        raise Reject(-1130, f"callbackRate must be {CALLBACK_RATES[0]}..{CALLBACK_RATES[1]} (percent), got {callback:g}.")
    cid = params.get("newClientOrderId") or None
    if cid is not None and not CLIENT_ID.fullmatch(str(cid)):
        raise Reject(-1100, "newClientOrderId must be 1-36 of A-Z a-z 0-9 . : / _ -")
    return {"symbol": parse_symbol(params.get("symbol")), "side": side, "type": typ, "clientOrderId": cid,
            "quantity": _positive(params, "quantity"), "price": _positive(params, "price") if typ == "LIMIT" else None,
            "callbackRate": callback,
            "activationPrice": _positive(params, "activationPrice") if sent("activationPrice") else None,
            "reduceOnly": reduce == "true"}


def _check_depth(levels: list, qty: float, buy: bool) -> tuple[float, float]:
    """Dry run of taking `qty` (quantity, quote); rejects it when the visible levels hold less."""
    got, quote = walk([lvl[:] for lvl in levels], qty, buy)
    if got < qty - DUST:
        have = sum(lvl[1] for lvl in levels)
        raise Reject(-2020, f"Book too thin: the 20 visible levels hold {have:g} of {qty:g}; order rejected.")
    return got, quote


def walk(levels: list, qty: float, buy: bool, limit: float | None = None) -> tuple[float, float]:
    """Take up to `qty` from `levels` ([[price, size], ...], best first), never past `limit`; removes what it took.
    Returns (quantity, quote)."""
    got = quote = 0.0
    for lvl in levels:
        if got >= qty - DUST or (limit is not None and (lvl[0] > limit if buy else lvl[0] < limit)):
            break
        take = min(lvl[1], qty - got)
        got += take
        quote += take * lvl[0]
        lvl[1] -= take
    levels[:] = [lvl for lvl in levels if lvl[1] > DUST]
    return got, quote


def mid(book: dict | None) -> float | None:
    return (book["bids"][0][0] + book["asks"][0][0]) / 2 if book and book["bids"] and book["asks"] else None


def _off(x: float, step: float) -> bool:
    return abs(x / step - round(x / step)) > 1e-6


def _trail(o: dict, price: float) -> bool:
    """Moves a trailing stop on a trade price; True when that trade triggers it."""
    buy = o["side"] == "BUY"
    if not o["activated"]:
        if (price > o["activatePrice"]) if buy else (price < o["activatePrice"]):
            return False
        o["activated"] = True
    if o["extreme"] is None or ((price < o["extreme"]) if buy else (price > o["extreme"])):
        o["extreme"] = price  # a new low (high), so it is not a rebound: the activating trade never triggers
        return False
    rate = o["priceRate"] / 100
    return price >= o["extreme"] * (1 + rate) if buy else price <= o["extreme"] * (1 - rate)


class Paper:
    def __init__(self, state: dict, brackets: dict | None = None, taker_bps: float = 5.0, maker_bps: float = 2.0,
                 liq_to_book: bool = False, rules: dict | None = None):
        self.s = state
        for k in COSTS:  # an account saved before these were counted
            state.setdefault(k, 0.0)
        self.rules = rules or {}  # {SYMBOL: {"step", "min_qty", "tick", "min_notional"}}, pradolab.venues.order_rules
        self.brackets = brackets or {}  # {SYMBOL: tiers}, pradolab.record.futures.load_brackets
        self.taker, self.maker, self.liq_to_book = taker_bps / 1e4, maker_bps / 1e4, liq_to_book
        self._markets: dict[str, Market] = {}
        self.closed: list[dict] = []  # orders that left the book since the server last logged them

    # --- views -------------------------------------------------------------------------------------------------
    def market(self, sym: str) -> Market:
        if sym not in self._markets:
            self._markets[sym] = Market(brackets=self.brackets.get(sym, []), liq_to_book=self.liq_to_book)
        return self._markets[sym]

    def pos(self, sym: str) -> dict:
        if sym not in self.s["positions"]:
            tiers = self.brackets.get(sym)
            top = int(tiers[0]["max_leverage"]) if tiers else DEFAULT_LEVERAGE
            self.s["positions"][sym] = {"positionAmt": 0.0, "entryPrice": 0.0, "leverage": min(DEFAULT_LEVERAGE, top),
                                        "marginType": "cross", "isolatedWallet": 0.0}
        return self.s["positions"][sym]

    def mark(self, sym: str) -> float:
        m = self.s["marks"].get(sym)
        return m["markPrice"] if m else self.pos(sym)["entryPrice"]

    def _open(self):
        return [(sym, p) for sym, p in self.s["positions"].items() if p["positionAmt"]]

    def symbols(self) -> set[str]:
        """Symbols that need market data: open positions and open orders."""
        return {sym for sym, _ in self._open()} | {o["symbol"] for o in self.s["orders"].values()}

    def _upnl(self, sym: str, p: dict) -> float:
        return p["positionAmt"] * (self.mark(sym) - p["entryPrice"])

    def _maint(self, sym: str, p: dict, price: float | None = None) -> tuple[float, dict]:
        """(maintenance margin, bracket) of the position at `price` (default: the mark)."""
        price = self.mark(sym) if price is None else price
        notional = abs(p["positionAmt"]) * price
        b = self.market(sym).bracket(notional, price)
        return max(b["mmr"] * notional - b["cum"], 0.0), b

    def liquidation(self, sym: str) -> float | None:
        p = self.s["positions"].get(sym)
        if not p or not p["positionAmt"]:
            return None
        q = p["positionAmt"]
        if p["marginType"] == "isolated":
            wallet = p["isolatedWallet"]
        else:  # Binance's cross formula: the other cross positions are held at their marks
            wallet = self.s["balance"] + sum(self._upnl(o, op) - self._maint(o, op)[0] for o, op in self._open()
                                             if o != sym and op["marginType"] == "cross")
        b = self._maint(sym, p)[1]
        px = liquidation_price(q, wallet - q * p["entryPrice"], b["mmr"], b["cum"])
        return px if px > 0 else None

    def available(self) -> float:
        cross = [(sym, p) for sym, p in self._open() if p["marginType"] == "cross"]
        upnl = sum(self._upnl(sym, p) for sym, p in cross)
        im = sum(abs(p["positionAmt"]) * self.mark(sym) / p["leverage"] for sym, p in cross)
        # shortcut: every non-reduce-only open order reserves margin, also one that would reduce a position
        om = sum((o["origQty"] - o["executedQty"]) * o["price"] / self.pos(o["symbol"])["leverage"]
                 for o in self.s["orders"].values() if not o["reduceOnly"])
        return self.s["balance"] + upnl - im - om

    def positions(self) -> list[dict]:
        out = []
        for sym, p in self._open():
            liq = self.liquidation(sym)
            out.append({"symbol": sym, "positionAmt": p["positionAmt"], "entryPrice": p["entryPrice"],
                        "markPrice": self.mark(sym), "unRealizedProfit": self._upnl(sym, p),
                        "liquidationPrice": liq or 0.0, "leverage": p["leverage"], "marginType": p["marginType"],
                        "isolatedWallet": p["isolatedWallet"], "notional": p["positionAmt"] * self.mark(sym),
                        "maintMargin": self._maint(sym, p)[0]})
        return out

    def account(self) -> dict:
        pos = self.positions()
        wallet = self.s["balance"] + sum(p["isolatedWallet"] for p in pos)
        upnl = sum(p["unRealizedProfit"] for p in pos)
        return {"totalWalletBalance": wallet, "crossWalletBalance": self.s["balance"],
                "totalUnrealizedProfit": upnl, "totalMarginBalance": wallet + upnl,
                "availableBalance": max(self.available(), 0.0), "totalMaintMargin": sum(p["maintMargin"] for p in pos),
                **{k: self.s[k] for k in ("realizedPnl", "fees", "funding", "liquidationFees", "liquidations", *COSTS)}}

    def open_orders(self, sym: str | None = None) -> list[dict]:
        return [o for o in self.s["orders"].values() if sym is None or o["symbol"] == sym]

    # --- requests ----------------------------------------------------------------------------------------------
    def place(self, req: dict, book: dict, now: int) -> tuple[dict, list[dict]]:
        """`req` from parse_order, `book` {"bids", "asks"} best first, as the order meets it. `req["arrivalMid"]`: the mid
        when it was sent, if that was earlier. Returns (order, fills); raises Reject."""
        sym, side, qty, price, typ = req["symbol"], req["side"], req["quantity"], req["price"], req["type"]
        buy = side == "BUY"
        if req["reduceOnly"]:
            room = self._room(sym, buy)
            if room <= DUST:
                raise Reject(-2022, "ReduceOnly Order is rejected: it would not reduce the position.")
            qty = min(qty, room)
        levels = book["asks" if buy else "bids"]
        if not levels:
            raise Reject(-1007, f"no {'asks' if buy else 'bids'} in the {sym} book")
        touch, last = levels[0][0], levels[-1][0]
        self._check_rules(req, qty, touch)
        if typ == "MARKET" or (typ == "LIMIT" and (price > last if buy else price < last)):
            got, quote = _check_depth(levels, qty, buy)  # a limit's rest would rest past liquidity we cannot see
        if not req["reduceOnly"]:
            ref = quote / got if typ == "MARKET" else price or req["activationPrice"] or touch
            self._check_margin(sym, buy, qty, ref if buy else max(ref, touch))  # a sell fills at bids above its limit
        oid = self.s["nextOrderId"]
        self.s["nextOrderId"] += 1
        order = {"orderId": oid, "clientOrderId": req.get("clientOrderId") or f"paper_{oid}", "symbol": sym,
                 "status": "NEW", "side": side, "type": typ,
                 "timeInForce": "GTC", "origQty": qty, "price": price or 0.0, "avgPrice": 0.0, "executedQty": 0.0,
                 "cumQuote": 0.0, "reduceOnly": req["reduceOnly"], "time": now, "updateTime": now}
        if typ == TRAILING:  # `extreme`: the lowest (BUY) or highest (SELL) trade price since activation
            order.update(priceRate=req["callbackRate"], activatePrice=req["activationPrice"] or 0.0,
                         activated=req["activationPrice"] is None, extreme=None, triggered=False)
            self.s["orders"][str(oid)] = order
            return order, []
        fills = self._take(order, levels, qty, now, price, mid(book), req.get("arrivalMid"))
        if order["status"] != "FILLED":  # only a limit gets here: the rest rests
            self.s["orders"][str(oid)] = order
        return order, fills

    def _check_rules(self, req: dict, qty: float, touch: float):
        sym, price, r = req["symbol"], req["price"], self.rules.get(req["symbol"])
        if r is None:
            if self.rules:
                raise Reject(-1121, f"Invalid symbol {sym}: it does not trade at this exchange.")
            return
        if req["reduceOnly"] and qty >= abs(self.pos(sym)["positionAmt"]) - DUST:
            return  # closing all of it is always allowed
        if _off(qty, r["step"]):
            raise Reject(-1111, f"Precision is over the maximum: {sym} trades in steps of {r['step']:g}, got {qty:g}.")
        if qty < r["min_qty"] - DUST:
            raise Reject(-4003, f"Quantity less than {r['min_qty']:g}, the smallest {sym} order.")
        for p in (price, req["activationPrice"]):
            # Hyperliquid also allows only 5 digits, except for whole numbers
            if p and (_off(p, r["tick"]) or (r.get("digits") and p % 1 and float(f"{p:.{r['digits']}g}") != p)):
                raise Reject(-4014, f"Price not increased by tick size: {sym} prices move in steps of {r['tick']:g}"
                                    + (f" and at most {r['digits']} digits." if r.get("digits") else "."))
        if not req["reduceOnly"] and qty * (price or touch) < r["min_notional"]:
            raise Reject(-4164, f"Order's notional must be no smaller than {r['min_notional']:g} USDT, got "
                                f"{qty * (price or touch):.2f}.")

    def _room(self, sym: str, buy: bool) -> float:
        """How much a reduce-only order on this side may still trade: the opposite position, if any."""
        q = self.pos(sym)["positionAmt"]
        return abs(q) if q * (1 if buy else -1) < 0 else 0.0

    def _take(self, o: dict, levels: list, qty: float, now: int, limit: float | None = None, mid: float | None = None,
              arrival: float | None = None) -> list[dict]:
        """Order `o` takes `qty` from the book as a taker, not past `limit`; returns its fill, if any. `mid`: the book's,
        `arrival`: when the order was sent."""
        touch = levels[0][0]
        got, quote = walk(levels, qty, o["side"] == "BUY", limit)
        if got <= DUST:
            return []
        fill = self._fill(o["symbol"], o["orderId"], o["side"], got, round(quote / got, 8), False, now, touch,
                          mid=mid, arrival=arrival)
        self._executed(o, got, quote, now)
        return [fill]

    def _check_margin(self, sym: str, buy: bool, qty: float, price: float):
        p = self.pos(sym)
        q, lev = p["positionAmt"], p["leverage"]
        dq = qty if buy else -qty
        opened = qty - (min(qty, abs(q)) if q * dq < 0 else 0.0)
        if opened <= DUST:
            return
        need, avail = opened * price / lev, self.available()
        if need > avail:
            raise Reject(-2019, f"Margin is insufficient: needs {need:.2f} USDT at {lev}x, available {avail:.2f}.")
        cap = self.market(sym).max_notional(lev, price)
        if abs(q + dq) * price > cap:
            raise Reject(-2027, f"Exceeded the maximum allowable position at current leverage: {cap:,.0f} USDT "
                                f"at {lev}x.")

    def cancel(self, sym: str, order_id, now: int) -> dict:
        o = self.s["orders"].get(str(order_id))
        if o is None or o["symbol"] != sym:
            raise Reject(-2011, f"Unknown order sent: {sym} {order_id}.")
        return self._close(o, "CANCELED", now)

    def _close(self, o: dict, status: str, now: int, **extra) -> dict:
        self.s["orders"].pop(str(o["orderId"]), None)
        o.update(status=status, updateTime=now, **extra)
        self.closed.append(o)
        return o

    def set_leverage(self, sym: str, leverage) -> dict:
        try:
            lev = int(leverage)
        except (TypeError, ValueError):
            raise Reject(-4028, f"Leverage {leverage!r} is not valid.") from None
        tiers = self.brackets.get(sym)
        top = tiers[0]["max_leverage"] if tiers else 125
        if not 1 <= lev <= top:
            raise Reject(-4028, f"Leverage {lev} is not valid: {sym} allows 1..{top}.")
        p = self.pos(sym)
        cap = self.market(sym).max_notional(lev, self.mark(sym))
        if abs(p["positionAmt"]) * self.mark(sym) > cap:
            raise Reject(-2027, f"The position is larger than {cap:,.0f} USDT, the limit at {lev}x.")
        p["leverage"] = lev
        return {"symbol": sym, "leverage": lev, "maxNotionalValue": cap if math.isfinite(cap) else None}

    def set_margin_type(self, sym: str, margin_type) -> dict:
        mt = MARGIN_TYPES.get(str(margin_type).upper())
        if mt is None:
            raise Reject(-1100, "marginType must be ISOLATED or CROSSED.")
        p = self.pos(sym)
        if p["positionAmt"] or self.open_orders(sym):
            raise Reject(-4048, "Margin type cannot be changed if there exists position or open orders.")
        p["marginType"] = mt
        return {"code": 200, "msg": "success", "symbol": sym, "marginType": mt}

    # --- market data -------------------------------------------------------------------------------------------
    def on_trade(self, sym: str, price: float, qty: float, now: int, book: dict | None = None) -> list[dict]:
        """A public trade: fills resting limits it printed strictly through (best price first, up to its size),
        then moves the trailing stops and fills the ones it triggered against `book` (None: none fresh)."""
        fills, left = [], qty
        limits = [o for o in self.open_orders(sym) if o["type"] == "LIMIT"]
        for o in sorted(limits, key=lambda o: -o["price"] if o["side"] == "BUY" else o["price"]):
            buy = o["side"] == "BUY"
            if left <= DUST or not (price < o["price"] if buy else price > o["price"]):
                continue
            take = min(o["origQty"] - o["executedQty"], left)
            if o["reduceOnly"]:
                room = self._room(sym, buy)
                if room <= DUST:
                    self._close(o, "EXPIRED", now, expireReason="no position left to reduce")
                    continue
                take = min(take, room)
            left -= take
            fills.append(self._fill(sym, o["orderId"], o["side"], take, o["price"], True, now))
            self._executed(o, take, take * o["price"], now)
        for o in self.open_orders(sym):
            if o["type"] == TRAILING and (o.get("triggered") or _trail(o, price)):
                fills += self._fire(o, book, now, price)
        return fills

    def on_book(self, sym: str, book: dict, now: int) -> list[dict]:
        """A fresh book: fills the triggered trailing stops still waiting for liquidity."""
        return [f for o in self.open_orders(sym) if o.get("triggered") for f in self._fire(o, book, now)]

    def _fire(self, o: dict, book: dict | None, now: int, price: float | None = None) -> list[dict]:
        """A triggered trailing stop takes what the book holds as a market order; the rest stays triggered for the
        next book. `price`: the trade at hand, newer than the book, so no level counts as better than it. It expires
        only when it cannot trade at all: no margin at the trigger, or no position left to reduce."""
        buy, first = o["side"] == "BUY", not o.get("triggered")
        o["triggered"] = True
        levels, m = book["asks" if buy else "bids"] if book else [], mid(book)
        if price is not None:
            for lvl in levels:
                lvl[0] = max(lvl[0], price) if buy else min(lvl[0], price)
        left = o["origQty"] - o["executedQty"]
        try:
            if o["reduceOnly"]:
                room = self._room(o["symbol"], buy)
                if room <= DUST:
                    raise Reject(-2022, "ReduceOnly Order is rejected: no position left to reduce.")
                left = min(left, room)
                o["origQty"] = round(o["executedQty"] + left, 9)
            elif first:
                self._check_margin(o["symbol"], buy, left, levels[0][0] if levels else price)
        except Reject as e:
            self._close(o, "EXPIRED", now, expireReason=str(e))
            return []
        return self._take(o, levels, left, now, mid=m) if levels else []

    def on_mark(self, sym: str, mark: float, rate: float, next_funding: int, now: int) -> tuple[list, list]:
        """A mark price update: settles funding when the next funding time moved on (the settlement used the rate
        published just before it), then liquidates what the new mark crossed. Returns (funding events, fills)."""
        prev = self.s["marks"].get(sym)
        events = []
        # shortcut: settlements missed while the server was down are charged once at the last rate seen; upgrade:
        # GET /fapi/v1/fundingRate for the gap
        if prev and next_funding > prev["nextFundingTime"]:
            p = self.s["positions"].get(sym)
            if p and p["positionAmt"] and prev["fundingRate"]:
                pay = p["positionAmt"] * mark * prev["fundingRate"]  # > 0: paid
                if p["marginType"] == "isolated":
                    p["isolatedWallet"] -= pay
                else:
                    self.s["balance"] -= pay
                self.s["funding"] += pay
                events.append({"symbol": sym, "positionAmt": p["positionAmt"], "markPrice": mark,
                               "fundingRate": prev["fundingRate"], "funding": pay, "time": prev["nextFundingTime"]})
        self.s["marks"][sym] = {"markPrice": mark, "fundingRate": rate, "nextFundingTime": next_funding, "time": now}
        return events, self._liquidate_crossed(now)

    def _liquidate_crossed(self, now: int) -> list[dict]:
        fills = []
        hit = True
        while hit:  # a cross liquidation moves the other cross positions' liquidation prices
            hit = False
            for sym, p in self._open():
                liq = self.liquidation(sym)
                if liq is not None and (self.mark(sym) - liq) * p["positionAmt"] <= 0:
                    fills.append(self._liquidate(sym, p, liq, now))
                    hit = True
                    break
        return fills

    def _liquidate(self, sym: str, p: dict, px: float, now: int) -> dict:
        for o in self.open_orders(sym):
            self.cancel(sym, o["orderId"], now)
        q, b = p["positionAmt"], self._maint(sym, p, px)[1]
        lost = self.market(sym).liquidation_loss(abs(q) * px, b["mmr"], b["cum"], self.taker)
        fill = self._fill(sym, None, "SELL" if q > 0 else "BUY", abs(q), px, False, now, fee_rate=0.0)
        self.s["balance"] -= lost
        self.s["liquidationFees"] += lost
        self.s["liquidations"] += 1
        fill.update(liquidation=True, liquidationFee=lost)
        return fill

    # --- accounting --------------------------------------------------------------------------------------------
    def _executed(self, o: dict, qty: float, quote: float, now: int):
        o["executedQty"] = round(o["executedQty"] + qty, 9)
        o["cumQuote"] += quote
        o["avgPrice"] = o["cumQuote"] / o["executedQty"]
        o["status"] = "FILLED" if o["executedQty"] >= o["origQty"] - DUST else "PARTIALLY_FILLED"
        o["updateTime"] = now
        if o["status"] == "FILLED":
            self._close(o, "FILLED", now)

    def _fill(self, sym, order_id, side, qty, price, maker, now, touch=None, fee_rate=None, mid=None, arrival=None) -> dict:
        p = self.pos(sym)
        q, entry, iso = p["positionAmt"], p["entryPrice"], p["marginType"] == "isolated"
        dq = qty if side == "BUY" else -qty
        rate = (self.maker if maker else self.taker) if fee_rate is None else fee_rate
        fee = qty * price * rate
        closed = min(qty, abs(q)) if q * dq < 0 else 0.0
        realized = closed * (price - entry) * (1 if q > 0 else -1) if closed else 0.0
        if closed and iso:  # the closed share of the isolated wallet goes back to the cross wallet
            released = p["isolatedWallet"] * closed / abs(q)
            p["isolatedWallet"] -= released
            self.s["balance"] += released
        opened = qty - closed
        new_q = round(q + dq, 9) + 0.0  # + 0.0: no -0.0
        if opened > DUST:
            p["entryPrice"] = price if closed or not q else (abs(q) * entry + opened * price) / (abs(q) + opened)
            if iso:
                margin = opened * price / p["leverage"]
                p["isolatedWallet"] += margin
                self.s["balance"] -= margin
        if not new_q:
            p["entryPrice"] = 0.0
            self.s["balance"] += p["isolatedWallet"]
            p["isolatedWallet"] = 0.0
        p["positionAmt"] = new_q
        self.s["balance"] += realized - fee
        self.s["fees"] += fee
        self.s["realizedPnl"] += realized
        tid = self.s["nextTradeId"]
        self.s["nextTradeId"] += 1
        fill = {"id": tid, "orderId": order_id, "symbol": sym, "side": side, "price": price, "qty": qty,
                "quoteQty": qty * price, "commission": fee, "commissionAsset": "USDT", "realizedPnl": realized,
                "maker": maker, "time": now}
        if touch is not None:
            m = touch if mid is None else mid  # one side of the book is empty: no spread to speak of
            costs = {"spread": (m, touch), "slippage": (touch, price), **({"delay": (arrival, m)} if arrival else {})}
            costs = {k: round((b - a) * dq, 8) + 0.0 for k, (a, b) in costs.items()}
            fill.update(touchPrice=touch, midPrice=m, **costs)
            for k, v in costs.items():
                self.s[k] += v
        return fill
