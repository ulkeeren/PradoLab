"""The signals for all markets (TG-72, TG-74, TG-76) on paper accounts of desk, through Binance's TradFi perpetuals and coins (TG-80).

    python -m pradolab.xs.tradfi run    --root E:\\tgdata [--desk http://127.0.0.1:8071] [--log-file E:\\tgdata\\logs\\tradfi.log]
    python -m pradolab.xs.tradfi once   --root E:\\tgdata      decide and send what is due now, then exit
    python -m pradolab.xs.tradfi status --root E:\\tgdata

Needs the environment of the learned methods (requirements-ml.txt). There is no path to a real order: desk has no key.

**The contracts** (`PICKS`) were fixed on 2026-12-26 before any of these signals was run on them, by four rules:
1. A broad market: the stocks of a country, government bonds, a currency, a commodity. No single firm, no sector (XLE, SMH, GDX),
   no leveraged copy of a market that is there without leverage (TQQQ), no volatility product.
2. One contract for a market, the one with more turnover: SPY and not IVV, Brent and not WTI (their days correlate 0.97), XAUUSDT
   and not XAUUSDC. TMF is leveraged, but no plain bond fund is listed; it costs less to trade than TBT.
3. An order of 1,000 dollars costs less than 10 bp in the book, measured on the worst day there is, a Saturday after Christmas.
4. A past to decide on: an official series, or half a year of its own candles. EIDO (Indonesia, since October) is too young.

**The world** (`world`): the 25 markets of `markets.load`, the coins of `markets.with_coins`, and after the last official day of a
market the daily mark candles of its contract, less the funding a long pays. A return is always worked out inside one source.
- The official files come out late (stocks two months, bonds and currencies a week). They are downloaded again after every Saturday
  06:00 UTC (`joined.weekly`), and the splice moves by itself. Markets without a contract (industries, most currencies) stop at their last
  official day; methods that look at them see that day's value. The yield curve also stands still until then.
- A contract trades on weekends at a price its market makers invent, so weekend candles are left out, as for gold in
  `markets.py`: Monday's return runs from Friday's midnight. Holidays stay in as days that hardly move.
- USDJPY and USDBRL are quoted the other way round: their returns are turned over, and so is the position.
- TMF, three times a fund of bonds of over 20 years, moved 4.0 times as much as the 10-year zero of `markets.py` on their 100
  common days (correlation 0.84). It continues that series divided by 4, and gets a quarter of the weight.
- Dividends arrive as a funding payment on the day the fund goes ex (SPY -33 bp on 18 December 2026), so price less funding is the
  return with dividends less financing, which is what the official series are. No split has happened yet: a contract that ever
  moved by more than 40% in a day (`JUMP`) is left out, with an error in the log, until somebody has looked.
- Small US stocks, the four other countries, silver, platinum, palladium, copper, Brent and gas only have their own candles. They
  are kinds of their own ("new stocks", "new commodities"), so the models and features of the bench stay as they were. The slow
  rules say nothing about them before their 253rd day: silver from 28 December 2026, the metals in early 2027, the last country in
  June. The simple rules below speak earlier.

**The accounts**: SET:NAME and SET:NAME@REGIME, with `all`, `tradfi` or `coins` for SET.
- Every method of `turning`, `trend12` and `hold`. Where a method says nothing, `trend12` stands in, as in `turns.run`; where that
  says nothing either, the market gets no share.
- The rules of `RULES`, on the tradfi set (coins have them in deskrun.py), each market alone with the code unchanged.
- Sizes as in `turns.weekly` and `turns.together`: exposure x 10% / volatility (at most 2), the kinds in equal parts and the
  markets of a kind in equal parts, times `RISK`, the number that would have brought `trend12` to 10% a year since September 2021.
  It is fixed: an account whose signals are flat takes less risk, it does not borrow more for the others. All positions together
  are at most `GROSS` = 2 times the equity, so at a leverage of 3 a third of the money stays free.
- Regimes as frozen in card TG-80: coins all together by `signals.state`, every other market by its own trends of 252 and 42 days
  (the same sign: bullish or bearish; opposite: neutral). What only holds longs waits for `bull`, trend rules for `trend`, mean
  reversion for `neutral`. Methods that name the regime themselves or only change sizes have no target. No rule here is only short.

- The monthly strategies of `blends.py` and `value.py` come from `joined.py`: blends:NAME and value:NAME.

**The clock**: the day of all markets ends at 00:00 UTC, three or four hours after New York closed, because that is when the
candles end. The decision is made at 00:45 UTC, when the last funding is published and the coins' regime is known. The coins'
accounts trade at once. The others wait until New York has been open for 30 minutes (15:00 UTC in winter), when stocks, metals, oil
and currencies all trade in their main session; hours, holidays and summer time come from the exchange's own calendar. That is 14 hours
after the signal, the bench waited 24. On a day New York is closed they keep their positions.
"""
import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from types import SimpleNamespace
from urllib.parse import quote

if __name__ == "__main__":  # numpy reserves 28 MB for each thread; the children that compute get their own setting
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from ..backtest.strategies import STRATEGIES
from ..control import background
from ..paper.server import now_ms
from ..record.futures import MINUTE_MS, REST, request_json
from ..record.store import atomic_write
from . import markets, signals, turning, turns
from . import sectors as sec
from .classics import indicators, popular
from .deskrun import BATCH, DESK, Desk, _date, describe, lock, path_of
from .panel import DAY_MS, DailyPanel
from .turning import alarms, learned

log = logging.getLogger("pradolab.tradfi")


@dataclass(frozen=True)
class Pick:
    symbol: str
    market: str  # its column in the world
    kind: str  # the kinds share the risk in equal parts
    sign: int = 1  # -1: the contract is quoted the other way round
    scale: float = 1.0  # how many times as much as the market the contract moves


PICKS = (Pick("SPYUSDT", "US stocks", "stocks"), Pick("QQQUSDT", "Technology", "stocks"), Pick("IWMUSDT", "Small US stocks", "stocks"),
         Pick("EWJUSDT", "Japan", "stocks"), Pick("EWYUSDT", "South Korea", "stocks"), Pick("EWZUSDT", "Brazil", "stocks"),
         Pick("EWTUSDT", "Taiwan", "stocks"),
         Pick("TMFUSDT", "10-year bond", "bonds", scale=4.0),
         Pick("EURUSDUSDC", "EUR", "currencies"), Pick("GBPUSDUSDC", "GBP", "currencies"), Pick("USDJPYUSDC", "JPY", "currencies", -1),
         Pick("USDBRLUSDT", "BRL", "currencies", -1),
         Pick("XAUUSDT", "Gold", "commodities"), Pick("XAGUSDT", "Silver", "commodities"), Pick("XPTUSDT", "Platinum", "commodities"),
         Pick("XPDUSDT", "Palladium", "commodities"), Pick("COPPERUSDT", "Copper", "commodities"), Pick("BZUSDT", "Brent", "commodities"),
         Pick("NATGASUSDT", "Gas", "commodities"))
LISTED = 1_764_547_200_000  # 1 December 2025: no pick is older
JUMP = 0.4

RISK, GROSS = {"all": 2.25, "tradfi": 1.9, "coins": 1.8}, 2.0
YEAR, MONTHS2 = 252, 42  # open days
TARGET = {**dict.fromkeys(("trend12", "dma", "network", "crossbond"), "trend"),
          **dict.fromkeys(("hold", "month1", "forward", "highrate"), "bull")}
SINGLE = ("sma_cross", "ema_cross", "donchian", "zscore")  # of backtest/strategies.py; its others are in the classics
RULES = [(name, STRATEGIES[name].resolve()) for name in SINGLE] + [(name, params) for name, params, _ in indicators.GRID + popular.GRID]

START_MS = 45 * MINUTE_MS
OPEN_MS = 30 * MINUTE_MS  # after New York opens
RETRY_MS = 10 * MINUTE_MS
WEEK_MS, SATURDAY_MS = 7 * DAY_MS, 2 * DAY_MS + 360 * MINUTE_MS  # 1970 began on a Thursday; 06:00 UTC, after the reports of Friday
UNUSED_S = 30 * 86_400  # models and forecasts nobody read for so long are deleted
JOBS = 2
LOCK = "tradfi/runner.lock"


# --- the world -------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class World:
    m: markets.Markets
    high: np.ndarray  # [T x M] the day's high over its close; 1 where only closes are known
    low: np.ndarray
    picks: tuple  # what can be traded today


def candles(root, symbol: str, first: int, day: int, get=request_json) -> np.ndarray:
    """[n x 5] (the midnight that ends the day, high, low, close of the mark price, funding paid that day) from the day that ends
    after `first` to the one that ends at `day`. Kept in ROOT/tradfi/candles: a day is fetched once and never changes again."""
    path = os.path.join(root, "tradfi", "candles", f"{symbol}.npy")
    old = np.load(path) if os.path.exists(path) else np.empty((0, 5))
    if len(old) and old[0, 0] > first + DAY_MS and symbol not in {p.symbol for p in PICKS}:
        old = old[:0]  # a coin whose stored panel ends earlier than the one before did
    start = int(old[-1, 0]) if len(old) else first
    if start < day:
        page = get(f"{REST}/fapi/v1/markPriceKlines?symbol={quote(symbol)}&interval=1d&startTime={start}&endTime={day - 1}&limit=1500")
        new = np.array([(int(k[0]) + DAY_MS, float(k[2]), float(k[3]), float(k[4]), 0.0) for k in page]).reshape(-1, 5)
        after = start + MINUTE_MS  # a settlement is stamped some milliseconds after its hour; that of midnight ends the day before
        while True:
            page = get(f"{REST}/fapi/v1/fundingRate?symbol={quote(symbol)}&startTime={after}&endTime={day + MINUTE_MS - 1}&limit=1000")
            for x in page:
                new[new[:, 0] == ((int(x["fundingTime"]) - MINUTE_MS) // DAY_MS + 1) * DAY_MS, 4] += float(x["fundingRate"])
            if len(page) < 1000:
                break
            after = int(page[-1]["fundingTime"]) + 1
        old = np.vstack([old, new])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        atomic_write(path, lambda f: np.save(f, old))
    return old[old[:, 0] <= day]


def returns(x: np.ndarray, pick: Pick) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """([n] return less funding, high over close, low over close) of the market behind the candles `x`; the first return is NaN."""
    step, paid = x[1:, 3] / x[:-1, 3], x[1:, 4]
    r = step - 1 - paid if pick.sign > 0 else 1 / step - 1 + paid
    high, low = x[:, 1] / x[:, 3], x[:, 2] / x[:, 3]
    if pick.sign < 0:
        high, low = 1 / low, 1 / high
    return np.r_[np.nan, r] / pick.scale, 1 + (high - 1) / pick.scale, 1 + (low - 1) / pick.scale


def weekday(day) -> np.ndarray:
    return (np.asarray(day) // DAY_MS + 2) % 7 < 5  # as in markets._gold: day[t] ends the date before


def extend(m: markets.Markets, x: dict[str, np.ndarray], picks) -> World:
    """`m` with the candles `x[symbol]` of the picks after the last day of each market."""
    series, more = [], []
    for j, name in enumerate(m.name.tolist()):
        at = np.r_[np.argmax(np.isfinite(m.price[:, j])), np.flatnonzero(np.isfinite(m.r[:, j]))]
        series.append([name, str(m.kind[j]), m.day[at], m.r[at, j]])
    known = {s[0]: s for s in series}
    for pick in picks:
        c = x[pick.symbol]
        c = c if pick.kind == "coins" else _weekdays(c)
        r, high, low = returns(c, pick)
        day = c[:, 0].astype(np.int64)
        old = known.get(pick.market)
        new = np.flatnonzero(np.isfinite(r) & (day > old[2][-1])) if old else np.arange(len(day))
        if old:
            if len(new) and new[0] and day[new[0] - 1] > old[2][-1]:
                raise ValueError(f"{pick.symbol} begins after the last official day of {pick.market}")
            old[2], old[3] = np.r_[old[2], day[new]], np.r_[old[3], r[new]]
        else:
            series.append([pick.market, "new " + pick.kind, day, r])
        more.append((pick.market, day[new], high[new], low[new]))
    out = markets._panel([tuple(s) for s in series], m.day, m.curve)
    high, low = np.ones((2, *out.r.shape))
    names = out.name.tolist()
    for name, day, h, l in more:
        rows, j = np.searchsorted(out.day, day), names.index(name)
        high[rows, j], low[rows, j] = h, l
    return World(out, high, low, tuple(picks))


def _weekdays(c: np.ndarray) -> np.ndarray:
    """The weekday candles; what a weekend paid is paid on Monday, whose return covers it."""
    keep = weekday(c[:, 0])
    paid = np.r_[0.0, np.cumsum(c[:, 4])]
    at = np.flatnonzero(keep)
    out = c[at].copy()
    out[:, 4] = np.diff(np.r_[0.0, paid[at + 1]])
    return out


def world(root, day: int, get=request_json) -> World:
    """All markets up to the midnight `day`, whose candles must have ended."""
    from .today import _stored
    p = _stored(root, sec.load())
    m = markets.with_coins(markets.load(root), p)
    trading = {s["symbol"] for s in get(f"{REST}/fapi/v1/exchangeInfo")["symbols"] if s["status"] == "TRADING"}
    picks = PICKS + tuple(Pick(str(s), str(s), "coins") for s, k in zip(m.name, m.kind) if k == "coins")
    for gone in [q.symbol for q in picks if q.symbol not in trading]:
        log.warning("%s does not trade any more", gone)
    x = {}
    for q in [q for q in picks if q.symbol in trading]:
        x[q.symbol] = candles(root, q.symbol, int(p.day[-1]) - 5 * DAY_MS if q.kind == "coins" else LISTED, day, get)
        if not len(x[q.symbol]) or x[q.symbol][-1, 0] != day:
            raise ValueError(f"no candle of {q.symbol} for the day that ended at {_date(day)}")
        if q.kind != "coins" and (np.abs(np.diff(np.log(x[q.symbol][:, 3]))) > math.log1p(JUMP)).any():
            log.error("%s moved by more than %.0f%% in a day, a split? It is left out", q.symbol, 100 * JUMP)
            del x[q.symbol]
        time.sleep(0.2)  # the trade recorder shares this line
    return extend(m, x, [q for q in picks if q.symbol in x])


# --- what each method says after the last close -----------------------------------------------------------------------------------

METHODS = {"trend12": turns.Method(turns.trend12, "Moskowitz, Ooi & Pedersen 2012"),
           "hold": turns.Method(lambda c, r: np.ones(len(c)), "a constant long position")}


def methods() -> dict[str, turns.Method]:
    return METHODS | turning.methods()


@contextlib.contextmanager
def _swapped(module, **new):
    old = {k: getattr(module, k) for k in new}
    for k, v in new.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


def _name(*parts) -> str:
    h = hashlib.sha256()
    for a in parts:
        h.update(np.ascontiguousarray(a) if isinstance(a, np.ndarray) else repr(a).encode())
        h.update(repr((a.shape, a.dtype)).encode() if isinstance(a, np.ndarray) else b"")
    return h.hexdigest()[:32]


@contextlib.contextmanager
def quick(name: str, folder: str):
    """turning/learned.py works out what every model of the last decades said. Today only needs the model that is valid now:
    `pooled` skips the fits before it, `shu_ml`, which chooses its settings by the last five years, reads what the fits before
    it said from `folder`. The valid models are kept there too. Nothing is approximated: a file is found by the hash of
    all that went into it, so new data or new code make a new one."""
    import xgboost as xgb
    with open(learned.__file__, "rb") as f:
        code = hashlib.sha256(f.read()).hexdigest() + xgb.__version__
    fits, learn, forecasts, train = learned._fits, learned._learn, learned._forecasts, xgb.train

    def kept_learn(X, y, new, rounds=100, weight=None, **settings):
        path = os.path.join(folder, _name(code, X, y, weight, rounds, sorted(settings.items())) + ".ubj")

        def kept_train(params, data, n):
            if os.path.exists(path):
                os.utime(path)
                return xgb.Booster({"nthread": 2}, model_file=path)
            model = train(params, data, n)
            atomic_write(path, lambda f: f.write(model.save_raw("ubj")))
            return model
        with _swapped(xgb, train=kept_train):
            return learn(X, y, new, rounds, weight, **settings)

    def split_forecasts(F, X, r, day, at):
        a = at[-1]
        with _swapped(learned, _learn=kept_learn):
            out = forecasts(F, X, r, day, at[-1:])
        if len(at) > 1:
            path = os.path.join(folder, _name(code, F[:a], X[:a], r[:a], day[:a], at) + ".npy")
            if os.path.exists(path):
                os.utime(path)
                out[:a] = np.load(path)
            else:
                out[:a] = past = forecasts(F[:a], X[:a], r[:a], day[:a], at[:-1])
                atomic_write(path, lambda f: np.save(f, past))
        return out

    new = {"_forecasts": split_forecasts} if name.startswith("shu_ml") else {
        "_learn": kept_learn, "_fits": lambda day, months: fits(day, months)[-1:]}
    with _swapped(learned, **new):
        yield


def columns(m, keep) -> SimpleNamespace:
    return SimpleNamespace(name=m.name[keep], kind=m.kind[keep], day=m.day, r=m.r[:, keep], price=m.price[:, keep], curve=m.curve)


def says(m, name: str, wanted: list[str], folder: str) -> dict[str, tuple[float, bool]]:
    """{market: (the exposure after its last close, has the method ever said anything about it)} for the markets `wanted`."""
    method, fast = methods()[name], name in learned.METHODS
    if not method.whole or name in alarms.METHODS or name.startswith("shu_ml"):  # each market alone, but for these two in shu_ml
        m = columns(m, np.isin(m.name, wanted + ["US stocks", "5-year bond"]))
    with quick(name, folder) if fast else contextlib.nullcontext():
        x = dict(zip(m.name.tolist(), turns.exposures(m, method)))
    return {k: (float(x[k][-1]), bool(np.isfinite(x[k]).any())) for k in wanted}


def rule(w: World, name: str, params: dict, j: int) -> float:
    """The position (-1, 0, 1) of a simple rule in market j after its last close; NaN before its longest window is full."""
    rows, c = turns.closes_of(w.m, j)
    c = c[1:]
    high, low = c * w.high[rows, j], c * w.low[rows, j]
    if len(c) < max([31] + [v * (21 if k == "months" else 1) for k, v in params.items() if isinstance(v, int)]):  # 31: a volatility
        return math.nan
    if name in SINGLE:
        return float(STRATEGIES[name].fn(SimpleNamespace(close=c, high=high, low=low), **params).position[-1])
    one, yes = [x[:, None] for x in (c, high, low)], np.ones((len(c), 1), dtype=bool)
    p = DailyPanel(w.m.day[rows], [str(w.m.name[j])], [""], one[0], one[0], yes, np.zeros(yes.shape), yes, np.zeros(len(c), dtype=bool))
    ctx = {"r": np.r_[np.nan, c[1:] / c[:-1] - 1][:, None], "ohlcv": dict(zip(("close", "high", "low"), one))}
    fn = next(f for n, _, f in indicators.GRID + popular.GRID if n == name)
    x = fn(p, ctx, **params)[:, 0]
    return float(np.sign(x[np.isfinite(x)][-1]))  # a book of one market sized by its volatility: only the side counts. NaN: keep it


# --- from exposures to weights ---------------------------------------------------------------------------------------------------

def trends(c) -> float:
    """1 bullish, -1 bearish, 0 neutral: the signs of the last 252 and 42 open days; NaN before."""
    if len(c) <= YEAR:
        return math.nan
    slow, fast = np.sign(c[-1] / c[-1 - YEAR] - 1), np.sign(c[-1] / c[-1 - MONTHS2] - 1)
    return float(slow) if slow == fast else 0.0


def sizes(w: World) -> np.ndarray:
    """[P] what an exposure of 1 holds in each pick's market, as in turns.weekly; NaN before 31 days."""
    out, names = np.full(len(w.picks), np.nan), w.m.name.tolist()
    for i, pick in enumerate(w.picks):
        j = names.index(pick.market)
        rows = np.flatnonzero(np.isfinite(w.m.r[:, j]))
        if len(rows) > 30:
            r, day = w.m.r[rows, j], w.m.day[rows]
            per_year = len(rows) / (day[-1] - day[0]) * DAY_MS * 365.25
            out[i] = min(turns.TARGET / max(turns.volatility(r)[-1] * math.sqrt(per_year), 1e-9), turns.MOST)
    return out


def book(picks, x, size, on, risk: float) -> dict[str, float]:
    """{symbol: weight} of the exposures `x` [P], NaN for a market without a share; `on` [P] is False where the regime is wrong:
    that share stays empty."""
    kinds = np.array([p.kind for p in picks])
    speaks = np.isfinite(x) & np.isfinite(size)
    n = {k: np.sum(speaks & (kinds == k)) for k in set(kinds[speaks])}
    w = {p.symbol: risk / len(n) / n[p.kind] * x[i] * size[i] * p.sign / p.scale
         for i, p in enumerate(picks) if speaks[i] and on[i] and x[i]}
    gross = sum(map(abs, w.values()))
    return {s: float(v * min(1.0, GROSS / gross)) for s, v in w.items()}


def states(w: World, coin: float) -> np.ndarray:
    """[P] the regime of each pick's market."""
    names = w.m.name.tolist()
    return np.array([coin if p.kind == "coins" else trends(turns.closes_of(w.m, names.index(p.market))[1][1:]) for p in w.picks])


def accounts(w: World, said: dict, ruled: dict, coin: float) -> dict[str, dict]:
    """{account: {"about": for PUT /accounts, "weights", "state", "active"}}. `said[method]`: `says`; `ruled[rule]`: {market: position};
    `coin`: the regime of all coins, NaN if nobody knows: then the accounts that wait for one are left out where coins count."""
    coins = np.array([p.kind == "coins" for p in w.picks])
    state, size, found, out = states(w, coin), sizes(w), methods(), {}
    of = lambda x: np.array([x.get(p.market, math.nan) for p in w.picks])  # noqa: E731
    base = of({k: v for k, (v, _) in said["trend12"].items()})

    def put(where, name, x, target, about):
        part = {"all": np.ones(len(coins), dtype=bool), "tradfi": ~coins, "coins": coins}[where]
        for regime in (None, about["regime"]) if about["regime"] else (None,):
            if regime and part[coins].any() and math.isnan(coin):
                continue
            on = np.array([t is None or s in signals.REGIMES[t] for t, s in zip(target, state)]) if regime else np.ones(len(part), dtype=bool)
            out[f"{where}:{name}" + (f"@{regime}" if regime else "")] = {
                "about": about | {"regime": regime, "market": {"coins": "crypto"}.get(where, where), "every": "day"},
                "weights": book([p for p, k in zip(w.picks, part) if k], x[part], size[part], on[part], RISK[where]),
                "state": int(coin) if where == "coins" and math.isfinite(coin) else None,
                "active": bool((on & np.isfinite(x) & part).any())}

    for name, answer in said.items():
        own = of({k: v for k, (v, _) in answer.items()})
        x = np.where(np.isfinite(own), own * base if found[name].sizes else own, base)
        regime = TARGET.get(name)
        about = {"group": "turning", "strategy": name, "params": {}, "model": "xgboost" if name in learned.METHODS else "rule",
                 "regime": regime}
        for where in RISK:
            if where != "coins" or any(answer[p.market][1] for p, k in zip(w.picks, coins) if k):
                put(where, name, x, np.where(np.isfinite(own), regime, TARGET["trend12"]), about)
    for name, params in RULES:
        if name in ruled:
            regime = {"trend": "trend", "mean reversion": "neutral"}[STRATEGIES[name].family] if name in SINGLE else signals.target(name, params)
            put("tradfi", name, of(ruled[name]), [regime] * len(w.picks),
                {"group": "rules", "strategy": name, "params": params, "model": "rule", "regime": regime})
    return out


# --- the decision ----------------------------------------------------------------------------------------------------------------

def coin_state(root, day: int, now: int) -> float:
    """The regime deskrun.py found this morning; if it has not run, worked out here."""
    path = path_of(root, day)
    if os.path.exists(path):
        with np.load(path) as z:
            return float(z["state"])
    from .today import world as coins
    return float(signals.state(*coins(root, now))[-1])


def file_of(root, day: int) -> str:
    return os.path.join(root, "tradfi", "decisions", f"{_date(day)}.json")


def _work(m, name, wanted, folder):
    t0 = time.perf_counter()
    background()
    return says(m, name, wanted, folder), time.perf_counter() - t0


def _aside(fn, *a):
    background()
    return fn(*a)


def decide(root, now: int, w: World | None = None, coin: float | None = None, names=None, jobs: int = JOBS) -> str:
    """Work out all accounts for the day of `now` and write them; returns the file."""
    day, t0 = now - now % DAY_MS, time.perf_counter()
    w = w or world(root, day)
    if int(w.m.day[-1]) > day:
        raise ValueError(f"the world ends at {_date(w.m.day[-1])}, after {_date(day)}")
    folder, path = os.path.join(root, "tradfi", "models"), file_of(root, day)
    for f in (folder, os.path.dirname(path)):
        os.makedirs(f, exist_ok=True)
    said, ruled, failed, took = {}, {}, {}, {}
    wanted = [p.market for p in w.picks]
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "2"  # for the processes below
    with ProcessPoolExecutor(jobs) as pool:
        for name, job in [(k, pool.submit(_work, w.m, k, wanted, folder)) for k in names or methods()]:
            try:
                said[name], took[name] = job.result()
            except Exception as e:
                log.exception("%s failed, its accounts stay as they are", name)
                failed[name] = repr(e)
    if "trend12" not in said:
        raise RuntimeError(f"no yardstick: {failed.get('trend12')}")
    at = [(p.market, w.m.name.tolist().index(p.market)) for p in w.picks if p.kind != "coins"]
    for name, params in RULES:
        try:
            ruled[name] = {k: rule(w, name, params, j) for k, j in at}
        except Exception as e:
            log.exception("%s failed, its accounts stay as they are", name)
            failed[name] = repr(e)
    if coin is None:
        try:
            coin = coin_state(root, day, now)
        except Exception as e:
            log.exception("nobody knows the regime of the coins: the accounts that wait for one stay as they are")
            coin, failed["coins' regime"] = math.nan, repr(e)
    every = accounts(w, said, ruled, coin)
    if names is None:
        from . import joined  # it needs this module
        try:
            with ProcessPoolExecutor(1) as pool:
                every |= joined.accounts(root, w, coin, lambda *job: pool.submit(_aside, *job).result())
        except Exception as e:
            log.exception("the monthly strategies failed, their accounts stay as they are")
            failed["joined"] = repr(e)
    out = {"day": day, "accounts": every, "failed": failed, "seconds": took}
    atomic_write(path, lambda f: f.write(json.dumps(out).encode()))
    for e in os.scandir(folder):
        if e.stat().st_mtime < time.time() - UNUSED_S:
            os.remove(e.path)
    log.info("%s: %d accounts, %d failed, %.0f s", _date(day), len(out["accounts"]), len(failed), time.perf_counter() - t0)
    return path


# --- desk ------------------------------------------------------------------------------------------------------------------------

def liquid(calendar: dict, now: int) -> bool:
    """New York has been open for `OPEN_MS`, and metals, oil and currencies are in their main session. `calendar`: Binance's
    /fapi/v1/tradingSchedule."""
    def since(market):
        return max((s["startTime"] for s in calendar["marketSchedules"][market]["sessions"]
                    if s["type"] == "REGULAR" and s["startTime"] <= now < s["endTime"]), default=math.inf)
    return since("EQUITY") + OPEN_MS <= now and since("COMMODITY") <= now and since("FX") <= now


def send(desk: Desk, path: str, coins: bool) -> dict[str, int]:
    """Post the decisions of `path` for the accounts that hold only coins, or for all others; how many desk accepted."""
    with open(path, encoding="utf-8") as f:
        z = json.load(f)
    todo = {k: v for k, v in z["accounts"].items() if k.startswith("coins:") == coins}
    describe(desk, {name: a["about"] for name, a in todo.items()})
    of = lambda a: a.get("day", z["day"])  # a monthly strategy has a day of its own: desk knows it already on the days between  # noqa: E731
    rows = [{"account": k, "id": _date(of(a)), "decided_ms": of(a), "weights": a["weights"], "state": a["state"], "active": a["active"]}
            for k, a in todo.items()]
    count = dict.fromkeys(("accepted", "duplicate", "rejected"), 0)
    for i in range(0, len(rows), BATCH):
        got = desk.call("POST", "/targets", {"batch": rows[i:i + BATCH]})
        for k in count:
            count[k] += len(got[k])
        for r in got["rejected"]:
            log.error("desk rejected %s: %s", r["account"], r["error"])
    return count


def weekly(root, now: int) -> str:
    from . import joined
    with ProcessPoolExecutor(1) as pool:
        return pool.submit(_aside, joined.weekly, root, now).result()


class Runner:
    def __init__(self, root, desk: Desk, decide=decide, clock=now_ms, get=request_json, weekly=weekly):
        self.root, self.desk, self.decide, self.clock, self.get, self.weekly = root, desk, decide, clock, get, weekly
        self.wait, self.rest, self.sent, self.calendar, self.asked = 0, 0, {}, None, 0

    def open(self, now: int) -> bool:
        if now - self.asked > 60 * MINUTE_MS:
            self.calendar, self.asked = self.get(f"{REST}/fapi/v1/tradingSchedule"), now
        return liquid(self.calendar, now)

    def tick(self):
        now = self.clock()
        day = now - now % DAY_MS
        path = file_of(self.root, day)
        if not os.path.exists(path):
            if now < max(day + START_MS, self.wait):
                return
            try:
                self.decide(self.root, now)
            except Exception:
                self.wait = self.clock() + RETRY_MS
                log.exception("no decision for %s, next try in %d min", _date(day), RETRY_MS // MINUTE_MS)
                return
        for coins in (True, False):
            now = self.clock()  # deciding took a while
            if self.sent.get(coins) != day and now - now % DAY_MS == day and (coins or self.open(now)):
                count = send(self.desk, path, coins)
                self.sent[coins] = day
                log.info("sent %s, %s: %s", _date(day), "coins" if coins else "all others", count)
        self.files(self.clock())

    def files(self, now: int):
        """The week's official files, once after each Saturday 06:00 UTC and never near the decision at midnight."""
        saturday = (now - SATURDAY_MS) // WEEK_MS * WEEK_MS + SATURDAY_MS
        path = os.path.join(self.root, "tradfi", "weekly", f"{_date(saturday)}.txt")
        if os.path.exists(path) or now < self.rest or not 6 <= now % DAY_MS // (60 * MINUTE_MS) < 22:
            return
        try:
            text = self.weekly(self.root, now)
        except Exception:
            self.rest = now + 60 * MINUTE_MS
            return log.exception("no official files, next try in an hour")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        atomic_write(path, lambda f: f.write(text.encode()))
        log.info("the week's official files: %s", text)


def run(root, desk: Desk, once: bool = False) -> int:
    held = lock(root, LOCK)
    if held is None:
        log.error("another tradfi is already running on %s, exiting", root)
        return 1
    with held:
        r = Runner(root, desk)
        try:
            while True:
                try:
                    r.tick()
                except Exception as e:
                    log.error("tick failed, next try in a minute: %r", e)
                    if once:
                        return 1
                if once:
                    return 0
                time.sleep(60 - (time.time() - 5) % 60)
        except KeyboardInterrupt:
            return 0


def status(root, desk: Desk):
    held = lock(root, LOCK)
    if held:
        held.close()
    print("runner: " + ("NOT running" if held else "running"))
    m = markets.load(root)
    last = {k: max(int(m.day[np.flatnonzero(np.isfinite(m.r[:, j]))[-1]]) for j in np.flatnonzero(m.kind == k)) for k in dict.fromkeys(m.kind.tolist())}
    print("official files end: " + ", ".join(f"{k} {_date(v)}" for k, v in last.items()))
    folder = os.path.join(root, "tradfi", "decisions")
    files = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    files = [f for f in files if f.endswith(".json")]
    if not files:
        return print("no decision yet")
    with open(os.path.join(folder, files[-1]), encoding="utf-8") as f:
        z = json.load(f)
    print(f"last decision: {files[-1][:-5]}, {len(z['accounts'])} accounts, {sum(z['seconds'].values()):.0f} s of work, {len(z['failed'])} failed")
    for name, error in z["failed"].items():
        print(f"  {name}: {error}")
    try:
        rows = {r["name"]: r for r in desk.call("GET", "/accounts")}
    except (OSError, RuntimeError) as e:
        return print(f"desk: no answer from {desk.url} ({e})")
    mine = [rows[k] for k in z["accounts"] if k in rows]
    print(f"desk: {len(mine)} of {len(z['accounts'])} accounts, {sum(r['decided_ms'] == z['accounts'][r['name']].get('day', z['day']) for r in mine)} on this decision")


def main():
    ap = argparse.ArgumentParser(prog="pradolab.xs.tradfi")
    ap.add_argument("cmd", choices=("run", "once", "status"))
    ap.add_argument("--root", required=True)
    ap.add_argument("--desk", default=DESK)
    ap.add_argument("--log-file")
    args = ap.parse_args()
    if args.cmd == "status":
        return status(args.root, Desk(args.desk))
    handlers = [logging.StreamHandler()] if sys.stderr is not None else []  # None under pythonw.exe
    if args.log_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_file)), exist_ok=True)
        handlers.append(RotatingFileHandler(args.log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    background()
    return run(args.root, Desk(args.desk), args.cmd == "once")


if __name__ == "__main__":
    sys.exit(main())
