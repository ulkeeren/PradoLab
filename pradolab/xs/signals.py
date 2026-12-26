"""Every daily signal on coins as one list, for the paper accounts of `deskrun.py` (TG-80).

`catalogue()` gives the trials of the daily lab: `strategies`, `classics` (with the Fed cycle), `positioning`, `alloc`, the daily
modules of `learned`, and of `learned/combos` one model for all days (`one`) next to one model per regime (`separate`), boosted and
linear. The hourly, session, news and release rules are not daily and not here.

A signal with a target regime gets two accounts: NAME, always on, and NAME@target, which holds the same book only while the
detector says so (`gate`). The difference between the two is what the regime is worth live.

Targets were frozen on 2026-12-26, before the first live decision (card TG-80), by what a rule does and not by how it did:
- a rule that can only be long needs a rising market whatever its signal is: `bull`; one that can only be short: `bear`. This side
  comes before the kind of rule.
- following a move (trend, breakout, time-series momentum): `trend`, bullish or bearish.
- betting against a move (mean reversion, contrarian, pairs): `neutral`.
- one coin against another, carry, calendar, volatility management, mixtures of these, rules that switch by themselves, and
  models that choose their own side: none.
"""
import functools
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import alloc, lab, phases, positioning, strategies
from .classics import calendar
from .classics.anomalies import held
from .classics.phased import _by_state

DETECTOR = "market"  # phases.detect: Bitcoin's stage and the breadth of the coins agree
REGIMES = {"trend": (1, -1), "neutral": (0,), "bull": (1,), "bear": (-1,)}
NAME_MAX = 80  # engine/desk/PROTOCOL.md

# The families with a target; every other one has none, for the reason above.
TARGET = {
    # following a move
    **dict.fromkeys((
        "tsmom", "ewmac", "breakout", "clenow_core", "clenow_plunger", "turtle", "wilder_adx", "bollinger_squeeze", "kaufman_kama",
        "appel_macd", "supertrend", "parabolic_sar", "ichimoku", "golden_cross", "cci", "aroon", "chow_df", "cusum", "entropy_trend",
        "ehlers_trendline", "ssa", "hp_trend", "narrow_range", "heikin_ashi", "keltner", "structure", "two_speed",
        "order_block", "fair_value_gap",  # wait for a pullback, then enter WITH the break
        "volatility_exit", "losing_exit",  # an 80-day trend rule that steps out at times
        "abnormal_drift", "taker_flow",  # yesterday's jump, or yesterday's buying, goes on
        "funding_guard",  # tsmom without the crowded side
    ), "trend"),
    # against a move
    **dict.fromkeys((
        "reversal", "residual_mr", "contrarian", "halflife", "distance", "kalman", "johansen", "simulated", "wilder_rsi",
        "connors_rsi2", "bollinger_revert", "stochastic", "candles", "oi_flush",
        "liquidity_sweep",  # fades a breakout that failed
        "crowding",  # against the small accounts
    ), "neutral"),
    # long only
    **dict.fromkeys((
        "clenow_rank", "faber_sma10", "donchian_ensemble", "crash_rebound", "eg", "ftl", "ons", "anticor", "pamr", "olmar", "kelly",
        *(family for family, _, _ in alloc.GRID)), "bull"),
}
# Families whose parameters decide what they are.
BY_PARAMS = {
    "alpha101": lambda a: "neutral" if a["alpha"] in (12, 19, 31, 35) else None,  # reversals; the others rank coins otherwise
    "sadf": lambda a: "trend" if a["mode"] == "ride" else "neutral",
    "carver_rule": lambda a: {"assettrend": "trend", "normmom": "trend", "accel": "trend", "mrinasset": "neutral"}.get(a["rule"]),
    "noise": lambda a: "trend" if a["pick"] == "trend" else None,  # "switch" goes from trend to reversion by itself
    "funding_extreme": lambda a: "trend" if a["side"] == 1 else "neutral",  # with the crowd, or against it
    "quadrants": lambda a: "trend" if a["oi"] == "up" else "neutral",  # with the price, or against it
    # the model only sizes or vetoes a rule: what counts is the rule
    "meta": lambda a: "neutral" if a["primary"] == "reversal" else "trend",
    "guard": lambda a: None if a["rule"] == "xsmom" else "trend",
}
MODEL = {**dict.fromkeys(("boost", "xgb", "forest", "monotone", "pairwise", "ndcg", "classifier"), "xgboost"),
         **dict.fromkeys(("line", "har"), "linear"), "ridge": "ridge", "logistic": "logistic", "ensemble": "ensemble"}
LEARNED = ("rank", "context", "meta", "regime", "risk", "stack")


@dataclass(frozen=True)
class Signal:
    name: str  # stable: it is the name of the account
    group: str  # the module it comes from
    strategy: str
    params: dict
    fn: Callable  # (p, ctx, **params) -> weights [T x N], decided at day[t]; a row of NaN trades nothing
    model: str = "rule"
    target: str | None = None
    every: str = "day"
    whole: bool = False  # today's book depends on the forecasts of all past days, not only of the last weeks

    def accounts(self) -> dict[str, str | None]:
        """{account: the regime it waits for}"""
        return {self.name: None} | ({f"{self.name}@{self.target}": self.target} if self.target else {})


def target(family: str, params: dict) -> str | None:
    return BY_PARAMS[family](params) if family in BY_PARAMS else TARGET.get(family)


def _signal(group: str, family: str, params: dict, fn) -> Signal:
    name = family + (":" + ",".join(f"{k}={v}" for k, v in params.items()) if params else "")
    kind = next((MODEL[params[k]] for k in ("model", "by") if group.startswith("learned") and params.get(k) in MODEL), "rule")
    whole = group.startswith("learned") and bool(params.get("buffer") or (family == "trend_vol" and params["by"] != "ewma"))
    return Signal(name, group, family, params, fn, kind, target(family, params), whole=whole)


# --- models with inputs from elsewhere -----------------------------------------------------------------------------------

def _fresh(block: str, X):
    """A block without a number today: the model would still answer, as a copy of the trial without the block."""
    if X is None or not np.isfinite(X[-1]).any():
        raise LookupError(f"no data today for the inputs {block!r}")


def _context(p, ctx, model: str, add: str) -> np.ndarray:
    from .learned import context
    for block in context.BLOCKS if add == "all" else [add] * (add != "none"):
        _fresh(block, (context.table(p, ctx, block) or (None,))[0])
    return context.book(p, ctx, model, add)


def _linear(how: str):
    """`combos.regimes.fit` with the line of `core.ridge` in place of the trees."""
    from .learned import core
    from .learned.combos.regimes import MIN_ROWS

    def train(X, y, day):
        s, X = X[:, -1], X[:, :-1]
        if how == "one":
            one = core.ridge()(X, y, day)
            return lambda q: one(q[:, :-1])
        rows = {k: s == k for k in np.unique(s[np.isfinite(s)])}
        models = {k: core.ridge()(X[own], y[own], day[own]) for k, own in rows.items() if own.sum() >= MIN_ROWS}

        def predict(q):
            out = np.full(len(q), np.nan)
            for k, m in models.items():
                if (own := q[:, -1] == k).any():
                    out[own] = m(q[own, :-1])
            return out
        return predict
    return train


def combo(p, ctx, inputs: str, ask: str, days: int, how: str, model: str) -> np.ndarray:
    """The book behind the trial `combos.regimes.trial`, which itself returns results."""
    from .learned import context, core
    from .learned.combos import daily, regimes
    X, at = daily.table(p, ctx, ask == "which", skip=("world",))
    for block in regimes.INPUTS[inputs]:
        _fresh(block, X[:, :, at[block]])
    by = DETECTOR if how == "separate" else None
    if model == "xgb":
        return daily.book(p, ctx, regimes.forecast(p, ctx, inputs, ask, days, how, by), ask, days)
    col, mask = context.slots(p)
    s = np.full(mask.shape, np.nan) if by is None else regimes.state(p, ctx, by)
    X = np.concatenate([X[:, :, [i for name in regimes.INPUTS[inputs] for i in at[name]]], s[:, :, None].astype(np.float32)], axis=2)
    s = core.walk_forward(X, daily.target(p, ctx, ask, days), mask, days, _linear(how), every=daily.EVERY)
    score = np.full(p.close.shape, np.nan)
    t, k = np.nonzero(mask)
    score[t, col[t, k]] = s[t, k]
    return daily.book(p, ctx, score, ask, days)


COMBOS = [("combo", {"inputs": i, "ask": a, "days": d, "how": h, "model": m}, combo) for i in ("coin", "all")
          for a in ("which", "direction") for d in (1, 7, 28) for h in ("one", "separate") for m in ("xgb", "ridge")]


@functools.cache
def catalogue() -> tuple[Signal, ...]:
    from importlib import import_module

    from . import classics
    grids = {"strategies": strategies.GRID, **{m: import_module(f"{classics.__name__}.{m}").GRID for m in classics.modules()},
             "fomc": calendar.FOMC, "positioning": positioning.GRID, "alloc": alloc.GRID,
             **{f"learned.{m}": import_module(f"{__package__}.learned.{m}").GRID for m in LEARNED}, "learned.combos": COMBOS}
    grids["learned.context"] = [(family, params, _context) for family, params, _ in grids["learned.context"]]
    return tuple(_signal(group, *trial) for group, grid in grids.items() for trial in grid)


# --- from a history of weights to what an account does today ---------------------------------------------------------------

def state(p, ctx) -> np.ndarray:
    """[T] 1 bullish, 0 neutral, -1 bearish, NaN not known."""
    return phases.detect(p, ctx, DETECTOR)


def gate(p, state, w, target: str) -> np.ndarray:
    """[T x N] the signal's own book while the regime is `target`, else flat, also while nobody knows the regime. The day it
    switches on, the book is entered as it stands, also if the rule itself would only hold that day (phased._by_state)."""
    on = np.where(np.isnan(state), np.nan, np.isin(state, REGIMES[target]))
    return _by_state(p, on, {1.0: w, 0.0: np.zeros(w.shape)})


def today(p, ctx, w) -> tuple[np.ndarray, np.ndarray]:
    """(row, standing), [N] each: what an account that followed the signal yesterday trades to now, all NaN if nothing; and
    the book as it stands, for an account that did not (a new one, or after days without a decision)."""
    from .learned.meta import held as drifted
    row = np.asarray(w[-1], dtype=float)
    if not np.isnan(row).all():
        row = np.nan_to_num(row) * p.universe[-1]
    else:
        book = drifted(p, ctx, w)
        if (book[-2] != 0)[~p.universe[-1]].any():  # lab.evaluate closes a coin that leaves the universe also on a day of rest
            row = book[-1]
    return row.copy(), held(p, w)[-1].copy()  # a view would keep the whole history in memory
