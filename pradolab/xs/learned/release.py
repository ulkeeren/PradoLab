"""One model over all US releases: what will the liquid coins do in the hour after the number is known? (TG-67)

A row is one coin on one release (`xs/release.py`: BTC, ETH and that day's eight next largest coins; FOMC, CPI, payrolls,
PCE and GDP since 2020). The coins of one release are nearly one observation, so time is counted in releases: the model is
refitted every EVERY releases on all complete ones before, first after FIRST of them (`core.walk_forward` with releases as
rows; the shortest gap between two releases is 5.5 hours and an outcome is complete after one, so nothing has to be purged).

- Inputs: what the number said (surprise and z-score per series, their joint score, whether headline and core agree, the Fed's
  rate change), the kind of release, hours since the last one, the coin's return and volatility over the last hour, day and
  month, its funding, BTC's and ETH's open interest and long/short ratios, and the reaction up to the decision: the coin's and
  BTC's move, the takers' net buying and the value traded against the coin's usual.
- Target: the coin's return from our entry to 60 minutes later, funding paid. The side is the sign of the forecast, taken only if
  its size exceeds a round trip's fees and slippage; every coin of a release gets an equal share, so gross is 1 at most.
- `number=False` leaves out what the number said: the difference between the two is what knowing it is worth.
- `ridge` is the linear twin. Settings are core's, fixed before the first run.
"""
import numpy as np

from ...macro.expect import HAWKISH
from .. import release
from . import core

FIRST, EVERY = 60, 12  # releases: about a year, and a quarter
HOLD = 60
PAIRS = (("cpi_mm", "core_cpi_mm"), ("pce_mm", "core_pce_mm"))
KINDS = ("FOMC", "CPI", "NFP", "PCE", "GDP")
MONTH = ("ret_30", "vol_30", "funding_1", "funding_7")  # of core.coin_features, known at the midnight before


def number_features(e: dict, seen=HAWKISH) -> dict[str, float]:
    """What one release said, from its row of expect.joint."""
    z = {k: e["z"].get(k, np.nan) for k in seen}
    agree = [np.sign(z[a]) * np.sign(z[b]) for a, b in PAIRS]
    return {**{f"z_{k}": v for k, v in z.items()}, **{f"surprise_{k}": e["surprise"].get(k, np.nan) for k in seen},
            "score": e["score"], "agree": agree[0] if np.isfinite(agree[0]) else agree[1],
            "rate_change": np.nan if e["rate_change"] is None else e["rate_change"]}


def matrix(x, p, ctx, lag: int, number: bool = True) -> tuple[np.ndarray, list[str]]:
    """([releases x coins x features] float32, names), all known `lag` seconds after each release."""
    r, n = x.coins.shape
    said = [number_features(e) for e in x.info] if number else [{}] * r
    f = {k: np.array([s[k] for s in said]) for k in said[0]}
    f |= {f"is_{k}": np.array([k in e["kinds"] for e in x.info], dtype=float) for k in KINDS}
    f["hours_since"] = np.r_[np.nan, np.diff(x.ts) / 3.6e6]
    for j, s in enumerate(("btc", "eth")):
        f |= {f"{s}_{k}": x.crowd[:, j, i] for i, k in enumerate(("oi_day", "crowd_all", "crowd_top"))}
    f = {k: np.repeat(v[:, None], n, axis=1) for k, v in f.items()}
    f |= {k: x.past[:, :, i] for i, k in enumerate(("ret_hour", "vol_hour", "ret_day", "vol_day"))}
    coin, col = core.coin_features(p, ctx), {s: j for j, s in enumerate(p.symbols)}
    at = np.array([[col.get(s, -1) for s in row] for row in x.coins])
    f |= {k: np.where(at >= 0, coin[k][x.row[:, None], at], np.nan) for k in MONTH}
    move, i = x.move(lag), release.LAGS.index(lag)
    usual = np.where(at >= 0, np.exp(coin["volume_30"][x.row[:, None], at]), np.nan) * lag / 86_400
    with np.errstate(divide="ignore", invalid="ignore"):
        f |= {"move": move, "btc_move": np.repeat(move[:, :1], n, axis=1), "flow": x.flow[:, :, i, 0],
              "burst": np.log(x.flow[:, :, i, 1] / usual)}
    X = np.stack(list(f.values()), axis=2).astype(np.float32)
    return np.where(np.isfinite(X), X, np.nan), list(f)


def decide(forecast: float, cost: float) -> int:
    """The side of one coin: with the forecast if it is larger than the round trip's cost. Pure, for the live trader too."""
    return int(np.sign(forecast)) if abs(forecast) > cost else 0


def forecasts(p, ctx, model: str, lag: int, number: bool) -> np.ndarray:
    """[releases x coins] out-of-sample forecasts; also keeps (forecast, outcome) in ctx for the report."""
    key = ("release_forecast", model, lag, number)
    if key not in ctx:
        x = release.data(p, ctx)
        t = x.trip(lag, HOLD)
        y = np.where(x.coins != "", t["ret"] - t["funding"], np.nan)
        X, _ = matrix(x, p, ctx, lag, number)
        fit = {"xgb": core.booster, "ridge": core.ridge}[model]()
        ctx[key] = core.walk_forward(X, y, x.coins != "", 0, fit, first=FIRST, every=EVERY), y
    return ctx[key][0]


def trade(p, ctx, model: str, lag: int, number: bool) -> dict:
    if not {"root", "release"} & ctx.keys():  # the shared look-ahead test has daily data only: test_learned_release.py does it
        return {}
    guess, cost = forecasts(p, ctx, model, lag, number), ctx["cost"]
    x = release.data(p, ctx)
    round_trip = 2 * (cost.get("fee_bps", 5.0) + cost.get("slippage_bps", 2.0)) / 1e4
    side = np.array([[decide(g, round_trip) for g in row] for row in guess])
    return release.evaluate(p, ctx, side / np.maximum((x.coins != "").sum(axis=1, keepdims=True), 1), lag, HOLD, **cost)


GRID = [("release_ml", {"model": model, "lag": lag, "number": number}, trade)
        for lag, number in ((60, True), (60, False), (5, True)) for model in ("xgb", "ridge")]
