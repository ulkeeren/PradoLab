"""One book from nine slow signals: how Grinold, Kahn, Garleanu and Pedersen add forecasts up.

Sources, all free:
- Ronald Kahn, "The Future of Investment Management" (CFA Institute Research Foundation 2018), pp. 46-52,
  https://rpc.cfainstitute.org/-/media/documents/book/rf-publication/2018/future-of-investment-management-kahn.pdf
- Nicolae Garleanu and Lasse Heje Pedersen, "Dynamic Trading with Predictable Returns and Transaction Costs" (draft of
  March 2009, Journal of Finance 2013), https://web-docs.stern.nyu.edu/volatility/docs/Lasse.pdf

The signals. One per mechanism of our catalogue (`strategies`, `factors`, `anomalies`) that gives every coin a score,
looks back a week at least and a year at most (so most coins have it). Inside a mechanism its plainest form is taken:
momentum with the window `anomalies` uses, reversal with the longest of its three. None was picked by how its trial did:
    momentum (28 days without the last), reversal (7), carry (minus the mean funding of 30 days), idiosyncratic
    volatility (30, calm is good), skewness (30, low is good), nearness to the 52-week high, illiquidity (Amihud, 365),
    abnormal turnover (30 days against 365, low is good), order flow (takers' share of 7 days).
Value is out, it needs a price 1 to 3 years old; betas and MAX are the same bets as volatility and skewness; the
lead-lag rules are fast or score a sector. The definitions are the catalogue's (80% of a window must be there), with two
changes that a score needs and a ranking does not. A signal measured as a return (momentum, reversal, carry, the way to
the high) is divided by the coin's volatility, because `alphas.book` multiplies by it. Volatility, illiquidity and
turnover enter as logs: same order, but one outlier does not own the day. Then as in `alphas`: standardised over the
universe each day, trimmed at 3, days of a data hole cut out, a score that is missing counts as 0.

The rules (`how`), each one the former plus one idea, all sized by `alphas.book` (dollar-neutral, gross 1):
- `ic`: the weight of a signal is its information coefficient, the mean correlation of its scores with what followed,
  over all days whose outcome is known (60 at least). Each signal is judged alone.
- `cov`: Kahn's eq. 4.13, E{a|g} = Cov{a, g} Var^-1{g} (g - E{g}), for all signals together: weights = C^-1 IC, with C
  the mean daily correlation between the scores so far. Two signals that say the same then share one weight. C is not
  shrunk: it has 36 numbers, measured on 60 days x dozens of coins at least, and any amount would be a guess.
- `slow`: Garleanu & Pedersen's eqs. 13 and 18. Each day the book moves only the share k of the way to its target. In
  the target signal i, which loses the share d_i of itself a day, counts 1 / (1 + d_i (1 - k) / k) as much: what fades
  before the book has got there is not worth going for. d_i = 1 - persistence, the slope of the scores on yesterday's.

The IC horizon is the time the signal's own rule in the catalogue holds a book: 1 day for reversal, 30 for the monthly
factors, 7 for the others. IC / sqrt(days) makes it a daily one (the return grows with time, its risk with the root).
What followed is what a position earns, the return minus the funding it pays, or carry would be judged without its pay.

The speed k from our costs. In the paper k follows from a trading cost that grows with the square of the trade over the
risk aversion, c, as the root of c k^2 + k = 1 (eq. 15 without discounting). Ours is linear, 7 bps of every dollar, so
there is no c. But k is the only thing the cost decides, so we can ask directly which k earns the most per unit of
risk after our cost. Take their assumptions: a score is what is left of yesterday's plus news, coins' risks are
independent. Measure positions in risk (dollars x daily volatility) and let v_i be weight i after its shrinkage
b_i = k / (1 - (1 - k)(1 - d_i)), which is the factor above. A book that has followed the rule for long then has, per
coin and day, with z_i = v_i (C v)_i:
    expected gain        G  = sum z_i
    variance             V  = (2 sum z_i b_i - k G) / (2 - k)
    mean square trade    D2 = k^2 (G + V - 2 sum z_i b_i (1 - d_i))
and pays 7 bps x mean(1 / daily volatility) x E|trade|, where E|trade| = sqrt(2 D2 / pi) for a normal one. k is the one
that makes (G - cost) / sqrt(V) largest: every whole percent from 1 to 100 is compared, each day anew with that day's
estimates. No number in it is tuned; with their quadratic cost in place of ours the same three lines give back their k
(tests). Putting the Sharpe ratio where they have return - risk aversion x variance is ours: our gross is fixed at 1, so
there is no risk aversion to put in.

Deviations. (1) The target always has gross 1; theirs is also smaller while the signals are weak. The book held is
smaller than 1 when its targets disagree. (2) Total, not residual volatility, and the ICs
are taken as true although noise makes the sum of their squares too large: both overstate the gain, so k is rather too
high. (3) The IC of a 30-day horizon already contains some decay, so `slow` shrinks a fading monthly signal a little
twice; and a sum over n days fades in a straight line, not by the same share every day. (4) Between trades the book
drifts with prices, and a coin that leaves the universe is closed at once.
"""
import numpy as np

from .. import lab
from ..strategies import _past, ewma_vol
from .alphas import TRIM, book, delay, ic, past_ic, persistence, so_far, windows
from .factors import _mean, _sd_corr

HORIZON = {"momentum": 7, "reversal": 1, "carry": 30, "ivol": 30, "skewness": 7, "high52": 7, "illiquidity": 30,
           "turnover": 7, "order_flow": 7}


def signals(close, paid, x, r, market, vol) -> dict:
    """The raw signals [T x N], larger = better. `paid`: the funding a long paid over the day that ended at each row."""
    logc = np.log(close)
    sd, _, corr = _sd_corr(r, market, 30)
    top = windows(np.where(np.isfinite(logc), logc, -np.inf), 365).max(axis=-1)
    coins = x["volume"] / x["close"]
    return {"momentum": _past(logc, 28, 1) / vol,
            "reversal": -_past(logc, 7) / vol,
            "carry": -_mean(paid, 30) / vol,
            "ivol": -np.log(sd * np.sqrt(np.where(corr ** 2 < 1 - 1e-9, 1 - corr ** 2, np.nan))),  # none for BTC itself
            "skewness": -_mean(r ** 3, 30) / _mean(r ** 2, 30) ** 1.5,
            "high52": np.where(np.isfinite(_mean(logc, 365)), logc - top, np.nan) / vol,
            "illiquidity": np.log(_mean(np.abs(r) / x["volume"], 365)),
            "turnover": np.log(_mean(coins, 365) / _mean(coins, 30)),
            "order_flow": _mean(x["taker_buy"], 7) / _mean(x["volume"], 7)}


def _data(p, ctx) -> dict:
    """Scores and what is known about them at each row, computed once, without the hole days."""
    if "blend" not in ctx:
        live = ~p.hole
        close, mask, r = p.close[live], p.universe[live], ctx["r"][live]
        vol = ewma_vol(ctx["r"])[live]
        paid = np.where(np.isfinite(delay(close, 1)), delay(p.funding[live], 1), np.nan)
        x = {f: v[live] for f, v in ctx["ohlcv"].items()}
        raw = signals(close, paid, x, r, ctx["market"][live], vol)
        s = [np.clip(lab.xs_zscore(raw[k], mask), -TRIM, TRIM) for k in HORIZON]
        ics = np.column_stack([past_ic(v, r - np.nan_to_num(paid), vol, h) / np.sqrt(h)
                               for v, h in zip(s, HORIZON.values())])
        corr = np.tile(np.eye(len(s)), (len(r), 1, 1))
        for i in range(len(s)):
            for j in range(i):  # a signal without an IC yet has weight 0 and must not hedge the others
                corr[:, i, j] = corr[:, j, i] = so_far(ic(s[i], s[j])) * (ics[:, i] != 0) * (ics[:, j] != 0)
        ok = mask & (vol > 0)
        per_risk = np.where(ok, np.sqrt(lab.YEAR) / vol, 0.0).sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
        bps = sum({"fee_bps": 5.0, "slippage_bps": 2.0, **ctx.get("cost", {})}.values())
        ctx["blend"] = {"live": live, "mask": mask, "r": np.nan_to_num(r), "vol": vol, "score": s, "ic": ics,
                        "corr": corr, "left": np.nan_to_num(np.column_stack([persistence(v) for v in s])),
                        "cost": bps / 1e4 * per_risk}
    return ctx["blend"]


def shrinkage(rate, left):
    """What a signal counts for a book that moves `rate` of the way a day when `left` of it is left after a day."""
    return rate / (1 - (1 - rate) * left)


def moments(weight, corr, left, rate: float):
    """[T] G, V and D2 of the module doc: weight, left [T x K], corr [T x K x K]."""
    b = shrinkage(rate, left)
    v = weight * b
    z = v * np.einsum("tkl,tl->tk", corr, v)
    gain = z.sum(axis=1)
    var = (2 * (z * b).sum(axis=1) - rate * gain) / (2 - rate)
    return gain, var, rate ** 2 * (gain + var - 2 * (z * b * left).sum(axis=1))


def speed(weight, corr, left, cost) -> np.ndarray:
    """[T] the share of the way to trade a day: the best expected Sharpe ratio after a linear `cost` [T]."""
    best, out = np.full(len(weight), -np.inf), np.ones(len(weight))
    for rate in np.arange(100, 0, -1) / 100:
        gain, var, trade2 = moments(weight, corr, left, rate)
        sharpe = np.nan_to_num((gain - cost * np.sqrt(2 / np.pi * trade2)) / np.sqrt(var), nan=-np.inf)
        best, out = np.maximum(best, sharpe), np.where(sharpe > best, rate, out)
    return out


def walk(target, rate, r, mask) -> np.ndarray:
    """Move `rate` of the way from yesterday's book, as prices left it, to the target; close what left the universe."""
    held, out = np.zeros(target.shape[1]), np.zeros(target.shape)
    for t in range(len(target)):
        held = held * (1 + r[t]) / (1 + held @ r[t]) * mask[t]
        out[t] = held = held + rate[t] * (target[t] - held)
    return out


def blend(p, ctx, how: str) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        d = _data(p, ctx)
        weight = d["ic"]
        if how != "ic":
            weight = np.linalg.solve(d["corr"], weight[:, :, None])[:, :, 0]
        if how == "slow":
            rate = speed(weight, d["corr"], d["left"], d["cost"])
            weight = weight * shrinkage(rate[:, None], d["left"])
        total = sum(a[:, None] * np.nan_to_num(s) for a, s in zip(weight.T, d["score"]))
        total[~np.any([np.isfinite(s) for s in d["score"]], axis=0)] = np.nan
        target = book(total, d["vol"], d["mask"])
    w = np.full(p.close.shape, np.nan)
    w[d["live"]] = walk(target, rate, d["r"], d["mask"]) if how == "slow" else target
    return w


GRID = [("blend", {"how": h}, blend) for h in ("ic", "cov", "slow")]
