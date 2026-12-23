"""Online portfolio selection: every day split all the money over a fixed list of coins, long only, learning as it goes.

The survey is Li & Hoi, "Online Portfolio Selection: A Survey" (ACM Computing Surveys 2014); formulas and defaults
were checked against it and against the authors' OLPS toolbox. x[t] is the vector of price relatives, close / close
before, and b the portfolio: weights >= 0 that add up to 1, 1/N on the first day. b @ x is the day's growth.

Follow the winner (they promise to end close to the best fixed mix in hindsight, whatever prices do, before costs):
- `eg`: Helmbold, Schapire, Singer & Warmuth, "On-Line Portfolio Selection Using Multiplicative Updates" (1998).
  Exponentiated gradient: b_i is multiplied by exp(eta x_i / (b @ x)), eta = 0.05. That small, it stays close to 1/N
  rebalanced daily, so it is also the yardstick for the others.
- `ftl`: follow the leader (Gaivoronski & Stella 2000, successive constant rebalanced portfolios). Hold the constant
  mix that would have grown most so far.
- `ons`: Agarwal, Hazan, Kale & Schapire, "Algorithms for Portfolio Management based on the Newton Method" (2006). The
  same through second-order steps on log(b @ x), projected on the simplex in the norm of the summed curvature. beta =
  1, delta = 1/8 and no uniform mixing, as in the paper's experiments. Mind that delta: with the 1 of its theorem the
  rule leans to the coins that grew, with 1/8 the curvature outweighs the gradient and it leans to those that fell
  (min b A b - 2 delta b g is then lower for a b that grew less; see the test).
Follow the loser (they bet that coins which fell against the others come back):
- `anticor`: Borodin, El-Yaniv & Gogan, "Can We Learn to Beat the Best Stock" (JAIR 2004). Take two windows of w days
  in a row. Money goes from coin i to coin j if i did at least as well in the second and i's first window correlates
  positively with j's second; more of it if either is anti-correlated with itself. As in the paper, equal money is
  started on every w from 2 to W = 30 and left alone.
- `pamr`: Li, Zhao, Hoi & Gopalkrishnan, "PAMR: Passive Aggressive Mean Reversion" (2012). If the day's growth was
  above eps = 0.5 (practically always), move b just far enough against the day's moves that it would have been eps.
  No mix gets there, so most or all of the money goes to the day's worst coin.
- `olmar`: Li & Hoi, "On-Line Portfolio Selection with Moving Average Reversion" (2012). Expect every price to go back
  to its average of the last w = 5 days, and move b just far enough that the expected growth is eps = 10. Again
  out of reach: most or all of it goes to the coin furthest below its average.

Universal portfolios (Cover 1991) are left out: with ten coins and a year of data they too are 1/N in all but name.

Deviations. The papers use a fixed list of stocks for years; coins come and go, so every January 1 (in 2020: once
there are enough) the N = 10 coins of the universe with the most traded value over the last 30 days are the list for
the year, and the algorithm starts over from 1/N. A coin that leaves the universe during the year is sold and its
share spread over the rest; from then on the algorithm sees it move like the average of the rest (its own frozen
price would look like the calmest coin of all). The papers trade at the close they have just seen, we an hour later.
They mostly ignore costs; the lab charges them. Relatives are those of the mark; data hole days are cut out of them.
"""
from functools import partial

import numpy as np

from ...backtest.hrp import _simplex
from .factors import _mean

N = 10


def _argmin(grad, curvature, w, iters: int = 300) -> np.ndarray:
    """The minimum over the simplex of a convex function with gradient `grad` and second derivative of at most
    `curvature`, by accelerated projected gradient (FISTA) from `w`."""
    c = curvature - curvature.mean(axis=0)
    c -= c.mean(axis=1, keepdims=True)  # the sum of w is fixed: only the curvature along the simplex counts
    step, y, k = 1 / max(np.linalg.eigvalsh(c)[-1], 1e-12), w, 1.0
    for _ in range(iters):
        ahead = _simplex(y - step * grad(y))
        k_ahead = (1 + np.sqrt(1 + 4 * k * k)) / 2
        y, k, moved, w = ahead + (k - 1) / k_ahead * (ahead - w), k_ahead, np.abs(ahead - w).max(), ahead
        if moved < 1e-10:
            break
    return w


# Every algorithm: x [T x n] price relatives, `first` = the row of the first decision -> [T - first x n], the portfolio
# chosen after seeing x up to that row. The rows before `first` are history for the rules that look back.

def eg(x, first: int, eta: float = 0.05):
    out = [np.full(x.shape[1], 1 / x.shape[1])]
    for r in x[first + 1:]:
        b = out[-1] * np.exp(eta * r / (out[-1] @ r))
        out.append(b / b.sum())
    return np.array(out)


def ftl(x, first: int):
    out, curvature = [np.full(x.shape[1], 1 / x.shape[1])], np.zeros((x.shape[1],) * 2)
    for t in range(first + 1, len(x)):
        seen, r = x[first + 1:t + 1], x[t] / x[t].min()  # b @ x >= min x bounds the curvature of -log(b @ x)
        curvature += np.outer(r, r)
        out.append(_argmin(lambda b: -(seen / (seen @ b)[:, None]).sum(axis=0), curvature, out[-1]))
    return np.array(out)


def ons(x, first: int, beta: float = 1.0, delta: float = 1 / 8):
    out, a, g = [np.full(x.shape[1], 1 / x.shape[1])], np.eye(x.shape[1]), np.zeros(x.shape[1])
    for r in x[first + 1:]:
        d = r / (out[-1] @ r)
        a += np.outer(d, d)
        g += d
        q = delta * (1 + 1 / beta) * np.linalg.solve(a, g)
        out.append(_argmin(lambda b: a @ (b - q), a, out[-1]))
    return np.array(out)


def _transfer(b, one, two):
    """Anticor's move from `b` given the log relatives of two windows in a row."""
    mean = two.mean(axis=0)
    z1, z2 = one - one.mean(axis=0), two - mean
    sd = np.sqrt(np.outer((z1 ** 2).sum(axis=0), (z2 ** 2).sum(axis=0)))
    cor = np.divide(z1.T @ z2, sd, out=np.zeros(sd.shape), where=sd > 0)
    anti = np.maximum(-np.diag(cor), 0.0)
    claim = np.where((mean[:, None] >= mean) & (cor > 0), cor + anti[:, None] + anti, 0.0)
    total = claim.sum(axis=1)
    move = claim * np.divide(b, total, out=np.zeros(len(b)), where=total > 0)[:, None]
    return b - move.sum(axis=1) + move.sum(axis=0)


def anticor(x, first: int, w: int = 30):
    logx, n = np.log(x), x.shape[1]
    money, total = np.zeros((len(x) - first, n)), np.zeros((len(x) - first, 1))
    for k in range(2, w + 1):
        b, wealth = np.full(n, 1 / n), 1.0
        money[0] += b
        total[0] += 1
        for t in range(first + 1, len(x)):
            growth = b @ x[t]
            wealth, b = wealth * growth, b * x[t] / growth
            if t + 1 >= 2 * k:
                b = _transfer(b, logx[t + 1 - 2 * k:t + 1 - k], logx[t + 1 - k:t + 1])
            money[t - first] += wealth * b
            total[t - first] += wealth
    return money / total


def pamr(x, first: int, eps: float = 0.5):
    out = [np.full(x.shape[1], 1 / x.shape[1])]
    for r in x[first + 1:]:
        d = r - r.mean()
        out.append(_simplex(out[-1] - max(out[-1] @ r - eps, 0) / max(d @ d, 1e-12) * d))
    return np.array(out)


def olmar(x, first: int, eps: float = 10.0, w: int = 5):
    out = [np.full(x.shape[1], 1 / x.shape[1])]
    for t in range(first + 1, len(x)):
        back = np.cumprod(x[max(t + 2 - w, 0):t + 1][::-1], axis=0)  # today's price over that of 1, 2, ... days ago
        hope = (1 + (1 / back).sum(axis=0)) / (len(back) + 1)
        d = hope - hope.mean()
        out.append(_simplex(out[-1] + max(eps - out[-1] @ hope, 0) / max(d @ d, 1e-12) * d))
    return np.array(out)


def lists(p, ctx, n: int = N):
    """(rows, columns) per calendar year: its live rows from the first with n coins on, and the n most traded then."""
    traded = np.where(p.universe, _mean(ctx["ohlcv"]["volume"], 30), np.nan)
    year = p.day.astype("datetime64[ms]").astype("datetime64[Y]")
    for y in np.unique(year):
        rows = np.flatnonzero((year == y) & ~p.hole)
        ready = np.isfinite(traded[rows]).sum(axis=1) >= n
        if ready.any():
            rows = rows[np.argmax(ready):]
            yield rows, np.argsort(-np.nan_to_num(traded[rows[0]]), kind="stable")[:n]


def _trade(p, ctx, rule, **params) -> np.ndarray:
    live, w = np.flatnonzero(~p.hole), np.full(p.close.shape, np.nan)
    for rows, cols in lists(p, ctx):
        c = p.close[np.ix_(live, cols)]
        x = np.vstack([np.ones((1, len(cols))), np.nan_to_num(c[1:] / c[:-1], nan=1.0)])
        first, last = np.searchsorted(live, rows[[0, -1]])
        x, there = x[:last + 1], p.universe[np.ix_(rows, cols)]
        rest = (x[first:] * there).sum(axis=1, keepdims=True) / np.maximum(there.sum(axis=1, keepdims=True), 1)
        x[first:] = np.where(there, x[first:], np.where(rest > 0, rest, 1.0))
        b = (rule(x, first, **params) + 1e-12) * there  # the tiny part: 1/N of the rest if all was in the one that left
        w[rows] = 0.0
        w[np.ix_(rows, cols)] = b / np.maximum(b.sum(axis=1, keepdims=True), 1e-300)
    return w


GRID = [(rule.__name__, params, partial(_trade, rule=rule)) for rule, params in (
    (eg, {"eta": 0.05}), (ftl, {}), (ons, {"beta": 1.0, "delta": 0.125}), (anticor, {"w": 30}), (pamr, {"eps": 0.5}),
    (olmar, {"eps": 10.0, "w": 5}))]
