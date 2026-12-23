"""The state of the market, and how much to bet on it. Every rule here is a multiplier on a base book (`bases`), so the
question is always the same: is the book better with the overlay than without it, over the same days?

- `hmm`: Markov switching (Hamilton, "A New Approach to the Economic Analysis of Nonstationary Time Series and the
  Business Cycle", Econometrica 1989), which is the hidden Markov model of Leonard Baum (Baum, Petrie, Soules & Weiss
  1970, the Baum-Welch algorithm). BTC's daily return is a normal draw whose mean and variance depend on a state nobody
  sees; the state is a two-state Markov chain: tomorrow's depends on today's alone. `baum_welch` estimates the two
  states and their transition matrix, `hamilton_filter` gives P(state today | returns up to today), never the
  "smoothed" probability, which also knows the later returns. Hamilton dates recessions and gives no trading rule:
  ours holds BTC while the filtered probability of the state with the higher mean (`up`), or of the state with the
  lower variance (`calm`), is above 1/2. Fitted at each month start on all returns so far (365 at least).
- `vr_switch`: the variance ratio of Lo & MacKinlay ("Stock Market Prices Do Not Follow Random Walks", Review of
  Financial Studies 1988; "A Non-Random Walk Down Wall Street" 1999). In a random walk the variance of a q-day return
  is q times that of a 1-day return, so VR(q) = var(q days) / (q var(1 day)) = 1; above 1 moves continue, below 1 they
  turn back. Mandelbrot's Hurst exponent ("The (Mis)Behavior of Markets" 2004) says the same on another scale: if the
  spread grows like days^H then VR(q) = q^(2H - 1), so VR > 1 is H > 1/2. The paper is a test, not a strategy: ours
  follows each coin's last q-day move while its VR(q) is above 1 and bets against it below 1; `z_min` 1.96 bets only
  where the paper's heteroskedasticity-robust z rejects the random walk at 5%. q = 8 is one of the paper's 2, 4, 8, 16
  (they count weeks, we count days); the 365-day window is ours. Sized like `tsmom`, averaged over every coin tested.
- `vol_managed`: Moreira & Muir, "Volatility-Managed Portfolios", Journal of Finance 2017. Next month's exposure is
  c / (variance of the book's own daily returns in the month that just ended). The paper picks c on the full sample so
  that the managed book is as volatile as the plain one; ours does that on the past only. The cap of 1.5 is the paper's
  own variant for an investor on normal margin (without one, 1% of its months are above 6 times).
- `kelly`: Kelly, "A New Interpretation of Information Rate" (Bell System Technical Journal 1956); Thorp, "The Kelly
  Criterion in Blackjack, Sports Betting, and the Stock Market" and "A Man for All Markets" (2017). The bet that
  maximises long-run growth is f = mean / variance of the excess return, and half of it gives 3/4 of the growth for
  half the volatility. They give no estimation rule: ours takes BTC's last 365 days (180 at least) at each month
  start. No edge, no bet (f below 0 counts as 0, as at the blackjack table), and f is capped at 3, our choice.

Common to all. A month is a calendar month of 28-31 trading days (stocks have about 21). A perp needs no cash, so its
return minus funding is already an excess return. A book's past returns run from close to close, because the fill of
day[t] comes after the decision, and leave trading costs out. Data hole days are cut out of every estimate.
"""
import math

import numpy as np

from ..panel import DAY_MS
from ..strategies import benchmarks, ewma_vol, tsmom

Q, WINDOW = 8, 365


# --- base books and shared helpers

def _month(day) -> np.ndarray:
    return np.asarray(day).astype("datetime64[ms]").astype("datetime64[M]").astype(int)


def bases(p, ctx) -> dict:
    """The books the overlays are applied to (`trend8` for vr_switch, on the coins it can test)."""
    if "regimes" not in ctx:
        plain = benchmarks(p, ctx)
        vol, vr = ewma_vol(ctx["r"]), rolling_vr(p, ctx)[0]
        ok = np.isfinite(vr) & (vol > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            trend = np.sign(_moves(p, ctx)) * 0.40 / vol / np.maximum(ok.sum(axis=1, keepdims=True), 1)
        ctx["regimes"] = {"btc": plain["btc_long"] * p.universe, "equal_weight": plain["equal_weight_long"],
                          "tsmom30": tsmom(p, ctx, lookback=30), "trend8": np.where(ok, trend, 0.0)}
    return ctx["regimes"]


def book_returns(p, ctx, w) -> np.ndarray:
    """[T] what the book `w` earned from the last close to the one at day[t], after funding; known at day[t]. NaN on
    hole days and while there was no book."""
    live = np.flatnonzero(~p.hole)
    held = w[live[:-1]]
    funding = np.add.reduceat(np.nan_to_num(p.funding), live, axis=0)[:-1]  # a hole's funding goes to the day after it
    out = np.full(len(w), np.nan)
    out[live[1:]] = np.where(np.abs(held).sum(axis=1) > 0,
                             (held * (np.nan_to_num(ctx["r"][live[1:]]) - funding)).sum(axis=1), np.nan)
    return out


def _finite(x):
    return x[np.isfinite(x)]


# --- Markov switching: th = (stay, mu, var), one value per state; the transition matrix is
# [[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]] and a state lasts 1 / (1 - stay) days on average

def count_transitions(s) -> np.ndarray:
    """Transition matrix of a chain we can see: row i is how often state i was followed by 0 and by 1 (sums to 1)."""
    n = np.zeros((2, 2))
    np.add.at(n, (np.asarray(s[:-1], dtype=int), np.asarray(s[1:], dtype=int)), 1)
    return n / n.sum(axis=1, keepdims=True)


def hamilton_filter(x, th):
    """For every t: P(state 1 | x up to t), and the forecast made the day before, P(state 1 | x up to t - 1); then the
    log likelihood. Forecast with the transition matrix, then weigh by how well each state explains x[t]."""
    (stay0, stay1), mu, var = th
    logf = -0.5 * ((x[:, None] - mu) ** 2 / var + np.log(2 * np.pi * var))
    top = logf.max(axis=1, keepdims=True)  # taken out so that a crash day cannot underflow to 0 / 0
    p = (1 - stay0) / (2 - stay0 - stay1)  # before any data: the share of days spent in state 1 in the long run
    now, ahead, ll = [], [], float(top.sum())
    for f0, f1 in np.exp(logf - top).tolist():
        a = p * stay1 + (1 - p) * (1 - stay0)
        total = a * f1 + (1 - a) * f0
        p = a * f1 / total
        now.append(p)
        ahead.append(a)
        ll += math.log(total)
    return now, ahead, ll


def baum_welch(x, th=None, tol: float = 1e-4, max_iter: int = 500):
    """Maximum likelihood by EM: guess the states of every day given the parameters (using all of x), re-estimate the
    parameters given those guesses, repeat. Starts from `th`, or from a calm state 0 and a wild state 1."""
    x = np.asarray(x, dtype=float)
    v = x.var()
    if th is None:
        th = (0.95, 0.95), np.full(2, x.mean()), np.array([0.5 * v, 2 * v])
    last = -math.inf
    for _ in range(max_iter):
        now, ahead, ll = hamilton_filter(x, th)
        if ll - last < tol:
            break
        last, (stay0, stay1) = ll, th[0]
        s, n00, n11, smooth = now[-1], 0.0, 0.0, [now[-1]]
        for t in range(len(x) - 2, -1, -1):  # backwards: P(state at t | all of x) and the expected number of stays
            to1, to0 = s / ahead[t + 1], (1 - s) / (1 - ahead[t + 1])
            n00 += (1 - now[t]) * stay0 * to0
            stayed = now[t] * stay1 * to1
            n11 += stayed
            s = stayed + now[t] * (1 - stay1) * to0
            smooth.append(s)
        g = np.array(smooth[::-1])
        g = np.column_stack([1 - g, g])
        days = g.sum(axis=0)
        mu = g.T @ x / days
        var = np.maximum((g * (x[:, None] - mu) ** 2).sum(axis=0) / days, 0.01 * v)  # no state for one odd day
        stay = np.clip(np.array([n00, n11]) / g[:-1].sum(axis=0), 1e-6, 1 - 1e-6)
        th = (float(stay[0]), float(stay[1])), mu, var
    return th


def regimes(p, ctx) -> dict:
    """{"up", "calm"}: [T] filtered probability of that state, from parameters fitted at the last month start; and
    "fits": [(row, th)]. NaN before the first fit and on hole days."""
    if "hmm" not in ctx:
        rows = np.flatnonzero(~p.hole & np.isfinite(ctx["market"]))
        x, month = ctx["market"][rows], _month(p.day[rows])
        starts = [int(i) for i in np.flatnonzero(np.diff(month)) + 1 if i + 1 >= WINDOW]
        out, th = {"up": np.full(len(p.day), np.nan), "calm": np.full(len(p.day), np.nan), "fits": []}, None
        for i, j in zip(starts, starts[1:] + [len(x)]):
            th = baum_welch(x[:i + 1], th)
            wild = np.array(hamilton_filter(x[:j], th)[0])[i:]  # state 1; the filter at t never looks past t
            out["up"][rows[i:j]] = wild if th[1][1] > th[1][0] else 1 - wild
            out["calm"][rows[i:j]] = wild if th[2][1] < th[2][0] else 1 - wild
            out["fits"].append((int(rows[i]), th))
        ctx["hmm"] = out
    return ctx["hmm"]


def hmm(p, ctx, hold: str) -> np.ndarray:
    return np.where(regimes(p, ctx)[hold] > 0.5, 1.0, 0.0)[:, None] * bases(p, ctx)["btc"]


# --- variance ratio

def variance_ratio(x, q: int):
    """VR(q) of each column of the daily log returns `x` [n x N], with overlapping q-day returns and the paper's
    small-sample corrections, and its heteroskedasticity-robust z (about normal(0, 1) for a random walk)."""
    n = len(x)
    d = x - x.mean(axis=0)
    c = np.cumsum(np.vstack([np.zeros(d.shape[1]), d]), axis=0)
    ss = (d ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        vr = ((c[q:] - c[:-q]) ** 2).sum(axis=0) / (q * (n - q + 1) * (1 - q / n)) / (ss / (n - 1))
        var = sum((2 * (1 - k / q)) ** 2 * (d[k:] ** 2 * d[:-k] ** 2).sum(axis=0) for k in range(1, q)) / ss ** 2
        return vr, (vr - 1) / np.sqrt(var)


def rolling_vr(p, ctx):
    """[T x N] VR(Q) and z over the last WINDOW live days, for coins in the universe with a full window."""
    if "vr" not in ctx:
        vr, z = np.full(p.close.shape, np.nan), np.full(p.close.shape, np.nan)
        live = np.flatnonzero(~p.hole)
        x = np.log1p(ctx["r"][live])
        for i in range(WINDOW - 1, len(live)):
            win = x[i - WINDOW + 1:i + 1]
            k = np.flatnonzero(p.universe[live[i]] & np.isfinite(win).all(axis=0))
            vr[live[i], k], z[live[i], k] = variance_ratio(win[:, k], Q)
        ctx["vr"] = vr, z
    return ctx["vr"]


def _moves(p, ctx) -> np.ndarray:
    """[T x N] log return over the last Q live days (NaN on hole days)."""
    out, live = np.full(p.close.shape, np.nan), np.flatnonzero(~p.hole)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.log(p.close[live])
    out[live[Q:]] = c[Q:] - c[:-Q]
    return out


def vr_switch(p, ctx, z_min: float) -> np.ndarray:
    vr, z = rolling_vr(p, ctx)
    return bases(p, ctx)["trend8"] * np.where(np.abs(z) >= z_min, np.where(vr > 1, 1.0, -1.0), 0.0)


# --- bet size

def vol_managed(p, ctx, base: str, cap: float = 1.5) -> np.ndarray:
    w = bases(p, ctx)[base]
    e, decided, earned = book_returns(p, ctx, w), _month(p.day), _month(p.day - DAY_MS)
    scale, plain, managed = np.zeros(len(w)), [], []
    for m in np.unique(decided):
        last = _finite(e[earned == m - 1])
        var = last.var() if len(last) >= 20 else 0.0
        if var <= 0:
            continue
        if len(plain) >= 90:  # c: same volatility as the plain book over the months already finished
            scale[decided == m] = min(np.std(plain) / np.std(managed) / var, cap)
        now = _finite(e[earned == m])  # joins the history used from next month on
        plain.extend(now)
        managed.extend(now / var)
    return scale[:, None] * w


def kelly(p, ctx, fraction: float, cap: float = 3.0, min_obs: int = 180) -> np.ndarray:
    w = bases(p, ctx)["btc"]
    e, decided, scale = book_returns(p, ctx, w), _month(p.day), np.zeros(len(w))
    for m in np.unique(decided):
        t = int(np.argmax(decided == m))
        past = _finite(e[max(t - WINDOW + 1, 0):t + 1])
        if len(past) >= min_obs and past.var() > 0:
            scale[decided == m] = np.clip(fraction * past.mean() / past.var(), 0.0, cap)
    return scale[:, None] * w


GRID = [("hmm", {"hold": s}, hmm) for s in ("up", "calm")] + \
       [("vr_switch", {"z_min": z}, vr_switch) for z in (0.0, 1.96)] + \
       [("vol_managed", {"base": b}, vol_managed) for b in ("tsmom30", "equal_weight")] + \
       [("kelly", {"fraction": f}, kelly) for f in (1.0, 0.5)]
