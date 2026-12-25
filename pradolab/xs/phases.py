"""Bullish, neutral or bearish? The market's regime, day by day, and what each strategy made in it (TG-74).

Two different questions, never to be mixed up:
- which regime is it, as far as anyone could tell at that close? `detect(p, ctx, name)`, the only kind a trade may use;
- which regime was it, looking back? `swings` dates the phases afterwards. Good for describing the past and for measuring
  how late the first kind is. A model may learn from such a date only once later prices have settled it (`final`).

The detectors, all at day[t] from closes up to day[t]: 1 bullish, 0 neutral, -1 bearish, NaN not known yet. Numbers marked
(ours) are not in a source; every one was fixed before the first backtest. "Confirmed": a new state counts from its fifth
close in a row on (ours).
- `ret60`: BTC's return over 60 days above 15%, below -15%, or between (arXiv 2602.11708).
- `stage`: Weinstein, "Secrets for Profiting in Bull and Bear Markets" 1988, on BTC: above a rising 30-week average, below
  a falling one, else neutral; rising = higher than 20 days ago (ours). Confirmed.
- `stages4`: the same with Weinstein's four stages: neutral is a top (0.5) after an advance and a base (-0.5) after a decline.
- `market`: `stage` and the breadth agree: bullish needs more than half of the universe above its 50-day average, bearish
  less than half; else neutral. Confirmed.
- `swing`: Lunde & Timmermann, "Duration Dependence in Stock Prices" (JBES 2004): a bull market lasts until the close is x%
  below its highest close, a bear market until it is y% above its lowest. BTC moves 3.5 times as much as their stocks, so
  40% up and 30% down (ours) instead of 20% and 15%; those smaller ones find the moves against the phase, as Hanna's
  second pass does ("A Top-Down Approach to Identifying Bull and Bear Market States", IRFA 2018). Both up is bullish,
  both down bearish, a correction or a rally inside a phase neutral (ours).
- `jump15`, `jump50`: the statistical jump model of Shu, Yu & Mulvey ("Downside Risk Reduction Using Regime-Switching
  Signals", 2024): three clusters of days in BTC's downside deviation and Sortino ratios, where every change of cluster
  costs 15 or 50, so that a state lasts. Fitted on the past only, twice a year; the states are ordered by their mean return.
- `nowcast`: boosted trees that learn tomorrow's `swing` date from the state of the market (their "Dynamic Asset Allocation
  with Asset-Specific Regime Forecasts", 2024, with our dates instead of the jump model's).
- `coin`: `stage` for each coin on its own closes, [T x N].
Two that say calm (1) or wild (-1) instead, confirmed too:
- `calm`: BTC's 30-day volatility below its median of the last year.
- `depth`: how far a dollar of taker buying moves the price, Kyle's lambda ("Continuous Auctions and Insider Trading",
  Econometrica 1985), over 30 daily candles, below its median of the last year. The papers use hours or minutes.
"""
import math

import numpy as np

from .classics.factors import _mean
from .classics.trend import _ema

CONFIRM, SMA, SLOPE = 5, 150, 20
BIG, SMALL = (0.40, 0.30), (0.20, 0.15)
FIRST, REFIT = 365, 182  # days before the first fit, days between two
NAMES = {-1.0: "bearish", -0.5: "base", 0.0: "neutral", 0.5: "top", 1.0: "bullish"}


# --- closes and small helpers ----------------------------------------------------------------------------------------

def closes(p) -> np.ndarray:
    """[T x N] the closes, a data hole filled with the day before."""
    c = np.array(p.close, dtype=float)
    for t in np.flatnonzero(p.hole[1:]) + 1:
        c[t] = np.where(np.isfinite(c[t]), c[t], c[t - 1])
    return c


def bitcoin(p) -> np.ndarray:
    return closes(p)[:, p.symbols.index("BTCUSDT")]


def confirmed(raw, days: int = CONFIRM) -> np.ndarray:
    """A new state counts once it has been seen `days` rows in a row; the first one counts at once."""
    raw = np.asarray(raw, dtype=float)
    out, run = np.full(raw.shape, np.nan), np.zeros(raw.shape[1:])
    for t in range(len(raw)):
        before = out[t - 1] if t else np.full(raw.shape[1:], np.nan)
        run = np.where(raw[t] == raw[t - 1] if t else False, run + 1, 1)
        out[t] = np.where(np.isnan(raw[t]) | np.isnan(before) | (run >= days), raw[t], before)
    return out


def _sign(up, down, known) -> np.ndarray:
    return np.where(known, up.astype(float) - down, np.nan)


def _below_median(x, days: int = 365) -> np.ndarray:
    """1 where x is at most the median of its last `days` values, -1 above; NaN with less than half of them."""
    out = np.full(len(x), np.nan)
    for t in np.flatnonzero(np.isfinite(x)):
        past = x[max(t - days + 1, 0):t + 1]
        past = past[np.isfinite(past)]
        if len(past) >= days / 2:
            out[t] = 1.0 if x[t] <= np.median(past) else -1.0
    return out


# --- rules -----------------------------------------------------------------------------------------------------------

def stage(c) -> np.ndarray:
    """[T x N] Weinstein's stage of each column of closes, not confirmed yet; NaN before 150 + 20 closes."""
    avg = _mean(c, SMA, round(0.95 * SMA))
    slope = np.full(c.shape, np.nan)
    slope[SLOPE:] = avg[SLOPE:] - avg[:-SLOPE]
    known = np.isfinite(slope) & np.isfinite(c)
    return _sign((c > avg) & (slope > 0), (c < avg) & (slope < 0), known)


def four_stages(state) -> np.ndarray:
    """Neutral split by what came before: 0.5 after a bullish state (a top), -0.5 after a bearish one (a base)."""
    out, last = np.array(state, dtype=float), 0.0
    for t in np.flatnonzero(np.isfinite(out)):
        if out[t]:
            last = out[t]
        else:
            out[t] = last / 2
    return out


def breadth(p) -> np.ndarray:
    """[T] share of the day's universe above its own 50-day average."""
    c = closes(p)
    avg = _mean(c, 50)
    ok = p.universe & np.isfinite(avg) & np.isfinite(c)
    n = ok.sum(axis=1)
    return np.where(n >= 5, ((c > avg) & ok).sum(axis=1) / np.maximum(n, 1), np.nan)


def swings(c, up: float, down: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(live, dated, final) [T] of one series of closes. live[t]: the phase as confirmed at close t. dated[t]: the phase the
    move into close t belonged to, looking back (the top itself still belongs to the bull market). final[t]: the first
    close that settles dated[t]; len(c) and dated NaN while that is open."""
    n = len(c)
    live, dated, final, state = np.full(n, np.nan), np.full(n, np.nan), np.full(n, n), 0
    rows = np.flatnonzero(np.isfinite(c))
    if not len(rows):
        return live, dated, final
    top = low = rows[0]

    def settle(a, b, phase):  # the closes after a, up to b, are known to be `phase` at close b
        dated[a + 1:b + 1], final[a + 1:b + 1] = phase, b

    for t in rows:
        if state >= 0 and c[t] > c[top]:
            if state:
                settle(top, t, 1)
            top = t
        if state <= 0 and c[t] < c[low]:
            if state:
                settle(low, t, -1)
            low = t
        if state >= 0 and c[t] <= (1 - down) * c[top]:
            state, low = -1, t  # t is the lowest close since the top, or the turn would have come before
            settle(top, t, -1)
        elif state <= 0 and c[t] >= (1 + up) * c[low]:
            state, top = 1, t
            settle(low, t, 1)
        live[t] = state or np.nan
    return live, dated, final


def three(big, small) -> np.ndarray:
    """1 or -1 where the big and the small swing agree, 0 where they do not."""
    return np.where(np.isfinite(big) & np.isfinite(small), np.where(big == small, big, 0.0), np.nan)


def swing_states(c) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`swings` of both sizes put together: (live, dated, final)."""
    (la, da, fa), (lb, db, fb) = swings(c, *BIG), swings(c, *SMALL)
    return three(la, lb), three(da, db), np.maximum(fa, fb)


# --- the jump model --------------------------------------------------------------------------------------------------

def jump_features(r) -> np.ndarray:
    """[T x 3] downside deviation (half-life 10 days) and Sortino ratios (20 and 60) of daily returns."""
    decay = lambda x, h: _ema(x[:, None], 1 - 0.5 ** (1 / h))[:, 0]  # noqa: E731
    dd = lambda h: np.sqrt(decay(np.minimum(r, 0) ** 2, h))  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack([dd(10), decay(r, 20) / dd(20), decay(r, 60) / dd(60)])


def _forward(loss, penalty: float) -> list[list[float]]:
    """V[t][k]: the least total cost of a path that ends in state k at row t. The best k of a row uses that row and the ones
    before it only."""
    v = [loss[0].tolist()]
    for row in loss[1:].tolist():
        switch = min(v[-1]) + penalty
        v.append([x + min(stay, switch) for x, stay in zip(row, v[-1])])
    return v


def _best_path(v, penalty: float) -> np.ndarray:
    k = int(np.argmin(v[-1]))
    path = [k]
    for row in reversed(v[:-1]):
        k = min(range(len(row)), key=lambda j: row[j] + penalty * (j != k))
        path.append(k)
    return np.array(path[::-1])


def _loss(X, centres) -> np.ndarray:
    return 0.5 * ((X[:, None] - centres) ** 2).sum(axis=2)


def fit_jumps(X, penalty: float, k: int = 3, starts: int = 10, seed: int = 0, old=None) -> np.ndarray:
    """[k x F] centres that minimise the distance of the days to their state plus `penalty` per change of state: path and
    centres in turns, from `starts` k-means++ draws and from the `old` centres."""
    rng, best, cost = np.random.default_rng(seed), None, math.inf
    for start in range(starts + (old is not None)):
        if start == starts:
            centres = old
        else:
            centres = X[[rng.integers(len(X))]]
            while len(centres) < k:
                d = _loss(X, centres).min(axis=1)
                centres = np.vstack([centres, X[rng.choice(len(X), p=d / d.sum())]])
        last = math.inf
        while True:
            v = _forward(_loss(X, centres), penalty)
            if last - min(v[-1]) <= 1e-8:
                break
            last, path = min(v[-1]), _best_path(v, penalty)
            centres = np.array([X[path == j].mean(axis=0) if (path == j).any() else centres[j] for j in range(k)])
        if last < cost:
            best, cost = centres, last
    return best


def jumps(c, penalty: float, window: int | None = None) -> np.ndarray:
    """[T] -1, 0 or 1 from the closes of one coin, the states in the order of their mean return up to the last fit. `window`:
    fit on the last so many days only; by default on all of them."""
    out, rows = np.full(len(c), np.nan), np.flatnonzero(np.isfinite(c))[1:]
    with np.errstate(invalid="ignore"):
        r = np.log(c[rows]) - np.log(c[np.flatnonzero(np.isfinite(c))[:-1]])
    F, old = jump_features(r), None
    warm = 60  # days until the slowest average means something
    for start in range(FIRST, len(r), REFIT):
        first = warm if window is None else max(warm, start - window)
        past = F[first:start]
        mean, sd = past.mean(axis=0), past.std(axis=0)
        X = np.clip((F[first:start + REFIT] - mean) / sd, -3, 3)
        n = start - first
        centres = fit_jumps(X[:n], penalty, old=None if old is None else (old - mean) / sd)
        old = centres * sd + mean
        v = _forward(_loss(X, centres), penalty)
        path = _best_path(v[:n], penalty)
        earned = [r[first:start][path == k].mean() if (path == k).any() else 0.0 for k in range(3)]
        name = np.argsort(np.argsort(earned)) - 1.0
        out[rows[start:start + REFIT]] = name[np.argmin(v[n:], axis=1)]
    return out


# --- a model that names today's regime -------------------------------------------------------------------------------

def nowcast(p, ctx) -> np.ndarray:
    """[T] the likeliest of tomorrow's three `swing` dates: XGBoost at its default settings, as in the paper, on the market
    features of learned/core.py, refitted every 182 days on the dates that were settled by then. Its probabilities are
    averaged with a half-life of 8 days, the paper's slowest."""
    import xgboost as xgb

    from .learned.core import market_features
    X = np.column_stack([v for k, v in market_features(p, ctx).items() if k != "weekday"])
    _, dated, final = swing_states(bitcoin(p))
    y, known = np.r_[dated[1:], np.nan], np.r_[final[1:], len(dated)]  # the move from close t to close t + 1
    prob = np.full((len(X), 3), np.nan)
    for start in range(FIRST, len(X), REFIT):
        rows = np.flatnonzero(np.isfinite(y) & (known <= start))
        if len(np.unique(y[rows])) < 2:
            continue
        model = xgb.train({"objective": "multi:softprob", "num_class": 3, "seed": 7, "nthread": 2},
                          xgb.DMatrix(X[rows], y[rows] + 1), 100)
        prob[start:start + REFIT] = model.predict(xgb.DMatrix(X[start:start + REFIT]))
    smooth = _ema(prob, 1 - 0.5 ** (1 / 8))
    return np.where(np.isfinite(prob[:, 0]), np.nan_to_num(smooth).argmax(axis=1) - 1.0, np.nan)


# --- calm or wild ----------------------------------------------------------------------------------------------------

def price_impact(r, volume, taker_buy, days: int = 30) -> np.ndarray:
    """[T] slope of the day's return on the takers' net buying in dollars over the last `days` rows."""
    flow = 2 * taker_buy - volume
    ok = np.isfinite(flow) & np.isfinite(r)
    x, y = (np.where(ok, v, np.nan)[:, None] for v in (flow, r))
    mean = lambda v: _mean(v, days)[:, 0]  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        return (mean(x * y) - mean(x) * mean(y)) / (mean(x * x) - mean(x) ** 2)


# --- one name for each ------------------------------------------------------------------------------------------------

def _depth(p, ctx):
    b, x = p.symbols.index("BTCUSDT"), ctx["ohlcv"]
    return confirmed(_below_median(price_impact(ctx["r"][:, b], x["volume"][:, b], x["taker_buy"][:, b])))


def _market(p, ctx):
    s, b = stage(bitcoin(p)[:, None])[:, 0], breadth(p)
    return confirmed(np.where(np.isfinite(b), _sign((s > 0) & (b > 0.5), (s < 0) & (b < 0.5), np.isfinite(s)), np.nan))


def _ret60(p, ctx):
    c = bitcoin(p)
    r = np.full(len(c), np.nan)
    r[60:] = c[60:] / c[:-60] - 1
    return _sign(r > 0.15, r < -0.15, np.isfinite(r))


def _calm(p, ctx):
    r = np.diff(np.log(bitcoin(p)), prepend=np.nan)
    return confirmed(_below_median(_mean(r[:, None] ** 2, 30)[:, 0]))


def _stage(p, ctx):
    return confirmed(stage(bitcoin(p)[:, None])[:, 0])


DIRECTION = {"ret60": _ret60, "stage": _stage, "stages4": lambda p, ctx: four_stages(_stage(p, ctx)), "market": _market,
             "swing": lambda p, ctx: swing_states(bitcoin(p))[0], "jump15": lambda p, ctx: jumps(bitcoin(p), 15.0),
             "jump50": lambda p, ctx: jumps(bitcoin(p), 50.0), "nowcast": nowcast}
STRESS = {"calm": _calm, "depth": _depth}
DETECTORS = {**DIRECTION, **STRESS, "coin": lambda p, ctx: confirmed(stage(closes(p)))}


def detect(p, ctx, name: str) -> np.ndarray:
    """[T], or [T x N] for `coin`: the state that detector `name` saw at each close."""
    key = "phase", name
    if key not in ctx:
        ctx[key] = DETECTORS[name](p, ctx)
    return ctx[key]


def hindsight(p) -> np.ndarray:
    """[T] the regime of the day that a trade at row t lives through, from close t to close t + 1: it knows the future."""
    return np.r_[swing_states(bitcoin(p))[1][1:], np.nan]


# --- what a strategy made in each regime -----------------------------------------------------------------------------

def episodes(state) -> np.ndarray:
    """[T] the number of the run of equal states each row belongs to; -1 where the state is not known."""
    state = np.asarray(state, dtype=float)
    known = np.isfinite(state)
    new = known & np.r_[True, (state[1:] != state[:-1])]
    return np.where(known, np.cumsum(new) - 1, -1)


def delay(live, dated) -> dict:
    """How late and how often right the live state is against the dates set afterwards: the share of days on which they
    agree, and over the dated phases of at least 5 days the median of the rows until the live state says the same. A phase
    that ends before it does is `missed` and counts as endless there (NaN: more than half were missed)."""
    both = np.isfinite(live) & np.isfinite(dated)
    run, waits = episodes(dated), []
    for k in range(1, run.max() + 1):
        rows = np.flatnonzero(run == k)
        if len(rows) >= 5 and np.isfinite(live[rows[0]]):
            hit = np.flatnonzero(live[rows] == dated[rows[0]])
            waits.append(hit[0] if len(hit) else math.inf)
    late = float(np.median(waits)) if waits else math.nan
    return {"agree": float((live == dated)[both].mean()), "phases": len(waits), "missed": waits.count(math.inf),
            "median_delay": late if math.isfinite(late) else math.nan}


def split(net, state, n_boot: int = 2000, seed: int = 0) -> dict:
    """{state: days, phases, Sharpe, its error, yearly mean} of the daily returns `net` on the days of each state. The error
    comes from redrawing whole phases, not days: ten phases are ten observations, however many days they have."""
    from .lab import YEAR
    run, rng, out = episodes(state), np.random.default_rng(seed), {}
    for s in np.unique(state[np.isfinite(state)]):
        rows = state == s
        ids = np.unique(run[rows], return_inverse=True)[1]
        parts = np.stack([np.bincount(ids, v) for v in (np.ones(rows.sum()), net[rows], net[rows] ** 2)])  # per phase
        ratio = lambda n, a, b: a / n / np.sqrt(np.maximum(b / n - (a / n) ** 2, 1e-18)) * math.sqrt(YEAR)  # noqa: E731
        drawn = parts[:, rng.integers(0, parts.shape[1], (n_boot, parts.shape[1]))].sum(axis=2)
        out[float(s)] = {"days": int(rows.sum()), "phases": parts.shape[1], "sharpe": float(ratio(*parts.sum(axis=1))),
                         "se": float(ratio(*drawn).std()) if parts.shape[1] > 1 else math.nan,
                         "mean": float(net[rows].mean() * YEAR)}
    return out


def chain(state, rng) -> np.ndarray:
    """A random regime that means nothing: a Markov chain with the detector's own shares and lengths of stay, so whatever a
    strategy gains from it, it gains from chance. NaN where the detector had no state yet."""
    known = np.flatnonzero(np.isfinite(state))
    codes, s = np.unique(state[known], return_inverse=True)
    n = np.full((len(codes),) * 2, 1e-9)
    np.add.at(n, (s[:-1], s[1:]), 1)
    steps = np.cumsum(n / n.sum(axis=1, keepdims=True), axis=1)
    out, k = np.full(len(state), np.nan), rng.choice(len(codes), p=np.bincount(s) / len(s))
    for t, u in zip(known, rng.random(len(known))):
        k = min(int(np.searchsorted(steps[k], u, side="right")), len(codes) - 1)
        out[t] = codes[k]
    return out
