"""Mean reversion and statistical arbitrage: Khandani & Lo, Ernest Chan, Gatev, Goetzmann & Rouwenhorst (TG-59).

- `contrarian` (Khandani & Lo, "What Happened to the Quants in August 2007?", 2007; the strategy is Lehmann's (1990)
  and Lo & MacKinlay's (1990)): every day each coin gets the weight -(r - r_m) / N, with r its last daily return and
  r_m the equal-weighted mean, so the biggest losers are bought and the biggest winners sold. As in the paper the
  return is earned on half the gross (Regulation T: $1 long and $1 short per $1 of capital), so gross is 2. It is
  `reversal` with weights that grow with the move instead of the equal-weighted top and bottom fifth. One trial, to
  look at how such a book behaves in a crowded unwind, not to find a better reversal.
- `halflife` (Chan, "Algorithmic Trading", 2013, the linear mean-reversion strategy): regress the daily change of the
  log price y on yesterday's y and a constant; a slope l < 0 pulls back to the mean with half-life -ln 2 / l days. The
  half-life is the lookback of a moving mean and standard deviation, and the position is -(y - mean) / sd units: short
  above the mean, long below it, more the further away. The fit runs over the last `window` = 365 days (Chan: three
  months to a year; a stock year is 252 days, a crypto year 365), refitted daily. A pure random walk also gives l < 0
  here (the Dickey-Fuller bias), with a half-life of about a seventh of the window, so `adf=True` asks for Chan's
  stationarity test first: the t statistic of l below the 5% Dickey-Fuller value (no lagged differences). Chan sizes
  one asset; here -z replaces the sign in `tsmom`: 40% a year over the coin's volatility, averaged over the coins with
  a full window (one that fails the test holds 0). `careful`: see below.
- `distance` (Gatev, Goetzmann & Rouwenhorst, "Pairs Trading", 2006): index every coin to 1 a year ago, match each
  with the coin whose index stayed closest (smallest sum of squared differences), and keep the `n_pairs` closest
  pairs. For six months: when the two indices differ by 2 standard deviations of their formation-year difference,
  short the dearer and long the cheaper, $1 each; close when they cross. The paper trades stocks without a missing day;
  here a coin needs a price on all 365 days and a place in the universe on the formation day.
- `kalman` (Chan 2013, example 3.3) on the same pairs: y = b x + a + noise, where (b, a) is a random walk followed by a
  Kalman filter, so the hedge ratio may drift. e is the miss of the one-day-ahead forecast and Q its variance: buy the
  spread ($1 of y against $b of x) when e < -sqrt(Q), sell it when e > sqrt(Q), flat in between. Chan's delta = 1e-4
  and Ve = 1e-3 belong to prices, so they depend on the unit; here y and x are log prices since the formation start,
  where they mean a 3.2% daily noise and a random walk of 1% a day in a and b. Chan hand-picks the pair. He says he set
  both numbers by trial and error on the backtest, disapproves of it, and later took maximum likelihood [L].
  Q does not learn from the misses, so with fixed numbers sqrt(Q) is 3-4% for every pair: a wild pair is nearly always
  in a trade, a calm one never. `fit=True` (TG-71) therefore finds delta and Ve per pair, on the formation year only:
  the pair of values under which the one-day misses of that year are most likely (normal errors, a coarse logarithmic
  grid for the ratio of the two variances, the best Ve for each ratio is a formula). The filter of the plain trial starts
  at (0, 0) and is sure of it; Montana et al. (2009, [M]) start with no knowledge at all. After a year that hardly
  matters, but the fit reads the whole year, so the fitted filter starts as in [M].
- `johansen` (Chan 2013, the EWA-EWC-IGE basket): the Johansen (1991) test looks for the combination of several prices
  that reverts most. Chan picks three related ETFs by hand; here each sector offers its three most traded coins of the
  formation year (among those with a candle every day). If the trace test rejects "no cointegration" at 5%, the first
  eigenvector (dollar weights, as the prices are logs) is traded for six months with Chan's linear rule, lookback =
  the basket's half-life in formation. The usual critical value is for prices with a drift: random walks without one
  pass it 9% of the time, not 5% (simulated). `careful`: see below.
- `simulated` (Chan & Ng, "Optimizing trading strategies without overfitting", 2017, [O]; TG-71): a year of one pair
  holds too few trades to choose an entry level from, but enough prices to fit a model, and the model gives as many
  paths as one likes. On the same 20 closest pairs, for the log spread ($1 against $1) less its mean of the formation
  year: fit an AR(1) by regression, and to its shocks a GARCH(1,1) (big days follow big days) by maximum likelihood on
  a small grid, with the long-run variance set to the year's. Simulate 1,000 paths of six months that go on from the
  last day of the year and trade each one: open at the level, close at the mean, 7 bps per side and leg. The level with
  the highest mean profit, among 0.1, 0.25, 0.5, 1, 1.5, 2 and 3 standard deviations of the year, is traded for the six
  months. The pair stays flat if the spread fails the Dickey-Fuller test of `adf` (a random walk also looks as if it
  reverted, and the simulation would believe it), if its half-life is over a year, or if no level earns its costs. 1, 2
  and 3 are the levels Chan mentions [C]; the set goes down to almost 0 (always in a trade) because 0 was the best
  threshold in his example, and with a higher lowest level that end of the set would decide. Deviations: he trades one
  currency pair by the hour, holds for one bar when the forecast exceeds K volatilities, refits every month, takes the
  K that most often has the best Sharpe ratio, and assumes no costs. The test of the spread is ours too, after his
  advice to test first [S].

`careful` (TG-71) adds the three guards Chan names to `halflife` and `johansen`. The plain trials have none of them: a
half-life as long as the whole window counts, and a trade has no time limit and no stop.
- Data: asked how many days a Johansen fit needs, he answers ten times the half-life ([C], comment of 18 September
  2020), so a half-life over a tenth of the window is turned down, in both rules.
- Time limit: 3 half-lives, the number in [S] (in the same place also 3 or 4, 2, and any small multiple under 10). He
  advises to close at the mean or at the time limit, whichever comes first [L]. The position is always -z, so here a
  trade starts when z leaves zero or changes sign, and lasts until it changes sign. After the limit the position is 0
  until z has crossed zero, whatever the fit says in between.
- Disaster stop [X]: he was against stops here (a cheaper spread is a better buy) until he saw that a backtest shows
  neither the pairs that die nor a loss that has not happened yet. So a stop has to be loose enough never to act in the
  backtest. He gives no number. Our reading: leave when the log price (or the basket) has moved against the trade by
  more than its whole range of the year before the trade started, then wait for a zero crossing as after the time
  limit. He wants the stop intraday; here it is seen at midnight, so it does not cap the loss of one bad day.

[S] https://epchan.blogspot.com/2007/01/what-is-your-stop-loss-strategy.html
[C] https://epchan.blogspot.com/2011/06/when-cointegration-of-pair-breaks-down.html
[X] https://epchan.blogspot.com/2011/09/stop-loss-profit-cap-survivorship-bias.html
[L] https://epchan.blogspot.com/2013/11/cointegration-trading-with-log-prices.html (comments of 2019 and 2024)
[O] https://epchan.blogspot.com/2017/11/optimizing-trading-strategies-without.html
[M] https://arxiv.org/pdf/0709.3884 (section 4.2)

Do not expect his results here: he found that simple long-only mean reversion that works on ETFs does not work on the
single stocks in them, and pair trading much more poorly (https://epchan.blogspot.com/2009/11/in-praise-of-etfs.html),
since a company can go bankrupt and its news hits harder. A single coin looks closer to a stock than to an ETF (our
inference).

`distance`, `kalman`, `simulated` and `johansen` share one walk-forward (Gatev et al.'s): on the first day of every
month form on the 365 days before it, then trade for six months. So six formations overlap and each gets a sixth of
the capital, split over its pairs (or over the baskets tested), traded or not: the paper's return on committed
capital. Everything a formation chooses comes from its own year. A pair or basket is flat while one of its coins is
out of the universe. Data hole days are cut out. `distance`, `kalman` and `simulated` trade only on days when some
position opens or closes and drift in between.

`outcomes` counts how each trade ended, which is the risk of mean reversion: a trade that comes back is closed soon,
one that never does is held to the end. shortcut: its profit per trade is before costs and funding.
"""
import numpy as np

from ...backtest.statarb import pair_positions
from .. import lab
from ..strategies import _logc, ewma_vol

FORMATION, MONTHS = 365, 6
# Dickey-Fuller with a constant, 5%, about 365 observations (MacKinnon 2010; -2.869 by table 3, k = 1, of Ericsson &
# MacKinnon 1999, federalreserve.gov/pubs/ifdp/1999/655/ifdp655.pdf)
DF5 = -2.87
TRACE5 = 29.80  # Johansen trace test, three series against rank 0, constant, 5% (MacKinnon, Haug & Michelis 1999)
DATA_PER_HALF_LIFE, MAX_HALF_LIVES = 10, 3  # `careful`: days of data asked for and longest trade, in half-lives
UNKNOWN = 1e8  # start variance of the fitted filter's state, in units of Ve: as good as no knowledge
RATIOS = np.logspace(-6, 2, 17)  # daily variance of the state's walk over Ve, from "constant" to "nothing but walk"
LEVELS = np.array([0.1, 0.25, 0.5, 1, 1.5, 2, 3])  # entry levels `simulated` chooses from, in standard deviations
PATHS, HORIZON, LEG_COST = 1000, 182, 7e-4  # simulated paths, their days (six months), cost per side and leg
SHOCKS = np.array([(a, b) for a in (0.03, 0.06, 0.1, 0.15, 0.2, 0.3) for b in (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
                   if a + b < 1] + [(0.0, 0.0)]).T  # GARCH (alpha, beta) tried; the last one is a constant variance


def contrarian(p, ctx):
    d = lab.neutralize(ctx["r"], p.universe)  # without groups or betas: minus the mean of the row
    gross = np.nansum(np.abs(d), axis=1, keepdims=True)
    return -2 * np.nan_to_num(d) / np.where(gross > 0, gross, 1)


def reversion(y, window: int):
    """[T x N] half-life in days (NaN if the slope is not negative) and t statistic of the slope of the change of y on
    yesterday's y, over the last `window` changes, each of them known."""
    prev = np.vstack([np.full((1, y.shape[1]), np.nan), y[:-1]])
    slope = lambda a, b: np.column_stack([lab.rolling_beta(a[:, [j]], b[:, j], window, window)  # noqa: E731
                                          for j in range(y.shape[1])])
    lam, back = slope(y - prev, prev), slope(prev, y - prev)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = lam * back  # the product of the two regressions' slopes is the squared correlation
        return np.where(lam < 0, -np.log(2) / lam, np.nan), np.sign(lam) * np.sqrt(r2 * (window - 2) / (1 - r2))


def zscore(y, lookback) -> np.ndarray:
    """(y - mean) / sd over the last `lookback` rows (at least 2; broadcast to y's [T x N]), NaN without them all."""
    look = np.broadcast_to(np.nan_to_num(np.maximum(np.round(lookback), 2), nan=len(y) + 1), y.shape).astype(int)
    t, j = np.indices(y.shape)
    ok = look <= t + 1

    def total(a):
        c = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(np.nan_to_num(a), axis=0)])
        return c[t + 1, j] - c[np.where(ok, t + 1 - look, 0), j]

    with np.errstate(divide="ignore", invalid="ignore"):
        mean = total(y) / look
        sd = np.sqrt((total(y * y) - look * mean ** 2) / (look - 1))
        return np.where(ok & (total(np.isfinite(y)) == look) & (sd > 0), (y - mean) / sd, np.nan)


def careful_z(z, y, half, window: int) -> np.ndarray:
    """z [T x N], 0 from the day its trade is given up until z has changed sign. A trade starts when z leaves zero or
    crosses it; it is given up `MAX_HALF_LIVES` half-lives later, or when y has moved further against it than its whole
    range over the `window` days up to the start. The half-life is that of the start; days without a z count too."""
    out, n = z.copy(), z.shape[1]
    side, first, level, limit, spread = np.zeros((5, n))
    given_up = np.zeros(n, dtype=bool)
    for t in range(len(z)):
        new = np.isfinite(z[t]) & (np.sign(z[t]) != side)
        if new.any():
            side[new], first[new], level[new] = np.sign(z[t, new]), t, y[t, new]
            limit[new], spread[new] = MAX_HALF_LIVES * half[t, new], np.ptp(y[max(t - window, 0):t + 1, new], axis=0)
        given_up = ~new & (given_up | (t - first >= limit) | (side * (y[t] - level) > spread))
        out[t, given_up] = 0
    return out


def _book(p, items, hold: bool) -> np.ndarray:
    """Weights [T x N] of `items` = (first live row, columns, position per row s, dollars per leg h, capital share);
    with `hold` only the rows where some position changes trade."""
    live = np.flatnonzero(~p.hole)
    w, trade = np.zeros((len(live), len(p.symbols))), np.full(len(live) + 1, not hold)
    for t, cols, s, h, share in items:
        w[t:t + len(s), cols] += share * s[:, None] * h
        trade[t + np.flatnonzero(np.diff(np.sign(s), prepend=0, append=0))] = True
    out = np.full((len(p.day), len(p.symbols)), np.nan)
    out[live[trade[:-1]]] = w[trade[:-1]]
    return out


def outcomes(p, items) -> dict:
    """{how a trade ended: (trades, mean days held, mean profit: the sum of s x h x returns)}. A trade runs while the
    sign of the position stays the same: `back` closed by its own rule (the spread crossed or changed sign), `end` cut
    off by the end of the six months, `left` because a coin left the universe, `open` on the last row, and `no signal`
    when the fit of a single coin fails. A trade that `careful_z` gives up counts as `back` in a basket and as
    `no signal` in a single coin."""
    live = np.flatnonzero(~p.hole)
    uni, fill, ends = p.universe[live], p.fill[live], {}
    for t, cols, s, h, share in items:
        sign = np.sign(s)
        cut = np.flatnonzero(np.diff(sign, prepend=0, append=0))
        for a, b in zip(cut[:-1], cut[1:]):
            if sign[a]:
                if b == len(s):
                    how = "open" if t + b == len(live) else "end"
                elif not uni[t + b, cols].all():
                    how = "left"
                else:
                    how = "no signal" if len(cols) == 1 and not s[b] else "back"
                k = np.arange(t + a, min(t + b, len(live) - 1))
                r = np.nan_to_num(fill[k + 1][:, cols] / fill[k][:, cols] - 1)
                legs = np.broadcast_to(h, (len(s), len(cols)))[a:a + len(k)]
                ends.setdefault(how, []).append((b - a, (s[a:a + len(k), None] * legs * r).sum()))
    return {how: (len(x), *np.mean(x, axis=0)) for how, x in ends.items()}


def halflife_items(p, ctx, window: int, adf: bool, careful: bool = False) -> list:
    live, y = ~p.hole, _logc(p)
    y, uni = y[live], p.universe[live]
    if ("reversion", window) not in ctx:
        ctx["reversion", window] = reversion(y, window)
    if ("vol", 60.0) not in ctx:
        ctx["vol", 60.0] = ewma_vol(ctx["r"], 60.0)
    (half, tstat), vol = ctx["reversion", window], ctx["vol", 60.0][live]
    n = (uni & np.isfinite(tstat)).sum(axis=1)
    longest = window / DATA_PER_HALF_LIFE if careful else window
    z = zscore(y, np.where(uni & (half <= longest) & ((tstat < DF5) | (not adf)), half, np.nan))
    if careful:
        z = careful_z(z, y, half, window)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.nan_to_num(-z * 0.40 / vol / np.maximum(n, 1)[:, None], posinf=0, neginf=0)
    return [(0, [j], s[:, j], np.ones(1), 1.0) for j in np.flatnonzero(s.any(axis=0))]


def formations(p) -> list:
    """(first trading row, end row, columns priced on every formation day) per month, in rows without the holes."""
    live = ~p.hole
    month, y, uni = p.day[live].astype("datetime64[ms]").astype("datetime64[M]"), _logc(p)[live], p.universe[live]
    first = np.flatnonzero(month[1:] != month[:-1]) + 1
    return [(t, int(np.append(first, len(y))[min(i + MONTHS, len(first))]),
             np.flatnonzero(uni[t] & np.isfinite(y[t - FORMATION:t]).all(axis=0)))
            for i, t in enumerate(first.tolist()) if t >= FORMATION]


def closest_pairs(q) -> list:
    """Each column of the indices q [days x N] with its nearest one by the sum of squared differences, closest first."""
    d = ((q[:, :, None] - q[:, None, :]) ** 2).sum(axis=0)
    np.fill_diagonal(d, np.inf)
    return sorted({tuple(sorted((i, int(j)))) for i, j in enumerate(d.argmin(axis=1))}, key=lambda x: (d[x], x))


def pairs(p, ctx) -> list:
    """Per formation: (first trading row, end row, its pairs, closest first)."""
    if "pairs" not in ctx:
        y = _logc(p)[~p.hole]
        ctx["pairs"] = []
        for t, end, cols in formations(p):
            if len(cols) > 1:
                near = closest_pairs(np.exp(y[t - FORMATION:t, cols] - y[t - FORMATION, cols]))
                ctx["pairs"].append((t, end, [(cols[i], cols[j]) for i, j in near]))
    return ctx["pairs"]


def distance_items(p, ctx, n_pairs: int) -> list:
    y, uni, items = _logc(p)[~p.hole], p.universe[~p.hole], []
    for t, end, found in pairs(p, ctx):
        for c in map(list, found[:n_pairs]):
            q = np.exp(y[t - FORMATION:end, c] - y[t - FORMATION, c])
            gap = q[:, 0] - q[:, 1]
            z = np.where(uni[t:end, c].all(axis=1), gap[FORMATION:] / gap[:FORMATION].std(ddof=1), 0.0)  # 0 closes
            s = pair_positions(z, np.ones(len(z), bool), 2.0, 0.0, np.inf)
            items.append((t, c, s, np.array([1.0, -1.0]), 1 / MONTHS / len(found[:n_pairs])))
    return items


def kalman_filter(y, x, delta=1e-4, ve=1e-3, start: float = 0.0):
    """Chan's filter for y = b x + a on every column [T x n]: the forecast miss e and its variance Q before seeing row
    t's y, and the slope b after it. The state starts at 0 with the variance `start` x ve, by default no uncertainty;
    rows without a price change nothing. `delta` and `ve` are numbers or one value per column."""
    n = y.shape[1]
    state, vw = np.zeros((n, 2)), np.multiply.outer(delta / (1 - delta), np.eye(2))
    cov = np.multiply.outer(np.full(n, start) * ve, np.eye(2))
    e, q, slope = np.zeros(y.shape), np.zeros(y.shape), np.zeros(y.shape)
    for t in range(len(y)):
        known = np.isfinite(y[t]) & np.isfinite(x[t])
        f = np.column_stack([np.nan_to_num(x[t]), np.ones(n)])
        prior = cov + vw
        pf = np.einsum("nij,nj->ni", prior, f)
        e[t] = np.where(known, y[t] - (f * state).sum(axis=1), 0.0)
        q[t] = (f * pf).sum(axis=1) + ve
        gain = pf * (known / q[t])[:, None]
        state = state + gain * e[t][:, None]
        cov = prior - gain[:, :, None] * pf[:, None, :]
        slope[t] = state[:, 0]
    return e, q, slope


def fit_filter(y, x):
    """(delta, Ve) per column that make the one-day-ahead misses most likely, for a filter that starts with no
    knowledge. Only the ratio of the two variances shapes the misses; for each one tried the best Ve is a mean."""
    n, k = y.shape[1], len(RATIOS)
    walk = np.tile(RATIOS, n)
    e, q, _ = kalman_filter(np.repeat(y, k, axis=1), np.repeat(x, k, axis=1), walk / (1 + walk), 1.0, UNKNOWN)
    e, q = e[2:], q[2:]  # two days to pin down b and a
    ve = (e ** 2 / q).mean(axis=0)
    best = (len(e) * np.log(ve) + np.log(q).sum(axis=0)).reshape(n, k).argmin(axis=1)
    ve = ve.reshape(n, k)[np.arange(n), best]
    return RATIOS[best] * ve / (1 + RATIOS[best] * ve), ve


def kalman_items(p, ctx, n_pairs: int, fit: bool = False) -> list:
    y, uni, items = _logc(p)[~p.hole], p.universe[~p.hole], []
    for t, end, found in pairs(p, ctx):
        i, j = np.array(found[:n_pairs]).T
        rel = y[t - FORMATION:end] - y[t - FORMATION]
        how = (*fit_filter(rel[:FORMATION, i], rel[:FORMATION, j]), UNKNOWN) if fit else ()
        e, q, b = (a[FORMATION:] for a in kalman_filter(rel[:, i], rel[:, j], *how))
        s = np.where(uni[t:end, i] & uni[t:end, j] & (np.abs(e) > np.sqrt(q)), -np.sign(e), 0.0)
        h = np.stack([np.ones(b.shape), -b], axis=2) / (1 + np.abs(b))[:, :, None]
        items += [(t, [i[k], j[k]], s[:, k], h[:, k], 1 / MONTHS / len(i)) for k in range(len(i))]
    return items


def garch(u):
    """Per column of the shocks u: (alpha, beta) of a GARCH(1,1) and its variance for the day after the last row. The
    most likely pair of `SHOCKS` for normal shocks, with the long-run variance set to that of u."""
    a, b = SHOCKS
    long = (u ** 2).mean(axis=0)[:, None]
    h, miss = np.repeat(long, len(a), axis=1), 0
    for row in u[:, :, None]:
        miss = miss + np.log(h) + row ** 2 / h
        h = long * (1 - a - b) + a * row ** 2 + b * h
    best = miss.argmin(axis=1)
    return a[best], b[best], h[np.arange(len(best)), best]


def simulated_profit(x, phi) -> np.ndarray:
    """[n x LEVELS] mean profit of $1 a leg after costs over `HORIZON` days that go on from the last row of each
    column of x, a spread less its mean that closes 1 - phi of the gap a day: open at the level, close at the mean."""
    u = x[1:] - phi * x[:-1]
    long, (a, b, h) = (u ** 2).mean(axis=0)[:, None], garch(u)
    a, b, h, phi = a[:, None], b[:, None], h[:, None], phi[:, None]
    level = np.multiply.outer(x.std(axis=0, ddof=1), LEVELS)[:, :, None]
    s, pos, profit = x[-1][:, None], np.zeros((len(phi), len(LEVELS), PATHS)), 0
    for normal in np.random.default_rng(0).standard_normal((HORIZON, PATHS)):  # the same days for every pair
        e = np.sqrt(h) * normal
        s, before, held = phi * s + e, s, pos
        h = long * (1 - a - b) + a * e ** 2 + b * h
        now = s[:, None]
        pos = np.where(held != 0, np.where(held * now < 0, held, 0), np.where(np.abs(now) >= level, -np.sign(now), 0))
        profit = profit + held * (s - before)[:, None] - 2 * LEG_COST * np.abs(pos - held)
    return (profit - 2 * LEG_COST * np.abs(pos)).mean(axis=2)


def simulated_items(p, ctx, n_pairs: int = 20) -> list:
    y, uni, items = _logc(p)[~p.hole], p.universe[~p.hole], []
    for t, end, found in pairs(p, ctx):
        i, j = np.array(found[:n_pairs]).T
        rel = y[t - FORMATION:end] - y[t - FORMATION]
        x = rel[:, i] - rel[:, j]
        year = x[:FORMATION]
        x = x - year.mean(axis=0)
        half, tstat = (a[-1] for a in reversion(year, FORMATION - 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            fits = (half <= FORMATION) & (tstat < DF5)
            profit = simulated_profit(x[:FORMATION], 1 - np.log(2) / np.where(fits, half, np.nan))
            z = np.where(uni[t:end, i] & uni[t:end, j], x[FORMATION:] / year.std(axis=0, ddof=1), 0.0)  # 0 closes
        for k in np.flatnonzero(profit.max(axis=1) > 0):  # NaN without a fit
            s = pair_positions(z[:, k], np.ones(len(z), bool), LEVELS[profit[k].argmax()], 0.0, np.inf)
            items.append((t, [i[k], j[k]], s, np.array([1.0, -1.0]), 1 / MONTHS / len(i)))
    return items


def johansen(y):
    """(trace statistic against "no cointegration", first eigenvector) of the prices y [T x n]: a vector error
    correction model with a constant and one lagged change, the combination that correlates most with the next changes first."""
    d = np.diff(y, axis=0)
    known = np.column_stack([np.ones(len(d) - 1), d[:-1]])
    r0, r1 = (a - known @ np.linalg.lstsq(known, a, rcond=None)[0] for a in (d[1:], y[1:-1]))
    s00, s01, s11 = r0.T @ r0, r0.T @ r1, r1.T @ r1
    half = np.linalg.inv(np.linalg.cholesky(s11))
    lam, vec = np.linalg.eigh(half @ s01.T @ np.linalg.solve(s00, s01) @ half.T)
    return -len(r0) * np.log(1 - lam).sum(), half.T @ vec[:, -1]


def johansen_items(p, ctx, careful: bool = False) -> list:
    live, sector, items = ~p.hole, np.array(p.sector), []
    y, uni, volume = _logc(p)[live], p.universe[live], ctx["ohlcv"]["volume"][live]
    for t, end, cols in formations(p):
        traded = volume[t - FORMATION:t].sum(axis=0)  # NaN with a day without a candle
        cols = cols[np.isfinite(traded[cols])]
        groups = [cols[sector[cols] == g] for g in np.unique(sector[cols])]
        baskets = [g[np.argsort(-traded[g], kind="stable")[:3]] for g in groups if len(g) >= 3]
        for c in baskets:
            trace, v = johansen(y[t - FORMATION:t, c])
            v = v / np.abs(v).sum()
            value = (y[t - FORMATION:end, c] @ v)[:, None]
            half = reversion(value[:FORMATION], FORMATION - 1)[0][-1, 0]
            if trace > TRACE5 and half <= (FORMATION / DATA_PER_HALF_LIFE if careful else FORMATION):
                z = zscore(value, half)
                if careful:
                    z[:FORMATION] = np.nan  # the clock starts with the first position
                    z = careful_z(z, value, np.full(z.shape, half), FORMATION)
                s = np.where(uni[t:end, c].all(axis=1), -np.nan_to_num(z[FORMATION:, 0]), 0.0)
                items.append((t, c, s, v, 1 / MONTHS / len(baskets)))
    return items


def halflife(p, ctx, window: int = 365, adf: bool = False, careful: bool = False):
    return _book(p, halflife_items(p, ctx, window, adf, careful), hold=False)


def distance(p, ctx, n_pairs: int = 20):
    return _book(p, distance_items(p, ctx, n_pairs), hold=True)


def kalman(p, ctx, n_pairs: int = 20, fit: bool = False):
    return _book(p, kalman_items(p, ctx, n_pairs, fit), hold=True)


def johansen_basket(p, ctx, careful: bool = False):
    return _book(p, johansen_items(p, ctx, careful), hold=False)


def simulated(p, ctx):
    return _book(p, simulated_items(p, ctx), hold=True)


GRID = [("contrarian", {}, contrarian)] + \
       [("halflife", {"window": 365, "adf": a}, halflife) for a in (False, True)] + \
       [("distance", {"n_pairs": n}, distance) for n in (5, 20)] + \
       [("kalman", {"n_pairs": 20}, kalman), ("johansen", {}, johansen_basket)] + \
       [("kalman", {"n_pairs": 20, "fit": True}, kalman),  # TG-71
        ("halflife", {"window": 365, "adf": True, "careful": True}, halflife),
        ("johansen", {"careful": True}, johansen_basket), ("simulated", {}, simulated)]
