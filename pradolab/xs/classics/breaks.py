"""Structural breaks and entropy: López de Prado, "Advances in Financial Machine Learning" (2018), chapters 17 and 18.

He offers both as features for a model and gives no trading rule; the rules below are ours, the statistics his.
`sadf`, `chow_df` and the three entropies are plain functions of closes or returns, so a model can take them as
features. Row t reads the last `window` = 256 days up to t (2 ** 8, about what the lab's other tests take) and is NaN
without all of them.

Breaks: is the log price still a random walk?
- `sadf`: Phillips, Wu & Yu, "Explosive Behavior in the 1990s Nasdaq" (2011) and Phillips, Shi & Yu, "Testing for
  Multiple Bubbles" (2015). Fit change = a + b x level + c x yesterday's change on every window that ends today and
  holds 31 to 256 days; the statistic is the highest t-value of b. b > 0 is a price that runs away from its mean
  faster and faster, which no random walk does for long. AFML calls this SADF; in the 2015 paper it is the BSADF. The
  shortest window is that paper's (0.01 + 1.8 / sqrt(T)) T. A regime starts on the first day above the 95% critical
  value and ends on the first day below it at least log(T) = 6 days later (their dating rule). The critical value is
  simulated on 5,000 random walks with normal steps; real returns have changing volatility, which makes such tests
  fire more often than 5%.
- `chow_df`: the Chow-type Dickey-Fuller test (Homm & Breitung 2012): a random walk until an unknown day, explosive
  after it, no intercept; the highest t-value over the days that leave 31 observations on both sides. Without an
  intercept the level matters: ours is counted from the price before the window.
- `cusum`: Chu, Stinchcombe & White, "Monitoring Structural Change" (1996), on levels. S(m) = log move of the last m
  days / (daily volatility x sqrt(m)), against sqrt(4.6 + log m), the 5% boundary AFML quotes, for every m up to 256.
  The boundary was made for one starting day; the best of 256 crosses it far more often. Here that is a trend rule.
- Trades. A statistic says "explosive", up or down: the side is that of the move over the window that gave the highest
  value. `ride` holds it for the length of the regime. `fade` takes the other side for 30 days (ours) once a regime
  ended.

Entropy: how predictable is the string of up and down days (1 if the return is above 0; AFML's binary encoding)? 1 bit
a day is a fair coin. Three estimators; on only 256 days they read about 0.98, 1.33 and 0.87 for a coin, so compare
coins with each other and not with 1:
- `plug_in`: the frequencies of all 4-day words, their entropy over 4;
- `lempel_ziv`: cut the string into the shortest phrases not seen before (LZ78); c phrases give c log2(c) / n;
- `kontoyiannis`: Kontoyiannis, Algoet, Suhov & Wyner (1998). For each day, 1 + the longest run of days up to it that
  also ended on one of the 128 days before; the mean of log2(128) over that length on the last 128 days. The book
  matches forwards, so a day's length is known only later; we read the string backwards, which has the same entropy.
- `entropy_trend`: the 30-day trend of `strategies.tsmom`, only in the coins whose entropy was at or below the median
  of the universe at the month's start. Not promising beforehand: on NYSE stocks Navet & Chen (2008) found genetically
  bred rules doing worse, not better, where entropy is low (as summed up in arXiv 1310.5540; we did not read theirs).

Sizing and the universe are those of `indicators.py`: every coin at 40% volatility, averaged over the coins with a
view. Data hole days are cut out.
"""
from functools import lru_cache

import numpy as np

from ..alloc import rebalance_rows
from ..strategies import _logc, _past
from .indicators import _book

WINDOW = 256


# --- breaks

def _levels(close):
    """(log close counted from each coin's first one, its daily change)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log(close)
    y = y - y[np.isfinite(y).argmax(axis=0), np.arange(y.shape[1])]  # small numbers, small rounding errors in the sums
    return y, np.diff(y, axis=0, prepend=np.nan)


def _lag(x):
    return np.vstack([np.full((1, x.shape[1]), np.nan), x[:-1]])


def _last(x, n: int):
    """Sum over the last n rows; the missing ones count as 0."""
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), np.nan_to_num(x)]), axis=0)
    return c[1:] - c[np.maximum(np.arange(1, len(c)) - n, 0)]


def _cells(x, n: int, mask):
    """The (rows, columns) of the mask whose last n values of x are all finite."""
    return np.nonzero((_last(np.isfinite(x), n) == n) & (True if mask is None else mask))


def _sums(cells, *series):
    """m -> the sums of every series over the last m rows, at the cells."""
    t, j = cells
    c = [np.cumsum(np.vstack([np.zeros((1, x.shape[1])), np.nan_to_num(x)]), axis=0) for x in series]
    end = [x[t + 1, j] for x in c]
    return lambda m: [e - x[t + 1 - m, j] for e, x in zip(end, c)]


def _highest(y, cells, lengths, stat):
    """[T x N] the highest stat(m) over the window lengths, and the sign of the move over the window that gave it."""
    t, j = cells
    best, at = np.full(len(t), -np.inf), np.zeros(len(t), dtype=int)
    with np.errstate(divide="ignore", invalid="ignore"):
        for m in lengths:
            s = stat(m)
            new = s > best
            best[new], at[new] = s[new], m
    value, side = np.full(y.shape, np.nan), np.full(y.shape, np.nan)
    value[t, j] = np.where(at > 0, best, np.nan)
    side[t, j] = np.sign(y[t, j] - y[t - at, j])
    return value, side


def min_window(window: int) -> int:
    return int((0.01 + 1.8 / np.sqrt(window)) * window)


def _sadf(close, window, mask=None):
    y, d = _levels(close)
    x, z = _lag(y), _lag(d)
    cells = _cells(d * x * z, window, mask)
    sums = _sums(cells, x, z, d, x * x, x * z, z * z, x * d, z * d, d * d)

    def stat(m):
        sx, sz, sd, xx, xz, zz, xd, zd, dd = sums(m)
        xx, xz, zz = xx - sx * sx / m, xz - sx * sz / m, zz - sz * sz / m
        xd, zd, dd = xd - sx * sd / m, zd - sz * sd / m, dd - sd * sd / m
        det = xx * zz - xz * xz
        b, c = (zz * xd - xz * zd) / det, (xx * zd - xz * xd) / det
        return b * np.sqrt(det * (m - 3) / (zz * (dd - b * xd - c * zd)))

    return _highest(y, cells, range(min_window(window), window + 1), stat)


def _chow_df(close, window, mask=None):
    y, d = _levels(close)
    x = _lag(y)
    cells = _cells(d * x, window, mask)
    sums = _sums(cells, x, d, x * x, x * d, d * d)
    start, total = y[cells[0] - window, cells[1]], sums(window)[-1]

    def stat(m):
        sx, sd, xx, xd, _ = sums(m)
        xx, xd = xx - 2 * start * sx + m * start * start, xd - start * sd
        return xd / np.sqrt(xx * (total - xd * xd / xx) / (window - 2))

    return _highest(y, cells, range(min_window(window), window - min_window(window) + 1), stat)


def _cusum(close, window, mask=None):
    y, d = _levels(close)
    cells = _cells(d, window, mask)
    sums = _sums(cells, d, d * d)
    sd = np.sqrt(sums(window)[1] / window)
    return _highest(y, cells, range(1, window + 1),
                    lambda m: np.abs(sums(m)[0]) / (sd * np.sqrt(m)) - np.sqrt(4.6 + np.log(m)))


def sadf(close, window: int = WINDOW, mask=None) -> np.ndarray:
    """[T x N] the highest t-value of an explosive root over the windows that end at row t (see the module doc), on the
    cells of the bool `mask` (say, the universe: the work grows with its size). Cut data hole days out first."""
    return _sadf(close, window, mask)[0]


def chow_df(close, window: int = WINDOW, mask=None) -> np.ndarray:
    """[T x N] the highest t-value of "a random walk that turned explosive on some day of the window"."""
    return _chow_df(close, window, mask)[0]


def cusum(close, window: int = WINDOW, mask=None) -> np.ndarray:
    """[T x N] how far the most unusual move that ends at row t is beyond the 5% boundary, in standard deviations."""
    return _cusum(close, window, mask)[0]


TESTS = {"sadf": _sadf, "chow_df": _chow_df, "cusum": _cusum}


@lru_cache(maxsize=None)
def critical_value(test: str, window: int = WINDOW, level: float = 0.95, n: int = 5000) -> float:
    """What the statistic exceeds in 1 - level of the random walks (neither test depends on the size of the steps)."""
    walks = np.exp(np.cumsum(np.random.default_rng(17).normal(0, 0.01, (window + 2, n)), axis=0))
    return float(np.quantile(TESTS[test](walks, window)[0][-1], level))


def spells(stat, side, critical: float, min_days: int) -> np.ndarray:
    """[T x N] the side of the explosive regime a coin is in, 0 outside one (the dating rule of the module doc)."""
    now, since, out = np.zeros(stat.shape[1]), np.zeros(stat.shape[1]), np.zeros(stat.shape)
    for t in range(len(stat)):
        hot = np.where(stat[t] > critical, side[t], 0.0)
        since = np.where((hot != 0) & (hot != now), t, since)
        stay = (t - since < min_days) & np.isfinite(stat[t])
        out[t] = now = np.where(hot != 0, hot, np.where(stay, now, 0.0))
    return out


def after(regime, days: int) -> np.ndarray:
    """Minus the side of the last regime for `days` days after its last day; 0 during one and later."""
    row = np.arange(len(regime))[:, None]
    last = np.maximum.accumulate(np.where(regime != 0, row, -1), axis=0)
    side = np.take_along_axis(regime, np.maximum(last, 0), axis=0)
    return np.where((row > last) & (row - last <= days), -side, 0.0)


def explosive(p, ctx, test: str, mode: str = "ride", window: int = WINDOW, days: int = 30):
    live = ~p.hole
    stat, side = TESTS[test](p.close[live], window, p.universe[live])
    pos = spells(stat, side, critical_value(test, window), round(np.log(window)))
    out = np.full(p.close.shape, np.nan)
    out[live] = np.where(np.isfinite(stat), pos if mode == "ride" else after(pos, days), np.nan)
    return _book(p, ctx, out)


def cusum_trend(p, ctx, window: int = WINDOW):
    live, pos = ~p.hole, np.full(p.close.shape, np.nan)
    excess, side = _cusum(p.close[live], window, p.universe[live])
    pos[live] = np.where(excess > 0, side, np.where(np.isfinite(excess), 0.0, np.nan))
    return _book(p, ctx, pos)


# --- entropy, bits per day of the signs of the returns `r` [T x N]

def plug_in(r, window: int = WINDOW, word: int = 4) -> np.ndarray:
    n, up = window - word + 1, np.nan_to_num(r) > 0  # n words in the window
    code = sum(np.roll(up, k, axis=0) * 2 ** k for k in range(word))  # the rows that wrap around are never counted
    h = np.zeros(np.shape(r))
    for w in range(2 ** word):
        share = _last(code == w, n) / n
        h -= share * np.log2(np.where(share > 0, share, 1))
    return np.where(_last(np.isfinite(r), window) == window, h / word, np.nan)


def phrases(s) -> int:
    """How many phrases LZ78 cuts the string into (one left unfinished at the end does not count)."""
    seen, w = set(), ""
    for ch in s:
        w += ch
        if w not in seen:
            seen.add(w)
            w = ""
    return len(seen)


def lempel_ziv(r, window: int = WINDOW) -> np.ndarray:
    h = np.full(np.shape(r), np.nan)
    text = ["".join("01"[v] for v in col) for col in (np.nan_to_num(r) > 0).T.tolist()]
    for t, j in zip(*_cells(r, window, None)):
        c = phrases(text[j][t + 1 - window:t + 1])
        h[t, j] = c * np.log2(c) / window
    return h


def kontoyiannis(r, window: int = WINDOW) -> np.ndarray:
    n = window // 2  # days searched for a match, and days averaged
    up, ok, row = np.nan_to_num(r) > 0, np.isfinite(r), np.arange(len(r))[:, None]
    longest = np.zeros(np.shape(r), dtype=int)
    for d in range(1, min(n, len(r) - 1) + 1):
        same = np.zeros(up.shape, dtype=bool)
        same[d:] = (up[d:] == up[:-d]) & ok[d:] & ok[:-d]
        longest = np.maximum(longest, row - np.maximum.accumulate(np.where(same, -1, row), axis=0))
    h = _last(np.log2(n) / (1 + np.minimum(longest, n)), n) / n
    return np.where(_last(ok, window) == window, h, np.nan)


ENTROPIES = {"plug_in": plug_in, "lempel_ziv": lempel_ziv, "kontoyiannis": kontoyiannis}


def low_entropy(p, estimator: str, window: int = WINDOW) -> np.ndarray:
    """[T x N] bool: at the last month start the coin's entropy was at or below the median of the universe."""
    live, h = ~p.hole, np.full(p.close.shape, np.nan)
    h[live] = ENTROPIES[estimator](_levels(p.close[live])[1], window)
    h = np.where(p.universe, h, np.nan)
    out, rows = np.zeros(h.shape, dtype=bool), rebalance_rows(p)
    for a, b in zip(rows, rows[1:] + [len(h)]):
        if np.isfinite(h[a]).any():
            out[a:b] = h[a] <= np.nanmedian(h[a])
    return out


def entropy_trend(p, ctx, estimator: str, lookback: int = 30):
    return _book(p, ctx, np.where(low_entropy(p, estimator), np.sign(_past(_logc(p), lookback)), np.nan))


GRID = [("sadf", {"test": "sadf", "mode": m}, explosive) for m in ("ride", "fade")] + \
       [("chow_df", {"test": "chow_df"}, explosive), ("cusum", {"window": WINDOW}, cusum_trend)] + \
       [("entropy_trend", {"estimator": e}, entropy_trend) for e in ENTROPIES]
