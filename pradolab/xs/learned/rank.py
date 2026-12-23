"""Which coins will do better than the others? Models of the cross-section, long the best fifth and short the worst.

Everything is relative: the inputs are each coin's ranks among the day's universe (`core.matrix`) and the target is the
rank of its return over the next `h` days (fill to fill, funding included), so no model can bet on the market's
direction. The book is equal-weighted, dollar-neutral, gross 1, and is renewed every `h` days. The list below was fixed
before the first run on real data; h = 5 wherever nothing else is said.

- `ml_horizon`: Gu, Kelly & Xiu, "Empirical Asset Pricing via Machine Learning" (RFS 2020); Leippold, Wang & Zhou,
  "Machine learning in the Chinese stock market" (JFE 2022). Least-squares boosting (`boost`) and its linear twin
  (`ridge`) on the ranked outcome over 1, 5 and 20 days. Deviations: they forecast the monthly excess return itself and
  trade tenths; one coin that rises 80-fold would own a squared error, and a tenth of our universe is 5 coins.
- `ml_to_rank`: Poh, Lim, Zohren & Roberts, "Building Cross-Sectional Systematic Strategies by Learning to Rank" (2021).
  The loss compares the coins of one day in pairs, instead of coin by coin: `pairwise` is what their LambdaMART
  optimises (xgboost's rank:pairwise), `ndcg` weighs each pair by what swapping it does to the NDCG, which cares about
  the top of the list. Relevance is the fifth the outcome fell into (theirs: the tenth), 0 to 4. The linear twin is
  `ridge` at h = 5.
- `ml_winners`: Krauss, Do & Huck, "Deep neural networks, gradient-boosted trees, random forests: Statistical arbitrage
  on the S&P 500" (EJOR 2017). The probability of being a winner, by a boosted `classifier` and by `logistic`
  regression. Deviation: they separate the halves above and below the median; here the top fifth is learned against the
  bottom fifth and the middle is left out, since the middle is never traded.
- `ml_sector`: `boost` and `ridge` on what is left of the outcome after its sector and its beta (`lab.neutralize`),
  traded inside each sector; the weights are then neutralised against sectors and beta and scaled to gross 1.
- `ml_window`: `boost` and `ridge` trained on the last two years only instead of all the past: has the market changed?
- `ml_trees`: two other ways to grow trees on the same inputs and target; the twin is `ridge` at h = 5. `monotone` may
  only bend each feature the way the literature says (PRIOR). `forest`: a random forest instead of boosting, 300 trees
  of depth 6 (as deep as Gu, Kelly & Xiu's get) that see 63% of the rows, and a third of the features at every split.
- `ml_ensemble`: the plain average of the forecasts of `boost`, `ridge` and `forest`, as Krauss et al. average theirs,
  once with the usual book and once with a buffer against costs: Novy-Marx & Velikov, "A Taxonomy of Anomalies and Their
  Trading Costs" (RFS 2016). A coin enters in the outer fifth and stays until it leaves the outer two fifths; they enter
  at a tenth and leave at a fifth.

shortcut: the 5- and 20-day books are renewed on one fixed phase, so part of their result is the luck of that phase;
trade h overlapping books (Jegadeesh & Titman) before relying on one of them.
"""
import numpy as np

from ...backtest.reality import sharpe_se
from ...backtest.strategies import hold
from .. import lab
from ..classics.alphas import ic
from ..classics.alphas import rank as xs_rank
from . import core

H = 5
MEMBERS = ("boost", "ridge", "forest")
FOREST = {"eta": 1.0, "num_parallel_tree": 300, "max_depth": 6, "subsample": 0.63, "colsample_bytree": 1.0,
          "colsample_bynode": 1 / 3}
PRIOR = {
    # winners go on: Jegadeesh & Titman (1993), George & Hwang (2004) for the distance from the high
    **dict.fromkeys(("ret_14", "ret_30", "ret_60", "ret_90", "ret_180", "resid_30", "ma_100", "from_high_90",
                     "from_high_365"), 1),
    "ret_1": -1,  # yesterday's move comes back: Lehmann (1990). ret_3, ret_7 stay free: reversal meets momentum there
    # risk and lottery tickets are overpriced: Ang et al. (2006), Bali et al. (2011), Frazzini & Pedersen (2014)
    **dict.fromkeys(("vol_30", "vol_90", "ivol_30", "max_30", "skew_30", "beta"), -1),
    **dict.fromkeys(("funding_1", "funding_7", "funding_30"), -1),  # carry: Koijen et al. (2018)
    "volume_30": -1, "illiquidity": 1}  # small and illiquid pays: Amihud (2002), Liu, Tsyvinski & Wu (2022)


def target(p, ctx, h: int = H, sector: bool = False) -> np.ndarray:
    """[T x N] rank of the outcome over the next h days among the day's universe, -0.5 to 0.5. `sector`: of what is left
    of it after the sector and the beta."""
    y = core.outcome(p, h)
    return xs_rank(lab.neutralize(y, p.universe, p.sector, ctx["beta"]) if sector else y, p.universe) - 0.5


def fifth(r) -> np.ndarray:
    """0 (worst) to 4 (best) from a rank of -0.5 to 0.5."""
    return np.floor(5 * (r + 0.5))


def tails(r) -> np.ndarray:
    """1 in the top fifth, 0 in the bottom fifth, NaN (not learned from) between them."""
    f = fifth(r)
    return np.where(f == 4, 1.0, np.where(f == 0, 0.0, np.nan))


def _logistic(X, y, day):
    from ...ml.models import logistic
    return lambda q: logistic(np.nan_to_num(X), y, np.nan_to_num(q))  # 0 is the middle rank


def models(names) -> dict:
    """{name: (what it learns from the ranked outcome, its `fit` for core.walk_forward)}"""
    same = lambda r: r  # noqa: E731
    return {"boost": (same, core.booster()), "ridge": (same, core.ridge()),
            "forest": (same, core.booster(FOREST, rounds=1)),
            "monotone": (same, core.booster({"monotone_constraints": tuple(PRIOR.get(n, 0) for n in names)})),
            "pairwise": (fifth, core.booster({"objective": "rank:pairwise"}, by_day=True)),
            "ndcg": (fifth, core.booster({"objective": "rank:ndcg"}, by_day=True)),
            "classifier": (tails, core.booster({"objective": "binary:logistic"})), "logistic": (tails, _logistic)}


def predict(p, ctx, model: str, h: int = H, window: int | None = None, sector: bool = False) -> np.ndarray:
    """[T x N] out-of-sample scores, higher = expected to do better than the others."""
    key = ("rank", model, h, window, sector)
    if key not in ctx:
        if model == "ensemble":
            ctx[key] = sum(predict(p, ctx, m, h, window, sector) for m in MEMBERS) / len(MEMBERS)
        else:
            X, names = core.matrix(p, ctx)
            label, fit = models(names)[model]
            ctx[key] = core.walk_forward(X, label(target(p, ctx, h, sector)), p.universe, h, fit, window=window)
    return ctx[key]


def buffered(score, mask, enter: float = 0.2, leave: float = 0.4) -> np.ndarray:
    """`lab.long_short` with memory: a coin comes in with a score in the outer `enter` of the day and stays until it is
    out of the outer `leave`. Each row is one rebalancing."""
    r = xs_rank(score, mask)  # NaN outside the mask: both exits fire
    pos = np.column_stack([hold(x > 1 - enter, x < enter, ~(x > 1 - leave), ~(x < leave)) for x in r.T])
    return sum(s * side / np.maximum(side.sum(axis=1, keepdims=True), 1)
               for s, side in ((0.5, pos > 0), (-0.5, pos < 0)))


def trade(p, ctx, model: str, h: int = H, window: int | None = None, sector: bool = False, buffer: bool = False):
    s = predict(p, ctx, model, h, window, sector)
    if buffer:
        w, rows = np.full(s.shape, np.nan), np.arange(0, len(s), h)
        rows = rows[~p.hole[rows]]  # nobody leaves the book on a day without data
        w[rows] = buffered(s[rows], p.universe[rows])
        return w
    w = lab.long_short(s, p.universe, groups=p.sector if sector else None)
    if sector:
        w = np.nan_to_num(lab.neutralize(w, p.universe, p.sector, ctx["beta"]))
        gross = np.abs(w).sum(axis=1, keepdims=True)
        w = np.where(gross > 1e-12, w / np.maximum(gross, 1e-12), 0.0)
    return lab.every(w, h)


def _twins(family, **params):
    return [(family, {"model": m, **params}, trade) for m in ("boost", "ridge")]


GRID = [*_twins("ml_horizon", h=1), *_twins("ml_horizon", h=5), *_twins("ml_horizon", h=20),
        ("ml_to_rank", {"model": "pairwise"}, trade), ("ml_to_rank", {"model": "ndcg"}, trade),
        ("ml_winners", {"model": "classifier"}, trade), ("ml_winners", {"model": "logistic"}, trade),
        *_twins("ml_sector", sector=True), *_twins("ml_window", window=730),
        ("ml_trees", {"model": "monotone"}, trade), ("ml_trees", {"model": "forest"}, trade),
        ("ml_ensemble", {"model": "ensemble"}, trade), ("ml_ensemble", {"model": "ensemble", "buffer": True}, trade)]


def skill(p, ctx, start: int = 0) -> list[dict]:
    """Per model of GRID, over the rows from `start` on: `ic`, the mean over the days of the rank correlation across the
    coins between score and outcome, with its t-value (Newey-West over twice the horizon: the outcomes overlap); `r2`
    against the forecast that every coin ends in the middle; AUC and log loss (0.693 without skill) of the winners'
    models."""
    rows = []
    for _, params, _ in GRID:
        if "buffer" in params:
            continue
        h, model = params.get("h", H), params["model"]
        s, r = predict(p, ctx, **params)[start:], target(p, ctx, h, "sector" in params)[start:]
        ok = np.isfinite(s) & np.isfinite(r)
        daily = ic(xs_rank(s, ok), xs_rank(r, ok))
        daily = daily[np.isfinite(daily)]
        sharpe = daily.mean() / daily.std()
        rows.append({**params, "ic": float(daily.mean()), "t": float(sharpe / sharpe_se(daily, max(7, 2 * h)))})
        if model in ("classifier", "logistic"):
            from ...ml.models import scores
            y = tails(r)
            ok &= np.isfinite(y)
            rows[-1] |= {k: v for k, v in scores(y[ok], s[ok]).items() if k in ("auc", "logloss")}
        elif model not in ("pairwise", "ndcg"):
            rows[-1]["r2"] = float(1 - ((r - s)[ok] ** 2).sum() / (r[ok] ** 2).sum())
    return rows
