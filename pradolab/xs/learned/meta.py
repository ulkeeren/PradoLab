"""Meta-labeling on the daily panel (López de Prado, "Advances in Financial Machine Learning", 2018, §3.6-3.7 and ch.
10): an existing rule says long or short, a model says whether this bet is worth its money. The intraday version is
`ml/meta.py`.

- Primary rules, picked before any run: 30-day trend (`tsmom`), the Turtles' 55/20 with its four units, Supertrend (of
  the two chart rules proposed the one that is always long or short, so it leaves the choice of the days to the model)
  and one-day reversal inside sectors.
- A bet: every day a rule holds a coin is one bet on its side, open until the rule leaves or turns, at most `h` days
  (the vertical barrier): 7 for the trend rules, 1 for the reversal, whose book is new every day. One bet per trade, as
  in the book, would leave the Turtles under a hundred rows a year. Bets of one coin overlap up to 7 days:
  `walk_forward` drops the last `h` rows before a refit. Every row overlaps about as much as the next, so uniqueness weights (AFML ch. 4) would
  change nothing.
- Label: 1 if the bet earns more than its funding and a round trip of costs. A trend rule loses more often than it wins
  and lives on the size of its wins, so counting wins would veto good bets. Each row therefore weighs its |profit| in
  units of the coin's volatility (AFML 4.4 weighs by return too): the model's p is the share of the money at stake that
  is won, above 1/2 exactly if the bet is expected to earn.
- Features: all of `core.matrix` in natural units with the market's state. Whatever has a direction is multiplied by
  the side ("this coin rose" becomes "it moved the bet's way"), and for a short the distance to the high trades places
  with the one to the low. Plus the side and the age of the position.
- `use`: "size" bets max(0, 2 Phi(z) - 1) of the rule's position, z = (p - 1/2) / sqrt(p (1 - p)) (`bet_size`, AFML ch.
  10); "veto" takes all of it if p > 1/2, else nothing. Either way the position is the rule's own weight times the
  average size of the bets still open (AFML 10.4), a refused bet counting as 0. Never more than the rule holds, never
  the other side.
- `veto` runs on one slow and one fast rule only: the number of trials was capped in advance.
- `table` holds each book against its rule at the same average gross: refusing bets shrinks a loss without any skill.
"""
import numpy as np

from ...ml.events import average_active
from ...ml.meta import bet_size
from .. import lab
from ..classics.popular import supertrend
from ..classics.trend import turtle
from ..strategies import ewma_vol, reversal, tsmom
from . import core

PRIMARY = {"tsmom": (lambda p, ctx: tsmom(p, ctx, 30), 7), "turtle": (lambda p, ctx: turtle(p, ctx, 55, 20), 7),
           "supertrend": (supertrend, 7), "reversal": (lambda p, ctx: reversal(p, ctx, 1, by_sector=True), 1)}
SIGNED = ("ret_", "resid_", "ma_", "from_", "max_", "min_", "skew_", "taker_", "funding_", "btc_ret_", "alt_ret_",
          "breadth")
MIRROR = (("from_high_90", "from_low_90"), ("max_30", "min_30"))


def held(p, ctx, w) -> np.ndarray:
    """[T x N] the book after each decision: a row of `w` without orders keeps yesterday's, drifted with the closes."""
    out, now, r = np.zeros(w.shape), np.zeros(w.shape[1]), np.nan_to_num(ctx["r"])
    for t, row in enumerate(w):
        now = now * (1 + r[t]) / max(1 + now @ r[t], 0.1)  # a book that is wiped out must not change sides
        if not p.hole[t]:
            now = np.where(p.universe[t], now if np.isnan(row).all() else np.nan_to_num(row), 0.0)
        out[t] = now
    return out


def volatility(ctx, h: int) -> np.ndarray:
    """[T x N] each coin's volatility over `h` days, from the yearly one that `strategies.tsmom` keeps in ctx."""
    if ("vol", 60.0) not in ctx:
        ctx["vol", 60.0] = ewma_vol(ctx["r"])
    return ctx["vol", 60.0] * np.sqrt(h / lab.YEAR)


def label(p, ctx, book, h: int) -> dict:
    """[T x N] arrays, one bet of at most `h` days per cell with `on`: the rule's `book` (`held`) and `side`, `age` = rows
    since it took this side, `rows` = how long the bet stays open, `y` = its profit after costs and funding over the coin's
    `volatility`."""
    side, t = np.sign(book), np.arange(len(book))[:, None]
    turn = np.vstack([np.ones((1, side.shape[1]), bool), side[1:] != side[:-1]])
    age = t - np.maximum.accumulate(np.where(turn, t, 0))
    ahead = np.vstack([np.where(turn, t, len(t))[1:], np.full((1, side.shape[1]), len(t))])
    rows = np.minimum(np.minimum.accumulate(ahead[::-1])[::-1] - t, h)
    gain = np.full(side.shape, np.nan)
    for k in range(1, h + 1):
        gain = np.where(rows == k, core.outcome(p, k), gain)
    cost = ctx.get("cost") or {"fee_bps": 5.0, "slippage_bps": 2.0}
    with np.errstate(divide="ignore", invalid="ignore"):
        y = (side * gain - 2 * sum(cost.values()) / 1e4) / volatility(ctx, h)
    return {"book": book, "side": side, "age": age, "rows": rows, "h": h, "on": (side != 0) & ~p.hole[:, None],
            "y": np.where(np.isfinite(y), y, np.nan)}


def bets(p, ctx, primary: str) -> dict:
    """`label` of a rule of PRIMARY."""
    key = ("bets", primary)
    if key not in ctx:
        rule, h = PRIMARY[primary]
        ctx[key] = label(p, ctx, held(p, ctx, rule(p, ctx)), h)
    return ctx[key]


def features(p, ctx, b) -> tuple[np.ndarray, list[str]]:
    """([T x N x F], names) seen from the side of the bet (see the module doc)."""
    X, names = core.matrix(p, ctx, ranks=False, market=True)
    X, at = np.concatenate([X, b["side"][:, :, None], b["age"][:, :, None]], axis=2, dtype=np.float32), names.index
    X[:, :, at("breadth")] -= 0.5
    for i, name in enumerate(names):
        if name.startswith(SIGNED):
            X[:, :, i] *= b["side"]
    short = b["side"] < 0
    for high, low in MIRROR:
        X[short, at(high)], X[short, at(low)] = X[short, at(low)], X[short, at(high)]
    return X, [*names, "side", "held_for"]


def money(y) -> np.ndarray:
    return np.abs(y) / np.abs(y).mean()


def boosted(X, y, day):
    return core.booster({"objective": "binary:logistic"}, weight=lambda *_: money(y))(X, (y > 0).astype(float), day)


def logistic(X, y, day):
    """The linear twin: same rows, labels and weights. C = 400 / n is the penalty of `core.ridge` (n / 100): a log loss
    bends a quarter as much as a squared one."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                          LogisticRegression(C=400 / len(y), max_iter=1000))
    model.fit(X.astype(float), y > 0, logisticregression__sample_weight=money(y))
    return lambda q: model.predict_proba(q.astype(float))[:, 1]


def base_rate(X, y, day):
    """What a model without features says: the share of the money won so far."""
    return lambda q: np.full(len(q), money(y) @ (y > 0) / len(y))


def chance(p, ctx, primary: str, model) -> np.ndarray:
    """[T x N] out-of-sample p of every bet (NaN before the first model)."""
    key = ("chance", primary, model.__name__)
    if key not in ctx:
        b = bets(p, ctx, primary)
        ctx[key] = core.walk_forward(features(p, ctx, b)[0], b["y"], b["on"], b["h"], model)
    return ctx[key]


MODELS = {"xgb": boosted, "logistic": logistic}


def position(p, b, q, use: str) -> np.ndarray:
    """[T x N] the rule's `book` times the average size of its open bets, given the chance `q` of each."""
    t, coin = np.nonzero(np.isfinite(q))
    size = np.maximum(bet_size(q[t, coin]), 0.0) if use == "size" else (q[t, coin] > 0.5).astype(float)
    # average_active skips bets of size 0; one more on every bet and off the average keeps a refused bet in it
    share = average_active(*q.shape, t, t + b["rows"][t, coin], coin, 1 + size) - 1
    w = b["book"] * np.clip(share, 0.0, 1.0)
    w[p.hole] = np.nan
    return w


def meta(p, ctx, primary: str, model: str, use: str) -> np.ndarray:
    return position(p, bets(p, ctx, primary), chance(p, ctx, primary, MODELS[model]), use)


GRID = [("meta", {"primary": r, "model": m, "use": "size"}, meta) for r in PRIMARY for m in MODELS] + \
       [("meta", {"primary": r, "model": m, "use": "veto"}, meta) for r in ("tsmom", "reversal") for m in MODELS]


def table(p, ctx, start: int, **cost) -> list[dict]:
    """Per trial from row `start`: the metrics of the book (`meta`), of its rule alone (`rule`) and of the rule scaled
    down to the book's average gross (`same_gross`); and how good p is on the bets: `won`, the share of them that made
    money, AUC (one row one vote, and by money), and the log loss by money next to the one of `base_rate`."""
    from sklearn.metrics import log_loss, roc_auc_score
    run = lambda w: lab.evaluate(p, w, start=start, R=ctx["R"], **cost)["metrics"]  # noqa: E731
    out = []
    for _, params, fn in GRID:
        name, b = params["primary"], bets(p, ctx, params["primary"])
        q, base = (chance(p, ctx, name, m) for m in (MODELS[params["model"]], base_rate))
        ok = np.isfinite(q) & np.isfinite(b["y"])
        ok[:start] = False
        y, w = b["y"][ok] > 0, money(b["y"][ok])
        m, same = run(fn(p, ctx, **params)), np.where(p.hole[:, None], np.nan, b["book"])
        same *= m["gross"] / run(same)["gross"]
        out.append({**params, "meta": m, "rule": run(PRIMARY[name][0](p, ctx)), "same_gross": run(same),
                    "bets": len(y), "won": y.mean(), "auc": roc_auc_score(y, q[ok]),
                    "auc_money": roc_auc_score(y, q[ok], sample_weight=w),
                    "log_loss": log_loss(y, q[ok], sample_weight=w),
                    "log_loss_base": log_loss(y, base[ok], sample_weight=w)})
    return out
