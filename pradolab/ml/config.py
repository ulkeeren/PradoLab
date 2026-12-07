"""Settings of one training run, with a one-line explanation each (the UI shows them next to the inputs)."""
import math
from dataclasses import dataclass

from ..backtest.overfit import MAX_SPLITS

from .features import LOOKBACK
from .events import SAMPLINGS
from .weights import MODES as WEIGHTS

MODELS = ("xgboost", "lightgbm")
HOLDOUT = 0.2  # last share of the data's time span: scored at the end, never used for early stopping, CV or tuning
VALID = 0.15  # last share of each training set: early stopping watches it


@dataclass(frozen=True)
class Param:
    name: str
    default: float | None  # None: derived from other settings in resolve()
    lo: float
    hi: float
    is_int: bool
    group: str  # label | weights | features | cv | model | strategy
    doc: str
    models: tuple = MODELS  # model params: the libraries that have it


PARAMS = (
    Param("pt", 1.0, 0.1, 10, False, "label", "Profit-take barrier: this many volatility units above the entry close "
          "(1 unit = per-bar volatility x sqrt(max bars), the move expected over the horizon)."),
    Param("sl", 1.0, 0.1, 10, False, "label", "Stop-loss barrier: this many volatility units below the entry close."),
    Param("max_bars", 20, 1, 500, True, "label", "Vertical barrier: the label ends after this many bars if no price "
          "barrier was hit; it is then 1 if the return is positive."),
    Param("vol_span", 50, 5, 1000, True, "label", "Bars of 1-bar returns behind the rolling volatility that sizes "
          "the barriers."),
    Param("cusum_k", 2.0, 0.1, 50, False, "label", "Event sampling cusum_vol: a CUSUM event fires once the summed "
          "bar log returns move this many rolling volatilities (vol_span) up or down since the last event."),
    Param("cusum_h", 0.005, 1e-5, 1, False, "label", "Event sampling cusum_fixed: the same with a fixed threshold, as a "
          "log return (0.005 = about 0.5%)."),
    Param("ffd_d", 0.0, 0, 2, False, "features", "Adds the feature ffd: the log close fractionally differenced by "
          "this d (0 = off). Small d keeps the price level's memory, large d approaches returns; `python -m "
          "pradolab.ml fracdiff` finds the smallest d that is stationary. Its window (~hundreds of bars) also widens "
          "the default embargo."),
    Param("micro_window", 0, 0, 100, True, "features", "Adds the microstructure features (Roll and Corwin-Schultz "
          "spreads, Kyle's lambda, Amihud illiquidity, VPIN) over this many bars; 0 = off. At most 100, the feature "
          "warm-up the default embargo already covers. vpin is VPIN only on dollar bars (one volume bucket per bar); "
          "on other bars it is the one-sided share of the volume over the window."),
    Param("folds", 5, 2, 20, True, "cv", "Purged k-fold: the samples before the holdout are cut into this many time "
          "blocks; each block is predicted by a model trained on the others."),
    Param("embargo", None, 0, 5000, True, "cv", "Bars after each test block left out of training: their features and "
          "barrier volatility still contain the test block's prices. Empty = the longest of 100 (the feature "
          "windows), vol_span and the ffd window."),
    Param("cpcv_groups", 0, 0, 30, True, "cv", "Combinatorial purged CV (AFML ch. 12) on top: the development samples "
          "in this many groups, every choice of cpcv_k of them tested once; gives C(N-1, k-1) full backtest paths and "
          "the spread of their Sharpe ratios instead of one number. 0 = off."),
    Param("cpcv_k", 2, 1, 29, True, "cv", "Test groups per CPCV split (N = 6, k = 2: 15 splits, 5 paths)."),
    Param("learning_rate", 0.05, 0.001, 1, False, "model", "Shrinkage: each tree adds only this share of its fit. "
          "Lower needs more trees but usually generalises better."),
    Param("n_estimators", 1000, 1, 20000, True, "model", "Most boosting rounds (trees). A ceiling: early stopping "
          "keeps the round with the best validation loss."),
    Param("early_stopping_rounds", 50, 1, 2000, True, "model", "Stop when the validation log loss has not improved "
          "for this many rounds."),
    Param("max_depth", 3, 1, 12, True, "model", "Deepest a tree may grow; depth d can model interactions of d "
          "features. 2-4 suits noisy market data.", ("xgboost",)),
    Param("num_leaves", 7, 2, 1024, True, "model", "Most leaves per tree (LightGBM grows the best leaf first); 7 is "
          "about a depth-3 tree.", ("lightgbm",)),
    Param("min_child_weight", 10, 0, 10000, False, "model", "Smallest hessian sum in a leaf, about samples x p(1-p): "
          "larger values forbid leaves fit on a handful of samples.", ("xgboost",)),
    Param("min_data_in_leaf", 100, 1, 100000, True, "model", "Fewest samples a leaf may hold: larger = smoother, "
          "less overfit.", ("lightgbm",)),
    Param("subsample", 0.8, 0.1, 1, False, "model", "Share of the rows each tree is fit on, drawn at random per "
          "tree; the noise reduces overfit."),
    Param("colsample", 0.8, 0.1, 1, False, "model", "Share of the features each tree may use."),
    Param("reg_alpha", 0.0, 0, 1000, False, "model", "L1 penalty on leaf values: pushes small ones to exactly 0."),
    Param("reg_lambda", 1.0, 0, 1000, False, "model", "L2 penalty on leaf values: leaves with few samples move the "
          "prediction less."),
    Param("decay", 1.0, -0.99, 1, False, "weights", "Time decay of the sample weights: 1 = none; 0.5 = the oldest "
          "sample weighs half as much as the newest (linear in cumulative uniqueness); below 0 = the oldest share "
          "(e.g. -0.3: 30%) gets no weight. Training only, over each training set; with every weighting, none included."),
    Param("seed", 42, 0, 2 ** 31 - 1, True, "model", "Seed of the row and feature sampling: same data + settings + "
          "seed = the same model."),
    Param("band", 0.05, 0, 0.49, False, "strategy", "Long when P(up) > 0.5 + band, short when < 0.5 - band, flat "
          "between: a wider band trades less."),
    Param("fee_bps", 5.0, 0, 100, False, "strategy", "Fee per fill, bps of notional (Binance USDT-M taker: 5)."),
    Param("slippage_bps", 1.0, 0, 100, False, "strategy", "Slippage per fill against you, bps."),
)
BY_NAME = {p.name: p for p in PARAMS}
DATA_KEYS = ("exchange", "symbol", "start", "end", "kind", "size_mode", "size", "holdout_from")


def resolve(req: dict) -> dict:
    """Validated settings: every Param (default when missing or empty), the model, the data fields as given
    (holdout_from: ms where the holdout starts, set by dataset.bar_size) and the MLflow experiment name."""
    model = req.get("model") or MODELS[0]
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    out = {"model": model}
    for p in PARAMS:
        v = req.get(p.name)
        if v is None or v == "":
            v = embargo(out) if p.default is None else p.default  # None: the embargo
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{p.name} must be a number, got {v!r}") from None
        if not p.lo <= v <= p.hi or (p.is_int and v != int(v)):
            raise ValueError(f"{p.name} must be {'an integer' if p.is_int else 'a number'} in [{p.lo:g}, {p.hi:g}], "
                             f"got {v:g}")
        out[p.name] = int(v) if p.is_int else v
    for k in DATA_KEYS:
        if k in req:
            out[k] = req[k]
    out["sampling"] = req.get("sampling") or "every"
    if out["sampling"] not in SAMPLINGS:
        raise ValueError(f"sampling must be one of {SAMPLINGS}, got {out['sampling']!r}")
    if out["cpcv_groups"] and not 1 <= out["cpcv_k"] < out["cpcv_groups"]:
        raise ValueError(f"CPCV needs 1 <= cpcv_k < cpcv_groups, got {out['cpcv_k']} of {out['cpcv_groups']}")
    if out["cpcv_groups"] and math.comb(out["cpcv_groups"], out["cpcv_k"]) > MAX_SPLITS:
        raise ValueError(f"CPCV {out['cpcv_groups']} groups, {out['cpcv_k']} tested: "
                         f"{math.comb(out['cpcv_groups'], out['cpcv_k']):,} splits, at most {MAX_SPLITS}")
    out["weights"] = req.get("weights") or "none"
    if out["weights"] not in WEIGHTS:
        raise ValueError(f"weights must be one of {WEIGHTS}, got {out['weights']!r}")
    symbol = str(req.get("symbol") or "").upper()
    out["experiment"] = str(req.get("experiment") or "").strip()[:80] or f"{symbol}-{req.get('kind') or 'dollar'}"
    return out


def embargo(cfg: dict) -> int:
    """Default embargo in bars: the longest look-back of the features (100), the volatility window and the ffd window."""
    from .fracdiff import weights
    return max(LOOKBACK, cfg["vol_span"], len(weights(cfg["ffd_d"])) - 1 if cfg.get("ffd_d", 0) > 0 else 0)


def for_model(cfg: dict) -> dict:
    """The settings without the other library's own (what MLflow logs as a run's params)."""
    return {k: v for k, v in cfg.items() if k not in BY_NAME or cfg["model"] in BY_NAME[k].models}


def meta() -> list[dict]:
    return [{"name": p.name, "default": p.default, "min": p.lo, "max": p.hi, "int": p.is_int, "group": p.group,
             "doc": p.doc, "models": list(p.models)} for p in PARAMS]


WEIGHT_DOCS = {  # one line each, next to the UI's weights choice (weights.py has the details)
    "none": "Every sample counts the same (overlapping labels are counted again and again).",
    "uniqueness": "Each sample weighs its average uniqueness: the mean of 1 / (labels open) over its bars.",
    "return": "Each sample weighs |sum of its bars' returns, each split among the labels open on it|: big, rarely "
              "shared moves count most.",
    "seqboot": "Each training set is a sequential bootstrap: draws favour samples that overlap the drawn ones least.",
}

SAMPLING_DOCS = {  # one line each, next to the UI's sampling choice (events.py has the details)
    "every": "Every bar is a sample (classifier); in meta-labeling, every entry or flip of the primary is a bet.",
    "cusum_vol": "Only bars where a CUSUM filter fires: the price moved cusum_k rolling volatilities since the last "
                 "event. Meta-labeling: those events while the primary holds a position.",
    "cusum_fixed": "The same with a fixed threshold cusum_h (a log return).",
}
