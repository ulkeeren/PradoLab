"""Meta-labeling (López de Prado, AFML §3.6-3.7) with bet sizes from the predicted probability (AFML ch. 10).

A primary model decides the side of each bet; a secondary (meta) model learns which of those bets to take.
- Primaries: a rule strategy on one symbol's bars (backtest/strategies.py), or the TG-8 pairs / PCA-residual rules on
  the cross-sectional panel (backtest/statarb.py), where each pair and each residual portfolio is one ETF-trick
  series (backtest/etf.py). A bet starts on the row where the primary opens or flips a position.
- Labels (side-aware triple barrier): from the bet's decision close, follow the instrument in the bet's direction
  (side x log return). Profit take `pt` and stop `sl` are in units of the rolling volatility x sqrt(max_bars), as in
  labels.py; the vertical barrier is `max_bars` rows later (or the end of the pair's fold). For a short bet the
  profit take is below the entry. The meta label (`label_rule`, LABEL_RULES):
  - "take" (default): 1 when the profit take is hit first and the return there still beats the round-trip costs
    (2 x (fee + slippage) x the instrument's gross notional), else 0. A bet that runs out of time is a 0, even in profit;
  - "profit" (AFML Snippet 3.7): 1 when the return at the first touch, whichever barrier, beats the costs.
- Secondary model: XGBoost or LightGBM (models.py) on causal features at the decision close (features.py on the
  symbol's bars, or its price-only columns on an ETF series) plus the primary's own state (its z or s-score, or how
  far the price is from its moving averages), the side and the rows since its previous bet. Same purged k-fold with
  embargo and time holdout as train.py: out-of-fold probabilities on the development bets, a final model on all of
  them scored once on the holdout bets.

Three ways to trade the same bets, each one trial, after costs (engine.backtest for a symbol, etf for baskets):
- primary: every bet at size 1;
- filter: the bets the meta model gives p > 0.5, at size 1;
- sized: every bet at max(0, 2 Phi(z) - 1) with z = (p - 0.5) / sqrt(p (1 - p)); the averaged position below is
  optionally rounded to `step`.
  Negative sizes are cut to 0: a 0 label means "this bet does not reach its profit take", not "the other side does".
A bet is held from its decision close until its barrier touch. Where bets on one instrument overlap, the position is
the average side x size of the active ones (AFML's averaging of active bets); a bet of size 0 is not active.

Scores per trial and segment (dev = out of fold, holdout): precision, recall and F1 of "take the bet" against the
meta label, bets taken, return after and before costs, Sharpe, PSR. The Deflated Sharpe counts every trial run on the
same data, whatever its primary, settings, label rule, barriers or costs (fingerprint: the data only, across runs);
the holdout's also counts the classifier's looks at the same holdout. PBO runs across this run's trials. MLflow: one parent run (run_type meta) with details.json for the UI, one child run
(run_type meta_trial) per trial.
"""
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from ..backtest import statarb
from ..backtest.data import DAY_MS, Bars
from ..backtest.engine import YEAR_MS, backtest, log_returns
from ..backtest.etf import etf, pair_baskets, residual_baskets
from ..backtest.indicators import rolling_std
from ..backtest.overfit import moments, pbo, psr
from ..backtest.strategies import STRATEGIES
from . import dataset, events, models, tracking, train, weights
from .events import average_active  # noqa: F401 (meta.average_active)
from .features import NAMES, features
from .labels import LOWER, UPPER, VERTICAL

VARIANTS = ("primary", "filter", "sized")
LABEL_RULES = ("take", "profit")  # 1 = profit take hit first (after costs) / in profit at the first touch (AFML 3.7)
SEGMENTS = ("dev", "holdout")
SERIES = ("ret_1", "ret_5", "ret_20", "ret_50", "vol_20", "vol_100", "dur_rel", "ma_20", "ma_100", "rsi_14", "stoch_20")
PANEL = {"pairs": {"entry": 2.0, "exit": 0.0, "stop": 4.0, "n_pairs": 5},
         "pca": {"k": 1, "window": 400, "entry": 1.25, "exit": 0.5}}
INTS = ("n_pairs", "k", "window")
MAX_CELLS = 25_000_000  # T x N x N per float array (~200 MB): the UI runs next to the recorder
CHART_POINTS = 1500
_erf = np.vectorize(math.erf, otypes=[float])  # without otypes an empty array is an error


def bet_size(p, step: float = 0.0) -> np.ndarray:
    """AFML ch. 10: z = (p - 0.5) / sqrt(p (1 - p)) tests "this bet wins more often than it loses"; the size
    2 Phi(z) - 1 = erf(z / sqrt 2) is in [-1, 1]: 0 at p = 0.5, gentler than the line 2p - 1 near it (slope 1.6 vs 2),
    steepest around p = 0.9 (sqrt(p (1 - p)) shrinks), then flat towards 1 (Phi saturates). `step` > 0 rounds it to a
    multiple of step (fewer tiny resizes)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    m = _erf((p - 0.5) / np.sqrt(p * (1 - p)) / math.sqrt(2))
    return np.round(m / step) * step if step > 0 else m


def side_labels(value, t0, inst, side, end, sigma, pt: float, sl: float, max_bars: int, cost, rule: str = "take"):
    """(y, t1, touch, ret) per bet on value[:, inst]: meta label, row of the touch, which barrier, and the return in
    the bet's direction at the touch after the round-trip `cost`. Bets with no row ahead or no volatility: t1 = -1."""
    if max_bars < 1 or not (pt > 0 and sl > 0):
        raise ValueError("max_bars must be >= 1 and pt, sl > 0")
    if rule not in LABEL_RULES:
        raise ValueError(f"label rule must be one of {LABEL_RULES}, got {rule!r}")
    n = len(t0)
    y, t1, touch, ret = np.zeros(n, np.int64), np.full(n, -1, np.int64), np.zeros(n, np.int8), np.full(n, np.nan)
    for e in range(n):
        a, b, m = int(t0[e]), min(int(t0[e]) + max_bars, int(end[e])), int(inst[e])
        width = sigma[e] * math.sqrt(max_bars)
        if b <= a or not width > 0:
            continue
        r = side[e] * np.log(value[a + 1:b + 1, m] / value[a, m])
        up, dn = np.flatnonzero(r >= pt * width), np.flatnonzero(r <= -sl * width)
        iu, idn = (up[0] if len(up) else len(r)), (dn[0] if len(dn) else len(r))
        j = min(iu, idn, len(r) - 1)
        touch[e] = UPPER if iu < idn else LOWER if idn < iu else VERTICAL
        ret[e] = r[j] - cost[e]
        y[e] = int(ret[e] > 0 and (touch[e] == UPPER or rule == "profit"))
        t1[e] = a + j + 1
    return y, t1, touch, ret


# --- primaries ------------------------------------------------------------------------------------------------------

@dataclass
class Primary:
    name: str  # e.g. "sma_cross fast=10 slow=30"
    kind: str  # a strategy name, "pairs" or "pca"
    params: dict
    t: np.ndarray  # [T] ms of each row's close
    value: np.ndarray  # [T x M] each instrument's value: a symbol's close or an ETF series (NaN where it does not exist)
    gross: np.ndarray  # [T x M] notional traded per $1 of the instrument (round-trip costs of the labels)
    t0: np.ndarray  # bets, sorted by t0: decision row
    inst: np.ndarray  # instrument
    side: np.ndarray  # +1 / -1
    end: np.ndarray  # last row the bet may run to
    X: np.ndarray  # features at the decision close
    names: list
    run: object = field(repr=False)  # (x [T x M] positions, a, b, costs: bool) -> equity on rows a .. b - 1
    instruments: list = field(default_factory=list)  # [M] names


def _label(kind, params):
    return " ".join([kind, *(f"{k}={v:g}" for k, v in params.items())])


def _since(t0, inst, start):
    """Rows since the previous bet on the same instrument (or since the instrument's first row)."""
    out = np.zeros(len(t0))
    last = dict(enumerate(start))
    for e in np.argsort(t0, kind="stable"):
        out[e] = t0[e] - last[inst[e]]
        last[inst[e]] = t0[e]
    return out


def _sorted(t0, inst, *cols):
    o = np.lexsort((inst, t0))
    return [np.asarray(c)[o] for c in (t0, inst, *cols)]


def series_features(t, value) -> np.ndarray:
    """[T x len(SERIES)] price-only features (features.py) of an ETF series, NaN outside its life."""
    out = np.full((len(t), len(SERIES)), np.nan)
    live = np.flatnonzero(np.isfinite(value))
    if not len(live):
        return out
    a, b = live[0], live[-1] + 1
    v, one = value[a:b], np.ones(b - a)
    bars = Bars("ETF", "etf", 0.0, t[a:b], t[a:b], v, v, v, v, one.astype(np.int64), 0 * one, 0 * one, one, one)
    out[a:b] = features(bars)[:, [NAMES.index(n) for n in SERIES]]
    return out


def _event_bets(series, pos, cfg):
    """Rows of `series` where cfg's CUSUM filter fires while the primary holds a position (pos != 0 there)."""
    ev = events.sample(series, cfg)
    return ev[pos[ev] != 0]


def _with_events(name: str, cfg: dict | None) -> str:
    mode = (cfg or {}).get("sampling", "every")
    return name if mode == "every" else f"{name} events={mode}"


def rule_primary(bars, strategy: str, params: dict | None = None, market=None, fee_bps: float = 5.0,
                 slippage_bps: float = 1.0, sampling: dict | None = None) -> Primary:
    """A rule strategy on one symbol's bars; its state features are its oscillators (e.g. the z-score) and the log
    distance of the close from each of its overlays (e.g. the moving averages). Bets: its entries and flips, or with
    event sampling (`sampling` = a cfg with sampling, cusum_k, cusum_h, vol_span) the CUSUM events of the close while
    it holds a position."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; one of {sorted(STRATEGIES)}")
    st = STRATEGIES[strategy]
    params = st.resolve(params)
    sig = st.run(bars, params)
    pos = sig.position
    t0 = np.flatnonzero((pos != 0) & (pos != np.r_[0.0, pos[:-1]]))
    if (sampling or {}).get("sampling", "every") != "every":
        t0 = _event_bets(bars.close, pos, sampling)
    with np.errstate(divide="ignore", invalid="ignore"):
        state = {**{f"state_{k}": v for k, v in sig.panel.items()},
                 **{f"dist_{k}": np.log(bars.close / v) for k, v in sig.overlays.items()}}
    names = [*NAMES, *(k.replace(" ", "_") for k in state), "side", "since"]
    side = np.sign(pos[t0])
    X = np.column_stack([features(bars)[t0], *(v[t0] for v in state.values()), side, _since(t0, 0 * t0, [0])])
    n = len(bars)

    def run(x, a, b, costs):
        c = (fee_bps, slippage_bps) if costs else (0.0, 0.0)
        return backtest(bars[a:b], x[a:b, 0], fee_bps=c[0], slippage_bps=c[1], market=market).equity

    return Primary(_with_events(_label(strategy, params), sampling), strategy, params, bars.t_close, bars.close[:, None],
                   np.ones((n, 1)), t0,
                   np.zeros(len(t0), np.int64), side, np.full(len(t0), n - 1), X, names, run, [bars.symbol])


@dataclass
class PanelData:
    """The TG-8 panel: prices on the common clock, fills, funding and the walk-forward folds."""
    t: np.ndarray
    symbols: list
    price: np.ndarray
    returns: np.ndarray  # log returns, NaN after recording gaps
    fill: np.ndarray | None  # [T x N] fill price of a decision at each row (statarb.fill_prices)
    markets: dict
    folds: list
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            self.logp = np.log(self.price)
        self._memo = {}

    def memo(self, key, fn):
        if key not in self._memo:
            self._memo[key] = fn()
        return self._memo[key]


def load_panel(root, exchange: str, start_ms: int, end_ms: int, top: int = 40, bars_per_day: float = 1000.0,
               every: int = 5, max_fill_delay_s: float = 60.0, formation_days: float = 2, trading_days: float = 1,
               funding: bool = True) -> PanelData:
    """The TG-8 setup (statarb.main): day panels cached under ROOT/ml/panel, every `every`-th bar, fills at the first
    trade after each close, universe and clock size from the first day."""
    from ..backtest.market import load_markets
    start_ms -= start_ms % DAY_MS
    panel = statarb.load_days(root, exchange, start_ms, end_ms, top, bars_per_day,
                              os.path.join(root, "ml", "panel")).every(every)
    t = panel.t_close
    markets = load_markets(root, exchange, panel.symbols, int(t[0]), int(t[-1]), funding=funding)
    folds = statarb.walk_forward(t, formation_days, trading_days)
    if not folds:
        raise ValueError("the panel is shorter than one formation window")
    info = {"exchange": exchange, "top": top, "bars_per_day": bars_per_day, "every": every, "rows": len(t),
            "symbols": len(panel.symbols), "threshold": panel.threshold, "gaps": int(panel.gap.sum()),
            "start": int(t[0]), "end": int(t[-1]), "funding": all(m.funding_known for m in markets.values())}
    return PanelData(t, list(panel.symbols), panel.price, panel.returns, statarb.fill_prices(panel, max_fill_delay_s * 1e3),
                     markets, folds, info)


def _panel_primary(pd: PanelData, kind, params, value, wts, scale, t0, inst, side, state, end, start, fee_bps,
                   slippage_bps, instruments, sampling=None) -> Primary:
    t0, inst, side, state, end = _sorted(t0, inst, side, state, end)
    feats = {m: series_features(pd.t, value[:, m]) for m in np.unique(inst)}
    X = np.array([feats[m][t] for t, m in zip(t0, inst)]).reshape(len(t0), len(SERIES))
    X = np.column_stack([X, state, side, _since(t0, inst, start)])
    gross = np.abs(wts).sum(axis=2).T  # [T x M]

    def run(x, a, b, costs):
        w = np.einsum("tm,mtn->tn", x[a:b] * scale[a:b, None], wts[:, a:b])
        w /= np.maximum(np.abs(w).sum(axis=1), 1.0)[:, None]  # gross capped at 1 (TG-8: 1 / max(size, gross))
        reb = (x[a:b] != np.vstack([np.zeros((1, x.shape[1])), x[a:b - 1]])).any(axis=1)
        c = (fee_bps, slippage_bps) if costs else (0.0, 0.0)
        return etf(pd.t[a:b], pd.price[a:b], w, fee_bps=c[0], slippage_bps=c[1], symbols=pd.symbols,
                   markets=pd.markets, rebalance=reb, fill_price=None if pd.fill is None else pd.fill[a:b]).value

    return Primary(_with_events(_label(kind, params), sampling), kind, params, pd.t, value, gross, t0, inst, side, end, X,
                   [*SERIES, "zscore" if kind == "pairs" else "sscore", "side", "since"], run, instruments)


def pairs_primary(pd: PanelData, entry=2.0, exit=0.0, stop=4.0, n_pairs=5, fee_bps=5.0, slippage_bps=1.0,
                  sampling: dict | None = None) -> Primary:
    """TG-8 pairs: each fold's first n_pairs Engle-Granger pairs as spread series (etf.pair_baskets), re-set to
    1/(1+b) : b/(1+b) at each entry as TG-8 sizes it; a bet is a z-score entry (or, with event sampling, a CUSUM
    event of the spread series while the pair is open), its side the spread position (+1 = long i against j);
    1 / n_pairs of the capital per pair."""
    params = {"entry": entry, "exit": exit, "stop": stop, "n_pairs": int(n_pairs)}
    cands = pd.memo("cands", lambda: statarb.pair_candidates(pd.logp, pd.folds, pd.returns))
    pairs = [(f, i, j, alpha, beta, sigma) for f, c in enumerate(cands) for i, j, alpha, beta, sigma, _ in c[:n_pairs]]
    resets = np.zeros((len(pd.t), len(pairs)), dtype=bool)
    pos_all, z_all = np.zeros(resets.shape), np.full(resets.shape, np.nan)
    for m, (f, i, j, alpha, beta, sigma) in enumerate(pairs):
        _, b, c = pd.folds[f]
        z, fresh = statarb.pair_z(pd.logp, pd.returns, b, c, i, j, alpha, beta, sigma)
        pos = statarb.pair_positions(z, fresh, entry, exit, stop)
        pos_all[b:c, m], z_all[b:c, m] = pos, z
        resets[b + np.flatnonzero((pos != 0) & (pos != np.r_[0.0, pos[:-1]])), m] = True
    value, wts, _ = pd.memo(("pairs", n_pairs, entry, exit, stop), lambda: pair_baskets(
        pd.t, pd.price, pd.folds, cands, n_pairs, pd.fill, resets, pd.symbols, pd.markets))
    t0, inst, end, start = [], [], [], []
    for m, (f, *_rest) in enumerate(pairs):
        _, b, c = pd.folds[f]
        k = np.flatnonzero(resets[:, m]) if (sampling or {}).get("sampling", "every") == "every" else \
            _event_bets(np.where(np.arange(len(pd.t)) < c, value[:, m], np.nan), pos_all[:, m], sampling)
        k = k[(k >= b) & (k < c)]
        t0 += k.tolist(); inst += [m] * len(k); end += [c - 1] * len(k)  # noqa: E702
        start.append(b)
    t0, inst = np.array(t0, np.int64), np.array(inst, np.int64)
    scale = np.full(len(pd.t), 1.0 / n_pairs)
    return _panel_primary(pd, "pairs", params, value, wts, scale, t0, inst, pos_all[t0, inst], z_all[t0, inst],
                          np.array(end, np.int64), start, fee_bps, slippage_bps,
                          [f"{pd.symbols[i]}/{pd.symbols[j]} b={beta:.2f} fold {f + 1}" for f, i, j, _, beta, _ in pairs],
                          sampling)


def pca_primary(pd: PanelData, k=1, window=400, entry=1.25, exit=0.5, fee_bps=5.0, slippage_bps=1.0,
                sampling: dict | None = None) -> Primary:
    """TG-8 PCA residuals (Avellaneda-Lee): each symbol's factor-neutral residual portfolio as a series
    (etf.residual_baskets, re-hedged when a bet opens); a bet is an s-score entry; $1 per bet out of the fold's
    universe size."""
    params = {"k": int(k), "window": int(window), "entry": entry, "exit": exit}
    s, h, sizes = pd.memo(("pca", k, window), lambda: statarb.pca_scores(pd.logp, pd.folds, k, window, pd.returns))
    states = statarb.pca_states(s, pd.folds, entry, exit)
    prev = np.vstack([np.zeros((1, states.shape[1])), states[:-1]])
    scale, end_row = np.zeros(len(pd.t)), np.zeros(len(pd.t), np.int64)
    for (_, b, c), size in zip(pd.folds, sizes):
        prev[b] = 0  # each fold starts flat
        scale[b:c], end_row[b:c] = 1.0 / max(size, 1), c - 1
    entries = (states != 0) & (states != prev)
    value, wts = residual_baskets(pd.t, pd.price, h, entries, pd.fill, pd.symbols, pd.markets)
    if (sampling or {}).get("sampling", "every") == "every":
        t0, inst = np.nonzero(entries)
    else:  # CUSUM events of each residual series while its symbol holds a position
        bets = [(t, m) for m in range(len(pd.symbols)) for t in _event_bets(value[:, m], states[:, m], sampling)]
        t0, inst = (np.array(x, np.int64) for x in zip(*bets)) if bets else (np.zeros(0, np.int64),) * 2
    start = [pd.folds[0][1]] * len(pd.symbols)
    return _panel_primary(pd, "pca", params, value, wts, scale, t0, inst, states[t0, inst], s[t0, inst], end_row[t0],
                          start, fee_bps, slippage_bps, [f"{s} residual" for s in pd.symbols], sampling)


def holdout_from(pd: PanelData) -> int:
    """The panel's holdout starts after the first 1 - HOLDOUT of its time (its universe and clock come from day 1)."""
    return int(pd.t[0] + (pd.t[-1] - pd.t[0]) * (1 - dataset.HOLDOUT))


def parse_primary(spec: str) -> tuple[str, dict]:
    """"sma_cross:fast=10,slow=30" -> ("sma_cross", {"fast": 10.0, "slow": 30.0})."""
    name, _, rest = spec.strip().partition(":")
    params = {}
    for item in filter(None, (x.strip() for x in rest.split(","))):
        k, sep, v = item.partition("=")
        try:
            params[k.strip()] = float(v)
        except ValueError:
            sep = ""
        if not sep:
            raise ValueError(f"bad primary {spec!r}: expected name:key=value,key=value")
    return name.strip(), params


def _check_panel(name: str, p: dict, pd: PanelData):
    """ValueError for settings the rules cannot use, or a panel whose T x N x N arrays (PCA hedges, basket weights)
    would not fit: the UI runs on the recorder's machine."""
    n_rows, n = pd.price.shape
    bad = [k for k in INTS if k in p and (not math.isfinite(p[k]) or p[k] != int(p[k]))]
    if bad:
        raise ValueError(f"{name}: {', '.join(bad)} must be whole numbers")
    if name == "pairs":
        ok = 1 <= p["n_pairs"] <= 20 and 0 < p["entry"] < p["stop"] and 0 <= p["exit"] < p["entry"]
        need, width = "1 <= n_pairs <= 20 and 0 <= exit < entry < stop", max(n, len(pd.folds) * p["n_pairs"])
    else:
        ok = 1 <= p["k"] <= n - 3 and 20 <= p["window"] <= n_rows and 0 <= p["exit"] < p["entry"]
        need, width = f"1 <= k <= {n - 3} (symbols - 3), 20 <= window <= {n_rows} rows and 0 <= exit < entry", n
    if not ok:
        raise ValueError(f"{name}: need {need}; got {p}")
    if n_rows * n * width > MAX_CELLS:
        raise ValueError(f"panel too large for {name}: {n_rows:,} rows x {n} symbols x {width} = "
                         f"{n_rows * n * width:,} cells (at most {MAX_CELLS:,}): use fewer days or symbols, or a "
                         f"larger 'every'")


def make_primary(name: str, params: dict, cfg: dict, bars=None, market=None, panel: PanelData | None = None) -> Primary:
    costs = {"fee_bps": cfg["fee_bps"], "slippage_bps": cfg["slippage_bps"]}
    if name in PANEL:
        if panel is None:
            raise ValueError(f"{name} trades the cross-sectional panel, not one symbol's bars")
        unknown = set(params) - set(PANEL[name])
        if unknown:
            raise ValueError(f"{name} has no parameter(s) {sorted(unknown)}; it takes {sorted(PANEL[name])}")
        p = {**PANEL[name], **params}
        _check_panel(name, p, panel)
        p = {k: int(v) if k in INTS else float(v) for k, v in p.items()}
        return (pairs_primary if name == "pairs" else pca_primary)(panel, **p, **costs, sampling=cfg)
    if bars is None:
        raise ValueError(f"{name} is a single-symbol rule: give bars, not the panel")
    return rule_primary(bars, name, params, market, **costs, sampling=cfg)


# --- evaluation -----------------------------------------------------------------------------------------------------

def predict(ds, sp, cfg, progress=None) -> dict:
    """Out-of-fold probabilities on the development bets, the final model's on the holdout bets (it never sees them),
    and the baselines' scores."""
    cv = train.cross_validate(ds, sp, cfg, progress, explain=False)
    p = cv["p"]
    k = len(sp.folds)  # the final model's generators come after the folds'
    fit_i, val_i = dataset.inner_split(sp.dev, ds.t0, ds.t1)
    final = models.fit(cfg["model"], ds.X[fit_i], ds.y[fit_i], ds.X[val_i], ds.y[val_i], cfg, ds.names,
                       train.fit_weights(ds, fit_i, cfg, (k, 0)), train.fit_weights(ds, val_i, cfg, (k, 1), draw=False))
    dev, h = sp.dev, sp.holdout
    p["model"][h] = final.predict(ds.X[h])
    w_dev = train.fit_weights(ds, dev, cfg, (k, 2))
    p["logistic"][h] = models.logistic(ds.X[dev], ds.y[dev], ds.X[h], w_dev)
    p["majority"][h] = train._base_rate(ds.y[dev], w_dev)
    holdout, holdout_u = train._scores(ds.y, p, h, ds)
    return {"p": p["model"], "cv": cv["cv"], "cv_u": cv["cv_u"], "holdout": holdout, "holdout_u": holdout_u,
            "w_dev": w_dev,
            "trees": final.curve["trees"], "gain": dict(zip(ds.names, (final.gain() / max(final.gain().sum(), 1e-12)).tolist()))}


def classify(y, take) -> dict:
    tp, n_take, n_pos = int((take & (y == 1)).sum()), int(take.sum()), int((y == 1).sum())
    prec = tp / n_take if n_take else math.nan
    rec = tp / n_pos if n_pos else math.nan
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else math.nan
    return {"precision": prec, "recall": rec, "f1": f1, "bets": n_take, "winners": n_pos}


def _per_year(t, a, b):
    span = (t[b - 1] - t[a]) / YEAR_MS
    return (b - a - 1) / span if span > 0 else math.nan


def _thin(t, *cols):
    keep = np.unique(np.r_[np.arange(0, len(t), max(1, math.ceil(len(t) / CHART_POINTS))), len(t) - 1])
    return [np.asarray(c)[keep] for c in (t, *cols)]


def evaluate(pr: Primary, cfg: dict, cut_ms: int, progress=None) -> dict:
    """Labels, meta model and the three ways to trade one primary's bets; raises ValueError with too few bets."""
    n_rows, n_inst = pr.value.shape
    cost = 2 * (cfg["fee_bps"] + cfg["slippage_bps"]) / 1e4 * pr.gross[pr.t0, pr.inst]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.diff(np.log(pr.value), axis=0, prepend=np.nan)
    sigma = np.full(len(pr.t0), np.nan)
    for m in np.unique(pr.inst):
        sel = pr.inst == m
        sigma[sel] = rolling_std(r[:, m], cfg["vol_span"])[pr.t0[sel]]
    y, t1, touch, ret = side_labels(pr.value, pr.t0, pr.inst, pr.side, pr.end, sigma, cfg["pt"], cfg["sl"],
                                    cfg["max_bars"], cost, cfg.get("label_rule", "take"))
    keep = (t1 >= 0) & np.isfinite(pr.X).all(axis=1)
    ds = dataset.Dataset(pr.X[keep], y[keep], pr.t0[keep], t1[keep], touch[keep], ret[keep], n_rows, pr.names)
    inst, side = pr.inst[keep], pr.side[keep]
    mode = cfg.get("weights", "none")
    ds = dataset.weigh(ds, r, mode, group=inst)  # per instrument: each has its own price path
    cut = int(np.searchsorted(pr.t[ds.t0], cut_ms))
    try:
        sp = dataset.split(ds.t0, ds.t1, cfg["folds"], cfg["embargo"], cut)
    except ValueError as e:
        raise ValueError(f"{pr.name}: {len(pr.t0)} bets, {len(ds)} with labels and features: {e}") from None
    out = predict(ds, sp, cfg, progress)
    p = out["p"]
    cut_row = int(np.searchsorted(pr.t, cut_ms))
    res = {"name": pr.name + ("" if mode == "none" else f" w={mode}"), "kind": pr.kind, "params": pr.params,
           "weights": mode, **weights.stats(out["w_dev"] if out["w_dev"] is not None else np.ones(len(sp.dev)),
                                            ds.u[sp.dev]),
           "instruments": n_inst, "bets": len(pr.t0),
           "labelled": len(ds), "dev": len(sp.dev), "holdout_bets": len(sp.holdout),
           "winners": float(ds.y.mean()), "touch": {k: float(np.mean(ds.touch == v)) for k, v in
                                                     (("upper", UPPER), ("lower", LOWER), ("vertical", VERTICAL))},
           "cv": out["cv"], "holdout": out["holdout"], "cv_u": out["cv_u"], "holdout_u": out["holdout_u"],
           "trees": out["trees"], "gain": out["gain"],
           "segments": {}, "returns": {}, "returns_gross": {}, "confusion": {}, "equity": {}, "sizes": {}}
    for seg, idx, a, b in (("dev", sp.dev, 0, cut_row), ("holdout", sp.holdout, cut_row, n_rows)):
        yy, pp = ds.y[idx], p[idx]
        sizes = {"primary": np.ones(len(idx)), "filter": (pp > 0.5).astype(float),
                 "sized": np.clip(bet_size(pp), 0.0, 1.0)}
        res["segments"][seg], res["returns"][seg], res["returns_gross"][seg], curves = {}, {}, {}, {}
        per_year = _per_year(pr.t, a, b)
        for v, size in sizes.items():
            x = average_active(n_rows, n_inst, ds.t0[idx], ds.t1[idx], inst[idx], side[idx] * size,
                               cfg.get("step", 0.0) if v == "sized" else 0.0)
            eq, eq0 = pr.run(x, a, b, True), pr.run(x, a, b, False)
            rets, gross = log_returns(eq), log_returns(eq0)
            sr, skew, kurt = moments(rets)
            res["returns"][seg][v], res["returns_gross"][seg][v] = rets, gross
            res["segments"][seg][v] = {
                **classify(yy, size > 0), "mean_size": float(size[size > 0].mean()) if (size > 0).any() else 0.0,
                "total_return": float(eq[-1] / eq[0] - 1), "return_before_costs": float(eq0[-1] / eq0[0] - 1),
                "sharpe": sr * math.sqrt(per_year) if math.isfinite(sr) else math.nan,
                "sharpe_gross": moments(gross)[0] * math.sqrt(per_year), "psr": psr(sr, len(rets), skew, kurt),
                "sr": sr, "skew": skew, "kurt": kurt, "t": len(rets), "sr_gross": moments(gross)[0],
                "skew_gross": moments(gross)[1], "kurt_gross": moments(gross)[2]}
            curves[v] = eq / eq[0]
        res["confusion"][seg] = {"primary": train.confusion(yy, np.ones(len(idx))), "meta": train.confusion(yy, pp)}
        res["sizes"][seg] = np.histogram(sizes["sized"], bins=10, range=(0, 1))[0].tolist()
        tt, *cc = _thin(pr.t[a:b], *curves.values())
        res["equity"][seg] = {"t": tt.tolist(), **{v: c.tolist() for v, c in zip(curves, cc)}}
    return res


# --- runs: MLflow and the Deflated Sharpe across them ---------------------------------------------------------------

def _deflate(root, fp: str, hk: str) -> tuple[dict, int, int]:
    """({child run id: {seg_dsr, seg_dsr_gross}}, trials, holdout looks) over every finished meta trial with this
    data fingerprint, as tracking.deflate does: N = every trial tried on these data, variance of their Sharpe ratios.
    The holdout's N also counts the classifier's looks at the same holdout (train runs and study evaluations)."""
    c = tracking.client(root)
    ids = [e.experiment_id for e in c.search_experiments()]
    runs = c.search_runs(ids, f"tags.run_type = 'meta_trial' and tags.fingerprint = '{fp}' and "
                              "attributes.status = 'FINISHED'", max_results=50000) if ids else []
    looks = len(runs) + sum(r["looks"] for r in tracking.list_runs(root) if r["hk"] == hk and r["status"] != "FAILED")
    out = {r.info.run_id: {} for r in runs}
    for seg, n in (("dev", len(runs)), ("holdout", looks)):
        for g in ("", "_gross"):
            ms = {r.info.run_id: {k: r.data.metrics.get(f"{seg}_{k}{g}") for k in ("sr", "skew", "kurt")}
                  | {"t": r.data.metrics.get(f"{seg}_t")} for r in runs}
            srs = [m["sr"] for m in ms.values() if m["sr"] is not None and math.isfinite(m["sr"])]
            for rid, m in ms.items():
                out[rid][f"{seg}_dsr{g}"] = tracking._dsr(m, n, srs)
    return out, len(runs), looks


def holdout_key(data: dict, cfg: dict) -> str:
    """The bars (or panel) and holdout window a run scores; for bars the same key as the classifier's runs
    (tracking.holdout_key), so looks at one holdout are counted across both."""
    if data.get("source") == "panel":
        return "|".join(["panel", *(str(data.get(k)) for k in ("exchange", "top", "bars_per_day", "every", "start",
                                                                 "end")), str(cfg.get("holdout_from"))])
    return tracking.holdout_key(data.get("symbol"), data.get("kind"), f"{float(data['threshold']):.10g}",
                                tracking.iso(data["start"]), tracking.iso(data["end"]), cfg.get("holdout_from"))


def fingerprint(data: dict, cfg: dict) -> str:
    """The data a run is scored on and nothing it chose: primaries, their settings, the label rule, the barriers and
    the cost assumption all change which bets are taken, so trials across them are one family for the DSR (a sweep
    over any of them is deflated, the conservative choice)."""
    return f"{data.get('source')}|{data.get('exchange')}|{holdout_key(data, cfg)}"


def run(primaries: list, cfg: dict, root, data: dict, progress=None, experiment: str | None = None,
        weightings: list | None = None) -> dict:
    """Evaluate every primary under every weighting (weights.MODES; default: cfg["weights"]), log the run and its
    trials to MLflow; returns what load() gives."""
    models.require()
    progress = progress or (lambda msg, frac: None)
    t_start = time.perf_counter()
    cut_ms = cfg["holdout_from"]
    results, skipped = [], []
    jobs = [(pr, wm) for pr in primaries for wm in (weightings or [cfg.get("weights", "none")])]
    for k, (pr, wm) in enumerate(jobs):
        progress(f"primary {k + 1}/{len(jobs)}: {pr.name} ({wm} weights)", 0.05 + 0.8 * k / len(jobs))
        try:
            results.append(evaluate(pr, {**cfg, "weights": wm}, cut_ms))
        except ValueError as e:
            skipped.append({"name": pr.name, "reason": str(e)})
    if not results:
        raise ValueError("no primary had enough bets: " + "; ".join(s["reason"] for s in skipped))
    trials = [(r, v) for r in results for v in VARIANTS]
    pbos = {f"pbo_{seg}{g}": pbo(np.column_stack([r[f"returns{g}"][seg][v] for r, v in trials]))
            for seg in SEGMENTS for g in ("", "_gross")}
    fp, hk = fingerprint(data, cfg), holdout_key(data, cfg)
    progress("logging to MLflow", 0.9)
    experiment = experiment or f"meta-{data.get('symbol') or 'panel'}-{data.get('kind') or 'statarb'}"
    params = {k: v for k, v in cfg.items() if k not in ("band", "experiment")}
    if weightings:
        params["weights"] = ",".join(weightings)
    name = ", ".join(r["name"] for r in results) + f" | label {cfg.get('label_rule', 'take')}"
    name += f" | {len(skipped)} skipped" if skipped else ""
    parent = tracking.start_run(root, experiment, name[:250], "meta", params=params,
                                tags={**{f"data_{k}": v for k, v in data.items()}, "fingerprint": fp, "holdout_key": hk,
                                      "git_commit": tracking.git_commit()["commit"] or ""})
    try:
        for r, v in trials:
            seg_m = {f"{seg}_{k}": val for seg in SEGMENTS for k, val in r["segments"][seg][v].items()
                     if isinstance(val, (int, float))}
            child = tracking.start_run(root, experiment, f"{r['name']} {v}", "meta_trial", parent=parent,
                                       params={**r["params"], "primary": r["kind"], "variant": v,
                                               "weights": r["weights"], "decay": cfg.get("decay", 1.0)},
                                       tags={"fingerprint": fp, "holdout_key": hk, "primary": r["name"], "variant": v})
            tracking.log(root, child, metrics={**seg_m, "cv_auc": r["cv"]["model"]["auc"],
                                               **{k: r[k] for k in ("weight_mean_uniqueness", "weight_ess")},
                                               "cv_logloss": r["cv"]["model"]["logloss"],
                                               "cv_auc_u": r["cv_u"]["model"]["auc"],
                                               "cv_logloss_u": r["cv_u"]["model"]["logloss"],
                                               "holdout_auc": r["holdout"]["model"]["auc"]})
            tracking.end_run(root, child)
            r.setdefault("runs", {})[v] = child
        details = {"created": int(time.time() * 1000), "data": data, "config": params, "fingerprint": fp, "holdout_key": hk,
                   "primaries": [{k: v for k, v in r.items() if k not in ("returns", "returns_gross")} for r in results],
                   "skipped": skipped, "n_trials": len(trials), **pbos,
                   "seconds": round(time.perf_counter() - t_start, 1)}
        tracking.log_json(root, parent, "details.json", details)
        tracking.log(root, parent, metrics={"n_trials": len(trials), **pbos})
        out = load(root, parent)
        best = max((t["dev_dsr"] for t in out["trials"] if t["dev_dsr"] is not None), default=None)
        tracking.log(root, parent, metrics={"dsr_trials": out["dsr_trials"], "best_dev_dsr": best})
        tracking.end_run(root, parent)
    except BaseException:
        tracking.end_run(root, parent, "FAILED")
        raise
    return load(root, parent)


def load(root, run_id: str) -> dict:
    """A meta run's details with the Deflated Sharpe as of now (later runs on the same data lower it) and a flat
    trial table."""
    import mlflow
    r = tracking._run(root, run_id)
    if r.data.tags.get("run_type") != "meta":
        raise ValueError(f"run {run_id} is not a meta-labeling run")
    try:
        d = mlflow.artifacts.load_dict(f"{r.info.artifact_uri}/details.json")
    except Exception:
        raise ValueError(f"run {run_id} has no results yet (still running or failed)") from None
    dsr, n, looks = _deflate(root, fingerprint(d["data"], d["config"]), holdout_key(d["data"], d["config"]))
    d["trials"] = []
    for p in d["primaries"]:
        for v in VARIANTS:
            row = {"primary": p["name"], "variant": v, "run": p.get("runs", {}).get(v)}
            for seg in SEGMENTS:
                m = p["segments"][seg][v]
                row |= {f"{seg}_{k}": m.get(k) for k in ("precision", "recall", "f1", "bets", "total_return",
                                                          "return_before_costs", "sharpe", "psr")}
                row |= {f"{seg}_dsr": dsr.get(row["run"], {}).get(f"{seg}_dsr"),
                        f"{seg}_dsr_gross": dsr.get(row["run"], {}).get(f"{seg}_dsr_gross")}
            d["trials"].append(row)
    d.update(id=run_id, name=r.info.run_name, status=r.info.status, dsr_trials=n, holdout_looks=looks)
    return d


def list_runs(root) -> list[dict]:
    """Meta-labeling runs, newest first."""
    c = tracking.client(root)
    ids = [e.experiment_id for e in c.search_experiments()]
    runs = c.search_runs(ids, "tags.run_type = 'meta'", order_by=["attributes.start_time DESC"],
                         max_results=500) if ids else []
    return [{"id": x.info.run_id, "name": x.info.run_name, "status": x.info.status, "start": x.info.start_time,
             "symbol": x.data.tags.get("data_symbol"), "source": x.data.tags.get("data_source"),
             **{k: x.data.metrics.get(k) for k in ("n_trials", "dsr_trials", "best_dev_dsr", "pbo_dev")}} for x in runs]
