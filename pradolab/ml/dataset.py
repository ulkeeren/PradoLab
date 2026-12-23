"""Samples (features at a bar's close + its triple-barrier label) and their time-ordered splits.

Every bar with full feature history and a complete label window is a sample. Splits never shuffle:
- holdout: the samples whose bar closes in the last HOLDOUT share of the requested time range, scored by the final
  model; a bars-per-day bar size is derived from the time before it only (bar_size), so nothing upstream saw it;
- development: the samples before it whose labels end before the holdout starts (purged);
- purged k-fold on the development samples (pradolab/backtest/overfit.py) for the out-of-fold predictions;
- inside every training set the last VALID share watches early stopping, again purged.
Label windows are in bar indices, so the embargo is in bars.
"""
from dataclasses import dataclass

import numpy as np

from ..backtest.data import activity, recorded_range, suggest_threshold
from ..backtest.indicators import rolling_std
from ..backtest.overfit import purged_kfold
from .config import HOLDOUT, VALID
from .events import sample
from .features import feature_names, features
from .labels import LOWER, UPPER, VERTICAL, triple_barrier
from .weights import attribution, uniqueness


@dataclass
class Dataset:
    X: np.ndarray  # samples x features
    y: np.ndarray  # 1 = the price went up first
    t0: np.ndarray  # bar index of the entry (the label starts at its close)
    t1: np.ndarray  # bar index where the label ended
    touch: np.ndarray  # UPPER / LOWER / VERTICAL
    ret: np.ndarray  # log return to the touch
    bars: int  # bars it was built from
    names: list
    w: np.ndarray | None = None  # base weight per sample of the weighting (uniqueness or return attribution; None
    # for none and seqboot); train.fit_weights scales and decays it within each training set
    u: np.ndarray | None = None  # average uniqueness of each sample: the scores' second yardstick
    group: np.ndarray | None = None  # instrument of each sample (meta-labeling): concurrency is per instrument
    sampling: str = "every"  # events.SAMPLINGS: which bars became samples
    n_events: int | None = None  # CUSUM events in the bars (before the feature warm-up and label filters)

    def __len__(self):
        return len(self.y)


def build(bars, pt=1.0, sl=1.0, max_bars=20, vol_span=50, weights="none", decay=1.0, sampling="every", cusum_k=2.0,
          cusum_h=0.005, ffd_d=0.0, micro_window=0, **_) -> Dataset:
    X = features(bars, ffd_d, micro_window)
    r1 = np.r_[np.nan, np.diff(np.log(bars.close))]
    y, t1, touch, ret = triple_barrier(bars.close, rolling_std(r1, vol_span), pt, sl, max_bars)
    ok = np.isfinite(X).all(axis=1) & (t1 >= 0)
    ev = sample(bars.close, {"sampling": sampling, "cusum_k": cusum_k, "cusum_h": cusum_h, "vol_span": vol_span})
    if ev is not None:  # only the bars where the CUSUM filter fired become samples
        ok &= np.isin(np.arange(len(ok)), ev)
    keep = np.flatnonzero(ok)
    ds = Dataset(X[keep], y[keep].astype(np.int64), keep, t1[keep], touch[keep], ret[keep], len(bars),
                 feature_names(ffd_d, micro_window), sampling=sampling, n_events=None if ev is None else len(ev))
    return weigh(ds, r1, weights)


def weigh(ds: Dataset, r, mode: str = "none", group=None) -> Dataset:
    """The dataset with each sample's uniqueness, its instrument `group` and the weighting's base weights (r = per-bar
    log returns for return attribution, [T x instruments] with `group`). The time decay and the scaling to mean 1
    are applied per training set (train.fit_weights), never over the whole range."""
    if not len(ds):
        return ds
    ds.u = uniqueness(ds.t0, ds.t1, group)
    ds.group = None if group is None else np.asarray(group)
    ds.w = attribution(ds.t0, ds.t1, r, group) if mode == "return" else ds.u.copy() if mode == "uniqueness" else None
    return ds


@dataclass
class Split:
    dev: np.ndarray  # sample indices for CV and the final model
    holdout: np.ndarray
    folds: list  # [(train, test)] sample indices (subsets of dev)


def bar_size(root, exchange, symbol, start, end, kind, bars_per_day=None, threshold=None) -> tuple[float, int]:
    """(threshold, holdout_from ms) for ML on [start, end) (None: the recorded bounds). The holdout is the last HOLDOUT
    share of that time; a bars-per-day threshold comes from the activity before it, never from the holdout's."""
    first, last = recorded_range(root, exchange)
    start = first if start is None else max(start, first)
    end = last if end is None else min(end, last)
    cut = start + int((end - start) * (1 - HOLDOUT))
    if threshold is None:
        threshold = suggest_threshold(kind, activity(root, exchange, symbol, start, cut), bars_per_day)
    return threshold, cut


def prepare(bars, cfg: dict) -> tuple[Dataset, Split]:
    """Samples and splits for a config; the holdout starts at cfg["holdout_from"] (from bar_size) or, without it, at
    the last HOLDOUT share of the bars' own time span."""
    ds = build(bars, **cfg)
    cut_ms = cfg.get("holdout_from") or int(bars.t_open[0] + (bars.t_close[-1] - bars.t_open[0]) * (1 - HOLDOUT))
    cut = int(np.searchsorted(bars.t_close[ds.t0], cut_ms))  # first sample whose bar closes in the holdout
    return ds, split(ds.t0, ds.t1, cfg["folds"], cfg["embargo"], cut)


def split(t0, t1, folds: int = 5, embargo: int = 100, cut: int | None = None) -> Split:
    """Holdout = samples cut.. (default: the last HOLDOUT share of the samples), purged k-fold on the rest."""
    n = len(t0)
    cut = int(n * (1 - HOLDOUT)) if cut is None else cut
    if cut >= n or cut < 1:
        raise ValueError(f"{n} samples leave no development or no holdout samples: widen the range")
    dev = np.flatnonzero(t1[:cut] < t0[cut])  # purge development labels that reach into the holdout
    if len(dev) < 20 * folds:
        raise ValueError(f"only {len(dev)} development samples for {folds} folds: widen the range or use smaller bars")
    cv = [(dev[tr], dev[te]) for tr, te in purged_kfold(t0[dev], t1[dev], folds, embargo)]
    return Split(dev, np.arange(cut, n), cv)


def inner_split(idx, t0, t1, valid: float = VALID):
    """(fit, valid) of a training set: its last `valid` share by time validates early stopping; fit samples whose
    labels reach into that block are purged."""
    n_val = max(1, int(round(len(idx) * valid)))
    val = idx[-n_val:]
    fit = idx[:-n_val]
    return fit[t1[fit] < t0[val[0]]], val


def summary(ds: Dataset, sp: Split | None = None, bars=None) -> dict:
    n = len(ds)
    out = {
        "bars": ds.bars, "samples": n, "features": len(ds.names),
        "up_share": float(ds.y.mean()) if n else None,
        "touch": {k: float(np.mean(ds.touch == v)) if n else None
                  for k, v in (("upper", UPPER), ("lower", LOWER), ("vertical", VERTICAL))},
        "mean_bars_to_touch": float(np.mean(ds.t1 - ds.t0)) if n else None,
        "uniqueness": float(np.mean(ds.u)) if n and ds.u is not None else None,
        "sampling": ds.sampling, "events": ds.n_events,
    }
    if sp is not None:
        out.update(dev=len(sp.dev), holdout=len(sp.holdout), purged=n - len(sp.dev) - len(sp.holdout),
                   holdout_up_share=float(ds.y[sp.holdout].mean()),
                   folds=[{"train": len(tr), "test": len(te)} for tr, te in sp.folds])
        if bars is not None:
            out["dev_range"] = [int(bars.t_close[ds.t0[sp.dev[0]]]), int(bars.t_close[ds.t0[sp.dev[-1]]])]
            out["holdout_range"] = [int(bars.t_close[ds.t0[sp.holdout[0]]]), int(bars.t_close[ds.t0[sp.holdout[-1]]])]
    return out
