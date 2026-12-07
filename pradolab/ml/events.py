"""Event sampling: the symmetric CUSUM filter (López de Prado, AFML §2.5.2.1), and how bets on events are held.

Sampling every bar gives the model thousands of nearly identical samples from quiet stretches. The CUSUM filter
samples only after the price has moved: it sums the bar log returns r_t in two directions,
  S+ = max(0, S+ + r_t),  S- = min(0, S- + r_t),
and fires an event at bar t when S- < -h_t (checked first) or S+ > h_t; the side that fired starts again from 0. A
drift of many small moves fires as surely as one big move, and back-and-forth noise never accumulates. The threshold
h_t is fixed (`cusum_fixed`: a log return, e.g. 0.005) or volatility-scaled (`cusum_vol`: k x the rolling standard
deviation of bar log returns at t), so a quiet market and a busy one give events at the same rate per unit of risk.
Causal: an event at bar t uses returns and the threshold up to t only.

Where events go:
- the classifier (dataset.build) labels only the event bars; its strategy check then holds each event's bet until
  its barrier touch, overlapping bets averaged, instead of re-deciding every bar;
- meta-labeling (meta.py) bets at the events of an instrument while its primary holds a position there, with the
  primary's side; `every` keeps the primary's own entries and flips.
"""
import numpy as np

from ..backtest.indicators import rolling_std

SAMPLINGS = ("every", "cusum_vol", "cusum_fixed")


def cusum(close, h) -> np.ndarray:
    """Indices of the bars where the symmetric CUSUM filter on the log closes fires; `h` is a threshold (log return)
    per bar or one for all. Bars without a return or without a threshold > 0 change nothing."""
    logc = np.log(np.asarray(close, dtype=float))
    h = np.broadcast_to(np.asarray(h, dtype=float), logc.shape)
    s_pos = s_neg = 0.0
    out = []
    for t, (r, ht) in enumerate(zip(np.diff(logc, prepend=np.nan).tolist(), h.tolist())):
        if r != r or not ht > 0:
            continue
        s_pos, s_neg = max(0.0, s_pos + r), min(0.0, s_neg + r)
        if s_neg < -ht:
            s_neg = 0.0
            out.append(t)
        elif s_pos > ht:
            s_pos = 0.0
            out.append(t)
    return np.array(out, dtype=np.int64)


def threshold(close, mode: str, k: float, h: float, span: int) -> np.ndarray:
    """Per-bar CUSUM threshold: k x rolling std of the bar log returns over `span` (cusum_vol) or h (cusum_fixed)."""
    close = np.asarray(close, dtype=float)
    if mode == "cusum_fixed":
        return np.full(len(close), float(h))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.diff(np.log(close), prepend=np.nan)
    return k * rolling_std(r, span)


def sample(close, cfg: dict) -> np.ndarray | None:
    """Event bars of a close (or ETF value) series under cfg's sampling; None for `every` (no filter). NaN stretches
    (a series that does not exist yet) never fire."""
    mode = cfg.get("sampling", "every")
    if mode == "every":
        return None
    if mode not in SAMPLINGS:
        raise ValueError(f"sampling must be one of {SAMPLINGS}, got {mode!r}")
    return cusum(close, threshold(close, mode, cfg.get("cusum_k", 2.0), cfg.get("cusum_h", 0.005),
                                  int(cfg.get("vol_span", 50))))


def average_active(n_rows: int, n_inst: int, t0, t1, inst, signal, step: float = 0.0) -> np.ndarray:
    """[T x M] position per instrument: the mean side x size of the bets active on each row, then rounded to a
    multiple of `step` (> 0; AFML ch. 10 discretises the averaged signal). A bet is decided at the close of t0 and
    closed at the close of t1, so it is active on rows t0 .. t1 - 1; bets with signal 0 never are."""
    on = np.asarray(signal) != 0
    t0, t1, inst, s = np.asarray(t0)[on], np.asarray(t1)[on], np.asarray(inst)[on], np.asarray(signal, float)[on]
    total, count = np.zeros((n_rows + 1, n_inst)), np.zeros((n_rows + 1, n_inst))
    for arr, v in ((total, s), (count, np.ones(len(s)))):
        np.add.at(arr, (t0, inst), v)
        np.add.at(arr, (t1, inst), -v)
    total, count = np.cumsum(total, axis=0)[:n_rows], np.cumsum(count, axis=0)[:n_rows]
    x = np.where(count > 0.5, total / np.maximum(count, 1), 0.0)
    return np.round(x / step) * step if step > 0 else x
