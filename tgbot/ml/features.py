"""Causal features of bars: row i uses only bars 0..i (everything known at bar i's close), NaN until enough history.

Kept small on purpose: a handful of standard families (returns, volatility, flow, aggressor imbalance, bar speed,
trend distance, oscillators) so the importance plots stay readable. Scale does not matter to trees; the logistic
baseline standardises them.
"""
import numpy as np

from ..backtest.indicators import rolling_max, rolling_min, rolling_std, rsi, sma

FEATURES = (
    ("ret_1", "log return of the last bar"),
    ("ret_5", "log return over the last 5 bars"),
    ("ret_20", "log return over the last 20 bars"),
    ("ret_50", "log return over the last 50 bars"),
    ("vol_20", "standard deviation of 1-bar log returns over the last 20 bars"),
    ("vol_100", "standard deviation of 1-bar log returns over the last 100 bars"),
    ("range_1", "log(high / low) of the bar: volatility inside the bar"),
    ("dollar_rel", "log dollar volume of the bar minus its 50-bar mean (flat for dollar bars)"),
    ("trades_rel", "log trade count of the bar minus its 50-bar mean"),
    ("imb_1", "(buy - sell) / (buy + sell) dollar volume of the bar: who was aggressive"),
    ("imb_20", "the same imbalance over the last 20 bars"),
    ("dur_rel", "log time since the previous bar closed minus its 50-bar mean: < 0 = busier than usual"),
    ("ma_20", "log(close / 20-bar mean close): distance from the short trend"),
    ("ma_100", "log(close / 100-bar mean close): distance from the long trend"),
    ("rsi_14", "Wilder RSI over 14 bars (0-100)"),
    ("stoch_20", "where the close sits in the 20-bar high-low range (0 = low, 1 = high)"),
)
NAMES = [n for n, _ in FEATURES]
LOOKBACK = 100  # longest window above, in bars


def _logret(logc: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(logc), np.nan)
    out[k:] = logc[k:] - logc[:-k]
    return out


def feature_names(ffd_d: float = 0.0, micro_window: int = 0) -> list:
    """Column names of features(bars, ffd_d, micro_window)."""
    from .micro import NAMES as MICRO
    return [*NAMES, *(["ffd"] if ffd_d > 0 else []), *(MICRO if micro_window else [])]


def features(bars, ffd_d: float = 0.0, micro_window: int = 0) -> np.ndarray:
    """bars x len(FEATURES) matrix in FEATURES order; with ffd_d > 0 one more column, "ffd": the log close
    fractionally differenced by ffd_d (fracdiff.py), stationary yet remembering the price level; with micro_window > 0
    the microstructure features of micro.py (Roll and Corwin-Schultz spreads, Kyle's lambda, Amihud, VPIN) over that
    many bars follow."""
    logc = np.log(bars.close)
    r1 = _logret(logc, 1)
    dollar = np.log(np.maximum(bars.dollar, 1e-12))
    trades = np.log(np.maximum(bars.n_trades, 1))
    flow = bars.buy_usd - bars.sell_usd
    total = np.maximum(bars.buy_usd + bars.sell_usd, 1e-12)
    dt = np.full(len(logc), np.nan)
    dt[1:] = np.log(np.maximum(np.diff(bars.t_close), 1))  # ms; two bars can close on the same trade's ms
    lo, hi = rolling_min(bars.low, 20), rolling_max(bars.high, 20)
    cols = {
        "ret_1": r1, "ret_5": _logret(logc, 5), "ret_20": _logret(logc, 20), "ret_50": _logret(logc, 50),
        "vol_20": rolling_std(r1, 20), "vol_100": rolling_std(r1, 100),
        "range_1": np.log(bars.high / bars.low),
        "dollar_rel": dollar - sma(dollar, 50), "trades_rel": trades - sma(trades, 50),
        "imb_1": flow / total, "imb_20": sma(flow, 20) / sma(total, 20),
        "dur_rel": dt - sma(dt, 50),
        "ma_20": logc - np.log(sma(bars.close, 20)), "ma_100": logc - np.log(sma(bars.close, 100)),
        "rsi_14": rsi(bars.close, 14),
        "stoch_20": np.where(hi > lo, (bars.close - lo) / np.where(hi > lo, hi - lo, 1.0), 0.5),
    }
    if ffd_d > 0:
        from .fracdiff import ffd
        cols["ffd"] = ffd(logc, ffd_d)
    names = [n for n in feature_names(ffd_d) if n in cols]
    if not len(logc):
        return np.zeros((0, len(feature_names(ffd_d, micro_window))))
    X = np.column_stack([cols[n] for n in names])
    if micro_window:
        from .micro import all_features
        X = np.column_stack([X, all_features(bars, micro_window)])
    return X
