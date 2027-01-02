"""research/minmax_labels.py: a low is a low only once the bars after it are known, and nothing learns from it earlier."""
import numpy as np
import pytest

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
from pradolab.backtest.data import DAY_MS
from research import minmax_labels as M
from test_sampled import D0, world


def test_lows_and_highs_against_the_plain_definition():
    x = np.random.default_rng(0).normal(size=400).cumsum()
    for before, after in ((5, 5), (6, 0), (0, 6), (3, 8)):
        want = np.full(400, -1)
        for i in range(before, 400 - after):
            around = x[i - before:i + after + 1]
            want[i] = 1 if x[i] == around.min() else 0 if x[i] == around.max() else -1
        assert (M.lows_and_highs(x, before, after) == want).all() and (want == 1).sum() > 3
    assert (M.lows_and_highs(x[:5], 5, 5) == -1).all()


def test_a_block_has_one_low_and_one_high():
    x = np.random.default_rng(0).normal(size=47)
    y = M.blocks(x, 10)
    assert (y[40:] == -1).all()
    for i in range(0, 40, 10):
        part = y[i:i + 10]
        assert (part == 1).sum() == (part == 0).sum() == 1 and x[i:i + 10].argmin() == (part == 1).argmax()


def test_a_label_is_known_once_its_last_bar_is_filled(tmp_path, monkeypatch):
    """Prices after a moment change: every label that was known by then stays as it was."""
    w, _ = world(tmp_path, monkeypatch)
    rows = M.sampled.Rows(w, "dollar", horizon=10)
    a, t = M.labels(rows, 10), int(np.quantile(rows.at, 0.7))
    later = rows.filled > t
    price = np.where(later, rows.price * (1 + 0.5 * np.sin(np.arange(len(later)))), rows.price)
    other = type("R", (), {k: getattr(rows, k) for k in ("at", "t1", "ok", "filled", "of", "world", "y")} | {"price": price})
    b = M.labels(other, 10)
    for name in M.LABELS:
        (y, known), (y2, known2) = a[name], b[name]
        by_then = (known <= t) | (known2 <= t)
        assert 50 < by_then.sum() and (known[by_then] == known2[by_then]).all() and (y[by_then] == y2[by_then]).all()
        assert (known > rows.at).all() and not (known[known < M.NEVER] > rows.filled.max()).any()
    i = np.flatnonzero((a["window"][1] < M.NEVER) & (a["window"][0] == 1))[5]
    s = next(s for s in rows.of.values() if s.start <= i < s.stop)
    assert rows.price[i] == rows.price[i - 10:i + 11].min() and a["window"][1][i] == rows.filled[i + 10] and i + 10 < s.stop
    assert a["future"][1][i] == rows.filled[i + 10] and a["past"][1][i] == rows.filled[i]


def test_learns_only_from_labels_known_by_the_refit(tmp_path, monkeypatch):
    w, _ = world(tmp_path, monkeypatch)
    rows, seen = M.sampled.Rows(w, "dollar", horizon=10), []
    y, known = M.labels(rows, 10)["window"]

    def booster(device):
        def fit(X, target, weight):
            seen.append((known[X.rows].max(), (target == y[X.rows]).all(), len(X)))
            return lambda Q: np.full(len(Q), 0.5)
        return fit
    monkeypatch.setattr(M.sampled, "booster", booster)
    monkeypatch.setattr(M.sampled, "walk", lambda *a, _walk=M.sampled.walk: _walk(*a, min_rows=100))
    p = M.learned(rows, y, known, "cpu")
    refits = M.sampled.FIRST + np.arange(len(seen)) * M.sampled.EVERY
    assert seen and all(last < t and same for (last, same, _), t in zip(seen, refits))
    assert (np.isfinite(p) == (rows.ok & (rows.at >= M.sampled.FIRST))).all()  # it is asked about every bar, not only about lows and highs


def test_as_many_bets_as_today():
    r, n = np.random.default_rng(0), 4 * 300
    at, day = D0 + np.arange(n) * DAY_MS // 4, D0 + np.arange(300) * DAY_MS
    rows = type("R", (), {"at": at, "world": type("W", (), {"day": day})})
    today, f = np.where(r.random(n) < 0.2, 1.0, 0.0), r.uniform(-1, 1, n)
    old, M.sampled.FIRST = M.sampled.FIRST, D0
    try:
        least = M.limit(rows, f, today, np.ones(n, bool))
    finally:
        M.sampled.FIRST = old
    assert np.isnan(least[:4 * M.MIN_DAYS]).all() and np.isfinite(least[4 * M.MIN_DAYS:]).all()
    assert (np.abs(f) > least)[4 * M.MIN_DAYS:].mean() == pytest.approx(0.2, abs=0.03)


def test_auc():
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])
    assert M.auc(y, p) == pytest.approx(0.75)


def test_run(tmp_path, monkeypatch):
    world(tmp_path, monkeypatch, signal=1.0)
    monkeypatch.setattr(M.sampled, "walk", lambda *a, _walk=M.sampled.walk: _walk(*a, min_rows=100))
    got = M.run(str(tmp_path), str(tmp_path / "out"), str(tmp_path / "cache"), "cpu", horizons=(25,))
    assert set(got["coins"]) == {"all", *M.TRIALS, *M.OTHERS, "passes"}
    again = M.run(str(tmp_path), str(tmp_path / "out"), str(tmp_path / "cache"), "cpu", horizons=(25,))
    assert again["coins"]["all"] == got["coins"]["all"]
