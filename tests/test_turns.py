"""The bench of the turn methods (pradolab/xs/turns.py, TG-76)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from pradolab.xs import phases, turns

DAY = 86_400_000


def markets(n=4, years=16, seed=0, coins=True):
    """Weekday markets of three kinds with bull and bear phases of about a year each, and a coin that trades every day."""
    rng, t = np.random.default_rng(seed), int(years * 365.25)
    day = np.arange(t) * DAY + 4 * DAY  # starts on a Monday
    weekend = np.arange(t) % 7 >= 5
    r = np.full((t, n), np.nan)
    trend = np.where((np.arange(t)[:, None] + 97 * np.arange(n)) // 330 % 2 == 0, 1.0, -1.0)
    for i in range(n):
        r[:, i] = 0.0011 * trend[:, i] + rng.normal(0, 0.008, t)
        if not (coins and i == n - 1):
            r[weekend, i] = np.nan
    kind = ["stocks", "bonds", "gold", "coins"][:n] if coins else ["stocks"] * n
    return SimpleNamespace(name=[f"M{i}" for i in range(n)], kind=kind, day=day, r=r), trend


LIMITS = lambda m: (np.full(len(m.name), 0.15), np.full(len(m.name), 0.12))  # noqa: E731


def test_caught_and_delay_by_hand():
    c = np.array([100, 130, 160, 120, 90, 80, 100, 130, 170, 120.0])  # up 30%/down 25%: top 160, low 80, top 170
    dated = phases.swings(c, 0.3, 0.25)[1]
    assert dated[1:9].tolist() == [1, 1, -1, -1, -1, 1, 1, 1]
    ahead = np.r_[dated[1:], np.nan]
    got = turns.turns(ahead, c, 0.3, 0.25)
    assert got["sign"] == [-1, 1] and got["caught"] == pytest.approx([1, 1])
    assert turns.turns(-ahead, c, 0.3, 0.25)["caught"] == pytest.approx([-1, -1])
    late = np.full(10, 1.0)
    late[4] = -1  # sees the fall at 90, one close before the low, and is long again after it
    down, up = turns.turns(late, c, 0.3, 0.25)["caught"]
    assert down == pytest.approx((-np.log(160 / 90) + np.log(90 / 80)) / np.log(160 / 80)) and up == 1
    assert got["delay"] == [math.inf, math.inf]  # three days are no ten


def test_the_delay_is_counted_from_the_turn():
    c = np.r_[np.linspace(100, 200, 60), np.linspace(198, 100, 60), np.linspace(102, 220, 60), np.linspace(218, 90, 60)]
    x = np.r_[np.ones(60 + 20), -np.ones(60), np.ones(100)]  # 20 closes late, twice
    got = turns.turns(x, c, 0.2, 0.15)
    assert got["sign"] == [-1, 1] and got["delay"] == [21, 21]  # the move into the close after the first right answer


def test_a_position_earns_from_the_close_after_the_next():
    m, _ = markets(1, 3)
    rows, _ = turns.closes_of(m, 0)
    x = np.zeros(len(rows))
    x[200] = 1  # long after open day 200 only
    got = turns.weekly(m, [x])[:, 0]
    vol = turns.volatility(m.r[rows, 0])[200] * math.sqrt(len(rows) / (rows[-1] - rows[0]) * 365.25)
    size = turns.TARGET / vol
    assert np.nansum(got) == pytest.approx(size * m.r[rows[202], 0] - 2 * size * 2e-4)


def test_nothing_here_knows_the_future():
    m, _ = markets()
    x = turns.exposures(m, turns.Method(turns.trend12))
    full = turns.weekly(m, x)
    k = 4000
    short = SimpleNamespace(name=m.name, kind=m.kind, day=m.day[:k], r=m.r[:k])
    cut = turns.weekly(short, turns.exposures(short, turns.Method(turns.trend12)))
    # the year of a market is measured over its life: sizes move by a hair, nothing else does
    assert np.allclose(cut[:-1], full[:len(cut) - 1], atol=1e-5, equal_nan=True)


def test_a_better_method_passes_and_noise_does_not():
    m, trend = markets(years=24)
    seen = {i: np.roll(trend[:, i], 15) for i in range(4)}  # the true phase, 15 days late
    seer = turns.Method(lambda mk: np.column_stack([seen[i] for i in range(4)]), whole=True)
    rng = np.random.default_rng(5)
    coin = {f"coin {k}": turns.Method(lambda c, r, k=k: np.sign(np.repeat(rng.normal(size=len(c) // 20 + 1), 20)[:len(c)]))
            for k in range(6)}
    half = turns.Method(lambda c, r: np.full(len(c), 0.5), sizes=True)
    rows, weekly = turns.run(m, {"seer": seer, "half": half, **coin}, LIMITS)
    got = {x["method"]: x for x in rows}
    assert weekly.shape[1] == len(rows) == 10 and list(got)[:2] == ["trend12", "hold"]
    assert got["seer"]["passed"] and got["seer"]["candidate"] and got["seer"]["kinds_better"] == 4
    assert got["seer"]["caught"] > 0.6 > got["trend12"]["caught"] and got["seer"]["delay"] < got["trend12"]["delay"]
    assert not any(got[k]["passed"] for k in (*coin, "half"))
    assert got["half"]["gain"] == pytest.approx(0, abs=0.02) and got["half"]["sharpe"] == pytest.approx(got["trend12"]["sharpe"], abs=0.02)
    assert got["hold"]["caught_bull"] == pytest.approx(1) and got["hold"]["caught_bear"] == pytest.approx(-1)
    turns.show(rows)
