"""The catalogue of paper signals, their regime accounts, and models that are fitted for today only (TG-80)."""
import importlib.util
import re

import numpy as np
import pytest
from test_classics import context, cut, market

from pradolab.xs import lab, signals
from pradolab.xs.learned import core

boosted = pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="needs requirements-ml.txt")


@pytest.fixture(scope="module")
def full():
    p, x = market()
    return p, x, context(p, x)


def test_every_account_has_a_name_that_desk_takes_and_no_other_has():
    names = [a for s in signals.catalogue() for a in s.accounts()]
    assert len(names) == len(set(names)) and all(re.fullmatch(r"[A-Za-z0-9_.:=,@+-]{1,80}", n) for n in names)
    assert {"tsmom:lookback=30", "tsmom:lookback=30@trend", "reversal:lookback=1,by_sector=True@neutral", "monday",
            "combo:inputs=all,ask=which,days=7,how=separate,model=xgb"} <= set(names)  # a new name would be a new account


def test_targets_name_families_that_exist():
    families = {s.strategy for s in signals.catalogue()}
    assert not {*signals.TARGET, *signals.BY_PARAMS} - families and not signals.TARGET.keys() & signals.BY_PARAMS.keys()
    assert {s.target for s in signals.catalogue()} <= {None, *signals.REGIMES}


def test_the_rules_that_wait_for_the_bull_are_the_ones_that_are_never_short(full):
    p, _, ctx = full
    for s in signals.catalogue():
        if s.model == "rule" and s.target and s.group != "positioning" and s.strategy != "chow_df":  # finds no crash here to short
            w = np.nan_to_num(s.fn(p, ctx, **s.params))
            assert (w.min() >= 0) == (s.target == "bull"), s.name


def spoken(rng, t):
    """A regime that lasts some days each time and is not known at first."""
    s = np.repeat(rng.choice([1.0, 0.0, -1.0], t), rng.integers(1, 12, t))[:t]
    s[:30] = np.nan
    return s


@pytest.mark.parametrize("target", signals.REGIMES)
def test_a_gated_account_holds_the_signals_own_book_while_its_regime_is_on(full, target):
    p, _, ctx = full
    rng = np.random.default_rng(1)
    monthly = np.where(np.arange(len(p.day))[:, None] % 30 == 0, rng.normal(0, 0.1, p.close.shape), np.nan)
    for w in (monthly, lab.every(rng.normal(0, 0.1, p.close.shape), 7), rng.normal(0, 0.1, p.close.shape)):
        state = spoken(rng, len(p.day))
        got, last, inside = signals.gate(p, state, w, target), np.zeros(w.shape[1]), False
        for t in range(len(w)):
            if p.hole[t]:
                assert np.isnan(got[t]).all()
                continue
            if not np.isnan(w[t]).all():
                last = np.nan_to_num(w[t])
            if state[t] not in signals.REGIMES[target]:  # NaN is in none
                want = np.zeros(len(last))
            elif inside:
                want = w[t]
            else:  # it switches on: the book as it stands
                want = last * p.universe[t]
            assert np.array_equal(got[t], want, equal_nan=True), t
            inside = state[t] in signals.REGIMES[target]


def test_following_the_daily_decisions_ends_in_the_book_of_the_backtest(full):
    p, x, _ = full
    p = cut(p, x, len(p.day))[0]
    p.fill[:] = p.close  # so that the book drifts with the closes here as there
    w = np.abs(lab.every(np.random.default_rng(2).normal(0, 0.05, p.close.shape), 30))
    R, start, sold = lab.hold_returns(p), 380, 0
    for t in range(start, 460):
        q, y = cut(p, x, t + 1)
        row, standing = signals.today(q, context(q, y), w[:t + 1])
        if t == start:  # a new account
            mine = standing if np.isnan(row).all() else row
            theirs = mine.copy()
        else:
            if not np.isnan(row).all():
                sold += bool(np.isnan(w[t]).all())
                mine = row
            theirs = np.where(p.universe[t], theirs if np.isnan(w[t]).all() else w[t], 0.0)  # lab.evaluate
        np.testing.assert_allclose(mine, theirs, atol=2e-3)
        r = np.nan_to_num(R[t])
        mine, theirs = (b * (1 + r) / (1 + b @ r) for b in (mine, theirs))
    assert sold == 1  # the coin that left at row 400, a day without a rebalance


# --- the models --------------------------------------------------------------------------------------------------------------

FITS = {"ridge": core.ridge, "trees": lambda: core.booster({"min_child_weight": 5}, 20),
        "classes": lambda: core.booster({"min_child_weight": 1, "objective": "binary:logistic"}, 20, weight=lambda X, y, day: 1 + y)}


@boosted
@pytest.mark.parametrize("name", FITS)
@pytest.mark.parametrize("window", [None, 300])
def test_the_model_of_today_is_the_one_of_the_whole_walk_forward(name, window, tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(900, 8, 5)).astype(np.float32)
    y = X[..., 0] + rng.normal(size=(900, 8))
    y = (y > 0).astype(float) if name == "classes" else y
    mask = rng.random((900, 8)) < 0.9
    h, args = 7, {"window": window, "min_rows": 50}
    whole = core.walk_forward(X, y, mask, h, FITS[name](), **args)
    monkeypatch.setattr(core, "KEEP", str(tmp_path))
    monkeypatch.setattr(core, "LIVE", 20)
    for t in (455, 456, 470, 640, 899):  # a refit day is 365 + 91 k: 456
        known = y[:t + 1].copy()
        known[-h:] = np.nan  # not over yet
        for _ in range(2):  # the second time the model comes from the folder
            got = core.walk_forward(X[:t + 1], known, mask[:t + 1], h, FITS[name](), **args)
            assert np.array_equal(got[-20:], whole[t - 19:t + 1], equal_nan=True), t
            assert np.isnan(got[:t + 1 - 20 - core.EVERY]).all()
    assert len(list(tmp_path.iterdir())) == 5  # the models of rows 365, 456, 547, 638 and 820, each once


@boosted
def test_a_kept_model_is_not_used_for_other_settings_or_data(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "KEEP", str(tmp_path))
    rng = np.random.default_rng(0)
    X, day = rng.normal(size=(300, 3)).astype(np.float32), np.arange(300)
    y = X[:, 0] + rng.normal(size=300)
    small = {"min_child_weight": 5}
    core._fitted(core.booster(small, 10), X, y, day)
    for fit, X2, y2 in ((core.booster(small, 11), X, y), (core.booster({"min_child_weight": 6}, 10), X, y),
                        (core.ridge(), X, y), (core.ridge(2.0), X, y), (core.booster(small, 10), X, y + 1e-9),
                        (core.booster(small, 10), X + 1, y)):
        before = len(list(tmp_path.iterdir()))
        core._fitted(fit, X2, y2, day)
        assert len(list(tmp_path.iterdir())) == before + 1


def test_one_line_for_every_regime():
    X = np.column_stack([np.arange(1200.0), np.repeat([1.0, 0.0, np.nan], 400)])
    y = np.r_[np.arange(400.0), -np.arange(400.0, 800), np.zeros(400)]
    ask = np.array([[100.0, 1], [100, 0], [100, np.nan], [100, -1]])
    with pytest.MonkeyPatch.context() as m:
        from pradolab.xs.learned.combos import regimes
        m.setattr(regimes, "MIN_ROWS", 300)
        out = signals._linear("separate")(X, y, np.arange(1200))(ask)
    own = [core.ridge()(X[a:b, :1], y[a:b], None)(ask[:1, :1])[0] for a, b in ((0, 400), (400, 800))]
    assert out[:2] == pytest.approx(own) and out[0] > 0 > out[1] and np.isnan(out[2:]).all()
    assert signals._linear("one")(X, y, None)(ask) == pytest.approx([core.ridge()(X[:, :1], y, None)(ask[:1, :1])[0]] * 4)


def test_a_model_without_todays_inputs_does_not_trade(full):
    p, _, ctx = full
    by = {s.name: s for s in signals.catalogue()}
    for name in ("context:model=line,add=money", "context:model=line,add=all", "combo:inputs=all,ask=which,days=7,how=one,model=ridge"):
        with pytest.raises(LookupError, match="no data today"):
            by[name].fn(p, dict(ctx), **by[name].params)
