from dataclasses import replace

import numpy as np
import pytest
from test_meta import synthetic_panel
from test_ml import FAST, needs_ml, synthetic_bars

from pradolab.backtest.indicators import rolling_std
from pradolab.ml import config, dataset, events, meta


def closes(r):
    return 100 * np.exp(np.cumsum(np.r_[0.0, r]))


# --- the filter (numpy only) -----------------------------------------------------------------------------------------

def test_cusum_matches_a_hand_computation():
    # r: +1%, +1%, +1%, -2%, -2%, +0.5%; h = 2.5%
    # bar 3: S+ = 3% > 2.5% -> event, S+ = 0. bar 4: S- = -2%. bar 5: S- = -4% < -2.5% -> event, S- = 0. bar 6: S+ 0.5%
    np.testing.assert_array_equal(events.cusum(closes([0.01, 0.01, 0.01, -0.02, -0.02, 0.005]), 0.025), [3, 5])
    # a slow drift fires once the sum crosses: 0.4% x 7 = 2.8% on bar 7
    np.testing.assert_array_equal(events.cusum(closes([0.004] * 10), 0.025), [7])
    # back and forth never accumulates
    assert len(events.cusum(closes([0.01, -0.01] * 20), 0.025)) == 0


def test_a_bigger_threshold_gives_fewer_events():
    c = closes(np.random.default_rng(0).normal(0, 0.003, 5000))
    counts = [len(events.cusum(c, h)) for h in (0.002, 0.005, 0.01, 0.02)]
    assert counts == sorted(counts, reverse=True) and counts[0] > 3 * counts[-1] > 0


def test_cusum_has_no_look_ahead():
    c = closes(np.random.default_rng(1).normal(0, 0.003, 3000))
    full = events.cusum(c, 0.006)
    for k in (500, 1500, 2999):
        future = c.copy()
        future[k:] *= np.exp(np.random.default_rng(k).normal(0, 0.01, len(c) - k))
        np.testing.assert_array_equal(events.cusum(future, 0.006)[events.cusum(future, 0.006) < k], full[full < k])


def test_volatility_scaled_threshold_uses_the_volatility_known_at_each_bar():
    c = closes(np.random.default_rng(2).normal(0, 0.003, 2000))
    r = np.r_[np.nan, np.diff(np.log(c))]
    h = events.threshold(c, "cusum_vol", k=2.0, h=0.0, span=50)
    np.testing.assert_allclose(h, 2.0 * rolling_std(r, 50), equal_nan=True)
    np.testing.assert_array_equal(events.cusum(c, h), events.cusum(c, 2.0 * rolling_std(r, 50)))
    assert events.cusum(c, h).min() >= 50  # no events before the volatility exists
    np.testing.assert_allclose(events.threshold(c, "cusum_fixed", k=2.0, h=0.004, span=50), 0.004)
    assert events.sample(c, {"sampling": "every"}) is None


def test_config_takes_the_sampling():
    cfg = config.resolve({"sampling": "cusum_vol", "cusum_k": 3})
    assert cfg["sampling"] == "cusum_vol" and cfg["cusum_k"] == 3 and config.resolve({})["sampling"] == "every"
    with pytest.raises(ValueError):
        config.resolve({"sampling": "daily"})


# --- event sampling in the classifier and in meta-labeling -----------------------------------------------------------

def test_classifier_samples_only_the_event_bars():
    bars = synthetic_bars(3000, seed=3)
    every = dataset.build(bars, **config.resolve({"max_bars": 10}))
    cfg = config.resolve({"max_bars": 10, "sampling": "cusum_vol", "cusum_k": 2})
    ds = dataset.build(bars, **cfg)
    ev = events.sample(bars.close, cfg)
    assert 50 < len(ds) < len(every) / 3 and set(ds.t0) <= set(ev) and set(ds.t0) == set(ev) & set(every.t0)
    assert dataset.summary(ds)["events"] == len(ev) and dataset.summary(ds)["sampling"] == "cusum_vol"


def test_rule_primary_bets_at_events_while_it_holds_a_position():
    bars = synthetic_bars(3000, seed=4)
    cfg = config.resolve({"sampling": "cusum_vol", "cusum_k": 1.5})
    pr = meta.make_primary("sma_cross", {"fast": 10, "slow": 30}, cfg, bars=bars)
    pos = meta.STRATEGIES["sma_cross"].run(bars, {"fast": 10, "slow": 30}).position
    ev = events.sample(bars.close, cfg)
    assert set(pr.t0) == {t for t in ev if pos[t] != 0} and np.all(pr.side == np.sign(pos[pr.t0]))
    assert pr.name.endswith("events=cusum_vol")
    entries = meta.make_primary("sma_cross", {"fast": 10, "slow": 30}, config.resolve({}), bars=bars)
    assert not entries.name.endswith("cusum_vol") and len(entries.t0) != len(pr.t0)
    k = 2000  # causal: rewriting later bars leaves earlier bets and their features alone
    later = replace(bars, close=np.r_[bars.close[:k], bars.close[k:] * 1.03])
    other = meta.make_primary("sma_cross", {"fast": 10, "slow": 30}, cfg, bars=later)
    n = int((pr.t0 < k).sum())
    np.testing.assert_array_equal(other.t0[:n], pr.t0[:n])
    np.testing.assert_allclose(other.X[:n], pr.X[:n], equal_nan=True)


@pytest.mark.parametrize("kind", ["pairs", "pca"])
def test_panel_primaries_bet_at_events_of_their_etf_series(kind):
    pd = synthetic_panel()
    params = {"entry": 1.5, "n_pairs": 2} if kind == "pairs" else {"window": 200}
    entries = meta.make_primary(kind, params, config.resolve({}), panel=pd)
    cfg = config.resolve({"sampling": "cusum_vol", "cusum_k": 1.0})
    pr = meta.make_primary(kind, params, cfg, panel=pd)
    assert len(pr.t0) > 0 and pr.name.endswith("events=cusum_vol")
    for m in np.unique(pr.inst)[:5]:  # every bet is a CUSUM event of its own instrument's series
        ev = events.sample(pr.value[:, m], cfg)
        assert set(pr.t0[pr.inst == m]) <= set(ev)
    assert set(np.unique(pr.side)) <= {-1, 1} and len(pr.t0) != len(entries.t0)


# --- the strategy check holds an event's bet until its barrier --------------------------------------------------------

@needs_ml
def test_event_sampled_strategy_holds_each_bet_until_its_barrier():
    from pradolab.ml import train
    bars = synthetic_bars(3000, seed=5)
    cfg = config.resolve({**FAST, "max_bars": 10, "sampling": "cusum_vol", "cusum_k": 2})
    ds, sp = dataset.prepare(bars, cfg)
    idx = sp.dev
    p = np.full(len(idx), 0.9)  # long on every event
    s = train.strategy_check(bars, ds, idx, p, cfg)
    held = sum(int(ds.t1[i] - ds.t0[i]) for i in idx)
    assert s["metrics"]["exposure"] > 0.8 * min(1.0, held / (ds.t1[idx].max() - ds.t0[idx][0]))
    every = config.resolve({**FAST, "max_bars": 10})
    assert train.strategy_check(bars, ds, idx, p, every)["metrics"]["exposure"] < s["metrics"]["exposure"]


@needs_ml
def test_one_command_compares_samplings_on_the_shared_event_bars(tmp_path, monkeypatch):
    import sys

    from test_ml import record

    from pradolab.ml import tracking
    from pradolab.ml.__main__ import main
    record(tmp_path, n=12000)
    args = ["pradolab.ml", "train", "--root", str(tmp_path), "--exchange", "testex", "--symbol", "BTCUSDT", "--bars",
            "tick", "--threshold", "2", "--sampling", "every,cusum_vol", "-s", "cusum_k=1",
            *[x for k, v in {**FAST, "max_bars": 5}.items() for x in ("-s", f"{k}={v}")]]
    monkeypatch.setattr(sys, "argv", args)
    main()
    c = tracking.client(tmp_path)
    runs = [c.get_run(r["id"]) for r in tracking.list_runs(tmp_path)]
    assert {r.data.params["sampling"] for r in runs} == {"every", "cusum_vol"}
    m = [r.data.metrics for r in runs]
    for key in ("common_logloss", "common_logloss_majority", "common_n", "holdout_common_logloss", "pbo"):
        assert all(key in x for x in m), key
    assert m[0]["common_n"] == m[1]["common_n"] > 50 and m[0]["pbo"] == m[1]["pbo"]


def test_cli_samplings_parse():
    from types import SimpleNamespace

    from pradolab.ml.__main__ import samplings
    assert samplings(SimpleNamespace(sampling="every, cusum_vol", cmd="train")) == ["every", "cusum_vol"]
    for bad in (SimpleNamespace(sampling="every,daily", cmd="train"), SimpleNamespace(sampling="every,cusum_vol", cmd="tune")):
        with pytest.raises(SystemExit):
            samplings(bad)
