import numpy as np
import pytest

from pradolab.backtest.hrp import METHODS, compare, hrp, linkage, method_weights, min_variance_long, portfolio
from pradolab.backtest.statarb import walk_forward

DAY = 86_400_000
PER_DAY = 100


def block_cov(blocks):
    """Block-diagonal covariance from (n assets, variance, within-block correlation) per block."""
    n = sum(b[0] for b in blocks)
    cov, k = np.zeros((n, n)), 0
    for m, var, rho in blocks:
        cov[k:k + m, k:k + m] = var * (rho + (1 - rho) * np.eye(m))
        k += m
    return cov


def test_two_independent_blocks_get_equal_risk():
    # block A: one asset of variance .75; block B: 2 assets, var 1, rho .5, whose inverse-variance portfolio has
    # variance (1 + .5) / 2 = .75 too. HRP splits at the block boundary by inverse variance: half each, so equal
    # risk; equal weight would give B 2/3 of the money because it has more (near-duplicate) assets.
    cov = block_cov([(1, 0.75, 0.0), (2, 1.0, 0.5)])
    w, link, order = hrp(cov)
    assert w == pytest.approx([0.5, 0.25, 0.25])
    rc = w * (cov @ w)  # risk contributions, summing to the portfolio variance
    assert rc[0] == pytest.approx(rc[1:].sum())
    assert link[0, :2].tolist() == [1, 2] and link[-1, 3] == 3  # B merges first, then the blocks


def test_single_asset_gets_weight_one():
    w, link, order = hrp(np.array([[0.04]]))
    assert w.tolist() == [1.0] and order == [0] and link.shape == (0, 4)
    for m in METHODS:
        assert portfolio(m, np.random.default_rng(0).normal(0, 0.01, (50, 1))).tolist() == [pytest.approx(1)]


def test_recursive_bisection_hand_example():
    # vols 1, 2, 3; corr(0, 1) = .8, asset 2 independent. Tree: {0, 1} first, then {2}.
    # {0, 1}: inverse-variance weights (1, 1/4) / 1.25 = (.8, .2), var .64 + .04 * 4 + 2 * .8 * .2 * 1.6 = 1.312
    # top split: {0, 1} gets 1 - 1.312 / (1.312 + 9) = 9 / 10.312, {2} gets 1.312 / 10.312
    # inside {0, 1}: {0} gets 1 - 1 / (1 + 4) = .8, {1} .2
    sd = np.array([1.0, 2.0, 3.0])
    corr = np.array([[1, 0.8, 0], [0.8, 1, 0], [0, 0, 1]])
    w, link, order = hrp(corr * np.outer(sd, sd))
    top = 9 / 10.312
    assert w == pytest.approx([0.8 * top, 0.2 * top, 1.312 / 10.312])
    assert link[0, :2].tolist() == [0, 1] and order == [2, 0, 1]  # scipy order: the lower cluster id first


def test_linkage_is_single_linkage_in_scipy_format():
    d = np.array([[0, 1, 4, 5], [1, 0, 3, 6], [4, 3, 0, 2], [5, 6, 2, 0]], dtype=float)
    link = linkage(d)
    # merges: (0,1) at 1 -> id 4; (2,3) at 2 -> id 5; (4,5) at min(4, 3, 5, 6) = 3
    assert link.tolist() == [[0, 1, 1, 2], [2, 3, 2, 2], [4, 5, 3, 4]]


def panel(seed=0, days=6, n=6):
    rng = np.random.default_rng(seed)
    t = np.arange(days * PER_DAY, dtype=np.int64) * (DAY // PER_DAY) + DAY // PER_DAY - 1
    f = rng.normal(0, 0.003, (len(t), 1))
    r = f * rng.uniform(0.5, 1.5, n) + rng.normal(0, 0.004, (len(t), n)) * np.linspace(0.5, 2, n)
    return t, [f"S{j}USDT" for j in range(n)], 100 * np.exp(np.cumsum(r, axis=0))


@pytest.mark.parametrize("method", METHODS)
def test_no_look_ahead(method):
    t, symbols, price = panel()
    folds = walk_forward(t, 2, 1)
    full = method_weights(method, t, price, folds, 2)
    _, b, c = folds[1]
    later = price.copy()  # everything from the fold's first trading row on changes, that row included
    later[b:] *= np.exp(np.random.default_rng(9).normal(0, 0.05, later[b:].shape))
    later[b + 1:, 2] = np.nan
    part = method_weights(method, t, later, folds, 2)
    assert np.array_equal(full[:c], part[:c])  # the fold's weights saw only rows before b
    assert np.abs(full[folds[0][1]:]).sum(axis=1) == pytest.approx(1)
    assert not full[:folds[0][1]].any()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("noise", [0.0, 1e-7])
def test_flat_column_gets_no_weight(method, noise):
    # a market that is closed in the lookback (a TradFi perp over a weekend): flat or near-flat
    rng = np.random.default_rng(3)
    r = rng.normal(0, 0.01, (200, 4))
    r[:, 2] = rng.normal(0, noise, 200) if noise else 0.0
    w = portfolio(method, r)
    assert np.isfinite(w).all() and w[2] == 0
    assert np.abs(w).sum() == pytest.approx(1)


def test_cli_refuses_formation_under_a_day(monkeypatch, capsys):
    from pradolab.backtest import hrp as mod
    monkeypatch.setattr("sys.argv", ["hrp", "--root", "x", "--start", "2026-10-07", "--end", "2026-10-09",
                                     "--formation-days", "0.5", "--lookbacks", "0.5"])
    with pytest.raises(SystemExit):
        mod.main()
    assert "formation" in capsys.readouterr().err


def test_compare_runs_every_method_through_the_engine():
    t, symbols, price = panel(days=5)
    rep = compare(t, symbols, price, formation_days=2, lookbacks=(1, 2), fee_bps=5.0, slippage_bps=1.0)
    assert {m["method"] for m in rep["trials"]} == set(METHODS)
    assert rep["n_trials"] == len(rep["trials"]) == rep["returns"].shape[1]
    assert all(0 <= m["dsr"] <= 1 and m["turnover"] > 0 for m in rep["trials"])
    assert len(rep["folds_detail"]) == len(rep["folds"]) and rep["folds_detail"][-1]["hrp"]["order"]


def test_saved_run_is_served_to_the_ui(tmp_path):
    from pradolab.backtest.hrp import save
    from pradolab.ui.server import Api
    t, symbols, price = panel(days=4)
    rep = compare(t, symbols, price, formation_days=2, lookbacks=(2,))
    save(rep, str(tmp_path / "ml" / "hrp" / "run-x"), t, symbols, {"start": "a"})
    api = Api(str(tmp_path))
    assert [r["id"] for r in api.hrp_runs()["runs"]] == ["run-x"]
    run = api.hrp_run("run-x")
    assert run["n_trials"] == 6 and run["folds_detail"][0]["hrp"]["link"]
    for bad in ("..", "../x", "", None, "nope"):
        with pytest.raises(ValueError):
            api.hrp_run(bad)


def test_long_only_min_variance():
    # unconstrained min variance shorts asset 1 here (Sigma^-1 1 has a negative entry); long-only puts it at 0
    cov = np.array([[1.0, 1.6], [1.6, 4.0]])  # vols 1 and 2, correlation .8
    assert (np.linalg.solve(cov, np.ones(2)) < 0).any()
    assert min_variance_long(cov) == pytest.approx([1, 0], abs=1e-9)
    cov = np.diag([1.0, 2.0, 4.0])  # all positive: equals the inverse-variance weights
    assert min_variance_long(cov) == pytest.approx(np.array([4, 2, 1]) / 7, abs=1e-6)
