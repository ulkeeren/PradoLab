import numpy as np
import pytest

from pradolab.backtest.hrp import linkage, min_variance_long
from pradolab.xs import alloc, lab
from pradolab.xs.panel import DailyPanel

DAY = 86_400_000
D0 = 1_704_067_200_000  # 2024-01-01


def rand_cov(n, seed=0):
    a = np.random.default_rng(seed).normal(0, 1, (3 * n, n))
    return np.cov(a, rowvar=False) + 0.1 * np.eye(n)


def block_cov(sizes, rho=0.8, var=None):
    n = sum(sizes)
    cov, k = np.zeros((n, n)), 0
    for m in sizes:
        cov[k:k + m, k:k + m] = rho + (1 - rho) * np.eye(m)
        k += m
    v = np.ones(n) if var is None else np.asarray(var)
    return cov * np.sqrt(np.outer(v, v))


def test_erc_equalises_risk_contributions():
    cov = rand_cov(6)
    w = alloc.erc(cov)
    assert w.sum() == pytest.approx(1) and (w > 0).all()
    assert alloc.risk_contributions(w, cov) == pytest.approx(np.full(6, 1 / 6), abs=1e-8)
    b = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert alloc.risk_contributions(alloc.erc(cov, b), cov) == pytest.approx(b, abs=1e-8)


def test_sector_tree_gives_each_sector_the_same_risk():
    # sector A: 4 near-duplicates of variance 1; sector B: 1 coin of variance 4, independent of A. 1/N would give A
    # 80% of the money; the sector tree gives each sector half of the risk
    cov = block_cov([4, 1], var=[1, 1, 1, 1, 4])
    labels = ["A"] * 4 + ["B"]
    w = alloc.tree_parity(cov, labels)
    rc = alloc.risk_contributions(w, cov)
    assert rc[:4].sum() == pytest.approx(0.5) and rc[4] == pytest.approx(0.5)
    assert w[:4] == pytest.approx(np.full(4, w[0]))  # inverse variance inside A: equal
    c = cov[:4, :4] * np.sqrt(np.outer([1, 2, 3, 4], [1, 2, 3, 4]))
    assert alloc.tree_parity(c, ["A"] * 4) == pytest.approx(alloc.ivp(c))  # a single sector: just the inner rule


def test_average_linkage_and_clusters():
    d = np.array([[0, 1, 4], [1, 0, 6], [4, 6, 0.0]])
    assert linkage(d, "average").tolist() == [[0, 1, 1, 2], [2, 3, 5, 3]]
    assert linkage(d).tolist() == [[0, 1, 1, 2], [2, 3, 4, 3]]  # single linkage unchanged
    cov = block_cov([3, 2, 3], rho=0.9)  # three clear blocks, uncorrelated with each other
    lab_ = alloc.clusters(cov, 3)
    assert len(set(lab_[:3])) == len(set(lab_[3:5])) == len(set(lab_[5:])) == 1 and len(set(lab_)) == 3


def test_nco_with_one_group_is_min_variance():
    cov = rand_cov(5, seed=1)
    assert alloc.nco(cov, [0] * 5) == pytest.approx(min_variance_long(cov), abs=1e-6)
    for rule in alloc.RULES:
        w = alloc.allocate(rule, cov, ["A", "A", "B", "B", "C"])
        assert w.sum() == pytest.approx(1) and (w >= -1e-12).all(), rule


def panel(t=200, n=6, seed=2):
    rng = np.random.default_rng(seed)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (t, n)), axis=0))
    hole = np.zeros(t, dtype=bool)
    return DailyPanel(D0 + np.arange(t, dtype=np.int64) * DAY, ["BTCUSDT"] + [f"S{j}USDT" for j in range(1, n)],
                      ["A", "A", "B", "B", "C", "C"][:n], price, price, np.ones((t, n), dtype=bool),
                      np.zeros((t, n)), np.ones((t, n), dtype=bool), hole, {})


def test_monthly_weights_use_only_the_past():
    p = panel()
    rows = alloc.rebalance_rows(p)
    assert [str(np.datetime64(int(p.day[t]), "ms").astype("datetime64[D]"))[-2:] for t in rows] == ["01"] * len(rows)
    cut = rows[-1] + 1  # the last rebalance's own day is the last row it may see
    q = DailyPanel(p.day[:cut], p.symbols, p.sector, p.close[:cut], p.fill[:cut], p.fresh[:cut], p.funding[:cut],
                   p.universe[:cut], p.hole[:cut], {})
    for family, params, fn in alloc.GRID:
        a, b = fn(p, lab.context(p), lookback=60)[:cut], fn(q, lab.context(q), lookback=60)
        assert np.array_equal(a, b, equal_nan=True), family
        assert np.nansum(a[rows[-1]]) == pytest.approx(1) and np.isnan(a[rows[-1] + 1:]).all()
