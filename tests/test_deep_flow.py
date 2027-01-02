"""research/deep_flow.py: read from the record as it is, never a look ahead, and only a flow that leads the price saves anything."""
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("xgboost", reason="needs requirements-ml.txt")
from research import deep_flow as F

DAYS = ("2026-12-28", "2026-12-29", "2026-12-30")
START = int(np.datetime64(DAYS[0], "ms").astype(np.int64))


def book(seed: int, n: int, lead: float):
    """n snapshots half a second apart; with `lead` the best bid grows before the price rises and the best ask before it falls."""
    r = np.random.default_rng(seed)
    push = np.repeat(r.choice([-1.0, 1.0], n // 20 + 1), 20)[:n]
    steps = r.normal(0, 1.0, n) + lead * np.r_[np.zeros(4), push[:-4]]
    mid = 100 * np.exp(np.cumsum(steps) * 1e-5)
    price = np.stack([mid[:, None] + 0.005 + 0.01 * np.arange(20), mid[:, None] - 0.005 - 0.01 * np.arange(20)])  # asks, bids
    grow = np.cumsum(push) - np.r_[np.zeros(100), np.cumsum(push)[:-100]]
    size = 100 + r.normal(0, 1, (2, n, 20))
    size[1, :, 0], size[0, :, 0] = size[1, :, 0] + grow.clip(0) * 0.5, size[0, :, 0] + (-grow).clip(0) * 0.5
    return price, size


def record(root, lead: float, n: int = 20_000):
    for d, day in enumerate(DAYS):
        parts = []
        for k, s in enumerate(("AAAUSDT", "BBBUSDT")):
            price, size = book(10 * d + k, n, lead)
            ts = START + d * F.DAY_MS + np.arange(n) * 500
            T, side, level = (v.ravel() for v in np.meshgrid(np.arange(n), (1, 0), np.arange(20), indexing="ij"))
            parts.append(pa.table({"symbol": [s] * len(T), "ts": ts[T], "bid": side == 1, "level": level.astype(np.int8), "price": price[side, T, level], "qty": size[side, T, level]}))
        t, cut = pa.concat_tables(parts), START + d * F.DAY_MS + n * 250
        for i, k in enumerate((t["ts"].to_numpy() < cut, t["ts"].to_numpy() >= cut)):
            folder = root / "book" / "exchange=binance_futures" / f"date={day}" / f"hour={i:02d}"
            os.makedirs(folder)
            pq.write_table(t.filter(pa.array(k)), folder / f"part-{i}.parquet")


def test_the_extract_is_the_record_and_flow_goes_on_over_two_files(tmp_path):
    record(tmp_path, 0.0, 1000)
    x = F.extract(str(tmp_path), DAYS[0], ("AAAUSDT",), pause=0)["AAAUSDT"]
    price, size = book(0, 1000, 0.0)
    assert len(x["ts"]) == 1000 and np.allclose(x["ask"], price[0, :, 0]) and np.allclose(x["bid_q"], size[1, :, 0])
    for m in (0, 7):
        want = F.flow_imbalance(price[1, :, m], size[1, :, m], price[0, :, m], size[0, :, m])
        assert np.allclose(x["flow"][:, m], want, rtol=1e-3, atol=1e-3)


def test_inputs_know_only_the_past_and_the_target_only_the_future(tmp_path):
    record(tmp_path, 0.0, 1000)
    x = F.extract(str(tmp_path), DAYS[0], ("AAAUSDT",), pause=0)["AAAUSDT"]
    X, names = F.inputs(x)
    cut = {c: v[:601] for c, v in x.items()}
    assert np.allclose(F.inputs(cut)[0], X[:601], rtol=1e-4, atol=1e-4) and X.shape == (1000, len(names)) and np.isfinite(X).all()
    i, mid = names.index("flow3_4"), (x["bid"] + x["ask"]) / 2
    usual = ((x["depth_bid"] + x["depth_ask"]) / 2)[481:601].mean()
    assert np.isclose(X[600, i], x["flow"][597:601, 2].sum() / usual, rtol=1e-4)
    y, end = F.ahead(x["ts"], mid, 10)
    assert np.isclose(y[600], np.log(mid[620] / mid[600]) * 1e4) and end[600] == x["ts"][620] and np.isnan(y[-20:]).all()


def test_an_order_pays_the_next_snapshot_and_waits_no_longer_than_allowed():
    n = 400
    x = {"ts": np.arange(n) * 500, "bid": 100 - 0.01 * np.arange(n), "ask": 100.01 - 0.01 * np.arange(n)}
    start, go = np.array([10]), np.zeros(n, bool)
    assert np.isclose(F.sent(x, go, start, 1)[0], (x["ask"][11] - x["ask"][131]) / x["bid"][10] * 1e4)  # 60 s are 120 snapshots
    go[30] = True
    assert np.isclose(F.sent(x, go, start, 1)[0], (x["ask"][11] - x["ask"][31]) / x["bid"][10] * 1e4)
    assert np.isclose(F.sent(x, go, start, -1)[0], -(x["bid"][11] - x["bid"][31]) / x["bid"][10] * 1e4)
    go[10] = True
    assert F.sent(x, go, start, 1)[0] == 0


def test_only_a_flow_that_leads_the_price_saves_anything(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "HORIZONS", (2, 10, 60))
    monkeypatch.setattr(F, "HOUR_AGO", 1000)
    for lead, good in ((0.0, False), (0.5, True)):
        root = tmp_path / str(lead)
        record(root, lead)
        got = F.run(str(root), str(root), str(root / "cache"), ("AAAUSDT", "BBBUSDT"), DAYS)
        F.show(got)
        best = max(r["r2"] for r in got["strength"]["AAAUSDT"])
        assert (best > 0.02) == good
        trials = [r for r in got["send"] if r["trial"]]
        assert len(trials) == 4 and any(r["saved_bps"] > 0.05 and r["over_old"] > 0.05 for r in trials) == good
