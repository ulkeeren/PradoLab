"""The daily returns of the markets that are not coins, on small files written by hand and on the real ones."""
import os
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from pradolab.xs import markets as mk
from pradolab.xs import phases

ROOT = r"E:\tgdata"
FACTORS = """This file was created by hand

,Mkt-RF,SMB,HML,RF
20240102,    1.00,   0.10,   0.20,    0.02
20240103,   -2.00,   0.10,   0.20,    0.02
20240105,    0.50,   0.10,   0.20,    0.02

Copyright
"""
INDUSTRIES = """Missing data are indicated by -99.99 or -999.

  Average Value Weighted Returns -- Daily
,Cnsmr,Manuf,HiTec,Hlth,Other
20240102,   1.02,   0.02,   0.02,   0.02, -99.99
20240103,   0.02,   0.02,   0.02,   0.02,   3.02
20240105,   0.02,   0.02,   0.02,   0.02,   0.02

  Average Equal Weighted Returns -- Daily
,Cnsmr,Manuf,HiTec,Hlth,Other
20240102,  50.00,  50.00,  50.00,  50.00,  50.00
"""


def zipped(path, name, text):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(name, text)


def end(date):
    """The midnight that ends the date, in ms."""
    return int(np.datetime64(date, "ms").astype(np.int64)) + mk.DAY_MS


@pytest.fixture
def root(tmp_path):
    raw = tmp_path / "markets" / "raw"
    raw.mkdir(parents=True)
    zipped(raw / mk.FACTORS, "f.csv", FACTORS)
    zipped(raw / mk.INDUSTRIES, "i.csv", INDUSTRIES.replace("\n", "\r\n"))
    names = [f"SVENY{n:02d}" for n in range(1, 31)]
    flat, up = ",".join(["4.0"] * 30), ",".join(["4.0"] + ["4.1"] * 29)
    rows = [("2024-01-02", flat), ("2024-01-03", up), ("2024-01-04", ",".join(["NA"] * 30)), ("2024-01-08", up)]
    (raw / mk.CURVE).write_text(f"A note\n\nDate,BETA0,BETA1,BETA2,BETA3,{','.join(names)},TAU1,TAU2\n"
                                + "".join(f"{d},4,0,0,0,{y},1.5,-999.99\n" for d, y in rows))
    series = []
    for name, (code, start) in mk.FLOATING.items():
        obs = [("1970-01-01", "99", "A"), ("2024-01-02", "2.0", "A"), ("2024-01-03", "-9999", "ND"), ("2024-01-04", "2.5", "A")]
        series.append(f'<k:Series FREQ="9" SERIES_NAME="{code}">' + "".join(
            f'<f:Obs OBS_STATUS="{s}" OBS_VALUE="{v}" TIME_PERIOD="{d}"/>' for d, v, s in obs) + "</k:Series>")
    zipped(raw / mk.RATES, "H10_data.xml", f'<m xmlns:k="k" xmlns:f="f">{"".join(series)}</m>')
    # Friday 5 January to Monday 8 January 2024, the last two days in microseconds.
    bars = [("2024-01-05", 100, 1), ("2024-01-06", 200, 1), ("2024-01-07", 50, 1000), ("2024-01-08", 110, 1000)]
    for i in (0, 2):
        zipped(raw / f"PAXGUSDT-1d-2024-0{i + 1}.zip", "g.csv",
               "".join(f"{(end(d) - mk.DAY_MS) * unit},1,1,1,{c},9\n" for d, c, unit in bars[i:i + 2]))
    return tmp_path


def at(m, name, date, what="r"):
    return getattr(m, what)[m.day.tolist().index(end(date)), m.name.tolist().index(name)]


def test_stocks_are_fractions_less_the_bill(root):
    """Percent become fractions, a missing value NaN, and the equal weighted block is not read."""
    m = mk.load(str(root))
    assert at(m, "US stocks", "2024-01-03") == pytest.approx(-0.02)
    assert at(m, "Consumer", "2024-01-02") == pytest.approx(0.01)
    assert np.isnan(at(m, "Other stocks", "2024-01-02"))
    assert at(m, "Other stocks", "2024-01-03") == pytest.approx(0.03)


def test_a_closed_day_has_no_return_and_the_same_price(root):
    m = mk.load(str(root))
    assert np.isnan(at(m, "US stocks", "2024-01-04"))
    assert at(m, "US stocks", "2024-01-04", "price") == at(m, "US stocks", "2024-01-03", "price") == pytest.approx(1.01 * 0.98)
    assert np.isnan(at(m, "US stocks", "2024-01-08", "price"))  # after its last day


def test_a_bond_return_by_hand(root):
    """Two years at 4.0%, sold a day later as 2 years less a day at 4.1% (one year is still at 4.0%)."""
    m = mk.load(str(root))
    dt = 1 / 365.25
    sold = 0.041 - 0.001 * dt
    assert at(m, "2-year bond", "2024-01-03") == pytest.approx(np.expm1(2 * 0.04 - (2 - dt) * sold) - 0.0002, abs=1e-12)
    # After the closed day: five calendar days, the bill of 5 January, then three days at the one-year yield.
    dt, sold = 5 / 365.25, 0.041 - 0.001 * 5 / 365.25
    assert at(m, "2-year bond", "2024-01-08") == pytest.approx(
        np.expm1(2 * 0.041 - (2 - dt) * sold) - 0.0002 - 0.04 * 3 / 365.25, abs=1e-12)
    assert np.isnan(at(m, "2-year bond", "2024-01-04"))


def test_currencies_are_dollars_per_unit(root):
    """The euro is quoted in dollars, the yen per dollar: the same numbers move them in opposite directions."""
    m = mk.load(str(root))
    assert at(m, "EUR", "2024-01-04") == pytest.approx(0.25)
    assert at(m, "JPY", "2024-01-04") == pytest.approx(-0.2)
    assert np.isnan(at(m, "JPY", "2024-01-03"))
    assert end("1970-01-01") not in m.day  # before the float began


def test_gold_skips_the_weekend_and_reads_both_time_units(root):
    m = mk.load(str(root))
    assert at(m, "Gold", "2024-01-08") == pytest.approx(0.10 - 0.04 * 3 / 365.25)
    assert end("2024-01-06") not in m.day and end("2024-01-07") not in m.day


def test_the_cache_is_used_until_a_raw_file_changes(root, monkeypatch):
    m = mk.load(str(root))
    monkeypatch.setattr(mk, "build", lambda raw: "built")
    again = mk.load(str(root))
    assert again.name.tolist() == m.name.tolist() and np.array_equal(again.r, m.r, equal_nan=True)
    raw = root / "markets" / "raw" / mk.FACTORS
    os.utime(raw, ns=(1, 1))
    monkeypatch.setattr(mk, "atomic_write", lambda path, write: None)
    assert mk.load(str(root)) == "built"


def test_thresholds_follow_the_volatility():
    """Half the stocks' volatility halves them, four times the volatility stops at 40% and 30%."""
    x = np.random.default_rng(0).normal(0, 0.01, 500)
    m = mk.Markets(np.array(["US stocks", "Health", "calm", "wild"]), np.array(["stocks", "stocks", "bonds", "gold"]),
                   np.arange(500), np.c_[x, 3 * x, x / 2, 4 * x], np.ones((500, 4)), np.ones((500, 6)))
    up, down = mk.phases_of(m)
    assert up == pytest.approx([0.20, 0.20, 0.10, 0.40]) and down == pytest.approx([0.15, 0.15, 0.075, 0.30])


@pytest.mark.skipif(not os.path.isdir(os.path.join(ROOT, "markets", "raw")), reason="the real files are not here")
def test_known_facts_in_the_real_files():
    m = mk.load(ROOT)
    assert at(m, "US stocks", "1987-10-19") == pytest.approx(-0.1744)
    assert at(m, "US stocks", "1929-10-28") < -0.10
    # 17 to 18 March 2009: the Fed announced it would buy Treasuries and the 10-year yield fell by about half a point.
    assert 0.03 < at(m, "10-year bond", "2009-03-18") < 0.07
    assert at(m, "CHF", "2015-01-15") > 0.10  # the Swiss National Bank dropped the floor under the euro
    assert at(m, "GBP", "2016-06-24") < -0.05  # the referendum
    assert m.day[np.isfinite(m.price[:, m.name.tolist().index("EUR")])][0] == end("1999-01-04")
    raw = os.path.join(ROOT, "markets", "raw")
    assert mk._rates(os.path.join(raw, mk.RATES))["EUR"][1][0] == pytest.approx(1.1812)
    day, close = mk._gold([os.path.join(raw, f) for f in sorted(os.listdir(raw)) if f.startswith("PAXGUSDT")])
    assert day[0] == end("2020-08-28") and np.all((day // mk.DAY_MS + 2) % 7 < 5) and np.all(close > 1000)
    up, down = mk.phases_of(m)
    j = m.name.tolist().index("US stocks")
    dated = phases.swings(m.price[:, j], up[j], down[j])[1]
    assert dated[m.day.tolist().index(end("1932-01-04"))] == -1  # inside the great bear market


def test_coins_join_on_their_own_days():
    d0 = int(np.datetime64("2020-01-10", "ms").astype(np.int64))
    m = mk._panel([("US stocks", "stocks", d0 + mk.DAY_MS * np.array([0, 3, 4]), np.array([np.nan, 0.01, -0.02]))],
                  d0 + mk.DAY_MS * np.array([3, 5]), np.array([[4.0] * 6, [5.0] * 6]))  # the second day has no return: left out
    day = d0 + mk.DAY_MS * np.arange(40)
    close = np.full((40, 3), np.nan)
    close[:, 0], close[2:, 1], close[25:, 2] = np.arange(100, 140), np.arange(50, 88), 1.0  # the last one is listed too late
    funding = np.zeros((40, 3))
    funding[4, 0] = 0.001  # paid by who held from midnight 4 to midnight 5
    got = mk.with_coins(m, SimpleNamespace(symbols=["AUSDT", "BUSDT", "CUSDT"], day=day, close=close, funding=funding))
    assert got.name.tolist() == ["US stocks", "AUSDT", "BUSDT"] and got.kind.tolist() == ["stocks", "coins", "coins"]
    assert np.flatnonzero(np.isfinite(got.curve[:, 0])).tolist() == [3] and got.curve[3, 5] == 4
    assert len(got.day) == 40 and np.flatnonzero(np.isfinite(got.r[:, 0])).tolist() == [3, 4]
    assert got.r[5, 1] == pytest.approx(105 / 104 - 1 - 0.001) and got.r[4, 1] == pytest.approx(104 / 103 - 1)
    assert np.isnan(got.r[2, 2]) and got.r[3, 2] == pytest.approx(1 / 50) and got.price[4, 0] == pytest.approx(1.01 * 0.98)


def test_the_curve_gives_back_the_published_yields(root):
    m = mk.load(str(root))
    got = mk.zero(m.curve, 2)
    assert np.isfinite(got).sum() == 3 and got[np.isfinite(got)] == pytest.approx(0.04)  # flat, and no second hump
    real = np.array([[0.00327110750461439, 4.71643676030438, -484.418336096841, 495.64724713203, 14.1194192224101, 14.3215290361515]])
    assert mk.zero(real, 1) == pytest.approx(0.047105, abs=1e-6) and mk.zero(real, 30) > mk.zero(real, 2)
