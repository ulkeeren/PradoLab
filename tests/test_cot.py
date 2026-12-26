import csv
import io
import zipfile
from types import SimpleNamespace

import numpy as np

from pradolab.xs import cot
from pradolab.xs import portfolio as pf

d = np.datetime64
WEEK = np.timedelta64(7, "D")
MARKETS = ("US stocks", "Technology", "2-year bond", "10-year bond", "EUR", "JPY")


def world(seed=0):
    """(markets, reports): six markets on the weekdays of 2008-2014 but for a few holidays, and a report for every Tuesday."""
    rng = np.random.default_rng(seed)
    date = np.arange(d("2008-01-01"), d("2015-01-01"))
    date = date[np.is_busday(date) & ~np.isin(date, [d("2012-10-29"), d("2012-10-30"), d("2013-11-28")])]
    r = rng.normal(0.0002, 0.01, (len(date), len(MARKETS)))
    m = SimpleNamespace(r=r, price=np.cumprod(1 + r, axis=0), name=np.array(MARKETS), kind=np.array([cot.CONTRACTS[k][0] for k in MARKETS]),
                        day=(date + cot.DAY).astype("M8[ms]").astype(np.int64))
    day = np.arange(d("2008-01-01"), d("2014-12-31"), WEEK)
    x = np.full((len(day), len(cot.CONTRACTS), 13), np.nan)
    x[:, [list(cot.CONTRACTS).index(k) for k in MARKETS]] = rng.uniform(1000, 9000, (len(day), len(MARKETS), 13))
    x[..., cot.OPEN] *= 4
    return m, cot.Reports(day, x)


def test_release_dates():
    day = ["1989-11-15", "1989-11-30", "1991-03-15", "1999-06-01", "2013-09-24", "2013-10-01", "2013-10-29", "2013-11-19", "2013-11-26",
           "2014-12-23", "2018-12-24", "2019-02-05", "2019-03-12", "2021-06-15", "2025-09-30", "2025-12-23", "2025-12-30"]
    want = ["1989-12-20", "1989-12-20", "1991-03-29", "1999-06-15", "2013-09-27", "2013-11-15", "2013-11-15", "2013-11-22", "2013-12-03",
            "2014-12-30", "2019-03-15", "2019-03-15", "2019-03-15", "2021-06-22", "2026-01-09", "2026-01-09", "2026-01-09"]
    assert cot.released(np.array(day, "M8[D]")).tolist() == np.array(want, "M8[D]").tolist()
    # the real dates of the catch-up after the shutdown of 2025 (CFTC, 9 December 2025) are never later than ours
    real = {"2025-09-30": "2025-11-19", "2025-11-18": "2025-12-12", "2025-12-23": "2025-12-29", "2025-11-25": "2025-12-15"}
    for a, b in real.items():
        assert cot.released(np.array([a], "M8[D]"))[0] >= d(b)
    assert cot.released(np.array(["2012-10-23"], "M8[D]"), [d("2012-10-25")])[0] == d("2012-10-30")  # the exchange was shut


def test_a_report_is_known_from_its_release_and_a_lost_contract_is_dropped():
    m, c = world()
    g = pf.grid(m)
    x = c.x.copy()
    eur = list(cot.CONTRACTS).index("EUR")
    x[c.day > d("2012-06-05"), eur] = np.nan
    rows, side = cot.sides(m, g, cot.Reports(c.day, x))
    date = (g.day - 1).astype("M8[ms]").astype("M8[D]")
    assert d("2012-06-08") in date[rows] and d("2012-06-05") not in date[rows]  # Friday, not Tuesday
    assert not ((date[rows] >= d("2013-10-01")) & (date[rows] < d("2013-11-15"))).sum() > 1  # one last report from before the shutdown
    at = side["follow"][rows, MARKETS.index("EUR")]
    assert (at[(date[rows] > d("2010-01-01")) & (date[rows] < d("2012-07-10"))] != 0).all()
    assert (at[date[rows] > d("2012-07-20")] == 0).all()


def test_later_reports_and_prices_change_no_earlier_weight():
    m, c = world()
    g, cut = pf.grid(m), d("2013-06-14")  # a Friday: the report on Tuesday the 11th has just come out
    rng = np.random.default_rng(9)
    x, r = c.x.copy(), m.r.copy()
    x[c.day > d("2013-06-11")] = rng.uniform(1000, 9000, x[c.day > d("2013-06-11")].shape)
    date = (g.day - 1).astype("M8[ms]").astype("M8[D]")
    r[date > cut] = rng.normal(0, 0.03, r[date > cut].shape)
    m2 = SimpleNamespace(**{**vars(m), "r": r, "price": np.cumprod(1 + r, axis=0)})
    changed = 0
    (rows, one), (_, two) = cot.sides(m, g, c), cot.sides(m2, pf.grid(m2), cot.Reports(c.day, x))
    for name in one:
        a, b = (cot.book(q, cot.replace(pf.grid(q), ends=rows), s[name], d("2010-01-01")) for q, s in ((m, one), (m2, two)))
        past = date[a["rows"]] <= cut
        assert np.array_equal(a["weights"][past], b["weights"][past]), name
        assert np.array_equal(a["gross"][date <= cut], b["gross"][date <= cut])
        assert past.sum() > 100 and np.abs(a["weights"][past]).sum() > 0
        changed += not np.allclose(a["weights"][~past], b["weights"][~past])
    assert changed == len(one)


def test_rules_have_the_sign_of_their_paper():
    n = len(cot.CONTRACTS)
    day = np.arange(d("2010-01-05"), d("2014-01-01"), WEEK)
    x = np.full((len(day), n, 13), 100.0)
    x[..., cot.OPEN] = 1000
    up = np.linspace(0, 200, len(day))
    j, k = list(cot.CONTRACTS).index("US stocks"), list(cot.CONTRACTS).index("Technology")
    x[:, j, cot.SPEC_L] += up  # speculators, dealers and small traders buy stocks, hedgers sell them
    x[:, j, cot.DEAL_L] += up
    x[:, j, cot.SMALL_L] += up
    x[:, j, cot.HEDGE_S] += up
    x[:, k, cot.ASSET_L] += up  # asset managers buy technology
    s = {name: v[-1] for name, v in cot.signals(cot.Reports(day, x)).items()}
    assert s["hedgers"][j] == s["pressure"][j] == s["both"][j] == s["follow"][j] == s["dealers"][j] == 1
    assert s["flow"][j] == s["extreme"][j] == s["small"][j] == -1
    assert s["pressure"][k] == s["both"][k] == s["leveraged"][k] == -1
    assert np.isnan(cot.signals(cot.Reports(day[:15], x[:15]))["hedgers"]).all()  # too short a history


def test_files_are_joined_by_code(tmp_path):
    raw = tmp_path / "fundamentals" / "raw"
    raw.mkdir(parents=True)

    def write(name, head, rows):
        text = io.StringIO()
        csv.writer(text).writerows([["Market and Exchange Names", "As of Date in Form YYMMDD", "x", "CFTC Contract Market Code", *head], *rows])
        with zipfile.ZipFile(raw / name, "w") as z:
            z.writestr("annual.txt", text.getvalue())
    legacy = ["Open Interest (All)", "Noncommercial Positions-Long (All)", "Noncommercial Positions-Short (All)", "Commercial Positions-Long (All)",
              "Commercial Positions-Short (All)", "Nonreportable Positions-Long (All)", "Nonreportable Positions-Short (All)"]
    write("deacot1986_2016.zip", legacy, [["S&P", "980602", "", "138741", *[" 100"] * 7], ["E-MINI", "980602", "", "13874A", *["  50"] * 7],
                                          ["ECU", "980602", "", "099741", *["1"] * 7], ["EURO", "990105", "", "099741 ", *["7"] * 7],
                                          ["S&P Consolidated", "100615", "", "13874+", *["900"] * 7], ["S&P", "100615", "", "138741", *["1"] * 7]])
    write("fut_fin_txt_2017.zip", ["Dealer_Positions_Long_All", "Dealer_Positions_Short_All", "Asset_Mgr_Positions_Long_All", "Asset_Mgr_Positions_Short_All",
                                   "Lev_Money_Positions_Long_All", "Lev_Money_Positions_Short_All"], [["S&P", "100615", "", "13874+", *range(6)]])
    c = cot.load(str(tmp_path))
    names = list(cot.CONTRACTS)
    assert c.day.tolist() == [d(k).item() for k in ("1998-06-02", "1999-01-05", "2010-06-15")]
    assert (c.x[0, 0, :7] == 110).all() and (c.x[2, 0, :7] == 900).all() and c.x[2, 0, 7:].tolist() == list(range(6))
    assert np.isnan(c.x[0, names.index("EUR")]).all() and (c.x[1, names.index("EUR"), :7] == 7).all()  # the ECU is not the euro
    again = cot.load(str(tmp_path))
    assert np.array_equal(again.x, c.x, equal_nan=True)
