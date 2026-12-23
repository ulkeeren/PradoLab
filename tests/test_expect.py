"""Expected values and surprises of US releases (TG-67) on small made-up tables."""
import json
import math

import pytest

from pradolab.macro import expect, store
from pradolab.macro.sources import et_ms, row

MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def chart(month, labels, **lines):
    cats = [{"label": x} if x[0].isdigit() else {"label": x, "vline": "true"} for x in labels]
    return {"chart": {"subcaption": month}, "categories": [{"category": cats}],
            "dataset": [{"seriesname": k.replace("_", " "), "data": [{"value": v} for v in vs]}
                        for k, vs in lines.items()]}


def body(*charts):
    return json.dumps(charts).encode()


def test_labels_without_a_year_run_into_the_next_one_and_lines_carry_no_value():
    rows = expect.parse_nowcasts(body(chart("2025-12", ["12/30", "CPI Nov", "01/02", "01/12"],
                                            CPI_Inflation=["0.1", "", "0.3"], Actual_CPI_Inflation=["", "", "0.4"])))
    assert rows == [{"series": "cpi_mm", "month": "2025-12", "date": "2025-12-30", "value": 0.1},
                    {"series": "cpi_mm", "month": "2025-12", "date": "2026-01-12", "value": 0.3}]


@pytest.mark.parametrize("bad", [chart("2025-12", ["01/02", "12/30"], CPI_Inflation=["1", "2"]),
                                 chart("2025-12", ["12/30"], CPI_Inflation=["1", "2"]), chart("2025-12", ["12/30"])])
def test_a_changed_file_format_is_refused(bad):
    with pytest.raises(ValueError):
        expect.parse_nowcasts(body(bad))


def test_an_update_goes_through_http_and_only_stores_changes(tmp_path):
    class Http:
        def get(self, url):
            assert url == expect.URL
            return body(chart("2025-11", ["11/03"], Core_CPI_Inflation=["0.2"]))
    assert expect.update(tmp_path, Http()) and expect.update(tmp_path, Http()) is None
    assert store.load(tmp_path, "nowcast") == [
        {"series": "core_cpi_mm", "month": "2025-11", "date": "2025-11-03", "value": 0.2}]


def release(metric, y, m, d, actual, period, **more):
    kind, unit, title = {"cpi_mm": ("CPI", "% m/m", "CPI m/m"), "payrolls": ("NFP", "k", "Nonfarm payrolls"), "gdp":
                         ("GDP", "%", "Real GDP"), "unemployment": ("NFP", "%", "Unemployment rate")}[metric]
    return row(f"us-{metric}-{y}{m:02d}{d:02d}", kind, "US", title + (f" ({period})" if period else ""), et_ms(y, m, d),
               actual=actual, unit=unit, **more)


def save(root, events, nowcasts=({"series": "cpi_mm", "month": "1999-01", "date": "1999-01-04", "value": 0.0},)):
    store.save(root, "events", store.finish(events), store.EVENTS)
    store.save(root, "nowcast", list(nowcasts), expect.NOWCAST)
    return expect.surprises(root)


def monthly(metric, actuals, y=2020):
    """Released on the 10th of the month after each period, the first one for January of year y."""
    return [release(metric, y + (i + 1) // 12, (i + 1) % 12 + 1, 10, a, f"{MONTHS[i % 12]} {y + i // 12}")
            for i, a in enumerate(actuals)]


def test_a_release_is_compared_with_the_last_nowcast_of_an_earlier_day(tmp_path):
    n = [{"series": "cpi_mm", "month": "2020-01", "date": d, "value": v}
         for d, v in (("2020-02-07", 0.1), ("2020-02-09", 0.2), ("2020-02-10", 0.9), ("2020-02-11", 0.8))]
    n += [{"series": "cpi_mm", "month": "2020-02", "date": "2020-02-09", "value": 0.7},
          {"series": "core_cpi_mm", "month": "2020-01", "date": "2020-02-09", "value": 0.6}]
    r, = save(tmp_path, monthly("cpi_mm", [0.5]), n)  # out at 08:30 on 10 February: that day's nowcast came at 10:00
    assert (r["expected"], r["surprise"], r["z"], r["naive"]) == (0.2, pytest.approx(0.3), None, False)


def test_payrolls_use_three_first_prints_and_z_only_past_surprises(tmp_path):
    prints = [100, 200, 300, 260] + [240, 260] * 8
    rows = save(tmp_path / "a", monthly("payrolls", prints))
    assert [r["expected"] for r in rows[:4]] == [None, None, None, 200] and \
        rows[3]["surprise"] == 60 and rows[3]["naive"]
    k = 3 + expect.MIN_PAST
    assert rows[k - 1]["z"] is None
    past = sorted(abs(r["surprise"]) for r in rows[3:k])
    assert rows[k]["sd"] == pytest.approx(1.4826 * (past[5] + past[6]) / 2)
    assert rows[k]["z"] == pytest.approx(rows[k]["surprise"] / rows[k]["sd"])
    later = save(tmp_path / "b", monthly("payrolls", prints[:k + 1] + [-20_000] * (len(prints) - k - 1)))
    assert later[:k + 1] == rows[:k + 1]


def test_the_scale_forgets_old_surprises_and_never_falls_below_the_published_digit(tmp_path):
    n = expect.WINDOW
    rows = save(tmp_path, monthly("unemployment", [4 + 9 * (i % 2) for i in range(14)] + [4.0] * n + [4.3]))
    assert rows[13]["sd"] == pytest.approx(1.4826 * 9)
    assert rows[-1]["sd"] == 0.1 and rows[-1]["z"] == pytest.approx(3)


def test_gdp_estimates_of_one_quarter(tmp_path):
    out = [(2024, 1, "Q4 2023", 1.0), (2024, 2, "Q4 2023", 1.5), (2024, 3, "Q4 2023", 1.4), (2024, 4, "Q1 2024", 2.0),
           (2024, 7, "Q2 2024", 3.0), (2024, 10, "Q3 2024", 5.0), (2024, 11, "Q3 2024", 5.5), (2024, 12, None, None),
           (2025, 1, None, None)]
    rows = save(tmp_path, [release("gdp", y, m, 28, a, q) for y, m, q, a in out])
    # first estimates: the mean of 1, 2 and 3, then of 2, 3 and 5 (first prints); later ones: the estimate before
    assert [r["expected"] for r in rows] == [None, 1.0, 1.5, None, None, 2.0, 5.0, 5.5, pytest.approx(10 / 3)]


def test_a_coming_release_has_an_expectation_and_no_surprise(tmp_path):
    n = [{"series": "cpi_mm", "month": "2020-02", "date": "2020-03-09", "value": 0.25}]
    r = save(tmp_path, monthly("cpi_mm", [0.5]) + [release("cpi_mm", 2020, 3, 10, None, None)], n)[-1]
    assert (r["expected"], r["actual"], r["surprise"], r["z"]) == (0.25, None, None, None)


def test_no_nowcast_is_an_error_that_names_the_command(tmp_path):
    with pytest.raises(SystemExit, match="pradolab.macro.expect"):
        expect.surprises(tmp_path)


def test_the_score_reads_every_series_towards_higher_rates():
    assert expect.score({"payrolls": 1.0, "unemployment": -2.0}) == 1.5  # strong jobs, falling unemployment
    assert expect.score({"cpi_mm": 1.0, "core_cpi_mm": -1.0}) == 0
    assert expect.score({"cpi_mm": None, "core_cpi_mm": 2.0}) == 2 and math.isnan(expect.score({}))


def test_series_of_one_minute_are_one_release():
    r = {"actual": 1.0, "previous": 0.5}
    rows = [{**r, "kind": "PCE", "series": "pce_mm", "ts": 5, "z": 1.0, "surprise": 0.1},
            {**r, "kind": "GDP", "series": "gdp", "ts": 5, "z": 3.0, "surprise": 0.9},
            {**r, "kind": "FOMC", "series": "fomc", "ts": 9, "z": None, "surprise": None}]
    both, fomc = expect.joint(rows)
    assert both["kinds"] == ["PCE", "GDP"] and both["score"] == 2 and both["z"] == {"pce_mm": 1.0, "gdp": 3.0}
    assert both["surprise"] == {"pce_mm": 0.1, "gdp": 0.9} and both["rate_change"] is None
    assert fomc["rate_change"] == 0.5 and math.isnan(fomc["score"])
