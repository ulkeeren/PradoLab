"""The monthly strategies live: the day they are due, what they may hold, what is written down, and new official files (TG-86)."""
import datetime
import json
from types import SimpleNamespace

import numpy as np
import pytest

from pradolab.xs import joined as j
from pradolab.xs import tradfi, value
from test_blends import world
from test_value import DAY

PICKS = (tradfi.Pick("SPYUSDT", "US stocks", "stocks"), tradfi.Pick("TMFUSDT", "10-year bond", "bonds", scale=4.0),
         tradfi.Pick("USDJPYUSDC", "JPY", "currencies", -1), tradfi.Pick("AAA", "AAA", "coins"))


def weekdays(first: str, last: str) -> np.ndarray:
    d = np.arange(first, last, dtype="M8[D]")
    return (d[np.is_busday(d)].astype(np.int64) + 1) * DAY


def test_a_month_is_decided_at_its_last_close_and_repeated_every_fifth_day():
    day = weekdays("2026-03-02", "2026-04-20")
    k = int(np.flatnonzero(j.month_of(day) == "2026-03")[-1])
    assert j.due(day[:k + 1]) is None  # nobody knows yet that the month is over
    assert [j.due(day[:n + 1]) for n in range(k + 1, k + 12)] == [
        ("2026-03", int(day[k]), int(day[n])) for n in [k + 1] * 5 + [k + 6] * 5 + [k + 11]]


def test_funding_goes_on_from_the_panel_to_the_candles():
    p = SimpleNamespace(day=np.arange(1, 5) * DAY, symbols=["A", "B"], funding=np.arange(8.0).reshape(4, 2))
    c = lambda x: np.column_stack([np.arange(3, 8) * DAY, np.ones((5, 3)), np.arange(5) + x])  # noqa: E731
    f = j.funding(p, {"A": c(10.0), "B": c(20.0)})
    assert (f.day / DAY).tolist() == [1, 2, 3, 4, 5, 6]  # the last row was not complete, and no row is after the last candle's day
    assert f.funding.tolist() == [[0, 1], [2, 3], [4, 5], [12, 22], [13, 23], [14, 24]]


def test_weights_in_contracts():
    got = j.weights({"US stocks": 0.5, "10-year bond": -0.4, "JPY": 0.3, "CHF": 9.0}, PICKS)
    assert got == pytest.approx({"SPYUSDT": 0.5, "TMFUSDT": -0.1, "USDJPYUSDC": -0.3})
    assert sum(map(abs, j.weights({"US stocks": 3.0, "JPY": -3.0}, PICKS).values())) == pytest.approx(tradfi.GROSS)


def test_a_market_without_a_contract_is_never_held():
    m, f, more = world()
    m = value.honest(m, f.rate)
    names = ["US stocks", "10-year bond", "EUR", "JPY", "GBP", "AUD", "AAA"]
    g, rows, full = j.books(m, f, more)
    at = int(g.day[rows[-1]])
    g2, rows2, out = j.books(j.stop(m, names, at - j.STOPPED_MS), f, more)
    gone = ~np.isin(m.name, names)
    assert g2.day[rows2[-1]] == at and any(np.abs(x[-1, gone]).any() for x in full.values())
    assert not any(np.abs(x[-1, gone]).any() for x in out.values()) and sum(np.abs(x[-1]).any() for x in out.values()) > 8


def test_accounts_decide_once_a_month_and_wait_for_their_regime(tmp_path, monkeypatch):
    day, made = weekdays("2026-03-02", "2026-04-04"), []
    w = SimpleNamespace(m=SimpleNamespace(name=np.array(["US stocks"]), r=np.zeros((len(day), 1)), day=day), picks=PICKS)
    monkeypatch.setattr(j.mk, "load", lambda root: SimpleNamespace(name=np.array(["US stocks", "10-year bond", "JPY"])))
    monkeypatch.setattr(j, "last", lambda root: {"US stocks": 1})
    monkeypatch.setattr(tradfi, "states", lambda w, coin: np.array([1.0, 0.0, -1.0, coin]))

    def run(make, root, today, picks, at, path):
        made.append((today, at, len(picks)))
        j.keep(path, root, {"blends:trend_carry": np.array([[0.2, 0.3, 0.4, 0.1]]), "value:fx_cvm": np.array([[0, 0, 0.5, 0]])}, [q.market for q in PICKS], 0)

    a = j.accounts(tmp_path, w, 0.0, run)
    b = j.accounts(tmp_path, w, np.nan, run)
    assert len(made) == 1 and made[0] == (day[-1], day[j.month_of(day) == "2026-03"][-1], 4)
    assert set(a) == {"blends:trend_carry", "blends:trend_carry@trend", "value:fx_cvm"} and set(b) == set(a) - {"blends:trend_carry@trend"}
    assert set(a["blends:trend_carry"]["weights"]) == {"SPYUSDT", "TMFUSDT", "USDJPYUSDC", "AAA"}
    assert set(a["blends:trend_carry@trend"]["weights"]) == {"SPYUSDT", "USDJPYUSDC"} and a["value:fx_cvm"]["about"]["group"] == "value"
    assert a["value:fx_cvm"]["day"] == day[j.month_of(day) == "2026-04"][0]


def test_what_was_decided_on_official_closes_stays(tmp_path, monkeypatch):
    m, f, more = world()
    m = value.honest(m, f.rate)
    monkeypatch.setattr(j, "world", lambda root, day: (m, f, more))
    monkeypatch.setattr(j, "last", lambda root: {"US stocks": 1})
    assert "the first decision that counts" in j.follow(tmp_path, 0)
    monkeypatch.setattr(j, "FROZEN", "1983-07")
    text = j.follow(tmp_path, 0)
    files = sorted((tmp_path / "blends" / "forward").iterdir())
    assert files[0].name == "1983-07.json" and f"{len(files)} months" in text and "blends:mix" in text
    z = json.loads(files[0].read_text())
    assert z["last"] == {"US stocks": 1} and z["books"]["blends:hedge"]
    files[0].write_text(json.dumps({**z, "books": {k: {} for k in z["books"]}}))
    assert j.follow(tmp_path, 0) != text and not json.loads(files[0].read_text())["books"]["blends:hedge"]


def test_new_files_replace_the_old_ones_only_together_and_only_if_they_work(tmp_path, monkeypatch):
    names = ("markets/raw/a.csv", "fundamentals/raw/b.csv", "fundamentals/raw/c.csv")
    for n in names:
        (tmp_path / n).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / n).write_text("5")
    monkeypatch.setattr(j, "last", lambda root: {n: int((j.os.path.exists(p := f"{root}/{n}") and open(p).read()) or 0) for n in names})
    monkeypatch.setattr(j.fundamentals, "changing", lambda today: dict.fromkeys(names, "url"))

    def get(new):
        def fetch(url, dest):
            x = new[names.index(j.os.path.relpath(dest, tmp_path / "refresh").replace("\\", "/"))]
            if x is None:
                raise OSError("down")
            with open(dest + ".part", "w") as fh:
                fh.write(x)
            j.os.replace(dest + ".part", dest)
        return fetch

    now = lambda: [(tmp_path / n).read_text() for n in names]  # noqa: E731
    today = datetime.date(2026, 12, 27)
    for bad in ("4", "not a number"):
        assert "KEPT THE OLD FILES" in j.refresh(tmp_path, today, get(["6", bad, None])) and now() == ["5", "5", "5"]
    assert "2 official files are new, 1 failed" in j.refresh(tmp_path, today, get(["6", "5", None])) and now() == ["6", "5", "5"]
    with pytest.raises(OSError, match="down"):
        j.refresh(tmp_path, today, get([None] * 3))
