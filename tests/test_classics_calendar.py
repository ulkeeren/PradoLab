"""Calendar rules on real dates and event rules on small markets, where the right book is known by hand."""
import numpy as np
import pytest

from pradolab.macro import store
from pradolab.xs import lab
from pradolab.xs.classics import calendar as cal
from pradolab.xs.classics import events as ev
from pradolab.xs.panel import DailyPanel

DAY = 86_400_000
N = 11  # BTC and ten coins


def date(s):
    return int(np.datetime64(s, "ms").astype(np.int64))


def market(start, r, funding=None):
    """A panel of simple daily returns: r[t] is what the coins earn on the date day[t], close[0] = 100."""
    r = np.asarray(r, dtype=float)
    close = 100 * np.cumprod(np.vstack([np.ones(r.shape[1]), 1 + r[:-1]]), axis=0)
    t, n = r.shape
    return DailyPanel(date(start) + np.arange(t, dtype=np.int64) * DAY,
                      ["BTCUSDT"] + [f"S{j}USDT" for j in range(1, n)], ["A"] * n, close, close, np.ones((t, n), bool),
                      np.zeros((t, n)) if funding is None else funding,
                      np.ones((t, n), bool), np.zeros(t, bool), {})


def days_held(fn, start="2024-03-15", days=60, **ctx):
    p = market(start, np.zeros((days, 2)))
    w = fn(p, ctx)
    assert not w[:, 1].any() and set(np.unique(w)) == {0.0, 1.0}
    return [str(np.datetime64(int(d), "ms"))[5:10] for d in p.day[w[:, 0] == 1]]


def test_days_of_the_week_and_the_month():
    assert days_held(cal.monday, "2024-04-01", 14) == ["04-01", "04-08"]
    assert days_held(cal.weekdays, "2024-04-04", 7) == ["04-04", "04-05", "04-08", "04-09", "04-10"]
    assert days_held(cal.turn_of_month, "2024-02-20", 45) == ["02-29", "03-01", "03-02", "03-03",
                                                              "03-31", "04-01", "04-02", "04-03"]


def test_the_expiry_week_ends_before_the_last_friday():
    assert days_held(cal.expiry_week, "2024-03-01", 61) == \
        ["03-22", "03-23", "03-24", "03-25", "03-26", "03-27", "03-28"] + [f"04-{d}" for d in range(19, 26)]
    assert days_held(cal.expiry_week, "2024-05-20", 12)[-1] == "05-30"  # the 31st is the last Friday and the last day


def test_even_weeks_after_a_fed_decision_by_hand():
    got = days_held(cal.fomc_cycle, "2024-03-15", 50, fomc=np.array(["2024-03-20", "2024-05-01"], "datetime64[D]"))
    assert got == [f"03-{d}" for d in range(19, 26)] + [f"04-0{d}" for d in range(2, 9)] + \
        [f"04-{d}" for d in range(16, 23)] + ["04-30", "05-01", "05-02", "05-03"]  # Tuesday to Monday, with weekends


def test_the_fed_cycle_does_not_need_the_future_beyond_the_published_dates():
    meetings = np.array(["2024-03-20", "2024-05-01"], "datetime64[D]")
    full = cal.fomc_cycle(market("2024-03-15", np.zeros((60, 2))), {"fomc": meetings})
    for k in range(1, 60):
        assert np.array_equal(cal.fomc_cycle(market("2024-03-15", np.zeros((k, 2))), {"fomc": meetings}), full[:k])


def test_only_scheduled_decisions_count(tmp_path):
    rows = [{"id": s, "kind": k, "ts": date(s)} for s, k in [("2020-01-29T19:00", "FOMC"), ("2020-03-03T15:00", "FOMC"),
                                                             ("2020-04-29T18:00", "FOMC"), ("2020-05-01T18:00", "CPI")]]
    store.save(str(tmp_path), "events", rows, store.EVENTS)
    assert cal.fomc_days(str(tmp_path)).astype(str).tolist() == ["2020-01-29", "2020-04-29"]


def test_same_weekday_ranks_the_past_returns_of_the_day_to_come():
    """Coin 1 rises on every Tuesday and coin 2 falls; on other days they do the opposite."""
    r = np.zeros((7 * 21, 5))  # starts on Monday 2024-01-01, so date row 1 is a Tuesday
    tuesday = np.arange(len(r)) % 7 == 1
    r[:, 1], r[:, 2] = np.where(tuesday, 0.02, -0.002), np.where(tuesday, -0.02, 0.002)
    p = market("2024-01-01", r)
    w = cal.same_weekday(p, lab.context(p))
    assert w[-6].tolist() == [0, 0.5, -0.5, 0, 0]  # the last Tuesday's book
    assert w[-5].tolist() == w[-7].tolist() == [0, -0.5, 0.5, 0, 0]
    assert not w[7 * 15].any() and w[7 * 16 + 1].any()  # 16 of the 20 weeks are needed


# --- events ---------------------------------------------------------------------------------------------------------

def noise(t, seed=0):
    return np.random.default_rng(seed).normal(0, 0.01, (t, N))


def test_zscore_leaves_today_out_of_its_own_yardstick():
    x = np.array([[1.0], [3.0], [1.0], [3.0], [10.0]])
    assert ev.zscore(x, 4)[-1, 0] == pytest.approx(8)  # mean 2, sd 1
    assert np.isnan(ev.zscore(x, 5)[2, 0])


def test_recent_keeps_the_latest_side():
    side = np.array([[0], [1], [0], [0], [1], [-1], [0], [0]])
    assert ev.recent(side, 2)[:, 0].tolist() == [0, 1, 1, 0, 1, -1, -1, 0]


def test_a_jump_is_followed_for_one_day_and_a_crash_is_bought_for_two():
    r = noise(120)
    r[99:101] = 0
    r[99, 3], r[99, 4] = 0.08, -0.12  # closes at row 100
    p = market("2024-01-01", r)
    ctx = lab.context(p)
    drift, crash = ev.abnormal_drift(p, ctx), ev.crash_rebound(p, ctx)
    assert drift[100].tolist() == [0, 0, 0, 0.1, -0.1] + [0] * 6 and not drift[101].any()
    assert crash[100].tolist() == crash[101].tolist() == [0] * 4 + [0.1] + [0] * 6
    assert np.abs(crash).sum() == pytest.approx(0.2)


def test_more_than_ten_events_share_the_equity():
    p = market("2024-01-01", np.zeros((2, 20)))
    assert ev._slots(p, np.ones((2, 20)))[0] == pytest.approx(np.full(20, 0.05))


def test_volume_premium_by_hand():
    v = np.tile([[1.0], [4], [2], [3], [2.5], [2.7]], (1, N))  # never the first or the last of its four days
    v[:, 1] = 1, 2, 3, 4, 2.5, 9  # the highest of four on rows 3 and 5
    v[:, 2] = 4, 3, 2, 1, 2.5, 2.2  # the lowest of four on row 3 only: no book on row 5
    p = market("2024-01-01", np.zeros((6, N)))
    w = ev.volume_premium(p, {"ohlcv": {"volume": v}}, window=4, tail=1, hold=2)
    assert w[3].tolist() == w[4].tolist() == [0, 0.25, -0.25] + [0] * 8 and not w[[0, 1, 2, 5]].any()


def test_young_perps_are_shorted_against_old_ones():
    p = market("2024-01-01", np.zeros((30, N)))
    p.close[:10, 4], p.close[:20, 5] = np.nan, np.nan
    w = ev.young_short(p, {})
    assert w[28, 5] == w[28, 4] == -0.25 and w[28].sum() == 0 and (w[28] > 0).sum() == 2
    assert np.isnan(w[27]).all()  # traded every 7 days


def test_a_crowd_needs_an_unusual_rate_beyond_the_default():
    t, base = 120, 1e-4 * np.random.default_rng(1).normal(1, 0.1, (120, N))
    base[99, 1:5] = 2e-3, -2e-3, 2.9e-4, 5e-5  # the last two are unusual, but no crowd pays
    p = market("2024-01-01", noise(t), base)
    side = ev.crowd(p)
    assert not side[99].any() and side[100, 1:5].tolist() == [1, -1, 0, 0]  # row 99's funding is paid after row 99
    assert side[106, 1:3].tolist() == [1, -1] and not side[107, 1:3].any()
    assert ev.funding_extreme(p, {}, side=-1)[100, 1:3].tolist() == [-0.1, 0.1]
    ctx = lab.context(p)
    plain, guarded = ev.tsmom(p, ctx, 30), ev.funding_guard(p, ctx)
    vetoed = np.sign(plain) == side
    assert (vetoed & (plain != 0)).any() and not guarded[vetoed].any()
    assert np.array_equal(guarded[~vetoed], plain[~vetoed])


def test_a_constant_default_rate_is_no_crowd():
    p = market("2024-01-01", noise(150), np.full((150, N), 0.0001 * 3))
    p.funding[100:, 1] = 0.0001 + 0.0001 + 0.0001000000001
    assert not ev.crowd(p).any()
