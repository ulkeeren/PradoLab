"""The schedule of the training: when a job may run, that a cut one goes on, that nothing runs twice or unregistered, and how
challengers are scored against champions."""
import ctypes
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from pradolab.xs import deskrun, signals, trainer
from pradolab.xs.panel import DAY_MS, DailyPanel
from pradolab.xs.trainer import AROUND, MINUTE_MS, Job, Trainer

DAY = 20_800 * DAY_MS
at = lambda h, m=0: DAY + (h * 60 + m) * MINUTE_MS  # noqa: E731  UTC; Istanbul is three hours later


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.now += s * 1000


def make(tmp_path, monkeypatch, now, code="pass", minutes=30, every=1, memory=lambda: (8.0, 8.0), commit=lambda: "abc", events=()):
    monkeypatch.setattr(trainer, "releases", lambda root: list(events))
    monkeypatch.setitem(trainer.TRIALS, "t", lambda: ["one", "two"])
    monkeypatch.setattr(trainer.subprocess, "Popen", lambda cmd, **kw: Child(code))
    clock = Clock(now)
    return clock, Trainer(str(tmp_path), (Job("job", every, ("x", "{root}"), minutes, "t"),), clock, clock.sleep, memory, commit)


class Child:
    """Ends after three polls, with 0 or `code` if that is a number, never ("forever"), or at once with an error ("fail")."""
    started = 0

    def __init__(self, code):
        Child.started += 1
        self.code, self.polls, self.killed, self.returncode = code, 0, False, None

    def poll(self):
        self.polls += 1
        if self.code == "fail":
            self.returncode = 1
        elif self.code != "forever" and self.polls > 2:
            self.returncode = self.code if isinstance(self.code, int) else 0
        return self.returncode

    def kill(self):
        self.killed, self.returncode = True, -9

    def wait(self):
        return self.returncode


def test_no_training_at_night_and_around_releases():
    shut = trainer.windows(at(12), [at(13, 30)])
    left = lambda h, m=0: trainer.room(at(h, m), shut) // MINUTE_MS  # noqa: E731
    assert left(12) == 60 and left(12, 59) == 1  # 13:00 is half an hour before the release
    assert left(13) == 0 and left(13, 59) == 0 and left(14) == 9 * 60 + 50
    assert left(23, 49) == 1 and left(23, 50) == 0  # 02:50 in Istanbul
    assert left(24, 30) == 0 and left(25, 19) == 0 and left(25, 20) > 0  # until 04:20
    early = trainer.windows(at(0, 30), [])
    assert trainer.room(at(0, 30), early) == 0 and trainer.room(at(1, 20), early) == (22 * 60 + 30) * MINUTE_MS  # yesterday's window


def test_a_release_that_is_over_is_forgotten():
    assert (at(13), at(14)) not in trainer.windows(at(14), [at(13, 30)])
    assert (at(13, 30) - AROUND, at(13, 30) + AROUND) in trainer.windows(at(13, 59), [at(13, 30)])


def test_due():
    job, once = Job("a", 7, (), 1, ""), Job("b", None, (), 1, "")
    assert trainer.due(job, {}, at(5)) and trainer.due(once, {}, at(5))
    assert not trainer.due(job, {"done": at(5) - 6 * DAY_MS}, at(5)) and trainer.due(job, {"done": at(23) - 7 * DAY_MS}, at(5))
    assert not trainer.due(once, {"done": 0}, at(5))
    once_failed = {"tried": at(5), "tries": 1}
    assert not trainer.due(job, once_failed, at(5, 29)) and trainer.due(job, once_failed, at(5, 30))
    assert not trainer.due(job, {"tried": at(5), "tries": 3}, at(20)) and trainer.due(job, {"tried": at(5), "tries": 3}, at(24, 1))


def test_a_job_runs_once_a_day_and_is_registered_first(tmp_path, monkeypatch):
    clock, t = make(tmp_path, monkeypatch, at(5))
    assert t.tick() and not t.tick()
    assert trainer.load(tmp_path)["job"]["done"] == clock.now  # survives a restart
    assert [(r["job"], r["trial"], r["commit"]) for r in trainer.ledger(tmp_path)] == [("job", "one", "abc"), ("job", "two", "abc")]
    clock.now += DAY_MS
    assert t.tick() and len(trainer.ledger(tmp_path)) == 2  # the same trials count once


@pytest.mark.parametrize("why", [{"memory": lambda: (2.9, 8.0)}, {"memory": lambda: (8.0, 3.6)}, {"commit": lambda: None},
                                 {"events": [at(5, 45)]}, {"now": at(24)}])
def test_what_a_job_waits_for(tmp_path, monkeypatch, why):
    started, (_, t) = Child.started, make(tmp_path, monkeypatch, why.pop("now", at(5)), **why)
    assert not t.tick()
    assert Child.started == started and trainer.ledger(tmp_path) == [] and not os.path.exists(t.path)


def test_a_long_job_is_cut_by_the_night_and_goes_on(tmp_path, monkeypatch):
    clock, t = make(tmp_path, monkeypatch, at(12), "forever", minutes=100 * 60, every=None)
    assert t.tick()
    assert at(23, 50) <= clock.now < at(23, 51)
    assert "done" not in t.state["job"] and not t.tick()
    clock.now = at(25, 20)
    assert trainer.due(t.jobs[0], t.state["job"], clock.now)


def test_a_job_ends_when_memory_gets_scarce(tmp_path, monkeypatch):
    left = iter([(8.0, 8.0), (8.0, 8.0), (8.0, 1.4)])
    clock, t = make(tmp_path, monkeypatch, at(5), "forever", memory=lambda: next(left))
    assert t.tick()
    assert clock.now == at(5) + 10_000 and "stopped" in t.state["job"] and "tries" not in t.state["job"]


def test_a_job_with_parts_left_goes_on_at_once(tmp_path, monkeypatch):
    clock, t = make(tmp_path, monkeypatch, at(5), trainer.MORE)
    assert t.tick() and t.tick()
    assert "done" not in t.state["job"] and "tries" not in t.state["job"]
    monkeypatch.setattr(trainer.subprocess, "Popen", lambda cmd, **kw: Child("pass"))
    assert t.tick() and not t.tick()
    assert t.state["job"]["minutes"] == pytest.approx((clock.now - at(5)) / MINUTE_MS, abs=0.1) and t.state["job"]["spent"] == 0


def test_a_failing_job_is_tried_three_times_a_day(tmp_path, monkeypatch):
    clock, t = make(tmp_path, monkeypatch, at(5), "fail")
    ran = 0
    while clock.now < at(23):
        ran += t.tick()
        clock.now += 10 * MINUTE_MS
    assert ran == 3 and t.state["job"]["tries"] == 3
    clock.now = at(29)
    assert t.tick() and t.state["job"]["tries"] == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows")
def test_the_child_is_a_real_idle_process(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "releases", lambda root: [])
    monkeypatch.setitem(trainer.TRIALS, "t", lambda: [])
    (tmp_path / "prio_probe.py").write_text("import ctypes, sys\nk = ctypes.WinDLL('kernel32')\n"
                                            "k.GetCurrentProcess.restype = ctypes.c_void_p\n"
                                            "print(k.GetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess())), sys.argv[1])")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    clock = Clock(at(5))
    job = Job("job", 1, ("prio_probe", "{root}"), 1, "t")
    t = Trainer(str(tmp_path), (job,), clock, lambda s: time.sleep(0.05), lambda: (8.0, 8.0), lambda: "c")
    assert t.tick()
    assert (tmp_path / "train" / "job.log").read_text().split() == ["64", str(tmp_path)]  # IDLE_PRIORITY_CLASS


@pytest.mark.skipif(os.name != "nt", reason="Windows")
def test_a_job_does_not_outlive_the_trainer():
    code = ("import os, subprocess, sys\nfrom pradolab.xs import trainer\ntrainer.leash()\n"
            "print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']).pid, flush=True)\nos._exit(1)")
    pid = int(subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, timeout=60).stdout)
    k = ctypes.WinDLL("kernel32")
    k.OpenProcess.restype = ctypes.c_void_p
    handle = k.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE; none if it is gone already
    assert not handle or k.WaitForSingleObject(ctypes.c_void_p(handle), 10_000) == 0


def test_paced_changes_only_the_time_between_refits():
    from pradolab.xs.learned import core
    fitted = []

    def fit(X, y, day):
        fitted.append(int(day[-1]) + 1)
        return lambda q: np.full(len(q), float(len(fitted)))
    rng = np.random.default_rng(0)
    X, y, mask = rng.normal(size=(500, 3, 2)), rng.normal(size=(500, 3)), np.ones((500, 3), bool)
    slow = core.walk_forward(X, y, mask, 0, fit)
    assert fitted == [365, 456]
    fitted.clear()
    fast = trainer.paced(core.walk_forward)(X, y, mask, 0, fit, every=182)
    assert fitted == [365, 393, 421, 449, 477] and (np.isfinite(fast) == np.isfinite(slow)).all()


def panel(days: int, symbols=("AAUSDT", "BBUSDT")):
    day = DAY + np.arange(days) * DAY_MS
    price = np.cumprod(np.r_[[[1.0, 1.0]], np.tile([[1.02, 0.99], [1.0, 1.01]], (days, 1))[:days - 1]], axis=0)
    ok = np.ones(price.shape, bool)
    return DailyPanel(day, list(symbols), ["L1", "L1"], price, price, ok, np.zeros(price.shape), ok, np.zeros(days, bool), {})


def write(path, day, rows, symbols):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = np.array(rows, dtype=float)
    np.savez(path, day=day, accounts=np.array(["s1", "s2"]), symbols=np.array(symbols), rows=rows,
             standing=np.nan_to_num(rows, nan=0.5))


def test_score_reads_books_by_name_and_only_common_days(tmp_path):
    root, p = str(tmp_path), panel(6)

    def both(i, champion, challenger):
        write(deskrun.path_of(root, int(p.day[i])), p.day[i], champion, ["AAUSDT", "BBUSDT"])
        write(trainer.path_of(root, int(p.day[i])), p.day[i], challenger, ["BBUSDT", "AAUSDT"])
    write(deskrun.path_of(root, int(p.day[0])), p.day[0], [[9, 9], [9, 9]], p.symbols)  # a day before the challengers
    both(1, [[1, 0], [0, 1]], [[1, 0], [1, 0]])  # s1: AA against BB; s2: BB in both
    both(2, [[1, 0], [np.nan, np.nan]], [[1, 0], [np.nan, np.nan]])
    trainer.score(root, p, {"s1": "f", "s2": "f"})
    z = np.load(tmp_path / "train" / "score.npz")
    assert z["day"].tolist() == p.day[1:4].tolist()  # the return of day 4 ends at the fill of day 5, which is not known yet
    r = p.fill[2:5] / p.fill[1:4] - 1
    assert z["champion"][0] == pytest.approx([r[0, 0] - 7e-4, r[0, 1] - 7e-4])
    assert z["challenger"][0] == pytest.approx([r[0, 1] - 7e-4, r[0, 1] - 7e-4])
    assert z["champion2"][0, 0] == pytest.approx(r[0, 0] - 14e-4)
    assert z["champion"][:, 1] == pytest.approx(z["challenger"][:, 1])


def test_the_first_day_has_no_outcome(tmp_path):
    root, p = str(tmp_path), panel(3)
    for path in (deskrun.path_of, trainer.path_of):
        write(path(root, int(p.day[2])), p.day[2], [[1, 0], [0, 1]], p.symbols)
    trainer.score(root, p, {"s1": "f", "s2": "f"})
    assert not os.path.exists(tmp_path / "train" / "score.npz")


def outcomes(days, better, seed=0, double=None):
    rng = np.random.default_rng(seed)
    champion = rng.normal(0, 0.01, (days, 4))
    challenger = champion + rng.normal(0, 0.002, (days, 4)) + better
    return {"day": np.arange(days), "family": np.array(["a", "a", "b", "b"]), "champion": champion, "challenger": challenger,
            "champion2": champion, "challenger2": challenger if double is None else challenger + double}


def test_the_rule():
    said = lambda *a, **k: [r["proposed"] for r in trainer.verdict(outcomes(*a, **k))]  # noqa: E731
    good = np.array([0.002, 0.002, 0, 0])
    assert said(180, good) == [True, False]
    assert said(179, good) == [False, False]  # not before the first look
    assert said(180, good, double=np.array([-0.01, -0.01, 0, 0])) == [False, False]  # costs eat it
    z = outcomes(359, good)
    z["challenger"][180:] -= 1  # what comes after a look does not change what it said
    assert trainer.verdict(z)[0]["proposed"]
    late = outcomes(180, good)
    late["challenger"][:90] = late["champion"][:90] - 1e-4
    assert not trainer.verdict(late)[0]["proposed"]  # good in one half only


def test_luck_is_rarely_proposed():
    assert sum(r["proposed"] for seed in range(200) for r in trainer.verdict(outcomes(180, 0, seed))) <= 6


def test_the_challengers_are_the_learned_signals_of_the_simulation():
    sigs = trainer.challengers()
    assert {s.group for s in sigs} == {"learned." + m for m in ("rank", "context", "meta", "regime", "risk", "stack", "combos")}
    assert len({s.name for s in sigs}) == len(sigs) and all(s.every == "day" for s in sigs)
    assert len(trainer.TRIALS["challengers"]()) == len(sigs) and len(trainer.TRIALS["refit"]()) == 32


def test_challenge_waits_for_the_champions(tmp_path):
    with pytest.raises(SystemExit, match="champions"):
        trainer.challenge(str(tmp_path), at(5), world=lambda *a: pytest.fail("no panel yet"))


def learned(p, ctx, h):
    """The last returns through a small model, traded one day long."""
    from pradolab.xs.learned import core
    r = np.nan_to_num(ctx["r"])
    s = core.walk_forward(np.stack([r, np.vstack([r[:1], r[:-1]])], axis=2), core.outcome(p, h), p.universe, h, core.ridge())
    return np.nan_to_num(s) * 10


def test_champion_and_challenger_from_decision_to_score(tmp_path):
    from test_classics import DAY, context, cut, market
    root, (p, x) = str(tmp_path), market()
    world = lambda root, now: (lambda q, y: (q, context(q, y)))(*cut(p, x, now // DAY + 1))  # noqa: E731
    sigs = [signals.Signal("m", "learned.m", "m", {"h": 1}, learned), signals.Signal("n", "learned.n", "n", {"h": 7}, learned)]
    for t in (650, 651, 652):
        now = t * DAY + 5 * MINUTE_MS
        deskrun.decide(root, now, world, sigs)
        assert trainer.challenge(root, now, world, sigs) == trainer.MORE  # one family a call
        assert not os.path.exists(trainer.path_of(root, t * DAY_MS))
        assert trainer.challenge(root, now, world, sigs) == 0
        assert len(os.listdir(tmp_path / "train" / "decisions")) == t - 649  # the parts are gone
        assert os.path.exists(tmp_path / "train" / "score.npz") == (t == 652)
    live, new = len(os.listdir(tmp_path / "desk" / "models")), len(os.listdir(tmp_path / "train" / "models"))
    assert live == 2 * 2 and new == 2 * 3  # refits at the rows 547 and 638; at 589, 617 and 645
    with np.load(trainer.path_of(root, int(p.day[652]))) as z:
        assert z["accounts"].tolist() == ["m", "n"] and int(z["pace"]) == trainer.PACE
    z = dict(np.load(tmp_path / "train" / "score.npz"))
    assert z["day"].tolist() == [int(p.day[650])] and z["names"].tolist() == ["m", "n"]
    assert (z["champion"] != z["challenger"]).all() and (z["champion2"] < z["champion"]).all()
    assert [r["family"] for r in trainer.verdict(z)] == ["learned.m", "learned.n"]


def test_next_refits(tmp_path):
    os.makedirs(tmp_path / "desk" / "fast")
    (tmp_path / "desk" / "fast" / "trained.json").write_text(json.dumps({"due": 1_805_936_400_000}))
    now = int(np.datetime64("2026-12-27T02:00", "ms").astype(np.int64))
    assert [deskrun._date(day) for _, day in trainer.refits(str(tmp_path), now)] == [
        "2027-03-25", "2027-06-24", "2027-01-21", "2027-03-25", "2027-01-01"]


@pytest.mark.skipif(os.name != "nt", reason="Windows")
def test_memory_is_read():
    ram, commit = trainer.free()
    assert 0 < ram < 4096 and 0 < commit < 4096
