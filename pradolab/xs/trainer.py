"""The schedule of the training that never stops: which models are fitted again when, beside the live ones (TG-84).

    python -m pradolab.xs.trainer run    --root E:\\tgdata [--log-file E:\\tgdata\\logs\\train.log]
    python -m pradolab.xs.trainer once   --root E:\\tgdata      everything that is due and may run now, then exit
    python -m pradolab.xs.trainer status --root E:\\tgdata      jobs, next refits, challenger against champion

Needs the environment of requirements-ml.txt. Started by scripts/install_train.ps1.

- `JOBS` is the whole list. A job runs only from committed code: the commit that adds it, made before its first result, is its
  registration, and every trial it adds is a line of ROOT/train/ledger.jsonl before it starts, for the luck test. Nothing here
  invents trials by itself: searching every night until something looks good would only find luck.
- One job at a time, a child process at idle priority, when 3 GB of RAM and 3.7 GB of commit are free. Not from 02:50 to 04:20 Istanbul
  time (the live decisions need the memory) and not half an hour around a US release. A job starts when it fits before the next such
  window; one that still runs then is ended and goes on from its saved files later. It is also ended when memory gets scarce.
- Files: ROOT/train/state.json, ledger.jsonl, JOB.log, models/ (named by the hash of all that went into them), decisions/DATE.npz.
  Nothing under ROOT/desk is written.

Champion and challenger
- The champions are the daily models of the live simulation. They are refitted every 91 days (`learned`) or 182 (`learned/combos`).
- The challengers are the same signals, data, seeds and settings, refitted every `PACE` days. The study `refit`
  (ROOT/train/plan-refit.md, frozen before its first run) found no pace better: over eight cases the yearly Sharpe changes by
  -0.06 +- 0.13 with 91 days instead of 182, by +0.05 +- 0.17 with 28 and by +0.07 +- 0.17 with 7. 28 is the plan's choice then.
  They decide every day after the champion, on the same panel, before the outcome is known. Both books are then scored by
  `lab.evaluate`, from the first day on which both decided.
- No model replaces a live one by itself. RULE, frozen on 2026-12-27 before the first decision, per family (module of the signals):
  each day the mean over its signals of challenger less champion after costs, each in units of the champion's daily volatility.
  It is judged on day 180, 360, ... only, on all days up to then. A family is proposed to the user if the t-value of the weekly sums
  is above 3 (one-sided 5% over the seven families and the first two looks), both halves are above zero, and the mean is above zero at
  double costs too. Then a person decides.

Not here: the hourly, release and other-market models. The runners that trade them refit them on their own (every 91 days, every 12
releases, each half-year or year) and a second set would need a second live runner.
"""
import argparse
import ctypes
import json
import logging
import math
import os
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler

if __name__ == "__main__":  # numpy reserves 28 MB for each thread; the children that compute get their own setting
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from ..control import background
from ..macro import live, store
from ..paper.server import now_ms
from ..record.futures import MINUTE_MS
from ..record.store import atomic_write
from . import deskrun
from .panel import DAY_MS

log = logging.getLogger("pradolab.trainer")

PACE = 28
NIGHT = ((23 * 60 + 50) * MINUTE_MS, (25 * 60 + 20) * MINUTE_MS)  # UTC; 02:50 to 04:20 in Istanbul, which has no summer time
AROUND = 30 * MINUTE_MS  # a US release
# GB free to start; a job is ended when less than SCARCE of commit is left. A family of challengers takes up to 2.2. With 1.0 left
# Windows stalled for a minute and the hourly signals missed a decision (2026-12-27).
RAM, COMMIT, SCARCE = 3.0, 3.7, 1.5
MORE = 75  # the exit code of a job that has parts left: it is started again as soon as there is room
LONG = 9 * 60  # minutes: a longer job starts anyway and is cut into nights
RETRY_MS, TRIES = 30 * MINUTE_MS, 3  # after a failure, so often a day
DAYS, T, DOUBLE = 180, 3.0, {"fee_bps": 10.0, "slippage_bps": 4.0}  # the RULE


@dataclass(frozen=True)
class Job:
    name: str
    every: int | None  # days; None: once
    args: tuple  # of `python -m`, {root} filled in
    minutes: int  # what it usually takes
    trials: str  # what it adds to the ledger, a key of TRIALS


JOBS = (
    Job("challengers", 1, ("pradolab.xs.trainer", "challenge", "--root", "{root}"), 30, "challengers"),
    Job("refit", None, ("pradolab.xs", "combos", "--root", "{root}", "--only", "refit", "--device", "cuda", "--workers", "2",
                        "--out", "{root}/train/refit"), 60, "refit"),
)


def challengers() -> list:
    from . import signals
    return [s for s in signals.catalogue() if s.group.startswith("learned")]


def _refit() -> list[str]:
    from .learned.combos import refit
    return [json.dumps([family, params]) for job in refit.GRID for family, params, _ in job]


TRIALS = {"challengers": lambda: [f"{s.name}, refitted every {PACE} days" for s in challengers()], "refit": _refit}


# --- when --------------------------------------------------------------------------------------------------------------------

def windows(now: int, releases) -> list[tuple[int, int]]:
    """The times without training from yesterday on, sorted."""
    day = now - now % DAY_MS
    return sorted([(d + NIGHT[0], d + NIGHT[1]) for d in range(day - DAY_MS, day + 3 * DAY_MS, DAY_MS)] +
                  [(t - AROUND, t + AROUND) for t in releases if t + AROUND > now])


def room(now: int, shut) -> int:
    """Milliseconds until the next window, 0 inside one."""
    return 0 if any(a <= now < b for a, b in shut) else min((a - now for a, _ in shut if a > now), default=DAY_MS)


def releases(root) -> list[int]:
    return [r["ts"] for r in store.load(root) if r["kind"] in live.KINDS]


def due(job: Job, was: dict, now: int) -> bool:
    if was.get("tried", 0) // DAY_MS == now // DAY_MS and (was["tries"] >= TRIES or now < was["tried"] + RETRY_MS):
        return False
    done = was.get("done")
    return done is None or (job.every is not None and now // DAY_MS - done // DAY_MS >= job.every)


def free() -> tuple[float, float]:
    """GB of RAM and of commit that are free."""
    m = ctypes.create_string_buffer(struct.pack("<II7Q", 64, 0, *[0] * 7), 64)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(m)
    v = struct.unpack("<II7Q", m.raw)
    return v[3] / 2 ** 30, v[5] / 2 ** 30


def commit() -> str | None:
    """The commit this package stands at, None if a file of it is new or changed since."""
    home, quiet = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), getattr(subprocess, "CREATE_NO_WINDOW", 0)
    git = lambda *a: subprocess.run(["git", "-C", home, *a], capture_output=True, text=True, check=True,  # noqa: E731
                                    stdin=subprocess.DEVNULL, creationflags=quiet).stdout.strip()
    return None if git("status", "--porcelain", "--untracked-files=all", "--", home) else git("rev-parse", "HEAD")


# --- the runner -----------------------------------------------------------------------------------------------------------------

def leash():
    """This process and all it starts end together, however it ends (a job object that dies with its last handle)."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = k.GetCurrentProcess.restype = ctypes.c_void_p
    job, limits = ctypes.c_void_p(k.CreateJobObjectW(None, None)), ctypes.create_string_buffer(144)
    struct.pack_into("<I", limits, 16, 0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    me = ctypes.c_void_p(k.GetCurrentProcess())
    if not (k.SetInformationJobObject(job, 9, limits, 144) and k.AssignProcessToJobObject(job, me)):
        log.warning("no job object (error %d): a job may outlive this program", ctypes.get_last_error())


class Trainer:
    def __init__(self, root, jobs=JOBS, clock=now_ms, sleep=time.sleep, memory=free, commit=commit):
        self.root, self.jobs, self.clock, self.sleep, self.memory, self.commit = str(root), jobs, clock, sleep, memory, commit
        self.dir, self.said = os.path.join(self.root, "train"), {}
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "state.json")
        self.state = load(self.root)

    def say(self, name: str, why: str):
        if self.said.get(name) != why:  # once, not every minute
            self.said[name] = why
            log.info("%s: %s", name, why)

    def keep(self, job: Job, **new):
        self.state[job.name] = self.state.get(job.name, {}) | new
        atomic_write(self.path, lambda f: f.write(json.dumps(self.state, indent=1).encode()))

    def register(self, job: Job, at: str):
        """Its trials are counted from now on, whatever comes of them."""
        path, new = os.path.join(self.dir, "ledger.jsonl"), TRIALS[job.trials]()
        known = {r["trial"] for r in ledger(self.root)}
        with open(path, "a", encoding="utf-8") as f:
            f.writelines(json.dumps({"at": self.clock(), "job": job.name, "commit": at, "trial": t}) + "\n"
                         for t in new if t not in known)

    def tick(self) -> bool:
        """Run the first job that is due and may run; whether there was one."""
        now, shut = self.clock(), None
        for job in self.jobs:
            if not due(job, self.state.get(job.name, {}), now):
                continue
            if shut is None:
                shut = windows(now, us := releases(self.root))
                if max(us, default=0) < now:
                    self.say("the macro calendar", "no US release after today in it, only the nights are kept free")
            left, (ram, more) = room(now, shut), self.memory()
            if left < min(job.minutes, LONG) * MINUTE_MS:
                self.say(job.name, "waits, the next time without training is too near")
            elif ram < RAM or more < COMMIT:
                self.say(job.name, "waits, too little free memory")
            elif not (at := self.commit()):
                self.say(job.name, "waits, the code is not committed")
            else:
                self.said.pop(job.name, None)
                self.register(job, at)
                self.run(job, now + left)
                return True
        return False

    def run(self, job: Job, until: int):
        now, was = self.clock(), self.state.get(job.name, {})
        tries = was.get("tries", 0) if was.get("tried", 0) // DAY_MS == now // DAY_MS else 0
        env = os.environ | {"PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        log.info("%s starts", job.name)
        with open(os.path.join(self.dir, f"{job.name}.log"), "ab") as f:
            child = subprocess.Popen([sys.executable, "-m", *(a.format(root=self.root) for a in job.args)], stdout=f, stderr=f,
                                     stdin=subprocess.DEVNULL, env=env,  # 0x40: idle priority
                                     creationflags=0x40 | getattr(subprocess, "CREATE_NO_WINDOW", 0))
            why = None
            while child.poll() is None and not why:
                self.sleep(5)
                why = ("a time without training begins" if self.clock() >= until else
                       "memory is scarce" if self.memory()[1] < SCARCE else None)
            if why and child.poll() is None:
                child.kill()
                child.wait()
                log.info("%s stopped: %s; it goes on later", job.name, why)
                return self.keep(job, stopped=self.clock())
        end = self.clock()
        spent = was.get("spent", 0) + (end - now) / MINUTE_MS
        if child.returncode == MORE:
            return self.keep(job, spent=spent)
        if child.returncode:
            log.error("%s failed with %d, see %s.log", job.name, child.returncode, job.name)
            return self.keep(job, tried=end, tries=tries + 1)
        log.info("%s done in %.0f min", job.name, spent)
        self.keep(job, done=end, minutes=round(spent, 1), tries=0, spent=0)


def load(root) -> dict:
    try:
        with open(os.path.join(root, "train", "state.json"), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def ledger(root) -> list[dict]:
    try:
        with open(os.path.join(root, "train", "ledger.jsonl"), encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.endswith("\n")]
    except FileNotFoundError:
        return []


# --- the challengers --------------------------------------------------------------------------------------------------------------

def path_of(root, day: int) -> str:
    return os.path.join(root, "train", "decisions", os.path.basename(deskrun.path_of(root, day)))


def paced(walk, pace: int = PACE):
    """core.walk_forward with another time between two refits; the first model is fitted on the same row."""
    return lambda *a, **k: walk(*a, **{**k, "every": pace})


def challenge(root, now: int, world=None, sigs=None) -> int:
    """The challengers' decision of today, on the world the champions saw, then the score of both so far. One family a call, so that
    a process never holds the memory of two; returns MORE while families are left."""
    from .deskfast import Joined, swapped
    from .learned import core, hourly
    if world is None:
        from .today import world
    day, sigs = now - now % DAY_MS, sigs or challengers()
    if not os.path.exists(deskrun.path_of(root, day)):
        raise SystemExit("the champions have not decided today")
    p, ctx = world(root, now)
    if int(p.day[-1]) != day or p.hole[-1]:
        raise SystemExit("the panel does not end today")
    folder, path = os.path.join(root, "train", "models"), path_of(root, day)
    os.makedirs(folder, exist_ok=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        parts = {group: f"{path[:-4]}.{group}.part" for group in sorted({s.group for s in sigs})}
        left = [group for group, part in parts.items() if not _saved(part, p.symbols)]
        if left:
            # what deskrun fetched this morning, read only
            fetched = Joined(root, os.path.join(root, "desk", "daily"))
            with swapped((core, "walk_forward", paced(core.walk_forward)), (hourly, "pq", fetched)):
                rows, failed, took = deskrun.compute(p, {"cost": deskrun.COST, "start": 0, **ctx},
                                                     [s for s in sigs if s.group == left[0]], folder)
            if not rows:
                raise RuntimeError(f"all {len(failed)} signals of {left[0]} failed")
            atomic_write(parts[left[0]], lambda f: np.savez_compressed(
                f, accounts=np.array(list(rows)), symbols=np.array(p.symbols), rows=np.stack([r for r, _ in rows.values()]),
                standing=np.stack([s for _, s in rows.values()]), failed=json.dumps(failed), seconds=json.dumps(took)))
            if left[1:]:
                return MORE
        z = [dict(np.load(part)) for part in parts.values()]
        arrays = {k: np.concatenate([x[k] for x in z]) for k in ("accounts", "rows", "standing")}
        texts = {k: json.dumps({a: b for x in z for a, b in json.loads(str(x[k])).items()}) for k in ("failed", "seconds")}
        atomic_write(path, lambda f: np.savez_compressed(f, day=day, pace=PACE, symbols=z[0]["symbols"], **arrays, **texts))
        for e in os.scandir(folder):
            if e.stat().st_mtime < time.time() - deskrun.UNUSED_S:
                os.remove(e.path)
    for e in os.scandir(os.path.dirname(path)):
        if e.name.endswith(".part"):  # today's are joined, older ones will not be finished
            os.remove(e.path)
    score(root, p, {s.name: s.group for s in sigs})
    return 0


def _saved(part: str, symbols) -> bool:
    """Whether a family's part is there and made on the same coins: one that could not be fetched is left out of the panel."""
    if not os.path.exists(part):
        return False
    with np.load(part) as z:
        return z["symbols"].tolist() == list(symbols)


def score(root, p, family: dict[str, str]):
    """ROOT/train/score.npz: the daily net returns [days x signals] of champion and challenger, also at double costs, from the first
    day both decided. On a day one of them missed neither trades, as if the PC had been off."""
    from . import lab
    both = [t for t, day in enumerate(p.day.tolist())
            if os.path.exists(path_of(root, day)) and os.path.exists(deskrun.path_of(root, day))]
    if not both or len(p.day) - 2 <= both[0]:
        return log.info("no outcome is known yet")
    names, column, R, net = list(family), {s: j for j, s in enumerate(p.symbols)}, lab.hold_returns(p), {}
    for who, where in (("champion", deskrun.path_of), ("challenger", path_of)):
        books = {}  # {t: [signals x N]}
        for t in both:
            with np.load(where(root, int(p.day[t]))) as z:
                at, to = {a: i for i, a in enumerate(z["accounts"].tolist())}, [column.get(s) for s in z["symbols"].tolist()]
                rows, own = z["rows"], [j is not None for j in to]
                if t - 1 not in books:  # nobody followed the signal yesterday (deskrun.batch)
                    rows = np.where(np.isnan(rows).all(axis=1, keepdims=True), z["standing"], rows)
            books[t] = np.full((len(names), len(column)), np.nan)
            for i, name in enumerate(names):
                if name in at:
                    books[t][i, [j for j in to if j is not None]] = rows[at[name], own]
        for label, cost in ((who, deskrun.COST), (f"{who}2", DOUBLE)):
            net[label] = np.empty((len(p.day) - 2 - both[0], len(names)))
            for i in range(len(names)):
                w = np.full(p.close.shape, np.nan)
                for t, book in books.items():
                    w[t] = book[i]
                net[label][:, i] = lab.evaluate(p, w, start=both[0], R=R, **cost)["net"][:-1]  # the last row ends at an unknown fill
    atomic_write(os.path.join(root, "train", "score.npz"), lambda f: np.savez_compressed(
        f, day=p.day[both[0]:len(p.day) - 2], names=np.array(names), family=np.array(list(family.values())), **net))


def gain(z, own, two: str = "") -> np.ndarray:
    """[days] challenger less champion in units of the champion's volatility, the mean over the signals `own`."""
    sd = z["champion"][:, own].std(axis=0)
    return ((z[f"challenger{two}"][:, own] - z[f"champion{two}"][:, own]) / np.where(sd > 0, sd, np.inf)).mean(axis=1)


def verdict(z) -> list[dict]:
    """Per family: how much better the challengers are so far, and whether the RULE proposed them at its last look."""
    out = []
    for f in dict.fromkeys(z["family"].tolist()):
        own, n = z["family"] == f, len(z["day"]) // DAYS * DAYS
        so_far, proposed = gain(z, own), False
        if n:
            seen = {k: z[k][:n] for k in ("champion", "challenger", "champion2", "challenger2")}
            d = gain(seen, own)
            proposed = tvalue(d) > T and min(x.mean() for x in np.array_split(d, 2)) > 0 and gain(seen, own, "2").mean() > 0
        out.append({"family": f, "signals": int(own.sum()), "days": len(so_far), "gain": float(so_far.mean()) * math.sqrt(365),
                    "t": tvalue(so_far), "proposed": bool(proposed)})
    return out


def tvalue(d) -> float:
    """Of the weekly sums: the books of neighbouring days are alike."""
    weeks = d[len(d) % 7:].reshape(-1, 7).sum(axis=1)
    return float(weeks.mean() / weeks.std(ddof=1) * math.sqrt(len(weeks))) if len(weeks) > 1 and weeks.std() > 0 else 0.0


# --- commands --------------------------------------------------------------------------------------------------------------------

def refits(root, now: int) -> list[tuple[str, int]]:
    """(who, the next refit) of everything that is trained for the live simulation."""
    from .deskfast import T0
    from .learned import core
    from .learned.combos import daily
    after = lambda every: T0 + (core.FIRST + (((now - T0) // DAY_MS - core.FIRST) // every + 1) * every) * DAY_MS  # noqa: E731
    out = [(f"daily models, every {core.EVERY} days", after(core.EVERY)),
           (f"daily combinations, every {daily.EVERY} days", after(daily.EVERY)),
           (f"challengers of both, every {PACE} days", after(PACE))]
    try:
        with open(os.path.join(root, "desk", "fast", "trained.json"), encoding="utf-8") as f:
            out.append(("hourly models and session opens", json.load(f)["due"]))
    except FileNotFoundError:
        pass
    month = int(np.datetime64(now, "ms").astype("datetime64[M]").astype(int))
    half = int(np.datetime64((month // 6 + 1) * 6, "M").astype("datetime64[ms]").astype(np.int64))
    return out + [("models of the other markets, each January (shu_ml each half-year)", half)]


def status(root):
    now, was, (ram, more) = now_ms(), load(root), free()
    held = deskrun.lock(root, "train/trainer.lock")
    if held:
        held.close()
    left = room(now, windows(now, releases(root)))
    print(f"trainer: {'NOT running' if held else 'running'}; {ram:.1f} GB of RAM and {more:.1f} GB of commit free "
          f"(a job starts at {RAM:.1f} and {COMMIT:.1f}); "
          + (f"{left / 3_600_000:.1f} hours until the next time without training" if left else "no training at this hour"))
    for job in JOBS:
        s = was.get(job.name, {})
        last = f"done {deskrun._date(s['done'])} in {s['minutes']:.0f} min" if s.get("done") else "never done"
        print(f"  {job.name:<14}{'once' if job.every is None else f'every {job.every} days':<14}{last}"
              + (f", failed {s['tries']} times" if s.get("tries") else "") + (", due" if due(job, s, now) else ""))
    print(f"trials in the ledger: {len(ledger(root))}\nnext refits:")
    for who, day in refits(root, now):
        print(f"  {deskrun._date(day)}  {who}")
    path = os.path.join(root, "train", "score.npz")
    if not os.path.exists(path):
        return print("challenger against champion: no day with a known outcome yet")
    with np.load(path) as z:
        rows = verdict(dict(z))
    print(f"challenger against champion on {rows[0]['days']} days (the rule looks at every {DAYS} and asks for t > {T}):")
    for r in rows:
        print(f"  {r['family']:<18}{r['signals']:>4} signals, change of the Sharpe {r['gain']:+.2f}, t {r['t']:+.1f}"
              + ("   PROPOSED: ask the user" if r["proposed"] else ""))


def main():
    ap = argparse.ArgumentParser(prog="pradolab.xs.trainer")
    ap.add_argument("cmd", choices=("run", "once", "status", "challenge"), help="challenge: the job of that name, for `run`")
    ap.add_argument("--root", required=True)
    ap.add_argument("--log-file")
    args = ap.parse_args()
    if args.cmd == "status":
        return status(args.root)
    handlers = [logging.StreamHandler()] if sys.stderr is not None else []  # None under pythonw.exe
    if args.log_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_file)), exist_ok=True)
        handlers.append(RotatingFileHandler(args.log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    background()
    if args.cmd == "challenge":
        return challenge(args.root, now_ms())
    held = deskrun.lock(args.root, "train/trainer.lock")
    if held is None:
        log.error("another trainer is already running on %s, exiting", args.root)
        return 1
    with held:
        leash()
        t = Trainer(args.root)
        while True:
            try:
                more = t.tick()
            except Exception:
                log.exception("this step failed, next try in a minute")
                more = False
            if args.cmd == "once" and not more:
                return 0
            time.sleep(1 if more else 60)


if __name__ == "__main__":
    sys.exit(main())
