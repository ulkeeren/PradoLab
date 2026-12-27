"""The daily signals of `signals.py` on paper accounts of desk, the live simulated exchange (engine/desk/PROTOCOL.md, TG-80).

    python -m pradolab.xs.deskrun run    --root E:\\tgdata [--desk http://127.0.0.1:8071] [--log-file E:\\tgdata\\logs\\deskrun.log]
    python -m pradolab.xs.deskrun once   --root E:\\tgdata      decide and send what is due now, then exit
    python -m pradolab.xs.deskrun status --root E:\\tgdata

Needs the environment of the learned strategies (requirements-ml.txt). There is no path to a real order: desk has no key.

- Decision: as in `lab.evaluate`, on the close of 00:00 UTC. A few minutes later a process of its own builds the panel
  (`today.world`), computes the last row of every signal and writes ROOT/desk/decisions/DATE.npz; its log is DATE.log beside
  it. It runs at idle priority with two threads: the trade recorder shares the PC. One signal that fails is logged and leaves
  its accounts alone, the others go on.
- Trade: at 01:00 UTC the weights go to desk, which trades on arrival. If the PC was off at 01:00, later the same day; a day
  missed completely is skipped. The id of a decision is its date, so sending it twice does nothing.
- An account that did not follow its signal yesterday (it is new, the PC was off, the signal failed) enters the book as it
  stands, also on a day on which the rule only holds. Else a rule that trades once a month would sit in cash for weeks while its
  twin that waits for a regime is already in.
- The models are the backtest's: `core.walk_forward` with the same rows, refit days and seeds. `core.LIVE` leaves out models whose
  forecasts nobody reads any more, `core.KEEP` keeps the fitted ones in ROOT/desk/models until the next refit day.
"""
import argparse
import itertools
import json
import logging
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from urllib.parse import quote

if __name__ == "__main__":  # numpy reserves 28 MB for each thread; the children that compute get their own setting
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from ..control import background
from ..paper.server import now_ms
from ..record import metrics
from ..record.futures import MINUTE_MS, request_json
from ..record.store import atomic_write
from . import signals
from .panel import DAY_MS

log = logging.getLogger("pradolab.deskrun")

DESK = "http://127.0.0.1:8071"
START_MS = 5 * MINUTE_MS  # today.world wants the funding of midnight published
LAG_MS = 60 * MINUTE_MS  # signal at midnight, trade at 01:00, as in the panel (lag_min) and books.py
RETRY_MS = 10 * MINUTE_MS  # after a decision that failed as a whole
LIMIT_S = 2 * 3600  # a decision that takes longer hangs
ROWS = 60  # days whose forecasts are computed: books hold the last 28 daily ones at most and rebalance every 30 days at most
COST = {"fee_bps": 5.0, "slippage_bps": 2.0}
LEVERAGE = 5  # the Turtles and mix_best reach 5x gross; desk's default of 3 would refuse their orders
BATCH = 50  # accounts in one request
UNUSED_S = 30 * 86_400  # models nobody read for so long are deleted


def _date(ms) -> str:
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).strftime("%Y-%m-%d")


def path_of(root, day: int) -> str:
    return os.path.join(root, "desk", "decisions", f"{_date(day)}.npz")


# --- the decision, in a process of its own ---------------------------------------------------------------------------------

def compute(p, ctx, sigs, models: str | None = None) -> tuple[dict, dict, dict]:
    """({account: (row, standing)} of `signals.today`, {signal: error}, {signal: seconds})."""
    from .learned import core
    state, rows, failed, took = signals.state(p, ctx), {}, {}, {}
    core.KEEP = models
    part = lambda s: (s.group, s.whole)  # noqa: E731
    try:
        for (group, whole), batch in itertools.groupby(sorted(sigs, key=part), part):
            own, start = dict(ctx), time.perf_counter()  # what a part keeps in ctx goes with it; forecasts of some days must not
            core.LIVE = None if whole else ROWS  # meet a signal that needs those of all days
            for s in batch:
                t0 = time.perf_counter()
                try:
                    w = s.fn(p, own, **s.params)
                    if w.shape != p.close.shape or np.isinf(w).any():
                        raise ValueError(f"weights of shape {w.shape} or infinite")
                    for account, target in s.accounts().items():
                        rows[account] = signals.today(p, own, w if target is None else signals.gate(p, state, w, target))
                except Exception as e:
                    log.exception("%s failed, its accounts stay as they are", s.name)
                    failed[s.name] = repr(e)
                    for account in s.accounts():
                        rows.pop(account, None)
                took[s.name] = time.perf_counter() - t0
            log.info("%s%s: %.0f s", group, " (all days)" if whole else "", time.perf_counter() - start)
    finally:
        core.LIVE = core.KEEP = None
    return rows, failed, took


def refresh(root, day: int):
    """Interest rates and page views up to yesterday; a source that is down leaves its old file. Not DefiLlama's stablecoins and
    locked value: whether its terms allow this is not clear, so the signals that read them stop 14 days after the last value."""
    from . import outside
    for name in ("macro", "views"):
        try:
            outside.update(root, _date(day - DAY_MS), (name,))
        except Exception as e:
            log.warning("no new %s: %r", name, e)


def positions(root, p, get=request_json):
    """Bring the open interest and the ratios the daily models read (combos/daily.positioning) up to the last midnight of `p` under
    ROOT/desk/daily; returns a pyarrow.parquet that reads the store and goes on there."""
    from .deskfast import Joined, Tail
    day, folder = int(p.day[-1]), os.path.join(root, "desk", "daily")
    tail = Tail(root, folder, day - 45 * DAY_MS, get)
    for j in np.flatnonzero(p.universe[-30:].any(axis=0)):
        if os.path.exists(metrics.path(root, p.symbols[j])):
            try:
                tail.metrics([p.symbols[j]], day)
            except Exception as e:
                log.warning("no positioning data of %s today: %r", p.symbols[j], e)
    return Joined(root, folder)


def decide(root, now: int, world=None, sigs=None) -> str:
    """Compute the day of `now` and write it; returns the file."""
    day, t0, live = now - now % DAY_MS, time.perf_counter(), world is None
    if live:
        from .today import world
        refresh(root, day)
    p, ctx = world(root, now)
    if int(p.day[-1]) != day or p.hole[-1]:
        raise ValueError(f"the panel ends at {_date(p.day[-1])}{' (a data hole)' if p.hole[-1] else ''}, not at a usable "
                         f"{_date(day)}")
    log.info("the panel of %s: %d days, %d coins, %.0f s", _date(day), *p.close.shape, time.perf_counter() - t0)
    ctx = {"cost": COST, "start": 0, **ctx}
    models, path = os.path.join(root, "desk", "models"), path_of(root, day)
    for folder in (models, os.path.dirname(path)):
        os.makedirs(folder, exist_ok=True)
    from .deskfast import swapped
    from .learned import hourly
    with swapped(*[(hourly, "pq", positions(root, p))] * live):
        rows, failed, took = compute(p, ctx, sigs or signals.catalogue(), models)
    if not rows:
        raise RuntimeError(f"all {len(failed)} signals failed")
    now_state = signals.state(p, ctx)[-1]
    atomic_write(path, lambda f: np.savez_compressed(
        f, day=day, state=now_state, accounts=np.array(list(rows)), symbols=np.array(p.symbols),
        rows=np.stack([r for r, _ in rows.values()]), standing=np.stack([s for _, s in rows.values()]),
        failed=json.dumps(failed), seconds=json.dumps(took)))
    for e in os.scandir(models):
        if e.stat().st_mtime < time.time() - UNUSED_S:
            os.remove(e.path)
    log.info("%s: %d accounts, %d signals failed, %.0f s", _date(day), len(rows), len(failed), time.perf_counter() - t0)
    return path


def decide_apart(root, day: int):
    """`decide` in a child process: its memory is back when it ends, and nothing it does can stop the runner."""
    os.makedirs(os.path.dirname(path_of(root, day)), exist_ok=True)
    threads = {k: "2" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    with open(path_of(root, day)[:-4] + ".log", "ab") as f:
        subprocess.run([sys.executable, "-m", "pradolab.xs.deskrun", "decide", "--root", root], stdout=f, stderr=f, check=True,
                       stdin=subprocess.DEVNULL, timeout=LIMIT_S, env=os.environ | threads,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


# --- desk --------------------------------------------------------------------------------------------------------------------

class Desk:
    def __init__(self, url: str = DESK):
        self.url = url

    def call(self, method: str, path: str, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data, {"Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{method} {path}: {e.code} {e.read().decode(errors='replace')[:300]}") from None


def describe(desk: Desk, abouts: dict[str, dict]):
    """PUT the accounts of {name: description} that desk does not have, or describes otherwise. Each PUT waits a second for the
    disk, so repeating all of them would send the decisions minutes late."""
    known = {a["name"]: a for a in desk.call("GET", "/accounts")}
    for name, about in abouts.items():
        if {k: known.get(name, {}).get(k) for k in about} != json.loads(json.dumps(about)):
            desk.call("PUT", "/accounts/" + quote(name, safe=""), about)


def register(desk: Desk, sigs):
    """Create the accounts that do not exist yet, and correct the descriptions that changed."""
    describe(desk, {account: {"group": s.group, "strategy": s.strategy, "params": s.params, "model": s.model, "regime": regime,
                              "market": "crypto", "every": s.every, "leverage": LEVERAGE}
                    for s in sigs for account, regime in s.accounts().items()})


def batch(z, known: dict[str, dict], regimes: dict[str, str | None]) -> list[dict]:
    """The decisions of a file for POST /targets. `known`: desk's row of each account, `regimes`: the target of each."""
    day, state, symbols = int(z["day"]), float(z["state"]), z["symbols"].tolist()
    out = []
    for account, row, standing in zip(z["accounts"].tolist(), z["rows"], z["standing"]):
        followed = (known.get(account, {}).get("decided_ms") or 0) >= day - DAY_MS
        hold = bool(np.isnan(row).all()) and followed
        row = standing if np.isnan(row).all() else row
        target = regimes.get(account)
        out.append({"account": account, "id": _date(day), "decided_ms": day, "hold": hold,
                    "weights": {} if hold else {s: float(w) for s, w in zip(symbols, row) if w},
                    "state": None if np.isnan(state) else int(state),
                    "active": target is None or state in signals.REGIMES[target]})
    return out


def send(desk: Desk, path: str, sigs) -> dict[str, int]:
    """Post the decisions of `path`; {"accepted", "duplicate", "rejected"}: how many."""
    with np.load(path) as f:
        z = dict(f)
    register(desk, sigs)
    known = {a["name"]: a for a in desk.call("GET", "/accounts")}
    todo = batch(z, known, {a: t for s in sigs for a, t in s.accounts().items()})
    count = dict.fromkeys(("accepted", "duplicate", "rejected"), 0)
    for i in range(0, len(todo), BATCH):
        got = desk.call("POST", "/targets", {"batch": todo[i:i + BATCH]})
        for k in count:
            count[k] += len(got[k])
        for r in got["rejected"]:
            log.error("desk rejected %s: %s", r["account"], r["error"])
    return count


# --- the runner --------------------------------------------------------------------------------------------------------------

class Runner:
    def __init__(self, root, desk: Desk, sigs=None, decide=decide_apart, clock=now_ms):
        self.root, self.desk, self.sigs, self.decide, self.clock = root, desk, sigs or signals.catalogue(), decide, clock
        self.wait, self.sent = 0, None  # no decision before `wait`; the last day sent

    def tick(self):
        now = self.clock()
        day = now - now % DAY_MS
        path = path_of(self.root, day)
        if self.sent == day:
            return
        if not os.path.exists(path):
            if now < max(day + START_MS, self.wait):
                return
            log.info("deciding %s", _date(day))
            try:
                self.decide(self.root, day)
            except Exception as e:
                self.wait = self.clock() + RETRY_MS
                log.error("no decision for %s (%s), next try in %d min; see %s.log", _date(day), e, RETRY_MS // MINUTE_MS, path[:-4])
                return
        now = self.clock()  # deciding took a while
        if day + LAG_MS <= now < day + DAY_MS and os.path.exists(path):
            count = send(self.desk, path, self.sigs)
            self.sent = day
            log.info("sent %s, %.0f min after 01:00 UTC: %s", _date(day), (now - day - LAG_MS) / MINUTE_MS, count)


def lock(root, name: str = "desk/deskrun.lock"):
    """The open lock file, or None while another process holds it (see books.lock)."""
    import msvcrt
    path = os.path.join(root, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, "ab")
    try:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        return f
    except OSError:
        f.close()
        return None


def run(root, desk: Desk, once: bool = False) -> int:
    held = lock(root)
    if held is None:
        log.error("another deskrun is already running on %s, exiting", root)
        return 1
    with held:
        r = Runner(root, desk)
        log.info("%d signals on %d accounts of %s", len(r.sigs), sum(len(s.accounts()) for s in r.sigs), desk.url)
        try:
            while True:
                try:
                    r.tick()
                except Exception as e:
                    log.error("tick failed, next try in a minute: %r", e)
                    if once:
                        return 1
                if once:
                    return 0
                time.sleep(60 - (time.time() - 5) % 60)
        except KeyboardInterrupt:
            return 0


def status(root, desk: Desk):
    held = lock(root)
    if held:
        held.close()
    print("runner: " + ("NOT running" if held else "running"))
    folder = os.path.join(root, "desk", "decisions")
    files = sorted(f for f in os.listdir(folder) if f.endswith(".npz")) if os.path.isdir(folder) else []
    if files:
        with np.load(os.path.join(folder, files[-1])) as z:
            failed, seconds = json.loads(str(z["failed"])), json.loads(str(z["seconds"]))
            print(f"last decision: {files[-1][:-4]}, regime {float(z['state']):.0f}, {len(z['accounts'])} accounts, "
                  f"{sum(seconds.values()) / 60:.0f} min, {len(failed)} signals failed")
        for name, error in failed.items():
            print(f"  {name}: {error}")
    try:
        rows = desk.call("GET", "/accounts")
    except (OSError, RuntimeError) as e:
        return print(f"desk: no answer from {desk.url} ({e})")
    mine = {a for s in signals.catalogue() for a in s.accounts()}
    rows = [r for r in rows if r["name"] in mine]
    last = max((r["decided_ms"] or 0 for r in rows), default=0)
    print(f"desk: {len(rows)} of {len(mine)} accounts" + (f", {sum((r['decided_ms'] or 0) == last for r in rows)} decided on "
                                                         f"{_date(last)}" if last else ""))


def main():
    ap = argparse.ArgumentParser(prog="pradolab.xs.deskrun")
    ap.add_argument("cmd", choices=("run", "once", "status", "decide"), help="decide: only write today's file, for `run`")
    ap.add_argument("--root", required=True)
    ap.add_argument("--desk", default=DESK)
    ap.add_argument("--log-file")
    args = ap.parse_args()
    if args.cmd == "status":
        return status(args.root, Desk(args.desk))
    handlers = [logging.StreamHandler()] if sys.stderr is not None else []  # None under pythonw.exe
    if args.log_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_file)), exist_ok=True)
        handlers.append(RotatingFileHandler(args.log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    background()
    if args.cmd == "decide":
        decide(args.root, now_ms())
        return 0
    return run(args.root, Desk(args.desk), args.cmd == "once")


if __name__ == "__main__":
    sys.exit(main())
