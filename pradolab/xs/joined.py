"""The monthly strategies of `blends.py` (TG-83) and `value.py` (TG-78) from today on (TG-86).

`tradfi.py` runs this; by hand:

    python -m pradolab.xs.joined --root E:\\tgdata      what the official record says so far

Once a week (`weekly`) the official files are downloaded again, about 42 MB. They go into place together, and only when everything
that reads them still can and no series ends earlier than before; otherwise the old ones stay and ROOT/tradfi/weekly says why.
Every decision is kept with the day it was made and the last day of each series it knew. In the backtest a central bank's rate was
one day old, here it can be a week old.

There are two records of the same frozen rules, because no single one is both complete and quick:

**On paper accounts** (`accounts`), next to those of `tradfi.py`: blends:NAME and value:NAME, with the spread, fees and funding of the
contracts. Only the markets with a contract are held: US stocks, technology, the 10-year bond, EUR, GBP, JPY, BRL, gold and 10 coins,
18 of the 35 the rules were tested on (EOS no longer trades). The others stop `STOPPED_MS` before the decision: the model still learns
from their past, but no rule ranks them. So this is a narrower strategy than the tested one: four currencies instead of 14, one bond
instead of four, no industries, and `commodity` is left with its currencies.
- The month's decision is made once, on the first day after the first open day of a month, and kept in ROOT/tradfi/joined. As in
  `blends.steady` the positions are brought back to it every fifth open day; its date is the id, so desk ignores it on the days between.
- All positions together are at most tradfi.GROSS times the equity; `blends.py` allowed 5. Books that need more to reach 10% volatility
  (currencies) take less risk here.
- Regimes as frozen in TG-80: trend rules wait for `trend`, what only holds longs for `bull`, the others have no target.

**On official closes** (`follow`): all 35 markets at the costs of the backtest, no contract needed. The industries come out two
months late, so this record is always two months behind. A month's weights are written down the first time they can be worked out
(ROOT/blends/forward) and never made again: later revisions of the data do not reach them. The rules were frozen on 27 December 2026, so
the first month that counts is the decision of 31 December 2026.
"""
import argparse
import datetime
import json
import os
import shutil
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ..paper.server import now_ms
from ..record.store import atomic_write, replace_file
from . import blends, fundamentals, tradfi
from . import markets as mk
from . import portfolio as pf
from . import sectors as sec
from . import signals
from . import value as v
from .panel import DAY_MS

TARGET = {"blends:trend_carry": "trend", "blends:coins_calm": "trend", "blends:stock_votes": "bull"}
STOPPED_MS = 15 * DAY_MS  # more than the week after which `portfolio.sides` takes a market for delisted
EVERY = 5  # open days, as in blends.steady
FROZEN = "2026-12"  # the first decision after the rules were frozen


def month_of(day) -> np.ndarray:
    """"YYYY-MM" of the dates that end at the midnights `day`."""
    return np.datetime_as_string((np.asarray(day) - 1).astype("M8[ms]"), "M")


def due(open_days) -> tuple[str, int, int] | None:
    """(the month decided on, the midnight of its last close, the open day on which the positions were last due) at the last of
    `open_days`; None before a month has ended."""
    month = month_of(open_days)
    ends = np.flatnonzero(month[1:] != month[:-1])
    if not len(ends):
        return None
    k, last = ends[-1], len(open_days) - 1
    return str(month[k]), int(open_days[k]), int(open_days[last - (last - k - 1) % EVERY])


def funding(p, x: dict) -> SimpleNamespace:
    """The daily funding of the panel `p`, continued with the candles `x` of `tradfi.candles`: a row of the panel holds what is paid
    from its midnight on, a candle what was paid until its own."""
    keep = p.day < p.day[-1]  # nobody knew yet what the last row would pay
    end = max(int(c[-1, 0]) for c in x.values())
    day = np.r_[p.day[keep], np.arange(p.day[-1], end, DAY_MS)]
    out = np.vstack([p.funding[keep], np.zeros((len(day) - keep.sum(), len(p.symbols)))])
    for s, c in x.items():
        new = c[c[:, 0] > p.day[-1]]
        out[np.searchsorted(day, new[:, 0] - DAY_MS), list(p.symbols).index(s)] = new[:, 4]
    return SimpleNamespace(day=day, symbols=p.symbols, funding=out)


def world(root, day: int, picks=None) -> tuple[mk.Markets, v.Facts, blends.More]:
    """The markets of the backtest, currencies with their interest; those of `picks` go on with their contract up to `day`. Without
    `picks`: only gold and the coins, whose files end with the last month."""
    from .today import _stored
    p = _stored(root, sec.load())
    f, more = blends.load(root)
    m = v.honest(mk.with_coins(mk.load(root), p), f.rate)
    picks = picks or [q for q in tradfi.world(root, day).picks if q.kind == "coins" or q.market == "Gold"]
    x = {q.symbol: tradfi.candles(root, q.symbol, int(p.day[-1]) - 5 * DAY_MS if q.kind == "coins" else tradfi.LISTED, day) for q in picks}
    more = replace(more, coins=funding(p, {q.symbol: x[q.symbol] for q in picks if q.kind == "coins"}))
    return tradfi.extend(m, x, picks).m, f, more


def stop(m: mk.Markets, names, at: int) -> mk.Markets:
    """`m`, in which all markets but `names` were last seen at `at`."""
    gone = (m.day > at)[:, None] & ~np.isin(m.name, names)
    return replace(m, r=np.where(gone, np.nan, m.r), price=np.where(gone, np.nan, m.price))


def books(m, f, more) -> tuple[pf.Grid, np.ndarray, dict]:
    """(grid, rows, {"blends:NAME" or "value:NAME": [months x M] weights}); the model decides from the year before the last on."""
    g = pf.grid(m)
    w = blends.World(m, g, f, more)
    out = blends.books(w, since=1970 + int(w.month[-1]) // 12 - 1)[0]
    return g, w.rows, {**{f"blends:{k}": x for k, x in out.items()}, **{f"value:{k}": x for k, x in v.books(m, g, f)[1].items()}}


def last(root) -> dict[str, int]:
    """{series: its last day or month} of the official files."""
    m, parts, out = mk.load(root), blends.load(root), {}
    for j, n in enumerate(m.name.tolist()):
        out[n] = int(m.day[np.isfinite(m.r[:, j])][-1])
    for x in parts:
        for k, v_ in vars(x).items():
            for c, s in {"": v_}.items() if isinstance(v_, tuple) else v_.items() if isinstance(v_, dict) else ():
                out[f"{k} {c}".strip()] = int(s[0][-1])
    return {**out, "cot": int(parts[1].cot.day[-1].astype(int))}


def keep(path: str, root, out: dict, names: list[str], k: int):
    """Write the weights of month `k`: {"made": when, "last": what was known, "books": {book: {market: weight}}}."""
    z = {"made": now_ms(), "last": last(root), "books": {n: {names[j]: float(x[k, j]) for j in np.flatnonzero(x[k])} for n, x in out.items()}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write(path, lambda fh: fh.write(json.dumps(z).encode()))


# --- on paper accounts -----------------------------------------------------------------------------------------------------------


def make(root, day: int, picks, at: int, path: str):
    """Work out the decision made at the close `at` for the markets of `picks`, and keep it in `path`."""
    m, f, more = world(root, day, picks)
    g, rows, out = books(stop(m, [q.market for q in picks], at - STOPPED_MS), f, more)
    if g.day[rows[-1]] != at:
        raise ValueError(f"the last month of the world ends at {g.day[rows[-1]]}, not {at}")
    keep(path, root, out, m.name.tolist(), -1)


def weights(book: dict, picks) -> dict[str, float]:
    """{symbol: weight} of a book by market."""
    w = {q.symbol: book[q.market] * q.sign / q.scale for q in picks if book.get(q.market)}
    gross = sum(map(abs, w.values()))
    return {s: x * min(1.0, tradfi.GROSS / gross) for s, x in w.items()}


def accounts(root, w: tradfi.World, coin: float, run=lambda fn, *a: fn(*a)) -> dict[str, dict]:
    """The accounts of `tradfi.accounts` for these strategies. `run`: how to call the long work."""
    us = w.m.r[:, w.m.name.tolist().index("US stocks")]
    if (now := due(w.m.day[np.isfinite(us)])) is None:
        return {}
    month, at, since = now
    official = set(mk.load(root).name.tolist())
    picks = [q for q in w.picks if q.kind == "coins" or q.market in official]
    path = os.path.join(root, "tradfi", "joined", f"{month}.json")
    if not os.path.exists(path):
        run(make, root, int(w.m.day[-1]), picks, at, path)
    with open(path, encoding="utf-8") as fh:
        decided = json.load(fh)["books"]
    state, out = dict(zip([q.market for q in w.picks], tradfi.states(w, coin))), {}
    for name, book in decided.items():
        for regime in dict.fromkeys((None, TARGET.get(name))):
            if regime and "coins" in {q.kind for q in picks if q.market in book} and np.isnan(coin):
                continue
            on = {k: x for k, x in book.items() if regime is None or state.get(k) in signals.REGIMES[regime]}
            group, strategy = name.split(":")
            out[name + (f"@{regime}" if regime else "")] = {
                "about": {"group": group, "strategy": strategy, "params": {}, "model": "xgboost" if strategy == "model" else "rule",
                          "regime": regime, "market": "all", "every": "day"},
                "weights": weights(on, picks), "state": None, "active": bool(on), "day": since}
    return out


# --- on official closes ----------------------------------------------------------------------------------------------------------


def follow(root, day: int) -> str:
    """Write down the months that can be worked out by now, and say what the decisions since `FROZEN` made."""
    m, f, more = world(root, day)
    end = m.day[np.isfinite(m.r[:, 0])][-1]  # the stocks come last
    m = replace(m, **{k: getattr(m, k)[m.day <= end] for k in ("day", "r", "price", "curve")})
    folder = os.path.join(root, "blends", "forward")
    month = month_of(m.day[np.isfinite(m.r[:, 0])])
    if month[-1] <= FROZEN:
        return f"official closes until {month[-1]}: the first decision that counts is that of {FROZEN}"
    g, rows, out = books(m, f, more)
    names, label, kept = m.name.tolist(), month_of(g.day[rows]), []
    since = np.flatnonzero(label >= FROZEN)
    for k in since:
        path = os.path.join(folder, f"{label[k]}.json")
        if not os.path.exists(path):
            keep(path, root, out, names, k)
        with open(path, encoding="utf-8") as fh:
            kept.append(json.load(fh)["books"])
    lines = [f"official closes until {month[-1]}, {len(since)} months since the rules were frozen; after costs, at 10% volatility"]
    for n in kept[0]:
        x = np.array([[z[n].get(k, 0.0) for k in names] for z in kept])
        r = pf.net(pf.trade(m, g, *blends.steady(g, rows[since], x)))[rows[since[0]] + 2:]
        lines.append(f"{n:<22}{r.sum():>+8.1%}  Sharpe {pf.sharpe(r):>5.2f}")
    return "\n".join(lines)


# --- once a week -----------------------------------------------------------------------------------------------------------------


def refresh(root, today: datetime.date, get=fundamentals.fetch) -> str:
    """Download the files that still change and put them in place, see above. Raises only when not one could be downloaded."""
    stage = os.path.join(root, "refresh")
    shutil.rmtree(stage, ignore_errors=True)
    for area in ("markets", "fundamentals"):
        os.makedirs(os.path.join(stage, area, "raw"))
        for f in os.scandir(os.path.join(root, area, "raw")):
            if not f.name.endswith(".part"):
                os.link(f.path, os.path.join(stage, area, "raw", f.name))  # `fetch` replaces the link, the old file stays
    new, failed = [], []
    for name, url in fundamentals.changing(today).items():
        try:
            get(url, os.path.join(stage, name))
            new.append(name)
        except Exception as e:  # noqa: BLE001 - one source being down must not stop the others
            failed.append(f"{name}: {e!r}")
    if not new:
        raise OSError(f"no official file could be downloaded, e.g. {failed[0]}")
    try:
        now = last(stage)
        if lost := [k for k, day in last(root).items() if now.get(k, day - 1) < day]:
            raise ValueError(f"series that end earlier than before: {lost}")
    except Exception as e:  # noqa: BLE001 - whatever is wrong with the new files, the old ones work
        return "\n".join([f"KEPT THE OLD FILES, the new ones cannot be used: {e!r}", *failed])
    for name in new:
        try:
            replace_file(os.path.join(stage, name), os.path.join(root, name))
        except OSError as e:  # someone goes on reading the old one
            failed.append(f"{name}: {e!r}")
    shutil.rmtree(stage, ignore_errors=True)
    return "\n".join([f"{len(new)} official files are new, {len(failed)} failed", *failed])


def weekly(root, now: int) -> str:
    text = refresh(root, datetime.datetime.fromtimestamp(now / 1000, datetime.UTC).date())
    try:
        return f"{text}\n{follow(root, now // DAY_MS * DAY_MS)}"
    except Exception as e:  # noqa: BLE001 - or the files would be downloaded again
        return f"{text}\nTHE OFFICIAL RECORD FAILED: {e!r}"


def main():
    a = argparse.ArgumentParser(prog="python -m pradolab.xs.joined")
    a.add_argument("--root", required=True)
    print(follow(a.parse_args().root, now_ms() // DAY_MS * DAY_MS))


if __name__ == "__main__":
    main()
