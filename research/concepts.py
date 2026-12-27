"""The concepts of the fifty papers of TG-102, measured on our own data; the numbers of the lesson notes come from here.

    python -m research.concepts --root E:\\tgdata [--only volatility]      volatility, forecasts, rules, luck, books

Descriptions, not strategies: nothing here was chosen after looking, and nothing here is a trade. `books` reads the live recorder's
trades and order books of one day, the rest daily returns (1926-) and the dollar bars of the coins (2020-).
"""
import argparse
import glob
import math
import os
from statistics import NormalDist

import numpy as np
import pyarrow.parquet as pq

from pradolab.activity import moves
from pradolab.backtest import compare
from pradolab.backtest.data import DAY_MS
from pradolab.backtest.reality import mean_se
from pradolab.xs import dollar, markets, portfolio
from pradolab.xs.sampled import HOLE

COINS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT", "LINKUSDT", "LTCUSDT")
NORMAL_5 = -1.645


def year(y: int) -> int:
    return int(np.datetime64(f"{y}-01-01", "ms").astype("int64"))


def ewma(x, span: float) -> np.ndarray:
    """Row t: the weighted mean of x up to t."""
    k, out, v = 2 / (span + 1), np.empty(len(x)), float(np.mean(x[:60]))
    for t, a in enumerate(x):
        out[t] = v = v + k * (a - v)
    return out


def daily(root) -> dict[str, dict]:
    """{coin: day, return, realized variance, the part without leaps}, from about 200 dollar bars a day; cached for this process only."""
    out = {}
    for s in COINS:
        b = dollar.load(root, [s])[s]
        day, r = b["t_close"][1:] // DAY_MS, np.diff(np.log(b["close"]))
        d, rv, smooth = moves.jumps(r, day)
        n = np.unique(day, return_counts=True)[1]
        ok = (n >= 50) & ~np.isin(d, day[np.diff(b["t_close"]) > HOLE])  # not over days that the store does not have
        last = np.r_[np.flatnonzero(np.diff(day)), len(day) - 1]
        x = np.diff(np.r_[math.log(b["close"][0]), np.log(b["close"][1:][last])])
        half = np.arange(d[0] * 48, (d[-1] + 1) * 48 + 1)  # the same trades by the clock: the last price at each half hour
        p = np.log(b["close"])[np.clip(np.searchsorted(b["t_close"], half * DAY_MS // 48, "right") - 1, 0, None)]
        cd, crv, csmooth = moves.jumps(np.diff(p), half[:-1] // 48)
        k = np.searchsorted(cd, d[ok])
        out[s] = {"day": d[ok], "r": x[ok], "rv": rv[ok], "smooth": smooth[ok], "clock_rv": crv[k], "clock_smooth": csmooth[k]}
    return out


def volatility(root, m, coins):
    print("\n== leverage effect: tomorrow's |return| on today's return, given today's and the past month's size")
    for name, r in [(n, m.r[np.isfinite(m.r[:, i]), i]) for i, n in enumerate(m.name) if n in ("US stocks", "10-year bond", "Gold", "JPY")] + [
            (s, c["r"]) for s, c in coins.items()]:
        slope, t = moves.leverage(r)
        big = np.flatnonzero(np.abs(r[:-5]) >= np.quantile(np.abs(r), 0.95))
        after = [np.mean([np.abs(r[i + 1:i + 6]).mean() for i in big if np.sign(r[i]) == k]) for k in (-1, 1)]
        print(f"{name:14} slope {slope:+.3f} (t {t:+.1f}); mean |r| of the 5 days after the largest 5% moves: down {after[0]:.2%}, up {after[1]:.2%}; all days {np.abs(r).mean():.2%}")
    print("\n== leaps: share of the variance inside a day that is not smooth")
    for s, c in coins.items():
        share = 1 - c["clock_smooth"] / c["clock_rv"]
        top = np.argsort(np.where(c["clock_rv"] > np.quantile(c["clock_rv"], 0.9), share, -1))[-1]
        print(f"{s:10} {1 - c['smooth'].sum() / c['rv'].sum():6.1%} of all variance in dollar bars, {1 - c['clock_smooth'].sum() / c['clock_rv'].sum():.1%} in half hours; "
              f"of the wildest tenth of the days most on {np.datetime64(int(c['day'][top]), 'D')}: {share[top]:.0%}, return {c['r'][top]:+.1%}")
    days = sorted(set.intersection(*(set(c["day"].tolist()) for c in coins.values())))
    y = np.column_stack([np.log(c["rv"][np.isin(c["day"], days)]) for c in coins.values()])
    s = moves.spillover(y)
    print(f"\n== spillover between coins, log variance of {len(days)} days, 10 days ahead; total {1 - np.trace(s) / len(s):.0%}")
    for i, n in enumerate(coins):
        print(f"{n:10} own {s[i, i]:.0%}, gets {1 - s[i, i]:.0%}, gives {s[:, i].sum() - s[i, i]:.0%}, net {s[:, i].sum() - 1:+.0%}")
    names, week = ("US stocks", "10-year bond", "Gold", "EUR", "BTC"), 7 * DAY_MS
    b = dict(zip((coins["BTCUSDT"]["day"] + 1) * DAY_MS, coins["BTCUSDT"]["r"]))
    on = m.day >= year(2020)
    col = {n: m.r[on, m.name.tolist().index(n)] for n in names[:-1]} | {"BTC": np.array([b.get(int(d), np.nan) for d in m.day[on]])}
    w = m.day[on] // week
    y = np.array([[np.log(np.nanmean(col[n][w == k] ** 2) + 1e-8) for n in names] for k in np.unique(w) if all(np.isfinite(col[n][w == k]).sum() >= 4 for n in names)])
    s = moves.spillover(y)
    print(f"\n== spillover between markets, log variance of {len(y)} weeks since 2020; total {1 - np.trace(s) / len(s):.0%}")
    for i, n in enumerate(names):
        print(f"{n:14} own {s[i, i]:.0%}, gives {s[:, i].sum() - s[i, i]:.0%}, net {s[:, i].sum() - 1:+.0%}; from stocks {s[i, 0]:.0%}")


def forecasts(root, m, coins):
    stocks = m.r[np.isfinite(m.r[:, 0]), 0]
    print("\n== quantile forecasts: the 5% worst day, known the evening before")
    for name, r in (("US stocks", stocks), ("BTCUSDT", coins["BTCUSDT"]["r"])):
        sd = np.sqrt(ewma(r ** 2, 32))  # 32 days: RiskMetrics' 0.94
        z, t = r[1:] / sd[:-1], np.arange(500, len(r) - 1)
        f = {"history (500 days)": np.array([np.quantile(r[i - 499:i + 1], 0.05) for i in t]), "normal x volatility": NORMAL_5 * sd[t],
             "history x volatility": np.array([np.quantile(z[i - 500:i], 0.05) for i in t]) * sd[t]}
        loss = {k: compare.pinball(r[t + 1], v, 0.05) for k, v in f.items()}
        for k, v in f.items():
            d, tv, p = compare.paired(loss[k], loss["history (500 days)"])
            print(f"{name:10} {k:22} broken on {np.mean(r[t + 1] < v):.1%} of the days; pinball {1e4 * loss[k].mean():.2f} bps" + ("" if k.startswith("history (") else f", against history {d / loss['history (500 days)'].mean():+.1%}, t {tv:+.1f}"))
    print("\n== combining forecasts: QLIKE of tomorrow's variance, lower is better, against the 22-day one")
    for name, x in (("US stocks", stocks ** 2), ("BTCUSDT", coins["BTCUSDT"]["rv"])):
        f = {f"{s} days": np.maximum(ewma(x, s), 1e-8)[250:-1] for s in (5, 22, 66)}
        f["their mean"] = np.mean(list(f.values()), axis=0)
        loss = {k: compare.qlike(x[251:], v) for k, v in f.items()}
        print(f"{name:10} " + "; ".join(f"{k} {loss[k].mean() - loss['22 days'].mean():+.4f}" + ("" if k == "22 days" else f" (t {compare.paired(loss[k], loss['22 days'])[1]:+.1f})") for k in f))
    month = ((m.day[np.isfinite(m.r[:, 0])] - 1) // DAY_MS).astype("M8[D]").astype("M8[M]").astype(int)
    r = np.array([np.prod(1 + stocks[month == k]) - 1 for k in np.unique(month)])
    t = np.arange(240, len(r) - 1)
    so_far, last = np.array([r[:i + 1].mean() for i in t]), np.array([r[i - 11:i + 1].mean() for i in t])
    print(f"\n== out-of-sample R2, next month's US stock return ({len(t)} months): the last year's mean {compare.oos_r2(r[t + 1], last, so_far):+.1%}; "
          f"a tenth of it and nine of the mean so far {compare.oos_r2(r[t + 1], 0.1 * last + 0.9 * so_far, so_far):+.2%}")


def rules(root, m, coins):
    g = portfolio.grid(m)
    start = int(np.searchsorted(g.day, year(1974)))  # gold and the free currencies are there
    run = portfolio.bench(m, g, "trend", tuple(portfolio.COST), start, names=("kinds ivol",))["kinds ivol"]
    net, cut = portfolio.net(run), int(np.searchsorted(g.day, int(np.datetime64("2012-05-01", "ms").astype("int64"))))
    old, new = net[start + 2:cut], net[cut:]
    sd = math.sqrt((1 / len(old) + 1 / len(new)) * 252)
    print(f"\n== before and after the paper (Moskowitz, Ooi & Pedersen, May 2012): 12-month trend after costs, Sharpe {portfolio.sharpe(old):.2f} in 1974-2012, "
          f"{portfolio.sharpe(new):.2f} since; the difference has an error of about {sd:.2f}")
    x = g.x[:, 0]
    price = np.cumprod(1 + np.nan_to_num(x))
    held = np.zeros(len(x))
    for a, b in zip(g.ends[10:-1], g.ends[11:]):
        held[a + 1:b + 1] = price[a] > price[g.ends[g.ends <= a][-10:]].mean()  # Faber: above its 10-month mean at the month's end
    held[g.ends[-1] + 1:] = held[g.ends[-1]]
    s = int(g.ends[10]) + 1
    faber = held * x - 0.0010 * np.abs(np.diff(held, prepend=0))
    d, p = compare.sharpe_diff(faber[s:], x[s:])
    apart = [portfolio.sharpe(v[s:]) for v in (faber, x)]
    print(f"== two Sharpe ratios: US stocks 10-month rule {apart[0]:.2f}, always long {apart[1]:.2f} ({len(x) - s} days, 10 bps a switch): difference {d * math.sqrt(252):+.2f}, p {p:.2f}")


def luck(root, m, coins):
    """The lab's trials (TG-83's run): how many look good alone, and how many are left at a false discovery rate of 10%."""
    with np.load(os.path.join(root, "xs", "runs", "joint5511-tg73-2021-01-01-2026-12-15", "returns.npz")) as z:
        for k in ("before_costs", "net"):
            x = np.nan_to_num(z[k].astype(np.float32)).T
            t = np.concatenate([v.mean(axis=1) / mean_se(v.astype(float), 10.0) for v in np.array_split(x, 50)])
            p = np.array([NormalDist().cdf(-v) for v in t])
            print(f"\n== {len(p)} trials, {k}: {(p < 0.05).sum()} pass alone at 5% ({0.05 * len(p):.0f} would by luck), {compare.discoveries(p, 0.10).sum()} at a false "
                  f"discovery rate of 10%, {(p < 0.05 / len(p)).sum()} if not one may be false; {(t > 3).sum()} have t > 3")


def books(root, date: str, coins=("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "XAUUSDT")):
    print(f"\n== {date}, UTC: spreads in bps of the price, value-weighted, against the mid 10 s later; order flow in 10 s")
    for s in coins:
        want = [("symbol", "=", s)]
        t = [pq.read_table(f, columns=["ts", "price", "qty", "is_sell"], filters=want) for f in sorted(glob.glob(os.path.join(root, "trades", "exchange=binance_futures", f"date={date}", "hour=*", "*.parquet")))]
        x = {c: np.concatenate([v[c].to_numpy() for v in t]) for c in ("ts", "price", "qty", "is_sell")}
        side = {}
        for bid in (True, False):
            parts = [pq.read_table(f, columns=["ts", "level", "price", "qty"], filters=want + [("bid", "=", bid)]) for f in sorted(glob.glob(os.path.join(root, "book", "exchange=binance_futures", f"date={date}", "hour=*", "*.parquet")))]
            c = {k: np.concatenate([v[k].to_numpy() for v in parts]) for k in ("ts", "level", "price", "qty")}
            best = c["level"] == 0
            deep = np.add.reduceat(c["price"] * c["qty"], np.flatnonzero(best))
            side[bid] = {"ts": c["ts"][best], "price": c["price"][best], "qty": c["qty"][best], "deep": deep}
        _, i, j = np.intersect1d(side[True]["ts"], side[False]["ts"], return_indices=True)
        b, a = ({k: v[n] for k, v in side[q].items()} for q, n in ((True, i), (False, j)))
        mid, order = (b["price"] + a["price"]) / 2, np.argsort(x["ts"], kind="stable")
        e, hit, kept = moves.spreads(*(x[c][order] for c in ("ts", "price", "qty", "is_sell")), b["ts"], mid)
        cell = b["ts"] // 10_000
        first = np.flatnonzero(np.diff(cell, prepend=-1))
        flow = np.add.reduceat(moves.flow_imbalance(b["price"], b["qty"], a["price"], a["qty"]), first)
        close = mid[np.r_[first[1:], len(mid)] - 1]
        move = 1e4 * np.diff(np.log(close))
        same, ahead = np.corrcoef(flow[1:], move)[0, 1] ** 2, np.corrcoef(flow[1:-1], move[1:])[0, 1] ** 2
        spread, wild = 1e4 * (a["price"] - b["price"]) / mid, np.abs(move) >= np.quantile(np.abs(move), 0.99)
        near = lambda v: (np.mean(v[first][1:][wild]), np.mean(v[first][1:][~wild]))  # noqa: E731  at the start of the ten seconds
        wide, deep = near(spread), near(b["deep"] + a["deep"])
        print(f"{s:8} {len(order):>8} trades: pays {e:.2f}, moves {hit:.2f}, maker keeps {kept:+.2f} | flow explains {same:.0%} of the same 10 s, {ahead:.2%} of the next | "
              f"before the wildest 1%: spread x{wide[0] / wide[1]:.2f}, 20 levels hold x{deep[0] / deep[1]:.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--only", choices=("volatility", "forecasts", "rules", "luck", "books"))
    p.add_argument("--date", default="2026-12-26", help="the day of `books`")
    a = p.parse_args()
    if a.only != "books":
        m, coins = markets.load(a.root), {} if a.only in ("rules", "luck") else daily(a.root)
        for f in (volatility, forecasts, rules, luck):
            if a.only in (None, f.__name__):
                f(a.root, m, coins)
    if a.only in (None, "books"):
        books(a.root, a.date)


if __name__ == "__main__":
    main()
