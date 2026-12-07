"""Live ramp: run the real feed against Binance with a growing number of symbols.

Starts `python -m pradolab --quiet-bars --top N` for each N, lets it run, and parses the
last monitor line (msg/s, feed lag, backlog, gaps, reconnects). Watch for lag p99
climbing, backlog growing, or gaps/reconnects appearing as N grows.

    python -m stress.live_ramp --steps 25,100,250,0 --seconds 35     # 0 = whole universe

Needs >= 1 monitor tick (10s) after warm-up, so use --seconds >= 25.
"""
import argparse
import re
import subprocess
import sys
import time

LINE = re.compile(r"(\d+) msg/s \| feed lag p50=(-?\d+)ms p99=(-?\d+)ms \| backlog=\[([^\]]*)\] \| bars=(\d+) gaps=(\d+) reconnects=(\d+)")
UNIV = re.compile(r"universe: (\d+) symbols")


def run(top: int, seconds: float):
    cmd = [sys.executable, "-m", "pradolab", "--quiet-bars", "--top", str(top)]
    p = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True, errors="replace")
    time.sleep(seconds)
    p.terminate()
    err = p.communicate(timeout=15)[1]
    univ = UNIV.search(err)
    lines = LINE.findall(err)
    return (int(univ.group(1)) if univ else None), (lines[-1] if lines else None), err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="25,100,250,0")
    ap.add_argument("--seconds", type=float, default=35)
    args = ap.parse_args()

    print(f"{'symbols':>8} {'msg/s':>7} {'lag p50':>8} {'lag p99':>8} {'max backlog':>12} {'gaps':>5} {'reconn':>7}")
    for top in (int(x) for x in args.steps.split(",")):
        n, last, err = run(top, args.seconds)
        if not last:
            print(f"{top or 'all':>8}  no monitor output; stderr tail:\n{err[-400:]}")
            continue
        rate, p50, p99, backlog, _bars, gaps, rec = last
        mb = max((int(x) for x in backlog.split(",") if x.strip()), default=0)
        print(f"{n:>8} {rate:>7} {p50:>6}ms {p99:>6}ms {mb:>12} {gaps:>5} {rec:>7}")


if __name__ == "__main__":
    main()
