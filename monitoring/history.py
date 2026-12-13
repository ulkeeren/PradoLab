"""Load the recorder's status-line history into Prometheus as blocks, so the dashboard shows the past too (TG-48).

    python -m monitoring.history --logs E:/tgdata/logs --data %LOCALAPPDATA%/pradolab-monitoring/prometheus-data \
        --promtool E:/monitoring/prometheus-3.17.0.windows-amd64/promtool.exe

Run it once, with Prometheus stopped, before the log tail starts scraping: the series carry the log tail's labels
(job "gofeed-log", instance 127.0.0.1:9102) so history and live data are one series. Lines newer than --before
(default: now) are left to the log tail.
"""
import argparse
import glob
import os
import subprocess
import time
from collections import defaultdict

from monitoring.logs import drop, status

LABELS = 'job="gofeed-log",instance="127.0.0.1:9102"'
GAUGES = {"gofeed_msgs_per_s": "aggTrade messages per second", "gofeed_lag_p50_ms": "feed lag p50, ms",
          "gofeed_lag_p99_ms": "feed lag p99, ms", "gofeed_queue": "trades waiting for the WAL writer"}
COUNTERS = {"gofeed_gaps": "aggTrade id holes", "gofeed_reconnects": "dropped connections",
            "gofeed_recorded": "trades written", "gofeed_shard_reconnects": "times this connection dropped"}


def collect(log_dir: str, before: float):
    """{(family, shard or None): [(t, value)]} from every tgbot*.log, time-ordered per series."""
    series = defaultdict(list)
    seen = set()
    for path in sorted(glob.glob(os.path.join(log_dir, "tgbot*.log"))):
        drops = defaultdict(int)  # per process, like the live counters
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if d := drop(line):
                    drops[d[1]] += 1
                    continue
                s = status(line)
                if not s or s["t"] >= before or round(s["t"]) in seen:  # overlapping recorders during a handover
                    continue
                seen.add(round(s["t"]))
                t = s["t"]
                series["gofeed_msgs_per_s", "all"].append((t, s["rate"]))
                series["gofeed_lag_p50_ms", "all"].append((t, s["p50"]))
                series["gofeed_lag_p99_ms", "all"].append((t, s["p99"]))
                series["gofeed_queue", None].append((t, s["queue"]))
                for k in ("gaps", "reconnects", "recorded"):
                    if k in s:
                        series[f"gofeed_{k}", None].append((t, s[k]))
                if line[4] == "/":  # Go recorder: its drop lines name the connection
                    for sh in {*drops, *(str(i) for i in range(len(s.get("per", []))))}:
                        series["gofeed_shard_reconnects", sh].append((t, drops[sh]))
                for i, (rate, p99) in enumerate(s.get("per", [])):
                    series["gofeed_msgs_per_s", str(i)].append((t, rate))
                    series["gofeed_lag_p99_ms", str(i)].append((t, p99))
    return series


def write_openmetrics(series, path: str):
    fams = defaultdict(list)
    for (fam, shard), pts in series.items():
        fams[fam].append((shard, sorted(pts)))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for fam in sorted(fams):
            counter = fam in COUNTERS
            f.write(f"# HELP {fam} {(COUNTERS if counter else GAUGES)[fam]}\n# TYPE {fam} {'counter' if counter else 'gauge'}\n")
            name = fam + "_total" if counter else fam
            for shard, pts in sorted(fams[fam], key=lambda x: (x[0] is not None, x[0] or "")):
                lab = LABELS + (f',shard="{shard}"' if shard is not None else "")
                for t, v in pts:
                    f.write(f"{name}{{{lab}}} {v:g} {t:.3f}\n")
        f.write("# EOF\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="E:/tgdata/logs")
    ap.add_argument("--data", default=os.path.join(os.environ.get("LOCALAPPDATA", "."), "pradolab-monitoring", "prometheus-data"))
    ap.add_argument("--promtool", default="E:/monitoring/prometheus-3.17.0.windows-amd64/promtool.exe")
    ap.add_argument("--before", type=float, default=time.time(), help="epoch seconds; later lines are skipped")
    ap.add_argument("--om", default=os.path.join(os.environ.get("TEMP", "."), "pradolab-history.om"),
                    help="intermediate OpenMetrics file")
    a = ap.parse_args()

    series = collect(a.logs, a.before)
    n = sum(len(v) for v in series.values())
    print(f"{len(series)} series, {n:,} samples")
    write_openmetrics(series, a.om)
    os.makedirs(a.data, exist_ok=True)
    subprocess.run([a.promtool, "tsdb", "create-blocks-from", "openmetrics", "--max-block-duration=24h", a.om, a.data],
                   check=True)
    os.remove(a.om)


if __name__ == "__main__":
    main()
