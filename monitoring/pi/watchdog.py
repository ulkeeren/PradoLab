"""Pings healthchecks.io while the PC's recorder looks alive (TG-48); pradolab-watchdog.timer runs it every minute.

Alive: Prometheus has a non-zero msg/s from the PC. The log tail stops exporting it 60 s after the recorder's last
status line, and a failed scrape (PC off, gofeed dead) marks it stale at once. Alive pings HEALTHCHECKS_URL; anything
else pings HEALTHCHECKS_URL/fail, which alerts at once. A dead Pi or a dead home internet sends nothing at all, and
healthchecks.io alerts when the ping is late.
"""
import json
import os
import sys
import urllib.parse
import urllib.request

ALIVE = 'sum(gofeed_msgs_per_s{instance="pc",shard="all"}) > 0'


def alive(prometheus: str) -> bool:
    url = f"{prometheus}/api/v1/query?" + urllib.parse.urlencode({"query": ALIVE})
    with urllib.request.urlopen(url, timeout=10) as r:
        return bool(json.load(r)["data"]["result"])


def main():
    ping = os.environ["HEALTHCHECKS_URL"].strip().rstrip("/")
    try:
        ok = alive(os.environ.get("PROMETHEUS_URL", "http://127.0.0.1:9090"))
    except (OSError, ValueError, KeyError) as e:  # Prometheus on the Pi is down: a failure too
        print(f"prometheus: {e}", file=sys.stderr)
        ok = False
    urllib.request.urlopen(ping if ok else ping + "/fail", timeout=10).close()
    print("recorder alive" if ok else "recorder not alive: sent /fail")


if __name__ == "__main__":
    main()
