"""Live metrics from the running recorder's log, for Prometheus (TG-48).

    python -m monitoring.logtail --logs E:/tgdata/logs --addr 192.168.1.2:9102   # this PC's LAN address

The production recorder has no /metrics endpoint until a gofeed built with --metrics-addr goes live, so this reads its
newest log file instead: the last status line (every 10 s) and the "shard N dropped" lines, under the same metric
names the history import uses (job "gofeed-log"). A status line older than 60 s is not exported: a silent recorder
shows as a gap, not as frozen values.
"""
import argparse
import glob
import ipaddress
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from monitoring.logs import drop, status

STALE_S = 60


class Tail:
    def __init__(self, log_dir: str):
        self.dir, self.path, self.pos = log_dir, None, 0
        self.last, self.drops = None, {}
        self.lock = threading.Lock()

    def poll(self):
        """Read what the newest tgbot*.log gained since the last poll; a newer file (a restart) starts over."""
        files = glob.glob(os.path.join(self.dir, "tgbot*.log"))
        if not files:
            return
        newest = max(files, key=os.path.getmtime)
        if newest != self.path:
            self.path, self.pos = newest, max(0, os.path.getsize(newest) - (1 << 20))  # catch up on its last MiB
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        end = data.rfind(b"\n") + 1  # keep a half-written last line for the next poll
        self.pos += end
        with self.lock:
            for line in data[:end].decode("utf-8", "replace").splitlines():
                if d := drop(line):
                    self.drops[d[1]] = self.drops.get(d[1], 0) + 1
                elif s := status(line):
                    self.last = s

    def render(self) -> str:
        with self.lock:
            s, drops = self.last, dict(self.drops)
        out = []

        def fam(name, typ, help_):
            out.append(f"# HELP {name} {help_}\n# TYPE {name} {typ}\n")

        age = time.time() - s["t"] if s else float("inf")
        fam("gofeed_log_age_seconds", "gauge", "seconds since the recorder's last status line")
        out.append(f"gofeed_log_age_seconds {age:.1f}\n" if s else "")
        fam("gofeed_shard_reconnects_total", "counter", "dropped connections seen in the log since this exporter started")
        out += [f'gofeed_shard_reconnects_total{{shard="{k}"}} {v}\n' for k, v in sorted(drops.items())]
        if not s or age > STALE_S:
            return "".join(out)
        per = s.get("per", [])
        fam("gofeed_msgs_per_s", "gauge", "aggTrade messages per second")
        out.append(f'gofeed_msgs_per_s{{shard="all"}} {s["rate"]:g}\n')
        out += [f'gofeed_msgs_per_s{{shard="{i}"}} {r:g}\n' for i, (r, _) in enumerate(per)]
        fam("gofeed_lag_p50_ms", "gauge", "feed lag p50, ms")
        out.append(f'gofeed_lag_p50_ms{{shard="all"}} {s["p50"]:g}\n')
        fam("gofeed_lag_p99_ms", "gauge", "feed lag p99, ms")
        out.append(f'gofeed_lag_p99_ms{{shard="all"}} {s["p99"]:g}\n')
        out += [f'gofeed_lag_p99_ms{{shard="{i}"}} {p:g}\n' for i, (_, p) in enumerate(per)]
        fam("gofeed_queue", "gauge", "trades waiting for the WAL writer")
        out.append(f'gofeed_queue {s["queue"]:g}\n')
        for k in ("gaps", "reconnects", "recorded"):
            if k in s:
                fam(f"gofeed_{k}_total", "counter", f"{k} of the recorder process")
                out.append(f"gofeed_{k}_total {s[k]:g}\n")
        return "".join(out)


def local(host: str) -> bool:
    """This machine or the home LAN (the Raspberry Pi scrapes it): no wildcard, no public address."""
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private and not ip.is_unspecified


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="E:/tgdata/logs")
    ap.add_argument("--addr", default="127.0.0.1:9102")
    a = ap.parse_args()
    host, port = a.addr.rsplit(":", 1)
    if not local(host):
        raise SystemExit("--addr must be a loopback or private LAN address, e.g. 192.168.1.2:9102")
    tail = Tail(a.logs)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/metrics":
                self.send_error(404)
                return
            try:
                tail.poll()
            except OSError:  # the log is being rotated: answer with what we have
                pass
            body = tail.render().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    ThreadingHTTPServer((host, int(port)), Handler).serve_forever()


if __name__ == "__main__":
    main()
