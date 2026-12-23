"""Live metrics from the running recorder's log, for Prometheus (TG-48).

    python -m monitoring.logtail --logs E:/tgdata/logs --addr 192.168.1.2:9102   # this PC's LAN address

The production recorder has no /metrics endpoint until a gofeed built with --metrics-addr goes live, so this reads its
newest log file instead: the last status line (every 10 s) and the "shard N dropped" lines, under the same metric
names the history import uses (job "gofeed-log"). A status line older than 60 s is not exported: a silent recorder
shows as a gap, not as frozen values. It also follows research/netprobe.ps1's CSV (pings, TCP counters) if present.
"""
import argparse
import glob
import ipaddress
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from monitoring import macro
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
        out.append(f'gofeed_msgs_per_s{{shard="all"}} {s["rate"]:.15g}\n')
        out += [f'gofeed_msgs_per_s{{shard="{i}"}} {r:.15g}\n' for i, (r, _) in enumerate(per)]
        fam("gofeed_lag_p50_ms", "gauge", "feed lag p50, ms")
        out.append(f'gofeed_lag_p50_ms{{shard="all"}} {s["p50"]:.15g}\n')
        fam("gofeed_lag_p99_ms", "gauge", "feed lag p99, ms")
        out.append(f'gofeed_lag_p99_ms{{shard="all"}} {s["p99"]:.15g}\n')
        out += [f'gofeed_lag_p99_ms{{shard="{i}"}} {p:.15g}\n' for i, (_, p) in enumerate(per)]
        fam("gofeed_queue", "gauge", "trades waiting for the WAL writer")
        out.append(f'gofeed_queue {s["queue"]:.15g}\n')
        for k in ("gaps", "reconnects", "recorded"):
            if k in s:
                fam(f"gofeed_{k}_total", "counter", f"{k} of the recorder process")
                out.append(f"gofeed_{k}_total {s[k]:.15g}\n")
        return "".join(out)


class Netprobe:
    """research/netprobe.ps1's CSV, a row a second: ping ms per target (-1: no answer) and this PC's TCP segment
    counters. Exports the highest ping since the last scrape, unanswered pings, and the counters while it is written."""

    def __init__(self, path: str):
        self.path, self.pos, self.cols, self.last, self.seen = path, None, [], None, 0.0
        self.peak, self.timeouts = {}, {}

    def poll(self):
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return
        if self.pos is None or size < self.pos:  # first poll: from now on; a shorter file: netprobe started again
            with open(self.path, "rb") as f:
                self.cols = f.readline().decode().strip().split(",")
            self.timeouts = {c[3:]: self.timeouts.get(c[3:], 0) for c in self.cols if c.startswith("ms_")}
            self.pos = size if self.pos is None else 0
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        end = data.rfind(b"\n") + 1
        self.pos += end
        for line in data[:end].decode("utf-8", "replace").splitlines():
            try:
                row = {c: float(v) for c, v in zip(self.cols[1:], line.split(",")[1:], strict=True)}
            except ValueError:  # the header of a new file, or a torn line
                continue
            for c, v in row.items():
                if c.startswith("ms_") and v < 0:
                    self.timeouts[c[3:]] += 1
                elif c.startswith("ms_"):
                    self.peak[c[3:]] = max(self.peak.get(c[3:], 0.0), v)
            self.last, self.seen = row, time.time()

    def render(self) -> str:
        peak, self.peak = self.peak, {}
        out = ["# HELP netprobe_ping_ms highest ping since the last scrape\n# TYPE netprobe_ping_ms gauge\n"]
        out += [f'netprobe_ping_ms{{target="{t}"}} {v:.15g}\n' for t, v in sorted(peak.items())]
        out.append("# HELP netprobe_ping_timeouts_total pings without an answer\n# TYPE netprobe_ping_timeouts_total counter\n")
        out += [f'netprobe_ping_timeouts_total{{target="{t}"}} {n}\n' for t, n in sorted(self.timeouts.items())]
        if self.last and time.time() - self.seen < STALE_S:
            for k in ("resent", "received"):
                if k in self.last:
                    out.append(f"# HELP netprobe_tcp_segments_{k}_total TCP segments {k} by this PC, all connections\n"
                               f"# TYPE netprobe_tcp_segments_{k}_total counter\n"
                               f"netprobe_tcp_segments_{k}_total {self.last[k]:.15g}\n")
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
    ap.add_argument("--netprobe", default="E:/tgdata/logs/netprobe.csv", help="research/netprobe.ps1's CSV, if present")
    ap.add_argument("--macro-root", default="E:/tgdata", help="TG-54 announcements under <root>/macro become markers")
    a = ap.parse_args()
    host, port = a.addr.rsplit(":", 1)
    if not local(host):
        raise SystemExit("--addr must be a loopback or private LAN address, e.g. 192.168.1.2:9102")
    tail, probe, events, lock = Tail(a.logs), Netprobe(a.netprobe), macro.Live(a.macro_root), threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/metrics":
                self.send_error(404)
                return
            with lock:
                for src in (tail, probe, events):
                    try:
                        src.poll()
                    except (OSError, ValueError, ImportError):  # a file is being rotated, or no pyarrow: answer with what we have
                        pass
                body = (tail.render() + probe.render() + events.render()).encode()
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
