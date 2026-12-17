import gzip
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from monitoring import history, logs, logtail

GO = ("2026/12/13 17:31:33.295682 623 msg/s | feed lag p50=459ms p99=2141ms | queue=7 | recorded=136033687 failed=0 "
      "gaps=472 reconnects=8 bad=0 | shards 8/8 | msg/s/p99ms per shard: 79/2292 152/1711")
PY = ("2026-10-20 00:00:00,441 INFO    tgbot: 453 msg/s | feed lag p50=-1633ms p99=-1481ms | backlog=[0, 2, 0, 1] | "
      "bars=106097 gaps=5 reconnects=3 | sink written=106097 dropped=0")
DROP = "2026/12/11 14:16:57.676947 shard 3 dropped: websocket: close 1006 (abnormal closure): unexpected EOF"


def test_status_lines():
    s = logs.status(GO)
    assert (s["rate"], s["p50"], s["p99"], s["queue"]) == (623, 459, 2141, 7)
    assert (s["gaps"], s["reconnects"], s["recorded"]) == (472, 8, 136033687)
    assert s["per"] == [(79, 2292), (152, 1711)]
    p = logs.status(PY)  # negative lag: the Python recorder's clock correction was off; the line still counts
    assert (p["p50"], p["p99"], p["queue"], p["recorded"]) == (-1633, -1481, 3, 106097) and "per" not in p
    assert logs.drop(DROP)[1] == "3"
    assert logs.status(DROP) is None and logs.drop(GO) is None


def test_history_openmetrics(tmp_path):
    (tmp_path / "tgbot-A-1.log").write_text("\n".join([DROP, GO, GO.replace("17:31:33", "17:31:43"), PY]) + "\n")
    series = history.collect(str(tmp_path), before=time.time())
    assert series["gofeed_lag_p99_ms", "1"] == [(logs.status(GO)["t"], 1711.0), (logs.status(GO)["t"] + 10, 1711.0)]
    assert [v for _, v in series["gofeed_shard_reconnects", "3"]] == [1, 1]
    assert len(series["gofeed_msgs_per_s", "all"]) == 3
    out = tmp_path / "h.om.gz"
    history.write_openmetrics(series, str(out))
    text = gzip.open(out, "rt").read()
    assert text.endswith("# EOF\n")
    assert "# TYPE gofeed_gaps counter\n" in text and 'gofeed_gaps_total{job="gofeed-log",instance="pc"} 472 ' in text
    # every family's samples sit together, after its TYPE line
    fams = [l.split()[2] for l in text.splitlines() if l.startswith("# TYPE")]
    assert len(fams) == len(set(fams))


def test_logtail(tmp_path):
    now = time.strftime("%Y/%m/%d %H:%M:%S.000000")
    log = tmp_path / "tgbot-A-2.log"
    log.write_text(DROP + "\n" + GO.replace("2026/12/13 17:31:33.295682", now) + "\n" + "2026/12/13 17:31:4")
    tail = logtail.Tail(str(tmp_path))
    tail.poll()
    text = tail.render()
    assert 'gofeed_lag_p99_ms{shard="1"} 1711' in text and 'gofeed_shard_reconnects_total{shard="3"} 1' in text
    assert "gofeed_queue 7" in text
    old = tmp_path / "tgbot-A-3.log"  # a stale recorder: no values, so Prometheus shows a gap
    old.write_text(GO + "\n")
    os.utime(old, (time.time() + 5, time.time() + 5))
    tail.poll()
    assert "gofeed_msgs_per_s" not in tail.render() and "gofeed_log_age_seconds" in tail.render()


def test_listen_address():
    assert all(map(logtail.local, ["127.0.0.1", "localhost", "::1", "192.168.1.2", "10.0.0.5"]))
    assert not any(map(logtail.local, ["0.0.0.0", "::", "8.8.8.8", "", "pc"]))


def test_watchdog():
    """Pings the check while Prometheus shows msg/s from the PC; /fail when it does not or Prometheus is down."""
    state = {"result": [], "pings": []}

    class Fake(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/api/v1/query"):
                body = json.dumps({"status": "success", "data": {"result": state["result"]}}).encode()
            else:
                state["pings"].append(self.path)
                body = b"OK"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"

    def run(prom):
        env = dict(os.environ, HEALTHCHECKS_URL=base + "/ping/abc/", PROMETHEUS_URL=prom)
        subprocess.run([sys.executable, "-I", "monitoring/pi/watchdog.py"], env=env, check=True, capture_output=True)
        return state["pings"][-1]

    try:
        state["result"] = [{"metric": {}, "value": [0, "612"]}]
        assert run(base) == "/ping/abc"
        state["result"] = []
        assert run(base) == "/ping/abc/fail"
        assert run("http://127.0.0.1:1") == "/ping/abc/fail"  # nothing listens there
    finally:
        srv.shutdown()


def test_netprobe(tmp_path):
    csv = tmp_path / "netprobe.csv"
    head = "time,ms_192.168.1.1,ms_1.1.1.1,resent,received\n"
    csv.write_text(head + "2026-12-13 21:00:00,0,56,100,5000\n")
    p = logtail.Netprobe(str(csv))
    p.poll()  # starts at the end: the old row is not counted
    with open(csv, "a") as f:
        f.write("2026-12-13 21:00:01,1,-1,101,5100\n2026-12-13 21:00:02,0,80,102,5200\n2026-12-13 21:00:0")
    p.poll()
    text = p.render()
    assert 'netprobe_ping_ms{target="1.1.1.1"} 80' in text and 'netprobe_ping_ms{target="192.168.1.1"} 1' in text
    assert 'netprobe_ping_timeouts_total{target="1.1.1.1"} 1' in text
    assert "netprobe_tcp_segments_received_total 5200\n" in text and "netprobe_tcp_segments_resent_total 102\n" in text
    assert "netprobe_ping_ms{" not in p.render()  # the peak restarts with each scrape
    csv.write_text(head + "2026-12-14 09:00:00,0,-1,1,10\n")  # netprobe started again: a shorter file
    p.poll()
    assert 'netprobe_ping_timeouts_total{target="1.1.1.1"} 2' in p.render()


def test_counters_keep_precision():
    s = logs.status(GO.replace("recorded=136033687", "recorded=136033687123"))
    t = logtail.Tail(".")
    t.last = dict(s, t=time.time())
    assert "gofeed_recorded_total 136033687123\n" in t.render()


def test_macro_markers(tmp_path):
    from monitoring import macro
    row = lambda kind, title, ts, exact=True, actual=1.0: {"kind": kind, "title": title, "ts": ts, "exact": exact,
                                                            "actual": actual}
    t = 1_797_000_000_000
    rows = [row("CPI", "CPI m/m (Nov 2026)", t), row("CPI", "Core CPI m/m (Nov 2026)", t),
            row("FOMC", 'FOMC rate decision: 4-4.25% "x"', t + 3600_000),
            row("BOJ", "BoJ rate decision", t, exact=False, actual=None)]  # a guessed time: left out until the result
    anns = macro.announcements(rows)
    assert anns == [(t / 1000, "CPI", "CPI m/m; Core CPI m/m"), (t / 1000 + 3600, "FOMC", "FOMC rate decision")]
    live = macro.Live(str(tmp_path))
    live.anns = anns
    assert 'pradolab_macro_event{kind="CPI",title="CPI m/m; Core CPI m/m"} 1\n' in live.render(t / 1000 + 299)
    assert "{" not in live.render(t / 1000 + 300) and "{" not in live.render(t / 1000 - 1)
    empty = macro.Live(str(tmp_path))
    empty.poll()  # no snapshot under the root: nothing to show
    assert empty.anns == [] and empty.render(t / 1000) == macro.HELP
    om = macro.openmetrics([(1.5, "TCMB", 'a "b" \\ c')])
    assert 'pradolab_macro_event{job="gofeed-log",instance="pc",kind="TCMB",title="a \\"b\\" \\\\ c"} 1 1.500\n' in om
    out = tmp_path / "h.om"
    history.write_openmetrics({}, str(out), om)
    assert out.read_text().endswith(om + "# EOF\n")
