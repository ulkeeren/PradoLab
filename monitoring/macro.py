"""Macro announcements (TG-54) as dashboard markers: pradolab_macro_event{kind, title} = 1 at each announcement.

The log tail exports an announcement for 5 minutes from its time. Past ones reach Prometheus as blocks: history.py
puts those of its log period in the history file (the Pi), and monitoring/windows/start.ps1 loads the ones since its
last start on this PC:

    python -m monitoring.macro --root E:/tgdata --after <epoch s> --out pradolab-macro.om

Labels carry no values, so an update of the events (a decision's rate, a release's period) keeps the same series.
"""
import argparse
import time

FAM = "pradolab_macro_event"
SPAN_S = 300
LABELS = 'job="gofeed-log",instance="pc"'  # the log tail's scrape labels: imported and live markers are one series
HELP = f"# HELP {FAM} a macro announcement (TG-54): 1 at its time\n# TYPE {FAM} gauge\n"


def announcements(rows) -> list[tuple[float, str, str]]:
    """[(epoch s, kind, title)], one per kind and time, in time order. Titles lose the values and the data's period
    ("CPI m/m (Nov 2026)" -> "CPI m/m"). A BoJ time is a guess until the meeting has ended, so it waits for the result."""
    out = {}
    for r in rows:
        if not r["exact"] and r["actual"] is None:
            continue
        titles = out.setdefault((r["ts"], r["kind"]), [])
        t = r["title"].split(":")[0].split(" (")[0]
        if t not in titles:
            titles.append(t)
    return [(ts / 1000, k, "; ".join(t)) for (ts, k), t in sorted(out.items())]


def load(root: str) -> list[tuple[float, str, str]]:
    from pradolab.macro import store  # pyarrow: only on the PC, where the events are
    return announcements(store.load(root))


def _labels(kind: str, title: str) -> str:
    esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'kind="{esc(kind)}",title="{esc(title)}"'


def openmetrics(anns, labels: str = LABELS) -> str:
    """One sample per announcement at its time; Prometheus's 5-minute lookback draws it as a 5-minute marker."""
    return HELP + "".join(f"{FAM}{{{labels},{_labels(k, t)}}} 1 {ts:.3f}\n" for ts, k, t in anns)


class Live:
    """For the log tail: the newest events snapshot, read again when a newer one appears."""

    def __init__(self, root: str):
        self.root, self.path, self.anns = root, None, []

    def poll(self):
        from pradolab.macro import store
        p = store.latest_path(self.root, "events")
        if p != self.path:
            self.path, self.anns = p, (announcements(store.load(self.root)) if p else [])

    def render(self, now: float | None = None) -> str:
        now = time.time() if now is None else now
        return HELP + "".join(f"{FAM}{{{_labels(k, t)}}} 1\n" for ts, k, t in self.anns if ts <= now < ts + SPAN_S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="E:/tgdata")
    ap.add_argument("--before", type=float, default=time.time(), help="epoch seconds; later announcements are left out")
    # shortcut: the first load goes back 90 days, not to 2020: every day with an announcement becomes a small block
    ap.add_argument("--after", type=float, help="epoch seconds; default: 90 days before --before")
    ap.add_argument("--out", required=True, help="OpenMetrics file; not written when there is nothing to load")
    a = ap.parse_args()
    after = a.before - 90 * 86400 if a.after is None else a.after
    anns = [x for x in load(a.root) if after < x[0] <= a.before]
    if anns:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(openmetrics(anns) + "# EOF\n")
    print(f"{len(anns)} announcements")


if __name__ == "__main__":
    main()
