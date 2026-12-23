"""Recording metadata. Thresholds are saved with the data so a replay uses the exact ones the live run used."""
import dataclasses
import json
import os
import time


def save_thresholds(root, exchange: str, thresholds: dict) -> str:
    d = os.path.join(root, "meta", f"exchange={exchange}")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"thresholds-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({s: dataclasses.asdict(t) for s, t in thresholds.items()}, f)
    return path


def log_universe_change(root, exchange: str, added: list, removed: list) -> None:
    """Append-only history of symbol listings/delistings seen by the recorder (itself useful data)."""
    d = os.path.join(root, "meta", f"exchange={exchange}")
    os.makedirs(d, exist_ok=True)
    line = json.dumps({"ts": int(time.time() * 1000), "added": sorted(added), "removed": sorted(removed)})
    with open(os.path.join(d, "universe-changes.jsonl"), "a", encoding="utf-8") as f:
        f.write(line + "\n")
