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
