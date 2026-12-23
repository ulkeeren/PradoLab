import asyncio
import json
import os
import time

from pradolab import main as tgmain
from pradolab.control import touch
from pradolab.feed import FeedShard
from pradolab.symbols import Thresholds


def test_new_listing_is_subscribed_and_stop_file_shuts_down_cleanly(tmp_path, monkeypatch):
    calls = {"n": 0}

    def fake_universe(*a, **k):
        calls["n"] += 1
        syms = ["AUSDT", "BUSDT"] + (["CUSDT"] if calls["n"] >= 2 else [])
        return {s: Thresholds(10, 10, 10) for s in syms}

    started = []

    async def fake_run(self):  # no network: just record which symbols each shard would subscribe to
        started.append(list(self.symbols))
        await asyncio.sleep(3600)

    monkeypatch.setattr(tgmain, "load_universe", fake_universe)
    monkeypatch.setattr(tgmain, "clock_offset_ms", lambda: 0.0)
    monkeypatch.setattr(FeedShard, "run", fake_run)
    args = tgmain.parse_args(["--record", str(tmp_path), "--refresh-min", "0.01", "--quiet-bars"])
    changes = tmp_path / "meta" / "exchange=binance_futures" / "universe-changes.jsonl"

    async def drive():
        task = asyncio.create_task(tgmain.amain(args))
        deadline = time.time() + 15
        while not changes.exists() and time.time() < deadline:
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.5)
        touch(os.path.join(tmp_path, "control", "stop"))
        return await asyncio.wait_for(task, 20)

    assert asyncio.run(drive()) == 0
    assert started == [["AUSDT", "BUSDT"], ["CUSDT"]]  # the new listing got its own connection
    line = json.loads(changes.read_text(encoding="utf-8").splitlines()[0])
    assert line["added"] == ["CUSDT"] and line["removed"] == []
    snapshots = sorted((tmp_path / "meta" / "exchange=binance_futures").glob("thresholds-*.json"))
    assert "CUSDT" in json.loads(snapshots[-1].read_text(encoding="utf-8"))
    assert not list((tmp_path / "control").glob("status-*.json"))  # heartbeat removed on graceful exit
