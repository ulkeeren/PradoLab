import importlib
import json

import pytest

MODULES = [
    "pradolab.main", "pradolab.supervisor", "pradolab.ctl", "pradolab.control", "pradolab.refresh", "pradolab.feed",
    "pradolab.record.__main__", "pradolab.record.meta", "pradolab.record.vision", "pradolab.replay.__main__",
    "pradolab.backtest.__main__", "pradolab.backtest.market", "pradolab.record.futures", "pradolab.ui.__main__",
    "pradolab.ml.__main__", "pradolab.record.backfill", "pradolab.record.quality", "pradolab.paper.__main__", "pradolab.exec.__main__",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)


def test_universe_change_log_is_json_lines(tmp_path):
    from pradolab.record.meta import log_universe_change

    log_universe_change(tmp_path, "x", ["NEWUSDT"], [])
    log_universe_change(tmp_path, "x", [], ["OLDUSDT"])
    lines = (tmp_path / "meta" / "exchange=x" / "universe-changes.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["added"] for line in lines] == [["NEWUSDT"], []]
    assert json.loads(lines[1])["removed"] == ["OLDUSDT"]
