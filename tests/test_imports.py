import importlib
import json

import pytest

MODULES = [
    "tgbot.main", "tgbot.supervisor", "tgbot.ctl", "tgbot.control", "tgbot.refresh", "tgbot.feed",
    "tgbot.record.__main__", "tgbot.record.meta", "tgbot.record.vision", "tgbot.replay.__main__",
    "tgbot.backtest.__main__", "tgbot.backtest.market", "tgbot.record.futures", "tgbot.ui.__main__",
    "tgbot.ml.__main__", "tgbot.record.backfill", "tgbot.record.quality", "tgbot.paper.__main__", "tgbot.exec.__main__",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)


def test_universe_change_log_is_json_lines(tmp_path):
    from tgbot.record.meta import log_universe_change

    log_universe_change(tmp_path, "x", ["NEWUSDT"], [])
    log_universe_change(tmp_path, "x", [], ["OLDUSDT"])
    lines = (tmp_path / "meta" / "exchange=x" / "universe-changes.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["added"] for line in lines] == [["NEWUSDT"], []]
    assert json.loads(lines[1])["removed"] == ["OLDUSDT"]
