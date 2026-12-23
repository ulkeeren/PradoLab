"""Open interest and long/short ratios (pradolab/record/metrics.py): parsing, duplicates, and fetching only what is missing."""
import math
import zipfile

import pyarrow.parquet as pq

from pradolab.record import metrics

HEAD = "create_time,symbol," + ",".join(metrics.COLUMNS)


def test_days_are_parsed_deduplicated_and_fetched_once(tmp_path):
    days = {"2026-01-01": ["2026-01-01 00:00:00,BTCUSDT,10,1000,2,1.5,3,0.5"] * 2
            + ["2026-01-01 00:05:00,BTCUSDT,11,1100,,1.6,3,0.6"],
            "2026-01-02": ["2026-01-02 00:00:00,BTCUSDT,12,1200,2,1.7,3,0.7"]}
    listed, fetched = ["2026-01-01"], []

    def list_keys(prefix, gate):
        return [(f"{prefix}BTCUSDT-metrics-{d}.zip{end}", 1) for d in listed for end in ("", ".CHECKSUM")]

    def fetch(url, dest, gate):
        day = url[-14:-4]
        fetched.append(day)
        with zipfile.ZipFile(dest, "w") as z:
            z.writestr("x.csv", "\n".join([HEAD, *days[day]]))
        return True

    run = lambda: metrics.update(tmp_path, ["BTCUSDT"], None, fetch, list_keys)  # noqa: E731
    assert run() == {"BTCUSDT": 2}
    listed.append("2026-01-02")
    assert run() == {"BTCUSDT": 3} and run() == {} and fetched == ["2026-01-01", "2026-01-02"]
    t = pq.read_table(metrics.path(tmp_path, "BTCUSDT")).to_pydict()
    assert t["ts"] == [1767225600000, 1767225900000, 1767312000000] and t["top_positions"] == [1.5, 1.6, 1.7]
    assert math.isnan(t["top_accounts"][1]) and t["oi"] == [10, 11, 12]
    assert not any((tmp_path / "meta" / "metrics-tmp").iterdir())
