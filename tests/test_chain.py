"""pradolab/xs/chain.py: only the wanted columns of a remote table are read, and they are the same as in the whole file."""
import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pradolab.xs import chain as C


def table(n=60_000):
    r = np.random.default_rng(0)
    return pa.table({"number": np.arange(n), "logs": [bytes(x) for x in r.integers(0, 256, (n, 100), dtype=np.uint8)],
                     "transaction_count": r.integers(0, 500, n), "size": r.integers(0, 10**6, n), "more": r.random(n),
                     "gas_used": pa.array([None if i % 7 == 0 else i for i in range(n)], pa.int64())})


def test_a_part_of_the_file_gives_the_columns_of_the_whole():
    t, f = table(), io.BytesIO()
    pq.write_table(t, f, row_group_size=20_000)
    body, asked = f.getvalue(), []

    def get(a, n):
        asked.append(n)
        assert 0 <= a and a + n <= len(body)
        return body[a:a + n]
    want = ("number", "transaction_count", "size", "gas_used")
    assert C.columns(get, len(body), want).equals(t.select(want))
    assert len(asked) < 10 and sum(asked) < len(body) / 3


def test_a_small_file_is_one_request():
    t, f, asked = table(100), io.BytesIO(), []
    pq.write_table(t, f)
    body = f.getvalue()
    assert C.columns(lambda a, n: asked.append(n) or body[a:a + n], len(body), ("size", "more")).equals(t.select(["size", "more"]))
    assert asked == [len(body)]


class Gate:
    downloaded = 0

    def check(self):
        pass

    def take(self, n):
        self.downloaded += n


def test_a_refusal_is_asked_again_and_a_wrong_address_is_not(monkeypatch):
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    says = iter([C.urllib.error.HTTPError("", 503, "", None, None), OSError(), "good"])

    def ask():
        x = next(says)
        if isinstance(x, Exception):
            raise x
        return x
    assert C.tries(ask, Gate()) == "good"
    says = iter([C.urllib.error.HTTPError("", 404, "", None, None), "never"])
    with pytest.raises(C.urllib.error.HTTPError):
        C.tries(ask, Gate())


def test_the_fees_are_stored_in_whole_files_and_only_once(tmp_path, monkeypatch):
    calls = []

    def rpc(asked, gate):
        calls.append(len(asked))
        return [612_500 if m == "getblockcount" else {c: p[0] for c in C.STATS} for m, p in asked]
    monkeypatch.setattr(C, "rpc", rpc)
    C.btc_fees(tmp_path, Gate())
    files = sorted((tmp_path / "chain" / "btc_fees").iterdir())
    assert [f.name for f in files] == ["610000.parquet", "611000.parquet"]
    assert pq.read_table(files[1])["totalfee"].to_pylist() == list(range(611_000, 612_000))
    n = len(calls)
    C.btc_fees(tmp_path, Gate())
    assert len(calls) == n + 1


def test_a_month_grows_by_the_days_it_lacks(tmp_path, monkeypatch):
    def day(d, seconds):
        n, at = np.arange(5)[::-1] + 100 * d, 1_767_225_600 + 86_400 * (d - 1) + np.arange(5)[::-1]
        t = {c: n for c in C.COLUMNS["btc"][1]} | {"timestamp": at if seconds else pa.array(at * 10**9, pa.timestamp("ns"))}
        f = io.BytesIO()
        pq.write_table(pa.table(t | {"difficulty": n * 0.5, "hash": ["x"] * 5}), f)
        return f.getvalue()
    there, asked = {f"date=2026-01-{d:02d}/f": day(d, d == 2) for d in (1, 2)}, []

    def listing(prefix, gate):
        return {k[5:15]: [(k, len(v), f"written {k[13:15]}")] for k, v in there.items()}

    def get(url, gate, a, n):
        key = C.urllib.parse.unquote(url[len(C.S3):])
        asked.append(key)
        return there[key][a:a + n]
    monkeypatch.setattr(C, "listing", listing), monkeypatch.setattr(C, "get", get)
    C.tables(tmp_path, "btc", Gate())
    path = tmp_path / "chain" / "btc" / "2026-01.parquet"
    assert len(asked) == 2 and pq.read_table(path)["timestamp"].to_pylist()[:2] == [1_767_225_600_000, 1_767_225_601_000]
    there["date=2026-01-03/f"] = day(3, False)
    C.tables(tmp_path, "btc", Gate())
    C.tables(tmp_path, "btc", Gate())
    t = pq.ParquetFile(path)
    assert len(asked) == 3 and t.num_row_groups == 3 and C.stored(path) == {f"2026-01-0{d}": f"written 0{d}" for d in (1, 2, 3)}
    assert t.read()["number"].to_pylist() == [100 * d + k for d in (1, 2, 3) for k in range(5)]
    assert t.read_row_group(1)["timestamp"].to_pylist()[0] == 1_767_225_600_000 + 86_400_000


def test_days_add_up_and_a_missing_block_is_told(tmp_path):
    def month(name, numbers, day):
        t = pa.table({"number": numbers, "timestamp": np.asarray(day) * 86_400_000 + 5, "transaction_count": np.full(len(numbers), 3),
                      "gas_used": np.full(len(numbers), 10), "gas_limit": np.full(len(numbers), 40), "base_fee_per_gas": pa.array([None] + [2] * (len(numbers) - 1), pa.int64())})
        (tmp_path / "chain" / "eth").mkdir(parents=True, exist_ok=True)
        pq.write_table(t, tmp_path / "chain" / "eth" / f"{name}.parquet", row_group_size=2)
    month("2020-01", np.arange(5), [1, 1, 2, 2, 2])
    month("2020-02", np.arange(5, 8), [2, 3, 3])  # a day in two files
    x = C.days(tmp_path, "eth")
    assert x["day"].tolist() == [1, 2, 3] and x["blocks"].tolist() == [2, 4, 2] and x["txs"].tolist() == [6, 12, 6]
    assert x["used"].tolist() == [20, 40, 20] and x["burned"].tolist() == [20, 60, 40]
    assert {k: v.tolist() for k, v in C.days(tmp_path, "eth").items()} == {k: v.tolist() for k, v in x.items()}  # as kept
    month("2020-02", np.array([5, 7]), [2, 3])
    with pytest.raises(ValueError, match="missing"):
        C.days(tmp_path, "eth")
