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
