r"""What the blocks of Bitcoin, Ethereum and BNB Chain say, for the models of TG-87: transactions, gas, block sizes, fees.

    python -m pradolab.xs.chain --root E:\tgdata [--rate-mbit 10]     goes on: a file that is there is left alone

ROOT/chain/<table>/<day>.parquet (btc, eth, bnb) and ROOT/chain/btc_fees/<first height>.parquet, one row per block.
- btc, eth, bnb: the block tables of AWS' public blockchain data (registry.opendata.aws/aws-public-blockchain). Only COLUMNS are
  fetched, by range requests: 4.8 GB since 2020 instead of 184.
- btc_fees: `getblockstats` of PublicNode's node (publicnode.com/terms: scripts allowed, the data not resold). AWS' table has no fees.
- AWS writes files again, for BNB often months later: the file keeps AWS' own time as "written" in its metadata, and what stood
  there on the day itself is not known.
- Facts of a day are there about 0.5 h (BTC) to 4 h (ETH, BNB) after it ended (UTC), measured on 26 December 2026.
It runs at idle priority with small windows, and pauses while the recorder struggles.
"""
import argparse
import datetime as dt
import http.client
import io
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

from ..control import background
from ..record import backfill as F
from ..record.store import atomic_write

log = logging.getLogger("pradolab.chain")

S3 = "https://aws-public-blockchain.s3.us-east-2.amazonaws.com/"
NODE = "https://bitcoin-rpc.publicnode.com/"
SINCE, FIRST_BLOCK = "2020-01-01", 610_691  # the first block of 2020
COLUMNS = {"btc": ("v1.0/btc/blocks/", ("number", "timestamp", "transaction_count", "size", "weight", "difficulty")),
           "eth": ("v1.0/eth/blocks/", ("number", "timestamp", "transaction_count", "size", "gas_used", "gas_limit", "base_fee_per_gas", "difficulty")),
           "bnb": ("v1.1/bnb/blocks/", ("number", "timestamp", "transaction_count", "size", "gas_used", "gas_limit", "base_fee_per_gas", "blob_gas_used"))}
STATS = ("height", "time", "txs", "totalfee", "subsidy", "total_out")
HOLE = 64 << 10  # ranges closer than this are one request
BLOCKS, CALL = 1000, 50  # of a btc_fees file; of one request


def tries(ask, gate, n: int = 8):
    """ask(), again after a refusal or a broken connection."""
    for k in range(n):
        gate.check()
        try:
            return ask()
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code not in (408, 429) or k == n - 1:
                raise
        except (OSError, http.client.HTTPException, ValueError):
            if k == n - 1:
                raise
        time.sleep(min(60, 2**k))


def get(url: str, gate, a: int = 0, n: int = 0) -> bytes:
    """The body, or `n` bytes of it from `a` on."""
    def ask():
        head = {**F.UA, **({"Range": f"bytes={a}-{a + n - 1}"} if n else {})}
        with F.OPENER(urllib.request.Request(url, headers=head), timeout=60) as r:
            body = r.read()
        if n and len(body) != n:
            raise http.client.IncompleteRead(body, n - len(body))
        gate.take(len(body))
        return body
    return tries(ask, gate)


class Pieces(io.RawIOBase):
    """A file of `size` bytes of which only what `fetch` brought is there."""

    def __init__(self, get, size: int):
        self.get, self.size, self.at, self.have = get, size, 0, {}

    def fetch(self, a: int, n: int):
        self.have[a] = self.get(a, n)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def read(self, n=-1):
        n = self.size - self.at if n is None or n < 0 else min(n, self.size - self.at)
        for a, body in self.have.items():
            if a <= self.at and self.at + n <= a + len(body):
                self.at += n
                return body[self.at - n - a:self.at - a]
        self.fetch(self.at, n)
        return self.read(n)


def ranges(meta, columns) -> list[list[int]]:
    """[start, bytes] of the columns in the file, those with a small hole between them as one."""
    out = []
    for g in range(meta.num_row_groups):
        for c in map(meta.row_group(g).column, range(meta.num_columns)):
            if c.path_in_schema in columns:
                a = min(x for x in (c.dictionary_page_offset, c.data_page_offset) if x)
                out.append([a, c.total_compressed_size])
    out.sort()
    joined = out[:1]
    for a, n in out[1:]:
        last = joined[-1]
        if a - sum(last) <= HOLE:
            last[1] = max(last[1], a + n - last[0])
        else:
            joined.append([a, n])
    return joined


def columns(get, size: int, want) -> pa.Table:
    f = Pieces(get, size)
    end = max(0, size - HOLE)
    f.fetch(end, size - end)  # the footer, mostly whole
    meta = pq.read_metadata(pa.PythonFile(f, "r"))
    for a, n in ranges(meta, want):
        if a < end:
            f.fetch(a, n)
    return pq.ParquetFile(pa.PythonFile(f, "r"), metadata=meta).read(columns=list(want))


def listing(prefix: str, gate) -> dict[str, list[tuple[str, int, str]]]:
    """{day: [(key, bytes, written)]} from SINCE to yesterday."""
    days, token, today = {}, "", dt.datetime.now(dt.timezone.utc).date().isoformat()
    while token is not None:
        q = {"list-type": "2", "prefix": prefix, "start-after": f"{prefix}date={SINCE}", **({"continuation-token": token} if token else {})}
        x = get(S3 + "?" + urllib.parse.urlencode(q), gate).decode()
        for key, written, size in re.findall(r"<Key>([^<]+)</Key><LastModified>([^<]+)</LastModified>.*?<Size>(\d+)</Size>", x):
            if int(size) and SINCE <= (day := key.split("date=")[1][:10]) < today:
                days.setdefault(day, []).append((key, int(size), written))
        more = re.search(r"<NextContinuationToken>([^<]+)<", x)
        token = more and more[1]
    return days


def save(path: str, t: pa.Table):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write(path, lambda f: pq.write_table(t, f, compression="zstd"))


def tables(root, name: str, gate, workers: int = 8):
    prefix, want = COLUMNS[name]
    days = listing(prefix, gate)
    path = lambda day: os.path.join(root, "chain", name, f"{day}.parquet")  # noqa: E731
    todo = [d for d in sorted(days, reverse=True) if not os.path.exists(path(d))]
    log.info("%s: %d days, %d to fetch", name, len(days), len(todo))

    def one(day):
        parts = [columns(lambda a, n, url=S3 + urllib.parse.quote(key): get(url, gate, a, n), size, want) for key, size, _ in days[day]]
        t = pa.concat_tables(parts, promote_options="permissive").sort_by("number")
        save(path(day), t.replace_schema_metadata({"written": " ".join(w for *_, w in days[day])}))
        return day
    with ThreadPoolExecutor(workers) as pool:
        for i, day in enumerate(pool.map(one, todo), 1):
            if i % 100 == 0 or i == len(todo):
                log.info("%s: %d of %d days, back to %s, %.2f GB so far", name, i, len(todo), day, gate.downloaded / 1e9)


local = threading.local()


def rpc(calls: list, gate) -> list:
    """Answers to [(method, params)], in order."""
    body = json.dumps([{"jsonrpc": "1.0", "id": i, "method": m, "params": p} for i, (m, p) in enumerate(calls)])

    def ask():
        conn = local.__dict__.pop("conn", None) or F._Conn(urllib.parse.urlsplit(NODE).netloc, timeout=60)
        conn.request("POST", "/", body, {**F.UA, "Content-Type": "application/json"})
        r = conn.getresponse()
        text = r.read()
        gate.take(len(text))
        if r.status != 200:
            raise urllib.error.HTTPError(NODE, r.status, r.reason, r.headers, None)
        local.conn = conn  # reusable once read to the end
        out = {x["id"]: x["result"] for x in json.loads(text) if x.get("result") is not None}
        if len(out) != len(calls):
            raise ValueError(f"{len(calls) - len(out)} calls without an answer")
        return [out[i] for i in range(len(calls))]
    return tries(ask, gate)


def btc_fees(root, gate, workers: int = 2):
    end = (rpc([("getblockcount", [])], gate)[0] - 6) // BLOCKS * BLOCKS  # complete files, no block that may still be replaced
    path = lambda a: os.path.join(root, "chain", "btc_fees", f"{a}.parquet")  # noqa: E731
    todo = [a for a in range(end - BLOCKS, FIRST_BLOCK - BLOCKS, -BLOCKS) if not os.path.exists(path(a))]
    log.info("btc_fees: %d files of %d blocks to fetch", len(todo), BLOCKS)

    def one(a):
        rows = [x for k in range(a, a + BLOCKS, CALL) for x in rpc([("getblockstats", [h, list(STATS)]) for h in range(k, k + CALL)], gate)]
        assert [x["height"] for x in rows] == list(range(a, a + BLOCKS))
        save(path(a), pa.table({c: [x[c] for x in rows] for c in STATS}))
        return a
    with ThreadPoolExecutor(workers) as pool:
        for i, a in enumerate(pool.map(one, todo), 1):
            if i % 25 == 0 or i == len(todo):
                log.info("btc_fees: %d of %d files, back to block %d", i, len(todo), a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--rate-mbit", type=float, default=10)
    p.add_argument("--only", default="btc,eth,btc_fees,bnb")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    background()
    gate = F.Gate(a.root, F.Throttle(a.rate_mbit * 125_000, 2 * a.rate_mbit * 125_000), F.PauseRule(), F.meta_path(a.root, "chain.stop"), 60e9)
    for name in a.only.split(","):
        btc_fees(a.root, gate) if name == "btc_fees" else tables(a.root, name, gate)


if __name__ == "__main__":
    main()
