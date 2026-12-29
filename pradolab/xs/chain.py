r"""What the blocks of Bitcoin, Ethereum and BNB Chain say, for the models of TG-87: transactions, gas, block sizes, fees.

    python -m pradolab.xs.chain --root E:\tgdata [--rate-mbit 10]     goes on: a day that is there is left alone

ROOT/chain/<table>/<month>.parquet (btc, eth, bnb), a row group per day, and ROOT/chain/btc_fees/<first height>.parquet; one row
per block, "timestamp" in UTC ms.
- btc, eth, bnb: the block tables of AWS' public blockchain data (registry.opendata.aws/aws-public-blockchain). Only COLUMNS are
  fetched, by range requests: 4.8 GB since 2020 instead of 184.
- btc_fees: `getblockstats` of PublicNode's node (publicnode.com/terms: scripts allowed, the data not resold). AWS' table has no fees.
- AWS writes files again, for BNB often months later: our file keeps AWS' own time for each day as "written" in its metadata, and
  what stood there on the day itself is not known.
- Facts of a day are there about 0.5 h (BTC) to 4 h (ETH, BNB) after it ended (UTC), measured on 26 December 2026.
It runs at idle priority with small windows, and pauses while the recorder struggles.
"""
import argparse
import datetime as dt
import glob
import http.client
import io
import itertools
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

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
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


def even(t: pa.Table) -> pa.Table:
    """The same types for every day and chain: whole numbers as int64, difficulty as a float, the time in ms."""
    at = t["timestamp"]
    at = at.cast(pa.timestamp("ms"), safe=False).cast(pa.int64()) if pa.types.is_timestamp(at.type) else pc.multiply(at.cast(pa.int64()), 1000)
    return pa.table({c: at if c == "timestamp" else t[c].cast(pa.float64() if c == "difficulty" else pa.int64()) for c in t.column_names}).sort_by("number")


def stored(path: str) -> dict[str, str]:
    """{day: when AWS wrote it} of a month's file."""
    return json.loads(pq.read_schema(path).metadata[b"written"]) if os.path.exists(path) else {}


def add(path: str, days: dict[str, str], tables):
    """Put the tables of `days` behind what the month has, one row group each, in that order."""
    old, days = None, stored(path) | days
    if os.path.exists(path):
        with open(path, "rb") as f:
            old = pq.ParquetFile(io.BytesIO(f.read()))  # from memory: Windows does not replace an open file

    def write(f):
        w = None
        for t in itertools.chain((old.read_row_group(g) for g in range(old.num_row_groups)) if old else (), tables):
            w = w or pq.ParquetWriter(f, t.schema.with_metadata({"written": json.dumps(days)}), compression="zstd")
            w.write_table(t, row_group_size=len(t))
        w.close()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write(path, write)


def tables(root, name: str, gate, workers: int = 8):
    prefix, want = COLUMNS[name]
    days, months = listing(prefix, gate), {}
    for d in sorted(days):
        months.setdefault(d[:7], []).append(d)

    def one(day):
        return even(pa.concat_tables([columns(lambda a, n, url=S3 + urllib.parse.quote(key): get(url, gate, a, n), size, want)
                                      for key, size, _ in days[day]], promote_options="permissive"))
    with ThreadPoolExecutor(workers) as pool:
        for month in sorted(months, reverse=True):
            path = os.path.join(root, "chain", name, f"{month}.parquet")
            new = [d for d in months[month] if d not in stored(path)]
            if new:
                add(path, {d: " ".join(w for *_, w in days[d]) for d in new}, pool.map(one, new))
                log.info("%s %s: %d days, %.2f GB so far", name, month, len(new), gate.downloaded / 1e9)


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
        t = pa.table({c: [x[c] for x in rows] for c in STATS})
        os.makedirs(os.path.dirname(path(a)), exist_ok=True)
        atomic_write(path(a), lambda f: pq.write_table(t, f, compression="zstd"))
        return a
    with ThreadPoolExecutor(workers) as pool:
        for i, a in enumerate(pool.map(one, todo), 1):
            if i % 25 == 0 or i == len(todo):
                log.info("btc_fees: %d of %d files, back to block %d", i, len(todo), a)


# --- a row per day -----------------------------------------------------------------------------------------------------

SUMS = {"txs": "transaction_count", "used": "gas_used", "room": "gas_limit", "bytes": "size", "work": "difficulty", "used_weight": "weight"}


def _month(path: str) -> list[dict]:
    """The sums of each UTC day of a file of blocks; "burned": base fee x gas, in 1e18ths of a coin (float)."""
    f, out = pq.ParquetFile(path), []
    fees = os.path.basename(os.path.dirname(path)) == "btc_fees"
    for g in range(f.num_row_groups):
        t = f.read_row_group(g)
        number = t["height" if fees else "number"].to_numpy()
        day = t["time"].to_numpy() // 86_400 if fees else t["timestamp"].to_numpy() // 86_400_000
        for d in np.unique(day):
            k = day == d
            row = {"day": int(d), "blocks": int(k.sum()), "first": int(number[k].min()), "last": int(number[k].max())}
            for name, c in {"fees": "totalfee", "subsidy": "subsidy", "moved": "total_out"}.items() if fees else SUMS.items():
                if c in t.column_names:
                    row[name] = float(np.nansum(t[c].to_numpy()[k].astype(float)))
            if "base_fee_per_gas" in t.column_names:
                row["burned"] = float(np.nansum(t["base_fee_per_gas"].to_numpy()[k].astype(float) * t["gas_used"].to_numpy()[k]))
            out.append(row)
    return out


def days(root, name: str, workers: int = 3) -> dict[str, np.ndarray]:
    """{column: a value per UTC day} of the blocks of `name`, kept in ROOT/chain/daily/<name>.json while the files are the same. A day or a
    block that is missing raises: a sum of half a day would look like a quiet day. The last day of btc_fees is cut (blocks come by the thousand)."""
    files = sorted(glob.glob(os.path.join(root, "chain", name, "*.parquet")))
    seen = [[os.path.basename(f), os.path.getsize(f)] for f in files]
    kept = os.path.join(root, "chain", "daily", f"{name}.json")
    if os.path.exists(kept):
        with open(kept, encoding="utf-8") as f:
            old = json.load(f)
        if old["files"] == seen:
            return {k: np.array(v) for k, v in old["days"].items()}
    with ThreadPoolExecutor(workers) as pool:
        parts = [r for rows in pool.map(_month, files) for r in rows]
    whole = {}
    for r in parts:  # a day can lie in two files
        x = whole.setdefault(r["day"], dict(r, blocks=0, **{k: 0.0 for k in r if k not in ("day", "blocks", "first", "last")}))
        x["first"], x["last"] = min(x["first"], r["first"]), max(x["last"], r["last"])
        for k in r:
            if k not in ("day", "first", "last"):
                x[k] += r[k]
    rows = [whole[d] for d in sorted(whole)]
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    if (np.diff(out["day"]) != 1).any() or out["blocks"].sum() != out["last"].max() - out["first"].min() + 1:
        raise ValueError(f"{name}: a day or a block is missing or there twice")
    if name == "btc_fees":
        out = {k: v[1:-1] for k, v in out.items()}
    os.makedirs(os.path.dirname(kept), exist_ok=True)
    atomic_write(kept, lambda f: f.write(json.dumps({"files": seen, "days": {k: v.tolist() for k, v in out.items()}}).encode()))
    return out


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
