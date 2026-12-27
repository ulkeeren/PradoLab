"""One training table for a trial in Google Colab (TG-89): the rows of sampled.py's direction model, 30 large coins, dollar bars.

    python -m research.colab_trial E:\\tgdata [out.parquet]

colab_trial.ipynb trains on it, there and here, to compare time and result. A speed test: 30 coins and part of the years, so
its score says nothing yet about TG-85."""
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pradolab.record.backfill import background
from pradolab.record.store import atomic_write
from pradolab.xs import dollar, sampled

COINS, START = 30, "2022-06"


class World(sampled.World):
    def chunks(self, names):  # from START on: the bars of earlier months may still be in the making
        n = 10
        for i in range(0, len(names), n):
            yield from sorted(dollar.load(self.root, names[i:i + n], start=int(np.datetime64(START, "ms").astype(np.int64))).items())


def main(root: str, out: str):
    background()
    last = max(f for f in os.listdir(os.path.dirname(dollar.out_path(root, dollar.HISTORY, "x"))) if f.endswith(".parquet"))
    old = dollar.names(root, dollar.HISTORY, START)
    usd = pq.read_table(dollar.out_path(root, dollar.HISTORY, last[:7]), columns=["symbol", "usd"]).group_by("symbol").aggregate([("usd", "sum")])
    size = dict(zip(usd["symbol"].to_pylist(), usd["usd_sum"].to_pylist()))
    coins = sorted(sorted(old & size.keys(), key=size.get)[-COINS:])
    world = World(root, coins)
    rows = sampled.Rows(world, "dollar")
    k = np.flatnonzero(rows.ok)
    t = {"symbol": pa.DictionaryArray.from_arrays(rows.j[k].astype(np.int32), world.names),
         "at": rows.at[k], "end": rows.end[k], "up": rows.y[k].astype(np.int8), "weight": rows.w[k].astype(np.float32)}
    X = rows.X[k]
    t |= {n: X[:, i] for i, n in enumerate(rows.names)}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    atomic_write(out, lambda f: pq.write_table(pa.table(t), f, compression="zstd", use_dictionary=["symbol", "up"], use_byte_stream_split=list(rows.names)))
    print(f"{len(k):,} rows, {len(rows.names)} inputs, {len(world.names)} coins, {os.path.getsize(out) / 1e6:.0f} MB: {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(sys.argv[1], "colab", "dollar-bars-30-coins.parquet"))
