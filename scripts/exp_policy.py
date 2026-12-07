"""LRU vs S3-FIFO in EmbedServe's C++ hot tier, end to end over RocksDB.

Both stores are open at once (INT8 rows, same hot capacity) and see the same
validation requests in the same order. Each is warmed on the first rows, then
timed in alternating windows so OS-cache and thermal drift hit both alike:
single-request lookups (p50/p99 latency) and 256-row batches (throughput).
Reports the hot-tier hit rate and cold fetches per request for each.

Run after scripts/prepare_data.py and scripts/train.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from embedserve.data import CriteoArrays
from embedserve.evaluation import load_checkpoint
from embedserve.serving import TwoTierStore

POLICIES = {"lru": "cpp", "s3fifo": "cpp_s3fifo"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed/valid.npz"))
    p.add_argument("--model", type=Path, default=Path("data/model/dlrm.pt"))
    p.add_argument("--fractions", nargs="+", type=float, default=[0.01, 0.05])
    p.add_argument("--warmup", type=int, default=50_000)
    p.add_argument("--single", type=int, default=20_000, help="single requests per window")
    p.add_argument("--batches", type=int, default=200, help="256-row batches per window")
    p.add_argument("--windows", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("experiments/results/policy.json"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    _, tables = load_checkpoint(args.model)
    ids = CriteoArrays.load(args.data).sparse
    rows = sum(len(t) for t in tables)
    report = {"table_rows": rows, "runs": {}}
    for frac in args.fractions:
        cap = round(frac * rows)
        stores = {k: TwoTierStore(tables, cap, args.out.parent / "tmp-db", b, "int8") for k, b in POLICIES.items()}
        try:
            for s in stores.values():
                for r in range(0, args.warmup, 256):
                    s.lookup(ids[r : r + 256])
                s.manager.reset_stats()
            res = {k: {"lat": [], "req_s": [], "hits": 0, "misses": 0, "requests": 0} for k in stores}
            pos = args.warmup
            for _ in range(args.windows):
                single = ids[pos : pos + args.single]
                pos += args.single
                batch = ids[pos : pos + 256 * args.batches]
                pos += 256 * args.batches
                for k, s in stores.items():
                    m = s.manager
                    h0, m0 = m.hits, m.misses
                    for r in range(len(single)):
                        t = time.perf_counter_ns()
                        s.lookup(single[r : r + 1])
                        res[k]["lat"].append(time.perf_counter_ns() - t)
                    t = time.perf_counter()
                    for b in range(0, len(batch), 256):
                        s.lookup(batch[b : b + 256])
                    res[k]["req_s"].append(len(batch) / (time.perf_counter() - t))
                    res[k]["hits"] += m.hits - h0
                    res[k]["misses"] += m.misses - m0
                    res[k]["requests"] += len(single) + len(batch)
        finally:
            for s in stores.values():
                s.close()
        out = {}
        for k, r in res.items():
            lat = np.asarray(r["lat"]) / 1e3
            out[k] = {"capacity": cap, "hit_rate": r["hits"] / (r["hits"] + r["misses"]),
                      "cold_fetches_per_request": r["misses"] / r["requests"],
                      "single_p50_us": float(np.percentile(lat, 50)), "single_p99_us": float(np.percentile(lat, 99)),
                      "single_mean_us": float(lat.mean()), "batch256_req_s": r["req_s"]}
        report["runs"][str(frac)] = out
        print(frac, json.dumps(out, indent=1), flush=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
