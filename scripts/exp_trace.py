"""Experiment B: eviction policies against Belady on time-ordered Criteo 1TB click logs.

Reads data/clicklogs/<day>_p<i>.parquet (parts of criteo/CriteoClickLogs, kept in
file order), builds one embedding-lookup trace per day (26 lookups per request,
key = (field, hashed value), missing values are one key per field), and reports:

- dynamic caches (LRU, S3-FIFO, Belady) on the trace as given and with requests
  shuffled within the day (the control: if order carries no temporal locality,
  the two agree);
- static hot sets preloaded from the same day (hindsight), one day earlier and
  six days earlier;
- drift between days: top-1% overlap and lookups to keys unseen on day 1;
- a cross-check of the simulator's LRU against EmbedServe's own C++ hot tier.

Capacities are shares of the day's distinct keys. Needs scripts/cachesim (see its header).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

FIELDS = [f"categorical_feature_{j}" for j in range(1, 27)]
FRACTIONS = [0.001, 0.01, 0.05, 0.1, 0.2]
SIM = Path(__file__).with_name("cachesim")


def load_traces(root: Path, days: list[str]) -> dict[str, np.ndarray]:
    """Per day, a (requests, 26) uint32 matrix of global keys shared across days."""
    parts = {d: sorted(root.glob(f"{d}_p*.parquet"), key=lambda p: int(p.stem.split("_p")[1])) for d in days}
    cols = {d: [pq.read_table(p, columns=FIELDS) for p in parts[d]] for d in days}
    rows = {d: sum(t.num_rows for t in cols[d]) for d in days}
    out = {d: np.empty((rows[d], 26), dtype=np.uint32) for d in days}
    offset = 0
    for j, name in enumerate(FIELDS):
        chunks = [t.column(name).combine_chunks() for d in days for t in cols[d]]
        enc = pc.dictionary_encode(pc.fill_null(pa.chunked_array(chunks), "")).combine_chunks()
        idx = enc.indices.to_numpy().astype(np.uint32) + offset
        offset += len(enc.dictionary)
        start = 0
        for d in days:
            out[d][:, j] = idx[start : start + rows[d]]
            start += rows[d]
    assert offset < 2**32
    return out


def partition_check(root: Path, day: str) -> dict:
    """Share of part 1's distinct values per field that also occur in part 0.

    A field partitioned across files would show ~0 overlap, and file order would
    then group keys artificially.
    """
    a, b = (pq.read_table(root / f"{day}_p{i}.parquet", columns=FIELDS) for i in (0, 1))
    shares = {}
    for name in FIELDS:
        va = pc.unique(a.column(name).drop_null())
        vb = pc.unique(b.column(name).drop_null())
        shares[name] = float(pc.sum(pc.is_in(vb, value_set=va)).as_py() / max(len(vb), 1))
    return {"min": min(shares.values()), "max": max(shares.values()), "per_field": shares}


def simulate(trace: np.ndarray, caps: list[int], tmp: Path) -> dict:
    local, flat = np.unique(trace.ravel(), return_inverse=True)
    path = tmp / "trace.u32"
    flat.astype(np.uint32).tofile(path)
    out = subprocess.run([str(SIM), str(path), str(len(local)), *map(str, caps)],
                         capture_output=True, text=True, check=True).stdout
    path.unlink()
    res = {}
    for line in out.splitlines():
        policy, cap, hits, n = line.split()
        res.setdefault(policy, {})[int(cap)] = int(hits) / int(n)
    return res


def static_hit_rate(source_counts: tuple[np.ndarray, np.ndarray], target: np.ndarray, cap: int) -> float:
    keys, counts = source_counts
    hot = keys[np.argsort(counts)[::-1][:cap]]
    return float(np.isin(target.ravel(), hot).mean())


def crosscheck_lru(trace: np.ndarray, frac: float, n_requests: int) -> dict:
    """Same prefix through cachesim's LRU and EmbedServe's C++ hot tier, one request per batch."""
    from embedserve.tiers import InMemoryColdTier, TierManager

    prefix = trace[:n_requests]
    keys = np.unique(prefix.ravel())
    cap = max(1, int(frac * len(keys)))
    # per-field row ids so (table, row) keys match the simulator's global keys one to one
    rows = np.searchsorted(keys, prefix).astype(np.int64)
    cold = InMemoryColdTier(dim=1)
    manager = TierManager(1, cap, cold, hot_backend="cpp")
    for j in range(26):
        ids = np.unique(rows[:, j])
        manager.load(j, ids, np.zeros((len(ids), 1), dtype=np.float32))
    manager.reset_stats()
    for r in rows:
        manager.lookup_fields(r[None, :])
    tmp = Path(".")
    sim = simulate(prefix, [cap], tmp)["lru"][cap]
    return {"requests": n_requests, "capacity": cap, "embedserve_cpp_lru": manager.hit_rate, "cachesim_lru": sim}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/clicklogs"))
    p.add_argument("--days", nargs=3, default=["2015-02-15", "2015-02-16", "2015-02-22"])
    p.add_argument("--out", type=Path, default=Path("experiments/results/trace.json"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d1, d2, d8 = args.days
    report: dict = {"days": args.days, "partition_check": partition_check(args.root, d1)}
    print("partition overlap min/max:", report["partition_check"]["min"], report["partition_check"]["max"], flush=True)

    traces = load_traces(args.root, args.days)
    print(f"loaded traces in {time.time() - t0:.0f}s", flush=True)
    counts = {d: np.unique(traces[d].ravel(), return_counts=True) for d in args.days}
    rng = np.random.default_rng(args.seed)
    tmp = args.out.parent

    report["crosscheck"] = crosscheck_lru(traces[d1], 0.05, 100_000)
    print("crosscheck:", report["crosscheck"], flush=True)

    for d in args.days:
        trace = traces[d]
        keys, cnt = counts[d]
        n = trace.size
        caps = [max(1, int(f * len(keys))) for f in FRACTIONS]
        day = {
            "requests": len(trace), "lookups": int(n), "distinct_keys": int(len(keys)),
            "max_hit_rate": float(1 - len(keys) / n),  # every key's first lookup must miss
            "capacities": dict(zip(map(str, FRACTIONS), caps)),
            "ordered": simulate(trace, caps, tmp),
            "shuffled": simulate(trace[rng.permutation(len(trace))], caps, tmp),
            "static_same_day": {c: static_hit_rate(counts[d], trace, c) for c in caps},
        }
        if d != d1:
            day["static_from_day1"] = {c: static_hit_rate(counts[d1], trace, c) for c in caps}
            top = lambda kc, f: set(kc[0][np.argsort(kc[1])[::-1][: max(1, int(f * len(kc[0])))]].tolist())
            day["top1pct_overlap_with_day1"] = len(top(counts[d], 0.01) & top(counts[d1], 0.01)) / max(1, int(0.01 * len(keys)))
            day["lookups_to_keys_unseen_day1"] = float(1 - np.isin(trace.ravel(), counts[d1][0]).mean())
        report[d] = day
        print(d, json.dumps({k: v for k, v in day.items() if k not in ("ordered", "shuffled")}, default=str)[:400], flush=True)
        print("  ordered ", {pol: {c: round(h, 4) for c, h in r.items()} for pol, r in day["ordered"].items()}, flush=True)
        print("  shuffled", {pol: {c: round(h, 4) for c, h in r.items()} for pol, r in day["shuffled"].items()}, flush=True)

    report["seconds"] = time.time() - t0
    args.out.write_text(json.dumps(report, indent=2, default=str))
    print(f"wrote {args.out} in {report['seconds']:.0f}s")


if __name__ == "__main__":
    main()
