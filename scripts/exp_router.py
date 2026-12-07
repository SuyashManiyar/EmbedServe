"""Experiments E1 + E2: which cold lookups are worth fetching?

"Cold" = an ID outside the hottest f of embedding rows by training count (all
tables as one row space). A cheap path serves cold IDs the shared row 0 (the
trained rare/unseen row) and reads nothing from the cold tier.

E2, field sensitivity, on validation rows [0, half): for each of the 26 fields,
serve only that field's cold IDs (f = 5%) from row 0 and record the AUC change
and the share of that field's lookups that are cold.

E1, fallback routers, on rows [half, end), so the field ranking is not chosen
on the rows it is scored on. A router decides which cold IDs to fetch; cost =
cold IDs fetched per request.
- tail-first: fetch every cold ID of requests with >= k of them;
- light-first: fetch every cold ID of requests with <= k of them;
- random: fetch every cold ID of a random share q of requests;
- field priority: fetch cold IDs only in the m fields E2 ranks best (AUC lost
  per cold lookup).
A prediction depends only on its own request, so a request-level router's
predictions are a per-request choice between the full and hot-only ones.

--system: serve each configuration end to end (one RocksDB cold tier with INT8
rows, a fresh C++ hot tier per run, f = 5%) and time the lookup, router
included: single-request p50/p99 and batch-of-256 throughput, 2 interleaved rounds.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score as auc

from embedserve.data import CriteoArrays
from embedserve.evaluation import load_checkpoint
from embedserve.serving import FP32Store, INT8Store, TwoTierStore
from embedserve.tiers import TierManager
from exp_slices import hot_masks, paired_bootstrap, predict


def rows(d: CriteoArrays, sl: slice) -> CriteoArrays:
    return CriteoArrays(d.labels[sl], d.dense[sl], d.sparse[sl])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--model", type=Path, default=Path("data/model/dlrm.pt"))
    p.add_argument("--out", type=Path, default=Path("experiments/results/router.json"))
    p.add_argument("--system", action="store_true")
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)

    model, tables = load_checkpoint(args.model)
    sizes = [len(t) for t in tables]
    off = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    train = CriteoArrays.load(args.data / "train.npz")
    flat = {f: np.concatenate(hot_masks(train.sparse, sizes, f)) for f in (0.01, 0.05)}
    del train
    valid = CriteoArrays.load(args.data / "valid.npz")
    half = len(valid) // 2
    va, vb = rows(valid, slice(0, half)), rows(valid, slice(half, None))
    fp32 = FP32Store(tables)
    report: dict = {"model": str(args.model), "rows_a": len(va), "rows_b": len(vb)}

    # E2: one field at a time on half A
    ha = flat[0.05][va.sparse + off]
    base = auc(va.labels, predict(model, fp32, va))
    e2 = []
    for j in range(26):
        x = va.sparse.copy()
        x[:, j] = np.where(ha[:, j], x[:, j], 0)
        e2.append({"field": f"C{j + 1}", "cold_share": float(1 - ha[:, j].mean()),
                   "auc_delta": float(auc(va.labels, predict(model, fp32, va, x)) - base)})
        log("E2", e2[-1])
    rank = sorted(range(26), key=lambda j: e2[j]["auc_delta"] / max(e2[j]["cold_share"], 1e-12))
    report["e2"] = e2
    report["field_rank"] = [f"C{j + 1}" for j in rank]

    # E1: routers on half B
    y = vb.labels
    p_full = predict(model, fp32, vb)
    a_full = auc(y, p_full)
    tail = (~flat[0.05][vb.sparse + off]).sum(1) >= 5
    a_full_tail = auc(y[tail], p_full[tail])
    report["full"] = {"auc": a_full, "tail_auc": a_full_tail, "tail_share": float(tail.mean())}
    rng = np.random.default_rng(0)
    u = rng.random(len(vb))
    report["e1"] = {}
    for f, mask in flat.items():
        h = mask[vb.sparse + off]
        cnt = (~h).sum(1)
        p_hot = predict(model, fp32, vb, np.where(h, vb.sparse, 0))
        pts = []

        def point(router, param, pred, fetched):
            pts.append({"router": router, "param": param, "fetches": float(fetched.mean()),
                        "auc_delta": float(auc(y, pred) - a_full),
                        "tail_auc_delta": float(auc(y[tail], pred[tail]) - a_full_tail)})
            return pred

        for k in (1, 2, 3, 4, 5, 6, 8, 10, 27):
            sel = cnt >= k
            point("tail-first", k, np.where(sel, p_full, p_hot), cnt * sel)
        for k in (0, 1, 2, 3, 4, 6, 8, 12):
            sel = cnt <= k
            point("light-first", k, np.where(sel, p_full, p_hot), cnt * sel)
        for q in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
            sel = u < q
            point("random", q, np.where(sel, p_full, p_hot), cnt * sel)
        preds_field = {}
        for m in (0, 1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 26):
            keep = np.isin(np.arange(26), rank[:m])
            pr = p_hot if m == 0 else p_full if m == 26 else \
                predict(model, fp32, vb, np.where(h | keep, vb.sparse, 0))
            preds_field[m] = point("field", m, pr, ((~h) & keep).sum(1))
        if f == 0.05:  # hybrid: top-m fields for everyone, every field for requests with >= 5 cold IDs
            for m in (8, 10, 13, 16):
                keep = np.isin(np.arange(26), rank[:m])
                point("hybrid", m, np.where(cnt >= 5, p_full, preds_field[m]), np.where(cnt >= 5, cnt, ((~h) & keep).sum(1)))
        log(f"E1 f={f}", [(q["router"], q["param"], round(q["fetches"], 2), round(q["auc_delta"], 5)) for q in pts])
        ci = {}
        if f == 0.05:
            m_half = next(q["param"] for q in pts if q["router"] == "field" and q["fetches"] >= 0.5 * cnt.mean())
            ci[f"field_m{m_half}"] = paired_bootstrap(y, p_full, preds_field[m_half], n=100)
            ci["tail_first_k5"] = paired_bootstrap(y, p_full, np.where(cnt >= 5, p_full, p_hot), n=100)
            ci["hot_only"] = paired_bootstrap(y, p_full, p_hot, n=100)
            report["system_field_m"] = m_half
            log("CI", ci)
        report["e1"][str(f)] = {"full_fetches": float(cnt.mean()), "points": pts, "ci95_auc_delta": ci}
    report["int8_auc_delta_b"] = float(auc(y, predict(model, INT8Store(tables), vb)) - a_full)
    args.out.write_text(json.dumps(report, indent=2))

    if args.system:
        report["system"] = system(tables, sizes, off, flat[0.05], rank[: report["system_field_m"]], vb)
        log("system", json.dumps(report["system"], indent=1))
    report["seconds"] = time.time() - t0
    args.out.write_text(json.dumps(report, indent=2))
    log(f"wrote {args.out}")


def system(tables, sizes, off, hotflat, fields, vb, warm=50_000, singles=20_000, batches=200) -> dict:
    keep = np.isin(np.arange(26), fields)
    rewrites = {
        "none": None,
        "field router": lambda x: np.where(hotflat[x + off] | keep, x, 0),
        "tail-first k=5": lambda x: (lambda h: np.where(h | ((~h).sum(1, keepdims=True) >= 5), x, 0))(hotflat[x + off]),
        "hot only": lambda x: np.where(hotflat[x + off], x, 0),
    }
    cap = round(0.05 * sum(sizes))
    ids = vb.sparse
    out: dict = {}
    with TwoTierStore(tables, cap, Path("experiments/results/tmp-db"), "cpp_s3fifo", "int8") as tt:
        stores = {"FP32 in RAM": (FP32Store(tables), None, None),
                  "INT8 in RAM": (INT8Store(tables), None, None),
                  "Two-tier LRU": (tt, "cpp", "none"),
                  "Two-tier S3-FIFO": (tt, "cpp_s3fifo", "none"),
                  "S3-FIFO + field router": (tt, "cpp_s3fifo", "field router"),
                  "S3-FIFO + tail-first k=5": (tt, "cpp_s3fifo", "tail-first k=5"),
                  "S3-FIFO, hot only": (tt, "cpp_s3fifo", "hot only")}
        for rnd in range(2):
            for name, (store, backend, rw) in stores.items():
                fn = rewrites.get(rw)
                look = (lambda x: store.lookup(fn(x))) if fn else store.lookup
                if backend:
                    store.manager = TierManager(store.dim, cap, store.cold, backend)
                for s in range(0, warm, 256):
                    look(ids[s : s + 256])
                store.reset_stats()
                lat = np.empty(singles, dtype=np.int64)
                for i in range(singles):
                    r = warm + i
                    t = time.perf_counter_ns()
                    look(ids[r : r + 1])
                    lat[i] = time.perf_counter_ns() - t
                b0 = warm + singles
                t = time.perf_counter()
                for s in range(b0, b0 + 256 * batches, 256):
                    look(ids[s : s + 256])
                rps = 256 * batches / (time.perf_counter() - t)
                st = store.stats()
                n_req = singles + 256 * batches
                rec = out.setdefault(name, {"p50_us": [], "p99_us": [], "req_s": []})
                rec["p50_us"].append(float(np.percentile(lat, 50) / 1e3))
                rec["p99_us"].append(float(np.percentile(lat, 99) / 1e3))
                rec["req_s"].append(rps)
                rec["payload_mb"] = store.payload_bytes / 1e6
                rec["fetches_per_request"] = (st["misses"] or 0) / n_req
                print(name, rnd, rec, flush=True)
    return out


if __name__ == "__main__":
    main()
