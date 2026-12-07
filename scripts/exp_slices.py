"""Experiment A: does cheaper serving cost rare-ID requests more than the average suggests?

Slices validation requests by how many of their 26 IDs fall outside the hottest 5%
of embedding rows (by training-lookup count, all tables as one row space, as the
shared hot tier sees them). Then, per slice:

- accuracy (AUC, log loss) of FP32, INT8 and a degraded "hot-only" mode at 1%, 5%
  and 20% hot sets, where every ID outside the hot set is served the shared row 0
  (the trained rare/unseen row), as a latency-deadline fallback would;
- a paired bootstrap 95% interval for the AUC change of INT8 and hot-only 5%;
- single-request lookup latency of the two-tier store (C++ LRU, INT8 rows, 5% hot
  tier), grouped by slice and by the cold fetches each request actually made.

Run after scripts/prepare_data.py and scripts/train.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score

from embedserve.data import CriteoArrays
from embedserve.evaluation import load_checkpoint
from embedserve.serving import FP32Store, INT8Store, TwoTierStore

SLICES = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 26)]  # inclusive ranges of cold IDs per request


def hot_masks(train_sparse: np.ndarray, sizes: list[int], frac: float) -> list[np.ndarray]:
    counts = [np.bincount(train_sparse[:, j], minlength=s) for j, s in enumerate(sizes)]
    flat = np.concatenate(counts)
    k = max(1, round(frac * len(flat)))
    hot = np.zeros(len(flat), dtype=bool)
    hot[np.argsort(flat, kind="stable")[::-1][:k]] = True
    masks = np.split(hot, np.cumsum(sizes)[:-1])
    for m in masks:
        m[0] = True  # the shared fallback row is always servable
    return masks


@torch.inference_mode()
def predict(model, store, data: CriteoArrays, ids: np.ndarray | None = None, bs: int = 16384) -> np.ndarray:
    ids = data.sparse if ids is None else ids
    out = np.empty(len(data), dtype=np.float32)
    for s in range(0, len(data), bs):
        rows = torch.from_numpy(store.lookup(ids[s : s + bs]))
        out[s : s + bs] = torch.sigmoid(model.forward_from_embeddings(torch.from_numpy(data.dense[s : s + bs]), rows)).numpy()
    return out


def paired_bootstrap(y, base, alt, n=200, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        deltas.append(roc_auc_score(y[i], alt[i]) - roc_auc_score(y[i], base[i]))
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--model", type=Path, default=Path("data/model/dlrm.pt"))
    p.add_argument("--out", type=Path, default=Path("experiments/results/slices.json"))
    p.add_argument("--latency-requests", type=int, default=60_000)
    p.add_argument("--latency-warmup", type=int, default=20_000)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    model, tables = load_checkpoint(args.model)
    sizes = [len(t) for t in tables]
    train = CriteoArrays.load(args.data / "train.npz")
    valid = CriteoArrays.load(args.data / "valid.npz")
    masks = {f: hot_masks(train.sparse, sizes, f) for f in (0.01, 0.05, 0.2)}
    del train

    is_hot5 = np.stack([masks[0.05][j][valid.sparse[:, j]] for j in range(26)], axis=1)
    cold_ids = (~is_hot5).sum(axis=1)
    y = valid.labels

    fp32 = FP32Store(tables)
    preds = {"fp32": predict(model, fp32, valid), "int8": predict(model, INT8Store(tables), valid)}
    for f, m in masks.items():
        degraded = np.where(np.stack([m[j][valid.sparse[:, j]] for j in range(26)], axis=1), valid.sparse, 0)
        preds[f"hot_only_{f:g}"] = predict(model, fp32, valid, degraded.astype(valid.sparse.dtype))
    print(f"predictions done in {time.time() - t0:.0f}s", flush=True)

    def metrics(sel):
        ys = y[sel]
        return {name: {"auc": float(roc_auc_score(ys, pr[sel])),
                       "logloss": float(log_loss(ys, pr[sel].astype(np.float64)))}
                for name, pr in preds.items()}

    report = {"rows": len(y), "cold_ids_histogram": np.bincount(cold_ids, minlength=27).tolist(),
              "all": {"n": len(y), "ctr": float(y.mean()), **metrics(slice(None))}, "slices": {}}
    for lo, hi in SLICES:
        sel = (cold_ids >= lo) & (cold_ids <= hi)
        if sel.sum() < 1000:
            continue
        s = {"n": int(sel.sum()), "share": float(sel.mean()), "ctr": float(y[sel].mean()), **metrics(sel)}
        s["ci95_auc_delta_int8"] = paired_bootstrap(y[sel], preds["fp32"][sel], preds["int8"][sel])
        s["ci95_auc_delta_hot_only_0.05"] = paired_bootstrap(y[sel], preds["fp32"][sel], preds["hot_only_0.05"][sel])
        report["slices"][f"{lo}-{hi}"] = s
        print(f"slice {lo}-{hi}: n={s['n']:,} " + "  ".join(
            f"{k} {s[k]['auc'] - s['fp32']['auc']:+.5f}" for k in preds if k != "fp32"), flush=True)

    # latency: two-tier, C++ LRU, INT8 rows, 5% hot tier, one request per lookup
    db_root = args.out.parent / "tmp-db"
    with TwoTierStore(tables, round(0.05 * sum(sizes)), db_root, hot_backend="cpp", row_format="int8") as store:
        for r in range(args.latency_warmup):
            store.lookup(valid.sparse[r : r + 1])
        lat, misses = [], []
        for r in range(args.latency_warmup, args.latency_warmup + args.latency_requests):
            m0 = store.manager.misses
            t = time.perf_counter_ns()
            store.lookup(valid.sparse[r : r + 1])
            lat.append(time.perf_counter_ns() - t)
            misses.append(store.manager.misses - m0)
    lat = np.asarray(lat) / 1e6
    misses = np.asarray(misses)
    window = cold_ids[args.latency_warmup : args.latency_warmup + args.latency_requests]
    pct = lambda a: {"n": int(len(a)), "p50_ms": float(np.percentile(a, 50)), "p99_ms": float(np.percentile(a, 99))}
    report["latency_by_slice"] = {f"{lo}-{hi}": pct(lat[(window >= lo) & (window <= hi)])
                                  for lo, hi in SLICES if ((window >= lo) & (window <= hi)).sum() >= 100}
    report["latency_by_actual_misses"] = {str(k): pct(lat[misses == k]) for k in np.unique(misses)
                                          if (misses == k).sum() >= 100}
    report["seconds"] = time.time() - t0
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"latency_by_slice": report["latency_by_slice"],
                      "latency_by_actual_misses": report["latency_by_actual_misses"]}, indent=1))
    print(f"wrote {args.out} in {report['seconds']:.0f}s")


if __name__ == "__main__":
    main()
