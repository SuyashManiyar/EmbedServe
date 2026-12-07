"""Bonus experiment: Why average read cuts leave p99 flat — Fan-Out Caps vs Field Routing vs Value-Weighted RAM.

Reuses the zero-leakage Half-A field sensitivity ranking from experiments/results/router.json
and evaluates strictly on Half B (500,000 held-out validation requests) across:
  1. Full fetch and 5% uniform hot-only baselines.
  2. Static value-weighted 5% hot set (exact same row budget, allocated by count * field_value_per_cold_read).
  3. Field-priority router (top-m fields by Half-A value-per-read; unbounded per-request fan-out).
  4. Per-request value-ordered fan-out cap (cap_k: fetch at most k highest-value cold fields per request).

Reports AUC, LogLoss, rare-tail (5+ cold IDs) AUC/LogLoss/calibration, avg & p99 fetches per request,
plus 3 interleaved rounds of end-to-end C++ S3-FIFO + RocksDB single-request latency (p50/p95/p99).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embedserve.data import CriteoArrays
from embedserve.evaluation import load_checkpoint
from embedserve.serving import FP32Store, TwoTierStore
from embedserve.tiers import TierManager
from exp_slices import hot_masks, predict


def rows(d: CriteoArrays, sl: slice) -> CriteoArrays:
    return CriteoArrays(d.labels[sl], d.dense[sl], d.sparse[sl])


def value_weighted_hot_flat(
    train_sparse: np.ndarray, sizes: list[int], frac: float, field_weights: np.ndarray
) -> np.ndarray:
    """Allocate the exact same frac of rows globally, weighting each row by count * field_weight."""
    counts = [np.bincount(train_sparse[:, j], minlength=s).astype(np.float64) for j, s in enumerate(sizes)]
    weighted = np.concatenate([c * float(field_weights[j]) for j, c in enumerate(counts)])
    k = max(1, round(frac * len(weighted)))
    hot = np.zeros(len(weighted), dtype=bool)
    # Row 0 in every table is always servable (fallback row) — exclude from budget competition.
    offsets = np.cumsum([0, *sizes[:-1]])
    weighted[offsets] = -1.0
    hot[np.argsort(weighted, kind="stable")[::-1][:k]] = True
    hot[offsets] = True
    return hot


def cap_k_sparse(sparse: np.ndarray, is_hot: np.ndarray, rank: np.ndarray, inv_rank: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep all hot IDs plus up to k highest-priority cold IDs per request; map rest to row 0."""
    cold_ord = (~is_hot)[:, rank]
    keep_cold_ord = cold_ord & (np.cumsum(cold_ord, axis=1) <= k)
    keep_cold = keep_cold_ord[:, inv_rank]
    out_sparse = np.where(is_hot | keep_cold, sparse, 0)
    fetched = keep_cold.sum(axis=1)
    return out_sparse, fetched


def eval_policy(
    name: str,
    param: int | float | str,
    y: np.ndarray,
    tail: np.ndarray,
    pred: np.ndarray,
    fetched: np.ndarray,
    base: dict,
) -> dict:
    p64 = np.clip(pred.astype(np.float64), 1e-7, 1.0 - 1e-7)
    a = float(roc_auc_score(y, p64))
    ll = float(log_loss(y, p64))
    ta = float(roc_auc_score(y[tail], p64[tail]))
    tll = float(log_loss(y[tail], p64[tail]))
    cal_all = float(p64.mean() / y.mean())
    cal_tail = float(p64[tail].mean() / y[tail].mean())
    return {
        "policy": name,
        "param": param,
        "avg_fetches": float(fetched.mean()),
        "p95_fetches": float(np.percentile(fetched, 95)),
        "p99_fetches": float(np.percentile(fetched, 99)),
        "max_fetches": int(fetched.max()),
        "auc": a,
        "auc_delta": a - base["auc"],
        "logloss": ll,
        "logloss_delta": ll - base["logloss"],
        "tail_auc": ta,
        "tail_auc_delta": ta - base["tail_auc"],
        "tail_logloss": tll,
        "tail_logloss_delta": tll - base["tail_logloss"],
        "cal_ratio_all": cal_all,
        "cal_ratio_tail": cal_tail,
    }


def benchmark_system(
    tables,
    sizes: list[int],
    off: np.ndarray,
    hotflat: np.ndarray,
    rank: np.ndarray,
    inv_rank: np.ndarray,
    field_m: int,
    vb_sparse: np.ndarray,
    warm: int = 50_000,
    singles: int = 30_000,
    rounds: int = 3,
) -> dict:
    keep_fields = np.isin(np.arange(26), rank[:field_m])
    cap = round(0.05 * sum(sizes))

    # Precompute rewritten sparse arrays for the timed window so timing measures lookup + routing cleanly.
    total_needed = warm + singles
    raw = vb_sparse[:total_needed]
    h_all = hotflat[raw + off]
    configs_sparse = {
        "S3-FIFO Full": raw,
        f"Field Router (m={field_m})": np.where(h_all | keep_fields, raw, 0),
        "Fan-Out Cap (k=3)": cap_k_sparse(raw, h_all, rank, inv_rank, 3)[0],
        "Fan-Out Cap (k=2)": cap_k_sparse(raw, h_all, rank, inv_rank, 2)[0],
        "Fan-Out Cap (k=1)": cap_k_sparse(raw, h_all, rank, inv_rank, 1)[0],
        "Hot-Only (k=0)": np.where(h_all, raw, 0),
    }

    out: dict = {}
    with TwoTierStore(tables, cap, Path("experiments/results/tmp-db-fanout"), "cpp_s3fifo", "int8") as tt:
        for rnd in range(rounds):
            for name, sp in configs_sparse.items():
                tt.manager = TierManager(tt.dim, cap, tt.cold, "cpp_s3fifo")
                for s in range(0, warm, 256):
                    tt.lookup(sp[s : s + 256])
                tt.reset_stats()
                lat = np.empty(singles, dtype=np.int64)
                misses_per_req = np.empty(singles, dtype=np.int32)
                m_prev = 0
                for i in range(singles):
                    r = warm + i
                    t = time.perf_counter_ns()
                    tt.lookup(sp[r : r + 1])
                    lat[i] = time.perf_counter_ns() - t
                    m_cur = tt.manager.misses
                    misses_per_req[i] = m_cur - m_prev
                    m_prev = m_cur
                rec = out.setdefault(
                    name,
                    {"p50_us": [], "p95_us": [], "p99_us": [], "avg_fetches": [], "p99_fetches": [], "max_fetches": []},
                )
                rec["p50_us"].append(float(np.percentile(lat, 50) / 1e3))
                rec["p95_us"].append(float(np.percentile(lat, 95) / 1e3))
                rec["p99_us"].append(float(np.percentile(lat, 99) / 1e3))
                rec["avg_fetches"].append(float(misses_per_req.mean()))
                rec["p99_fetches"].append(float(np.percentile(misses_per_req, 99)))
                rec["max_fetches"].append(int(misses_per_req.max()))
                print(
                    f"[sys rnd {rnd}] {name:22s} p50={rec['p50_us'][-1]:5.1f}us "
                    f"p99={rec['p99_us'][-1]:5.1f}us avg_miss={rec['avg_fetches'][-1]:.2f} "
                    f"p99_miss={rec['p99_fetches'][-1]:.0f} max_miss={rec['max_fetches'][-1]}",
                    flush=True,
                )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--model", type=Path, default=Path("data/model/dlrm.pt"))
    p.add_argument("--router-json", type=Path, default=Path("experiments/results/router.json"))
    p.add_argument("--out", type=Path, default=Path("experiments/results/fanout.json"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    router_data = json.loads(args.router_json.read_text())
    e2 = router_data["e2"]
    # Half-A value per cold read: higher magnitude of negative auc_delta / cold_share = more valuable.
    field_val = np.array([max(0.0, -d["auc_delta"]) / max(d["cold_share"], 1e-12) for d in e2], dtype=np.float64)
    rank = np.argsort(-field_val, kind="stable")
    inv_rank = np.argsort(rank)

    model, tables = load_checkpoint(args.model)
    sizes = [len(t) for t in tables]
    off = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    train = CriteoArrays.load(args.data / "train.npz")
    hot_uniform = np.concatenate(hot_masks(train.sparse, sizes, 0.05))
    # Value-weighted static 5% hot set (floor tiny weight so non-zero fields remain comparable)
    floor_w = np.maximum(field_val, np.median(field_val[field_val > 0]) * 0.05)
    hot_val_weighted = value_weighted_hot_flat(train.sparse, sizes, 0.05, floor_w)
    del train

    valid = CriteoArrays.load(args.data / "valid.npz")
    half = len(valid) // 2
    vb = rows(valid, slice(half, None))
    del valid

    fp32 = FP32Store(tables)
    y = vb.labels
    h = hot_uniform[vb.sparse + off]
    cnt = (~h).sum(axis=1)
    tail = cnt >= 5

    p_full = predict(model, fp32, vb)
    p64_full = np.clip(p_full.astype(np.float64), 1e-7, 1.0 - 1e-7)
    base = {
        "auc": float(roc_auc_score(y, p64_full)),
        "logloss": float(log_loss(y, p64_full)),
        "tail_auc": float(roc_auc_score(y[tail], p64_full[tail])),
        "tail_logloss": float(log_loss(y[tail], p64_full[tail])),
        "tail_share": float(tail.mean()),
    }
    print(f"[{time.time()-t0:5.1f}s] Full baseline: AUC={base['auc']:.5f} LL={base['logloss']:.5f} TailAUC={base['tail_auc']:.5f}", flush=True)

    points = [eval_policy("full", 26, y, tail, p_full, cnt, base)]

    # Uniform hot-only (k=0)
    sp_hot = np.where(h, vb.sparse, 0)
    p_hot = predict(model, fp32, vb, sp_hot)
    points.append(eval_policy("hot_only_uniform", 0, y, tail, p_hot, np.zeros(len(y), dtype=np.int32), base))

    # Static value-weighted 5% hot-only (same RAM budget, zero runtime routing)
    h_vw = hot_val_weighted[vb.sparse + off]
    sp_vw = np.where(h_vw, vb.sparse, 0)
    p_vw = predict(model, fp32, vb, sp_vw)
    points.append(eval_policy("static_value_weighted_hot", 0, y, tail, p_vw, np.zeros(len(y), dtype=np.int32), base))
    print(f"[{time.time()-t0:5.1f}s] Hot-only uniform ΔAUC={points[1]['auc_delta']:+.5f} ΔLL={points[1]['logloss_delta']:+.5f} | Value-weighted ΔAUC={points[2]['auc_delta']:+.5f} ΔLL={points[2]['logloss_delta']:+.5f}", flush=True)

    # Field-priority router
    for m in (6, 8, 10, 13, 16, 20):
        keep = np.isin(np.arange(26), rank[:m])
        sp_m = np.where(h | keep, vb.sparse, 0)
        pr = predict(model, fp32, vb, sp_m)
        fetched = ((~h) & keep).sum(axis=1)
        rec = eval_policy("field", m, y, tail, pr, fetched, base)
        points.append(rec)
        print(f"[{time.time()-t0:5.1f}s] field m={m:2d}: avg={rec['avg_fetches']:.2f} p99={rec['p99_fetches']:.0f} ΔAUC={rec['auc_delta']:+.5f} ΔLL={rec['logloss_delta']:+.5f} TailΔAUC={rec['tail_auc_delta']:+.5f}", flush=True)

    # Per-request value-ordered fan-out cap (cap_k)
    for k in (1, 2, 3, 4, 5):
        sp_k, fetched_k = cap_k_sparse(vb.sparse, h, rank, inv_rank, k)
        pr = predict(model, fp32, vb, sp_k)
        rec = eval_policy("cap_k", k, y, tail, pr, fetched_k, base)
        points.append(rec)
        print(f"[{time.time()-t0:5.1f}s] cap_k k={k:2d}: avg={rec['avg_fetches']:.2f} p99={rec['p99_fetches']:.0f} ΔAUC={rec['auc_delta']:+.5f} ΔLL={rec['logloss_delta']:+.5f} TailΔAUC={rec['tail_auc_delta']:+.5f}", flush=True)

    # Tail-first (for direct comparison on same metrics)
    for k in (3, 5, 6):
        sel = cnt >= k
        pr = np.where(sel, p_full, p_hot)
        rec = eval_policy("tail_first", k, y, tail, pr, cnt * sel, base)
        points.append(rec)

    sys_bench = benchmark_system(tables, sizes, off, hot_uniform, rank, inv_rank, 13, vb.sparse)

    report = {
        "rows_b": len(vb),
        "field_rank": [f"C{int(j)+1}" for j in rank],
        "baseline": base,
        "points": points,
        "system": sys_bench,
        "seconds": time.time() - t0,
    }
    args.out.write_text(json.dumps(report, indent=2))
    print(f"[{time.time()-t0:5.1f}s] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
