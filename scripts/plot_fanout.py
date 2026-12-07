"""Plot the 2-panel Hero's Journey diagram from experiments/results/fanout.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "experiments/results/fanout.json").read_text())
    pts = data["points"]
    sys_data = data["system"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9CA3AF",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=220)
    fig.patch.set_facecolor("white")

    # --- Panel 1: Quality (ΔLogLoss) vs Worst-Case Tail Fan-Out (p99 fetches/req) ---
    cap_pts = sorted([p for p in pts if p["policy"] == "cap_k"], key=lambda p: p["p99_fetches"])
    fld_pts = sorted([p for p in pts if p["policy"] == "field"], key=lambda p: p["p99_fetches"])
    tf_pts = sorted([p for p in pts if p["policy"] == "tail_first"], key=lambda p: p["logloss_delta"], reverse=True)
    hot_u = next(p for p in pts if p["policy"] == "hot_only_uniform")
    hot_v = next(p for p in pts if p["policy"] == "static_value_weighted_hot")
    full = next(p for p in pts if p["policy"] == "full")

    # Plot cap_k frontier (including hot_only at 0 and full at 7)
    ax1.plot(
        [0] + [p["p99_fetches"] for p in cap_pts] + [full["p99_fetches"]],
        [hot_u["logloss_delta"] * 1e3] + [p["logloss_delta"] * 1e3 for p in cap_pts] + [0.0],
        color="#0F766E", marker="o", lw=2.4, ms=7, zorder=4, label="Per-request fan-out cap (cap_k)"
    )
    # Plot field router
    ax1.plot(
        [p["p99_fetches"] for p in fld_pts],
        [p["logloss_delta"] * 1e3 for p in fld_pts],
        color="#2563EB", marker="s", lw=2.0, ls="--", ms=6.5, zorder=3, label="Field-priority router (top-m fields)"
    )
    # Plot tail-first (all stuck at p99=7!)
    ax1.scatter(
        [p["p99_fetches"] for p in tf_pts],
        [p["logloss_delta"] * 1e3 for p in tf_pts],
        color="#DC2626", marker="^", s=72, zorder=5, label="Tail-first router (stuck at p99 = 7)"
    )
    # Plot static value-weighted 5% RAM (zero runtime routing!)
    ax1.scatter(
        [0.0], [hot_v["logloss_delta"] * 1e3],
        color="#D97706", marker="*", s=220, zorder=6, edgecolor="#78350F", linewidth=0.7,
        label="Static value-weighted 5% RAM (0 reads)"
    )

    # Crisp annotations (placed in wide-open whitespace with zero line crossings)
    ax1.annotate(
        "Uniform 5% hot-only\n(tail cal. +4.1% bias)",
        xy=(0.0, hot_u["logloss_delta"] * 1e3), xytext=(0.55, 2.34),
        fontsize=8.3, color="#374151",
        arrowprops=dict(arrowstyle="->", color="#6B7280", lw=1.0)
    )
    ax1.annotate(
        "Value-weighted RAM\n(−22% AUC, −31% tail loss,\n0 runtime cost)",
        xy=(0.0, hot_v["logloss_delta"] * 1e3), xytext=(1.65, 1.42),
        fontsize=8.1, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#F59E0B", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.2, connectionstyle="arc3,rad=-0.12")
    )
    ax1.annotate(
        "cap_k = 2\np99=2 vs field p99=4\n(same 0.58 avg reads)",
        xy=(2.0, 0.424), xytext=(-0.18, 0.06),
        fontsize=8.0, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#14B8A6", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.2)
    )
    ax1.annotate(
        "Tail-first k=5\n(p99 locked at 7!)",
        xy=(7.0, 0.892), xytext=(4.35, 1.15),
        fontsize=8.3, color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.0)
    )
    ax1.annotate(
        "Full (baseline)",
        xy=(7.0, 0.0), xytext=(5.55, 0.28),
        fontsize=8.3, color="#374151",
        arrowprops=dict(arrowstyle="->", color="#6B7280", lw=0.9)
    )

    ax1.set_title("A. Offline Frontier: ΔLogLoss vs. Worst-Case Fan-Out", fontsize=11.5, fontweight="bold", color="#111827", pad=10, loc="left")
    ax1.set_xlabel("Worst-case tail fan-out (p99 cold fetches / request)", fontsize=10, color="#1F2937")
    ax1.set_ylabel("ΔLogLoss × 10³ vs. full fetch (lower is better)", fontsize=10, color="#1F2937")
    ax1.set_xlim(-0.35, 7.55)
    ax1.set_ylim(-0.12, 2.65)
    ax1.set_xticks(range(0, 8))
    ax1.grid(True, alpha=0.25, linestyle=":")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.3)

    # --- Panel 2: Live C++ S3-FIFO Measured p99 Latency & Cache-Churn Floor ---
    order = [
        ("S3-FIFO Full", "Full fetch\n(avg 1.52)", "#475569"),
        ("Fan-Out Cap (k=3)", "cap_k = 3\n(avg 1.17)", "#0D9488"),
        ("Field Router (m=13)", "Field m=13\n(avg 0.94)", "#2563EB"),
        ("Fan-Out Cap (k=2)", "cap_k = 2\n(avg 0.94)", "#0F766E"),
        ("Fan-Out Cap (k=1)", "cap_k = 1\n(avg 0.61)", "#047857"),
        ("Hot-Only (k=0)", "Hot-only k=0\n(avg 0.20)", "#D97706"),
    ]
    y_pos = np.arange(len(order))
    meds, err_lo, err_hi, p99_m, colors, labels = [], [], [], [], [], []
    for key, lbl, col in order:
        vals = sys_data[key]["p99_us"]
        med = float(np.median(vals))
        meds.append(med)
        err_lo.append(med - min(vals))
        err_hi.append(max(vals) - med)
        p99_m.append(int(round(np.median(sys_data[key]["p99_fetches"]))))
        colors.append(col)
        labels.append(lbl)

    bars = ax2.barh(y_pos, meds, height=0.58, color=colors, alpha=0.90, edgecolor="none", zorder=3)
    ax2.errorbar(meds, y_pos, xerr=[err_lo, err_hi], fmt="none", ecolor="#111827", elinewidth=1.4, capsize=3, zorder=4)

    for i, (m, pm) in enumerate(zip(meds, p99_m)):
        pct = (m - meds[0]) / meds[0] * 100.0
        tag = f"{m:.1f} µs  (p99={pm} misses)" if i == 0 else f"{m:.1f} µs ({pct:+.0f}%) · p99={pm}"
        ax2.text(m + 0.9, i, tag, va="center", ha="left", fontsize=8.7, fontweight="bold" if i in (0, 3, 5) else "normal", color="#111827")

    # Highlight the cache-churn floor discovery cleanly in dedicated bottom margin
    ax2.axvline(meds[-1], color="#D97706", ls=":", lw=1.3, alpha=0.85, zorder=2)
    ax2.annotate(
        "Plot twist: live S3-FIFO churn still causes 5 misses at p99 even at k=0!\n→ Hard p99 SLAs require pinned hot rows + in-cache C++ fetch caps.",
        xy=(meds[-1], 5.28), xytext=(4.0, 6.22),
        fontsize=8.2, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFBEB", edgecolor="#F59E0B", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.2, connectionstyle="arc3,rad=-0.12")
    )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.9, color="#1F2937")
    ax2.set_ylim(6.85, -0.6)
    ax2.set_xlim(0, 56.0)
    ax2.set_xlabel("Measured C++ S3-FIFO single-request lookup p99 (µs, 3 rounds)", fontsize=10, color="#1F2937")
    ax2.set_title("B. Live System Twist: p99 Latency & Cache-Churn Floor", fontsize=11.5, fontweight="bold", color="#111827", pad=10, loc="left")
    ax2.grid(True, axis="x", alpha=0.25, linestyle=":")

    fig.suptitle(
        "EmbedServe Bonus Audit (500K Held-Out Criteo Requests): Bounding Fan-Out vs. Live Cache Churn",
        fontsize=12.8, fontweight="bold", color="#111827", y=0.99
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = root / "experiments/plots/hero_fanout_pareto.png"
    fig.savefig(out_path, dpi=220)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
