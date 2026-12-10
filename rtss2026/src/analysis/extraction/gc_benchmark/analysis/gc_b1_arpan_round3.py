#!/usr/bin/env python3
"""Arpan-round-3 B1 figures (2026-05-21).

Generates Figure 2 (per-operator kernel latency), Figure 3 (p99 kernel-latency
decomposition), and Figure 4 (E2E latency distribution).

  - Save at paper-width figsize so PDF-rendered font matches matplotlib font
  - Fig 4 (e2e): full \\textwidth (~7in) - figsize=(7.0, 2.1), no scaling
  - Fig 2 (per-operator): full \\textwidth (~7in) - figsize=(7.0, 2.5), no scaling
  - Decomp graph (Fig 3) re-emitted unchanged from round-1
  - Partition figure: dropped (Phillip: kill it, numbers go inline)
"""
import os, sys, numpy as np, matplotlib
from pathlib import Path
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phillip_b1 as B  # type: ignore

OUT = B.IMG_DIR
MID_OPS = ("Mid1", "Mid2", "Mid3")
ALL_OPS = ("Source", "Mid1", "Mid2", "Mid3", "Sink")

DISPLAY = {
    "nGC":               "No GC",
    "pGC equal":         "Equal GC",
    "pGC proportional":  "Proportional GC",
}
COLORS = {c[0]: c[2] for c in B.CONFIGS}
cfg_order_internal = [c[0] for c in B.CONFIGS]

# At paper width (7in) we want all fonts >= 8pt (\\scriptsize).
plt.rcParams.update({
    "font.size":         8.0,
    "axes.titlesize":    9.0,
    "axes.labelsize":    8.5,
    "xtick.labelsize":   8.0,
    "ytick.labelsize":   8.0,
    "legend.fontsize":   8.0,
    "legend.title_fontsize": 8.5,
})


WARMUP = 100

def _launch_to_done_ms(r, op):
    ks = r["kernel_sum_ms"].get(op, np.array([]))
    qd = r["q_delay_ms"].get(op, np.array([]))
    n = min(len(ks), len(qd))
    if n == 0:
        return np.array([])
    arr = ks[:n] + np.clip(qd[:n], 0, None)
    return arr[WARMUP:]


# =====================================================================
# 3.1 - E2E distribution: paper-width
# =====================================================================
def plot_31_e2e_distribution(base):
    pooled_all = []
    for (disp, _stem, _c) in B.CONFIGS:
        for r in base[disp]:
            pooled_all.append(r["e2e_ms"][WARMUP:])
    pooled_all = np.concatenate(pooled_all)
    x_lo = float(pooled_all.min()) * 0.97
    x_hi = float(pooled_all.max()) * 1.02

    BINS = 40
    per_cfg = {}
    for (disp, _stem, _c) in B.CONFIGS:
        pooled = np.concatenate([r["e2e_ms"][WARMUP:] for r in base[disp]])
        per_cfg[disp] = pooled

    fig, axes = plt.subplots(1, 3, figsize=(4.1, 2.0), sharey=True, sharex=True)
    for ax, (disp, _stem, color) in zip(axes, B.CONFIGS):
        pooled = per_cfg[disp]
        mn, med, mx = pooled.min(), np.median(pooled), pooled.max()
        ax.hist(pooled, bins=BINS, range=(x_lo, x_hi),
                weights=np.ones_like(pooled) / len(pooled),
                color=color, edgecolor="#444", linewidth=0.3)
        ax.axvline(med, ls="--", color="#333", lw=0.8)
        ax.set_title(f"{DISPLAY[disp]}\nmed {med:.0f} / max {mx:.0f}",
                     color="#222", fontsize=8.0)
        ax.set_xlim(x_lo, x_hi)
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.5)
        ax.set_yticks([])
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.3, axis="y", which="both", lw=0.4)
        for spine in ax.spines.values():
            spine.set_color("#888"); spine.set_linewidth(0.5)
    axes[1].set_xlabel("E2E latency (ms)", fontsize=8.5)
    fig.patch.set_facecolor("white")
    fig.tight_layout(w_pad=0.4)
    out = os.path.join(OUT, "figure_4.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  wrote {out}")


# =====================================================================
# 3.2 - per-op launch-to-done histograms; transposed 3 x 5
# Save at paper width so fonts don't get scaled down
# =====================================================================
def plot_3b_launch_to_done_hist(base):
    # x-range shared per column (per operator) across all 3 configs,
    # so the GC-induced distribution shift is visually obvious.
    col_xlim = {}
    for op in MID_OPS:
        all_vals = []
        for cfg in cfg_order_internal:
            for r in base[cfg]:
                arr = _launch_to_done_ms(r, op)
                if len(arr) > 0:
                    all_vals.append(arr)
        if all_vals:
            v_all = np.concatenate(all_vals)
            lo = max(0.0, float(v_all.min()) - 1.0)
            span = float(v_all.max()) - float(v_all.min())
            hi = float(v_all.max()) + max(2.0, span * 0.06)
            col_xlim[op] = (lo, hi)
        else:
            col_xlim[op] = (0.0, 1.0)

    fig, axes = plt.subplots(len(cfg_order_internal), len(MID_OPS),
                              figsize=(3.4, 2.6), sharex="col", sharey="row")

    for row, cfg in enumerate(cfg_order_internal):
        for col, op in enumerate(MID_OPS):
            ax = axes[row, col]
            pool = []
            for r in base[cfg]:
                arr = _launch_to_done_ms(r, op)
                if len(arr) > 0:
                    pool.append(arr)
            if not pool:
                ax.set_visible(False); continue
            v = np.concatenate(pool)
            med = float(np.median(v))
            vmax = float(v.max())
            x_lo, x_hi = col_xlim[op]

            edges = np.linspace(x_lo, x_hi, 41)
            bin_idx = int(np.searchsorted(edges, vmax, side="right") - 1)
            bin_idx = min(max(bin_idx, 0), 39)
            vmax_line = float(edges[bin_idx + 1])

            ax.hist(v, bins=40, range=(x_lo, x_hi),
                    weights=np.ones_like(v) / len(v),
                    color=COLORS[cfg], edgecolor="#444", linewidth=0.25)
            ax.axvline(med,       ls="--", color="#333",    lw=0.8)
            ax.axvline(vmax_line, ls=":",  color="#aa3333", lw=0.8, zorder=10)

            ax.set_xlim(x_lo, x_hi)
            ax.set_facecolor("white")
            ax.grid(True, alpha=0.3, axis="y", which="both", lw=0.4)
            for spine in ax.spines.values():
                spine.set_color("#888"); spine.set_linewidth(0.5)

            if row == 0:
                ax.set_title(f"{op}", color="#222", fontsize=8.0)
            else:
                pass  # no per-cell title for non-top rows
            if col == 0:
                ax.set_ylabel(DISPLAY[cfg], fontsize=7.0, labelpad=2)
            if row == len(cfg_order_internal) - 1:
                ax.set_xlabel("ms", fontsize=7.5)

            ax.set_yscale("log")
            ax.set_ylim(1e-4, 1.5)
            ax.set_yticks([])
            ax.tick_params(axis="x", which="major", labelsize=7.0)

    fig.patch.set_facecolor("white")
    fig.tight_layout()
    out = os.path.join(OUT, "figure_2.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {out}")


# =====================================================================
# Fig 3 p99 kernel-latency decomposition at paper-column width
# =====================================================================
def plot_3c_decomp_with_ranges(base):
    fig, ax = plt.subplots(figsize=(3.4, 2.0))  # column-width, shorter
    x = np.arange(len(MID_OPS))
    bw = 0.24

    all_tots = []
    for i, cfg in enumerate(cfg_order_internal):
        off = (i - 1) * bw
        k_p99, q_med, q_p99 = [], [], []
        for op in MID_OPS:
            ks_pool, qd_pool = [], []
            for r in base[cfg]:
                ks = r["kernel_sum_ms"].get(op, np.array([]))[WARMUP:]
                qd = r["q_delay_ms"].get(op, np.array([]))[WARMUP:]
                ks_pool.append(ks[ks >= 0])
                qd_pool.append(np.clip(qd, 0, None))
            ks_pool = np.concatenate(ks_pool) if ks_pool else np.array([0.])
            qd_pool = np.concatenate(qd_pool) if qd_pool else np.array([0.])
            k_p99.append(float(np.percentile(ks_pool, 99)))
            q_med.append(float(np.median(qd_pool)))
            q_p99.append(float(np.percentile(qd_pool, 99)))

        color = COLORS[cfg]
        ax.bar(x + off, k_p99, bw, color=color, edgecolor="#222", lw=0.5)
        ax.bar(x + off, q_med, bw, bottom=k_p99,
               color=color, edgecolor="#222", lw=0.5, hatch="////", alpha=0.55)
        spread = [max(0., a - b) for a, b in zip(q_p99, q_med)]
        bottom_for_spread = [k + m for k, m in zip(k_p99, q_med)]
        ax.bar(x + off, spread, bw, bottom=bottom_for_spread,
               color=color, edgecolor="#111", lw=0.5, hatch="xxxx", alpha=0.35)

        for j, (k, qm, qp) in enumerate(zip(k_p99, q_med, q_p99)):
            tot = k + qp
            all_tots.append(tot)
            ax.text(x[j] + off, tot + 1.5, f"{tot:.0f}",
                    ha="center", fontsize=6.5, fontweight="bold", color="#222")

    cfg_handles = [Patch(facecolor=COLORS[c], edgecolor="#222",
                         label=DISPLAY[c]) for c in cfg_order_internal]
    style_handles = [
        Patch(facecolor="lightgrey", edgecolor="#222",
              label="kernel"),
        Patch(facecolor="lightgrey", edgecolor="#222", hatch="////",
              label="queue median"),
        Patch(facecolor="lightgrey", edgecolor="#111", hatch="xxxx",
              label="queue tail"),
    ]
    combined = cfg_handles + style_handles
    ax.legend(handles=combined, fontsize=6.2, loc="lower center",
              bbox_to_anchor=(0.5, 1.02), ncol=3, framealpha=0.0,
              borderaxespad=0., handletextpad=0.4, columnspacing=1.0)

    ax.set_xticks(x); ax.set_xticklabels(MID_OPS, fontsize=8)
    ax.set_ylabel("p99 execution time (ms)", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3, color="#bbb", lw=0.4)
    ax.set_facecolor("white")
    ax.tick_params(axis="both", which="major", labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#888"); spine.set_linewidth(0.6)

    ax.set_ylim(0, max(all_tots) * 1.15 if all_tots else 1)

    fig.patch.set_facecolor("white")
    fig.tight_layout()
    out = os.path.join(OUT, "figure_3.png")
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  wrote {out}")


if __name__ == "__main__":
    print("Loading base profiles ...")
    base = B.load_all_base()
    plot_31_e2e_distribution(base)
    plot_3b_launch_to_done_hist(base)
    plot_3c_decomp_with_ranges(base)
    print("done.")
