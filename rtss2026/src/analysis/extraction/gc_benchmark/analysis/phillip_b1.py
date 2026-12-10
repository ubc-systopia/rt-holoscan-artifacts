#!/usr/bin/env python3
"""
phillip_b1.py — analyzer for §3 GC measurement study figures (B1 microbench).

Reads:
  results/profile_b1_event_{nGC,pGC_equal,pGC_proportional}_seed{0,1,2}.sqlite
  results_2d/profile_b1_event_pGC_{equal,proportional}_spin60_seed{0,1,2}.sqlite

Produces (under img_phillip/):
  figure_4.png                   End-to-end latency distributions
  gc_32_per_op_kernel_dist.pdf   §3.2 per-op kernel-sum-per-tick density
  gc_33_queueing_delay.pdf       §3.3 queueing delay (kernel.start − ::launch.start)
  gc_34_partition_failure.pdf    §3.4 spin=0 vs spin=60: equal beats proportional

All figures share the pastel-on-cream theme from m4 analyzer v2.
"""
import os, sqlite3, glob, re
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(HERE, "results")
SPIN_DIR = os.path.join(HERE, "results_2d")
IMG_DIR  = os.path.join(HERE, "img_phillip")
os.makedirs(IMG_DIR, exist_ok=True)

OPS = ["Source", "Mid1", "Mid2", "Mid3", "Sink"]
MID_OPS = ["Mid1", "Mid2", "Mid3"]

WARMUP = 50   # drop first 50 frames
DROP_LAST = 1 # drop nsys termination artifact

CONFIGS = [
    ("nGC",              "b1_event_nGC",              "#7EB5D6"),   # blue
    ("pGC equal",        "b1_event_pGC_equal",        "#E8C77E"),   # amber
    ("pGC proportional", "b1_event_pGC_proportional", "#A8D5A2"),   # green
]

# theme
matplotlib.rcParams.update({
    "figure.facecolor": "#F5F5F0",
    "axes.facecolor":   "#F5F5F0",
    "axes.edgecolor":   "#CCCCCC",
    "axes.grid": True,
    "grid.alpha": 0.18,
    "grid.color": "#999999",
    "grid.linestyle": "--",
    "font.size": 10,
    "font.family": "sans-serif",
    "text.color":        "#333333",
    "axes.labelcolor":   "#333333",
    "xtick.color":       "#555555",
    "ytick.color":       "#555555",
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "savefig.facecolor": "#F5F5F0",
})


def trim(arr):
    arr = np.asarray(arr)
    if len(arr) > WARMUP + DROP_LAST:
        return arr[WARMUP:-DROP_LAST]
    return arr[:0]


def fetch_op_ticks(path):
    """Return {op_name: ndarray of (start_ns, end_ns)} per op."""
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT text, start, end FROM NVTX_EVENTS "
            "WHERE text LIKE 'tick codelet:%' ORDER BY start"
        ).fetchall()
    finally:
        conn.close()
    by_op = defaultdict(list)
    for text, s, e in rows:
        op = text.replace("tick codelet: ", "").strip()
        by_op[op].append((s, e))
    return {op: np.array(by_op.get(op, []), dtype=np.int64) for op in OPS}


def fetch_launch_starts(path):
    """Return {op_name: ndarray of launch-range start_ns}, ordered."""
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT text, start FROM NVTX_EVENTS WHERE text LIKE '%::launch' ORDER BY start"
        ).fetchall()
    finally:
        conn.close()
    by_op = defaultdict(list)
    for text, s in rows:
        op = text.replace("::launch", "")
        by_op[op].append(s)
    return {op: np.array(by_op.get(op, []), dtype=np.int64) for op in OPS}


def fetch_kernels(path):
    """Return {op_name: list of (start_ns, end_ns)} for the 5 microbench kernels."""
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT s.value, k.start, k.end "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON k.shortName = s.id "
            "WHERE s.value LIKE 'microbench%Kernel' "
            "ORDER BY k.start"
        ).fetchall()
    finally:
        conn.close()
    by_op = defaultdict(list)
    for name, s, e in rows:
        # name = "microbench<Op>Kernel"
        op = name.replace("microbench", "").replace("Kernel", "")
        by_op[op].append((s, e))
    return {op: np.array(by_op.get(op, []), dtype=np.int64) for op in OPS}


def per_op_kernel_sum_per_tick_ms(path):
    """For each op, GPU kernel duration paired 1:1 to operator ticks in FIFO order.

    In this microbench each op launches exactly one kernel per tick. So we pair
    kernel[i] (sorted by start) with tick[i] (sorted by start). This is robust
    to queueing delays: under nGC, the kernel may start long after the tick
    ends, but it's still the same launch event in FIFO order.

    Returns {op: ms[]} — one kernel duration per tick, trimmed.
    """
    ticks = fetch_op_ticks(path)
    kerns = fetch_kernels(path)
    out = {}
    for op in OPS:
        t = ticks.get(op, np.zeros((0,2), dtype=np.int64))
        k = kerns.get(op, np.zeros((0,2), dtype=np.int64))
        n = min(len(t), len(k))
        if n == 0:
            out[op] = np.array([])
            continue
        dur_ns = k[:n, 1] - k[:n, 0]   # 1 kernel per tick
        out[op] = trim(dur_ns).astype(float) / 1e6
    return out


def queueing_delay_per_kernel_ms(path):
    """For each op, gap = kernel_i.start - launch_i.start, paired by index.
    Trimmed of warmup. Returns {op: ms[]}.
    """
    launches = fetch_launch_starts(path)
    kerns = fetch_kernels(path)
    out = {}
    for op in OPS:
        l = launches.get(op, np.array([], dtype=np.int64))
        k = kerns.get(op, np.zeros((0,2), dtype=np.int64))
        n = min(len(l), len(k))
        if n == 0:
            out[op] = np.array([])
            continue
        delay_ns = k[:n, 0] - l[:n]
        out[op] = trim(delay_ns).astype(float) / 1e6
    return out


def e2e_per_frame_ms(path):
    """E2E = Sink.end_ns − Source.start_ns, paired by frame index. Trimmed."""
    ticks = fetch_op_ticks(path)
    src = ticks.get("Source", np.zeros((0,2), dtype=np.int64))
    snk = ticks.get("Sink",   np.zeros((0,2), dtype=np.int64))
    n = min(len(src), len(snk))
    if n == 0:
        return np.array([])
    e2e_ns = snk[:n, 1] - src[:n, 0]
    return trim(e2e_ns).astype(float) / 1e6


# ---------------------------------------------------------------------------
# Load all profiles (base + spin60)
# ---------------------------------------------------------------------------

def load_all_base():
    out = defaultdict(list)  # label -> [{seed, path, e2e_ms, kernel_sum_ms, q_delay_ms}, ...]
    for (disp, stem, _color) in CONFIGS:
        for p in sorted(glob.glob(os.path.join(BASE_DIR, f"profile_{stem}_seed*.sqlite"))):
            seed = int(re.search(r"seed(\d+)", p).group(1))
            print(f"  loading {os.path.basename(p)} ...")
            out[disp].append({
                "seed": seed,
                "path": p,
                "e2e_ms": e2e_per_frame_ms(p),
                "kernel_sum_ms": per_op_kernel_sum_per_tick_ms(p),
                "q_delay_ms": queueing_delay_per_kernel_ms(p),
            })
    return out


def load_all_spin60():
    """Returns {(partition_label, spin): [profile dicts]} for spin=60 runs."""
    out = defaultdict(list)
    for stem, disp in [("b1_event_pGC_equal_spin60", "pGC equal"),
                       ("b1_event_pGC_proportional_spin60", "pGC proportional")]:
        for p in sorted(glob.glob(os.path.join(SPIN_DIR, f"profile_{stem}_seed*.sqlite"))):
            seed = int(re.search(r"seed(\d+)", p).group(1))
            print(f"  loading {os.path.basename(p)} ...")
            out[(disp, 60)].append({
                "seed": seed, "path": p,
                "e2e_ms": e2e_per_frame_ms(p),
            })
    return out


# ---------------------------------------------------------------------------
# §3.1 E2E distribution
# ---------------------------------------------------------------------------

def plot_31_e2e_distribution(base):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    for ax, (disp, _stem, color) in zip(axes, CONFIGS):
        runs = base[disp]
        pooled = np.concatenate([r["e2e_ms"] for r in runs])
        mn = pooled.min(); med = np.median(pooled); mx = pooled.max()
        ax.hist(pooled, bins=80, color=color, edgecolor="#444444", linewidth=0.4)
        ax.axvline(med, ls="--", color="#333333", lw=0.8)
        ax.set_title(f"{disp}\nmin {mn:.1f}  med {med:.1f}  max {mx:.1f} ms",
                     fontsize=10, loc="left")
        ax.set_xlabel("End-to-end latency (ms)")
    axes[0].set_ylabel("Frame count")
    fig.suptitle("§3.1 — E2E latency distribution (Event scheduler, 3 seeds pooled)",
                 fontsize=11, y=1.02)
    out = os.path.join(IMG_DIR, "figure_4.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------
# §3.2 Per-op kernel-sum-per-tick density (Mid1/Mid2/Mid3)
# ---------------------------------------------------------------------------

def _rolling_mean(arr, win):
    if len(arr) < win:
        return arr
    return np.convolve(arr, np.ones(win)/win, mode="valid")


# Per-op pastel palette (sequential cool→warm so they're easy to tell apart).
PER_OP_COLORS = {
    "Source": "#7EB5D6",   # blue
    "Mid1":   "#A8D5A2",   # green
    "Mid2":   "#E8C77E",   # amber
    "Mid3":   "#D89A8E",   # warm pink
    "Sink":   "#A09FC9",   # lavender
}


def _grouped_time_series(value_key, ylabel, title, suptitle, out_name, base,
                          use_symlog=False, linthresh=0.1):
    """One panel per CONFIG, x-axis = execution index grouped by operator,
    5 lines per panel (one per op), rolling-10 mean. Like test1's
    Operator Kernel Duration Time Series. All panels share the same y-scale
    so cross-config comparisons are visual."""
    # First pass: find global y-max so all 3 panels can share a single scale.
    global_max = 0.0
    for (disp, _stem, _color) in CONFIGS:
        runs = base[disp]
        seed0 = next((r for r in runs if r["seed"] == 0), runs[0])
        for op in OPS:
            arr = seed0[value_key].get(op, np.array([]))
            if len(arr) == 0:
                continue
            if len(arr):
                global_max = max(global_max, float(np.max(arr)))
    y_max = global_max * 1.05

    fig, axes = plt.subplots(3, 1, figsize=(15, 11), sharex=False, sharey=True)
    # Slightly darker variants of the pastel palette for line visibility
    LINE_COLORS = {
        "Source": "#3F86B0", "Mid1": "#5BA858", "Mid2": "#C99E3E",
        "Mid3": "#B26959", "Sink": "#6E6C9C",
    }
    for ax, (disp, _stem, _color) in zip(axes, CONFIGS):
        runs = base[disp]
        seed0 = next((r for r in runs if r["seed"] == 0), runs[0])
        x_off = 0
        bar_positions = []
        per_op_med = {}
        for op_idx, op in enumerate(OPS):
            arr = seed0[value_key].get(op, np.array([]))
            if len(arr) == 0:
                continue
            xs = np.arange(len(arr)) + x_off
            x0 = x_off; x1 = x_off + len(arr)
            ax.plot(xs, arr, color=LINE_COLORS[op], lw=0.5,
                    alpha=0.85, zorder=3)
            per_op_med[op] = float(np.percentile(arr, 99))
            bar_positions.append((op, x0, x1))
            x_off = x1 + 50
        for op, x0, x1 in bar_positions:
            ax.axvline(x1 + 25, color="#888", lw=0.6, ls=":", alpha=0.7, zorder=1)
        ax.set_xticks([(x0 + x1)/2 for op, x0, x1 in bar_positions])
        ax.set_xticklabels([f"{op}\np99 {per_op_med[op]:.2f} ms"
                             for op, _, _ in bar_positions], fontsize=11,
                            fontweight="bold")
        ax.set_ylabel(f"{disp}\n{ylabel}", fontsize=11, fontweight="bold")
        ax.tick_params(axis="y", labelsize=10)
        if use_symlog:
            ax.set_yscale("symlog", linthresh=linthresh)
            ax.set_ylim(0, y_max)
        else:
            ax.set_ylim(0, y_max)
    axes[0].set_title(title, fontsize=11, loc="left")
    fig.suptitle(suptitle, fontsize=12, y=1.005, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    out = os.path.join(IMG_DIR, out_name)
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


def plot_32_per_op_kernel_dist(base):
    """§3.2 — Per-op GPU kernel duration time series, grouped by operator,
    one panel per config. Rolling-10 mean smooths the body; spikes are
    individual frames where the kernel ran longer than usual.
    """
    _grouped_time_series(
        value_key="kernel_sum_ms",
        ylabel="kernel duration (ms)",
        title="x = execution index grouped by operator   |   raw per-frame",
        suptitle=("§3.2 — Per-op GPU kernel duration. "
                  "nGC kernels are fast typically (full GPU serially via BGL) but tail-spikes from contention; "
                  "pGC kernels are slower per-op (smaller partition) with tight body"),
        out_name="gc_32_per_op_kernel_dist.png",
        base=base,
    )


# ---------------------------------------------------------------------------
# §3.3 Queueing delay  (kernel.start_ts − ::launch.start_ts)
# ---------------------------------------------------------------------------

def fetch_one_frame_gantt(path, raw_idx):
    """Return per-op spans for one frame: (op, tick_s, tick_e, launch_s, launch_e,
    kern_s, kern_e) in ms relative to the earliest event of that frame."""
    conn = sqlite3.connect(path)
    try:
        # NVTX tick + ::launch
        nvtx = conn.execute(
            "SELECT text, start, end FROM NVTX_EVENTS "
            "WHERE text LIKE 'tick codelet:%' OR text LIKE '%::launch' "
            "ORDER BY start"
        ).fetchall()
        # GPU kernels with op tag from shortName
        kerns = conn.execute(
            "SELECT s.value, k.start, k.end "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON k.shortName = s.id "
            "WHERE s.value LIKE 'microbench%Kernel' "
            "ORDER BY k.start"
        ).fetchall()
    finally:
        conn.close()

    tick_by_op = defaultdict(list)
    launch_by_op = defaultdict(list)
    for text, s, e in nvtx:
        if text.startswith("tick codelet: "):
            tick_by_op[text.replace("tick codelet: ", "").strip()].append((s, e))
        elif text.endswith("::launch"):
            launch_by_op[text.replace("::launch", "")].append((s, e))
    kern_by_op = defaultdict(list)
    for name, s, e in kerns:
        op = name.replace("microbench", "").replace("Kernel", "")
        kern_by_op[op].append((s, e))

    rows = []
    for op in OPS:
        if raw_idx >= len(tick_by_op[op]) or raw_idx >= len(launch_by_op[op]) \
           or raw_idx >= len(kern_by_op[op]):
            continue
        ts, te = tick_by_op[op][raw_idx]
        ls, le = launch_by_op[op][raw_idx]
        ks, ke = kern_by_op[op][raw_idx]
        rows.append((op, ts, te, ls, le, ks, ke))
    if not rows:
        return []
    base_ns = min(r[1] for r in rows)
    return [(op, (ts-base_ns)/1e6, (te-base_ns)/1e6, (ls-base_ns)/1e6,
             (le-base_ns)/1e6, (ks-base_ns)/1e6, (ke-base_ns)/1e6)
            for (op, ts, te, ls, le, ks, ke) in rows]


def plot_33_queueing_delay_stacked(base):
    """§3.3 — Stacked breakdown of per-op time: CPU compute | queue wait | GPU kernel.

    For each (config, op), compute the MEDIAN across post-warmup frames of:
      - CPU compute duration:   te - ts
      - Queueing wait duration: max(0, ks - te)
      - GPU kernel duration:    ke - ks
    Draw 3 horizontal panels (one per config). 5 stacked bars per panel (one
    per op). The red queue layer is the §3.3 story: large under nGC, ≈0 under
    pGC for parallel-eligible ops.
    """
    from matplotlib.patches import Patch

    # Build (op, config) -> (cpu_med, queue_med, gpu_med) in ms
    cell = {}
    for (disp, _stem, _color) in CONFIGS:
        runs = base[disp]
        seed0 = next((r for r in runs if r["seed"] == 0), runs[0])
        path = seed0["path"]
        # Need raw tick / launch / kernel intervals — bulk fetch
        conn = sqlite3.connect(path)
        try:
            nvtx_rows = conn.execute(
                "SELECT text, start, end FROM NVTX_EVENTS "
                "WHERE text LIKE 'tick codelet:%' OR text LIKE '%::launch' "
                "ORDER BY start"
            ).fetchall()
            kern_rows = conn.execute(
                "SELECT s.value, k.start, k.end "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                "JOIN StringIds s ON k.shortName = s.id "
                "WHERE s.value LIKE 'microbench%Kernel' "
                "ORDER BY k.start"
            ).fetchall()
        finally:
            conn.close()
        ticks_by_op = defaultdict(list); kern_by_op = defaultdict(list)
        for text, s, e in nvtx_rows:
            if text.startswith("tick codelet: "):
                ticks_by_op[text.replace("tick codelet: ", "").strip()].append((s, e))
        for name, s, e in kern_rows:
            op = name.replace("microbench", "").replace("Kernel", "")
            kern_by_op[op].append((s, e))
        for op in OPS:
            t = np.array(ticks_by_op[op], dtype=np.int64)
            k = np.array(kern_by_op[op], dtype=np.int64)
            n = min(len(t), len(k))
            if n == 0:
                cell[(op, disp)] = (0.0, 0.0, 0.0)
                continue
            # Apply post-warmup trim
            t = t[WARMUP:-DROP_LAST]; k = k[WARMUP:-DROP_LAST]
            n = min(len(t), len(k))
            t = t[:n]; k = k[:n]
            cpu_ms = (t[:, 1] - t[:, 0]) / 1e6
            queue_ms = np.maximum((k[:, 0] - t[:, 1]) / 1e6, 0.0)
            gpu_ms = (k[:, 1] - k[:, 0]) / 1e6
            cell[(op, disp)] = (float(np.median(cpu_ms)),
                                float(np.median(queue_ms)),
                                float(np.median(gpu_ms)))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True)
    y = np.arange(len(OPS))
    BAR_H = 0.6
    CPU_COLOR   = "#999"
    QUEUE_COLOR = "#C0392B"

    for ax, (disp, _stem, _color) in zip(axes, CONFIGS):
        for i, op in enumerate(OPS):
            cpu, q, gpu = cell[(op, disp)]
            # CPU layer
            ax.barh(i, cpu, left=0, height=BAR_H, color=CPU_COLOR,
                    edgecolor="#222", linewidth=0.6, hatch="//", zorder=2)
            # Queue layer (red — this is the §3.3 story)
            ax.barh(i, q, left=cpu, height=BAR_H, color=QUEUE_COLOR,
                    edgecolor="#222", linewidth=0.6, alpha=0.85, zorder=2)
            # GPU layer
            ax.barh(i, gpu, left=cpu + q, height=BAR_H,
                    color=PER_OP_COLORS[op], edgecolor="#222",
                    linewidth=0.6, zorder=2)
            # Annotate each segment's value (only if wide enough to fit text,
            # else put to the right of the bar in the totals area)
            total = cpu + q + gpu
            cpu_lbl = (f"{cpu*1000:.0f}µs" if cpu < 1 else f"{cpu:.1f}")
            for left, width, txt, color in [
                (0,         cpu, cpu_lbl,        "#000"),
                (cpu,       q,   f"{q:.0f}",     "#FFF"),
                (cpu + q,   gpu, f"{gpu:.0f}",   "#000"),
            ]:
                if width >= 5:
                    ax.text(left + width/2, i, txt, ha="center", va="center",
                            fontsize=8, color=color, fontweight="bold", zorder=5)
            # Total to right of bar
            ax.text(total + 1, i, f" total {total:.0f} ms", va="center",
                    ha="left", fontsize=8, color="#444", zorder=5)
        ax.set_yticks(y)
        ax.set_yticklabels(OPS, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel("Median per-op time (ms)")
        ax.set_title(disp, fontsize=11)
        ax.grid(True, axis="x", alpha=0.2)

    legend_elements = [
        Patch(facecolor=CPU_COLOR, edgecolor="#222", hatch="//",
              label="CPU compute (operator tick)"),
        Patch(facecolor=QUEUE_COLOR, edgecolor="#222",
              label="queue wait (launch → GPU exec start)"),
        Patch(facecolor="#A8D5A2", edgecolor="#222",
              label="GPU kernel"),
    ]
    fig.legend(handles=legend_elements, loc="upper center",
               ncol=3, fontsize=10, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("§3.3 — Per-op time breakdown (median): nGC every op pays a 30+ ms queue wait; "
                 "pGC eliminates the wait for parallel-eligible ops",
                 fontsize=11, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(IMG_DIR, "gc_33_queueing_delay.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


def plot_33_queueing_delay_gantt(base):
    """OLD Gantt version — left in code for reference, not called by main()."""
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(3, 3, figsize=(18, 10), sharey=False)

    x_max_global = 0
    cell_rows = {}
    for i, (disp, _stem, _color) in enumerate(CONFIGS):
        runs = base[disp]
        seed0 = next((r for r in runs if r["seed"] == 0), runs[0])
        e2e = seed0["e2e_ms"]
        targets = [("min", float(e2e.min())),
                   ("median", float(np.median(e2e))),
                   ("max", float(e2e.max()))]
        for j, (frame_label, target_e2e) in enumerate(targets):
            post_idx = int(np.argmin(np.abs(e2e - target_e2e)))
            raw_idx = WARMUP + post_idx
            rows = fetch_one_frame_gantt(seed0["path"], raw_idx)
            cell_rows[(i, j)] = (rows, target_e2e, frame_label, disp)
            if rows:
                x_max_global = max(x_max_global, max(r[6] for r in rows))

    BAR_H = 0.62
    # Min visible width for CPU bars (in data units = ms). Async ops have
    # CPU work of microseconds; below this threshold we render a thin stripe
    # so the CPU activity is still visible at frame scale (~100 ms width).
    # The text shows the REAL duration so the eye-catching stripe doesn't lie.
    MIN_CPU_W_MS = 1.5
    op_idx = {op: k for k, op in enumerate(OPS)}

    for (i, j), (rows, e2e_v, frame_label, disp) in cell_rows.items():
        ax = axes[i][j]
        for (op, ts, te, ls, le, ks, ke) in rows:
            y = op_idx[op]
            color = PER_OP_COLORS[op]
            cpu_w_real = te - ts
            gpu_w_real = ke - ks
            cpu_w_render = max(cpu_w_real, MIN_CPU_W_MS)
            # CPU tick body — dark grey hatched, prominent border
            ax.barh(y, cpu_w_render, left=ts, height=BAR_H,
                    color="#999", edgecolor="#222", linewidth=0.8,
                    hatch="//", zorder=2)
            # GPU kernel — solid op color
            ax.barh(y, gpu_w_real, left=ks, height=BAR_H, color=color,
                    edgecolor="#222", linewidth=0.6, zorder=1)

            # Annotations.
            # CPU duration label — LEFT of the CPU bar (right-aligned to the bar's left edge)
            cpu_label = (f"{cpu_w_real*1000:.0f} µs" if cpu_w_real < 1
                         else f"{cpu_w_real:.1f} ms")
            ax.text(ts - 0.5, y, f"{cpu_label} ", ha="right", va="center",
                    fontsize=6, color="#222", zorder=5)
            # GPU duration label — INSIDE the GPU bar (centered) if bar is
            # wide enough; otherwise to the right of the bar.
            gpu_txt = f"{gpu_w_real:.0f} ms"
            if gpu_w_real >= 8:
                ax.text(ks + gpu_w_real/2, y, gpu_txt,
                        ha="center", va="center",
                        fontsize=7, color="#222", zorder=5, fontweight="bold")
            else:
                ax.text(ke + 0.5, y, gpu_txt, ha="left", va="center",
                        fontsize=6, color="#222", zorder=5)
            # Queueing delay in the gap (red, between CPU end and GPU start)
            gap_ms = ks - te
            if gap_ms > 1.5:
                ax.text((te + ks) / 2, y, f"Δ{gap_ms:.0f}",
                        ha="center", va="center",
                        fontsize=7, color="#C0392B", fontweight="bold",
                        bbox=dict(facecolor="#F5F5F0", edgecolor="#C0392B",
                                  linewidth=0.6, pad=1.2),
                        zorder=6)
        ax.set_yticks(list(range(len(OPS))))
        if j == 0:
            ax.set_yticklabels(OPS, fontsize=10)
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_xlim(-2, x_max_global * 1.02)
        ax.set_ylim(len(OPS) - 0.4, -0.6)
        if i == 2:
            ax.set_xlabel("Time within frame (ms)")
        ax.set_title(f"{disp} — {frame_label} E2E ({e2e_v:.1f} ms)",
                     fontsize=10, loc="left")
        ax.grid(True, axis="x", alpha=0.2)

    legend_elements = [
        Patch(facecolor="#999", edgecolor="#222", hatch="//",
              label="operator CPU compute (min width 1.5 ms for visibility)"),
        Patch(facecolor="#A8D5A2", edgecolor="#222", label="GPU kernel"),
    ]
    axes[0][0].legend(handles=legend_elements, loc="upper right", fontsize=9)
    fig.suptitle(
        "§3.3 — Per-op CPU and GPU spans on the same row. "
        "Whitespace between CPU bar (hatched) and GPU bar = queueing delay",
        fontsize=11, y=1.005)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    out = os.path.join(IMG_DIR, "gc_33_queueing_delay.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


def plot_33_queueing_delay(base):
    """§3.3 — Per-op queueing delay (kernel.start − ::launch.start), time series
    grouped by operator, one panel per config, rolling-10 mean. Same layout
    as §3.2 but value = launch→GPU-execution-start gap.

    Uses symlog y-axis because the values span 0.02 ms (pGC fast paths)
    to 30+ ms (nGC and stream-dependency waits).
    """
    _grouped_time_series(
        value_key="q_delay_ms",
        ylabel="queueing delay (ms, symlog)",
        title="x = execution index grouped by operator   |   raw per-frame   |   y = symlog",
        suptitle=("§3.3 — Per-op queueing delay (kernel.start − ::launch.start) over time. "
                  "nGC: all ops 30+ ms.  GC: Source/Mid2/Mid3 launch in 0.02 ms; "
                  "Mid1+Sink stay at 30 ms (CUDA stream-dependency waits, not BGL)"),
        out_name="gc_33_queueing_delay.png",
        base=base,
        use_symlog=True,
        linthresh=0.05,
    )


# ---------------------------------------------------------------------------
# §3.4 spin=0 vs spin=60: equal beats proportional
# ---------------------------------------------------------------------------

def plot_34_partition_failure(base, spin60):
    """4-group grouped bar chart: med / p99 / max E2E for {equal, proportional}
    × {spin=0, spin=60}. Each bar = mean across seeds, error bar = spread.
    Crossover story: proportional wins at spin=0, equal wins at spin=60.
    """
    panels = [
        ("equal",        "pGC equal",        "#E8C77E"),
        ("proportional", "pGC proportional", "#A8D5A2"),
    ]
    stats = ["median", "p99", "max"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=False)
    bar_w = 0.35
    x = np.arange(len(panels))   # 2 partitions

    for ax, stat in zip(axes, stats):
        spin0_vals, spin0_err_lo, spin0_err_hi = [], [], []
        spin60_vals, spin60_err_lo, spin60_err_hi = [], [], []
        for (_col, disp, _color) in panels:
            s0_per_seed = [getattr(np, f"percentile" if stat=="p99" else stat)(r["e2e_ms"], 99) if stat=="p99"
                           else (np.median(r["e2e_ms"]) if stat=="median" else np.max(r["e2e_ms"]))
                           for r in base[disp]]
            spin0_vals.append(np.mean(s0_per_seed))
            spin0_err_lo.append(np.mean(s0_per_seed) - min(s0_per_seed))
            spin0_err_hi.append(max(s0_per_seed) - np.mean(s0_per_seed))

            s60_runs = spin60.get((disp, 60), [])
            if s60_runs:
                s60_per_seed = [(np.median(r["e2e_ms"]) if stat=="median"
                                 else np.percentile(r["e2e_ms"], 99) if stat=="p99"
                                 else np.max(r["e2e_ms"])) for r in s60_runs]
                spin60_vals.append(np.mean(s60_per_seed))
                spin60_err_lo.append(np.mean(s60_per_seed) - min(s60_per_seed))
                spin60_err_hi.append(max(s60_per_seed) - np.mean(s60_per_seed))
            else:
                spin60_vals.append(0); spin60_err_lo.append(0); spin60_err_hi.append(0)

        ax.bar(x - bar_w/2, spin0_vals, bar_w,
               yerr=[spin0_err_lo, spin0_err_hi],
               color="#E8C77E", edgecolor="#333", linewidth=0.6,
               error_kw={"ecolor":"#444","lw":1.0,"capsize":3},
               label="spin=0 ms")
        ax.bar(x + bar_w/2, spin60_vals, bar_w,
               yerr=[spin60_err_lo, spin60_err_hi],
               color="#C26A6A", edgecolor="#333", linewidth=0.6,
               error_kw={"ecolor":"#444","lw":1.0,"capsize":3},
               label="spin=60 ms")
        for i, (v0, v60) in enumerate(zip(spin0_vals, spin60_vals)):
            ax.text(i - bar_w/2, v0 + 1, f"{v0:.1f}", ha="center", fontsize=8)
            ax.text(i + bar_w/2, v60 + 1, f"{v60:.1f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(["pGC\nequal", "pGC\nproportional"])
        ax.set_title(f"E2E {stat}", fontsize=10, loc="left")
        ax.set_ylabel("ms")
        # Add 15% headroom so the legend (placed below the title) doesn't
        # cover the spin=60 bar.
        ymax = max(max(spin0_vals), max(spin60_vals)) * 1.18
        ax.set_ylim(0, ymax)
        if stat == "median":
            ax.legend(loc="upper left", fontsize=8, framealpha=0.95)
    fig.suptitle(
        "§3.4 — Crossover: proportional wins at spin=0, equal wins at spin=60 (Mid3 has 28 vs 46 SMs)",
        fontsize=11, y=1.02)
    out = os.path.join(IMG_DIR, "gc_34_partition_failure.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    print("Loading base profiles ...")
    base = load_all_base()
    print("Loading spin=60 profiles ...")
    spin60 = load_all_spin60()
    print("Plotting ...")
    plot_31_e2e_distribution(base)
    plot_32_per_op_kernel_dist(base)
    plot_33_queueing_delay(base)
    plot_34_partition_failure(base, spin60)
    print("Done.")


if __name__ == "__main__":
    main()
