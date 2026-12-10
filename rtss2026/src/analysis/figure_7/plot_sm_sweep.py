#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_sm_sweep(csv_path: Path, out_path: Path, metric: str):
    df = pd.read_csv(csv_path)

    required = {
        "op_name",
        "sm_count",
        "seed",
        "kernel_time_median_ms",
        "kernel_time_max_ms",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")

    agg_fn = "max" if metric == "kernel_time_max_ms" else "mean"

    grouped = (
        df.groupby(["op_name", "sm_count"], as_index=False)
        .agg(
            latency_ms=(metric, agg_fn),
            n_trials=("seed", "nunique"),
        )
    )

    min_sm = grouped["sm_count"].min()
    sorting_df = grouped[grouped["sm_count"] == min_sm].sort_values(
        "latency_ms",
        ascending=False,
    )

    ordered_ops = [
        op for op in sorting_df["op_name"]
        if "holoviz" not in op.lower()
        and op.lower() != "visualizer_icardio"
    ]

    fig, ax = plt.subplots(figsize=(9, 6.5))

    for op_name in ordered_ops:
        sub = grouped[grouped["op_name"] == op_name].sort_values("sm_count")

        if "inference" in op_name.lower():
            ls = "-"
        elif "_pre" in op_name.lower():
            ls = "--"
        else:
            ls = ":"

        ax.plot(
            sub["sm_count"].to_numpy(),
            sub["latency_ms"].to_numpy(),
            marker="o",
            markersize=3,
            linewidth=1.5,
            linestyle=ls,
            label=op_name,
        )

    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_xlim(grouped["sm_count"].max(), grouped["sm_count"].min())
    ax.invert_xaxis()
    ax.tick_params(axis="both", labelsize=12)
    ax.set_xlabel("Allocated SM count", fontsize=16)
    ax.set_ylabel("Max kernel execution time (ms, log scale)", fontsize=16)
    ax.legend(
        fontsize=12,
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        columnspacing=1.2,
        handlelength=2.0,
        labelspacing=0.5,
    )

    fig.subplots_adjust(bottom=0.20, top=0.96, left=0.13, right=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(
        out_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05,
    )

    plt.close(fig)

    print(f"Saved plot to {out_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("csv", type=Path)

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/saved/figures/figure_7.png"),
    )

    parser.add_argument(
        "--metric",
        choices=["kernel_time_median_ms", "kernel_time_max_ms"],
        default="kernel_time_max_ms",
    )

    args = parser.parse_args()

    plot_sm_sweep(
        csv_path=args.csv,
        out_path=args.out,
        metric=args.metric,
    )


if __name__ == "__main__":
    main()
