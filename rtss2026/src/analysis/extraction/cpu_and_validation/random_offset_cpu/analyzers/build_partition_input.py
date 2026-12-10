#!/usr/bin/env python3
"""Build the random-offset CPU profile in the partition-search CSV contract.

The partition search consumes this wide per-operator table:

  op_name, lockstep_max_ms, reference_max_ms,
  lockstep_p99_ms, reference_p99_ms,
  lockstep_median_ms, reference_median_ms,
  n_seeds, n_ticks_per_seed

``reference_*`` comes from the matched Greedy profile in the same batch.
``lockstep_*`` stores the larger of the matched reference and random-offset
measurements for each operator. The legacy column names remain unchanged for
consumer compatibility.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


ALL_OPS = [
    "replayer",
    "plax_cham_pre",
    "aortic_ste_pre",
    "b_mode_pers_pre",
    "plax_inference",
    "aortic_inference",
    "bmode_inference",
    "multiai_postprocessor",
    "visualizer_icardio",
    "holoviz",
]
OFFSET_OPS = {
    "plax_cham_pre",
    "aortic_ste_pre",
    "b_mode_pers_pre",
    "plax_inference",
    "aortic_inference",
    "bmode_inference",
    "multiai_postprocessor",
    "holoviz",
}
PAPER_OPS = [
    "plax_cham_pre",
    "aortic_ste_pre",
    "b_mode_pers_pre",
    "plax_inference",
    "aortic_inference",
    "bmode_inference",
    "multiai_postprocessor",
]
DISPLAY_NAMES = {
    "plax_cham_pre": "PLAX Preprocessor",
    "aortic_ste_pre": "Aortic Preprocessor",
    "b_mode_pers_pre": "B-mode Preprocessor",
    "plax_inference": "PLAX Inference",
    "aortic_inference": "Aortic Inference",
    "bmode_inference": "B-mode Inference",
    "multiai_postprocessor": "Multi AI Postprocessor",
}

WIDE_COLUMNS = [
    "op_name",
    "lockstep_max_ms",
    "reference_max_ms",
    "lockstep_p99_ms",
    "reference_p99_ms",
    "lockstep_median_ms",
    "reference_median_ms",
    "n_seeds",
    "n_ticks_per_seed",
]
WARMUP = 65
OUTLIER_THRESH_MS = 50.0


def atomic_dataframe(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def normalize_reference(frame: pd.DataFrame) -> pd.DataFrame:
    if set(WIDE_COLUMNS) <= set(frame.columns):
        normalized = frame.copy()
    else:
        required = {"seed", "op_name", "max_ms", "p99_ms", "median_ms", "n_ticks"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"reference CSV lacks columns: {sorted(missing)}")
        if frame[["seed", "op_name"]].duplicated().any():
            raise ValueError("reference CSV contains duplicate seed/operator rows")
        normalized = frame.groupby("op_name", as_index=False).agg(
            reference_max_ms=("max_ms", "max"),
            reference_p99_ms=("p99_ms", "mean"),
            reference_median_ms=("median_ms", "mean"),
            n_seeds=("seed", "nunique"),
            n_ticks_per_seed=("n_ticks", "mean"),
        )
    if frame.op_name.duplicated().any():
        if set(WIDE_COLUMNS) <= set(frame.columns):
            raise ValueError("reference CSV contains duplicate operators")
    absent = set(ALL_OPS) - set(normalized.op_name)
    if absent:
        raise ValueError(f"reference CSV lacks operators: {sorted(absent)}")
    return normalized.set_index("op_name")


def load_reference(path: Path) -> pd.DataFrame:
    return normalize_reference(pd.read_csv(path))


def load_offset_stats(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"seed", "op_name", "max_ms", "p99_ms", "median_ms", "n_ticks"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"random-offset CSV lacks columns: {sorted(missing)}")
    if frame[["seed", "op_name"]].duplicated().any():
        raise ValueError("random-offset CSV contains duplicate seed/operator rows")
    absent = OFFSET_OPS - set(frame.op_name)
    if absent:
        raise ValueError(f"random-offset CSV lacks measured operators: {sorted(absent)}")
    return frame


def aggregate_offset_stats(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Match the historical builder: max of maxima, mean p99 and median."""
    output = {}
    for op in sorted(OFFSET_OPS):
        rows = frame[frame.op_name == op]
        output[op] = {
            "max_ms": float(rows.max_ms.max()),
            "p99_ms": float(rows.p99_ms.mean()),
            "median_ms": float(rows.median_ms.mean()),
            "n_ticks": int(round(rows.n_ticks.mean())),
        }
    return output


def load_unwrapped_tick_stats(sqlites: list[Path]) -> dict[str, dict[str, float]]:
    """Apply the historical tick rule to operators outside the offset wrapper."""
    pooled: dict[str, list[np.ndarray]] = defaultdict(list)
    for path in sqlites:
        connection = sqlite3.connect(path)
        try:
            rows = connection.execute(
                "SELECT text, start, end FROM NVTX_EVENTS "
                "WHERE text IN ('tick codelet: replayer', "
                "'tick codelet: visualizer_icardio') ORDER BY start"
            ).fetchall()
        finally:
            connection.close()
        by_op: dict[str, list[float]] = defaultdict(list)
        for text, start, end in rows:
            by_op[text.replace("tick codelet: ", "")].append((end - start) / 1e6)
        for op in ("replayer", "visualizer_icardio"):
            values = np.asarray(by_op[op], dtype=float)
            if len(values) <= WARMUP + 1:
                raise ValueError(f"{path}: too few {op} ticks")
            values = values[WARMUP:-1]
            values = values[values <= OUTLIER_THRESH_MS]
            if not len(values):
                raise ValueError(f"{path}: no retained {op} ticks")
            pooled[op].append(values)
    return {
        op: {
            "max_ms": float((values := np.concatenate(parts)).max()),
            "p99_ms": float(np.percentile(values, 99)),
            "median_ms": float(np.median(values)),
            "n_ticks": int(round(np.mean([len(part) for part in parts]))),
        }
        for op, parts in pooled.items()
    }


def build_wide(
    offset: pd.DataFrame,
    reference: pd.DataFrame,
    sqlites: list[Path] | None = None,
) -> pd.DataFrame:
    concurrent = aggregate_offset_stats(offset)
    if sqlites:
        concurrent.update(load_unwrapped_tick_stats(sqlites))
    else:
        for op in ("replayer", "visualizer_icardio"):
            baseline = reference.loc[op]
            concurrent[op] = {
                "max_ms": float(baseline.get("lockstep_max_ms", baseline.reference_max_ms)),
                "p99_ms": float(baseline.get("lockstep_p99_ms", baseline.reference_p99_ms)),
                "median_ms": float(
                    baseline.get("lockstep_median_ms", baseline.reference_median_ms)
                ),
                "n_ticks": int(baseline.n_ticks_per_seed),
            }
    n_seeds = int(offset.seed.nunique())
    rows = []
    for op in ALL_OPS:
        baseline = reference.loc[op]
        current = concurrent[op]
        reference_max = float(baseline.reference_max_ms)
        reference_p99 = float(baseline.reference_p99_ms)
        reference_median = float(baseline.reference_median_ms)
        rows.append({
            "op_name": op,
            "lockstep_max_ms": round(max(current["max_ms"], reference_max), 4),
            "reference_max_ms": round(reference_max, 4),
            "lockstep_p99_ms": round(max(current["p99_ms"], reference_p99), 4),
            "reference_p99_ms": round(reference_p99, 4),
            "lockstep_median_ms": round(max(current["median_ms"], reference_median), 4),
            "reference_median_ms": round(reference_median, 4),
            "n_seeds": n_seeds,
            "n_ticks_per_seed": int(current["n_ticks"]),
        })
    return pd.DataFrame(rows, columns=WIDE_COLUMNS)


def build_overhead(wide: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in wide[wide.op_name.isin(OFFSET_OPS)].itertuples(index=False):
        for stat in ("max_ms", "p99_ms", "median_ms"):
            rows.append({
                "kind": "op",
                "name": row.op_name,
                "stat": stat,
                "overhead": getattr(row, f"lockstep_{stat}")
                - getattr(row, f"reference_{stat}"),
                "unit": "ms",
            })
    return pd.DataFrame(rows, columns=["kind", "name", "stat", "overhead", "unit"])


def build_paper_table(wide: pd.DataFrame) -> pd.DataFrame:
    indexed = wide.set_index("op_name")
    rows = []
    for op in PAPER_OPS:
        independent = float(indexed.loc[op, "reference_max_ms"])
        concurrent = float(indexed.loc[op, "lockstep_max_ms"])
        rows.append({
            "operator": DISPLAY_NAMES[op],
            "independent_max_ms": round(independent, 2),
            "concurrent_random_offset_max_ms": round(concurrent, 2),
            "slowdown": round(concurrent / independent, 4) if independent else math.inf,
        })
    return pd.DataFrame(rows)


def write_latex_table(table: pd.DataFrame, output: Path) -> None:
    lines = [
        r"\begin{tabular}{@{}lcc@{}}",
        r"\toprule",
        r"\textbf{Operator} & \textbf{Independent} & \textbf{Concurrent} \\",
        r"\midrule",
    ]
    for row in table.itertuples(index=False):
        name = row.operator.replace("&", r"\&")
        lines.append(
            f"{name} & {row.independent_max_ms:.2f} & "
            f"{row.concurrent_random_offset_max_ms:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", dir=output.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text("\n".join(lines))
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def plot_comparison(table: pd.DataFrame, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [name.replace(" ", "\n") for name in table.operator]
    x = np.arange(len(table))
    width = 0.38
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10.5, 4.2))
    try:
        axis.bar(x - width / 2, table.independent_max_ms, width, label="Independent")
        axis.bar(
            x + width / 2,
            table.concurrent_random_offset_max_ms,
            width,
            label="Concurrent, random offsets",
        )
        axis.set_ylabel("Maximum CPU execution time (ms)")
        axis.set_xticks(x, labels)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)
        figure.tight_layout()
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{output.stem}.", suffix=output.suffix, dir=output.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            figure.savefig(temporary, dpi=180, format=output.suffix.lstrip("."))
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--raw-results",
        type=Path,
        required=True,
        help="directory containing the random-offset SQLite profile",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="matched Greedy reference_per_op.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = args.results.resolve()
    raw_results = args.raw_results.resolve()
    output = (args.output_dir or results).resolve()
    per_op_path = results / "random_offset_per_op.csv"
    sqlites = sorted(raw_results.glob("profile_random_offset_event_nGC_seed*.sqlite"))
    if not sqlites:
        raise SystemExit(f"no full random-offset SQLite profiles under {results}")
    wide = build_wide(
        load_offset_stats(per_op_path), load_reference(args.reference), sqlites
    )
    overhead = build_overhead(wide)
    table = build_paper_table(wide)
    atomic_dataframe(output / "multiai_overhead_per_op.csv", wide)
    atomic_dataframe(output / "operator_overhead.csv", overhead)
    atomic_dataframe(output / "paper_cpu_contention_table.csv", table)
    write_latex_table(table, output / "cpu_contention_table.tex")
    plot_comparison(table, output / "cpu_contention_comparison.png")
    print(f"wrote historical-contract CPU outputs to {output}")


if __name__ == "__main__":
    main()
