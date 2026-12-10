#!/usr/bin/env python3
"""Extract matched Greedy reference operator times from an Nsight SQLite profile."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


WRAPPED_OPS = [
    "plax_cham_pre",
    "aortic_ste_pre",
    "b_mode_pers_pre",
    "plax_inference",
    "aortic_inference",
    "bmode_inference",
    "multiai_postprocessor",
    "holoviz",
]
OUTER_TICK_OPS = ["replayer", "visualizer_icardio"]
OPS = ["replayer", *WRAPPED_OPS[:-1], "visualizer_icardio", "holoviz"]
DROP_FIRST = 65
DROP_LAST = 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    connection = sqlite3.connect(args.profile)
    try:
        tick_rows = connection.execute(
            "SELECT text, start, end FROM NVTX_EVENTS "
            "WHERE text IN ('tick codelet: replayer', "
            "'tick codelet: visualizer_icardio') ORDER BY start"
        ).fetchall()
        compute_rows = connection.execute(
            "SELECT text, start, end FROM NVTX_EVENTS "
            "WHERE text LIKE 'random_offset.compute op=%' ORDER BY start"
        ).fetchall()
    finally:
        connection.close()

    durations = {op: [] for op in OPS}
    for text, start, end in tick_rows:
        op = text.removeprefix("tick codelet: ")
        if op in OUTER_TICK_OPS:
            durations[op].append((end - start) / 1e6)
    for text, start, end in compute_rows:
        fields = dict(
            item.split("=", 1) for item in text.split()[1:] if "=" in item
        )
        op = fields.get("op")
        if op in WRAPPED_OPS:
            durations[op].append((end - start) / 1e6)

    output = []
    for op in OPS:
        expected = args.frames + (1 if op == "replayer" else 0)
        values = np.asarray(durations[op], dtype=float)
        if len(values) != expected:
            raise RuntimeError(f"{op}: observed {len(values)} ticks; expected {expected}")
        retained = values[DROP_FIRST:-DROP_LAST]
        output.append({
            "seed": args.seed,
            "op_name": op,
            "max_ms": float(retained.max()),
            "p99_ms": float(np.percentile(retained, 99)),
            "median_ms": float(np.median(retained)),
            "n_ticks": len(retained),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output).to_csv(args.output, index=False)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
