#!/usr/bin/env python3
"""Append visualizer_icardio GPU-time summaries to a fresh isolated sweep.

The eight-operator analyzer omits this application operator. This script reads
the same isolated-sweep SQLite profiles, extracts the omitted rows, and appends them to the
fresh baseline without changing its bytes.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import io
import json
import os
import sqlite3
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from math import floor
from pathlib import Path
from typing import Iterable, Sequence


VISUALIZER_OP = "visualizer_icardio"
WARMUP_TICKS = 50
TAIL_TICKS = 1
EXPECTED_KEYS = 92
EXPECTED_BASELINE_OPS = 8
BASELINE_OPS = {
    "plax_inference",
    "aortic_inference",
    "bmode_inference",
    "plax_cham_pre",
    "aortic_ste_pre",
    "b_mode_pers_pre",
    "multiai_postprocessor",
    "holoviz",
}
EXPECTED_PROFILE_KEYS = (
    {(sm_count, 1) for sm_count in range(2, 143, 2)}
    | {
        (sm_count, seed)
        for sm_count in (12, 14, 60, 80, 100, 120, 140)
        for seed in (2, 3, 4)
    }
)
CSV_FIELDS = [
    "op_name",
    "sm_count",
    "seed",
    "kernel_time_median_ms",
    "kernel_time_p95_ms",
    "kernel_time_p99_ms",
    "kernel_time_p99_9_ms",
    "kernel_time_max_ms",
    "n_kernels",
]


class AugmentationError(RuntimeError):
    """Raised when the historical baseline cannot be augmented safely."""


@dataclass(frozen=True)
class Baseline:
    raw_bytes: bytes
    rows: list[dict[str, str]]
    keys: list[tuple[int, int]]
    line_ending: str


@dataclass(frozen=True)
class VisualizerSummary:
    median_ms: float
    p95_ms: float
    p99_ms: float
    p99_9_ms: float
    max_ms: float
    nonzero_ticks: int

    def as_csv_row(self, sm_count: int, seed: int) -> dict[str, object]:
        return {
            "op_name": VISUALIZER_OP,
            "sm_count": sm_count,
            "seed": seed,
            "kernel_time_median_ms": self.median_ms,
            "kernel_time_p95_ms": self.p95_ms,
            "kernel_time_p99_ms": self.p99_ms,
            "kernel_time_p99_9_ms": self.p99_9_ms,
            "kernel_time_max_ms": self.max_ms,
            # Historical naming is retained.  This is the number of retained
            # ticks with nonzero attributed GPU duration, not a kernel count.
            "n_kernels": self.nonzero_ticks,
        }


def _detect_line_ending(raw: bytes) -> str:
    first_newline = raw.find(b"\n")
    if first_newline > 0 and raw[first_newline - 1:first_newline] == b"\r":
        return "\r\n"
    return "\n"


def load_and_validate_baseline(path: Path) -> Baseline:
    if not path.is_file():
        raise AugmentationError(f"baseline CSV does not exist: {path}")

    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AugmentationError(f"baseline CSV is not UTF-8: {path}") from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if reader.fieldnames != CSV_FIELDS:
        raise AugmentationError(
            f"unexpected baseline header: {reader.fieldnames!r}; expected {CSV_FIELDS!r}"
        )
    rows = list(reader)
    if not rows:
        raise AugmentationError("baseline CSV has no data rows")
    if any(None in row or None in row.values() for row in rows):
        raise AugmentationError("baseline CSV contains malformed rows")

    ordered_keys: list[tuple[int, int]] = []
    seen_keys: set[tuple[int, int]] = set()
    seen_rows: set[tuple[int, int, str]] = set()
    operators: set[str] = set()
    operators_by_key: dict[tuple[int, int], set[str]] = defaultdict(set)

    for row_number, row in enumerate(rows, start=2):
        try:
            sm_count = int(row["sm_count"])
            seed = int(row["seed"])
        except (TypeError, ValueError) as exc:
            raise AugmentationError(
                f"baseline row {row_number} has a non-integer SM count or seed"
            ) from exc
        if sm_count <= 0 or seed < 0:
            raise AugmentationError(
                f"baseline row {row_number} has invalid key ({sm_count}, {seed})"
            )

        operator = row["op_name"]
        if not operator:
            raise AugmentationError(f"baseline row {row_number} has an empty operator")
        if operator == VISUALIZER_OP:
            raise AugmentationError(
                f"baseline already contains {VISUALIZER_OP}; refusing to append duplicates"
            )

        key = (sm_count, seed)
        row_key = (sm_count, seed, operator)
        if row_key in seen_rows:
            raise AugmentationError(f"duplicate baseline row for {row_key}")
        seen_rows.add(row_key)
        operators.add(operator)
        operators_by_key[key].add(operator)
        if key not in seen_keys:
            seen_keys.add(key)
            ordered_keys.append(key)

    if set(ordered_keys) != EXPECTED_PROFILE_KEYS:
        missing = sorted(EXPECTED_PROFILE_KEYS - set(ordered_keys))
        extra = sorted(set(ordered_keys) - EXPECTED_PROFILE_KEYS)
        raise AugmentationError(
            f"baseline profile keys differ from the {len(EXPECTED_PROFILE_KEYS)}-key contract: "
            f"missing={missing[:8]}, extra={extra[:8]}"
        )
    if operators != BASELINE_OPS:
        raise AugmentationError(
            f"baseline operators={sorted(operators)}; expected={sorted(BASELINE_OPS)}"
        )
    for key in ordered_keys:
        if operators_by_key[key] != operators:
            missing = sorted(operators - operators_by_key[key])
            extra = sorted(operators_by_key[key] - operators)
            raise AugmentationError(
                f"incomplete baseline coverage for {key}: missing={missing}, extra={extra}"
            )

    expected_rows = EXPECTED_KEYS * EXPECTED_BASELINE_OPS
    if len(rows) != expected_rows:
        raise AugmentationError(
            f"baseline has {len(rows)} rows; expected exactly {expected_rows}"
        )

    return Baseline(
        raw_bytes=raw,
        rows=rows,
        keys=ordered_keys,
        line_ending=_detect_line_ending(raw),
    )


def profile_path(results_dir: Path, sm_count: int, seed: int) -> Path:
    return results_dir / f"profile_sweep_sm{sm_count}_seed{seed}.sqlite"


def validate_profile_coverage(
    results_dir: Path, keys: Sequence[tuple[int, int]]
) -> dict[tuple[int, int], Path]:
    profiles = {key: profile_path(results_dir, *key) for key in keys}
    missing = [str(path) for path in profiles.values() if not path.is_file()]
    if missing:
        preview = "\n  ".join(missing[:10])
        suffix = f"\n  ... and {len(missing) - 10} more" if len(missing) > 10 else ""
        raise AugmentationError(
            f"missing {len(missing)} corresponding historical SQLite profile(s):\n  "
            f"{preview}{suffix}"
        )
    actual = {
        path.name
        for path in results_dir.glob("profile_sweep_sm*_seed*.sqlite")
    }
    expected = {path.name for path in profiles.values()}
    if actual != expected:
        extra = sorted(actual - expected)
        raise AugmentationError(
            f"unexpected isolated SQLite profiles beside the "
            f"{len(EXPECTED_PROFILE_KEYS)}-key set: {extra[:10]}"
        )
    return profiles


def _require_schema(connection: sqlite3.Connection, path: Path) -> None:
    required = {
        "NVTX_EVENTS": {"text", "start", "end", "globalTid"},
        "CUPTI_ACTIVITY_KIND_RUNTIME": {
            "start", "end", "globalTid", "correlationId"
        },
        "CUPTI_ACTIVITY_KIND_KERNEL": {"start", "end", "correlationId"},
    }
    cursor = connection.cursor()
    for table, columns in required.items():
        exists = cursor.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        if exists is None:
            raise AugmentationError(f"{path}: missing SQLite table {table}")
        actual = {row[1] for row in cursor.execute(f'PRAGMA table_info("{table}")')}
        missing = sorted(columns - actual)
        if missing:
            raise AugmentationError(f"{path}: {table} missing columns {missing}")


def _assign_runtime_calls_to_ticks(
    ticks: Sequence[tuple[int, int, int]],
    runtime_rows: Iterable[tuple[int, int, int]],
    path: Path,
) -> dict[int, int]:
    """Map runtime correlation IDs to retained tick indices by thread and start."""
    ticks_by_tid: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for tick_index, (start, end, global_tid) in enumerate(ticks):
        ticks_by_tid[int(global_tid)].append((int(start), int(end), tick_index))
    for values in ticks_by_tid.values():
        values.sort()

    starts_by_tid = {
        global_tid: [start for start, _, _ in values]
        for global_tid, values in ticks_by_tid.items()
    }
    correlation_to_tick: dict[int, int] = {}
    for runtime_start, global_tid, correlation_id in runtime_rows:
        global_tid = int(global_tid)
        values = ticks_by_tid.get(global_tid)
        if not values:
            continue
        position = bisect.bisect_right(starts_by_tid[global_tid], int(runtime_start)) - 1
        if position < 0:
            continue
        _, tick_end, tick_index = values[position]
        if int(runtime_start) > tick_end:
            continue
        correlation_id = int(correlation_id)
        previous = correlation_to_tick.setdefault(correlation_id, tick_index)
        if previous != tick_index:
            raise AugmentationError(
                f"{path}: runtime correlationId {correlation_id} maps to multiple ticks"
            )
    return correlation_to_tick


def _fetch_correlated_kernel_sums(
    cursor: sqlite3.Cursor,
    correlation_to_tick: dict[int, int],
    tick_count: int,
    path: Path,
) -> list[int]:
    per_tick_ns = [0] * tick_count
    correlation_ids = list(correlation_to_tick)
    cursor.execute(
        "CREATE TEMP TABLE IF NOT EXISTS wanted_visualizer_correlations "
        "(correlationId INTEGER PRIMARY KEY)"
    )
    cursor.execute("DELETE FROM wanted_visualizer_correlations")
    cursor.executemany(
        "INSERT INTO wanted_visualizer_correlations(correlationId) VALUES (?)",
        ((int(correlation_id),) for correlation_id in correlation_ids),
    )
    rows = cursor.execute(
        "SELECT kernels.correlationId,kernels.start,kernels.end "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernels "
        "JOIN wanted_visualizer_correlations AS wanted "
        "ON wanted.correlationId = kernels.correlationId"
    ).fetchall()
    for correlation_id, start, end in rows:
        duration = int(end) - int(start)
        if duration < 0:
            raise AugmentationError(
                f"{path}: kernel correlationId {correlation_id} has negative duration"
            )
        per_tick_ns[correlation_to_tick[int(correlation_id)]] += duration
    return per_tick_ns


def _linear_percentile(sorted_values: Sequence[float], percentile: float) -> float:
    """Match NumPy's default linear percentile interpolation."""
    if not sorted_values:
        raise ValueError("cannot compute a percentile of an empty sequence")
    position = (len(sorted_values) - 1) * percentile / 100.0
    lower = floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return (
        float(sorted_values[lower]) * (1.0 - fraction)
        + float(sorted_values[upper]) * fraction
    )


def extract_visualizer_summary(path: Path) -> VisualizerSummary:
    if not path.is_file():
        raise AugmentationError(f"historical SQLite profile does not exist: {path}")

    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        _require_schema(connection, path)
        cursor = connection.cursor()
        tick_rows = cursor.execute(
            "SELECT start,end,globalTid FROM NVTX_EVENTS "
            "WHERE text=? ORDER BY start",
            (f"tick codelet: {VISUALIZER_OP}",),
        ).fetchall()
        if len(tick_rows) <= WARMUP_TICKS + TAIL_TICKS:
            raise AugmentationError(
                f"{path}: found {len(tick_rows)} {VISUALIZER_OP} ticks; "
                f"need more than {WARMUP_TICKS + TAIL_TICKS}"
            )
        retained_ticks = [
            (int(start), int(end), int(global_tid))
            for start, end, global_tid in tick_rows[WARMUP_TICKS:-TAIL_TICKS]
        ]
        if any(end < start for start, end, _ in retained_ticks):
            raise AugmentationError(f"{path}: visualizer NVTX tick has negative duration")

        global_tids = sorted({global_tid for _, _, global_tid in retained_ticks})
        placeholders = ",".join("?" for _ in global_tids)
        lower = min(start for start, _, _ in retained_ticks)
        upper = max(end for _, end, _ in retained_ticks)
        runtime_rows = cursor.execute(
            f"SELECT start,globalTid,correlationId "
            f"FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            f"WHERE globalTid IN ({placeholders}) AND correlationId IS NOT NULL "
            f"AND start>=? AND start<=?",
            [*global_tids, lower, upper],
        ).fetchall()
        correlation_to_tick = _assign_runtime_calls_to_ticks(
            retained_ticks, runtime_rows, path
        )
        if not correlation_to_tick:
            raise AugmentationError(
                f"{path}: no CUDA runtime calls map to retained {VISUALIZER_OP} ticks"
            )

        per_tick_ns = _fetch_correlated_kernel_sums(
            cursor, correlation_to_tick, len(retained_ticks), path
        )
        nonzero_ms = sorted(duration / 1_000_000.0 for duration in per_tick_ns if duration > 0)
        if not nonzero_ms:
            raise AugmentationError(
                f"{path}: no kernels map to retained {VISUALIZER_OP} ticks"
            )
        return VisualizerSummary(
            median_ms=_linear_percentile(nonzero_ms, 50.0),
            p95_ms=_linear_percentile(nonzero_ms, 95.0),
            p99_ms=_linear_percentile(nonzero_ms, 99.0),
            p99_9_ms=_linear_percentile(nonzero_ms, 99.9),
            max_ms=float(nonzero_ms[-1]),
            nonzero_ticks=len(nonzero_ms),
        )
    finally:
        connection.close()


def _encode_appended_rows(
    rows: Sequence[dict[str, object]], line_ending: str
) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=CSV_FIELDS,
        lineterminator=line_ending,
        extrasaction="raise",
    )
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def atomic_write_augmented_csv(
    output: Path,
    baseline: Baseline,
    appended_rows: Sequence[dict[str, object]],
) -> None:
    if output.parent != Path("") and not output.parent.is_dir():
        raise AugmentationError(f"output directory does not exist: {output.parent}")
    if len(appended_rows) != EXPECTED_KEYS:
        raise AugmentationError(
            f"refusing to write {len(appended_rows)} visualizer rows; expected {EXPECTED_KEYS}"
        )

    appended_keys = [
        (int(row["sm_count"]), int(row["seed"])) for row in appended_rows
    ]
    if len(set(appended_keys)) != EXPECTED_KEYS:
        raise AugmentationError("visualizer rows contain duplicate (SM, seed) keys")
    if set(appended_keys) != set(baseline.keys):
        missing = sorted(set(baseline.keys) - set(appended_keys))
        extra = sorted(set(appended_keys) - set(baseline.keys))
        raise AugmentationError(
            f"visualizer coverage differs from baseline: missing={missing}, extra={extra}"
        )

    prefix = baseline.raw_bytes
    separator = b"" if not prefix or prefix.endswith((b"\n", b"\r")) else baseline.line_ending.encode()
    appended = _encode_appended_rows(appended_rows, baseline.line_ending)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(prefix)
            handle.write(separator)
            handle.write(appended)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def _extract_row(job: tuple[int, int, Path]) -> dict[str, object]:
    sm_count, seed, path = job
    return extract_visualizer_summary(path).as_csv_row(sm_count, seed)


def augment_baseline(
    baseline_csv: Path, results_dir: Path, output_csv: Path, workers: int = 1
) -> None:
    baseline_csv = baseline_csv.resolve()
    results_dir = results_dir.resolve()
    output_csv = output_csv.resolve()
    if output_csv == baseline_csv:
        raise AugmentationError("output CSV must not overwrite the preserved baseline")

    baseline = load_and_validate_baseline(baseline_csv)
    profiles = validate_profile_coverage(results_dir, baseline.keys)

    jobs = [(sm_count, seed, profiles[(sm_count, seed)])
            for sm_count, seed in baseline.keys]
    if workers <= 1:
        appended_rows = [_extract_row(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            appended_rows = list(pool.map(_extract_row, jobs))

    atomic_write_augmented_csv(output_csv, baseline, appended_rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-csv", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--layout", type=Path)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    global EXPECTED_PROFILE_KEYS, EXPECTED_KEYS
    args = parse_args(argv)
    if args.layout:
        layout = json.loads(args.layout.read_text(encoding="utf-8"))
        sweep = layout["sweeps"]["isolated_sm_sweep"]
        EXPECTED_PROFILE_KEYS = (
            {(int(sm_count), 1) for sm_count in sweep["primary_sms"]}
            | {
                (int(sm_count), int(seed))
                for sm_count in sweep["repeated_sms"]
                for seed in sweep["repeated_seeds"]
            }
        )
        EXPECTED_KEYS = len(EXPECTED_PROFILE_KEYS)
    augment_baseline(args.baseline_csv, args.results_dir, args.output_csv, args.workers)
    print(
        f"wrote {args.output_csv} with {EXPECTED_KEYS * EXPECTED_BASELINE_OPS} "
        f"baseline rows and {EXPECTED_KEYS} appended {VISUALIZER_OP} rows"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
