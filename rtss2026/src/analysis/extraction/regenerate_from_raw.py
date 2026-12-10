#!/usr/bin/env python3
"""Regenerate paper inputs and validation summaries from raw Nsight SQLite."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import signal
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW_DIRECTORIES = (
    "gc_benchmark",
    "isolated_sm_sweep",
    "memory_contention_sm_sweep",
    "random_offset_cpu",
    "submitted_final_partition",
    "revised_final_partition",
)
PAPER_INPUTS = (
    "submitted_isolated_sweep_per_op.csv",
    "submitted_isolated_sweep_per_op_9ops.csv",
    "memory_contention_per_op.csv",
    "multiai_overhead_per_op.csv",
)
CHECKED_INPUTS = (
    "submitted_isolated_sweep_per_op_9ops.csv",
    "memory_contention_per_op.csv",
    "multiai_overhead_per_op.csv",
)
CSV_KEYS = {
    "submitted_isolated_sweep_per_op.csv": ("op_name", "sm_count", "seed"),
    "submitted_isolated_sweep_per_op_9ops.csv": ("op_name", "sm_count", "seed"),
    "memory_contention_per_op.csv": ("op_name", "sm_count", "seed"),
    "multiai_overhead_per_op.csv": ("op_name",),
}


class ReproductionError(RuntimeError):
    """Raised when the raw archive or a generated product is incomplete."""


SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


_PROCESS_LOCK = threading.Lock()
_ACTIVE_PROCESSES: dict[str, subprocess.Popen[str]] = {}

PHASE_MESSAGES = {
    "gc-benchmark": (
        "Regenerating Figures 2–4 from the GC benchmark profiles.",
        "The profiles are processed in parallel with the other analysis phases.",
    ),
    "gpu-sweeps": (
        "Extracting the isolated and memory-contention GPU sweep measurements.",
        "This is normally the longest analysis phase and may take several minutes.",
    ),
    "cpu-profiles": (
        "Extracting the random-offset CPU measurements.",
        "Large SQLite profiles can take several minutes to process.",
    ),
    "no-gc-validation": (
        "Extracting the no-GC end-to-end validation measurements.",
        "This runs in parallel with the other extraction phases.",
    ),
    "rta-selected-gc-validation": (
        "Extracting the selected-GC end-to-end validation measurements.",
        "This runs in parallel with the other extraction phases.",
    ),
}


def elapsed_text(seconds: float) -> str:
    rounded = int(seconds)
    minutes, remainder = divmod(rounded, 60)
    return f"{minutes}m {remainder:02d}s" if minutes else f"{remainder}s"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_raw_layout(raw_root: Path) -> dict[str, Path]:
    raw_root = raw_root.expanduser().resolve()
    if not raw_root.is_dir():
        raise ReproductionError(f"raw root does not exist: {raw_root}")
    directories = {name: raw_root / name for name in RAW_DIRECTORIES}
    # The published compact-data-v1 archive predates the public workflow
    # rename. Keep its immutable directory name as a data-format alias.
    if not directories["gc_benchmark"].is_dir():
        legacy_gc = raw_root / "controlled_gc"
        if legacy_gc.is_dir():
            directories["gc_benchmark"] = legacy_gc
    missing = [str(path) for path in directories.values() if not path.is_dir()]
    if missing:
        raise ReproductionError(
            "raw archive is missing required directories:\n  " + "\n  ".join(missing)
        )
    return directories


def validate_capture_storage(raw_root: Path, directories: dict[str, Path]) -> None:
    metadata_path = raw_root / "profile-storage.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReproductionError(f"invalid capture storage metadata: {error}") from error
    expected_metadata = {
        "full": {"schema": 1, "mode": "full", "nsys_reports_retained": True},
        "compact": {
            "schema": 1,
            "mode": "compact",
            "nsys_reports_retained": False,
        },
    }
    mode = metadata.get("mode")
    if mode not in expected_metadata or metadata != expected_metadata[mode]:
        raise ReproductionError(f"unsupported capture storage metadata: {metadata}")

    for family, directory in directories.items():
        sqlites = sorted(directory.glob("profile_*.sqlite"))
        reports = sorted(directory.glob("profile_*.nsys-rep"))
        expected_report_names = {path.with_suffix(".nsys-rep").name for path in sqlites}
        report_names = {path.name for path in reports}
        receipts_dir = directory / "profile_receipts"
        receipts = sorted(receipts_dir.glob("*.json")) if receipts_dir.is_dir() else []
        if mode == "full":
            if report_names != expected_report_names:
                raise ReproductionError(
                    f"{family}: full capture report population differs from SQLite population"
                )
            if receipts:
                raise ReproductionError(f"{family}: full capture unexpectedly has compact receipts")
            continue

        if reports:
            raise ReproductionError(f"{family}: compact capture retains Nsight reports")
        expected_receipts = {f"{path.stem}.json" for path in sqlites}
        receipt_names = {path.name for path in receipts}
        if receipt_names != expected_receipts:
            raise ReproductionError(
                f"{family}: compact receipt population mismatch; "
                f"missing={sorted(expected_receipts - receipt_names)}, "
                f"extra={sorted(receipt_names - expected_receipts)}"
            )
        for sqlite_path in sqlites:
            receipt_path = receipts_dir / f"{sqlite_path.stem}.json"
            try:
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ReproductionError(f"invalid compact receipt {receipt_path}: {error}") from error
            compact = receipt.get("compact_sqlite", {})
            report = receipt.get("nsys_report", {})
            source = receipt.get("source_sqlite", {})
            if (
                receipt.get("schema") != 1
                or receipt.get("family") != family
                or receipt.get("profile") != sqlite_path.name
                or compact.get("path") != sqlite_path.name
                or compact.get("bytes") != sqlite_path.stat().st_size
                or compact.get("sha256") != sha256(sqlite_path)
                or not isinstance(compact.get("tables"), dict)
                or not compact["tables"]
                or not isinstance(source.get("bytes"), int)
                or source["bytes"] <= 0
                or not isinstance(source.get("sha256"), str)
                or SHA256_PATTERN.fullmatch(source["sha256"]) is None
                or report.get("path") != sqlite_path.with_suffix(".nsys-rep").name
                or report.get("retained") is not False
                or not isinstance(report.get("bytes"), int)
                or report["bytes"] <= 0
                or not isinstance(report.get("sha256"), str)
                or SHA256_PATTERN.fullmatch(report["sha256"]) is None
            ):
                raise ReproductionError(f"compact receipt does not match profile: {receipt_path}")


def run(label: str, command: list[str]) -> str:
    activity, note = PHASE_MESSAGES[label]
    print(f"[analysis] {activity}", flush=True)
    print(f"[analysis] {note}", flush=True)
    started = time.monotonic()
    next_update = started + 60
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            text=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=(os.name == "posix"),
        )
        with _PROCESS_LOCK:
            _ACTIVE_PROCESSES[label] = process
        try:
            while process.poll() is None:
                time.sleep(0.5)
                now = time.monotonic()
                if now >= next_update:
                    print(
                        f"[analysis] Still working on {activity.rstrip('.').lower()} "
                        f"({elapsed_text(now - started)} elapsed).",
                        flush=True,
                    )
                    next_update = now + 60
        finally:
            with _PROCESS_LOCK:
                _ACTIVE_PROCESSES.pop(label, None)
        log.seek(0)
        stdout = log.read()
    if process.returncode:
        stdout = "\n".join(stdout.rstrip().splitlines()[-80:])
        raise subprocess.CalledProcessError(
            process.returncode,
            command,
            output=stdout,
        )
    print(
        f"[analysis] Completed {activity.rstrip('.').lower()} "
        f"in {elapsed_text(time.monotonic() - started)}.",
        flush=True,
    )
    return label


def terminate_active_processes() -> None:
    """Stop sibling extractor process groups after the first family fails."""
    with _PROCESS_LOCK:
        processes = list(_ACTIVE_PROCESSES.values())
    for process in processes:
        if process.poll() is not None:
            continue
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 5.0
    for process in processes:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass


def copy_required(source: Path, destination: Path) -> None:
    if not source.is_file() or source.stat().st_size == 0:
        raise ReproductionError(f"missing generated product: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def combine_validation(submitted: Path, revised: Path, output: Path) -> None:
    rows: list[dict[str, str]] = []
    fieldnames: list[str] | None = None
    for validation_set, path in (
        ("no_gc", submitted),
        ("rta_selected_gc", revised),
    ):
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise ReproductionError(f"empty final-validation CSV: {path}")
            if fieldnames is None:
                fieldnames = ["validation_set", *reader.fieldnames]
            for row in reader:
                rows.append({"validation_set": validation_set, **row})
    if not rows or fieldnames is None:
        raise ReproductionError("final-validation summaries contain no rows")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def output_inventory(root: Path) -> list[dict[str, object]]:
    inventory = []
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        if path.name == "verification.json" and path.parent == root:
            continue
        inventory.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return inventory


def _semantic_value_equal(left: str, right: str) -> bool:
    try:
        left_number = float(left)
        right_number = float(right)
    except ValueError:
        return left == right
    tolerance = max(1e-12, 1e-10 * max(abs(left_number), abs(right_number)))
    return abs(left_number - right_number) <= tolerance


def compare_csv(generated: Path, expected: Path, keys: tuple[str, ...]) -> dict[str, object]:
    def load(path: Path) -> tuple[list[str], dict[tuple[str, ...], dict[str, str]]]:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise ReproductionError(f"CSV has no header: {path}")
            rows: dict[tuple[str, ...], dict[str, str]] = {}
            for row in reader:
                key = tuple(row[name] for name in keys)
                if key in rows:
                    raise ReproductionError(f"duplicate key {key} in {path}")
                rows[key] = row
        return list(reader.fieldnames), rows

    generated_fields, generated_rows = load(generated)
    expected_fields, expected_rows = load(expected)
    shared_fields = sorted(set(generated_fields) & set(expected_fields))
    differences = []
    for key in sorted(set(generated_rows) & set(expected_rows)):
        for field in shared_fields:
            left = generated_rows[key][field]
            right = expected_rows[key][field]
            if not _semantic_value_equal(left, right):
                differences.append(
                    {"key": list(key), "column": field, "generated": left, "expected": right}
                )
    return {
        "generated_sha256": sha256(generated),
        "expected_sha256": sha256(expected),
        "byte_exact": sha256(generated) == sha256(expected),
        "same_columns": generated_fields == expected_fields,
        "generated_rows": len(generated_rows),
        "expected_rows": len(expected_rows),
        "generated_only_keys": len(set(generated_rows) - set(expected_rows)),
        "expected_only_keys": len(set(expected_rows) - set(generated_rows)),
        "semantic_difference_count": len(differences),
        "semantic_differences": differences[:20],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="directory containing the six canonical raw experiment directories",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new directory for derived analysis inputs and receipts",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="SQLite extraction workers used by the GPU sweep analyzers",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(5, os.cpu_count() or 1),
        help="independent experiment packages to process concurrently",
    )
    parser.add_argument(
        "--expected-inputs",
        type=Path,
        help="optional checked-input directory used only for semantic comparison",
    )
    parser.add_argument(
        "--captured",
        action="store_true",
        help="analyze a newly captured raw profile tree rather than the sealed dataset",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="analyze a runner-created tree containing captured and sealed families",
    )
    parser.add_argument(
        "--captured-family",
        action="append",
        choices=RAW_DIRECTORIES,
        default=[],
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)
    if args.workers < 1 or args.jobs < 1:
        parser.error("--workers and --jobs must be positive")
    if args.captured and args.mixed:
        parser.error("select only one of --captured and --mixed")
    if args.captured_family and not args.mixed:
        parser.error("--captured-family requires --mixed")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    raw = require_raw_layout(args.raw_root)
    fresh_input = args.captured or args.mixed
    capture_layout = None
    if fresh_input:
        captured_root = args.raw_root.expanduser().resolve()
        if args.captured:
            validate_capture_storage(captured_root, raw)
        capture_layout = captured_root / "capture-layout.json"
        try:
            layout_metadata = json.loads(capture_layout.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ReproductionError(f"invalid capture layout metadata: {error}") from error
        if layout_metadata.get("schema") != 1:
            raise ReproductionError(f"unsupported capture layout metadata: {capture_layout}")
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ReproductionError(f"refusing to overwrite output directory: {output}")

    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as name:
        work = Path(name)
        derived = work / "derived"
        figures = work / "figures"
        inputs = work / "inputs"
        validation = work / "validation"
        for path in (derived, figures, inputs, validation):
            path.mkdir()

        random_output = derived / "random_offset_cpu"
        gpu_output = derived / "gpu"
        no_gc_csv = validation / "no_gc.csv"
        rta_gc_csv = validation / "rta_selected_gc.csv"

        commands = {
            "gc-benchmark": [
                sys.executable,
                str(ROOT / "gc_benchmark/scripts/reproduce_exact.py"),
                "--raw-dir", str(raw["gc_benchmark"]),
                "--output-dir", str(figures),
            ],
            "gpu-sweeps": [
                sys.executable,
                str(ROOT / "gpu/regenerate_inputs.py"),
                "--isolated-results", str(raw["isolated_sm_sweep"]),
                "--memory-results", str(raw["memory_contention_sm_sweep"]),
                "--output", str(gpu_output),
                "--workers", str(args.workers),
            ],
            "cpu-profiles": [
                sys.executable,
                str(ROOT / "cpu_and_validation/random_offset_cpu/regenerate.py"),
                "--random-results", str(raw["random_offset_cpu"]),
                "--output", str(random_output),
            ],
            "no-gc-validation": [
                sys.executable,
                str(
                    ROOT
                    / "cpu_and_validation/submitted_final_partition/"
                    "regenerate_e2e_summary.py"
                ),
                "--results", str(raw["submitted_final_partition"]),
                "--output", str(no_gc_csv),
            ],
            "rta-selected-gc-validation": [
                sys.executable,
                str(
                    ROOT
                    / "cpu_and_validation/revised_final_partition/"
                    "regenerate_e2e_summary.py"
                ),
                "--results", str(raw["revised_final_partition"]),
                "--output", str(rta_gc_csv),
            ],
        }
        explicitly_captured = set(args.captured_family)
        captured_families = {
            name: args.captured or (args.mixed and name in explicitly_captured)
            for name in raw
        }
        if args.mixed:
            for pair in (
                ("isolated_sm_sweep", "memory_contention_sm_sweep"),
                ("submitted_final_partition", "revised_final_partition"),
            ):
                if captured_families[pair[0]] != captured_families[pair[1]]:
                    raise ReproductionError(
                        f"mixed analysis requires {pair[0]} and {pair[1]} "
                        "to come from the same source type"
                    )

        if captured_families["gc_benchmark"]:
            commands["gc-benchmark"] = [
                sys.executable,
                str(ROOT / "gc_benchmark/scripts/reproduce.py"),
                "--raw-dir", str(raw["gc_benchmark"]),
                "--output-dir", str(figures),
                "--captured",
            ]
        captured_labels = {
            "gpu-sweeps": captured_families["isolated_sm_sweep"],
            "cpu-profiles": captured_families["random_offset_cpu"],
            "no-gc-validation": captured_families["submitted_final_partition"],
            "rta-selected-gc-validation": captured_families["revised_final_partition"],
        }
        for label, captured in captured_labels.items():
            if captured:
                commands[label].append("--captured")
        if fresh_input:
            commands["gpu-sweeps"].extend(["--layout", str(capture_layout)])

        executor = ThreadPoolExecutor(max_workers=min(args.jobs, len(commands)))
        futures = {
            executor.submit(run, label, command): label
            for label, command in commands.items()
        }
        try:
            for future in as_completed(futures):
                label = futures[future]
                try:
                    future.result()
                except subprocess.CalledProcessError as error:
                    captured = error.stdout.rstrip() if error.stdout else "no output"
                    raise ReproductionError(f"{label} failed:\n{captured}") from error
        except BaseException:
            terminate_active_processes()
            for future in futures:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)

        for name in PAPER_INPUTS[:3]:
            copy_required(gpu_output / name, inputs / name)
        copy_required(
            random_output / "multiai_overhead_per_op.csv",
            inputs / "multiai_overhead_per_op.csv",
        )
        combine_validation(
            no_gc_csv,
            rta_gc_csv,
            validation / "final_validation.csv",
        )
        if capture_layout is not None:
            copy_required(capture_layout, work / "capture-layout.json")

        comparisons = {}
        mismatched = []
        if args.expected_inputs:
            expected_root = args.expected_inputs.expanduser().resolve()
            if not expected_root.is_dir():
                raise ReproductionError(
                    f"expected-input directory does not exist: {expected_root}"
                )
            for filename in CHECKED_INPUTS:
                expected = expected_root / filename
                if not expected.is_file():
                    raise ReproductionError(f"missing expected input snapshot: {expected}")
                comparisons[filename] = compare_csv(
                    inputs / filename,
                    expected,
                    CSV_KEYS[filename],
                )
                comparison = comparisons[filename]
                if (
                    not comparison["same_columns"]
                    or comparison["generated_only_keys"]
                    or comparison["expected_only_keys"]
                    or comparison["semantic_difference_count"]
                ):
                    mismatched.append(filename)
        shutil.rmtree(derived)
        receipt = {
            "schema": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "raw Nsight SQLite profiles",
            "input_status": (
                "mixed-capture" if args.mixed
                else "fresh-capture" if args.captured
                else "sealed-artifact"
            ),
            "raw_root": str(args.raw_root.expanduser().resolve()),
            "dataflow": {
                "multiai_overhead_per_op.csv": (
                    "random-offset SQLite with a matched Greedy reference from "
                    "the same capture batch"
                ),
                "memory_contention_per_op.csv": (
                    "memory-contention SQLite using the isolated-sweep SQLite "
                    "extraction as its baseline"
                ),
            },
            "comparison_status": (
                "different" if mismatched
                else "matching" if args.expected_inputs
                else "not-requested"
            ),
            "different_inputs": mismatched,
            "checked_input_comparison": comparisons,
            "outputs": output_inventory(work),
        }
        (work / "verification.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(work, output)

    print(f"regenerated all derived analysis inputs under {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ReproductionError as error:
        raise SystemExit(str(error)) from error
