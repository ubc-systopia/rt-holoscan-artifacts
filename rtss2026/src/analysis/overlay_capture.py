#!/usr/bin/env python3
"""Overlay one captured workflow onto an existing saved-data result."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_SAVED = (
    "derived-inputs/inputs/submitted_isolated_sweep_per_op_9ops.csv",
    "derived-inputs/inputs/memory_contention_per_op.csv",
    "derived-inputs/inputs/multiai_overhead_per_op.csv",
    "derived-inputs/validation/final_validation.csv",
    "figures/figure_2.png",
    "figures/figure_3.png",
    "figures/figure_4.png",
    "figures/figure_7.png",
    "tables/table_6/table_6.csv",
    "tables/table_7/table_7.csv",
)

MANAGED_OUTPUTS = (
    "csv",
    "derived-inputs",
    "figures",
    "tables",
    "paper-reference",
    "csv-comparison.json",
    "figure-comparison.json",
    "local-overlay.json",
    "ANALYSIS_COMPLETE",
)

PHASE_MESSAGES = {
    "gc-benchmark": (
        "Regenerating Figures 2–4 from the new GC benchmark profiles.",
        "Reading the captured SQLite profiles may take several minutes.",
    ),
    "random-offset-cpu": (
        "Extracting the new random-offset CPU measurements.",
        "Large SQLite profiles may take several minutes to process.",
    ),
    "submitted-validation": (
        "Extracting the new no-GC validation measurements.",
        "This may take several minutes for a complete profile batch.",
    ),
    "revised-validation": (
        "Extracting the new selected-GC validation measurements.",
        "This may take several minutes for a complete profile batch.",
    ),
    "gpu-sweeps": (
        "Extracting the matched local GPU sweep measurements.",
        "This is normally the longest overlay phase and may take several minutes.",
    ),
    "figure-7": (
        "Generating Figure 7 from the selected GPU sweep values.",
        "Plot generation is normally brief.",
    ),
    "figure-8": (
        "Generating the Figure 8 panels from the new measurements.",
        "Plot generation is normally brief.",
    ),
    "table-7": (
        "Regenerating Table VII with the updated measurements.",
        "The exhaustive response-time search may take a while.",
    ),
    "table-6": (
        "Regenerating Table VI from the updated Table VII inputs.",
        "The exhaustive response-time analysis may take a while.",
    ),
}


def require_file(path: Path, description: str) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"missing {description}: {path}")
    return path


def saved_complete(saved: Path) -> bool:
    return all((saved / relative).is_file() for relative in REQUIRED_SAVED)


def elapsed_text(seconds: float) -> str:
    rounded = int(seconds)
    minutes, remainder = divmod(rounded, 60)
    return f"{minutes}m {remainder:02d}s" if minutes else f"{remainder}s"


def run(label: str, command: list[str]) -> None:
    activity, note = PHASE_MESSAGES[label]
    print(f"[local analysis] {activity}", flush=True)
    print(f"[local analysis] {note}", flush=True)
    started = time.monotonic()
    next_update = started + 60
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            text=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        while process.poll() is None:
            time.sleep(0.5)
            now = time.monotonic()
            if now >= next_update:
                print(
                    f"[local analysis] Still working ({elapsed_text(now - started)} "
                    "elapsed).",
                    flush=True,
                )
                next_update = now + 60
        log.seek(0)
        captured = log.read()
    if process.returncode:
        tail = "\n".join(captured.rstrip().splitlines()[-80:])
        raise RuntimeError(
            f"{activity.rstrip('.')} failed with exit code {process.returncode}.\n"
            f"Last subprocess output:\n{tail}"
        )
    print(
        f"[local analysis] Completed in {elapsed_text(time.monotonic() - started)}.",
        flush=True,
    )


def copy_product(source: Path, *destinations: Path) -> None:
    require_file(source, "generated product")
    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def generate_tables(repo: Path, result: Path) -> None:
    csv_dir = result / "csv"
    table_7 = result / "tables/table_7"
    table_6 = result / "tables/table_6"
    shutil.rmtree(table_7, ignore_errors=True)
    shutil.rmtree(table_6, ignore_errors=True)
    run(
        "table-7",
        [
            sys.executable,
            str(repo / "src/analysis/response_time/table_vii.py"),
            "--isolated-sweep",
            str(csv_dir / "submitted_isolated_sweep_per_op_9ops.csv"),
            "--memory-sweep",
            str(csv_dir / "memory_contention_per_op.csv"),
            "--overhead",
            str(csv_dir / "multiai_overhead_per_op.csv"),
            "--graph",
            str(repo / "src/analysis/application.dot"),
            "--validation",
            str(csv_dir / "final_validation.csv"),
            "--output",
            str(table_7),
        ],
    )
    run(
        "table-6",
        [
            sys.executable,
            str(repo / "src/analysis/response_time/table_vi.py"),
            "--gpu-profile",
            str(table_7 / "memory_contention_lockstep_max_gpu_profiles.csv"),
            "--cpu-profile",
            str(table_7 / "lockstep_cpu_execution_profiles.csv"),
            "--platform",
            str(table_7 / "platform.json"),
            "--graph",
            str(repo / "src/analysis/application.dot"),
            "--output",
            str(table_6),
        ],
    )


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
                raise RuntimeError(f"empty validation CSV: {path}")
            if fieldnames is None:
                fieldnames = ["validation_set", *reader.fieldnames]
            rows.extend({"validation_set": validation_set, **row} for row in reader)
    if not rows or fieldnames is None:
        raise RuntimeError("validation summaries contain no rows")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def overlay_gc(repo: Path, capture: Path, stage: Path) -> bool:
    raw = capture / "gc_benchmark"
    run(
        "gc-benchmark",
        [
            sys.executable,
            str(repo / "src/analysis/extraction/gc_benchmark/scripts/reproduce.py"),
            "--raw-dir",
            str(raw),
            "--output-dir",
            str(stage / "figures"),
            "--captured",
        ],
    )
    for number in (2, 3, 4):
        figure = stage / f"figures/figure_{number}.png"
        copy_product(figure, stage / f"derived-inputs/figures/figure_{number}.png")
    return True


def overlay_random(repo: Path, capture: Path, stage: Path, work: Path) -> bool:
    generated = work / "random-offset"
    run(
        "random-offset-cpu",
        [
            sys.executable,
            str(
                repo
                / "src/analysis/extraction/cpu_and_validation/"
                "random_offset_cpu/regenerate.py"
            ),
            "--random-results",
            str(capture / "random_offset_cpu"),
            "--output",
            str(generated),
            "--captured",
        ],
    )
    product = generated / "multiai_overhead_per_op.csv"
    copy_product(
        product,
        stage / "csv/multiai_overhead_per_op.csv",
        stage / "derived-inputs/inputs/multiai_overhead_per_op.csv",
    )
    (stage / "derived-inputs/verification.json").unlink(missing_ok=True)
    generate_tables(repo, stage)
    return True


def overlay_validation(repo: Path, capture: Path, stage: Path, work: Path) -> bool:
    submitted = work / "no_gc.csv"
    revised = work / "rta_selected_gc.csv"
    for label, directory, script, output in (
        (
            "submitted-validation",
            "submitted_final_partition",
            "submitted_final_partition/regenerate_e2e_summary.py",
            submitted,
        ),
        (
            "revised-validation",
            "revised_final_partition",
            "revised_final_partition/regenerate_e2e_summary.py",
            revised,
        ),
    ):
        run(
            label,
            [
                sys.executable,
                str(
                    repo
                    / "src/analysis/extraction/cpu_and_validation"
                    / script
                ),
                "--results",
                str(capture / directory),
                "--output",
                str(output),
                "--captured",
            ],
        )
    combined = work / "final_validation.csv"
    combine_validation(submitted, revised, combined)
    copy_product(
        combined,
        stage / "csv/final_validation.csv",
        stage / "derived-inputs/validation/final_validation.csv",
    )
    (stage / "derived-inputs/verification.json").unlink(missing_ok=True)
    generate_tables(repo, stage)
    return True


def overlay_gpu(repo: Path, capture: Path, stage: Path, work: Path) -> bool:
    isolated = capture / "isolated_sm_sweep"
    memory = capture / "memory_contention_sm_sweep"
    layout = capture / "capture-layout.json"
    if not isolated.is_dir() or not memory.is_dir():
        print(
            "[local analysis] The isolated and contention sweeps are not both "
            "available from this machine. Retaining the matched saved-data pair.",
            flush=True,
        )
        return False
    generated = work / "gpu"
    run(
        "gpu-sweeps",
        [
            sys.executable,
            str(repo / "src/analysis/extraction/gpu/regenerate_inputs.py"),
            "--isolated-results",
            str(isolated),
            "--memory-results",
            str(memory),
            "--output",
            str(generated),
            "--layout",
            str(require_file(layout, "capture layout")),
            "--workers",
            "8",
            "--captured",
        ],
    )
    for name in (
        "submitted_isolated_sweep_per_op.csv",
        "submitted_isolated_sweep_per_op_9ops.csv",
        "memory_contention_per_op.csv",
    ):
        copy_product(
            generated / name,
            stage / "csv" / name,
            stage / "derived-inputs/inputs" / name,
        )
    shutil.copy2(layout, stage / "derived-inputs/capture-layout.json")
    (stage / "derived-inputs/verification.json").unlink(missing_ok=True)
    run(
        "figure-7",
        [
            sys.executable,
            str(repo / "src/analysis/figure_7/plot_sm_sweep.py"),
            str(stage / "csv/memory_contention_per_op.csv"),
            "--metric",
            "kernel_time_max_ms",
            "--out",
            str(stage / "figures/figure_7.png"),
        ],
    )
    generate_tables(repo, stage)
    return True


def overlay_figure_8(repo: Path, capture: Path, stage: Path) -> bool:
    measurements = capture / "figure_8"
    run(
        "figure-8",
        [
            sys.executable,
            str(repo / "src/experiments/figure_8/run_figure_8.py"),
            "plot",
            "--output",
            str(measurements),
        ],
    )
    for name in ("figure_8a.png", "figure_8b.png"):
        copy_product(measurements / name, stage / "figures" / name)
    return True


def install(stage: Path, output: Path, work: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    backup = work / "previous"
    backup.mkdir()
    installed: list[str] = []
    moved_aside: list[str] = []
    try:
        for name in MANAGED_OUTPUTS:
            source = stage / name
            destination = output / name
            previous = backup / name
            if destination.exists() or destination.is_symlink():
                destination.rename(previous)
                moved_aside.append(name)
            if source.exists() or source.is_symlink():
                source.rename(destination)
                installed.append(name)
    except BaseException:
        for name in reversed(installed):
            destination = output / name
            if destination.is_dir() and not destination.is_symlink():
                shutil.rmtree(destination)
            else:
                destination.unlink(missing_ok=True)
        for name in reversed(moved_aside):
            (backup / name).rename(output / name)
        raise


def apply_overlay(args: argparse.Namespace) -> None:
    repo = args.repo.resolve()
    capture = args.capture.resolve()
    saved = args.saved.resolve()
    output = args.output.resolve()
    if not saved_complete(saved):
        raise RuntimeError(f"saved-data result is incomplete: {saved}")
    if not capture.is_dir():
        raise RuntimeError(f"capture directory does not exist: {capture}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".local-overlay.", dir=output.parent) as name:
        work = Path(name)
        stage = work / "result"
        shutil.copytree(saved, stage, symlinks=True)
        for stale in ("csv-comparison.json", "figure-comparison.json"):
            (stage / stale).unlink(missing_ok=True)
        handlers = {
            "gc_benchmark": lambda: overlay_gc(repo, capture, stage),
            "random_offset_cpu": lambda: overlay_random(repo, capture, stage, work),
            "final_partition_validation": lambda: overlay_validation(
                repo, capture, stage, work
            ),
            "isolated_sm_sweep": lambda: overlay_gpu(repo, capture, stage, work),
            "memory_contention_sm_sweep": lambda: overlay_gpu(
                repo, capture, stage, work
            ),
            "figure_8": lambda: overlay_figure_8(repo, capture, stage),
        }
        incorporated = handlers[args.workflow]()
        receipt = {
            "schema": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "workflow": args.workflow,
            "saved_result": str(saved),
            "capture": str(capture),
            "captured_data_incorporated": incorporated,
            "policy": "saved result with workflow-specific captured-data replacement",
        }
        (stage / "local-overlay.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (stage / "ANALYSIS_COMPLETE").touch()
        install(stage, output, work)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    check = subparsers.add_parser("check")
    check.add_argument("--saved", type=Path, required=True)
    apply = subparsers.add_parser("apply")
    apply.add_argument("--repo", type=Path, required=True)
    apply.add_argument("--capture", type=Path, required=True)
    apply.add_argument("--saved", type=Path, required=True)
    apply.add_argument("--output", type=Path, required=True)
    apply.add_argument(
        "--workflow",
        choices=(
            "gc_benchmark",
            "isolated_sm_sweep",
            "memory_contention_sm_sweep",
            "random_offset_cpu",
            "final_partition_validation",
            "figure_8",
        ),
        required=True,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "check":
        return 0 if saved_complete(args.saved.resolve()) else 1
    apply_overlay(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
