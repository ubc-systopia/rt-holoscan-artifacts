#!/usr/bin/env python3
"""Regenerate the Multi-AI GPU analysis inputs from Nsight SQLite profiles.

The pipeline extracts the eight-operator isolated sweep, extracts the omitted
visualizer as the ninth operator from the same profiles, and passes that fresh
nine-operator CSV to the memory-contention analyzer.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ISOLATED = ROOT / "isolated_sm_sweep"
MEMORY = ROOT / "memory_contention_sm_sweep"
EXPECTED_ISOLATED_KEYS = 92
EXPECTED_MEMORY_KEYS = 69
ISOLATED_PROFILE_KEYS = (
    {(sm_count, 1) for sm_count in range(2, 143, 2)}
    | {
        (sm_count, seed)
        for sm_count in (12, 14, 60, 80, 100, 120, 140)
        for seed in (2, 3, 4)
    }
)
MEMORY_PROFILE_KEYS = {(sm_count, 1) for sm_count in range(2, 140, 2)}
ISOLATED_OPS = {
    "plax_inference",
    "aortic_inference",
    "bmode_inference",
    "plax_cham_pre",
    "aortic_ste_pre",
    "b_mode_pers_pre",
    "multiai_postprocessor",
    "holoviz",
}
NINE_OPS = ISOLATED_OPS | {"visualizer_icardio"}
EXPECTED_OUTPUTS_MANIFEST = ROOT / "expected_outputs.sha256"


class ExtractionError(RuntimeError):
    """Raised when raw inputs or regenerated products fail validation."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_expected_output_hashes(path: Path = EXPECTED_OUTPUTS_MANIFEST) -> dict[str, str]:
    require_file(path, "expected-output manifest")
    entries: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise ExtractionError(f"malformed {path.name} line {line_number}")
        digest, name = parts
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ExtractionError(f"invalid SHA-256 in {path.name} line {line_number}")
        if not name or Path(name).name != name or name in entries:
            raise ExtractionError(f"invalid product name in {path.name} line {line_number}")
        entries[name] = digest
    expected_names = {
        "submitted_isolated_sweep_per_op.csv",
        "submitted_isolated_sweep_per_op_9ops.csv",
        "memory_contention_per_op.csv",
    }
    if set(entries) != expected_names:
        raise ExtractionError(
            f"{path.name}: products={sorted(entries)}, expected={sorted(expected_names)}"
        )
    return entries


def require_directory(path: Path, description: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise ExtractionError(f"missing {description}: {resolved}")
    return resolved


def require_file(path: Path, description: str) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise ExtractionError(f"missing or empty {description}: {path}")
    return path


def run(command: list[str]) -> None:
    print("+", shlex.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def summarize_csv(
    path: Path,
    expected_operators: set[str],
    expected_profile_keys: set[tuple[int, int]],
    expected_sha256: str,
    enforce_expected_hash: bool = True,
) -> dict[str, object]:
    require_file(path, "regenerated CSV")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ExtractionError(f"regenerated CSV has no rows: {path}")

    try:
        keys = {(int(row["sm_count"]), int(row["seed"])) for row in rows}
        operators = {row["op_name"] for row in rows}
    except (KeyError, TypeError, ValueError) as error:
        raise ExtractionError(f"malformed regenerated CSV {path}: {error}") from error

    if operators != expected_operators:
        raise ExtractionError(
            f"{path.name}: operators={sorted(operators)}, "
            f"expected={sorted(expected_operators)}"
        )
    if keys != expected_profile_keys:
        missing = sorted(expected_profile_keys - keys)
        extra = sorted(keys - expected_profile_keys)
        raise ExtractionError(
            f"{path.name}: profile-key coverage differs from the artifact contract; "
            f"missing={missing[:8]}, extra={extra[:8]}"
        )
    counts = {key: 0 for key in keys}
    seen: set[tuple[int, int, str]] = set()
    for row in rows:
        key = (int(row["sm_count"]), int(row["seed"]))
        row_key = (*key, row["op_name"])
        if row_key in seen:
            raise ExtractionError(f"{path.name}: duplicate row {row_key}")
        seen.add(row_key)
        counts[key] += 1
    incomplete = sorted(key for key, count in counts.items() if count != len(expected_operators))
    if incomplete:
        raise ExtractionError(f"{path.name}: incomplete operator coverage for {incomplete[:8]}")

    actual_sha256 = sha256(path)
    if enforce_expected_hash and actual_sha256 != expected_sha256:
        raise ExtractionError(
            f"{path.name}: regenerated SHA-256 {actual_sha256} does not match "
            f"the submitted product {expected_sha256}"
        )

    return {
        "path": path.name,
        "sha256": actual_sha256,
        "expected_sha256": expected_sha256,
        "data_exact": actual_sha256 == expected_sha256,
        "rows": len(rows),
        "profile_keys": len(keys),
        "operators": sorted(operators),
    }


def _copy_or_link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".sqlite":
        try:
            os.link(source, destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def file_identity(path: Path) -> tuple[int, int, int, int]:
    """Return content-sensitive identity without hard-link count metadata."""
    status = path.stat()
    return (
        status.st_dev,
        status.st_ino,
        status.st_size,
        status.st_mtime_ns,
    )


def require_exact_names(
    directory: Path,
    pattern: str,
    expected_names: set[str],
    description: str,
) -> list[Path]:
    paths = sorted(directory.glob(pattern))
    actual_names = {path.name for path in paths}
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        raise ExtractionError(
            f"{description} population differs from the artifact contract; "
            f"missing={missing[:8]}, extra={extra[:8]}"
        )
    return paths


def stage_memory_results(source: Path, destination: Path) -> None:
    """Stage the raw files needed by the strict SQLite-only analyzer.

    SQLite profiles use hard links when possible. Existing derived CSVs,
    validation reports, Nsight reports, logs, caches, and plots never enter the
    staging directory.
    """
    destination.mkdir(parents=True, exist_ok=False)
    required_top = ["run.json", "run_matrix.csv", "calibration_selection.json"]
    optional_top = [
        "calibration_validation.json",
        "calibration_run_matrix.csv",
        "calibration_evidence.sha256",
    ]
    for name in required_top:
        _copy_or_link(require_file(source / name, f"memory metadata {name}"), destination / name)
    for name in optional_top:
        path = source / name
        if path.is_file():
            _copy_or_link(path, destination / name)

    labels = {f"memory_sweep_sm{sm_count}_seed{seed}" for sm_count, seed in MEMORY_PROFILE_KEYS}
    profiles = require_exact_names(
        source,
        "profile_*.sqlite",
        {f"profile_{label}.sqlite" for label in labels},
        "memory SQLite profile",
    )
    for path in profiles:
        _copy_or_link(require_file(path, "memory SQLite profile"), destination / path.name)

    for directory, pattern, names in (
        ("hammer_stats", "*.json", {f"{label}.json" for label in labels}),
        ("profile_checks", "*.sha256", {f"{label}.sha256" for label in labels}),
    ):
        files = require_exact_names(source / directory, pattern, names, directory)
        for path in files:
            _copy_or_link(require_file(path, directory), destination / directory / path.name)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--isolated-results",
        type=Path,
        required=True,
        help="directory containing profile_sweep_sm*_seed*.sqlite",
    )
    parser.add_argument(
        "--memory-results",
        type=Path,
        required=True,
        help="complete memory-contention run directory with SQLite and metadata",
    )
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--layout", type=Path,
        help="capture-layout.json for a platform-adapted hardware run",
    )
    parser.add_argument("--captured", action="store_true",
                        help="accept structurally valid outputs from a fresh capture")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    global ISOLATED_PROFILE_KEYS, MEMORY_PROFILE_KEYS
    args = parse_args(argv)
    if args.layout:
        layout = json.loads(require_file(args.layout, "capture layout").read_text(encoding="utf-8"))
        isolated = layout["sweeps"]["isolated_sm_sweep"]
        memory = layout["sweeps"]["memory_contention_sm_sweep"]
        ISOLATED_PROFILE_KEYS = (
            {(int(sm_count), 1) for sm_count in isolated["primary_sms"]}
            | {
                (int(sm_count), int(seed))
                for sm_count in isolated["repeated_sms"]
                for seed in isolated["repeated_seeds"]
            }
        )
        MEMORY_PROFILE_KEYS = {
            (int(sm_count), 1) for sm_count in memory["target_sms"]
        }
    isolated_results = require_directory(args.isolated_results, "isolated SQLite results")
    memory_results = require_directory(args.memory_results, "memory-contention results")
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ExtractionError(f"refusing to overwrite output directory: {output}")

    expected_hashes = load_expected_output_hashes()
    with tempfile.TemporaryDirectory(prefix="gpu-inputs.", dir=output.parent) as temporary:
        work = Path(temporary)
        products = work / "products"
        products.mkdir()
        isolated_eight = products / "submitted_isolated_sweep_per_op.csv"
        isolated_nine = products / "submitted_isolated_sweep_per_op_9ops.csv"

        run([
            sys.executable,
            str(ISOLATED / "analyze.py"),
            "--results",
            str(isolated_results),
            "--output",
            str(isolated_eight),
            "--workers",
            str(args.workers),
        ] + (["--layout", str(args.layout)] if args.layout else []))
        eight_summary = summarize_csv(
            isolated_eight,
            ISOLATED_OPS,
            ISOLATED_PROFILE_KEYS,
            expected_hashes[isolated_eight.name],
            enforce_expected_hash=not args.captured,
        )

        run([
            sys.executable,
            str(ISOLATED / "augment_visualizer.py"),
            "--baseline-csv",
            str(isolated_eight),
            "--results-dir",
            str(isolated_results),
            "--output-csv",
            str(isolated_nine),
            "--workers",
            str(args.workers),
        ] + (["--layout", str(args.layout)] if args.layout else []))
        nine_summary = summarize_csv(
            isolated_nine,
            NINE_OPS,
            ISOLATED_PROFILE_KEYS,
            expected_hashes[isolated_nine.name],
            enforce_expected_hash=not args.captured,
        )

        staged_results = work / "memory_results"
        stage_memory_results(memory_results, staged_results)
        # Capture identity after staging because creating a hard link changes
        # inode ctime even though it does not modify file contents. Size and
        # mtime remain write-sensitive for the duration of analysis.
        memory_sources = {
            path: file_identity(path)
            for path in memory_results.glob("profile_*.sqlite")
        }
        memory_tool = work / "memory_tool"
        memory_tool.mkdir()
        shutil.copy2(MEMORY / "analyze.py", memory_tool / "analyze.py")
        shutil.copy2(MEMORY / "matrix.py", memory_tool / "matrix.py")
        run([
            sys.executable,
            str(memory_tool / "analyze.py"),
            "--results",
            str(staged_results),
            "--baseline",
            str(isolated_nine),
            "--workers",
            str(args.workers),
            "--sqlite-only",
        ] + (["--layout", str(args.layout)] if args.layout else []))

        validation_path = require_file(
            staged_results / "validation.json", "fresh memory validation"
        )
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if validation.get("mode") != "full" or validation.get("valid") is not True:
            raise ExtractionError("fresh memory-contention analysis did not validate")
        memory_csv = staged_results / "memory_contention_per_op.csv"
        memory_destination = products / memory_csv.name
        shutil.copy2(require_file(memory_csv, "fresh memory-contention CSV"), memory_destination)
        memory_summary = summarize_csv(
            memory_destination,
            NINE_OPS,
            MEMORY_PROFILE_KEYS,
            expected_hashes[memory_destination.name],
            enforce_expected_hash=not args.captured,
        )

        changed_sources = [
            str(path)
            for path, identity in memory_sources.items()
            if file_identity(path) != identity
        ]
        if changed_sources:
            raise ExtractionError(
                "analysis changed source SQLite content metadata: "
                f"{changed_sources[:8]}"
            )

        verification = {
            "schema": 1,
            "source": "Nsight Systems SQLite",
            "input_status": "fresh-capture" if args.captured else "sealed-artifact",
            "products": {
                "isolated_8op": eight_summary,
                "isolated_9op": nine_summary,
                "memory_contention": memory_summary,
            },
            "dependencies": {
                "isolated_9op_baseline": "fresh isolated_8op product",
                "memory_contention_baseline": "fresh isolated_9op product",
            },
            "expected_outputs_manifest": {
                "path": EXPECTED_OUTPUTS_MANIFEST.name,
                "sha256": sha256(EXPECTED_OUTPUTS_MANIFEST),
            },
            "hard_link_staging": {
                "sqlite_open_mode": "read-only",
                "source_content_metadata_unchanged": True,
                "identity_fields": ["device", "inode", "size", "mtime_ns"],
            },
        }
        (products / "verification.json").write_text(
            json.dumps(verification, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(products, output)

    print(f"wrote raw-derived GPU inputs under {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ExtractionError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
