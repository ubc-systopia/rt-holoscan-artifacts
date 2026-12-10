#!/usr/bin/env python3
"""Regenerate revised random-offset CPU outputs with a raw-derived reference."""

from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))
from raw_profiles import (  # noqa: E402
    ManifestError,
    validate_captured_profiles,
    validate_raw_profiles,
)


PACKAGE = Path(__file__).resolve().parent
DERIVED = (
    "random_offset_timing_raw.csv",
    "cuda_runtime_calls_attributed.csv",
    "cuda_runtime_calls_unattributed.csv",
    "random_offset_per_op.csv",
    "random_offset_per_api.csv",
    "offset_coverage_and_jitter.csv",
    "compute_to_cuda_calibration.csv",
    "cuda_api_overlap_depth.csv",
    "cuda_api_overlap_pairs.csv",
    "cuda_api_overlap_round_summary.csv",
    "random_offset_extreme_observations.csv",
    "complete_rounds.csv",
    "reference_per_op.csv",
    "validation.json",
)
EXPECTED = {
    "profile_random_offset_event_nGC_seed0.sqlite",
    "profile_reference_greedy_nGC_seed0.sqlite",
}
TICK_LABELS = tuple(f"tick codelet: {name}" for name in (
    "replayer", "plax_cham_pre", "aortic_ste_pre", "b_mode_pers_pre",
    "plax_inference", "aortic_inference", "bmode_inference",
    "multiai_postprocessor", "visualizer_icardio", "holoviz",
))


def configured_frames(results: Path, profile: str) -> int:
    manifest = results / "configs_resolved" / f"{profile}.env"
    values = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    try:
        frames = int(values["frames"])
    except (KeyError, ValueError) as error:
        raise RuntimeError(f"{manifest}: missing or invalid frames") from error
    if frames <= 0:
        raise RuntimeError(f"{manifest}: frames must be positive")
    return frames


def validate_profile_tables(random_results: Path) -> None:
    requirements = {
        "profile_random_offset_event_nGC_seed0.sqlite": (
            "CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
        ),
        "profile_reference_greedy_nGC_seed0.sqlite": (),
    }
    for name, nonempty_tables in requirements.items():
        with sqlite3.connect(random_results / name) as connection:
            tables = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            missing = set(nonempty_tables) - tables
            if missing:
                raise RuntimeError(f"{name}: missing tables {sorted(missing)}")
            for table in nonempty_tables:
                if connection.execute(f'SELECT 1 FROM "{table}" LIMIT 1').fetchone() is None:
                    raise RuntimeError(f"{name}: empty required table {table}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-results", type=Path, required=True,
                        help="complete immutable random-offset run batch")
    parser.add_argument("--output", type=Path, required=True,
                        help="directory for revised CPU outputs")
    parser.add_argument("--manifest", type=Path,
                        default=PACKAGE / "manifests/raw_profiles.json",
                        help="random-offset raw-profile manifest")
    parser.add_argument("--captured", action="store_true",
                        help="analyze newly captured, unsealed profiles")
    args = parser.parse_args(argv)

    random_results = args.random_results.resolve()
    output = args.output.resolve()
    if not random_results.is_dir():
        parser.error(f"random-results directory does not exist: {random_results}")
    if output == random_results:
        parser.error("--output must differ from --random-results")
    output.mkdir(parents=True, exist_ok=True)

    try:
        validation = validate_captured_profiles if args.captured else validate_raw_profiles
        validation_args = (
            (
                random_results,
                EXPECTED,
                {
                    name: configured_frames(
                        random_results, Path(name).stem.removeprefix("profile_")
                    )
                    for name in EXPECTED
                },
            )
            if args.captured else
            (random_results, args.manifest, EXPECTED)
        )
        validation(
            *validation_args,
            required_tables=("NVTX_EVENTS", "StringIds"),
            tick_labels=TICK_LABELS,
            termination_tick_labels=("tick codelet: replayer",),
        )
    except ManifestError as error:
        parser.error(str(error))
    validate_profile_tables(random_results)

    analysis_command = [
        sys.executable,
        str(PACKAGE / "analyzers/analyze.py"),
        "--results", str(random_results),
        "--output-dir", str(output),
        "--img", str(output),
        "--mode", "full",
    ]
    if args.captured:
        analysis_command.append("--captured")
    subprocess.run(analysis_command, check=True)
    for name in DERIVED:
        if name == "reference_per_op.csv":
            continue
        if not (output / name).is_file():
            raise SystemExit(f"random-offset analyzer did not create {output / name}")

    reference = output / "reference_per_op.csv"
    subprocess.run([
        sys.executable,
        str(PACKAGE / "analyzers/analyze_reference.py"),
        "--profile", str(
            random_results / "profile_reference_greedy_nGC_seed0.sqlite"
        ),
        "--frames", str(configured_frames(random_results, "reference_greedy_nGC_seed0")),
        "--seed", "0",
        "--output", str(reference),
    ], check=True)
    if not reference.is_file():
        raise SystemExit(f"matched-reference analyzer did not create {reference}")

    subprocess.run([
        sys.executable,
        str(PACKAGE / "analyzers/build_partition_input.py"),
        "--results", str(output),
        "--raw-results", str(random_results),
        "--reference", str(reference),
        "--output-dir", str(output),
    ], check=True)
    for name in DERIVED:
        if not (output / name).is_file():
            raise SystemExit(f"CPU regeneration did not create {output / name}")
    print(f"regenerated random-offset CPU outputs under {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
