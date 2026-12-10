#!/usr/bin/env python3
"""Build a per-seed Multi-AI E2E summary directly from Nsight SQLite files."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sqlite3
import tempfile
from pathlib import Path
from urllib.parse import quote

from raw_profiles import (
    ManifestError,
    validate_captured_profiles,
    validate_raw_profiles,
)


WARMUP_FRAMES = 50
PROFILE_RE = re.compile(r"profile_(.+)_seed(\d+)\.sqlite$")
FIELDS = (
    "config",
    "seed",
    "e2e_median_ms",
    "e2e_p99_ms",
    "e2e_max_ms",
    "e2e_cov",
    "frames",
)


class SummaryError(RuntimeError):
    """Raised when raw profiles do not match the validation protocol."""


def _percentile(values: list[float], percentile: float) -> float:
    """Match NumPy's default linear percentile interpolation."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _connect_read_only(path: Path) -> sqlite3.Connection:
    uri = f"file:{quote(str(path.resolve()))}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def extract_e2e_ms(path: Path, expected_frames: int) -> list[float]:
    """Return E2E samples after the 50-frame warmup and final-tick drop."""
    try:
        with _connect_read_only(path) as connection:
            replayer = [
                row[0]
                for row in connection.execute(
                    "SELECT start FROM NVTX_EVENTS "
                    "WHERE text = 'tick codelet: replayer' ORDER BY start"
                )
            ]
            holoviz = [
                row[0]
                for row in connection.execute(
                    "SELECT end FROM NVTX_EVENTS "
                    "WHERE text = 'tick codelet: holoviz' ORDER BY start"
                )
            ]
    except sqlite3.Error as error:
        raise SummaryError(f"cannot read {path}: {error}") from error

    if len(replayer) not in (expected_frames, expected_frames + 1) or \
            len(holoviz) != expected_frames:
        raise SummaryError(
            f"E2E population failed for {path.name}: expected={expected_frames} "
            "plus at most one unmatched final replayer tick, "
            f"replayer={len(replayer)}, holoviz={len(holoviz)}"
        )
    # Nsight may record the next source invocation while the application is
    # terminating, without a matching sink invocation. It is not a frame and
    # must not shift source/sink pairing.
    replayer = replayer[:expected_frames]
    pair_count = expected_frames
    if pair_count <= WARMUP_FRAMES + 1:
        raise SummaryError(
            f"{path.name} has {pair_count} E2E pairs; need more than "
            f"{WARMUP_FRAMES + 1}"
        )
    # Length equality is checked above; avoid zip(strict=...) so the artifact
    # remains runnable with the Python 3.9 shipped on the target system.
    pairs = list(zip(replayer, holoviz))
    values = [(end - start) / 1_000_000.0 for start, end in pairs]
    values = values[WARMUP_FRAMES:-1]
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise SummaryError(f"{path.name} contains a non-positive E2E sample")
    return values


def _profile_map(results: Path) -> dict[tuple[str, int], Path]:
    profiles: dict[tuple[str, int], Path] = {}
    for path in sorted(results.glob("profile_*.sqlite")):
        match = PROFILE_RE.fullmatch(path.name)
        if not match:
            raise SummaryError(f"noncanonical profile name: {path.name}")
        key = (match.group(1), int(match.group(2)))
        if key in profiles:
            raise SummaryError(f"duplicate profile cell: {key}")
        profiles[key] = path
    return profiles


def summarize(
    results: Path,
    expected: dict[str, tuple[int, ...]],
    expected_frames: int,
) -> list[dict[str, object]]:
    """Validate the expected population and summarize every SQLite profile."""
    results = results.resolve()
    if not results.is_dir():
        raise SummaryError(f"results directory does not exist: {results}")
    profiles = _profile_map(results)
    expected_keys = {
        (config, seed)
        for config, seeds in expected.items()
        for seed in seeds
    }
    actual_keys = set(profiles)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise SummaryError(f"profile population mismatch: missing={missing}, extra={extra}")

    rows: list[dict[str, object]] = []
    for config, seeds in expected.items():
        for seed in seeds:
            values = extract_e2e_ms(profiles[(config, seed)], expected_frames)
            average = sum(values) / len(values)
            variance = sum((value - average) ** 2 for value in values) / len(values)
            rows.append({
                "config": config,
                "seed": seed,
                "e2e_median_ms": _percentile(values, 50),
                "e2e_p99_ms": _percentile(values, 99),
                "e2e_max_ms": max(values),
                "e2e_cov": math.sqrt(variance) / average,
                "frames": len(values),
            })
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cli(
    expected: dict[str, tuple[int, ...]],
    default_output: str,
    manifest: Path,
    argv: list[str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True,
                        help="directory containing the exact raw SQLite population")
    parser.add_argument("--output", type=Path,
                        help=f"output CSV (default: <results>/{default_output})")
    parser.add_argument("--manifest", type=Path, default=manifest,
                        help="raw-profile manifest (default: packaged manifest)")
    parser.add_argument("--captured", action="store_true",
                        help="analyze newly captured, unsealed profiles")
    args = parser.parse_args(argv)
    output = args.output or args.results / default_output
    try:
        expected_sqlites = {
            f"profile_{config}_seed{seed}.sqlite"
            for config, seeds in expected.items()
            for seed in seeds
        }
        validation = validate_captured_profiles if args.captured else validate_raw_profiles
        validation_args = (
            (args.results, expected_sqlites, 5000)
            if args.captured else
            (args.results, args.manifest, expected_sqlites)
        )
        expected_frames = validation(
            *validation_args,
            required_tables=("NVTX_EVENTS",),
            tick_labels=("tick codelet: replayer", "tick codelet: holoviz"),
            termination_tick_labels=("tick codelet: replayer",),
        )
        rows = summarize(args.results, expected, expected_frames)
        write_csv(output, rows)
    except (ManifestError, SummaryError) as error:
        parser.error(str(error))
    print(f"wrote {len(rows)} rows to {output.resolve()}")
    return 0
