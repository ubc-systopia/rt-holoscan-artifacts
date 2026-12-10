#!/usr/bin/env python3
"""Regenerate the GC benchmark paper figures from nine SQLite profiles."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from PIL import __version__ as pillow_version


FIGURES = (
    "figure_2.png",
    "figure_3.png",
    "figure_4.png",
)

CONFIGURATIONS = (
    "b1_event_nGC",
    "b1_event_pGC_equal",
    "b1_event_pGC_proportional",
)

RAW_PROFILES = tuple(
    f"profile_{configuration}_seed{seed}.sqlite"
    for configuration in CONFIGURATIONS
    for seed in (0, 1, 2)
)

SCIENTIFIC_SOURCES = (
    "applications/gc_benchmark/CMakeLists.txt",
    "applications/gc_benchmark/configs/default.yaml",
    "applications/gc_benchmark/cpp/CMakeLists.txt",
    "applications/gc_benchmark/cpp/main.cpp",
    "applications/gc_benchmark/cpp/kernels.cu",
    "applications/gc_benchmark/cpp/kernels.h",
    "applications/gc_benchmark/cpp/metadata.json",
    "experiments/gc_benchmark/configs/b1_event_nGC.yaml",
    "experiments/gc_benchmark/configs/b1_event_pGC_equal.yaml",
    "experiments/gc_benchmark/configs/b1_event_pGC_proportional.yaml",
    "analysis/extraction/gc_benchmark/analysis/phillip_b1.py",
    "analysis/extraction/gc_benchmark/analysis/gc_b1_arpan_round3.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path) -> list[tuple[str, str]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise SystemExit(f"cannot read manifest {path}: {error}") from error

    entries: list[tuple[str, str]] = []
    seen_names: set[str] = set()
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            digest, name = line.split(None, 1)
        except ValueError as error:
            raise SystemExit(f"invalid manifest line {path}:{line_number}") from error
        name = name.strip()
        relative = PurePosixPath(name)
        if (
            len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            or not name
            or "\\" in name
            or relative.is_absolute()
            or any(part in ("", ".", "..") for part in name.split("/"))
            or relative.as_posix() != name
        ):
            raise SystemExit(f"invalid manifest line {path}:{line_number}")
        if name in seen_names:
            raise SystemExit(
                f"duplicate manifest path {name!r} at {path}:{line_number}"
            )
        seen_names.add(name)
        entries.append((digest, name))
    if not entries:
        raise SystemExit(f"manifest contains no entries: {path}")
    return entries


def require_manifest_paths(
    entries: list[tuple[str, str]], expected_paths: tuple[str, ...], manifest: Path
) -> None:
    actual = {name for _digest, name in entries}
    expected = set(expected_paths)
    if actual == expected and len(entries) == len(expected_paths):
        return

    details = []
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        details.append("missing: " + ", ".join(missing))
    if extra:
        details.append("unexpected: " + ", ".join(extra))
    raise SystemExit(
        f"manifest path set does not match the package contract: {manifest}\n"
        + "\n".join(details)
    )


def verify_manifest(
    manifest: Path, root: Path, expected_paths: tuple[str, ...]
) -> list[dict[str, object]]:
    entries = read_manifest(manifest)
    require_manifest_paths(entries, expected_paths, manifest)

    try:
        resolved_root = root.resolve(strict=True)
    except OSError as error:
        raise SystemExit(f"cannot resolve manifest root {root}: {error}") from error
    if not resolved_root.is_dir():
        raise SystemExit(f"manifest root is not a directory: {resolved_root}")

    verified = []
    failures = []
    for expected, relative_name in entries:
        relative = PurePosixPath(relative_name)
        candidate = resolved_root.joinpath(*relative.parts)
        try:
            resolved_candidate = candidate.resolve(strict=True)
        except OSError:
            failures.append(f"MISSING {candidate}")
            continue
        try:
            resolved_candidate.relative_to(resolved_root)
        except ValueError:
            failures.append(f"OUTSIDE-ROOT {candidate} -> {resolved_candidate}")
            continue
        if not resolved_candidate.is_file():
            failures.append(f"NOT-A-FILE {candidate}")
            continue
        try:
            actual = sha256(resolved_candidate)
            size = resolved_candidate.stat().st_size
        except OSError as error:
            failures.append(f"UNREADABLE {candidate}: {error}")
            continue
        if actual != expected:
            failures.append(
                f"HASH-MISMATCH {candidate}: expected {expected}, found {actual}"
            )
            continue
        verified.append(
            {
                "path": relative_name,
                "sha256": actual,
                "bytes": size,
            }
        )
    if failures:
        raise SystemExit("manifest verification failed:\n" + "\n".join(failures))
    return verified


def require_raw_inventory(raw_dir: Path) -> None:
    discovered = {
        path.name
        for configuration in CONFIGURATIONS
        for path in raw_dir.glob(f"profile_{configuration}_seed*.sqlite")
    }
    expected = set(RAW_PROFILES)
    if discovered == expected:
        return

    details = []
    missing = sorted(expected - discovered)
    extra = sorted(discovered - expected)
    if missing:
        details.append("missing: " + ", ".join(missing))
    if extra:
        details.append("unexpected: " + ", ".join(extra))
    raise SystemExit(
        "raw profile inventory does not match the required nine files:\n"
        + "\n".join(details)
    )


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def open_sqlite_read_only(path: str | os.PathLike[str]) -> sqlite3.Connection:
    """Open a finalized profile without creating or changing SQLite files."""
    try:
        database = Path(path).resolve(strict=True)
    except OSError as error:
        raise sqlite3.OperationalError(f"cannot resolve SQLite profile {path}: {error}") from error
    uri = f"{database.as_uri()}?mode=ro&immutable=1"
    return sqlite3.connect(uri, uri=True)


class ReadOnlySQLite:
    """Minimal sqlite3 facade used by the frozen analyzer."""

    @staticmethod
    def connect(path: str | os.PathLike[str]) -> sqlite3.Connection:
        return open_sqlite_read_only(path)


def load_scientific_sources(analysis_dir: Path, raw_dir: Path, image_dir: Path):
    """Load the preserved sources while redirecting their path globals."""
    analyzer_path = analysis_dir / "phillip_b1.py"
    plotter_path = analysis_dir / "gc_b1_arpan_round3.py"
    default_image_dir = (analysis_dir / "img_phillip").resolve()

    original_makedirs = os.makedirs

    def redirected_makedirs(name, mode=0o777, exist_ok=False):
        if Path(name).resolve() == default_image_dir:
            return None
        return original_makedirs(name, mode=mode, exist_ok=exist_ok)

    os.makedirs = redirected_makedirs
    try:
        analyzer = load_module("phillip_b1", analyzer_path)
    finally:
        os.makedirs = original_makedirs

    analyzer.sqlite3 = ReadOnlySQLite
    analyzer.BASE_DIR = str(raw_dir)
    analyzer.IMG_DIR = str(image_dir)
    plotter = load_module("gc_benchmark_plotter", plotter_path)
    plotter.OUT = str(image_dir)
    return analyzer, plotter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate the three GC benchmark paper figures from the "
            "canonical nine Nsight SQLite profiles."
        )
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="directory containing the nine canonical profile_*.sqlite files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory for the three paper-named PNGs and verification receipt",
    )
    parser.add_argument(
        "--captured",
        action="store_true",
        help="analyze newly captured profiles without requiring paper-profile hashes",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    package_dir = Path(__file__).resolve().parent.parent
    configured_code_dir = os.environ.get("GC_BENCHMARK_CODE_DIR")
    code_dir = (
        Path(configured_code_dir).resolve()
        if configured_code_dir
        else package_dir.parents[2]
    )
    analysis_dir = package_dir / "analysis"
    manifest_dir = package_dir / "manifests"
    raw_dir = args.raw_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not raw_dir.is_dir():
        raise SystemExit(f"raw profile directory does not exist: {raw_dir}")
    if output_dir == raw_dir or raw_dir in output_dir.parents:
        raise SystemExit("--output-dir must be outside --raw-dir")
    require_raw_inventory(raw_dir)

    scientific_sources = verify_manifest(
        manifest_dir / "scientific_sources.sha256",
        code_dir,
        SCIENTIFIC_SOURCES,
    )
    if args.captured:
        raw_profiles = [
            {
                "path": name,
                "sha256": sha256(raw_dir / name),
                "bytes": (raw_dir / name).stat().st_size,
            }
            for name in RAW_PROFILES
            if (raw_dir / name).is_file() and (raw_dir / name).stat().st_size > 0
        ]
        if len(raw_profiles) != len(RAW_PROFILES):
            raise SystemExit("one or more newly captured GC benchmark profiles are empty")
    else:
        raw_profiles = verify_manifest(
            manifest_dir / "raw_sqlite.sha256", raw_dir, RAW_PROFILES
        )

    paper_manifest = manifest_dir / "paper_figures.sha256"
    paper_entries = read_manifest(paper_manifest)
    require_manifest_paths(paper_entries, FIGURES, paper_manifest)
    expected_figures = {name: digest for digest, name in paper_entries}
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise SystemExit(f"cannot create output directory {output_dir}: {error}") from error
    if not output_dir.is_dir():
        raise SystemExit(f"output path is not a directory: {output_dir}")

    sys.dont_write_bytecode = True
    with tempfile.TemporaryDirectory(prefix="gc_benchmark_mpl_") as mpl_cache:
        os.environ["MPLCONFIGDIR"] = mpl_cache
        os.environ["XDG_CACHE_HOME"] = mpl_cache
        with tempfile.TemporaryDirectory(
            prefix=".gc_benchmark_", dir=output_dir
        ) as temporary_output:
            temporary_output_dir = Path(temporary_output)
            try:
                analyzer, plotter = load_scientific_sources(
                    analysis_dir, raw_dir, temporary_output_dir
                )
            except ModuleNotFoundError as error:
                raise SystemExit(
                    f"missing required Python dependency: {error.name}"
                ) from error

            print(f"Reading nine raw profiles from {raw_dir}")
            try:
                base = analyzer.load_all_base()
            except sqlite3.Error as error:
                raise SystemExit(f"SQLite analysis failed: {error}") from error
            for display, _stem, _color in analyzer.CONFIGS:
                seeds = sorted(run["seed"] for run in base[display])
                if seeds != [0, 1, 2]:
                    raise SystemExit(
                        f"expected seeds 0,1,2 for {display}; found {seeds}"
                    )

            plotter.plot_31_e2e_distribution(base)
            plotter.plot_3b_launch_to_done_hist(base)
            plotter.plot_3c_decomp_with_ranges(base)

            generated = {}
            for name in FIGURES:
                temporary_figure = temporary_output_dir / name
                if not temporary_figure.is_file():
                    raise SystemExit(f"plotter did not produce {name}")
                digest = sha256(temporary_figure)
                generated[name] = {
                    "sha256": digest,
                    "bytes": temporary_figure.stat().st_size,
                    "expected_paper_sha256": expected_figures[name],
                    "byte_exact": digest == expected_figures[name],
                }
                os.replace(temporary_figure, output_dir / name)

    receipt = {
        "schema": 1,
        "status": "verified",
        "input_status": "fresh-capture" if args.captured else "sealed-artifact",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "raw_profile_count": len(raw_profiles),
            "raw_profiles": raw_profiles,
        },
        "scientific_sources": scientific_sources,
        "outputs": generated,
        "all_paper_outputs_byte_exact": all(
            details["byte_exact"] for details in generated.values()
        ),
        "runtime": {
            "python": platform.python_version(),
            "numpy": analyzer.np.__version__,
            "matplotlib": analyzer.matplotlib.__version__,
            "pillow": pillow_version,
            "platform": platform.platform(),
        },
        "analysis_contract": {
            "sqlite_access": "read-only immutable URI",
            "extractor_warmup_frames": analyzer.WARMUP,
            "plotter_additional_warmup_frames": plotter.WARMUP,
            "effective_initial_frames_excluded": analyzer.WARMUP + plotter.WARMUP,
            "final_ticks_excluded": analyzer.DROP_LAST,
        },
    }
    receipt_path = output_dir / "verification_receipt.json"
    temporary_receipt = output_dir / ".verification_receipt.json.tmp"
    temporary_receipt.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_receipt, receipt_path)

    for name, details in generated.items():
        label = "BYTE-EXACT" if details["byte_exact"] else "RENDER-DIFF"
        print(f"{label:11} {name}  {details['sha256']}")
    print(f"Wrote verification receipt: {receipt_path}")


if __name__ == "__main__":
    main()
