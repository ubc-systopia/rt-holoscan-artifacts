#!/usr/bin/env python3
"""Seal compact SQLite files and update the packaged compact-data manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path


CPU_FAMILIES = (
    "random_offset_cpu",
    "submitted_final_partition", "revised_final_partition",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def writable(path: Path) -> None:
    if path.exists():
        os.chmod(path, path.stat().st_mode | 0o200)


def write_read_only(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writable(path)
    path.write_text(text, encoding="utf-8")
    os.chmod(path, 0o444)


def update_cpu_manifests(root: Path, package: Path) -> None:
    base = package / "src/analysis/extraction/cpu_and_validation"
    for family in CPU_FAMILIES:
        manifest = base / family / "manifests/raw_profiles.json"
        source_copy = manifest.with_name("source_raw_profiles.json")
        if not source_copy.exists():
            source_copy.write_bytes(manifest.read_bytes())
        payload = json.loads(source_copy.read_text(encoding="utf-8"))
        files = []
        for path in sorted((root / family).glob("profile_*.sqlite")):
            files.append({
                "kind": "sqlite",
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
        payload["files"] = files
        payload["profile_pairs"] = len(files)
        payload["raw_kinds"] = ["sqlite"]
        payload["total_bytes"] = sum(item["bytes"] for item in files)
        payload["dataset"] = "compact-sqlite-v1"
        if family == "random_offset_cpu":
            frames_by_profile = {}
            for item in files:
                label = Path(item["path"]).stem.removeprefix("profile_")
                config = root / family / "configs_resolved" / f"{label}.env"
                values = dict(
                    line.split("=", 1)
                    for line in config.read_text(encoding="utf-8").splitlines()
                    if "=" in line
                )
                frames_by_profile[item["path"]] = int(values["frames"])
            payload.pop("frames_per_profile", None)
            payload.pop("results_directory", None)
            payload.pop("results_directories", None)
            payload.pop("run_id", None)
            payload["frames_by_profile"] = frames_by_profile
        write_read_only(manifest, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def update_controlled_manifest(root: Path, package: Path) -> None:
    manifest = package / "src/analysis/extraction/gc_benchmark/manifests/raw_sqlite.sha256"
    source_copy = manifest.with_name("source_raw_sqlite.sha256")
    if not source_copy.exists():
        source_copy.write_bytes(manifest.read_bytes())
    lines = [
        f"{sha256(path)}  {path.name}"
        for path in sorted((root / "gc_benchmark").glob("profile_*.sqlite"))
    ]
    write_read_only(manifest, "\n".join(lines) + "\n")


def update_random_batch(root: Path) -> None:
    directory = root / "random_offset_cpu"
    manifest = directory / "batch_manifest.sha256"
    entries = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match or match.group(2).endswith((".sqlite", ".nsys-rep")):
            continue
        relative = match.group(2)
        path = directory / relative
        if path.is_file():
            entries[relative] = sha256(path)
    for path in directory.glob("profile_*.sqlite"):
        entries[path.name] = sha256(path)
    text = "".join(f"{digest}  {name}\n" for name, digest in sorted(entries.items()))
    write_read_only(manifest, text)


def update_memory_checks(root: Path) -> None:
    directory = root / "memory_contention_sm_sweep"
    for sqlite_path in directory.glob("profile_*.sqlite"):
        label = sqlite_path.stem.removeprefix("profile_")
        manifest = directory / "profile_checks" / f"{label}.sha256"
        lines = []
        replaced = False
        for line in manifest.read_text(encoding="utf-8").splitlines():
            digest, relative = line.split("  ", 1)
            if relative == sqlite_path.name:
                digest = sha256(sqlite_path)
                replaced = True
            lines.append(f"{digest}  {relative}")
        if not replaced:
            raise RuntimeError(f"{manifest}: missing {sqlite_path.name}")
        write_read_only(manifest, "\n".join(lines) + "\n")


def normalize_manifest(root: Path) -> None:
    path = root / "compact_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    first_source = Path(payload["receipts"][0]["source"])
    source_root = first_source.parents[1] if first_source.is_absolute() else None
    for receipt in payload["receipts"]:
        if source_root is not None:
            receipt["source"] = Path(receipt["source"]).relative_to(source_root).as_posix()
        compact = Path(receipt["compact"])
        if compact.is_absolute():
            receipt["compact"] = compact.relative_to(root).as_posix()
        compact = root / receipt["compact"]
        receipt["compact_bytes"] = compact.stat().st_size
        receipt["compact_sha256"] = sha256(compact)
        with sqlite3.connect(f"file:{compact}?mode=ro", uri=True) as connection:
            for table, counts in receipt["tables"].items():
                counts["compact"] = connection.execute(
                    f'SELECT COUNT(*) FROM "{table}"'
                ).fetchone()[0]
    payload["profiles"] = len(payload["receipts"])
    payload["source_bytes"] = sum(
        receipt["source_bytes"] for receipt in payload["receipts"]
    )
    payload["compact_bytes"] = sum(
        receipt["compact_bytes"] for receipt in payload["receipts"]
    )
    payload["reduction_ratio"] = payload["source_bytes"] / payload["compact_bytes"]
    write_read_only(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("compact_root", type=Path)
    parser.add_argument("package_root", type=Path)
    args = parser.parse_args()
    root = args.compact_root.resolve()
    package = args.package_root.resolve()
    normalize_manifest(root)
    update_cpu_manifests(root, package)
    update_controlled_manifest(root, package)
    update_random_batch(root)
    update_memory_checks(root)
    print("sealed compact dataset and package manifests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
