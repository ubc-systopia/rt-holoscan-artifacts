#!/usr/bin/env python3
"""Build the six-directory compact raw dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from compact_sqlite import TABLES, compact_one


def profiles(root: Path, family: str) -> list[Path]:
    paths = sorted((root / family).glob("profile_*.sqlite"))
    if family == "gc_benchmark":
        paths = [
            path for path in paths
            if path.stem.rsplit("_seed", 1)[-1] in {"0", "1", "2"}
            and path.stem.startswith((
                "profile_b1_event_nGC_",
                "profile_b1_event_pGC_equal_",
                "profile_b1_event_pGC_proportional_",
            ))
        ]
    if not paths:
        raise RuntimeError(f"no SQLite profiles found for {family}")
    return paths


def copy_metadata(source: Path, output: Path) -> None:
    for path in source.rglob("*"):
        if not path.is_file() or path.suffix == ".sqlite" or path.name.endswith(".nsys-rep"):
            continue
        destination = output / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output_root.exists():
        raise SystemExit(f"output already exists: {args.output_root}")
    args.output_root.mkdir(parents=True)

    jobs = []
    for family in TABLES:
        source_dir = args.source_root / family
        output_dir = args.output_root / family
        output_dir.mkdir()
        copy_metadata(source_dir, output_dir)
        for source in profiles(args.source_root, family):
            jobs.append((family, source, output_dir / source.name))

    receipts = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(compact_one, source, output, family): (family, source)
            for family, source, output in jobs
        }
        for future in as_completed(futures):
            family, source = futures[future]
            receipt = future.result()
            receipts.append(receipt)
            print(
                f"[{len(receipts)}/{len(jobs)}] {family}/{source.name}: "
                f"{receipt['source_bytes'] / 2**20:.1f} -> "
                f"{receipt['compact_bytes'] / 2**20:.1f} MiB",
                flush=True,
            )

    receipts.sort(key=lambda item: (item["family"], item["compact"]))
    total_source = sum(item["source_bytes"] for item in receipts)
    total_compact = sum(item["compact_bytes"] for item in receipts)
    summary = {
        "format": "rtss2026-compact-sqlite-v1",
        "profiles": len(receipts),
        "source_bytes": total_source,
        "compact_bytes": total_compact,
        "reduction_ratio": total_source / total_compact,
        "receipts": receipts,
    }
    (args.output_root / "compact_manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "receipts"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
