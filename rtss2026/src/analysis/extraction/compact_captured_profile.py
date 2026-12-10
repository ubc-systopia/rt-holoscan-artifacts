#!/usr/bin/env python3
"""Compact one captured Nsight SQLite profile and discard its full report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from compact_sqlite import TABLES, compact_one


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_staged_receipt(directory: Path, name: str, payload: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{name}.", suffix=".tmp", dir=directory
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=sorted(TABLES))
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("nsys_report", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()

    source = args.sqlite.resolve()
    report = args.nsys_report.resolve()
    receipt = args.receipt.resolve()
    if not source.is_file() or source.stat().st_size <= 0:
        parser.error(f"missing or empty SQLite profile: {source}")
    if not report.is_file() or report.stat().st_size <= 0:
        parser.error(f"missing or empty Nsight report: {report}")
    if source.stem != report.stem:
        parser.error("SQLite and Nsight report stems differ")
    if receipt.exists():
        parser.error(f"refusing to overwrite receipt: {receipt}")

    report_evidence = {
        "path": report.name,
        "bytes": report.stat().st_size,
        "sha256": sha256(report),
        "retained": False,
    }
    descriptor, compact_name = tempfile.mkstemp(
        prefix=f".{source.name}.", suffix=".compact", dir=source.parent
    )
    os.close(descriptor)
    compact = Path(compact_name)
    compact.unlink()
    staged_receipt: Path | None = None
    try:
        compact_evidence = compact_one(source, compact, args.family)
        payload = {
            "schema": 1,
            "family": args.family,
            "profile": source.name,
            "source_sqlite": {
                "bytes": compact_evidence["source_bytes"],
                "sha256": compact_evidence["source_sha256"],
            },
            "compact_sqlite": {
                "path": source.name,
                "bytes": compact_evidence["compact_bytes"],
                "sha256": compact_evidence["compact_sha256"],
                "tables": compact_evidence["tables"],
            },
            "nsys_report": report_evidence,
            "elapsed_seconds": compact_evidence["elapsed_seconds"],
        }
        staged_receipt = write_staged_receipt(receipt.parent, receipt.name, payload)
        os.replace(compact, source)
        os.replace(staged_receipt, receipt)
        staged_receipt = None
        report.unlink()
    finally:
        compact.unlink(missing_ok=True)
        if staged_receipt is not None:
            staged_receipt.unlink(missing_ok=True)

    print(json.dumps({
        "family": args.family,
        "profile": source.name,
        "source_bytes": payload["source_sqlite"]["bytes"],
        "compact_bytes": payload["compact_sqlite"]["bytes"],
        "receipt": str(receipt),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
