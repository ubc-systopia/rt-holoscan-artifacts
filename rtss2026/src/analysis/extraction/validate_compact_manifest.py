#!/usr/bin/env python3
"""Validate compact-data provenance while deriving aggregate totals from receipts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("receipts"), list):
        raise ValueError(f"{path}: missing receipt list")
    if not payload["receipts"]:
        raise ValueError(f"{path}: receipt list is empty")
    return payload


def derived_summary(payload: dict[str, Any], path: Path) -> dict[str, int | float]:
    try:
        source_bytes = sum(int(receipt["source_bytes"]) for receipt in payload["receipts"])
        compact_bytes = sum(int(receipt["compact_bytes"]) for receipt in payload["receipts"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: receipt byte counts are missing or invalid") from error
    if source_bytes <= 0 or compact_bytes <= 0:
        raise ValueError(f"{path}: receipt byte totals must be positive")
    return {
        "profiles": len(payload["receipts"]),
        "source_bytes": source_bytes,
        "compact_bytes": compact_bytes,
        "reduction_ratio": source_bytes / compact_bytes,
    }


def canonical(payload: dict[str, Any], path: Path) -> dict[str, Any]:
    normalized = dict(payload)
    normalized.update(derived_summary(payload, path))
    return normalized


def validate(expected_path: Path, observed_path: Path) -> None:
    expected = load(expected_path)
    expected_summary = derived_summary(expected, expected_path)
    inconsistent = {
        field: (expected.get(field), value)
        for field, value in expected_summary.items()
        if expected.get(field) != value
    }
    if inconsistent:
        raise ValueError(
            f"{expected_path}: aggregate fields do not match receipts: {inconsistent}"
        )

    # Aggregate fields are derived metadata. Recompute them for the archive copy
    # so archives sealed by the earlier implementation remain compatible while
    # every receipt and all non-derived provenance must still match exactly.
    observed = load(observed_path)
    if canonical(expected, expected_path) != canonical(observed, observed_path):
        raise ValueError(
            f"{observed_path}: receipt-level provenance does not match {expected_path}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("expected", type=Path)
    parser.add_argument("observed", type=Path)
    args = parser.parse_args()
    try:
        validate(args.expected, args.observed)
    except ValueError as error:
        parser.exit(1, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
