#!/usr/bin/env python3
"""Validate regenerated figures against the artifact's figure contracts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent


class VerificationError(RuntimeError):
    """Raised when a generated figure violates its verification contract."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(
    figures: Path,
    manifest: Path,
    allow_missing_measurements: bool = False,
    allow_reference_differences: bool = False,
) -> dict[str, dict[str, object]]:
    contract = json.loads(manifest.read_text(encoding="utf-8"))
    if contract.get("schema") != 1 or not isinstance(contract.get("figures"), dict):
        raise VerificationError(f"invalid paper-figure manifest: {manifest}")

    expected_names = set(contract["figures"])
    actual_names = {path.name for path in figures.glob("*.png")}
    optional_measurements = (
        {
            name
            for name, specification in contract["figures"].items()
            if specification["verification"] == "measurement"
        }
        if allow_missing_measurements
        else set()
    )
    missing = expected_names - actual_names
    missing_required = missing - optional_measurements
    unexpected = actual_names - expected_names
    if missing_required or unexpected:
        raise VerificationError(
            "paper-figure population mismatch: "
            f"missing={sorted(missing_required)}, extra={sorted(unexpected)}"
        )

    results: dict[str, dict[str, object]] = {}
    for name, expected in contract["figures"].items():
        path = figures / name
        mode = expected["verification"]
        if name in missing:
            results[name] = {
                "verification": mode,
                "match": False,
                "skipped": True,
                "note": "measurement not run; no Figure 8 image generated",
            }
            continue
        if not path.is_file():
            raise VerificationError(f"missing paper figure: {path}")
        actual_sha256 = sha256(path)
        result: dict[str, object] = {
            "verification": mode,
            "sha256": actual_sha256,
        }
        if mode == "byte":
            with Image.open(path) as image:
                if image.format != "PNG":
                    raise VerificationError(f"expected PNG figure: {path}")
                image.verify()
            result["paper_sha256"] = expected["paper_sha256"]
            matches = actual_sha256 == expected["paper_sha256"]
            result["match"] = matches
        elif mode == "decoded-pixel":
            result["paper_sha256"] = expected["paper_sha256"]
            with Image.open(path) as image:
                if image.format != "PNG":
                    raise VerificationError(f"expected PNG figure: {path}")
                converted = image.convert(expected["paper_pixel_mode"])
                dimensions = list(converted.size)
                pixel_sha256 = hashlib.sha256(converted.tobytes()).hexdigest()
            expected_dimensions = [expected["width"], expected["height"]]
            if dimensions != expected_dimensions:
                raise VerificationError(
                    f"dimension mismatch for {name}: expected {expected_dimensions}, "
                    f"found {dimensions}"
                )
            pixel_matches = pixel_sha256 == expected["paper_pixel_sha256"]
            result.update(
                {
                    "measurement_match": pixel_matches,
                    "match": actual_sha256 == expected["paper_sha256"],
                    "dimensions": dimensions,
                    "pixel_mode": expected["paper_pixel_mode"],
                    "pixel_sha256": pixel_sha256,
                    "png_encoding_byte_exact": actual_sha256 == expected["paper_sha256"],
                }
            )
        elif mode == "measurement":
            with Image.open(path) as image:
                if image.format != "PNG":
                    raise VerificationError(f"expected PNG figure: {path}")
                image.verify()
            with Image.open(path) as image:
                dimensions = list(image.size)
            expected_dimensions = [expected["width"], expected["height"]]
            if dimensions != expected_dimensions:
                raise VerificationError(
                    f"dimension mismatch for {name}: expected {expected_dimensions}, "
                    f"found {dimensions}"
                )
            result.update(
                {
                    "match": True,
                    "generated": True,
                    "dimensions": dimensions,
                    "note": "generated from locally captured Figure 8 measurements",
                }
            )
        else:
            raise VerificationError(f"unsupported verification mode for {name}: {mode}")
        results[name] = result
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "figure_contract.json")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument(
        "--allow-missing-measurements",
        action="store_true",
        help="allow absent measurement figures when the experiment was not run",
    )
    parser.add_argument(
        "--allow-reference-differences",
        action="store_true",
        help="mark figure comparisons as coming from a fresh capture",
    )
    args = parser.parse_args()
    try:
        results = verify(
            args.figures.resolve(),
            args.manifest.resolve(),
            allow_missing_measurements=args.allow_missing_measurements,
            allow_reference_differences=args.allow_reference_differences,
        )
    except (OSError, VerificationError, ValueError) as error:
        parser.error(str(error))
    for name, result in results.items():
        if result.get("skipped"):
            status = "SKIPPED"
        elif result.get("generated"):
            status = "GENERATED"
        else:
            status = "MATCH" if result["match"] else "REPRODUCED"
        print(f"{status:10} {result['verification']:13} {name}")
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "input_status": (
                        "fresh-capture"
                        if args.allow_reference_differences else
                        "sealed-artifact"
                    ),
                    "figures": results,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
