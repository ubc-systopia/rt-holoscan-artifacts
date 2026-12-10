#!/usr/bin/env python3
"""Regenerate the GC benchmark paper PNGs with their captured renderers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
CODE_ROOT = PACKAGE.parents[2]
FIGURE_RENDERER = {
    "figure_2.png": "igx",
    "figure_3.png": "modern",
    "figure_4.png": "modern",
}
RENDERERS = {
    "modern": PACKAGE / "renderers/modern",
    "igx": PACKAGE / "renderers/igx",
}
IMAGE_TAGS = {
    "modern": "rtss2026-gc-benchmark-modern:3.10.8",
    "igx": "rtss2026-gc-benchmark-igx:3.5.1",
}


class ReproductionError(RuntimeError):
    """Raised when GC benchmark figure regeneration cannot be completed."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_paper_hashes() -> dict[str, str]:
    manifest = PACKAGE / "manifests/paper_figures.sha256"
    expected: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            digest, name = line.split(None, 1)
        except ValueError as error:
            raise ReproductionError(
                f"invalid paper manifest line {manifest}:{line_number}"
            ) from error
        name = name.strip()
        if name in expected or len(digest) != 64:
            raise ReproductionError(
                f"invalid paper manifest line {manifest}:{line_number}"
            )
        expected[name] = digest
    if set(expected) != set(FIGURE_RENDERER):
        raise ReproductionError("paper figure manifest does not match the output contract")
    return expected


def run_checked(label: str, command: list[str]) -> str:
    completed = subprocess.run(
        command,
        cwd=PACKAGE,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if completed.stdout:
        print(f"[{label}]\n{completed.stdout.rstrip()}", flush=True)
    if completed.returncode:
        raise ReproductionError(
            f"{label} failed with exit code {completed.returncode}"
        )
    return label


def build_renderer(name: str, docker: str) -> str:
    return run_checked(
        f"build-{name}",
        [
            docker,
            "build",
            "--tag",
            IMAGE_TAGS[name],
            str(RENDERERS[name]),
        ],
    )


def render(
    name: str,
    docker: str,
    raw_dir: Path,
    output_dir: Path,
) -> str:
    command = [
        docker,
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,size=256m",
        "--env",
        "HOME=/tmp",
        "--env",
        "GC_BENCHMARK_CODE_DIR=/code",
    ]
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        command.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
    command.extend(
        [
            "--mount",
            f"type=bind,src={PACKAGE},dst=/package,readonly",
            "--mount",
            f"type=bind,src={CODE_ROOT},dst=/code,readonly",
            "--mount",
            f"type=bind,src={raw_dir},dst=/raw,readonly",
            "--mount",
            f"type=bind,src={output_dir},dst=/out",
            IMAGE_TAGS[name],
            "--raw-dir",
            "/raw",
            "--output-dir",
            "/out",
        ]
    )
    return run_checked(f"render-{name}", command)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--docker",
        default="docker",
        help="Docker-compatible command used to build and run the renderers",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    docker = shutil.which(args.docker)
    if docker is None:
        raise ReproductionError(f"container command not found: {args.docker}")

    raw_dir = args.raw_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not raw_dir.is_dir():
        raise ReproductionError(f"raw profile directory does not exist: {raw_dir}")
    if output_dir == raw_dir or raw_dir in output_dir.parents:
        raise ReproductionError("--output-dir must be outside --raw-dir")

    expected = read_paper_hashes()
    occupied = [name for name in (*FIGURE_RENDERER, "verification_receipt.json") if (output_dir / name).exists()]
    if occupied:
        raise ReproductionError(
            "refusing to overwrite GC benchmark outputs: " + ", ".join(occupied)
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=len(RENDERERS)) as executor:
        futures = {
            executor.submit(build_renderer, name, docker): name for name in RENDERERS
        }
        for future in as_completed(futures):
            future.result()

    with tempfile.TemporaryDirectory(prefix="gc-benchmark-renderers-") as temporary:
        temporary_root = Path(temporary)
        renderer_outputs = {name: temporary_root / name for name in RENDERERS}
        for path in renderer_outputs.values():
            path.mkdir()

        with ThreadPoolExecutor(max_workers=len(RENDERERS)) as executor:
            futures = {
                executor.submit(render, name, docker, raw_dir, renderer_outputs[name]): name
                for name in RENDERERS
            }
            for future in as_completed(futures):
                future.result()

        generated: dict[str, dict[str, object]] = {}
        for figure, renderer in FIGURE_RENDERER.items():
            source = renderer_outputs[renderer] / figure
            if not source.is_file():
                raise ReproductionError(f"{renderer} renderer did not produce {figure}")
            actual = sha256(source)
            destination = output_dir / figure
            shutil.copyfile(source, destination)
            generated[figure] = {
                "renderer": renderer,
                "sha256": actual,
                "expected_paper_sha256": expected[figure],
                "bytes": destination.stat().st_size,
                "byte_exact": actual == expected[figure],
            }

        runtime_receipts = {
            name: json.loads(
                (path / "verification_receipt.json").read_text(encoding="utf-8")
            )["runtime"]
            for name, path in renderer_outputs.items()
        }

    receipt = {
        "schema": 2,
        "status": "verified",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "outputs": generated,
        "all_paper_outputs_byte_exact": all(
            details["byte_exact"] for details in generated.values()
        ),
        "renderers": runtime_receipts,
    }
    (output_dir / "verification_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for figure, details in generated.items():
        label = "BYTE-EXACT" if details["byte_exact"] else "RENDER-DIFF"
        print(f"{label} {figure}  {details['sha256']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ReproductionError) as error:
        raise SystemExit(str(error)) from error
