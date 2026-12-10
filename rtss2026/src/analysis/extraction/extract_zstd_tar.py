#!/usr/bin/env python3
"""Safely extract the artifact's Zstandard-compressed tar archive."""

from __future__ import annotations

import argparse
import shutil
import tarfile
from pathlib import Path, PurePosixPath

import zstandard


def selected(member: tarfile.TarInfo) -> bool:
    parts = PurePosixPath(member.name).parts
    return not any(part == "__MACOSX" or part.startswith("._") for part in parts)


def output_path(root: Path, member: tarfile.TarInfo) -> Path:
    archive_path = PurePosixPath(member.name)
    if archive_path.is_absolute() or ".." in archive_path.parts:
        raise RuntimeError(f"unsafe archive path: {member.name!r}")
    output = root.joinpath(*archive_path.parts)
    resolved = output.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"archive path escapes destination: {member.name!r}")
    return output


def prepare_output_file(output: Path) -> None:
    """Make a prior partial extraction replaceable without following links."""
    if output.is_symlink():
        raise RuntimeError(f"refusing to replace symbolic link: {output}")
    if output.exists():
        if not output.is_file():
            raise RuntimeError(f"archive file conflicts with existing path: {output}")
        output.chmod(output.stat().st_mode | 0o200)


def extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    decompressor = zstandard.ZstdDecompressor()

    with archive.open("rb") as compressed:
        with decompressor.stream_reader(compressed, read_across_frames=True) as stream:
            with tarfile.open(fileobj=stream, mode="r|") as contents:
                for member in contents:
                    if not selected(member):
                        continue
                    output = output_path(root, member)
                    if member.isdir():
                        output.mkdir(parents=True, exist_ok=True)
                    elif member.isfile():
                        output.parent.mkdir(parents=True, exist_ok=True)
                        prepare_output_file(output)
                        source = contents.extractfile(member)
                        if source is None:
                            raise RuntimeError(f"could not read {member.name!r}")
                        with source, output.open("wb") as extracted:
                            shutil.copyfileobj(source, extracted)
                        output.chmod(member.mode & 0o777)
                    else:
                        raise RuntimeError(
                            f"unsupported archive entry {member.name!r}: "
                            f"type {member.type!r}"
                        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    extract(args.archive, args.destination)


if __name__ == "__main__":
    main()
