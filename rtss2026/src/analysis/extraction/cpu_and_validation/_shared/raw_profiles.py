#!/usr/bin/env python3
"""Validate an omitted-raw-profile manifest against a restored result directory."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path, PurePosixPath
from urllib.parse import quote


SHA256_RE = re.compile(r"[0-9a-f]{64}")
KIND_SUFFIX = {"sqlite": ".sqlite", "nsys-rep": ".nsys-rep"}


class ManifestError(RuntimeError):
    """Raised when raw inputs differ from the recorded profile population."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _connect_read_only(path: Path) -> sqlite3.Connection:
    uri = f"file:{quote(str(path.resolve()))}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _load_manifest(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ManifestError(f"cannot read manifest {path}: {error}") from error
    if not isinstance(payload, dict) or payload.get("schema") != 2:
        raise ManifestError(f"{path}: expected manifest schema 2")
    return payload


def _validate_manifest_structure(
    path: Path,
    payload: dict[str, object],
) -> dict[str, dict[str, object]]:
    raw_files = payload.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ManifestError(f"{path}: files must be a nonempty list")

    declared_kinds = payload.get("raw_kinds")
    if (not isinstance(declared_kinds, list) or not declared_kinds
            or any(kind not in KIND_SUFFIX for kind in declared_kinds)):
        raise ManifestError(f"{path}: raw_kinds must name supported artifact kinds")
    entries: dict[str, dict[str, object]] = {}
    kinds: set[str] = set()
    total_bytes = 0
    stems: dict[str, set[str]] = {}
    for index, value in enumerate(raw_files):
        if not isinstance(value, dict):
            raise ManifestError(f"{path}: files[{index}] must be an object")
        name = value.get("path")
        kind = value.get("kind")
        size = value.get("bytes")
        digest = value.get("sha256")
        if not isinstance(name, str) or PurePosixPath(name).name != name:
            raise ManifestError(f"{path}: files[{index}].path must be a basename")
        if name in entries:
            raise ManifestError(f"{path}: duplicate raw path {name}")
        if kind not in KIND_SUFFIX or not name.endswith(KIND_SUFFIX[kind]):
            raise ManifestError(f"{path}: invalid kind or suffix for {name}")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ManifestError(f"{path}: invalid byte count for {name}")
        if not isinstance(digest, str) or SHA256_RE.fullmatch(digest) is None:
            raise ManifestError(f"{path}: invalid SHA-256 for {name}")
        entries[name] = value
        kinds.add(kind)
        total_bytes += size
        stem = name[: -len(KIND_SUFFIX[kind])]
        stems.setdefault(stem, set()).add(kind)

    incomplete = sorted(stem for stem, stem_kinds in stems.items()
                        if stem_kinds != set(declared_kinds))
    if incomplete:
        raise ManifestError(f"{path}: incomplete raw profile pairs: {incomplete}")
    if payload.get("profile_pairs") != len(stems):
        raise ManifestError(f"{path}: profile_pairs does not match files")
    if payload.get("total_bytes") != total_bytes:
        raise ManifestError(f"{path}: total_bytes does not match files")
    canonical_kinds = [kind for kind in KIND_SUFFIX if kind in kinds]
    if payload.get("raw_kinds") != canonical_kinds:
        raise ManifestError(f"{path}: raw_kinds must equal {canonical_kinds}")
    frames = payload.get("frames_per_profile")
    frames_by_profile = payload.get("frames_by_profile")
    uniform_frames = isinstance(frames, int) and not isinstance(frames, bool) and frames > 0
    per_profile_frames = (
        isinstance(frames_by_profile, dict)
        and set(frames_by_profile) == {
            name for name, entry in entries.items() if entry["kind"] == "sqlite"
        }
        and all(
            isinstance(value, int) and not isinstance(value, bool) and value > 0
            for value in frames_by_profile.values()
        )
    )
    if uniform_frames == per_profile_frames:
        raise ManifestError(f"{path}: specify exactly one valid frame count format")
    return entries


def _validate_sqlite(
    path: Path,
    required_tables: tuple[str, ...],
    tick_labels: tuple[str, ...],
    expected_frames: int,
    termination_tick_labels: frozenset[str],
) -> None:
    try:
        with _connect_read_only(path) as connection:
            check = connection.execute("PRAGMA quick_check").fetchone()
            if check != ("ok",):
                raise ManifestError(f"{path.name}: SQLite quick_check failed: {check}")
            table_names = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            missing = sorted(set(required_tables) - table_names)
            if missing:
                raise ManifestError(f"{path.name}: missing SQLite tables {missing}")
            for table in required_tables:
                if connection.execute(f'SELECT 1 FROM "{table}" LIMIT 1').fetchone() is None:
                    raise ManifestError(f"{path.name}: SQLite table {table} is empty")

            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(NVTX_EVENTS)")
            }
            required_columns = {"text", "start", "end"}
            if not required_columns <= columns:
                raise ManifestError(
                    f"{path.name}: NVTX_EVENTS lacks columns "
                    f"{sorted(required_columns - columns)}"
                )
            placeholders = ",".join("?" for _ in tick_labels)
            counts = dict(connection.execute(
                "SELECT text, COUNT(*) FROM NVTX_EVENTS "
                f"WHERE text IN ({placeholders}) GROUP BY text",
                tick_labels,
            ))
    except sqlite3.Error as error:
        raise ManifestError(f"cannot validate {path}: {error}") from error

    mismatches = {}
    for label in tick_labels:
        observed = counts.get(label, 0)
        accepted = {expected_frames}
        if label in termination_tick_labels:
            accepted.add(expected_frames + 1)
        if observed not in accepted:
            mismatches[label] = observed
    if mismatches:
        raise ManifestError(
            f"{path.name}: expected {expected_frames} ticks for each required operator; "
            f"observed={mismatches}"
        )


def validate_raw_profiles(
    directory: Path,
    manifest: Path,
    expected_sqlites: set[str],
    required_tables: tuple[str, ...],
    tick_labels: tuple[str, ...],
    termination_tick_labels: tuple[str, ...] = (),
) -> int | dict[str, int]:
    """Verify the exact raw population, digests, SQLite schema, and tick counts."""
    directory = directory.resolve()
    manifest = manifest.resolve()
    if not directory.is_dir():
        raise ManifestError(f"raw profile directory does not exist: {directory}")
    payload = _load_manifest(manifest)
    entries = _validate_manifest_structure(manifest, payload)

    manifest_names = set(entries)
    manifest_sqlites = {
        name for name, entry in entries.items() if entry["kind"] == "sqlite"
    }
    if manifest_sqlites != expected_sqlites:
        raise ManifestError(
            f"{manifest}: SQLite population mismatch; "
            f"missing={sorted(expected_sqlites - manifest_sqlites)}, "
            f"extra={sorted(manifest_sqlites - expected_sqlites)}"
        )
    actual_names = {
        candidate.name
        for pattern in ("profile_*.sqlite", "profile_*.nsys-rep")
        for candidate in directory.glob(pattern)
    }
    if actual_names != manifest_names:
        raise ManifestError(
            "raw profile population mismatch: "
            f"missing={sorted(manifest_names - actual_names)}, "
            f"extra={sorted(actual_names - manifest_names)}"
        )

    for name, entry in sorted(entries.items()):
        candidate = directory / name
        if not candidate.is_file():
            raise ManifestError(f"missing raw profile: {candidate}")
        observed_size = candidate.stat().st_size
        if observed_size != entry["bytes"]:
            raise ManifestError(
                f"{name}: byte count {observed_size} != manifest {entry['bytes']}"
            )
        observed_digest = _sha256(candidate)
        if observed_digest != entry["sha256"]:
            raise ManifestError(f"{name}: SHA-256 does not match manifest")

    if "frames_per_profile" in payload:
        frame_counts = {
            name: int(payload["frames_per_profile"]) for name in manifest_sqlites
        }
        result: int | dict[str, int] = int(payload["frames_per_profile"])
    else:
        frame_counts = {
            name: int(value)
            for name, value in payload["frames_by_profile"].items()
        }
        result = frame_counts
    allowed_termination_ticks = frozenset(termination_tick_labels)
    unknown = allowed_termination_ticks - set(tick_labels)
    if unknown:
        raise ManifestError(
            f"termination tick labels are not required tick labels: {sorted(unknown)}"
        )
    for name in sorted(manifest_sqlites):
        _validate_sqlite(
            directory / name,
            required_tables,
            tick_labels,
            frame_counts[name],
            allowed_termination_ticks,
        )
    return result


def validate_captured_profiles(
    directory: Path,
    expected_sqlites: set[str],
    expected_frames: int | dict[str, int],
    required_tables: tuple[str, ...],
    tick_labels: tuple[str, ...],
    termination_tick_labels: tuple[str, ...] = (),
) -> int | dict[str, int]:
    """Validate a newly captured full or compact profile population."""
    directory = directory.resolve()
    if not directory.is_dir():
        raise ManifestError(f"captured profile directory does not exist: {directory}")
    actual_sqlites = {path.name for path in directory.glob("profile_*.sqlite")}
    if actual_sqlites != expected_sqlites:
        raise ManifestError(
            "captured SQLite population mismatch: "
            f"missing={sorted(expected_sqlites - actual_sqlites)}, "
            f"extra={sorted(actual_sqlites - expected_sqlites)}"
        )
    expected_reports = {Path(name).with_suffix(".nsys-rep").name for name in expected_sqlites}
    actual_reports = {path.name for path in directory.glob("profile_*.nsys-rep")}
    if actual_reports == expected_reports:
        pass
    elif not actual_reports:
        storage_path = directory.parent / "profile-storage.json"
        try:
            storage = json.loads(storage_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ManifestError(
                f"captured Nsight reports are absent without valid compact-storage metadata: "
                f"{error}"
            ) from error
        if storage != {
            "schema": 1,
            "mode": "compact",
            "nsys_reports_retained": False,
        }:
            raise ManifestError(
                f"captured Nsight reports are absent but {storage_path} is not compact mode"
            )
    else:
        raise ManifestError(
            "captured Nsight report population mismatch: "
            f"missing={sorted(expected_reports - actual_reports)}, "
            f"extra={sorted(actual_reports - expected_reports)}"
        )
    for name in sorted(expected_sqlites | actual_reports):
        path = directory / name
        if not path.is_file() or path.stat().st_size <= 0:
            raise ManifestError(f"captured profile is missing or empty: {path}")

    allowed_termination_ticks = frozenset(termination_tick_labels)
    unknown = allowed_termination_ticks - set(tick_labels)
    if unknown:
        raise ManifestError(
            f"termination tick labels are not required tick labels: {sorted(unknown)}"
        )
    if isinstance(expected_frames, dict):
        if set(expected_frames) != expected_sqlites:
            raise ManifestError("captured frame-count population does not match profiles")
        frame_counts = expected_frames
    else:
        frame_counts = {name: expected_frames for name in expected_sqlites}
    for name in sorted(expected_sqlites):
        _validate_sqlite(
            directory / name,
            required_tables,
            tick_labels,
            frame_counts[name],
            allowed_termination_ticks,
        )
    return expected_frames
