#!/usr/bin/env python3
"""Analyze seeded per-invocation CUDA launch jitter from Nsight SQLite profiles."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import re
import sqlite3
import stat
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OPS = [
    "plax_cham_pre", "aortic_ste_pre", "b_mode_pers_pre", "plax_inference",
    "aortic_inference", "bmode_inference", "multiai_postprocessor", "holoviz",
]
OP_SET = set(OPS)
INFERENCE_OPS = {"plax_inference", "aortic_inference", "bmode_inference"}
APP_WARMUP_TICKS = 60
POST_ACTIVATION_WARMUP_ROUNDS = 5
TERMINATION_TICKS = 1
MODE_FRAMES = {"smoke": 200, "full": 15_000}
FIELD_RE = re.compile(r"([a-z_]+)=([^ ]+)")
PROFILE_RE = re.compile(
    r"profile_(smoke_)?random_offset_event_nGC_seed(\d+)\.(sqlite|nsys-rep)$")
REFERENCE_PROFILE_RE = re.compile(
    r"profile_(smoke_)?reference_greedy_nGC_seed(\d+)\.(sqlite|nsys-rep)$")
UINT64_MASK = (1 << 64) - 1


class AnalysisError(RuntimeError):
    pass


def fields(text: str) -> dict[str, str]:
    return dict(FIELD_RE.findall(text or ""))


def canonical_api(name: str) -> str:
    return re.sub(r"_v\d+$", "", name)


def empty_frame(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def parse_manifest(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def invalidate_validation(results: Path) -> Path:
    """Remove any receipt from an earlier attempt before validating inputs."""
    validation = results / "validation.json"
    if validation.is_dir() and not validation.is_symlink():
        raise AnalysisError(f"refusing validation path that is a directory: {validation}")
    try:
        validation.unlink(missing_ok=True)
    except OSError as error:
        raise AnalysisError(f"cannot invalidate stale receipt {validation}: {error}") from error
    return validation


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            frame.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_batch(results: Path) -> dict[str, str]:
    if not (results / "COMPLETE").is_file():
        raise AnalysisError(f"{results}: batch is not marked COMPLETE")
    if (results / "IN_PROGRESS").exists() or (results / "FAILED").exists():
        raise AnalysisError(f"{results}: batch has an active or failed marker")
    clock_path = results / "clock_verification.env"
    if not clock_path.is_file() or parse_manifest(clock_path).get("verified") != "1":
        raise AnalysisError(f"{results}: missing verified clock postcondition")
    digest_path = results / "batch_manifest.sha256"
    if not digest_path.is_file():
        raise AnalysisError(f"{results}: missing sealed batch manifest")
    sealed_digests: dict[str, str] = {}
    for line in digest_path.read_text().splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            raise AnalysisError(f"{digest_path}: invalid SHA-256 manifest line: {line!r}")
        expected, relative = match.groups()
        if relative in sealed_digests:
            raise AnalysisError(f"{digest_path}: duplicate sealed path: {relative}")
        candidate = (results / relative).resolve()
        try:
            candidate.relative_to(results.resolve())
        except ValueError as error:
            raise AnalysisError(f"{digest_path}: path escapes batch: {relative}") from error
        if not candidate.is_file():
            raise AnalysisError(f"{digest_path}: missing sealed file: {relative}")
        if candidate.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            raise AnalysisError(f"{digest_path}: sealed input remains writable: {relative}")
        if sha256_file(candidate) != expected:
            raise AnalysisError(f"{digest_path}: digest mismatch: {relative}")
        sealed_digests[relative] = expected
    if not sealed_digests:
        raise AnalysisError(f"{digest_path}: empty sealed batch manifest")
    if digest_path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
        raise AnalysisError(f"{digest_path}: manifest remains writable")
    required = {
        "source.sha256", "binary.sha256", "interposer.sha256",
        "replayer.sha256", "replayer_header.sha256",
    }
    sealed_names = set(sealed_digests)
    if not required <= sealed_names:
        raise AnalysisError(
            f"{digest_path}: missing required sealed provenance: {sorted(required - sealed_names)}")
    return sealed_digests


def splitmix64(value: int) -> int:
    """Match the experiment's unsigned 64-bit SplitMix64 implementation."""
    value = (value + 0x9E3779B97F4A7C15) & UINT64_MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & UINT64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & UINT64_MASK
    return (value ^ (value >> 31)) & UINT64_MASK


def expected_offset_us(
    seed: int, round_id: int, op_id: int, offset_min: int, offset_max: int,
) -> int:
    if not (0 <= seed <= UINT64_MASK and 0 <= round_id <= UINT64_MASK):
        raise AnalysisError(f"seed/round outside uint64: seed={seed} round={round_id}")
    if not (0 <= op_id < len(OPS)):
        raise AnalysisError(f"operator ID outside protocol range: {op_id}")
    if not (0 <= offset_min <= offset_max <= UINT64_MASK):
        raise AnalysisError(f"offset range outside uint64: {offset_min}..{offset_max}")
    counter = (
        seed
        ^ ((round_id * 0xD2B74407B1CE6E93) & UINT64_MASK)
        ^ ((op_id * 0xCA5A826395121157) & UINT64_MASK)
    ) & UINT64_MASK
    span = offset_max - offset_min + 1
    random_value = splitmix64(counter)
    return offset_min + (random_value if span == (1 << 64) else random_value % span)


def configured_frames(profile: Path, mode: str, seed: int) -> tuple[int, int, int, float]:
    label = profile.stem.removeprefix("profile_")
    manifest = profile.parent / "configs_resolved" / f"{label}.env"
    if not manifest.is_file():
        raise AnalysisError(f"{profile}: missing immutable run manifest {manifest}")
    values = parse_manifest(manifest)
    expected_fields = {
        "profile_label": label,
        "seed": str(seed),
        "scheduler": "event_based",
        "random_offset_enabled": "1",
    }
    mismatches = {
        key: (values.get(key), expected)
        for key, expected in expected_fields.items() if values.get(key) != expected
    }
    if mismatches:
        raise AnalysisError(f"{manifest}: protocol manifest mismatch: {mismatches}")
    try:
        offset_min = int(values["offset_min_us"])
        offset_max = int(values["offset_max_us"])
    except (KeyError, ValueError) as error:
        raise AnalysisError(f"{manifest}: missing or invalid offset range") from error
    if offset_min < 0 or offset_max < offset_min or offset_max > UINT64_MASK:
        raise AnalysisError(f"{manifest}: invalid offset range {offset_min}..{offset_max}")
    try:
        soften_ms = float(values["soften_ms"])
    except (KeyError, ValueError) as error:
        raise AnalysisError(f"{manifest}: missing or invalid soften_ms") from error
    if not 0 <= soften_ms <= 1000:
        raise AnalysisError(f"{manifest}: invalid soften_ms {soften_ms}")
    try:
        frames = int(values["frames"])
    except (KeyError, ValueError) as error:
        raise AnalysisError(f"{manifest}: missing or invalid frames field") from error
    expected = MODE_FRAMES[mode]
    if frames != expected:
        raise AnalysisError(
            f"{profile}: {mode} manifest configures {frames} frames; expected exactly {expected}")
    return frames, offset_min, offset_max, soften_ms


def source_tick_count(conn: sqlite3.Connection) -> int:
    return int(conn.execute(
        "SELECT count(*) FROM NVTX_EVENTS WHERE text = 'tick codelet: replayer'"
    ).fetchone()[0])


def parse_custom_nvtx(conn: sqlite3.Connection, seed: int):
    rows = conn.execute(
        "SELECT text, start, end, globalTid FROM NVTX_EVENTS "
        "WHERE text LIKE 'random_offset.%' ORDER BY start"
    )
    records: dict[str, list[dict]] = defaultdict(list)
    kind_map = {
        "random_offset.barrier_arrive": "barrier_arrive",
        "random_offset.barrier_release": "barrier_release",
        "random_offset.barrier_wait": "barrier_wait",
        "random_offset.invocation_entry": "invocation",
        "random_offset.offset_wait": "offset",
        "random_offset.compute_entry": "entry",
        "random_offset.compute": "compute",
    }
    for text, start, end, gtid in rows:
        prefix = next((key for key in kind_map if text.startswith(key)), None)
        if prefix is None:
            continue
        meta = fields(text)
        if "round" not in meta:
            continue
        kind = kind_map[prefix]
        record = {
            "seed": seed,
            "round": int(meta["round"]),
            "start_ns": int(start),
            "end_ns": int(end if end is not None else start),
            "global_tid": int(gtid if gtid is not None else -1),
        }
        if "op" in meta:
            record["op_name"] = meta["op"]
            if "op_id" in meta:
                record["op_id"] = int(meta["op_id"])
        if "requested_offset_us" in meta:
            record["requested_offset_us"] = int(meta["requested_offset_us"])
        if "seed" in meta:
            record["recorded_seed"] = int(meta["seed"])
        if "cpu" in meta:
            record["cpu_id"] = int(meta["cpu"])
        if "stage" in meta:
            record["stage"] = meta["stage"]
        if "anchor_kind" in meta:
            record["anchor_kind"] = meta["anchor_kind"]
        records[kind_map[prefix]].append(record)
    return {name: pd.DataFrame(values) for name, values in records.items()}


def validate_operator_matrix(
    frame: pd.DataFrame, frame_name: str, retained: list[int], profile: Path,
    seed: int, offset_min: int, offset_max: int,
) -> pd.DataFrame:
    required = {"seed", "round", "op_name", "op_id", "requested_offset_us"}
    missing = required - set(frame.columns)
    if missing:
        raise AnalysisError(f"{profile}: {frame_name} lacks fields {sorted(missing)}")
    selected = frame[frame["round"].isin(retained)].copy()
    bad_ops = sorted(set(selected.op_name) - OP_SET)
    if bad_ops:
        raise AnalysisError(f"{profile}: {frame_name} has unknown operators: {bad_ops}")
    cell_key = ["seed", "round", "op_name"]
    if selected.duplicated(cell_key, keep=False).any():
        raise AnalysisError(f"{profile}: duplicate {frame_name} seed/round/operator cells")
    expected_rows = len(retained) * len(OPS)
    if len(selected) != expected_rows:
        raise AnalysisError(
            f"{profile}: {frame_name} has {len(selected)} retained cells; "
            f"expected exactly {expected_rows}")
    if not (selected.groupby("round").op_name.nunique() == len(OPS)).all():
        raise AnalysisError(f"{profile}: {frame_name} retained matrix is incomplete")

    expected_ids = selected.op_name.map({name: index for index, name in enumerate(OPS)})
    bad_ids = selected[selected.op_id.astype("int64") != expected_ids.astype("int64")]
    if not bad_ids.empty:
        evidence = bad_ids[["round", "op_name", "op_id"]].head(10).to_dict("records")
        raise AnalysisError(f"{profile}: {frame_name} has incorrect operator IDs: {evidence}")

    expected_offsets = np.fromiter(
        (
            expected_offset_us(seed, int(row.round), int(row.op_id), offset_min, offset_max)
            for row in selected.itertuples(index=False)
        ),
        dtype=np.uint64,
        count=len(selected),
    )
    observed_offsets = selected.requested_offset_us.to_numpy(dtype=np.uint64)
    mismatches = np.flatnonzero(observed_offsets != expected_offsets)
    if len(mismatches):
        sample = []
        for position in mismatches[:10]:
            row = selected.iloc[int(position)]
            sample.append({
                "round": int(row["round"]),
                "op_name": row["op_name"],
                "recorded": int(row["requested_offset_us"]),
                "expected": int(expected_offsets[position]),
            })
        raise AnalysisError(
            f"{profile}: {frame_name} offsets do not match SplitMix64: {sample}")
    if "recorded_seed" in selected.columns:
        bad_seed = selected.recorded_seed.notna() & (selected.recorded_seed != seed)
        if bad_seed.any():
            raise AnalysisError(f"{profile}: {frame_name} records the wrong run seed")
    return selected


def validate_barrier_protocol(
    arrivals: pd.DataFrame, releases: pd.DataFrame, retained: list[int], profile: Path,
) -> pd.DataFrame:
    required_arrival = {"round", "op_name", "start_ns"}
    required_release = {"round", "start_ns"}
    if required_arrival - set(arrivals.columns):
        raise AnalysisError(f"{profile}: barrier arrivals lack required fields")
    if required_release - set(releases.columns):
        raise AnalysisError(f"{profile}: barrier releases lack required fields")
    selected_arrivals = arrivals[arrivals["round"].isin(retained)].copy()
    selected_releases = releases[releases["round"].isin(retained)].copy()
    if selected_arrivals.duplicated(["round", "op_name"], keep=False).any():
        raise AnalysisError(f"{profile}: duplicate barrier arrival cell")
    if selected_releases.duplicated(["round"], keep=False).any():
        raise AnalysisError(f"{profile}: duplicate barrier release cell")
    expected_arrivals = len(retained) * len(OPS)
    expected_releases = len(retained)
    if len(selected_arrivals) != expected_arrivals or len(selected_releases) != expected_releases:
        raise AnalysisError(
            f"{profile}: incomplete barrier evidence: arrivals={len(selected_arrivals)}/"
            f"{expected_arrivals}, releases={len(selected_releases)}/{expected_releases}")
    if set(selected_arrivals.op_name) != OP_SET:
        raise AnalysisError(f"{profile}: wrong operators in post-compute barrier")
    counts = selected_arrivals.groupby("round").op_name.nunique()
    if not (counts.reindex(retained, fill_value=0) == len(OPS)).all():
        raise AnalysisError(f"{profile}: incomplete post-compute barrier generation")
    release_times = selected_releases[["round", "start_ns"]].rename(
        columns={"start_ns": "barrier_release_ns"})
    checked = selected_arrivals.merge(
        release_times, on=["round"], how="left", validate="many_to_one")
    if checked.barrier_release_ns.isna().any() or (
        checked.start_ns > checked.barrier_release_ns
    ).any():
        raise AnalysisError(f"{profile}: barrier release precedes an arrival")
    return release_times


def validate_and_join_timing(
    frames: dict[str, pd.DataFrame], profile: Path, mode: str,
    configured: int, observed_source_ticks: int, seed: int,
    offset_min: int, offset_max: int, soften_ms: float,
):
    required = (
        "barrier_arrive", "barrier_release", "invocation", "offset", "entry",
        "compute",
    )
    missing = [name for name in required if name not in frames or frames[name].empty]
    if missing:
        raise AnalysisError(f"{profile}: missing NVTX classes: {missing}")

    # Holoscan emits one final source tick while terminating. The experiment
    # drops that tick, so a complete N-frame profile has N+1 raw source ticks.
    expected_source_ticks = configured + TERMINATION_TICKS
    if observed_source_ticks != expected_source_ticks:
        raise AnalysisError(
            f"{profile}: observed {observed_source_ticks} replayer ticks; expected exactly "
            f"{expected_source_ticks} for configured_frames={configured}")

    computes = frames["compute"]
    bad_ops = sorted(set(computes.op_name) - OP_SET)
    if bad_ops:
        raise AnalysisError(f"{profile}: unknown operators: {bad_ops}")
    counts = computes.groupby("round").op_name.nunique()
    complete = sorted(int(round_id) for round_id, count in counts.items() if count == len(OPS))
    nonterminal_incomplete = [
        int(round_id) for round_id, count in counts.items()
        if count != len(OPS) and int(round_id) != int(counts.index.max())
    ]
    if nonterminal_incomplete:
        raise AnalysisError(
            f"{profile}: nonterminal incomplete rounds: {nonterminal_incomplete[:10]}")

    complete_before_termination = configured - APP_WARMUP_TICKS
    terminal_round_incomplete = len(complete) == complete_before_termination - 1
    if len(complete) not in {complete_before_termination, complete_before_termination - 1}:
        raise AnalysisError(
            f"{profile}: observed {len(complete)} complete operator rounds; expected "
            f"{complete_before_termination} or {complete_before_termination - 1} after "
            f"{APP_WARMUP_TICKS} warmup ticks")
    if terminal_round_incomplete and not nonterminal_incomplete and counts.iloc[-1] == len(OPS):
        raise AnalysisError(f"{profile}: missing complete round is not the terminal round")
    expected_ids = list(range(complete[0], complete[0] + len(complete)))
    if complete != expected_ids:
        raise AnalysisError(f"{profile}: complete operator-round IDs are not contiguous")

    retained = complete[POST_ACTIVATION_WARMUP_ROUNDS:]
    if not terminal_round_incomplete:
        retained = retained[:-TERMINATION_TICKS]
    expected_retained = configured - APP_WARMUP_TICKS - POST_ACTIVATION_WARMUP_ROUNDS - TERMINATION_TICKS
    if len(retained) != expected_retained:
        raise AnalysisError(
            f"{profile}: retained {len(retained)} rounds; expected exactly {expected_retained}")

    barrier_releases = validate_barrier_protocol(
        frames["barrier_arrive"], frames["barrier_release"], retained, profile)
    validated = {
        frame_name: validate_operator_matrix(
            frames[frame_name], frame_name, retained, profile,
            seed, offset_min, offset_max)
        for frame_name in ("compute", "invocation", "offset", "entry")
    }

    timing = validated["compute"].copy()
    timing = timing.rename(columns={
        "start_ns": "compute_range_start_ns",
        "end_ns": "compute_range_end_ns",
        "global_tid": "compute_global_tid",
        "cpu_id": "compute_range_cpu_id",
    })
    key = ["seed", "round", "op_name", "op_id", "requested_offset_us"]
    for frame_name, start_name in [
        ("invocation", "invocation_entry_ns"),
        ("offset", "offset_wait_start_ns"),
        ("entry", "compute_entry_ns"),
    ]:
        source = validated[frame_name].copy()
        columns = key + ["start_ns", "global_tid"]
        if "cpu_id" in source.columns:
            columns.append("cpu_id")
        source = source[columns].rename(columns={
            "start_ns": start_name,
            "global_tid": f"{frame_name}_global_tid",
            "cpu_id": f"{frame_name}_cpu_id",
        })
        timing = timing.merge(source, on=key, how="left", validate="one_to_one")

    timing = timing.merge(
        barrier_releases.rename(columns={"barrier_release_ns": "operator_release_ns"}),
        on="round", how="left", validate="many_to_one")
    timing["anchor_kind"] = "eight_way_post_compute_barrier"
    expected_rows = expected_retained * len(OPS)
    if len(timing) != expected_rows or timing.isna().any().any():
        raise AnalysisError(
            f"{profile}: timing matrix incomplete; rows={len(timing)}, expected={expected_rows}")
    if not (timing.groupby("round").op_name.nunique() == len(OPS)).all():
        raise AnalysisError(f"{profile}: retained round/operator matrix is incomplete")

    timing["release_to_invocation_us"] = (
        timing.invocation_entry_ns - timing.operator_release_ns) / 1e3
    timing["observed_offset_wait_us"] = (
        timing.compute_entry_ns - timing.invocation_entry_ns) / 1e3
    timing["offset_jitter_us"] = timing.observed_offset_wait_us - timing.requested_offset_us
    timing["compute_duration_ms"] = (
        timing.compute_range_end_ns - timing.compute_range_start_ns) / 1e6 - soften_ms
    timing["soften_ms"] = soften_ms
    if (timing.compute_duration_ms < 0).any():
        raise AnalysisError(f"{profile}: measured compute shorter than soften interval")
    if (timing.compute_entry_ns < timing.invocation_entry_ns).any():
        raise AnalysisError(f"{profile}: compute entry precedes invocation entry")
    return timing, retained


def fetch_runtime(conn: sqlite3.Connection, timing: pd.DataFrame) -> pd.DataFrame:
    lo = int(timing.operator_release_ns.min())
    hi = int(timing.compute_range_end_ns.max())
    runtime = pd.read_sql_query(
        "SELECT r.nameId AS api_name_id, r.start AS start_ns, r.end AS end_ns, "
        "r.globalTid AS global_tid, r.correlationId AS correlation_id "
        "FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId "
        "WHERE r.start >= ? AND r.start <= ? ORDER BY r.start",
        conn, params=(lo, hi),
    )
    if runtime.empty:
        return runtime
    name_ids = runtime.pop("api_name_id").to_numpy(dtype=np.int64, copy=False)
    unique_name_ids = np.unique(name_ids)
    names: dict[int, str] = {}
    # Keep each SQL statement below SQLite's usual 999-parameter limit.
    for begin in range(0, len(unique_name_ids), 900):
        chunk = unique_name_ids[begin:begin + 900]
        placeholders = ",".join("?" for _ in chunk)
        names.update({
            int(name_id): canonical_api(value)
            for name_id, value in conn.execute(
                f"SELECT id, value FROM StringIds WHERE id IN ({placeholders})",
                tuple(int(name_id) for name_id in chunk),
            )
        })
    missing_names = sorted(set(map(int, unique_name_ids)) - set(names))
    if missing_names:
        raise AnalysisError(
            f"runtime API calls reference missing StringIds: {missing_names[:10]}")
    categories = sorted(set(names.values()))
    category_codes = {name: index for index, name in enumerate(categories)}
    name_id_codes = {name_id: category_codes[name] for name_id, name in names.items()}
    codes = np.fromiter(
        (name_id_codes[int(name_id)] for name_id in name_ids),
        dtype=np.int32,
        count=len(name_ids),
    )
    runtime["api_name"] = pd.Categorical.from_codes(codes, categories=categories)
    runtime["global_tid"] = runtime.global_tid.fillna(-1).astype("int64")
    runtime["correlation_id"] = runtime.correlation_id.fillna(-1).astype("int64")
    runtime["duration_us"] = (runtime.end_ns - runtime.start_ns) / 1e3
    return runtime


def fetch_graphs(conn: sqlite3.Connection) -> pd.DataFrame:
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" not in tables:
        raise AnalysisError("profile lacks CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
    columns = {row[1] for row in conn.execute(
        "PRAGMA table_info(CUPTI_ACTIVITY_KIND_GRAPH_TRACE)"
    ).fetchall()}
    required = {"graphId", "correlationId", "start", "end"}
    if not required <= columns:
        raise AnalysisError(f"graph trace lacks required columns: {sorted(required - columns)}")
    return pd.read_sql_query(
        "SELECT graphId AS graph_id, correlationId AS correlation_id "
        "FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE correlationId IS NOT NULL", conn)


def _validate_nonoverlap(windows: pd.DataFrame, group_column: str, path: Path) -> None:
    for key, group in windows.groupby(group_column, sort=False):
        ordered = group.sort_values("compute_range_start_ns")
        starts = ordered.compute_range_start_ns.to_numpy(dtype=np.int64)
        ends = ordered.compute_range_end_ns.to_numpy(dtype=np.int64)
        if len(starts) > 1 and np.any(starts[1:] < ends[:-1]):
            raise AnalysisError(
                f"{path}: overlapping compute windows for {group_column}={key}; "
                "indexed ownership would be ambiguous")


def indexed_window_owners(
    events: pd.DataFrame, windows: pd.DataFrame, event_group: str,
    window_group: str, path: Path,
) -> np.ndarray:
    """Return timing-row indices by sorted interval lookup.

    Complexity is O((C + W) log W) across C events and W windows. Windows must
    not overlap within a group, which is true for one CPU thread or one operator.
    """
    owners = np.full(len(events), -1, dtype=np.int64)
    if events.empty or windows.empty:
        return owners
    _validate_nonoverlap(windows, window_group, path)
    events = events.reset_index(drop=True)
    grouped_windows = {
        key: group.sort_values("compute_range_start_ns")
        for key, group in windows.groupby(window_group, sort=False)
    }
    for key, calls in events.groupby(event_group, sort=False):
        candidates = grouped_windows.get(key)
        if candidates is None:
            continue
        starts = candidates.compute_range_start_ns.to_numpy(dtype=np.int64)
        ends = candidates.compute_range_end_ns.to_numpy(dtype=np.int64)
        indices = candidates.index.to_numpy(dtype=np.int64)
        call_starts = calls.start_ns.to_numpy(dtype=np.int64)
        call_ends = calls.end_ns.to_numpy(dtype=np.int64)
        slots = np.searchsorted(starts, call_starts, side="right") - 1
        valid_slot = slots >= 0
        safe_slots = np.maximum(slots, 0)
        valid = valid_slot & (call_ends <= ends[safe_slots])
        positions = calls.index.to_numpy(dtype=np.int64, copy=False)
        owners[positions[valid]] = indices[safe_slots[valid]]
    return owners


ATTRIBUTED_COLUMNS = [
    "seed", "round", "op_name", "op_id", "requested_offset_us", "api_name",
    "start_ns", "end_ns", "duration_us", "global_tid", "correlation_id",
    "graph_id", "attribution_method", "compute_to_api_us", "invocation_to_api_us",
]
UNATTRIBUTED_COLUMNS = [
    "api_name", "start_ns", "end_ns", "global_tid", "correlation_id", "graph_id", "reason",
]


def attribute_runtime(
    runtime: pd.DataFrame, timing: pd.DataFrame, graphs: pd.DataFrame, path: Path,
):
    if runtime.empty:
        return empty_frame(ATTRIBUTED_COLUMNS), empty_frame(UNATTRIBUTED_COLUMNS)

    runtime = runtime.reset_index(drop=True)
    timing = timing.reset_index(drop=True)
    direct = indexed_window_owners(
        runtime, timing, "global_tid", "compute_global_tid", path)
    graph_correlation = {}
    for row in graphs.itertuples(index=False):
        correlation_id = int(row.correlation_id)
        graph_id = int(row.graph_id)
        previous = graph_correlation.setdefault(correlation_id, graph_id)
        if previous != graph_id:
            raise AnalysisError(
                f"{path}: correlation {correlation_id} maps to multiple CUDA graphs")
    graph_ids = runtime.correlation_id.map(graph_correlation).fillna(-1).to_numpy(
        dtype=np.int64)

    # Establish graph identity only from direct same-thread containment. A
    # foreign-thread launch can use a known graph identity, but temporal
    # containment alone can never create that identity.
    graph_evidence: dict[int, set[str]] = defaultdict(set)
    direct_graph_positions = np.flatnonzero((graph_ids >= 0) & (direct >= 0))
    timing_op_names = timing.op_name.to_numpy(dtype=object, copy=False)
    for pos in direct_graph_positions:
        graph_id = int(graph_ids[pos])
        owner_name = timing_op_names[direct[pos]]
        if owner_name not in INFERENCE_OPS:
            raise AnalysisError(
                f"{path}: CUDA graph {graph_id} directly maps to non-inference {owner_name}")
        graph_evidence[graph_id].add(owner_name)

    conflicts = {graph_id: sorted(owners) for graph_id, owners in graph_evidence.items()
                 if len(owners) > 1}
    if conflicts:
        raise AnalysisError(f"{path}: conflicting CUDA graph ownership evidence: {conflicts}")
    graph_owner = {graph_id: next(iter(owners)) for graph_id, owners in graph_evidence.items()}
    unknown_graphs = sorted(set(graph_ids[graph_ids >= 0]) - set(graph_owner))
    if unknown_graphs:
        raise AnalysisError(
            f"{path}: CUDA graphs lack direct same-thread inference ownership evidence: "
            f"{unknown_graphs[:10]}")

    # A graph identity selects the operator. A second indexed lookup selects
    # that operator's round without scanning all timing windows.
    graph_positions = np.flatnonzero(graph_ids >= 0)
    mapped = np.full(len(runtime), -1, dtype=np.int64)
    if len(graph_positions):
        graph_events = runtime.iloc[graph_positions][["start_ns", "end_ns"]].copy()
        graph_events["graph_owner"] = [
            graph_owner[int(graph_id)] for graph_id in graph_ids[graph_positions]
        ]
        graph_event_owners = indexed_window_owners(
            graph_events, timing, "graph_owner", "op_name", path)
        mapped[graph_positions] = graph_event_owners

    owner_indices = direct.copy()
    graph_owned = (owner_indices < 0) & (mapped >= 0)
    owner_indices[graph_owned] = mapped[graph_owned]
    attributed_positions = np.flatnonzero(owner_indices >= 0)
    missed_positions = np.flatnonzero(owner_indices < 0)

    if len(attributed_positions):
        call_rows = runtime.iloc[attributed_positions].reset_index(drop=True)
        owner_rows = timing.iloc[owner_indices[attributed_positions]].reset_index(drop=True)
        attributed_direct = direct[attributed_positions] >= 0
        attributed_graph = graph_ids[attributed_positions] >= 0
        methods = np.full(
            len(attributed_positions), "globalTid+indexed-containment", dtype=object)
        methods[~attributed_direct] = (
            "graph-correlation+graph-identity+indexed-op-window")
        methods[attributed_direct & attributed_graph] = (
            "globalTid+indexed-containment+graph-correlation")
        attributed = pd.DataFrame({
            "seed": owner_rows.seed.to_numpy(dtype=np.int64, copy=False),
            "round": owner_rows["round"].to_numpy(dtype=np.int64, copy=False),
            "op_name": owner_rows.op_name.to_numpy(dtype=object, copy=False),
            "op_id": owner_rows.op_id.to_numpy(dtype=np.int64, copy=False),
            "requested_offset_us": owner_rows.requested_offset_us.to_numpy(
                dtype=np.int64, copy=False),
            "api_name": call_rows.api_name.array,
            "start_ns": call_rows.start_ns.to_numpy(dtype=np.int64, copy=False),
            "end_ns": call_rows.end_ns.to_numpy(dtype=np.int64, copy=False),
            "duration_us": call_rows.duration_us.to_numpy(dtype=float, copy=False),
            "global_tid": call_rows.global_tid.to_numpy(dtype=np.int64, copy=False),
            "correlation_id": call_rows.correlation_id.to_numpy(dtype=np.int64, copy=False),
            "graph_id": graph_ids[attributed_positions],
            "attribution_method": methods,
            "compute_to_api_us": (
                call_rows.start_ns.to_numpy(dtype=np.int64, copy=False)
                - owner_rows.compute_range_start_ns.to_numpy(dtype=np.int64, copy=False)
            ) / 1e3,
            "invocation_to_api_us": (
                call_rows.start_ns.to_numpy(dtype=np.int64, copy=False)
                - owner_rows.invocation_entry_ns.to_numpy(dtype=np.int64, copy=False)
            ) / 1e3,
        }, columns=ATTRIBUTED_COLUMNS)
    else:
        attributed = empty_frame(ATTRIBUTED_COLUMNS)

    if len(missed_positions):
        call_rows = runtime.iloc[missed_positions].reset_index(drop=True)
        missed_graph_ids = graph_ids[missed_positions]
        reasons = np.full(len(missed_positions), "no same-thread owner", dtype=object)
        reasons[missed_graph_ids >= 0] = (
            "graph-correlated call lacks unambiguous graph/operator window evidence")
        unattributed = pd.DataFrame({
            "api_name": call_rows.api_name.array,
            "start_ns": call_rows.start_ns.to_numpy(dtype=np.int64, copy=False),
            "end_ns": call_rows.end_ns.to_numpy(dtype=np.int64, copy=False),
            "global_tid": call_rows.global_tid.to_numpy(dtype=np.int64, copy=False),
            "correlation_id": call_rows.correlation_id.to_numpy(dtype=np.int64, copy=False),
            "graph_id": missed_graph_ids,
            "reason": reasons,
        }, columns=UNATTRIBUTED_COLUMNS)
    else:
        unattributed = empty_frame(UNATTRIBUTED_COLUMNS)
    return attributed, unattributed


def sweep_depth(calls: pd.DataFrame):
    if calls.empty:
        return Counter(), 0
    starts = calls.start_ns.to_numpy(dtype=np.int64)
    ends = calls.end_ns.to_numpy(dtype=np.int64)
    timestamps = np.concatenate([starts, ends])
    deltas = np.concatenate([np.ones(len(starts), dtype=np.int8),
                             -np.ones(len(ends), dtype=np.int8)])
    # End events precede start events at equal timestamps.
    order = np.lexsort((deltas, timestamps))
    durations, depth, peak = Counter(), 0, 0
    previous = int(timestamps[order[0]])
    for index in order:
        timestamp = int(timestamps[index])
        if timestamp > previous and depth > 0:
            durations[depth] += timestamp - previous
        depth += int(deltas[index])
        peak = max(peak, depth)
        previous = timestamp
    return durations, peak


def _pair_overlaps(group: pd.DataFrame) -> Counter:
    """Aggregate overlaps in O(C log C + P), where P is actual overlap pairs."""
    active_heap = []
    active = {}
    totals = Counter()
    for uid, call in enumerate(group.sort_values("start_ns").itertuples(index=False)):
        start, end = int(call.start_ns), int(call.end_ns)
        while active_heap and active_heap[0][0] <= start:
            _, expired = heapq.heappop(active_heap)
            active.pop(expired, None)
        for other_end, other_op in active.values():
            if other_op == call.op_name:
                continue
            overlap = min(end, other_end) - start
            if overlap > 0:
                totals[tuple(sorted((other_op, call.op_name)))] += overlap
        active[uid] = (end, call.op_name)
        heapq.heappush(active_heap, (end, uid))
    return totals


def overlap_outputs(calls: pd.DataFrame):
    depth_rows, pair_rows, round_summary = [], [], []
    for (seed, round_id), group in calls.groupby(["seed", "round"], sort=False):
        durations, peak = sweep_depth(group)
        total = sum(durations.values())
        for depth, ns in sorted(durations.items()):
            depth_rows.append({
                "scope": "round", "seed": seed, "round": round_id, "depth": depth,
                "duration_us": ns / 1e3, "fraction": ns / total if total else 0.0,
            })
        round_summary.append({
            "seed": seed, "round": round_id, "max_api_overlap_depth": peak,
            "attributed_calls": len(group),
        })
        for (op_a, op_b), ns in _pair_overlaps(group).items():
            pair_rows.append({
                "scope": "round", "seed": seed, "round": round_id,
                "op_a": op_a, "op_b": op_b, "overlap_us": ns / 1e3,
            })
    depth_columns = [
        "scope", "seed", "round", "depth", "duration_us", "fraction",
    ]
    depth = pd.DataFrame(depth_rows, columns=depth_columns)
    # Different seeds are independent profiler executions whose timestamps do
    # not share an epoch. Sweep continuously across adjacent rounds within each
    # seed, then aggregate; never manufacture overlap between separate runs.
    global_durations = Counter()
    global_pairs = Counter()
    for _, seed_calls in calls.groupby("seed", sort=False):
        seed_durations, _ = sweep_depth(seed_calls)
        global_durations.update(seed_durations)
        global_pairs.update(_pair_overlaps(seed_calls))
    global_total = sum(global_durations.values())
    global_depth_rows = [{
        "scope": "global", "seed": -1, "round": -1, "depth": overlap_depth,
        "duration_us": duration_ns / 1e3,
        "fraction": duration_ns / global_total if global_total else 0.0,
    } for overlap_depth, duration_ns in sorted(global_durations.items())]
    if global_depth_rows:
        depth = pd.concat(
            [depth, pd.DataFrame(global_depth_rows, columns=depth_columns)],
            ignore_index=True,
        )

    pair_columns = [
        "scope", "seed", "round", "op_a", "op_b", "overlap_us",
    ]
    pairs = pd.DataFrame(pair_rows, columns=pair_columns)
    global_pair_rows = [{
        "scope": "global", "seed": -1, "round": -1,
        "op_a": op_a, "op_b": op_b, "overlap_us": duration_ns / 1e3,
    } for (op_a, op_b), duration_ns in global_pairs.items()]
    if global_pair_rows:
        pairs = pd.concat(
            [pairs, pd.DataFrame(global_pair_rows, columns=pair_columns)],
            ignore_index=True,
        )
    return depth, pairs, pd.DataFrame(round_summary)


def summaries(timing: pd.DataFrame, calls: pd.DataFrame):
    op_rows = []
    for (seed, op), group in timing.groupby(["seed", "op_name"]):
        values = group.compute_duration_ms.to_numpy()
        op_rows.append({
            "seed": seed, "op_name": op, "max_ms": values.max(),
            "p99_ms": np.percentile(values, 99), "median_ms": np.median(values),
            "n_ticks": len(values),
        })
    api_rows = []
    for (seed, op, api), group in calls.groupby(
        ["seed", "op_name", "api_name"], observed=True,
    ):
        values = group.duration_us.to_numpy()
        api_rows.append({
            "seed": seed, "op_name": op, "api_name": api, "max_us": values.max(),
            "p99_us": np.percentile(values, 99), "median_us": np.median(values),
            "n_calls": len(values),
        })
    return pd.DataFrame(op_rows), pd.DataFrame(api_rows)


def complete_round_evidence(
    seed: int, retained: list[int], attributed: pd.DataFrame, expected_frames: int,
) -> list[dict[str, int]]:
    """Validate and summarize CUDA evidence for every retained operator cell."""
    expected_cells = pd.MultiIndex.from_product(
        [retained, OPS], names=["round", "op_name"])
    call_counts = attributed.groupby(["round", "op_name"], observed=True).size().reindex(
        expected_cells, fill_value=0)
    missing_calls = [
        (int(round_id), str(op_name))
        for (round_id, op_name), count in call_counts.items() if count == 0
    ]
    if missing_calls:
        raise AnalysisError(
            f"seed {seed}: retained operator cells lack attributed CUDA calls: "
            f"{missing_calls[:10]}")

    graph_launches = attributed[
        attributed.op_name.isin(INFERENCE_OPS)
        & attributed.api_name.eq("cudaGraphLaunch")
        & attributed.graph_id.ge(0)
    ]
    expected_inference_cells = pd.MultiIndex.from_product(
        [retained, sorted(INFERENCE_OPS)], names=["round", "op_name"])
    graph_counts = graph_launches.groupby(
        ["round", "op_name"], observed=True,
    ).size().reindex(expected_inference_cells, fill_value=0)
    missing_graph_launches = [
        (int(round_id), str(op_name))
        for (round_id, op_name), count in graph_counts.items() if count == 0
    ]
    if missing_graph_launches:
        raise AnalysisError(
            f"seed {seed}: retained inference cells lack graph-correlated "
            f"cudaGraphLaunch evidence: {missing_graph_launches[:10]}")

    per_round_calls = call_counts.groupby(level="round").sum()
    expected_retained = (
        expected_frames - APP_WARMUP_TICKS
        - POST_ACTIVATION_WARMUP_ROUNDS - TERMINATION_TICKS)
    return [{
        "seed": seed,
        "round": round_id,
        "operators": len(OPS),
        "configured_frames": expected_frames,
        "expected_retained_rounds": expected_retained,
        "attributed_calls": int(per_round_calls.get(round_id, 0)),
    } for round_id in retained]


def plot_cpu_contention(per_op: pd.DataFrame, output: Path) -> None:
    """Plot conservative per-operator CPU measurements across all seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped = per_op.groupby("op_name", as_index=True).agg(
        measured_max_ms=("max_ms", "max"),
        highest_seed_p99_ms=("p99_ms", "max"),
    ).reindex(OPS)
    if grouped.isna().any().any():
        raise AnalysisError("cannot plot CPU contention: missing operator statistics")
    labels = [name.replace("multiai_", "").replace("_", "\n") for name in OPS]
    x = np.arange(len(OPS))
    width = 0.38
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.stem}.", suffix=output.suffix, dir=output.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    fig, axis = plt.subplots(figsize=(10.5, 4.2))
    try:
        axis.bar(x - width / 2, grouped.highest_seed_p99_ms, width,
                 label="Highest per-seed p99")
        axis.bar(x + width / 2, grouped.measured_max_ms, width,
                 label="Measured maximum")
        axis.set_ylabel("CPU compute time (ms)")
        axis.set_xticks(x, labels)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(temporary, dpi=180, format=output.suffix.lstrip("."))
        if temporary.stat().st_size == 0:
            raise AnalysisError(f"plot generation produced an empty file: {temporary}")
        os.replace(temporary, output)
    finally:
        plt.close(fig)
        temporary.unlink(missing_ok=True)


def discover_profiles(results: Path, mode: str, sealed_digests: dict[str, str]):
    paths = sorted(
        list(results.glob("profile_*.sqlite"))
        + list(results.glob("profile_*.nsys-rep")))
    if not paths:
        raise AnalysisError(f"No raw profiles in {results}")
    expected = {0}
    by_seed: dict[int, dict[str, Path]] = defaultdict(dict)
    for path in paths:
        match = PROFILE_RE.fullmatch(path.name)
        reference_match = REFERENCE_PROFILE_RE.fullmatch(path.name)
        if reference_match and bool(reference_match.group(1)) == (mode == "smoke"):
            if path.stat().st_size <= 0:
                raise AnalysisError(f"{path}: raw reference profile is empty")
            if path.name not in sealed_digests:
                raise AnalysisError(
                    f"{path}: raw reference profile is not sealed in batch_manifest.sha256")
            continue
        if not match or bool(match.group(1)) != (mode == "smoke"):
            raise AnalysisError(f"{results}: noncanonical or wrong-mode raw profile {path.name}")
        seed = int(match.group(2))
        extension = match.group(3)
        if extension in by_seed[seed]:
            raise AnalysisError(f"duplicate {extension} profile for seed {seed}")
        by_seed[seed][extension] = path
    if set(by_seed) != expected:
        raise AnalysisError(
            f"{mode} analysis requires seeds {sorted(expected)} exactly; "
            f"found {sorted(by_seed)}")
    sqlite_by_seed = {}
    raw_pairs = []
    prefix = "smoke_" if mode == "smoke" else ""
    required_extensions = {"sqlite"}
    if any(name.endswith(".nsys-rep") for name in sealed_digests):
        required_extensions.add("nsys-rep")
    for seed in sorted(expected):
        pair = by_seed[seed]
        if set(pair) != required_extensions:
            raise AnalysisError(
                f"seed {seed} has the wrong sealed profile kinds; "
                f"found {sorted(pair)}")
        canonical_stem = f"profile_{prefix}random_offset_event_nGC_seed{seed}"
        for extension, path in pair.items():
            expected_name = f"{canonical_stem}.{extension}"
            if path.name != expected_name:
                raise AnalysisError(
                    f"seed {seed} raw profile is not canonical: {path.name} != {expected_name}")
            if path.stat().st_size <= 0:
                raise AnalysisError(f"{path}: raw profile is empty")
            if path.name not in sealed_digests:
                raise AnalysisError(f"{path}: raw profile is not sealed in batch_manifest.sha256")
        sqlite_by_seed[seed] = pair["sqlite"]
        evidence = {
            "seed": seed,
            "sqlite": {
                "path": pair["sqlite"].name,
                "bytes": pair["sqlite"].stat().st_size,
                "sha256": sealed_digests[pair["sqlite"].name],
            },
        }
        if "nsys-rep" in pair:
            evidence["nsys_rep"] = {
                "path": pair["nsys-rep"].name,
                "bytes": pair["nsys-rep"].stat().st_size,
                "sha256": sealed_digests[pair["nsys-rep"].name],
            }
        raw_pairs.append(evidence)
    return sqlite_by_seed, raw_pairs


def output_evidence(path: Path, results: Path) -> dict[str, object]:
    if not path.is_file() or path.stat().st_size == 0:
        raise AnalysisError(f"fresh analysis output is missing or empty: {path}")
    try:
        display_path = path.resolve().relative_to(results.resolve()).as_posix()
    except ValueError:
        display_path = str(path.resolve())
    return {
        "path": display_path,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True,
                        help="immutable run batch containing SQLite profiles")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="writable directory for derived CSVs and validation receipt")
    parser.add_argument("--img", type=Path, default=None)
    parser.add_argument("--mode", choices=("full", "smoke"), default="full")
    parser.add_argument("--captured", action="store_true",
                        help="analyze a newly captured, unsealed profile pair")
    args = parser.parse_args(argv)
    output_dir = args.output_dir.resolve()
    if output_dir == args.results.resolve():
        raise AnalysisError("--output-dir must differ from the immutable --results batch")
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_path = invalidate_validation(output_dir)
    if args.captured:
        captured_paths = sorted(
            list(args.results.glob("profile_*.sqlite"))
            + list(args.results.glob("profile_*.nsys-rep"))
        )
        sealed_digests = {path.name: sha256_file(path) for path in captured_paths}
    else:
        sealed_digests = verify_batch(args.results)
    by_seed, raw_pairs = discover_profiles(args.results, args.mode, sealed_digests)

    timings, calls, unattributed, round_evidence = [], [], [], []
    configured_frames_by_seed = {}
    soften_ms_by_seed = {}
    retained_rounds_by_seed = {}
    for seed, path in sorted(by_seed.items()):
        expected_frames, offset_min, offset_max, soften_ms = configured_frames(
            path, args.mode, seed)
        conn = sqlite3.connect(path)
        try:
            frames = parse_custom_nvtx(conn, seed)
            timing, retained = validate_and_join_timing(
                frames, path, args.mode, expected_frames, source_tick_count(conn),
                seed, offset_min, offset_max, soften_ms)
            del frames
            runtime = fetch_runtime(conn, timing)
            graphs = fetch_graphs(conn)
            attributed, missed = attribute_runtime(runtime, timing, graphs, path)
            del runtime, graphs
        finally:
            conn.close()
        timings.append(timing)
        calls.append(attributed)
        unattributed.append(missed)
        configured_frames_by_seed[str(seed)] = expected_frames
        soften_ms_by_seed[str(seed)] = soften_ms
        retained_rounds_by_seed[str(seed)] = len(retained)
        round_evidence.extend(
            complete_round_evidence(seed, retained, attributed, expected_frames))

    timing = pd.concat(timings, ignore_index=True)
    raw_calls = pd.concat(calls, ignore_index=True)
    missed = pd.concat(unattributed, ignore_index=True)
    if timing.duplicated(["seed", "round", "op_name"]).any():
        raise AnalysisError("duplicate final seed/round/operator cells")

    per_op, per_api = summaries(timing, raw_calls)
    depth, pairs, round_overlap = overlap_outputs(raw_calls)
    extremes = timing.loc[timing.groupby("op_name").compute_duration_ms.idxmax()].copy()
    extremes = extremes.merge(round_overlap, on=["seed", "round"], how="left")
    call_links = raw_calls.groupby(["seed", "round", "op_name"]).agg(
        extreme_attributed_calls=("api_name", "size"),
        extreme_max_api_us=("duration_us", "max"),
    ).reset_index()
    extremes = extremes.merge(call_links, on=["seed", "round", "op_name"], how="left")

    calibration = raw_calls.groupby(
        ["seed", "op_name", "api_name"], observed=True,
    ).agg(
        min_compute_to_api_us=("compute_to_api_us", "min"),
        p01_compute_to_api_us=("compute_to_api_us", lambda x: np.percentile(x, 1)),
        median_compute_to_api_us=("compute_to_api_us", "median"),
        p99_compute_to_api_us=("compute_to_api_us", lambda x: np.percentile(x, 99)),
        max_compute_to_api_us=("compute_to_api_us", "max"),
        calls=("compute_to_api_us", "size"),
    ).reset_index()
    coverage = timing.groupby(["seed", "op_name"]).agg(
        min_requested_offset_us=("requested_offset_us", "min"),
        max_requested_offset_us=("requested_offset_us", "max"),
        unique_requested_offsets=("requested_offset_us", "nunique"),
        min_observed_offset_wait_us=("observed_offset_wait_us", "min"),
        max_observed_offset_wait_us=("observed_offset_wait_us", "max"),
        min_offset_jitter_us=("offset_jitter_us", "min"),
        max_offset_jitter_us=("offset_jitter_us", "max"),
        observed_cpu_ids=("compute_range_cpu_id", lambda x: "|".join(map(str, sorted(set(x))))),
        samples=("round", "size"),
    ).reset_index()

    image_dir = args.img if args.img is not None else output_dir / "img"
    image_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "random_offset_timing_raw.csv": timing,
        "cuda_runtime_calls_attributed.csv": raw_calls,
        "cuda_runtime_calls_unattributed.csv": missed,
        "random_offset_per_op.csv": per_op,
        "random_offset_per_api.csv": per_api,
        "offset_coverage_and_jitter.csv": coverage,
        "compute_to_cuda_calibration.csv": calibration,
        "cuda_api_overlap_depth.csv": depth,
        "cuda_api_overlap_pairs.csv": pairs,
        "cuda_api_overlap_round_summary.csv": round_overlap,
        "random_offset_extreme_observations.csv": extremes,
        "complete_rounds.csv": pd.DataFrame(round_evidence),
    }
    for name, frame in outputs.items():
        atomic_csv(output_dir / name, frame)
    plot_path = image_dir / "cpu_contention_offsets.png"
    plot_cpu_contention(per_op, plot_path)

    expected_seeds = [0]
    expected_frames = MODE_FRAMES[args.mode]
    expected_retained = (
        expected_frames - APP_WARMUP_TICKS
        - POST_ACTIVATION_WARMUP_ROUNDS - TERMINATION_TICKS)
    expected_retained_map = {str(seed): expected_retained for seed in expected_seeds}
    if configured_frames_by_seed != {
        str(seed): expected_frames for seed in expected_seeds
    }:
        raise AnalysisError("configured frame counts changed after profile validation")
    if retained_rounds_by_seed != expected_retained_map:
        raise AnalysisError(
            f"retained-round counts differ from strict expectation: "
            f"{retained_rounds_by_seed} != {expected_retained_map}")

    fresh_outputs = {
        name: output_evidence(output_dir / name, output_dir)
        for name in outputs
    }
    fresh_outputs["cpu_contention_offsets.png"] = output_evidence(
        plot_path, output_dir)
    validation = {
        "schema": 1,
        "experiment": "random_offset_cpu",
        "run_id": args.results.resolve().name,
        "mode": args.mode,
        "input_status": "fresh-capture" if args.captured else "sealed-artifact",
        "valid": True,
        "profile_count": len(by_seed),
        "raw_pair_count": len(raw_pairs),
        "expected": {
            "profile_count": len(expected_seeds),
            "seeds": expected_seeds,
            "frames_per_seed": expected_frames,
            "retained_rounds_per_seed": expected_retained,
            "operator_round_cells_per_seed": expected_retained * len(OPS),
        },
        "observed": {
            "seeds": sorted(by_seed),
            "configured_frames_by_seed": configured_frames_by_seed,
            "soften_ms_by_seed": soften_ms_by_seed,
            "retained_rounds_by_seed": retained_rounds_by_seed,
            "operator_round_cells": len(timing),
            "attributed_cuda_calls": len(raw_calls),
            "unattributed_cuda_calls": len(missed),
        },
        "raw_pairs": raw_pairs,
        "outputs": fresh_outputs,
    }
    atomic_json(validation_path, validation)
    print(
        f"analyzed {len(by_seed)} seed(s), {len(timing)} operator-round cells, "
        f"{len(raw_calls)} attributed calls, and {len(missed)} unattributed calls; "
        f"validated {validation_path}")


if __name__ == "__main__":
    main()
