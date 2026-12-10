#!/usr/bin/env python3
"""Validate and extract the complementary-GC memory-contention sweep."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import matrix as run_matrix

WARMUP = 50
TAIL = 1
MIN_OVERLAP = 0.95
MIN_DUTY = 0.90
CALIBRATION_SATURATION = 0.95
CALIBRATION_MAX_CV = 0.05
HAMMER_PROTOCOL = "persistent_triad_v1"
PERSISTENT_KERNEL_NAMES = (
    "memory_hammer_persistent_triad",
    "memory_hammer_triad_persistent",
)
INFERENCE_OPS = ["plax_inference", "aortic_inference", "bmode_inference"]
KERNEL_OPS = [
    "plax_cham_pre", "aortic_ste_pre", "b_mode_pers_pre",
    "multiai_postprocessor", "visualizer_icardio", "holoviz",
]
ALL_OPS = INFERENCE_OPS + KERNEL_OPS
TARGET_SYNC_OPS = [op for op in ALL_OPS
                   if op not in ("visualizer_icardio", "holoviz")]
MEMORY_PROFILE_KEYS = {(sm_count, 1) for sm_count in range(2, 140, 2)}
ISOLATED_PROFILE_KEYS = (
    {(sm_count, 1) for sm_count in range(2, 143, 2)}
    | {
        (sm_count, seed)
        for sm_count in (12, 14, 60, 80, 100, 120, 140)
        for seed in (2, 3, 4)
    }
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def connect_read_only(path):
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def write_csv_atomic(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def validate_profile_manifests(results, rows, *, require_nsys=True):
    """Re-hash every declared raw artifact and validate the manifest population."""
    errors = []
    complete = [row for row in rows if row.get("status") == "complete"]
    expected_labels = [row["label"] for row in complete]
    expected_manifest_names = {f"{label}.sha256" for label in expected_labels}
    checks_dir = results / "profile_checks"
    if not checks_dir.is_dir():
        return ["missing profile_checks directory"], {}

    actual_entries = {path.name for path in checks_dir.iterdir()}
    for name in sorted(expected_manifest_names - actual_entries):
        errors.append(f"missing profile manifest: profile_checks/{name}")
    for name in sorted(actual_entries - expected_manifest_names):
        errors.append(f"extra profile manifest: profile_checks/{name}")
    if len(expected_manifest_names) != len(complete):
        errors.append("profile manifest population does not match complete matrix rows")

    evidence = {}
    manifest_pattern = re.compile(r"^([0-9a-f]{64})  ([^\r\n]+)$")
    for row in complete:
        label = row["label"]
        manifest_rel = f"profile_checks/{label}.sha256"
        manifest = results / manifest_rel
        expected_paths = [row.get(field, "") for field in ("nsys_rep", "sqlite", "hammer_stats")]
        if any(not value for value in expected_paths):
            errors.append(f"{label}: cannot validate manifest with missing matrix output paths")
            continue
        if not manifest.is_file():
            continue
        try:
            lines = manifest.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            errors.append(f"{label}: unreadable profile manifest: {exc}")
            continue
        entries = {}
        malformed = False
        for line_number, line in enumerate(lines, 1):
            match = manifest_pattern.fullmatch(line)
            if not match:
                errors.append(f"{label}: malformed manifest line {line_number}")
                malformed = True
                continue
            digest, relative = match.groups()
            if relative in entries:
                errors.append(f"{label}: duplicate manifest path {relative}")
                malformed = True
            entries[relative] = digest
        if len(lines) != 3:
            errors.append(f"{label}: manifest has {len(lines)} lines, expected 3")
            malformed = True
        if set(entries) != set(expected_paths):
            errors.append(
                f"{label}: manifest paths {sorted(entries)} do not match "
                f"matrix artifacts {sorted(expected_paths)}")
            malformed = True
        local_paths = expected_paths if require_nsys else [row["sqlite"], row["hammer_stats"]]
        artifact_hashes = {}
        for relative in local_paths:
            path = results / relative
            try:
                resolved = path.resolve(strict=True)
                resolved.relative_to(results.resolve())
            except (OSError, ValueError) as exc:
                errors.append(f"{label}: invalid manifest artifact path {relative}: {exc}")
                continue
            if not resolved.is_file() or resolved.stat().st_size == 0:
                errors.append(f"{label}: missing or empty manifest artifact {relative}")
                continue
            actual_hash = sha256_file(resolved)
            artifact_hashes[relative] = actual_hash
            expected_hash = entries.get(relative)
            if expected_hash is not None and actual_hash != expected_hash:
                errors.append(
                    f"{label}: SHA-256 mismatch for {relative}: "
                    f"manifest={expected_hash}, actual={actual_hash}")
        remote_artifacts = {}
        if not require_nsys and row["nsys_rep"] in entries:
            remote_artifacts[row["nsys_rep"]] = entries[row["nsys_rep"]]
        if not malformed and len(artifact_hashes) == len(local_paths):
            evidence[label] = {
                "manifest_path": manifest_rel,
                "manifest_sha256": sha256_file(manifest),
                "artifacts": artifact_hashes,
                "declared_remote_artifacts": remote_artifacts,
            }
    if set(evidence) != set(expected_labels):
        errors.append(
            "validated profile-manifest population does not match complete matrix population")
    return errors, evidence


def validate_run_structure(results, mode, *, require_nsys=True):
    errors = run_matrix.validate(
        results / "run_matrix.csv", mode, require_nsys=require_nsys)
    rows = read_csv(results / "run_matrix.csv")
    declared = set()
    for row in rows:
        if row["status"] == "complete":
            required_fields = ("sqlite", "nsys_rep", "hammer_stats") \
                if require_nsys else ("sqlite", "hammer_stats")
            for field in required_fields:
                path = results / row[field]
                declared.add(path.resolve())
                if not path.is_file() or path.stat().st_size == 0:
                    errors.append(f"{row['label']}: missing or empty {field}: {path}")
        elif row["status"] == "unavailable":
            for suffix in (".sqlite", ".nsys-rep"):
                path = results / f"profile_{row['label']}{suffix}"
                if path.exists():
                    errors.append(f"{row['label']}: unavailable point has profile {path.name}")
    population_specs = [
        (results.glob("profile_*.sqlite"), ".sqlite", "SQLite"),
        ((results / "hammer_stats").glob("*.json")
         if (results / "hammer_stats").is_dir() else (), ".json", "hammer JSON"),
    ]
    if require_nsys:
        population_specs.append(
            (results.glob("profile_*.nsys-rep"), ".nsys-rep", "nsys-rep"))
    for paths, suffix, description in population_specs:
        actual_profiles = {path.resolve() for path in paths}
        declared_profiles = {path for path in declared if path.suffix == suffix}
        for path in sorted(actual_profiles - declared_profiles):
            errors.append(f"undeclared {description} profile: {path.name}")
    try:
        run = json.loads((results / "run.json").read_text(encoding="utf-8"))
        if run.get("mode") != mode or run.get("status") != "complete":
            errors.append(f"run.json is not complete for mode {mode}")
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"invalid run.json: {exc}")
    manifest_errors, profile_hashes = validate_profile_manifests(
        results, rows, require_nsys=require_nsys)
    errors.extend(manifest_errors)
    return rows, errors, profile_hashes


def table_exists(cur, name):
    cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,))
    return cur.fetchone() is not None


def trim_ticks(rows, expected_frames, op, errors):
    if len(rows) != expected_frames:
        errors.append(f"{op}: raw ticks={len(rows)}, configured frames={expected_frames}")
    if len(rows) <= WARMUP + TAIL:
        errors.append(f"{op}: insufficient ticks for warmup/tail removal")
        return np.empty((0, 3), dtype=np.int64)
    return np.asarray(rows[WARMUP:-TAIL], dtype=np.int64)


def load_ticks(cur, expected_frames, errors):
    cur.execute(
        "SELECT text,start,end,globalTid FROM NVTX_EVENTS "
        "WHERE text LIKE 'tick codelet:%' ORDER BY start"
    )
    grouped = defaultdict(list)
    for text, start, end, gtid in cur.fetchall():
        op = text.replace("tick codelet: ", "", 1)
        if op in ALL_OPS:
            grouped[op].append((start, end, gtid))
    return {op: trim_ticks(grouped[op], expected_frames, op, errors) for op in ALL_OPS}


def assign_starts_to_ticks(starts, gtids, ticks, require_gtid):
    """Return tick index per start, or -1. Uses vectorized search per thread."""
    assigned = np.full(len(starts), -1, dtype=np.int64)
    groups = np.unique(ticks[:, 2]) if require_gtid else np.asarray([-1])
    for group in groups:
        tick_mask = ticks[:, 2] == group if require_gtid else np.ones(len(ticks), dtype=bool)
        row_mask = gtids == group if require_gtid else np.ones(len(starts), dtype=bool)
        if not row_mask.any():
            continue
        indices = np.flatnonzero(tick_mask)
        subset = ticks[tick_mask]
        order = np.argsort(subset[:, 0])
        subset = subset[order]
        positions = np.searchsorted(subset[:, 0], starts[row_mask], side="right") - 1
        safe = np.maximum(positions, 0)
        valid = (positions >= 0) & (starts[row_mask] <= subset[safe, 1])
        rows = np.flatnonzero(row_mask)
        assigned[rows[valid]] = indices[order[positions[valid]]]
    return assigned


def overlap_mask(starts, ends, hammer_starts, hammer_ends):
    if len(starts) == 0 or len(hammer_starts) == 0:
        return np.zeros(len(starts), dtype=bool)
    order = np.argsort(hammer_starts)
    hs, he = hammer_starts[order], hammer_ends[order]
    max_end = np.maximum.accumulate(he)
    pos = np.searchsorted(hs, ends, side="left") - 1
    return (pos >= 0) & (max_end[np.maximum(pos, 0)] > starts)


def interval_union_ns(starts, ends):
    if len(starts) == 0:
        return 0
    order = np.argsort(starts)
    starts, ends = starts[order], ends[order]
    boundaries = np.r_[True, starts[1:] > np.maximum.accumulate(ends[:-1])]
    offsets = np.flatnonzero(boundaries)
    return int(np.sum(np.maximum.reduceat(ends, offsets) - np.minimum.reduceat(starts, offsets)))


def load_hammer(cur, active_start, active_end, hammer_sms, errors):
    """Load the one persistent hammer kernel overlapping the active NVTX range.

    Finite warmup kernels are intentionally excluded by name. Interval overlap
    is essential here: the persistent kernel spans the retained target window
    and therefore must not be queried using full containment.
    """
    name_predicate = " OR ".join("s.value LIKE ?" for _ in PERSISTENT_KERNEL_NAMES)
    parameters = [f"%{name}%" for name in PERSISTENT_KERNEL_NAMES]
    parameters.extend((active_start, active_end))
    cur.execute(
        "SELECT k.start,k.end,k.greenContextId,k.gridX,k.blockX,s.value "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds s ON s.id=k.shortName "
        f"WHERE ({name_predicate}) AND k.end>? AND k.start<? ORDER BY k.start",
        parameters,
    )
    rows = cur.fetchall()
    if len(rows) != 1:
        errors.append(
            f"expected exactly one active persistent hammer kernel, found {len(rows)}")
        return np.empty((0, 3), dtype=np.int64), -1, {}

    start, end, context, grid_x, block_x, name = rows[0]
    start, end, context = int(start), int(end), int(context)
    grid_x, block_x = int(grid_x), int(block_x)
    if end <= start:
        errors.append(f"persistent hammer kernel has invalid interval [{start}, {end}]")
    if context == 0:
        errors.append("persistent hammer kernel has zero greenContextId")
    if grid_x < hammer_sms:
        errors.append(
            f"persistent hammer gridX={grid_x} is smaller than hammer_sms={hammer_sms}")
    if block_x <= 0:
        errors.append(f"persistent hammer blockX={block_x} is not positive")
    values = np.asarray([(start, end, context)], dtype=np.int64)
    return values, context if context != 0 else -1, {
        "kernel_name": name,
        "start": start,
        "end": end,
        "green_context_id": context,
        "grid_x": grid_x,
        "block_x": block_x,
    }


def validate_hammer_window(hammer, window_start, window_end, label, errors):
    if len(hammer) != 1:
        errors.append(f"{label}: persistent hammer kernel unavailable for coverage check")
        return
    if not (int(hammer[0, 0]) <= window_start and int(hammer[0, 1]) >= window_end):
        errors.append(f"{label}: persistent hammer kernel does not cover retained window")


def validate_hammer_stats(stats, matrix_row, kernel, errors):
    protocol = stats.get("hammer_protocol")
    if protocol != HAMMER_PROTOCOL:
        errors.append(f"hammer_protocol={protocol!r}, expected={HAMMER_PROTOCOL!r}")
    try:
        launches = int(stats.get("active_kernel_launches", -1))
    except (TypeError, ValueError):
        launches = -1
    if launches != 1:
        errors.append(f"active_kernel_launches={stats.get('active_kernel_launches')}, expected=1")

    try:
        active_seconds = float(stats.get("active_seconds", float("nan")))
        logical_bytes = int(stats.get("bytes_processed", 0))
        logical_bytes_moved = int(stats.get("logical_bytes_moved", 0))
        bandwidth = float(stats.get("bandwidth_gbps", float("nan")))
    except (TypeError, ValueError, OverflowError):
        active_seconds, logical_bytes, logical_bytes_moved, bandwidth = (
            float("nan"), 0, 0, float("nan"))
    if not math.isfinite(active_seconds) or active_seconds <= 0:
        errors.append(f"invalid hammer active_seconds={active_seconds}")
    if logical_bytes <= 0:
        errors.append(f"invalid hammer bytes_processed={logical_bytes}")
    if logical_bytes_moved <= 0:
        errors.append(f"invalid hammer logical_bytes_moved={logical_bytes_moved}")
    elif logical_bytes_moved != logical_bytes:
        errors.append(
            f"logical_bytes_moved={logical_bytes_moved} differs from "
            f"bytes_processed={logical_bytes}")
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        errors.append(f"invalid hammer bandwidth_gbps={bandwidth}")
    if active_seconds > 0 and logical_bytes > 0 and math.isfinite(bandwidth):
        recomputed = logical_bytes / active_seconds / 1.0e9
        if not math.isclose(bandwidth, recomputed, rel_tol=1e-6, abs_tol=1e-9):
            errors.append(
                f"hammer bandwidth_gbps={bandwidth} does not match recomputed={recomputed}")

    expected_array_bytes = int(matrix_row["array_mib"]) * 1024 * 1024
    try:
        array_bytes = int(stats.get("array_bytes", -1))
    except (TypeError, ValueError):
        array_bytes = -1
    if array_bytes != expected_array_bytes:
        errors.append(
            f"stats array_bytes={array_bytes}, matrix requires={expected_array_bytes}")

    geometry_fields = {"grid_x": "grid_x", "block_x": "block_x"}
    for stats_field, kernel_field in geometry_fields.items():
        try:
            recorded = int(stats.get(stats_field, -1))
        except (TypeError, ValueError):
            recorded = -1
        measured = int(kernel.get(kernel_field, -1))
        if recorded <= 0 or recorded != measured:
            errors.append(
                f"stats {stats_field}={stats.get(stats_field)}, CUPTI {kernel_field}={measured}")
    try:
        resident = int(stats.get("resident_blocks_per_sm", -1))
        hammer_sms = int(matrix_row["hammer_sms_requested"])
        grid = int(stats.get("grid_x", -1))
    except (TypeError, ValueError):
        resident, hammer_sms, grid = -1, -1, -1
    if resident <= 0 or grid != hammer_sms * resident:
        errors.append(
            f"invalid persistent geometry: grid={grid}, hammer_sms={hammer_sms}, "
            f"resident_blocks_per_sm={resident}")

    return {
        "protocol": protocol,
        "active_kernel_launches": launches,
        "active_seconds": active_seconds,
        "bytes_processed": logical_bytes,
        "logical_bytes_moved": logical_bytes_moved,
        "bandwidth_gbps_recomputed": (
            logical_bytes / active_seconds / 1.0e9
            if active_seconds > 0 and logical_bytes > 0 else None),
        "array_bytes_expected": expected_array_bytes,
        "kernel": kernel,
    }


def kernel_operator_commands(cur, op, ticks, errors):
    gtids = np.unique(ticks[:, 2]).tolist()
    placeholders = ",".join("?" for _ in gtids)
    cur.execute(
        f"SELECT start,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
        f"WHERE globalTid IN ({placeholders}) AND start>=? AND end<=?",
        [*gtids, int(ticks[:, 0].min()), int(ticks[:, 1].max())],
    )
    runtime = np.asarray(cur.fetchall(), dtype=np.int64)
    if runtime.size == 0:
        errors.append(f"{op}: no CUDA runtime calls")
        return []
    runtime = runtime.reshape((-1, 3))
    tick_index = assign_starts_to_ticks(runtime[:, 0], runtime[:, 1], ticks, True)
    runtime = runtime[tick_index >= 0]
    tick_index = tick_index[tick_index >= 0]
    corr_to_tick = {int(corr): int(tick) for corr, tick in zip(runtime[:, 2], tick_index)}
    commands = []
    correlations = list(corr_to_tick)
    for begin in range(0, len(correlations), 900):
        chunk = correlations[begin:begin + 900]
        ph = ",".join("?" for _ in chunk)
        cur.execute(
            f"SELECT correlationId,start,end,greenContextId,shortName "
            f"FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE correlationId IN ({ph})",
            chunk,
        )
        commands.extend((corr_to_tick[int(corr)], int(start), int(end), int(gcid), int(name), int(corr))
                        for corr, start, end, gcid, name in cur.fetchall())
    if not commands:
        errors.append(f"{op}: no correlated kernels")
    return commands


def inference_commands(cur, ticks_by_op, errors):
    cur.execute(
        "SELECT r.start,r.globalTid,r.correlationId,s.value "
        "FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId "
        "WHERE s.value LIKE 'cudaGraphLaunch%' ORDER BY r.start"
    )
    launches = np.asarray([(a, b, c) for a, b, c, _ in cur.fetchall()], dtype=np.int64)
    if launches.size == 0:
        errors.append("no cudaGraphLaunch runtime calls")
        return {op: [] for op in INFERENCE_OPS}
    launches = launches.reshape((-1, 3))

    assignment = {}
    for op in INFERENCE_OPS:
        ticks = ticks_by_op[op]
        indices = assign_starts_to_ticks(
            launches[:, 0], launches[:, 1], ticks, require_gtid=False)
        for row_index in np.flatnonzero(indices >= 0):
            if row_index in assignment:
                errors.append(f"cudaGraphLaunch correlation {launches[row_index,2]} maps to multiple ops")
            assignment[row_index] = (op, int(indices[row_index]))

    corr_assignment = {
        int(launches[index, 2]): value for index, value in assignment.items()
    }
    commands = {op: [] for op in INFERENCE_OPS}
    correlations = list(corr_assignment)
    for begin in range(0, len(correlations), 900):
        chunk = correlations[begin:begin + 900]
        ph = ",".join("?" for _ in chunk)
        cur.execute(
            f"SELECT correlationId,start,end,greenContextId,graphId "
            f"FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE correlationId IN ({ph})",
            chunk,
        )
        for corr, start, end, gcid, graph_id in cur.fetchall():
            op, tick = corr_assignment[int(corr)]
            commands[op].append((tick, int(start), int(end), int(gcid), int(graph_id), int(corr)))

    graph_owners = defaultdict(set)
    for op, values in commands.items():
        graph_ids = {value[4] for value in values}
        if len(graph_ids) != 1:
            errors.append(f"{op}: expected one stable graphId, found {sorted(graph_ids)}")
        for graph_id in graph_ids:
            graph_owners[graph_id].add(op)
    for graph_id, owners in graph_owners.items():
        if len(owners) != 1:
            errors.append(f"graphId {graph_id} is shared by operators {sorted(owners)}")
    return commands


def summarize_operator(op, commands, ticks, hammer, expected_context, errors):
    retained = len(ticks)
    per_tick = np.zeros(retained, dtype=np.int64)
    command_count = np.zeros(retained, dtype=np.int64)
    contexts = set()
    starts, ends = [], []
    for tick, start, end, context, *_ in commands:
        if 0 <= tick < retained:
            per_tick[tick] += end - start
            command_count[tick] += 1
            contexts.add(context)
            starts.append(start)
            ends.append(end)
    if contexts != {expected_context}:
        errors.append(f"{op}: measured work contexts={sorted(contexts)}, expected={[expected_context]}")
    missing = int(np.sum(command_count == 0))
    if missing:
        errors.append(f"{op}: {missing}/{retained} retained ticks have no attributed GPU work")
    values = per_tick[command_count > 0].astype(np.float64) / 1e6
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    hs, he = hammer[:, 0], hammer[:, 1]
    overlap = float(np.mean(overlap_mask(starts, ends, hs, he))) if len(starts) else 0.0
    window_start, window_end = int(ticks[:, 0].min()), int(ticks[:, 1].max())
    active = (he > window_start) & (hs < window_end)
    duty = interval_union_ns(np.maximum(hs[active], window_start),
                             np.minimum(he[active], window_end)) / (window_end - window_start)
    if overlap < MIN_OVERLAP:
        errors.append(f"{op}: hammer overlap={overlap:.6f} below {MIN_OVERLAP}")
    if duty < MIN_DUTY:
        errors.append(f"{op}: hammer duty={duty:.6f} below {MIN_DUTY}")
    return values, int(command_count.sum()), overlap, duty, window_start, window_end


def validate_context_syncs(cur, ticks_by_op, active_start, active_end, errors):
    cur.execute(
        "SELECT text,start,end,globalTid FROM NVTX_EVENTS "
        "WHERE text IN ('app_context_sync:target','app_stream_sync:holoviz') "
        "ORDER BY start"
    )
    raw = cur.fetchall()
    metrics = {}
    # The fan-out/fan-in operators are explicitly context-synchronized for
    # isolation. visualizer_icardio is instead ordered into holoviz by the
    # Holoscan stream-event dependency, which is covered by the cross-operator
    # GPU-overlap check below.
    for op in TARGET_SYNC_OPS + ["holoviz"]:
        expected_text = ("app_stream_sync:holoviz" if op == "holoviz"
                         else "app_context_sync:target")
        ticks = ticks_by_op[op]
        candidates = [row for row in raw if row[0] == expected_text
                      and row[1] >= int(ticks[:, 0].min())
                      and row[1] <= int(ticks[:, 1].max())]
        if candidates:
            starts = np.asarray([row[1] for row in candidates], dtype=np.int64)
            ends = np.asarray([row[2] if row[2] is not None else -1 for row in candidates],
                              dtype=np.int64)
            gtids = np.asarray([row[3] for row in candidates], dtype=np.int64)
            assigned = assign_starts_to_ticks(starts, gtids, ticks, True)
        else:
            starts = ends = np.empty(0, dtype=np.int64)
            assigned = np.empty(0, dtype=np.int64)
        counts = np.zeros(len(ticks), dtype=np.int64)
        for index, tick_index in enumerate(assigned):
            if tick_index < 0:
                continue
            if ends[index] <= starts[index] or ends[index] > ticks[tick_index, 1]:
                errors.append(f"{op}: incomplete or out-of-tick application-context sync")
                continue
            counts[tick_index] += 1
        bad = int(np.sum(counts != 1))
        if bad:
            errors.append(f"{op}: {bad}/{len(ticks)} retained ticks lack exactly one "
                          f"{expected_text} range")
        metrics[op] = {"expected": len(ticks), "attributed": int(np.sum(counts)),
                       "bad_ticks": bad, "range": expected_text}

    cur.execute(
        "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
        "JOIN StringIds s ON s.id=r.nameId "
        "WHERE s.value LIKE 'cudaDeviceSynchronize%' AND r.start>=? AND r.end<=?",
        (active_start, active_end),
    )
    device_sync_calls = int(cur.fetchone()[0])
    if device_sync_calls:
        errors.append(f"found {device_sync_calls} cudaDeviceSynchronize calls while hammer active")
    return {"per_operator": metrics, "cuda_device_synchronize_calls": device_sync_calls}


def validate_no_cross_operator_overlap(commands_by_op, errors):
    intervals = {
        op: sorted((int(command[1]), int(command[2])) for command in op_commands)
        for op, op_commands in commands_by_op.items()
    }
    overlapping_pairs = []
    ops = list(ALL_OPS)
    for left_index, left_op in enumerate(ops):
        for right_op in ops[left_index + 1:]:
            left, right = intervals[left_op], intervals[right_op]
            i = j = 0
            found = False
            while i < len(left) and j < len(right):
                if max(left[i][0], right[j][0]) < min(left[i][1], right[j][1]):
                    found = True
                    break
                if left[i][1] <= right[j][1]:
                    i += 1
                else:
                    j += 1
            if found:
                overlapping_pairs.append([left_op, right_op])
    if overlapping_pairs:
        errors.append(f"measured application operators overlap: {overlapping_pairs}")
    return overlapping_pairs


def validate_lifecycle_and_replayer(cur, expected_frames, active_start, errors):
    cur.execute(
        "SELECT start,end FROM NVTX_EVENTS WHERE text='tick codelet: holoviz' ORDER BY start LIMIT 1"
    )
    first_holoviz = cur.fetchone()
    cur.execute(
        "SELECT start,end FROM NVTX_EVENTS "
        "WHERE text='memory_hammer:activate_after_initialization_frame'"
    )
    activation = cur.fetchall()
    if (not first_holoviz or len(activation) != 1 or activation[0][1] is None
            or activation[0][0] <= first_holoviz[1]
            or active_start < activation[0][0]):
        errors.append(
            f"invalid initialization/hammer activation ordering: "
            f"first_holoviz={first_holoviz}, activation={activation}, active_start={active_start}"
        )

    cur.execute(
        "SELECT start,end,globalTid FROM NVTX_EVENTS "
        "WHERE text='tick codelet: replayer' ORDER BY start"
    )
    replayer_ticks = cur.fetchall()
    if len(replayer_ticks) != expected_frames + 1:
        errors.append(
            f"replayer raw ticks={len(replayer_ticks)}, expected={expected_frames + 1}"
        )
    correlations = []
    api_names = defaultdict(int)
    if replayer_ticks and all(
            end is not None and int(end) > int(start)
            for start, end, _ in replayer_ticks):
        ticks = np.asarray(replayer_ticks, dtype=np.int64)
        gtids = np.unique(ticks[:, 2]).tolist()
        placeholders = ",".join("?" for _ in gtids)
        cur.execute(
            f"SELECT r.start,r.end,r.globalTid,r.correlationId,s.value "
            f"FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
            f"JOIN StringIds s ON s.id=r.nameId "
            f"WHERE r.globalTid IN ({placeholders}) "
            f"AND r.start>=? AND r.end<=? "
            f"AND s.value LIKE 'cudaMemcpy%' ORDER BY r.start",
            [*gtids, int(ticks[:, 0].min()), int(ticks[:, 1].max())],
        )
        runtime_rows = cur.fetchall()
        if runtime_rows:
            starts = np.asarray([row[0] for row in runtime_rows], dtype=np.int64)
            threads = np.asarray([row[2] for row in runtime_rows], dtype=np.int64)
            assigned = assign_starts_to_ticks(starts, threads, ticks, True)
            attributed = [
                row for row, tick_index in zip(runtime_rows, assigned)
                if tick_index >= 0 and int(row[1]) <= int(ticks[tick_index, 1])
            ]
        else:
            attributed = []
        for _, _, _, correlation, name in attributed:
            correlations.append(int(correlation))
            api_names[name] += 1
    elif replayer_ticks:
        errors.append("replayer contains incomplete or non-positive tick ranges")
    async_count = sum(count for name, count in api_names.items()
                      if name.startswith("cudaMemcpyAsync"))
    other_count = sum(count for name, count in api_names.items()
                      if not name.startswith("cudaMemcpyAsync"))
    if async_count != expected_frames or other_count:
        errors.append(
            f"replayer memcpy APIs={dict(api_names)}, expected exactly "
            f"{expected_frames} cudaMemcpyAsync calls"
        )
    memcpy_rows = []
    for begin in range(0, len(correlations), 900):
        chunk = correlations[begin:begin + 900]
        if not chunk:
            continue
        placeholders = ",".join("?" for _ in chunk)
        cur.execute(
            f"SELECT streamId,greenContextId,copyKind,bytes "
            f"FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE correlationId IN ({placeholders})",
            chunk,
        )
        memcpy_rows.extend(cur.fetchall())
    streams = sorted({int(row[0]) for row in memcpy_rows})
    contexts = sorted({int(row[1]) for row in memcpy_rows})
    kinds = sorted({int(row[2]) for row in memcpy_rows})
    if (len(memcpy_rows) != expected_frames or len(streams) != 1 or streams == [0]
            or contexts != [0] or kinds != [1]):
        errors.append(
            f"replayer copies={len(memcpy_rows)}, streams={streams}, contexts={contexts}, "
            f"copyKinds={kinds}; expected one nondefault primary-context H2D stream"
        )
    return {
        "raw_ticks": len(replayer_ticks),
        "memcpy_api_names": dict(api_names),
        "memcpy_records": len(memcpy_rows),
        "stream_ids": streams,
        "green_context_ids": contexts,
        "copy_kinds": kinds,
        "bytes": int(sum(int(row[3]) for row in memcpy_rows)),
        "first_holoviz_end": int(first_holoviz[1]) if first_holoviz else None,
        "hammer_activation_start": int(activation[0][0]) if len(activation) == 1 else None,
        "hammer_active_start": int(active_start),
    }


def classify_unattributed_work(cur, attributed, hammer_id, target_id, window_start, window_end, errors):
    attributed_pairs = {(kind, int(corr)) for kind, corr in attributed}
    cur.execute("SELECT correlationId,greenContextId,shortName FROM CUPTI_ACTIVITY_KIND_KERNEL "
                "WHERE end>? AND start<?", (window_start, window_end))
    kernels = cur.fetchall()
    cur.execute("SELECT correlationId,greenContextId,graphId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE "
                "WHERE end>? AND start<?", (window_start, window_end))
    graphs = cur.fetchall()
    classes = defaultdict(lambda: {"count": 0, "contexts": set()})
    for kind, rows in (("kernel", kernels), ("graph", graphs)):
        for corr, context, _ in rows:
            if (kind, int(corr)) in attributed_pairs:
                continue
            if context == hammer_id:
                name = "hammer"
            elif context == target_id:
                name = "unattributed_target"
            elif context == 0:
                name = "primary_context_default_work"
            else:
                name = "explicit_default_context_work"
            classes[name]["count"] += 1
            classes[name]["contexts"].add(int(context))
    unattributed_target = classes["unattributed_target"]["count"]
    if unattributed_target:
        errors.append(
            f"found {unattributed_target} unattributed GPU commands on target context")
    explicit_ids = classes["explicit_default_context_work"]["contexts"]
    if len(explicit_ids) > 1:
        errors.append(f"multiple unexpected explicit context IDs: {sorted(explicit_ids)}")
    return {name: {"count": value["count"], "contexts": sorted(value["contexts"])}
            for name, value in classes.items()}


def analyze_profile(job):
    results_str, matrix_row = job
    results = Path(results_str)
    matrix_row = dict(matrix_row)
    if not matrix_row.get("array_mib"):
        selection_path = results / "calibration_selection.json"
        try:
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            selected = int(selection["selected_array_mib"])
            if not selection.get("accepted") or selected <= 0:
                raise ValueError("calibration selection is not accepted")
            matrix_row["array_mib"] = str(selected)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            matrix_row["array_mib"] = "0"
            resolution_error = f"cannot resolve full-run array_mib from calibration: {exc}"
        else:
            resolution_error = None
    else:
        resolution_error = None
    path = results / matrix_row["sqlite"]
    stats_path = results / matrix_row["hammer_stats"]
    expected_frames = int(matrix_row["frames"])
    errors = []
    if resolution_error:
        errors.append(resolution_error)
    with stats_path.open(encoding="utf-8") as handle:
        stats = json.load(handle)
    requested = {
        "target_sms": int(matrix_row["target_sms_requested"]),
        "hammer_sms": int(matrix_row["hammer_sms_requested"]),
        "default_sms": int(matrix_row["default_sms_requested"]),
    }
    for key, value in requested.items():
        if int(stats.get(key, -1)) != value:
            errors.append(f"stats {key}={stats.get(key)}, requested={value}")
    expected_device_sms = sum(requested.values())
    if int(stats.get("device_sms", -1)) != expected_device_sms:
        errors.append(
            f"stats device_sms={stats.get('device_sms')}, "
            f"expected={expected_device_sms}"
        )
    if not stats.get("completed") or stats.get("failure"):
        errors.append(f"hammer worker incomplete: {stats.get('failure')}")
    if not (int(stats.get("active_end_unix_ns", 0)) > int(stats.get("active_start_unix_ns", 0)) > 0):
        errors.append("invalid hammer active timestamps")

    with connect_read_only(path) as conn:
        cur = conn.cursor()
        cur.execute("PRAGMA quick_check")
        quick_check = [row[0] for row in cur.fetchall()]
        if quick_check != ["ok"]:
            errors.append(f"SQLite quick_check failed: {quick_check[:8]}")
        required = ["NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_RUNTIME",
                    "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"]
        missing = [table for table in required if not table_exists(cur, table)]
        if missing:
            return {
                "label": matrix_row["label"],
                "errors": errors + [f"missing tables {missing}"],
                "rows": [],
                "hammer_stats": stats,
                "matrix_row": matrix_row,
            }
        cur.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='memory_hammer:active'")
        active_ranges = cur.fetchall()
        if len(active_ranges) != 1 or active_ranges[0][1] is None:
            errors.append(f"expected one complete memory_hammer:active NVTX range, found {active_ranges}")
            active_start, active_end = 0, 0
        else:
            active_start, active_end = map(int, active_ranges[0])
        ticks = load_ticks(cur, expected_frames, errors)
        hammer, hammer_id, hammer_kernel = load_hammer(
            cur, active_start, active_end, requested["hammer_sms"], errors)
        hammer_provenance = validate_hammer_stats(stats, matrix_row, hammer_kernel, errors)
        kernel_commands = {op: kernel_operator_commands(cur, op, ticks[op], errors)
                           for op in KERNEL_OPS}
        graph_commands = inference_commands(cur, ticks, errors)
        all_commands = {**kernel_commands, **graph_commands}
        sync_validation = validate_context_syncs(cur, ticks, active_start, active_end, errors)
        cross_operator_overlaps = validate_no_cross_operator_overlap(all_commands, errors)
        lifecycle_replayer_validation = validate_lifecycle_and_replayer(
            cur, expected_frames, active_start, errors)
        measured_contexts = {
            command[3] for commands in all_commands.values() for command in commands
        }
        if hammer_id in measured_contexts:
            errors.append("measured operator work appeared on hammer context")
        target_ids = sorted(context for context in measured_contexts if context not in (0, hammer_id))
        if len(target_ids) != 1:
            errors.append(f"expected one target context, found {target_ids}")
            target_id = -1
        else:
            target_id = target_ids[0]

        rows = []
        attributed = set()
        for op in ALL_OPS:
            commands = all_commands[op]
            kind = "graph" if op in INFERENCE_OPS else "kernel"
            attributed.update((kind, command[5]) for command in commands)
            expected_context = 0 if op == "holoviz" else target_id
            values, command_count, overlap, duty, window_start, window_end = summarize_operator(
                op, commands, ticks[op], hammer, expected_context, errors)
            if len(values) == 0:
                continue
            validate_hammer_window(hammer, window_start, window_end, op, errors)
            if not (active_start <= window_start and active_end >= window_end):
                errors.append(f"{op}: hammer active NVTX range does not cover retained window")
            rows.append({
                "op_name": op,
                "sm_count": int(stats.get("target_sms", -1)),
                "seed": int(matrix_row["seed"]),
                "kernel_time_median_ms": float(np.percentile(values, 50)),
                "kernel_time_p95_ms": float(np.percentile(values, 95)),
                "kernel_time_p99_ms": float(np.percentile(values, 99)),
                "kernel_time_p99_9_ms": float(np.percentile(values, 99.9)),
                "kernel_time_max_ms": float(np.max(values)),
                "n_samples": len(values),
                "n_gpu_commands": command_count,
                "configured_frames": expected_frames,
                "retained_ticks": expected_frames - WARMUP - TAIL,
                "hammer_sm_count": int(stats.get("hammer_sms", -1)),
                "default_sm_count": int(stats.get("default_sms", -1)),
                "device_sm_count": int(stats.get("device_sms", -1)),
                "target_green_context_id": target_id,
                "hammer_green_context_id": hammer_id,
                "measured_context_id": expected_context,
                "target_hammer_overlap_fraction": overlap,
                "hammer_duty_cycle": duty,
                "hammer_bandwidth_gbps": float(stats.get("bandwidth_gbps", 0.0)),
                "validation_status": "pending",
            })

        # Count all work outside measured-op correlations by context. Detailed
        # correlation IDs are retained in the profile validation report.
        retained_start = min(int(ticks[op][:, 0].min()) for op in ALL_OPS)
        retained_end = max(int(ticks[op][:, 1].max()) for op in ALL_OPS)
        classification = classify_unattributed_work(
            cur, attributed, hammer_id, target_id, retained_start, retained_end, errors)

    status = "valid" if not errors else "invalid"
    for row in rows:
        row["validation_status"] = status
    return {
        "label": matrix_row["label"], "path": str(path), "errors": errors,
        "rows": rows, "classification": classification,
        "sync_validation": sync_validation,
        "cross_operator_overlaps": cross_operator_overlaps,
        "lifecycle_replayer_validation": lifecycle_replayer_validation,
        "hammer_provenance": hammer_provenance,
        "hammer_stats": stats,
        "matrix_row": matrix_row,
    }


def validate_replayer_fast(cur, expected_frames, errors):
    """Bulk replayer H2D validation without the full analyzer's per-tick SQL."""
    cur.execute(
        "SELECT start,end,globalTid FROM NVTX_EVENTS "
        "WHERE text='tick codelet: replayer' ORDER BY start")
    raw_ticks = cur.fetchall()
    if len(raw_ticks) != expected_frames + 1:
        errors.append(
            f"replayer raw ticks={len(raw_ticks)}, expected={expected_frames + 1}")
    if not raw_ticks or any(end is None or int(end) <= int(start)
                            for start, end, _ in raw_ticks):
        errors.append("replayer contains incomplete or non-positive tick ranges")
        return {"raw_ticks": len(raw_ticks), "memcpy_api_names": {},
                "memcpy_records": 0}

    ticks = np.asarray(raw_ticks, dtype=np.int64)
    gtids = np.unique(ticks[:, 2]).tolist()
    placeholders = ",".join("?" for _ in gtids)
    cur.execute(
        f"SELECT r.start,r.end,r.globalTid,r.correlationId,s.value "
        f"FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId "
        f"WHERE r.globalTid IN ({placeholders}) AND r.start>=? AND r.end<=? "
        f"AND s.value LIKE 'cudaMemcpy%' ORDER BY r.start",
        [*gtids, int(ticks[:, 0].min()), int(ticks[:, 1].max())],
    )
    runtime_rows = cur.fetchall()
    if runtime_rows:
        starts = np.asarray([row[0] for row in runtime_rows], dtype=np.int64)
        threads = np.asarray([row[2] for row in runtime_rows], dtype=np.int64)
        assigned = assign_starts_to_ticks(starts, threads, ticks, True)
    else:
        assigned = np.empty(0, dtype=np.int64)
    attributed = [
        row for row, index in zip(runtime_rows, assigned)
        if index >= 0 and int(row[1]) <= int(ticks[index, 1])
    ]
    api_names = defaultdict(int)
    correlations = []
    for _, _, _, correlation, name in attributed:
        api_names[name] += 1
        correlations.append(int(correlation))
    async_count = sum(count for name, count in api_names.items()
                      if name.startswith("cudaMemcpyAsync"))
    other_count = sum(count for name, count in api_names.items()
                      if not name.startswith("cudaMemcpyAsync"))
    if async_count != expected_frames or other_count:
        errors.append(
            f"replayer memcpy APIs={dict(api_names)}, expected exactly "
            f"{expected_frames} cudaMemcpyAsync calls")

    memcpy_rows = []
    for begin in range(0, len(correlations), 900):
        chunk = correlations[begin:begin + 900]
        placeholders = ",".join("?" for _ in chunk)
        cur.execute(
            f"SELECT streamId,greenContextId,copyKind,bytes "
            f"FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE correlationId IN ({placeholders})",
            chunk,
        )
        memcpy_rows.extend(cur.fetchall())
    streams = sorted({int(row[0]) for row in memcpy_rows})
    contexts = sorted({int(row[1]) for row in memcpy_rows})
    kinds = sorted({int(row[2]) for row in memcpy_rows})
    if (len(memcpy_rows) != expected_frames or len(streams) != 1 or streams == [0]
            or contexts != [0] or kinds != [1]
            or any(int(row[3]) <= 0 for row in memcpy_rows)):
        errors.append(
            f"replayer copies={len(memcpy_rows)}, streams={streams}, contexts={contexts}, "
            f"copyKinds={kinds}; expected positive H2D copies on one nondefault stream")
    return {
        "raw_ticks": len(raw_ticks),
        "memcpy_api_names": dict(api_names),
        "memcpy_records": len(memcpy_rows),
        "stream_ids": streams,
        "green_context_ids": contexts,
        "copy_kinds": kinds,
        "bytes": int(sum(int(row[3]) for row in memcpy_rows)),
    }


def validate_tail_gpu_sentinels(cur, ticks, hammer_id, errors):
    """Require a valid GPU record in every operator's final retained tick."""
    contexts = {}
    for op in KERNEL_OPS:
        commands = kernel_operator_commands(cur, op, ticks[op][-1:], errors)
        valid = [command for command in commands if command[2] > command[1]]
        if not valid:
            errors.append(f"{op}: final retained tick has no complete kernel record")
        contexts[op] = sorted({int(command[3]) for command in valid})

    for op in INFERENCE_OPS:
        start, end = map(int, ticks[op][-1, :2])
        cur.execute(
            "SELECT r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
            "JOIN StringIds s ON s.id=r.nameId "
            "WHERE s.value LIKE 'cudaGraphLaunch%' AND r.start>=? AND r.end<=?",
            (start, end),
        )
        correlations = [int(row[0]) for row in cur.fetchall()]
        traces = []
        for begin in range(0, len(correlations), 900):
            chunk = correlations[begin:begin + 900]
            placeholders = ",".join("?" for _ in chunk)
            cur.execute(
                f"SELECT start,end,greenContextId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE "
                f"WHERE correlationId IN ({placeholders})", chunk)
            traces.extend(cur.fetchall())
        valid = [row for row in traces if int(row[1]) > int(row[0])]
        if not correlations or not valid:
            errors.append(f"{op}: final retained tick has no complete graph record")
        contexts[op] = sorted({int(row[2]) for row in valid})

    target_contexts = {
        context for op, values in contexts.items() if op != "holoviz"
        for context in values
    }
    if len(target_contexts) != 1 or 0 in target_contexts or hammer_id in target_contexts:
        errors.append(
            f"tail target contexts={sorted(target_contexts)}, hammer={hammer_id}; "
            "expected one distinct nonzero target context")
    if contexts.get("holoviz") != [0]:
        errors.append(
            f"holoviz final retained tick contexts={contexts.get('holoviz')}, expected=[0]")
    return contexts


def validate_profile_fast(results, matrix_row):
    """Cheap fail-closed capture gate; full attribution remains analyze_profile()."""
    results = Path(results)
    matrix_row = dict(matrix_row)
    errors = []
    if not matrix_row.get("array_mib"):
        try:
            selection = json.loads(
                (results / "calibration_selection.json").read_text(encoding="utf-8"))
            selected = int(selection["selected_array_mib"])
            if not selection.get("accepted") or selected <= 0:
                raise ValueError("calibration selection is not accepted")
            matrix_row["array_mib"] = str(selected)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"cannot resolve full-run array_mib from calibration: {exc}")
            matrix_row["array_mib"] = "0"

    expected_frames = int(matrix_row["frames"])
    requested = {
        "target_sms": int(matrix_row["target_sms_requested"]),
        "hammer_sms": int(matrix_row["hammer_sms_requested"]),
        "default_sms": int(matrix_row["default_sms_requested"]),
    }
    stats_path = results / matrix_row["hammer_stats"]
    with stats_path.open(encoding="utf-8") as handle:
        stats = json.load(handle)
    for key, expected in requested.items():
        if int(stats.get(key, -1)) != expected:
            errors.append(f"stats {key}={stats.get(key)}, requested={expected}")
    expected_device_sms = sum(requested.values())
    if int(stats.get("device_sms", -1)) != expected_device_sms:
        errors.append(
            f"stats device_sms={stats.get('device_sms')}, "
            f"expected={expected_device_sms}"
        )
    if not stats.get("completed") or stats.get("failure"):
        errors.append(f"hammer worker incomplete: {stats.get('failure')}")
    if not (int(stats.get("active_end_unix_ns", 0))
            > int(stats.get("active_start_unix_ns", 0)) > 0):
        errors.append("invalid hammer active timestamps")

    path = results / matrix_row["sqlite"]
    evidence = {}
    with connect_read_only(path) as conn:
        cur = conn.cursor()
        cur.execute("PRAGMA quick_check")
        quick_check = [row[0] for row in cur.fetchall()]
        if quick_check != ["ok"]:
            errors.append(f"SQLite quick_check failed: {quick_check[:8]}")
        required = ["NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_RUNTIME",
                    "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
                    "CUPTI_ACTIVITY_KIND_MEMCPY"]
        missing = [table for table in required if not table_exists(cur, table)]
        if missing:
            return {"label": matrix_row["label"], "gate": "fast_completeness_v1",
                    "errors": errors + [f"missing tables {missing}"],
                    "evidence": evidence, "hammer_stats": stats,
                    "matrix_row": matrix_row}

        cur.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='memory_hammer:active'")
        active_ranges = cur.fetchall()
        if len(active_ranges) != 1 or active_ranges[0][1] is None:
            errors.append(
                f"expected one complete memory_hammer:active NVTX range, found {active_ranges}")
            active_start, active_end = 0, 0
        else:
            active_start, active_end = map(int, active_ranges[0])

        measured_texts = [f"tick codelet: {op}" for op in ALL_OPS]
        placeholders = ",".join("?" for _ in measured_texts)
        cur.execute(
            f"SELECT COUNT(*) FROM NVTX_EVENTS WHERE text IN ({placeholders}) "
            f"AND (end IS NULL OR end<=start)", measured_texts)
        malformed_ticks = int(cur.fetchone()[0])
        if malformed_ticks:
            errors.append(f"measured operators have {malformed_ticks} malformed tick ranges")
        ticks = load_ticks(cur, expected_frames, errors)
        tick_counts = {op: int(len(values)) for op, values in ticks.items()}
        if all(len(values) for values in ticks.values()):
            retained_start = min(int(values[:, 0].min()) for values in ticks.values())
            retained_end = max(int(values[:, 1].max()) for values in ticks.values())
        else:
            retained_start = retained_end = 0

        hammer, hammer_id, hammer_kernel = load_hammer(
            cur, active_start, active_end, requested["hammer_sms"], errors)
        hammer_provenance = validate_hammer_stats(
            stats, matrix_row, hammer_kernel, errors)
        if retained_end > retained_start:
            validate_hammer_window(
                hammer, retained_start, retained_end, "retained application", errors)
            if not (active_start <= retained_start and active_end >= retained_end):
                errors.append("hammer active NVTX range does not cover retained application window")

        replayer = validate_replayer_fast(cur, expected_frames, errors)
        cur.execute(
            "SELECT start,end FROM NVTX_EVENTS "
            "WHERE text='memory_hammer:activate_after_initialization_frame'")
        activation = cur.fetchall()
        cur.execute(
            "SELECT start,end FROM NVTX_EVENTS WHERE text='tick codelet: holoviz' "
            "ORDER BY start LIMIT 1")
        first_holoviz = cur.fetchone()
        if (not first_holoviz or first_holoviz[1] is None or len(activation) != 1
                or activation[0][1] is None
                or int(activation[0][0]) <= int(first_holoviz[1])
                or active_start < int(activation[0][0])):
            errors.append(
                f"invalid initialization/hammer activation ordering: "
                f"first_holoviz={first_holoviz}, activation={activation}, "
                f"active_start={active_start}")

        sync_validation = (validate_context_syncs(
            cur, ticks, active_start, active_end, errors)
            if all(len(values) for values in ticks.values()) else {})

        cur.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL")
        kernel_count = int(cur.fetchone()[0])
        cur.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
        graph_count = int(cur.fetchone()[0])
        if kernel_count <= 1:
            errors.append(f"kernel activity count={kernel_count}, expected application plus hammer")
        expected_graphs = (expected_frames - TAIL) * len(INFERENCE_OPS)
        if graph_count < expected_graphs:
            errors.append(
                f"graph trace count={graph_count}, expected at least "
                f"{expected_graphs}")

        cur.execute(
            "SELECT DISTINCT greenContextId FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "WHERE greenContextId != 0 UNION SELECT DISTINCT greenContextId "
            "FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE greenContextId != 0")
        nonzero_contexts = sorted(int(row[0]) for row in cur.fetchall())
        target_contexts = [context for context in nonzero_contexts if context != hammer_id]
        if hammer_id <= 0 or len(target_contexts) != 1:
            errors.append(
                f"expected distinct hammer and target contexts, hammer={hammer_id}, "
                f"nonzero={nonzero_contexts}")
        tail_contexts = (validate_tail_gpu_sentinels(cur, ticks, hammer_id, errors)
                         if all(len(values) for values in ticks.values()) else {})

        evidence = {
            "quick_check": quick_check,
            "active_range": [active_start, active_end],
            "retained_window": [retained_start, retained_end],
            "retained_tick_counts": tick_counts,
            "malformed_operator_ticks": malformed_ticks,
            "replayer": replayer,
            "first_holoviz": list(first_holoviz) if first_holoviz else None,
            "hammer_activation": [list(row) for row in activation],
            "sync_validation": sync_validation,
            "kernel_activity_count": kernel_count,
            "graph_trace_count": graph_count,
            "nonzero_green_context_ids": nonzero_contexts,
            "hammer_provenance": hammer_provenance,
            "tail_gpu_contexts": tail_contexts,
        }

    return {"label": matrix_row["label"], "gate": "fast_completeness_v1",
            "errors": errors, "evidence": evidence, "hammer_stats": stats,
            "matrix_row": matrix_row}


def validate_calibration_reports(reports):
    errors = []
    expected = {(mib, repeat) for mib in (128, 256, 512) for repeat in (1, 2, 3)}
    observed = defaultdict(list)
    protocols = set()
    for report in reports:
        matrix_row = report.get("matrix_row", {})
        try:
            key = (int(matrix_row["array_mib"]), int(matrix_row["repeat"]))
        except (KeyError, TypeError, ValueError):
            errors.append(f"{report.get('label')}: missing calibration array/repeat provenance")
            continue
        observed[key].append(report)
        stats = report.get("hammer_stats", {})
        protocols.add(stats.get("hammer_protocol"))
        expected_bytes = key[0] * 1024 * 1024
        try:
            actual_bytes = int(stats.get("array_bytes", -1))
        except (TypeError, ValueError):
            actual_bytes = -1
        if actual_bytes != expected_bytes:
            errors.append(
                f"{report.get('label')}: array_bytes={actual_bytes}, expected={expected_bytes}")
    missing = sorted(expected - set(observed))
    duplicate = sorted(key for key, values in observed.items() if len(values) != 1)
    unexpected = sorted(set(observed) - expected)
    if missing:
        errors.append(f"missing calibration repeats: {missing}")
    if duplicate:
        errors.append(f"duplicate calibration repeats: {duplicate}")
    if unexpected:
        errors.append(f"unexpected calibration repeats: {unexpected}")
    if protocols != {HAMMER_PROTOCOL}:
        errors.append(f"mixed or invalid calibration protocols: {sorted(map(repr, protocols))}")
    if any(report.get("errors") for report in reports):
        errors.append("one or more calibration profiles failed profile validation")
    return errors


def calibration_selection_payload(reports, external_errors=()):
    calibration_errors = validate_calibration_reports(reports) + list(external_errors)
    grouped = defaultdict(list)
    for report in reports:
        if report["errors"]:
            continue
        stats = report["hammer_stats"]
        grouped[int(stats["array_bytes"]) // (1024 * 1024)].append(float(stats["bandwidth_gbps"]))
    summary = {}
    for mib, values in sorted(grouped.items()):
        array = np.asarray(values, dtype=float)
        if len(array) != 3:
            continue
        mean = float(np.mean(array))
        summary[str(mib)] = {
            "repeats": values,
            "median_bandwidth_gbps": float(np.median(array)),
            "cv": float(np.std(array, ddof=1) / mean) if mean else float("inf"),
        }
    best = max((item["median_bandwidth_gbps"] for item in summary.values()), default=0.0)
    candidates = [int(mib) for mib, item in summary.items()
                  if item["median_bandwidth_gbps"] >= CALIBRATION_SATURATION * best
                  and item["cv"] <= CALIBRATION_MAX_CV]
    accepted = not calibration_errors and len(summary) == 3 and bool(candidates) and best > 0
    return {
        "accepted": accepted,
        "representative_target_sms": 70,
        "representative_hammer_sms": 70,
        "saturation_fraction": CALIBRATION_SATURATION,
        "max_cv": CALIBRATION_MAX_CV,
        "selected_array_mib": min(candidates) if candidates else None,
        "best_median_bandwidth_gbps": best,
        "candidates": summary,
        "errors": calibration_errors,
    }


def calibration_provenance(results, profile_hashes):
    return {
        "schema": "gc_memory_calibration_provenance_v1",
        "source_validation_sha256": sha256_file(results / "validation.json"),
        "source_run_matrix_sha256": sha256_file(results / "run_matrix.csv"),
        "profiles": profile_hashes,
    }


def write_calibration_selection(results, payload, profile_hashes):
    selection = dict(payload)
    selection["provenance"] = calibration_provenance(results, profile_hashes)
    output = results / "calibration_selection.json"
    output.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return selection


def verify_calibration_selection(selection_path):
    """Recompute and verify an accepted selection against its source run."""
    selection_path = Path(selection_path).resolve()
    results = selection_path.parent
    errors = []
    try:
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"invalid calibration selection: {exc}"]
    try:
        rows, structure_errors, profile_hashes = validate_run_structure(results, "calibrate")
        errors.extend(structure_errors)
        validation = json.loads((results / "validation.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        return None, errors + [f"invalid calibration evidence: {exc}"]
    if validation.get("mode") != "calibrate" or validation.get("valid") is not True:
        errors.append("source calibration validation is not accepted")
    complete_labels = {row["label"] for row in rows if row["status"] == "complete"}
    validation_labels = {report.get("label") for report in validation.get("profiles", [])}
    if complete_labels != validation_labels:
        errors.append("source validation profile population does not match calibration matrix")

    expected_payload = calibration_selection_payload(
        validation.get("profiles", []), validation.get("structure_errors", []))
    actual_payload = {key: value for key, value in selection.items() if key != "provenance"}
    if actual_payload != expected_payload:
        errors.append("calibration selection does not match deterministic source analysis")
    expected_provenance = calibration_provenance(results, profile_hashes)
    if selection.get("provenance") != expected_provenance:
        errors.append("calibration selection provenance does not match current source evidence")
    selected = expected_payload.get("selected_array_mib")
    if expected_payload.get("accepted") is not True or not isinstance(selected, int) or selected <= 0:
        errors.append("calibration selection is not accepted")
        selected = None
    return selected, errors


def plot_comparison(rows, baseline_rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    columns = 3
    rows_count = math.ceil(len(ALL_OPS) / columns)
    fig, axes = plt.subplots(rows_count, columns, figsize=(12, 2.75 * rows_count),
                             sharex=True, squeeze=False)
    for axis, op in zip(axes.flat, ALL_OPS):
        def worst_curve(items):
            maxima = defaultdict(float)
            for item in items:
                if item["op_name"] == op:
                    sm = int(item["sm_count"])
                    maxima[sm] = max(maxima[sm], float(item["kernel_time_max_ms"]))
            return sorted(maxima.items())
        baseline = worst_curve(baseline_rows)
        contended = worst_curve(rows)
        axis.plot([sm for sm, _ in baseline], [value for _, value in baseline], label="No hammer")
        axis.plot([sm for sm, _ in contended], [value for _, value in contended], label="Memory hammer")
        axis.set_title(op)
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(ALL_OPS):]:
        axis.set_visible(False)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def validate_baseline_coverage(rows, baseline_rows):
    """Require the complete nine-operator baseline for the captured sweep."""
    errors = []
    expected = {
        (op, sm_count, seed)
        for sm_count, seed in ISOLATED_PROFILE_KEYS
        for op in ALL_OPS
    }
    counts = defaultdict(int)
    for row in baseline_rows:
        try:
            key = (row["op_name"], int(row["sm_count"]), int(row["seed"]))
            value = float(row["kernel_time_max_ms"])
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"malformed uncontended baseline row: {exc}: {row}")
            continue
        counts[key] += 1
        if not math.isfinite(value) or value <= 0:
            errors.append(f"invalid uncontended baseline maximum for {key}: {value}")
    actual = set(counts)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    duplicates = sorted(key for key, count in counts.items() if count != 1)
    if missing:
        errors.append(f"uncontended baseline missing {len(missing)} operator/profile rows: {missing[:12]}")
    if extra:
        errors.append(f"uncontended baseline has unexpected rows: {extra[:12]}")
    if duplicates:
        errors.append(
            f"uncontended baseline has duplicate required rows: {duplicates[:12]}")
    return errors


def validate_extracted_coverage(rows):
    expected = {
        (op, sm_count, seed)
        for sm_count, seed in MEMORY_PROFILE_KEYS
        for op in ALL_OPS
    }
    actual_rows = [
        (row["op_name"], int(row["sm_count"]), int(row["seed"]))
        for row in rows
    ]
    actual = set(actual_rows)
    errors = []
    if len(actual_rows) != len(actual):
        errors.append("memory extraction produced duplicate operator/profile rows")
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        errors.append(
            f"memory extraction differs from the {len(MEMORY_PROFILE_KEYS)}-key, "
            "nine-operator contract: "
            f"missing={missing[:12]}, extra={extra[:12]}"
        )
    return errors


def main():
    global MEMORY_PROFILE_KEYS, ISOLATED_PROFILE_KEYS
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--baseline",
        type=Path,
        help="fresh nine-operator isolated sweep CSV; required in full mode",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--plot", action="store_true", help="write the optional comparison plot")
    parser.add_argument(
        "--sqlite-only",
        action="store_true",
        help="validate local SQLite and metadata while nsys reports remain remote",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.layout:
        layout = json.loads(args.layout.read_text(encoding="utf-8"))
        isolated = layout["sweeps"]["isolated_sm_sweep"]
        memory = layout["sweeps"]["memory_contention_sm_sweep"]
        ISOLATED_PROFILE_KEYS = (
            {(int(sm_count), 1) for sm_count in isolated["primary_sms"]}
            | {
                (int(sm_count), int(seed))
                for sm_count in isolated["repeated_sms"]
                for seed in isolated["repeated_seeds"]
            }
        )
        MEMORY_PROFILE_KEYS = {
            (int(sm_count), 1) for sm_count in memory["target_sms"]
        }
    results = args.results.resolve()
    run = json.loads((results / "run.json").read_text(encoding="utf-8"))
    mode = run["mode"]
    if mode == "full" and args.baseline is None:
        parser.error("--baseline is required for a full run")
    baseline_path = args.baseline.resolve() if args.baseline is not None else None
    matrix_rows, structure_errors, profile_hashes = validate_run_structure(
        results, mode, require_nsys=not args.sqlite_only)
    complete = [row for row in matrix_rows if row["status"] == "complete"]
    jobs = [(str(results), row) for row in complete]
    workers = max(1, min(args.workers, len(jobs)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        reports = list(pool.map(analyze_profile, jobs))
    rows = [row for report in reports for row in report["rows"]]
    errors = structure_errors + [f"{report['label']}: {error}"
                                 for report in reports for error in report["errors"]]
    errors.extend(validate_extracted_coverage(rows) if mode == "full" else [])

    fields = [
        "op_name", "sm_count", "seed", "kernel_time_median_ms", "kernel_time_p95_ms",
        "kernel_time_p99_ms", "kernel_time_p99_9_ms", "kernel_time_max_ms", "n_samples",
        "n_gpu_commands", "configured_frames", "retained_ticks", "hammer_sm_count",
        "default_sm_count", "device_sm_count", "target_green_context_id",
        "hammer_green_context_id", "measured_context_id",
        "target_hammer_overlap_fraction", "hammer_duty_cycle",
        "hammer_bandwidth_gbps", "validation_status",
    ]
    output_csv = results / "memory_contention_per_op.csv"
    write_csv_atomic(
        output_csv,
        fields,
        sorted(rows, key=lambda row: (row["sm_count"], row["seed"], row["op_name"])),
    )

    selection_payload = None
    baseline_binding = None
    if mode == "calibrate":
        selection_payload = calibration_selection_payload(reports, structure_errors)
        if not selection_payload["accepted"]:
            errors.append("calibration failed saturation/repeatability criteria")
    elif mode == "full" and rows:
        if baseline_path is None or not baseline_path.is_file():
            errors.append(f"missing uncontended baseline CSV: {baseline_path}")
        else:
            baseline_rows = read_csv(baseline_path)
            baseline_errors = validate_baseline_coverage(rows, baseline_rows)
            errors.extend(baseline_errors)
            if not baseline_errors and args.plot:
                plot_comparison(rows, baseline_rows,
                                root / "img" / results.name / "sm_sweep_memory_contention.png")
            if not baseline_errors:
                baseline_binding = {
                    "path": str(baseline_path),
                    "sha256": sha256_file(baseline_path),
                    "profile_keys": len(ISOLATED_PROFILE_KEYS),
                    "operators": list(ALL_OPS),
                }

    validation = {
        "mode": mode, "valid": not errors, "structure_errors": structure_errors,
        "warmup_ticks_dropped": WARMUP, "tail_ticks_dropped": TAIL,
        "minimum_overlap": MIN_OVERLAP, "minimum_duty": MIN_DUTY,
        "profiles": reports, "profile_manifests": profile_hashes,
        "uncontended_baseline": baseline_binding,
    }
    (results / "validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    if selection_payload is not None:
        write_calibration_selection(results, selection_payload, profile_hashes)
    for error in errors:
        print(f"INVALID: {error}", file=sys.stderr)
    print(f"wrote {output_csv} ({len(rows)} rows)")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
