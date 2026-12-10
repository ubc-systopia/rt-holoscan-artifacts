#!/usr/bin/env python3
"""Extract the submitted eight-operator isolated SM sweep from SQLite.

Produces a CSV with columns:
  op_name, sm_count, seed,
  kernel_time_median_ms, kernel_time_p95_ms, kernel_time_p99_ms,
  kernel_time_p99_9_ms, kernel_time_max_ms, n_kernels

Note: kernel_time_max_ms is a single-tick extremum over ~5000 ticks per run and
is unstable run-to-run (~0.02-percentile event). Prefer p99 / p99.9 as WCET
proxies for clean curves; use max only when truly worst-case is needed.

Per (sqlite, op): pull KERNEL (for preproc/post/holoviz) or GRAPH_TRACE (for
inference) rows in [tick_window], attribute to ticks via numpy.searchsorted on
sorted tick starts (O(N log T)), sum kernel durations per tick, take median/max
across post-warmup ticks.
"""

import argparse
import csv
import glob
import json
import os
import re
import sqlite3
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")

WARMUP = 50    # drop first N ticks (natural-load, per PLAN.md)
TAIL = 1       # drop last tick (nsys termination artifact)

INFERENCE_OPS = ["plax_inference", "aortic_inference", "bmode_inference"]
PREPROC_POSTPROC_VIZ_OPS = [
    "plax_cham_pre", "aortic_ste_pre", "b_mode_pers_pre",
    "multiai_postprocessor", "holoviz",
]
ALL_OPS = INFERENCE_OPS + PREPROC_POSTPROC_VIZ_OPS
EXPECTED_PROFILE_KEYS = (
    {(sm_count, 1) for sm_count in range(2, 143, 2)}
    | {
        (sm_count, seed)
        for sm_count in (12, 14, 60, 80, 100, 120, 140)
        for seed in (2, 3, 4)
    }
)

FNAME_RE = re.compile(r"profile_sweep_sm(\d+)_seed(\d+)\.sqlite$")


class AnalysisError(RuntimeError):
    """Raised when the profile population or extracted rows are incomplete."""


def list_profiles(results_dir):
    out = []
    for p in sorted(glob.glob(os.path.join(results_dir, "profile_sweep_sm*_seed*.sqlite"))):
        m = FNAME_RE.search(os.path.basename(p))
        if not m:
            continue
        out.append((p, int(m.group(1)), int(m.group(2))))
    return sorted(out, key=lambda item: (item[1], item[2]))


def validate_profiles(profiles):
    keys = {(sm_count, seed) for _, sm_count, seed in profiles}
    if keys != EXPECTED_PROFILE_KEYS or len(profiles) != len(EXPECTED_PROFILE_KEYS):
        missing = sorted(EXPECTED_PROFILE_KEYS - keys)
        extra = sorted(keys - EXPECTED_PROFILE_KEYS)
        raise AnalysisError(
            f"isolated profile population differs from the {len(EXPECTED_PROFILE_KEYS)}-key contract; "
            f"missing={missing[:8]}, extra={extra[:8]}"
        )


def connect_read_only(path):
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def analyze_one(path, sm_count, seed):
    """Return list of (op, sm, seed, median_ms, max_ms, n_kernels)."""
    try:
        conn = connect_read_only(path)
        cur = conn.cursor()
    except Exception as e:
        print(f"FAIL open {path}: {e}", flush=True)
        return []

    # 1. Pull all 'tick codelet: <op>' NVTX events, group by op via Python dict
    #    (single pass, no per-row work).
    cur.execute(
        "SELECT text, start, end, globalTid FROM NVTX_EVENTS "
        "WHERE text LIKE 'tick codelet:%' ORDER BY start"
    )
    rows = cur.fetchall()
    ticks_by_op = {}
    for text, s, e, gtid in rows:
        op = text.replace("tick codelet: ", "")
        if op not in ALL_OPS:
            continue
        ticks_by_op.setdefault(op, []).append((s, e, gtid))

    out = []
    for op, tlist in ticks_by_op.items():
        ticks = np.array(tlist, dtype=np.int64)
        # Drop warmup + last
        if ticks.shape[0] <= WARMUP + TAIL:
            continue
        ticks = ticks[WARMUP:-TAIL]
        tick_starts = ticks[:, 0]
        tick_ends = ticks[:, 1]
        tick_gtids = ticks[:, 2]

        if op in INFERENCE_OPS:
            # graphId-based attribution. Each TRT inference op uses a distinct
            # CUDA graph (stable graphId across runs). Order graphIds by first
            # start time → declaration order in main.cpp:
            #   smallest first_start → plax_inference (first declared)
            #   second              → aortic_inference
            #   third               → bmode_inference
            # This avoids the time-window bug where at low SMs, GPU graph runs
            # AFTER the CPU NVTX tick ends, breaking per-tick start-in-window
            # attribution. graphId is GPU-only and unambiguous.
            cur.execute(
                "SELECT graphId, MIN(start) FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE "
                "GROUP BY graphId ORDER BY MIN(start)"
            )
            ordered_gids = [r[0] for r in cur.fetchall()]
            inf_idx = INFERENCE_OPS.index(op)
            if inf_idx >= len(ordered_gids):
                continue  # not enough distinct graphIds (shouldn't happen)
            my_gid = ordered_gids[inf_idx]
            cur.execute(
                "SELECT start, end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE "
                "WHERE graphId = ? ORDER BY start",
                (my_gid,),
            )
            gt = np.array(cur.fetchall(), dtype=np.int64)
            if gt.size == 0:
                continue
            # Drop WARMUP graphs + TAIL.
            if gt.shape[0] <= WARMUP + TAIL:
                continue
            gt = gt[WARMUP:-TAIL] if TAIL else gt[WARMUP:]
            per_tick_ns = (gt[:, 1] - gt[:, 0]).astype(np.int64)
        else:
            # KERNEL via RUNTIME correlationId match, filtered by globalTid.
            unique_gtids = np.unique(tick_gtids).tolist()
            ph = ",".join("?" for _ in unique_gtids)
            cur.execute(
                f"SELECT start, end, globalTid, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                f"WHERE globalTid IN ({ph}) AND start >= ? AND end <= ?",
                [*unique_gtids, int(tick_starts.min()), int(tick_ends.max())],
            )
            rt_rows = cur.fetchall()
            if not rt_rows:
                continue
            rt = np.array(rt_rows, dtype=np.int64)  # M x 4
            corr_ids = np.unique(rt[:, 3]).tolist()
            # Pull kernels for these correlationIds in one pass over the
            # kernel table.  A large profile can contain tens of thousands of
            # IDs; issuing one unindexed ``IN`` query per 900 IDs repeatedly
            # scans the full CUPTI table and turns a minutes-long extraction
            # into hours.  SQLite may write TEMP tables on a read-only
            # database connection, so use an indexed temporary relation and
            # probe it while scanning the immutable kernel table once.
            kern_map = {}
            cur.execute(
                "CREATE TEMP TABLE IF NOT EXISTS wanted_correlation_ids "
                "(correlationId INTEGER PRIMARY KEY)"
            )
            cur.execute("DELETE FROM wanted_correlation_ids")
            cur.executemany(
                "INSERT INTO wanted_correlation_ids(correlationId) VALUES (?)",
                ((int(cid),) for cid in corr_ids),
            )
            cur.execute(
                "SELECT k.correlationId, k.start, k.end "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL AS k "
                "JOIN wanted_correlation_ids AS wanted "
                "ON wanted.correlationId = k.correlationId"
            )
            for cid, ks, ke in cur.fetchall():
                kern_map.setdefault(cid, 0)
                kern_map[cid] += int(ke - ks)
            # Build (rt.start, kernel_dur) arrays then attribute via tick windows.
            # Per gtid: filter rt to that gtid, vectorized per-tick assignment.
            per_tick_ns = np.zeros(tick_starts.shape[0], dtype=np.int64)
            for ug in unique_gtids:
                mask_rt = rt[:, 2] == ug
                if not mask_rt.any():
                    continue
                mask_t = tick_gtids == ug
                if not mask_t.any():
                    continue
                rt_sub = rt[mask_rt]
                # For each rt row, find its tick (vectorized)
                tstarts_sub = tick_starts[mask_t]
                tends_sub = tick_ends[mask_t]
                # Map subset tick index -> global tick index
                gidx = np.where(mask_t)[0]
                # Vectorized: for each rt.start, find largest tstarts_sub <= rt.start
                rt_starts_sub = rt_sub[:, 0]
                rt_corr_sub = rt_sub[:, 3]
                order = np.argsort(tstarts_sub)
                ts_sorted = tstarts_sub[order]
                te_sorted = tends_sub[order]
                pos = np.searchsorted(ts_sorted, rt_starts_sub, side="right") - 1
                valid = pos >= 0
                valid &= rt_starts_sub <= np.where(pos >= 0, te_sorted[np.maximum(pos, 0)], np.int64(-1))
                if not valid.any():
                    continue
                rt_corr_v = rt_corr_sub[valid]
                pos_v = pos[valid]
                # Kernel sum per valid rt
                kdur_v = np.array([kern_map.get(int(c), 0) for c in rt_corr_v], dtype=np.int64)
                # Accumulate into sorted tick index, then un-sort to subset index
                acc_sorted = np.zeros(ts_sorted.shape[0], dtype=np.int64)
                np.add.at(acc_sorted, pos_v, kdur_v)
                # Un-sort and write into global per_tick_ns at gidx positions
                inv = np.empty_like(order)
                inv[order] = np.arange(order.size)
                acc_in_subset_order = acc_sorted[inv]
                per_tick_ns[gidx] += acc_in_subset_order

        per_tick_ms = per_tick_ns.astype(float) / 1e6
        nonzero = per_tick_ms[per_tick_ms > 0]
        if len(nonzero) == 0:
            continue
        pcts = np.percentile(nonzero, [50, 95, 99, 99.9])
        out.append((op, sm_count, seed,
                    float(pcts[0]),
                    float(pcts[1]),
                    float(pcts[2]),
                    float(pcts[3]),
                    float(np.max(nonzero)),
                    int(len(nonzero))))

    conn.close()
    return out


def analyze_wrapper(args):
    path, sm, seed = args
    print(f"[start] sm={sm} seed={seed}", flush=True)
    try:
        rows = analyze_one(path, sm, seed)
        print(f"[done ] sm={sm} seed={seed} ({len(rows)} op-rows)", flush=True)
        return rows
    except Exception as e:
        print(f"[FAIL ] sm={sm} seed={seed}: {e}", flush=True)
        raise


def validate_rows(rows):
    expected = {
        (op, sm_count, seed)
        for sm_count, seed in EXPECTED_PROFILE_KEYS
        for op in ALL_OPS
    }
    actual = {(row[0], int(row[1]), int(row[2])) for row in rows}
    if len(rows) != len(actual):
        raise AnalysisError("isolated extraction produced duplicate operator/profile rows")
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise AnalysisError(
            "isolated extraction is incomplete; "
            f"missing={missing[:8]}, extra={extra[:8]}"
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--layout", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    return args


def main():
    global EXPECTED_PROFILE_KEYS
    args = parse_args()
    if args.layout:
        layout = json.loads(args.layout.read_text(encoding="utf-8"))
        sweep = layout["sweeps"]["isolated_sm_sweep"]
        EXPECTED_PROFILE_KEYS = (
            {(int(sm_count), 1) for sm_count in sweep["primary_sms"]}
            | {
                (int(sm_count), int(seed))
                for sm_count in sweep["repeated_sms"]
                for seed in sweep["repeated_seeds"]
            }
        )
    results_dir = os.path.abspath(args.results)
    profiles = list_profiles(results_dir)
    validate_profiles(profiles)
    print(f"analyzing {len(profiles)} profiles in parallel", flush=True)

    # Process pool — each sqlite is independent.
    # 12 cores on igx ARM; use 8 workers (some IO-bound).
    workers = min(args.workers, len(profiles))
    rows_all = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for chunk in ex.map(analyze_wrapper, profiles):
            rows_all.extend(chunk)
    validate_rows(rows_all)
    rows_all.sort(key=lambda row: (row[0], row[1], row[2]))

    out_csv = os.path.abspath(
        args.output or os.path.join(results_dir, "sweep_per_op.csv")
    )
    output_parent = os.path.dirname(out_csv)
    os.makedirs(output_parent, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{os.path.basename(out_csv)}.", suffix=".tmp", dir=output_parent
    )
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["op_name", "sm_count", "seed",
                        "kernel_time_median_ms", "kernel_time_p95_ms",
                        "kernel_time_p99_ms", "kernel_time_p99_9_ms",
                        "kernel_time_max_ms", "n_kernels"])
            w.writerows(rows_all)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary_name, out_csv)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
    print(f"wrote {out_csv} ({len(rows_all)} rows)", flush=True)


if __name__ == "__main__":
    main()
