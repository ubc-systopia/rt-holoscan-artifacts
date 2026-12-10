#!/usr/bin/env python3
"""Create, update, and validate immutable experiment run matrices."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

FIELDS = [
    "label", "mode", "hammer_protocol", "target_sms_requested", "hammer_sms_requested",
    "default_sms_requested", "seed", "frames", "array_mib", "repeat",
    "status", "target_sms_measured", "hammer_sms_measured",
    "default_sms_measured", "device_sms_measured", "sqlite", "nsys_rep",
    "hammer_stats", "failure",
]


def frames_for_sms(sms):
    if sms <= 8:
        return 500
    if sms <= 32:
        return 1500
    if sms <= 72:
        return 3000
    return 5000


def row(label, mode, target, seed, frames, status="planned", array_mib="", repeat="",
        total_sms=142, group_size=2):
    budget = total_sms - group_size
    hammer = budget - target if target <= budget - group_size else 0
    values = {field: "" for field in FIELDS}
    values.update({
        "label": label,
        "mode": mode,
        "hammer_protocol": "persistent_triad_v1",
        "target_sms_requested": target,
        "hammer_sms_requested": hammer,
        # Physical remainder outside the two Green Context partitions.
        "default_sms_requested": group_size,
        "seed": seed,
        "frames": frames,
        "array_mib": array_mib,
        "repeat": repeat,
        "status": status,
    })
    return values


def expected_rows(mode, total_sms=142, group_size=2):
    if mode == "smoke":
        return [row("memory_sweep_sm20_seed1_persistent_smoke", mode, 20, 1, 200,
                    array_mib=256)]
    if mode == "verify":
        return [
            row("memory_sweep_sm2_seed1_persistent_liveness", mode, 2, 1, 200,
                array_mib=128),
            row("memory_sweep_sm12_seed1_persistent_liveness_r1", mode, 12, 1, 1500,
                array_mib=128, repeat=1),
            row("memory_sweep_sm12_seed1_persistent_liveness_r2", mode, 12, 1, 1500,
                array_mib=128, repeat=2),
            row("memory_sweep_sm70_seed1_persistent_liveness", mode, 70, 1, 200,
                array_mib=128),
            row("memory_sweep_sm138_seed1_persistent_liveness", mode, 138, 1, 200,
                array_mib=128),
        ]
    if mode == "bridge":
        return [
            row("memory_sweep_sm72_seed1_event_trace_disabled_bridge",
                mode, 72, 1, 3000, array_mib=256),
        ]
    if mode == "calibrate":
        rows = []
        for array_mib in (128, 256, 512):
            for repeat in (1, 2, 3):
                label = f"memory_sweep_sm70_seed{repeat}_cal{array_mib}mib_r{repeat}"
                rows.append(row(label, mode, 70, repeat, 400,
                                array_mib=array_mib, repeat=repeat))
        return rows
    if mode == "full":
        budget = total_sms - group_size
        rows = [
            row(f"memory_sweep_sm{sms}_seed1", mode, sms, 1, frames_for_sms(sms),
                total_sms=total_sms, group_size=group_size)
            for sms in range(group_size, budget, group_size)
        ]
        rows.extend([
            row(f"memory_sweep_sm{budget}_seed1", mode, budget, 1, 5000,
                status="unavailable", total_sms=total_sms, group_size=group_size),
            row(f"memory_sweep_sm{total_sms}_seed1", mode, total_sms, 1, 5000,
                status="unavailable", total_sms=total_sms, group_size=group_size),
        ])
        return rows
    raise ValueError(f"unsupported mode: {mode}")


def write_atomic(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent, text=True)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def initialize(path, mode, total_sms=142, group_size=2):
    if path.exists():
        raise RuntimeError(f"matrix already exists: {path}")
    write_atomic(path, expected_rows(mode, total_sms, group_size))


def update(path, label, status, measured_json=None, failure=""):
    rows = read_rows(path)
    matches = [item for item in rows if item["label"] == label]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one matrix row for {label}")
    item = matches[0]
    allowed = {
        "planned": {"running", "failed"},
        "running": {"complete", "failed"},
        "complete": set(),
        "failed": set(),
        "unavailable": set(),
    }
    if status not in allowed[item["status"]]:
        raise RuntimeError(f"invalid transition {item['status']} -> {status} for {label}")
    item["status"] = status
    item["failure"] = failure
    if measured_json:
        with open(measured_json, encoding="utf-8") as handle:
            stats = json.load(handle)
        item["target_sms_measured"] = stats.get("target_sms", "")
        item["hammer_sms_measured"] = stats.get("hammer_sms", "")
        item["default_sms_measured"] = stats.get("default_sms", "")
        item["device_sms_measured"] = stats.get("device_sms", "")
    write_atomic(path, rows)


def set_outputs(path, label, sqlite, nsys_rep, hammer_stats):
    rows = read_rows(path)
    matches = [item for item in rows if item["label"] == label]
    if len(matches) != 1 or matches[0]["status"] != "running":
        raise RuntimeError(f"cannot attach outputs to non-running row {label}")
    matches[0]["sqlite"] = sqlite
    matches[0]["nsys_rep"] = nsys_rep
    matches[0]["hammer_stats"] = hammer_stats
    write_atomic(path, rows)


def status(path, label):
    rows = read_rows(path)
    matches = [item for item in rows if item["label"] == label]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one matrix row for {label}")
    return matches[0]["status"]


def reset_failed(path, label):
    """Reset only an interrupted row; completed evidence is immutable."""
    rows = read_rows(path)
    matches = [item for item in rows if item["label"] == label]
    if len(matches) != 1 or matches[0]["status"] != "failed":
        raise RuntimeError(f"can only reset one failed matrix row: {label}")
    item = matches[0]
    item["status"] = "planned"
    item["failure"] = ""
    for field in (
        "target_sms_measured", "hammer_sms_measured", "default_sms_measured",
        "device_sms_measured", "sqlite", "nsys_rep", "hammer_stats",
    ):
        item[field] = ""
    write_atomic(path, rows)


def reset_for_resume(path, label):
    """Reset one interrupted or failed row so a capture can retry it."""
    rows = read_rows(path)
    matches = [item for item in rows if item["label"] == label]
    if len(matches) != 1 or matches[0]["status"] not in {"running", "failed"}:
        raise RuntimeError(f"can only reset an interrupted row: {label}")
    item = matches[0]
    item["status"] = "planned"
    item["failure"] = ""
    for field in (
        "target_sms_measured", "hammer_sms_measured", "default_sms_measured",
        "device_sms_measured", "sqlite", "nsys_rep", "hammer_stats",
    ):
        item[field] = ""
    write_atomic(path, rows)


def prune_legacy_full_repeats(path):
    """Remove only untouched seed>1 rows from the superseded full matrix."""
    rows = read_rows(path)
    canonical_labels = {item["label"] for item in expected_rows("full")}
    legacy_labels = {
        *(f"memory_sweep_sm{sms}_seed{seed}"
          for sms in (12, 14, 60, 80, 100, 120) for seed in (2, 3, 4)),
        *(f"memory_sweep_sm140_seed{seed}" for seed in (2, 3, 4)),
    }
    extras = [item for item in rows if item["label"] not in canonical_labels]
    if {item["label"] for item in extras} != legacy_labels:
        raise RuntimeError("matrix extras are not exactly the superseded repeat rows")
    for item in extras:
        expected_status = "unavailable" if item["target_sms_requested"] == "140" else "planned"
        if item["status"] != expected_status:
            raise RuntimeError(
                f"refusing to remove {item['label']} with status={item['status']}")
        if any(item[field] for field in (
                "target_sms_measured", "hammer_sms_measured", "default_sms_measured",
                "device_sms_measured", "sqlite", "nsys_rep", "hammer_stats", "failure")):
            raise RuntimeError(f"refusing to remove populated row {item['label']}")
    retained = [item for item in rows if item["label"] in canonical_labels]
    expected_order = [item["label"] for item in expected_rows("full")]
    if [item["label"] for item in retained] != expected_order:
        raise RuntimeError("canonical full rows are missing or out of order")
    write_atomic(path, retained)


def validate(path, mode, *, require_nsys=True):
    actual = read_rows(path)
    if mode == "full":
        totals = {
            int(item["target_sms_requested"])
            + int(item["hammer_sms_requested"])
            + int(item["default_sms_requested"])
            for item in actual
            if item["status"] != "unavailable"
        }
        groups = {
            int(item["default_sms_requested"])
            for item in actual
            if item["status"] != "unavailable"
        }
        if len(totals) != 1 or len(groups) != 1:
            return ["matrix does not declare one consistent GPU layout"]
        total_sms = totals.pop()
        group_size = groups.pop()
    else:
        total_sms, group_size = 142, 2
    expected = expected_rows(mode, total_sms, group_size)
    actual_labels = [item["label"] for item in actual]
    expected_labels = [item["label"] for item in expected]
    errors = []
    if actual_labels != expected_labels:
        errors.append("matrix labels/order do not match the declared mode")
    protocol_fields = (
        "mode", "hammer_protocol", "target_sms_requested", "hammer_sms_requested",
        "default_sms_requested", "seed", "frames", "array_mib", "repeat",
    )
    expected_by_label = {item["label"]: item for item in expected}
    for item in actual:
        declared = expected_by_label.get(item["label"])
        if declared:
            for field in protocol_fields:
                if item.get(field) != str(declared[field]):
                    errors.append(
                        f"{item['label']}: {field}={item.get(field)!r}, expected={str(declared[field])!r}")
        expected_status = "unavailable" if declared and declared["status"] == "unavailable" else "complete"
        if item["status"] != expected_status:
            errors.append(f"{item['label']}: status={item['status']}, expected={expected_status}")
        if item["status"] == "complete":
            canonical = {
                "sqlite": f"profile_{item['label']}.sqlite",
                "nsys_rep": f"profile_{item['label']}.nsys-rep",
                "hammer_stats": f"hammer_stats/{item['label']}.json",
            }
            for field, expected_name in canonical.items():
                if item[field] and item[field] != expected_name:
                    errors.append(
                        f"{item['label']}: {field}={item[field]!r}, expected={expected_name!r}")
            for field in ("sqlite", "nsys_rep", "hammer_stats", "target_sms_measured",
                          "hammer_sms_measured", "default_sms_measured", "device_sms_measured"):
                if not item[field]:
                    errors.append(f"{item['label']}: missing {field}")
            required_outputs = ["sqlite", "hammer_stats"]
            if require_nsys:
                required_outputs.append("nsys_rep")
            for field in required_outputs:
                if item[field]:
                    output = path.parent / item[field]
                    if not output.is_file() or output.stat().st_size == 0:
                        errors.append(f"{item['label']}: missing or empty output {item[field]}")
        if item["status"] == "unavailable" and any(
                item[field] for field in ("sqlite", "nsys_rep", "hammer_stats")):
            errors.append(f"{item['label']}: unavailable point has fabricated outputs")
    return errors


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--path", type=Path, required=True)
    init.add_argument("--mode", choices=("smoke", "verify", "bridge", "calibrate", "full"),
                      required=True)
    init.add_argument("--total-sms", type=int, default=142)
    init.add_argument("--group-size", type=int, default=2)
    change = sub.add_parser("update")
    change.add_argument("--path", type=Path, required=True)
    change.add_argument("--label", required=True)
    change.add_argument("--status", choices=("running", "complete", "failed"), required=True)
    change.add_argument("--measured-json")
    change.add_argument("--failure", default="")
    outputs = sub.add_parser("outputs")
    outputs.add_argument("--path", type=Path, required=True)
    outputs.add_argument("--label", required=True)
    outputs.add_argument("--sqlite", required=True)
    outputs.add_argument("--nsys-rep", required=True)
    outputs.add_argument("--hammer-stats", required=True)
    inspect = sub.add_parser("status")
    inspect.add_argument("--path", type=Path, required=True)
    inspect.add_argument("--label", required=True)
    reset = sub.add_parser("reset-failed")
    reset.add_argument("--path", type=Path, required=True)
    reset.add_argument("--label", required=True)
    resume = sub.add_parser("reset-for-resume")
    resume.add_argument("--path", type=Path, required=True)
    resume.add_argument("--label", required=True)
    prune = sub.add_parser("prune-legacy-full-repeats")
    prune.add_argument("--path", type=Path, required=True)
    check = sub.add_parser("validate")
    check.add_argument("--path", type=Path, required=True)
    check.add_argument("--mode", choices=("smoke", "verify", "bridge", "calibrate", "full"),
                       required=True)
    check.add_argument("--sqlite-only", action="store_true",
                       help="allow archived Nsight reports to be absent")
    args = parser.parse_args()

    if args.command == "init":
        initialize(args.path, args.mode, args.total_sms, args.group_size)
    elif args.command == "update":
        update(args.path, args.label, args.status, args.measured_json, args.failure)
    elif args.command == "outputs":
        set_outputs(args.path, args.label, args.sqlite, args.nsys_rep, args.hammer_stats)
    elif args.command == "status":
        print(status(args.path, args.label))
    elif args.command == "reset-failed":
        reset_failed(args.path, args.label)
    elif args.command == "reset-for-resume":
        reset_for_resume(args.path, args.label)
    elif args.command == "prune-legacy-full-repeats":
        prune_legacy_full_repeats(args.path)
    else:
        errors = validate(args.path, args.mode, require_nsys=not args.sqlite_only)
        for error in errors:
            print(error)
        raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
