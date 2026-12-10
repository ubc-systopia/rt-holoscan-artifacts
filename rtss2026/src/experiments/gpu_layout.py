#!/usr/bin/env python3
"""Resolve paper-equivalent Green Context layouts for the detected GPU."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


PAPER_SMS = 142
PAPER_CC = "8.9"
GROUP_SIZE = 2

PAPER_ALLOCATIONS = {
    "gc_benchmark.equal": {
        "Mid1": 46,
        "Mid2": 46,
        "Mid3": 46,
    },
    "gc_benchmark.proportional": {
        "Mid1": 62,
        "Mid2": 44,
        "Mid3": 28,
    },
    # Exact exhaustive-RTA optimum reported by the paper for the concurrent
    # CPU and memory-contention GPU profiles. Capture validates this fixed
    # paper result; it does not run the RTA itself.
    "final_partition_validation.rta_selected": {
        "plax_cham_pre": 4,
        "aortic_ste_pre": 2,
        "b_mode_pers_pre": 2,
        "plax_inference": 26,
        "aortic_inference": 54,
        "bmode_inference": 48,
        "multiai_postprocessor": 6,
    },
}


class LayoutError(ValueError):
    """Raised when a GPU cannot support the packaged experiment topology."""


def _allocate(weights: dict[str, int], total_sms: int) -> dict[str, int]:
    """Scale positive weights to an exact, 2-SM-aligned total."""
    units = total_sms // GROUP_SIZE
    if total_sms % GROUP_SIZE or units < len(weights):
        raise LayoutError(
            f"cannot split {total_sms} SMs into {len(weights)} positive "
            f"{GROUP_SIZE}-SM-aligned partitions"
        )
    total_weight = sum(weights.values())
    quotas = {name: value * units / total_weight for name, value in weights.items()}
    allocated = {name: max(1, math.floor(quota)) for name, quota in quotas.items()}

    while sum(allocated.values()) > units:
        candidates = [name for name, value in allocated.items() if value > 1]
        if not candidates:
            raise LayoutError("minimum partition sizes exceed available SMs")
        selected = max(
            candidates,
            key=lambda name: (allocated[name] - quotas[name], allocated[name], name),
        )
        allocated[selected] -= 1

    while sum(allocated.values()) < units:
        selected = max(
            allocated,
            key=lambda name: (quotas[name] - allocated[name], weights[name], name),
        )
        allocated[selected] += 1

    return {name: value * GROUP_SIZE for name, value in allocated.items()}


def _scaled_total(paper_allocated: int, total_sms: int) -> int:
    units = round((paper_allocated / PAPER_SMS) * total_sms / GROUP_SIZE)
    return max(GROUP_SIZE, min(total_sms, units * GROUP_SIZE))


def _scaled_distinct(values: list[int], total_sms: int) -> list[int]:
    legal = list(range(GROUP_SIZE, total_sms + 1, GROUP_SIZE))
    if len(legal) < len(values):
        raise LayoutError(
            f"{total_sms} SMs provide fewer than {len(values)} distinct sweep points"
        )
    scale = total_sms / PAPER_SMS
    selected: list[int] = []
    first = 0
    for index, value in enumerate(values):
        remaining = len(values) - index - 1
        last = len(legal) - remaining - 1
        target = value * scale
        choice = min(range(first, last + 1), key=lambda item: abs(legal[item] - target))
        selected.append(legal[choice])
        first = choice + 1
    return selected


def _allocation(weights: dict[str, int], total_sms: int) -> dict[str, int]:
    if total_sms == PAPER_SMS:
        return dict(weights)
    return _allocate(weights, total_sms)


def build_layout(name: str, compute_capability: str, sm_count: int) -> dict:
    try:
        major, minor = (int(value) for value in compute_capability.split(".", 1))
    except (TypeError, ValueError) as error:
        raise LayoutError(f"invalid compute capability: {compute_capability!r}") from error
    if major not in (7, 8):
        raise LayoutError(
            "the current Holoscan applications support portable capture on compute "
            "capability 7.x and 8.x GPUs; this GPU requires a different compiled CUDA "
            "target or Green Context partition alignment"
        )
    if sm_count < 18 or sm_count % GROUP_SIZE:
        raise LayoutError(
            f"the seven-operator workflow requires an even SM count of at least 18; "
            f"detected {sm_count}"
        )

    reserve_sms = GROUP_SIZE
    memory_budget = sm_count - reserve_sms
    memory_targets = list(range(GROUP_SIZE, memory_budget, GROUP_SIZE))
    isolated_repeats = _scaled_distinct([12, 14, 60, 80, 100, 120, 140], sm_count)

    controlled_equal_total = _scaled_total(138, sm_count)
    # Preserve equal partitions exactly, leaving any indivisible groups unused.
    equal_each = (controlled_equal_total // (3 * GROUP_SIZE)) * GROUP_SIZE
    controlled_equal = {name: equal_each for name in ("Mid1", "Mid2", "Mid3")}
    controlled_proportional = _allocation(
        PAPER_ALLOCATIONS["gc_benchmark.proportional"],
        _scaled_total(134, sm_count),
    )

    allocations = {
        "gc_benchmark": {
            "equal": controlled_equal,
            "proportional": controlled_proportional,
        },
        "final_partition_validation": {
            "rta_selected": _allocation(
                PAPER_ALLOCATIONS["final_partition_validation.rta_selected"], sm_count
            ),
        },
    }

    return {
        "schema": 1,
        "mode": "paper-exact" if sm_count == PAPER_SMS and (major, minor) == (8, 9)
        else "platform-adapted",
        "gpu": {
            "name": name,
            "compute_capability": f"{major}.{minor}",
            "sm_count": sm_count,
        },
        "green_context": {"group_size": GROUP_SIZE},
        "paper_reference": {
            "gpu": "NVIDIA RTX 6000 Ada",
            "compute_capability": PAPER_CC,
            "sm_count": PAPER_SMS,
        },
        "sweeps": {
            "isolated_sm_sweep": {
                "primary_sms": list(range(GROUP_SIZE, sm_count + 1, GROUP_SIZE)),
                "repeated_sms": isolated_repeats,
                "repeated_seeds": [2, 3, 4],
            },
            "memory_contention_sm_sweep": {
                "target_sms": memory_targets,
                "reserve_sms": reserve_sms,
                "partition_budget_sms": memory_budget,
            },
        },
        "allocations": allocations,
    }


def _resolve(document: object, dotted_path: str) -> object:
    value = document
    for component in dotted_path.split("."):
        if not isinstance(value, dict) or component not in value:
            raise LayoutError(f"layout has no value at {dotted_path!r}")
        value = value[component]
    return value


def render_config(source: Path, destination: Path, layout: dict, allocation_path: str) -> None:
    allocation = _resolve(layout, allocation_path)
    if not isinstance(allocation, dict) or not allocation:
        raise LayoutError(f"layout allocation is invalid: {allocation_path}")
    group_size = int(_resolve(layout, "green_context.group_size"))
    groups = {name: int(value) // group_size for name, value in allocation.items()}
    seen: set[str] = set()
    rendered: list[str] = []
    in_operator_groups = False
    for line in source.read_text(encoding="utf-8").splitlines():
        if re.match(r"^  group_size:\s*", line):
            line = f"  group_size: {group_size}"
        if re.match(r"^  operator_groups:\s*$", line):
            in_operator_groups = True
        elif in_operator_groups and line and not line.startswith("    "):
            in_operator_groups = False
        if in_operator_groups:
            match = re.match(r"^(    )([A-Za-z0-9_]+):\s*[^#]*(\s*#.*)?$", line)
            if match and match.group(2) in groups:
                name = match.group(2)
                line = (
                    f"    {name}: {groups[name]}      # "
                    f"{allocation[name]} SMs (resolved for this GPU)"
                )
                seen.add(name)
        rendered.append(line)
    missing = set(groups) - seen
    if missing:
        raise LayoutError(
            f"{source} lacks operator_groups entries required by {allocation_path}: "
            f"{sorted(missing)}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(rendered) + "\n", encoding="utf-8")


def _load(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != 1:
        raise LayoutError(f"unsupported layout metadata: {path}")
    return document


def self_test() -> None:
    paper = build_layout("RTX 6000 Ada", "8.9", 142)
    assert paper["mode"] == "paper-exact"
    assert paper["sweeps"]["isolated_sm_sweep"]["primary_sms"][-1] == 142
    assert paper["sweeps"]["memory_contention_sm_sweep"]["target_sms"][-1] == 138
    for path, expected in PAPER_ALLOCATIONS.items():
        assert _resolve(paper["allocations"], path) == expected

    a100 = build_layout("A100", "8.0", 108)
    assert a100["mode"] == "platform-adapted"
    assert a100["sweeps"]["isolated_sm_sweep"]["primary_sms"][-1] == 108
    assert a100["sweeps"]["memory_contention_sm_sweep"]["target_sms"][-1] == 104
    assert len(a100["sweeps"]["isolated_sm_sweep"]["repeated_sms"]) == 7
    for allocation_group in a100["allocations"].values():
        for allocation in allocation_group.values():
            assert all(value > 0 and value % GROUP_SIZE == 0 for value in allocation.values())
            assert sum(allocation.values()) <= 108
    assert sum(a100["allocations"]["final_partition_validation"]["rta_selected"].values()) == 108

    v100 = build_layout("V100", "7.0", 80)
    assert v100["mode"] == "platform-adapted"
    assert v100["sweeps"]["isolated_sm_sweep"]["primary_sms"][-1] == 80
    assert v100["sweeps"]["memory_contention_sm_sweep"]["target_sms"][-1] == 76
    assert sum(v100["allocations"]["final_partition_validation"]["rta_selected"].values()) == 80
    print(
        "GPU layout self-test passed for 142-SM RTX 6000 Ada, "
        "108-SM A100, and 80-SM V100"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("create")
    create.add_argument("--name", required=True)
    create.add_argument("--compute-capability", required=True)
    create.add_argument("--sm-count", type=int, required=True)
    create.add_argument("--output", type=Path, required=True)
    get = subparsers.add_parser("get")
    get.add_argument("--layout", type=Path, required=True)
    get.add_argument("--path", required=True)
    render = subparsers.add_parser("render")
    render.add_argument("--layout", type=Path, required=True)
    render.add_argument("--allocation", required=True)
    render.add_argument("--input", type=Path, required=True)
    render.add_argument("--output", type=Path, required=True)
    subparsers.add_parser("self-test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "self-test":
        self_test()
        return
    if args.command == "create":
        layout = build_layout(args.name, args.compute_capability, args.sm_count)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
        return
    layout = _load(args.layout)
    if args.command == "get":
        value = _resolve(layout, args.path)
        if isinstance(value, list):
            print(" ".join(map(str, value)))
        elif isinstance(value, (dict, list)):
            print(json.dumps(value, separators=(",", ":")))
        else:
            print(str(value).lower() if isinstance(value, bool) else value)
        return
    render_config(args.input, args.output, layout, args.allocation)


if __name__ == "__main__":
    try:
        main()
    except (LayoutError, OSError, json.JSONDecodeError) as error:
        raise SystemExit(str(error)) from error
