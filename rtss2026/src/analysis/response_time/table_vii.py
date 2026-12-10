#!/usr/bin/env python3
"""Regenerate the paper's Table VII from numerical input profiles."""

import argparse
import csv
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import networkx as nx
import numpy as np

import legacy_2025
import response_time_analysis
from partition_search import (
    CompiledWcrtEvaluator,
    exhaustive_batched_minimum,
    profile_lookup,
    setup_environment,
)

GPU_NAME_MAPPING = {
    "plax_cham_pre": "GPU-FCPlaxCham",
    "aortic_ste_pre": "GPU-FCAorticSTE",
    "b_mode_pers_pre": "GPU-FCBModePers",
    "plax_inference": "GPU-AIPlaxCham",
    "aortic_inference": "GPU-AIAorticSTE",
    "bmode_inference": "GPU-AIBModePers",
    "multiai_postprocessor": "GPU-PostProcessor",
}

FULL_GPU_NAME_MAPPING = {
    **GPU_NAME_MAPPING,
    "visualizer_icardio": "GPU-Visualizer",
    "holoviz": "GPU-Holoviz",
}

CPU_NAME_MAPPING = {
    "replayer": "VideoSource",
    "plax_cham_pre": "FCPlaxCham",
    "aortic_ste_pre": "FCAorticSTE",
    "b_mode_pers_pre": "FCBModePers",
    "plax_inference": "AIPlaxCham",
    "aortic_inference": "AIAorticSTE",
    "bmode_inference": "AIBModePers",
    "multiai_postprocessor": "PostProcessor",
    "visualizer_icardio": "Visualizer",
    "holoviz": "Holoviz",
}

SYNC_CPU_MAPPINGS = {
    # The operator-level profile updates the launch-side node.  The DOT keeps
    # the separately profiled sync-post phase used by the submitted analysis.
    "holoviz": ("Holoviz", "Holoviz-prime"),
}

MEASURED_E2E_CONFIGS = (
    {
        "label": "measured maximum E2E without GC",
        "validation_set": "no_gc",
        "config": "paper_event_nGC",
    },
    {
        "label": "measured maximum E2E with GC",
        "validation_set": "rta_selected_gc",
        "config": "paper_event_pGC_memory_contention",
    },
)

EXPECTED_VALIDATION_SEEDS = {1, 2, 3}


# Raw profile normalization and exhaustive GPU-aware rows

def display_path(path: Path, artifact_root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(artifact_root).as_posix()
    except ValueError:
        return path.name


def load_measured_e2e(validation_csv: Path,
                      artifact_root: Path) -> list[dict]:
    """Load the paper-facing measured maxima from final_validation.csv.

    The GC run validates the fixed paper partition selected by the exhaustive
    RTA from memory-contention GPU profiles. The no-GC run supplies the direct
    comparison. Legacy saved-data configurations may remain in the combined
    CSV as provenance, but they are not selected for Table VII.
    """
    required = {"validation_set", "config", "seed", "e2e_max_ms"}
    requested = {
        (item["validation_set"], item["config"])
        for item in MEASURED_E2E_CONFIGS
    }
    grouped: dict[tuple[str, str], list[tuple[int, float]]] = {}
    seen: set[tuple[str, str, int]] = set()

    with validation_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or required - set(reader.fieldnames):
            missing = sorted(required - set(reader.fieldnames or []))
            raise ValueError(
                f"{validation_csv} is missing required columns: {missing}"
            )
        for line_number, row in enumerate(reader, start=2):
            validation_set = row["validation_set"].strip()
            config = row["config"].strip()
            key = (validation_set, config)
            if key not in requested:
                continue
            try:
                seed = int(row["seed"])
                value_ms = float(row["e2e_max_ms"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{validation_csv}:{line_number} has an invalid seed or "
                    "e2e_max_ms"
                ) from error
            if not math.isfinite(value_ms) or value_ms <= 0:
                raise ValueError(
                    f"{validation_csv}:{line_number} has a non-positive or "
                    "non-finite e2e_max_ms"
                )
            row_key = (validation_set, config, seed)
            if row_key in seen:
                raise ValueError(
                    f"{validation_csv} contains duplicate validation row: "
                    f"{row_key}"
                )
            seen.add(row_key)
            grouped.setdefault(key, []).append((seed, value_ms))

    measured = []
    source = display_path(validation_csv, artifact_root)
    for item in MEASURED_E2E_CONFIGS:
        key = (item["validation_set"], item["config"])
        samples = grouped.get(key)
        if not samples:
            raise ValueError(
                f"{validation_csv} has no rows for validation_set={key[0]!r}, "
                f"config={key[1]!r}"
            )
        seeds = {seed for seed, _ in samples}
        if seeds != EXPECTED_VALIDATION_SEEDS:
            missing = sorted(EXPECTED_VALIDATION_SEEDS - seeds)
            extra = sorted(seeds - EXPECTED_VALIDATION_SEEDS)
            raise ValueError(
                f"{validation_csv} has an incomplete seed population for "
                f"validation_set={key[0]!r}, config={key[1]!r}: "
                f"missing={missing}, extra={extra}"
            )
        maximum_seed, value_ms = max(samples, key=lambda sample: sample[1])
        measured.append({
            **item,
            "value_ms": value_ms,
            "aggregation": "maximum e2e_max_ms across seeds",
            "seeds": sorted(seeds),
            "seed_count": len(samples),
            "maximum_seed": maximum_seed,
            "source": source,
        })
    return measured


def audit_cpu_input(overhead_csv: Path, artifact_root: Path) -> dict:
    """Validate the matched-reference and conservative-maximum CPU columns."""
    required = {"op_name", "lockstep_max_ms", "reference_max_ms"}
    rows = []
    with overhead_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or required - set(reader.fieldnames):
            missing = sorted(required - set(reader.fieldnames or []))
            raise ValueError(
                f"{overhead_csv} is missing required columns: {missing}"
            )
        for line_number, row in enumerate(reader, start=2):
            try:
                lockstep = float(row["lockstep_max_ms"])
                reference = float(row["reference_max_ms"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{overhead_csv}:{line_number} has an invalid CPU maximum"
                ) from error
            if not all(math.isfinite(value) and value > 0
                       for value in (lockstep, reference)):
                raise ValueError(
                    f"{overhead_csv}:{line_number} has a non-positive or "
                    "non-finite CPU maximum"
                )
            if lockstep < reference:
                raise ValueError(
                    f"{overhead_csv}:{line_number} has lockstep_max_ms below "
                    "the matched reference"
                )
            rows.append(row["op_name"].strip())
    if len(rows) != len(set(rows)):
        raise ValueError(f"{overhead_csv} contains duplicate operators")
    missing = sorted(set(CPU_NAME_MAPPING) - set(rows))
    if missing:
        raise ValueError(f"{overhead_csv} is missing CPU operators: {missing}")
    message = (
        "reference_max_ms comes from the matched Greedy capture; the legacy "
        "lockstep_max_ms column stores the larger of the random-offset and "
        "matched-reference maxima for each operator."
    )
    return {
        "selected_input": display_path(overhead_csv, artifact_root),
        "operator_count": len(rows),
        "reference_column": "reference_max_ms",
        "conservative_column": "lockstep_max_ms",
        "status": "matched reference and conservative maxima validated",
        "message": message,
    }

def aggregate_sweep(sweep_csv: Path, mapping: dict[str, str]) -> tuple[dict, set[int]]:
    """Aggregate raw maximum timings by operator, SM count, and seed."""
    required = {"op_name", "sm_count", "seed", "kernel_time_max_ms"}
    grouped: dict[tuple[str, int], float] = {}
    seeds: set[int] = set()

    with sweep_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or required - set(reader.fieldnames):
            missing = sorted(required - set(reader.fieldnames or []))
            raise ValueError(
                f"{sweep_csv} is missing required columns: {missing}"
            )
        for row in reader:
            op_name = row["op_name"].strip()
            if op_name not in mapping:
                continue
            resources = int(row["sm_count"])
            seed = int(row["seed"])
            value_ms = float(row["kernel_time_max_ms"])
            key = (op_name, resources)
            grouped[key] = max(grouped.get(key, float("-inf")), value_ms)
            seeds.add(seed)

    if not grouped:
        raise ValueError(f"{sweep_csv} contains no requested GPU operators")

    present = {op_name for op_name, _ in grouped}
    missing = sorted(set(mapping) - present)
    if missing:
        raise ValueError(f"{sweep_csv} is missing GPU operators: {missing}")
    return grouped, seeds


def sweep_platform(sweep_csv: Path) -> tuple[int, int]:
    """Infer device SM count and capture granularity from a sweep CSV."""
    resources: set[int] = set()
    device_counts: set[int] = set()
    with sweep_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "sm_count" not in reader.fieldnames:
            raise ValueError(f"{sweep_csv} has no sm_count column")
        for row in reader:
            resources.add(int(row["sm_count"]))
            value = row.get("device_sm_count", "").strip()
            if value:
                device_counts.add(int(value))
    if not resources:
        raise ValueError(f"{sweep_csv} contains no SM allocations")
    granularity = math.gcd(*resources)
    if granularity <= 0:
        raise ValueError(f"cannot infer SM granularity from {sweep_csv}")
    if device_counts:
        if len(device_counts) != 1:
            raise ValueError(f"{sweep_csv} reports multiple device SM counts")
        total_sms = device_counts.pop()
    else:
        total_sms = max(resources)
    if total_sms % granularity:
        raise ValueError(
            f"device SM count {total_sms} is not divisible by granularity {granularity}"
        )
    return total_sms, granularity


def write_gpu_profile(sweep_csv: Path, output_csv: Path,
                      mapping: dict[str, str] = GPU_NAME_MAPPING) -> dict:
    """Aggregate raw max timings into the profile format used by Table VI."""
    grouped, seeds = aggregate_sweep(sweep_csv, mapping)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("Operator", "Resources", "Time"))
        for op_name, graph_name in mapping.items():
            for (row_op_name, resources), value_ms in sorted(
                grouped.items(), key=lambda item: (item[0][0], item[0][1])
            ):
                if row_op_name != op_name:
                    continue
                writer.writerow((graph_name, resources, math.ceil(value_ms * 1000)))

    return {
        "source_rows": sum(1 for _ in grouped),
        "source_seed_count": len(seeds),
        "aggregation": "maximum kernel_time_max_ms across seeds",
        "unit_conversion": "milliseconds to integer microseconds, rounded up",
        "operator_mapping": mapping,
    }


def apply_multiai_cpu_profile(static_wcets: dict[str, int], overhead_csv: Path,
                              column: str) -> dict[str, int]:
    """Apply MultiAI overhead maxima to the CPU-side graph nodes."""
    nonzero = {name: value for name, value in static_wcets.items() if value != 0}
    if nonzero:
        raise ValueError(
            "The application DOT must be a structural graph with zero WCETs; "
            f"numerical CPU profiles are applied separately. Found: {nonzero}"
        )
    result = static_wcets.copy()

    # Validate the split Holoviz phase assignment. The operator-level value is
    # applied to sync-pre; sync-post remains zero in the structural graph.
    for op_name, (pre_node, post_node) in SYNC_CPU_MAPPINGS.items():
        if CPU_NAME_MAPPING.get(op_name) != pre_node:
            raise ValueError(
                f"{op_name} CPU overhead must map to sync-pre node "
                f"{pre_node}, not {CPU_NAME_MAPPING.get(op_name)!r}"
            )
        if pre_node not in result or post_node not in result:
            raise ValueError(
                f"Synchronous CPU mapping requires {pre_node} and {post_node}"
            )

    seen = set()
    required = {"op_name", column}
    with overhead_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or required - set(reader.fieldnames):
            missing = sorted(required - set(reader.fieldnames or []))
            raise ValueError(
                f"{overhead_csv} is missing required columns: {missing}"
            )
        for row in reader:
            op_name = row["op_name"].strip()
            graph_name = CPU_NAME_MAPPING.get(op_name)
            if graph_name is None:
                continue
            if graph_name in seen:
                raise ValueError(f"Duplicate CPU overhead row for {graph_name}")
            if graph_name not in result:
                raise ValueError(
                    f"CPU overhead maps to graph node absent from graph: {graph_name}"
                )
            result[graph_name] = math.ceil(float(row[column]) * 1000)
            seen.add(graph_name)

    missing = sorted(set(CPU_NAME_MAPPING.values()) - seen)
    if missing:
        raise ValueError(f"{overhead_csv} is missing CPU operators: {missing}")
    return result


def run_case(case_name: str, sweep_csv: Path, overhead_csv: Path,
             graph: Path, output_dir: Path, cpu_column: str,
             batch_size: int, progress_seconds: float,
             artifact_root: Path) -> dict:
    profile_csv = output_dir / f"{case_name}_gpu_profiles.csv"
    profile_metadata = write_gpu_profile(sweep_csv, profile_csv)
    total_sms, granularity = sweep_platform(sweep_csv)

    started = time.perf_counter()
    operators, expressions, graph_wcets = setup_environment(graph, profile_csv)
    static_wcets = apply_multiai_cpu_profile(
        graph_wcets, overhead_csv, cpu_column
    )
    evaluator = CompiledWcrtEvaluator.compile(
        expressions, static_wcets, [operator.name for operator in operators]
    )
    lookup = profile_lookup(operators, total_sms, granularity)
    setup_seconds = time.perf_counter() - started

    search = exhaustive_batched_minimum(
        evaluator.multiplicities,
        evaluator.static_costs,
        lookup,
        total_sms // granularity,
        batch_size,
        progress_seconds=progress_seconds,
    )
    allocation = [
        units * granularity
        for units in search.pop("best_partition_units")
    ]
    execution_times = [
        int(lookup[index, resources // granularity])
        for index, resources in enumerate(allocation)
    ]
    checked_wcrt = evaluator.evaluate_times(execution_times)
    if checked_wcrt != search["best_wcrt_us"]:
        raise AssertionError(
            f"Batched result {search['best_wcrt_us']} != direct {checked_wcrt}"
        )

    return {
        "case": case_name,
        "analysis": "exact exhaustive TG-DFS max-of-affine search",
        "proven_optimal": True,
        "sweep_input": display_path(sweep_csv, artifact_root),
        "derived_gpu_profile": display_path(profile_csv, artifact_root),
        "cpu_overhead_input": display_path(overhead_csv, artifact_root),
        "cpu_overhead_column": cpu_column,
        "total_sms": total_sms,
        "granularity": granularity,
        "operator_order": [operator.name for operator in operators],
        "partitioned_operator_count": len(operators),
        "tg_dfs_expression_count": len(expressions),
        "compiled_affine_rows": evaluator.row_count,
        "setup_seconds": setup_seconds,
        "best_partition": dict(zip(
            [operator.name for operator in operators], allocation
        )),
        "best_partition_list": allocation,
        "best_wcrt_ms": search["best_wcrt_us"] / 1000.0,
        "profile_metadata": profile_metadata,
        **search,
    }


# Serialized GPU-oblivious 2025 baseline


def write_full_gpu_baseline(sweep_csv: Path, output_csv: Path,
                            resources: int) -> dict:
    """Write a full-allocation GPU profile for serialized analysis."""
    grouped, seeds = aggregate_sweep(sweep_csv, FULL_GPU_NAME_MAPPING)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("Operator", "Resources", "Time"))
        writer.writerow(("GPU-VideoSource", resources, 0))
        for op_name, graph_name in FULL_GPU_NAME_MAPPING.items():
            value_ms = grouped[(op_name, resources)]
            writer.writerow((graph_name, resources, math.ceil(value_ms * 1000)))

    return {
        "source_seed_count": len(seeds),
        "resources": resources,
        "aggregation": (
            "maximum kernel_time_max_ms across seeds at "
            f"{resources} SMs"
        ),
        "unit_conversion": "milliseconds to integer microseconds, rounded up",
        "operator_mapping": FULL_GPU_NAME_MAPPING,
    }


def write_cpu_profile(graph: Path, overhead_csv: Path, output_csv: Path,
                      column: str) -> dict:
    """Write CPU profile rows from MultiAI overhead plus fixed graph-only nodes."""
    graph_wcets = response_time_analysis.extract_wcet(graph)
    updated = apply_multiai_cpu_profile(graph_wcets, overhead_csv, column)
    cpu_nodes = [name for name in graph_wcets if not name.startswith("GPU-")]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("Node", column))
        for node in cpu_nodes:
            writer.writerow((node, updated[node] / 1000.0))

    return {
        "column": column,
        "overhead_mapping": CPU_NAME_MAPPING,
        "unmeasured_nodes_preserved_from_graph": [
            node for node in cpu_nodes
            if node not in set(CPU_NAME_MAPPING.values())
        ],
    }


@dataclass(frozen=True)
class SerializedOperator:
    name: str
    cpu_time_us: int
    gpu_time_us: int

    @property
    def combined_time_us(self) -> int:
        return self.cpu_time_us + self.gpu_time_us


@dataclass(frozen=True)
class Baseline2025Result:
    response_time_us: int
    expression_count: int
    operators: list[SerializedOperator]
    expressions: list[str]


def _node_type(graph: nx.DiGraph, node: str) -> str:
    return str(graph.nodes[node].get("type", "")).strip('"')


def _syncpre_name(syncpost: str) -> str:
    return re.sub(r"(-?prime)$", "", syncpost)


def load_cpu_times(profile_csv: Path, column: str) -> dict[str, int]:
    times = {}
    with profile_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or {"Node", column} - set(reader.fieldnames):
            raise ValueError(f"{profile_csv} must contain Node and {column}")
        for row in reader:
            times[row["Node"].strip()] = math.ceil(float(row[column]) * 1000)
    return times


def load_full_gpu_times(profile_csv: Path,
                        resources: int) -> dict[str, int]:
    times = {}
    with profile_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Operator", "Resources", "Time"}
        if not reader.fieldnames or required - set(reader.fieldnames):
            raise ValueError(
                f"{profile_csv} must contain Operator, Resources, and Time"
            )
        for row in reader:
            if int(row["Resources"]) != resources:
                continue
            name = row["Operator"].strip()
            if name in times:
                raise ValueError(f"Duplicate {resources}-SM GPU time for {name}")
            times[name] = int(float(row["Time"]))
    if not times:
        raise ValueError(f"No {resources}-SM GPU measurements in {profile_csv}")
    return times


def build_original_operator_dag(application_graph: Path) -> nx.DiGraph:
    """Collapse GPU and sync-post helpers back into original operators."""
    graph = response_time_analysis.read_dot_file(application_graph)
    original_nodes = [
        node for node in graph.nodes
        if _node_type(graph, node) in {"async", "syncpre"}
    ]
    original_set = set(original_nodes)
    collapsed = nx.DiGraph()
    collapsed.add_nodes_from(original_nodes)

    def original_operator(node: str) -> str | None:
        node_type = _node_type(graph, node)
        if node_type in {"async", "syncpre"}:
            return node
        if node_type == "syncpost":
            return _syncpre_name(node)
        return None

    for source, target in graph.edges():
        source_operator = original_operator(source)
        target_operator = original_operator(target)
        if (source_operator in original_set and target_operator in original_set
                and source_operator != target_operator):
            collapsed.add_edge(source_operator, target_operator)

    if not nx.is_directed_acyclic_graph(collapsed):
        raise ValueError("Collapsed application graph is not acyclic")
    return collapsed


def build_serialized_operators(application_graph: Path,
                               cpu_profile: Path,
                               cpu_column: str,
                               full_gpu_profile: Path,
                               full_gpu_resources: int) -> list[SerializedOperator]:
    """Collapse the augmented DAG and serialize one topological operator order."""
    graph = response_time_analysis.read_dot_file(application_graph)
    collapsed = build_original_operator_dag(application_graph)
    original_nodes = list(collapsed.nodes)
    cpu_times = load_cpu_times(cpu_profile, cpu_column)
    gpu_times = load_full_gpu_times(full_gpu_profile, full_gpu_resources)
    order = list(nx.lexicographical_topological_sort(
        collapsed, key=original_nodes.index
    ))

    operators = []
    for name in order:
        if name not in cpu_times:
            raise ValueError(f"Missing CPU time for {name}")
        cpu_time = cpu_times[name]
        if _node_type(graph, name) == "syncpre":
            syncpost = name + "-prime"
            if syncpost not in cpu_times:
                raise ValueError(f"Missing sync-post CPU time for {name}")
            cpu_time += cpu_times[syncpost]

        gpu_name = "GPU-" + name
        if gpu_name not in gpu_times:
            raise ValueError(f"Missing full-GPU time for {gpu_name}")
        operators.append(SerializedOperator(
            name=name,
            cpu_time_us=cpu_time,
            gpu_time_us=gpu_times[gpu_name],
        ))
    return operators


def write_linear_graph(operators: list[SerializedOperator], output: Path):
    """Write the serialized graph consumed by 2025 TG-DFS.

    The direct source-to-sink edge induces a downstream condition from the
    sink in iteration i to the source in iteration i+1. Without it, the linear
    chain can still pipeline operators belonging to different iterations.
    """
    if len(operators) < 2:
        raise ValueError("The serialized baseline requires at least two operators")
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = ["digraph G {"]
    lines.extend(
        f"    {operator.name} [WCET={operator.combined_time_us}];"
        for operator in operators
    )
    lines.extend(
        f"    {source.name} -> {target.name};"
        for source, target in zip(operators, operators[1:])
    )
    lines.append(f"    {operators[0].name} -> {operators[-1].name};")
    lines.append("}")
    output.write_text("\n".join(lines) + "\n")


def run_2025_tg_dfs(graph: Path,
                    operators: list[SerializedOperator]) -> Baseline2025Result:
    """Execute the bundled 2025 TG-DFS implementation."""
    expressions = legacy_2025.run_algorithm(str(graph), 1)
    wcets = legacy_2025.extract_wcet(str(graph))
    response_time = legacy_2025.compute_max(expressions, wcets)
    return Baseline2025Result(
        response_time_us=response_time,
        expression_count=len(expressions),
        operators=operators,
        expressions=expressions,
    )


# Table VII rendering and experiment entry point


def _paper_ms(value: float) -> str:
    """Format milliseconds with the paper's conventional half-up rounding."""
    return str(Decimal(str(value)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    ))


def write_latex_table(analytical: list[dict], output: Path,
                      measured: list[dict] | None = None) -> None:
    """Render Table VII in the same row order and precision as the paper."""
    labels = {
        "reference max, isolated GPU times":
            ("(iii)", "Independent", "Isolated", "GPU-aware WCRT"),
        "lockstep max, isolated GPU times":
            ("(iv)", "Concurrent", "Isolated", "GPU-aware WCRT"),
        "lockstep max, isolated GPU times, old 2025 analysis":
            ("(v)", "Concurrent", "Isolated", "2025 WCRT"),
        "lockstep max, memory contention GPU times":
            ("(vi)", "Concurrent", "Contended", "GPU-aware WCRT"),
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Analytical and profiled response times.}",
        r"\label{tab:wcrt-summary}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}c|llll@{}}",
        r"\toprule",
        r"\textbf{ID} & \textbf{CPU profiling} & \textbf{GPU profiling} & \textbf{Result} & \textbf{Time (ms)} \\",
        r"\midrule",
    ]
    measured_labels = {
        "measured maximum E2E without GC": ("(i)", "Measured E2E, no GC"),
        "measured maximum E2E with GC": ("(ii)", "Measured E2E, GC"),
    }
    for row in measured or []:
        identifier, result = measured_labels[row["label"]]
        lines.append(
            f"{identifier} & -- & -- & {result} & {row['value_ms']:.2f} \\\\"
        )
    if measured:
        lines.append(r"\midrule")
    for row in analytical:
        identifier, cpu, gpu, method = labels[row["label"]]
        lines.append(
            f"{identifier} & {cpu} & {gpu} & {method} & "
            f"{_paper_ms(row['wcrt_ms'])} \\\\"
        )
        if row["label"].endswith("old 2025 analysis"):
            lines.append(r"\midrule")
    lines.extend((
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ))
    output.write_text("\n".join(lines))


def write_summary_csv(analytical: list[dict], measured: list[dict],
                      output: Path) -> None:
    """Write analytical and measured Table VII rows in one typed CSV."""
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow((
            "category", "label", "cpu_column", "analysis", "wcrt_ms",
            "measured_e2e_ms", "partition", "proven_optimal",
            "full_gpu_resources", "validation_set", "config", "seeds",
            "notes",
        ))
        for row in measured:
            writer.writerow((
                "measured", row["label"], "", "", "", row["value_ms"],
                "", "", "", row["validation_set"], row["config"],
                row["seeds"], row["aggregation"],
            ))
        for row in analytical:
            writer.writerow((
                "analytical", row["label"], row.get("cpu_column", ""),
                row["analysis"], row.get("wcrt_ms", ""), "",
                row.get("partition", ""), row.get("proven_optimal", ""),
                row.get("full_gpu_resources", ""), "", "", "",
                row.get("notes", ""),
            ))


def largest_measured_resources(sweep_csv: Path) -> int:
    """Return the largest measured allocation in a sweep."""
    grouped, _ = aggregate_sweep(sweep_csv, FULL_GPU_NAME_MAPPING)
    return max(resources for _, resources in grouped)


def legacy_isolated_result(graph: Path, overhead: Path,
                           isolated_sweep: Path, output: Path,
                           artifact_root: Path) -> dict:
    resources = largest_measured_resources(isolated_sweep)
    cpu_profile = output / "lockstep_cpu_execution_profiles.csv"
    full_gpu_profile = output / "isolated_full_gpu_profiles.csv"
    write_cpu_profile(graph, overhead, cpu_profile, "lockstep_max_ms")
    baseline_metadata = write_full_gpu_baseline(
        isolated_sweep, full_gpu_profile, resources
    )
    operators = build_serialized_operators(
        graph, cpu_profile, "lockstep_max_ms", full_gpu_profile, resources
    )
    baseline_graph = output / "application_2025_isolated_serialized.dot"
    write_linear_graph(operators, baseline_graph)
    started = time.perf_counter()
    result = run_2025_tg_dfs(baseline_graph, operators)
    return {
        "label": "lockstep max, isolated GPU times, old 2025 analysis",
        "cpu_column": "lockstep_max_ms",
        "gpu_profile": display_path(full_gpu_profile, artifact_root),
        "analysis": "bundled legacy 2025 serialized TG-DFS",
        "wcrt_ms": result.response_time_us / 1000.0,
        "partition": None,
        "proven_optimal": True,
        "runtime_seconds": time.perf_counter() - started,
        "full_gpu_resources": resources,
        "operator_order": [operator.name for operator in operators],
        "operator_times": [
            {
                "name": operator.name,
                "cpu_time_us": operator.cpu_time_us,
                "gpu_time_us": operator.gpu_time_us,
                "combined_time_us": operator.combined_time_us,
            }
            for operator in operators
        ],
        "tg_dfs_expression_count": result.expression_count,
        "baseline_profile_metadata": baseline_metadata,
        "generated_graph": display_path(baseline_graph, artifact_root),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    artifact_root = Path(__file__).resolve().parents[3]
    inputs = artifact_root / "results" / "csv"

    parser = argparse.ArgumentParser(
        description=(
            "Generate Table VII analytical rows and, when supplied, "
            "raw-derived measured E2E rows."
        )
    )
    parser.add_argument(
        "--isolated-sweep", type=Path,
        default=inputs / "submitted_isolated_sweep_per_op_9ops.csv",
    )
    parser.add_argument(
        "--memory-sweep", type=Path,
        default=inputs / "memory_contention_per_op.csv",
    )
    parser.add_argument(
        "--overhead", type=Path,
        default=inputs / "multiai_overhead_per_op.csv",
    )
    parser.add_argument(
        "--graph", type=Path, default=artifact_root / "src" / "analysis" / "application.dot"
    )
    parser.add_argument(
        "--validation", type=Path,
        default=inputs / "final_validation.csv",
        help=(
            "combined no-GC/RTA-selected-GC raw-derived final_validation.csv; "
            "omit only for analytical-only generation"
        ),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/saved/tables/table_7")
    )
    parser.add_argument("--progress-seconds", type=float, default=15.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    artifact_root = Path(__file__).resolve().parents[3]
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    overhead_audit = audit_cpu_input(
        args.overhead, artifact_root
    )
    print(f"CPU provenance: {overhead_audit['message']}", file=sys.stderr)
    measured = (
        load_measured_e2e(args.validation, artifact_root)
        if args.validation is not None else []
    )

    isolated_reference = run_case(
        "isolated_reference_max",
        args.isolated_sweep,
        args.overhead,
        args.graph,
        args.output,
        "reference_max_ms",
        250_000,
        args.progress_seconds,
        artifact_root,
    )
    isolated_lockstep = run_case(
        "isolated_lockstep_max",
        args.isolated_sweep,
        args.overhead,
        args.graph,
        args.output,
        "lockstep_max_ms",
        250_000,
        args.progress_seconds,
        artifact_root,
    )
    memory_lockstep = run_case(
        "memory_contention_lockstep_max",
        args.memory_sweep,
        args.overhead,
        args.graph,
        args.output,
        "lockstep_max_ms",
        250_000,
        args.progress_seconds,
        artifact_root,
    )
    platforms = {
        (case["total_sms"], case["granularity"])
        for case in (isolated_reference, isolated_lockstep, memory_lockstep)
    }
    if len(platforms) != 1:
        raise ValueError(f"GPU sweep platform metadata disagree: {sorted(platforms)}")
    total_sms, granularity = platforms.pop()
    (args.output / "platform.json").write_text(
        json.dumps(
            {"schema": 1, "total_sms": total_sms, "granularity": granularity},
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

    analytical = [
        {
            "label": "reference max, isolated GPU times",
            "cpu_column": isolated_reference["cpu_overhead_column"],
            "gpu_profile": isolated_reference["derived_gpu_profile"],
            "analysis": isolated_reference["analysis"],
            "wcrt_ms": isolated_reference["best_wcrt_ms"],
            "partition": isolated_reference["best_partition_list"],
            "proven_optimal": isolated_reference["proven_optimal"],
            "runtime_seconds": isolated_reference["search_seconds"],
        },
        {
            "label": "lockstep max, isolated GPU times",
            "cpu_column": isolated_lockstep["cpu_overhead_column"],
            "gpu_profile": isolated_lockstep["derived_gpu_profile"],
            "analysis": isolated_lockstep["analysis"],
            "wcrt_ms": isolated_lockstep["best_wcrt_ms"],
            "partition": isolated_lockstep["best_partition_list"],
            "proven_optimal": isolated_lockstep["proven_optimal"],
            "runtime_seconds": isolated_lockstep["search_seconds"],
        },
    ]
    analytical.append(legacy_isolated_result(
        args.graph,
        args.overhead,
        args.isolated_sweep,
        args.output,
        artifact_root,
    ))
    analytical.append({
        "label": "lockstep max, memory contention GPU times",
        "cpu_column": memory_lockstep["cpu_overhead_column"],
        "gpu_profile": memory_lockstep["derived_gpu_profile"],
        "analysis": memory_lockstep["analysis"],
        "wcrt_ms": memory_lockstep["best_wcrt_ms"],
        "partition": memory_lockstep["best_partition_list"],
        "proven_optimal": memory_lockstep["proven_optimal"],
        "runtime_seconds": memory_lockstep["search_seconds"],
    })

    report = {
        "table": "VII",
        "platform": {"total_sms": total_sms, "granularity": granularity},
        "inputs": {
            "isolated_sweep": display_path(args.isolated_sweep, artifact_root),
            "memory_sweep": display_path(args.memory_sweep, artifact_root),
            "overhead": display_path(args.overhead, artifact_root),
            "graph": display_path(args.graph, artifact_root),
            "validation": (
                display_path(args.validation, artifact_root)
                if args.validation is not None else None
            ),
        },
        "analytical_rows": analytical,
        "measured_rows": measured,
        "notes": [
            "Analytical GPU-aware rows use exhaustive TG-DFS partition search.",
            "The legacy isolated-GPU row uses the largest measured allocation "
            "in the isolated sweep as its serialized full-GPU resource count.",
            (
                "Measured E2E rows are maxima across per-seed e2e_max_ms "
                "values in the raw-derived validation input."
                if measured else
                "No validation CSV was supplied; measured E2E rows were omitted."
            ),
        ],
    }

    json_path = args.output / "table_7.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    csv_path = args.output / "table_7.csv"
    write_summary_csv(analytical, measured, csv_path)

    write_latex_table(
        analytical, args.output / "table_7.tex", measured
    )

    for row in analytical:
        print(
            f"{row['label']}: {row.get('wcrt_ms', float('nan')):.3f} ms"
        )
    for row in measured:
        print(f"{row['label']}: {row['value_ms']:.6f} ms")
    print(f"Results written to {json_path.resolve()}")


if __name__ == "__main__":
    main()
