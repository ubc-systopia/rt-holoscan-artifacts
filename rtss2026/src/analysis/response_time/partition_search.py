#!/usr/bin/env python3
"""Shared GPU partition search used by the Table VI and VII experiments."""

import csv
import heapq
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange

import response_time_analysis


# Execution-time profiles

@dataclass(frozen=True)
class Operator:
    """One partitioned GPU operator and its SM-count-to-WCET mapping."""

    name: str
    execution_times: dict[int, float]

    def get_execution_time(self, resources: int) -> float:
        return self.execution_times.get(resources, float("inf"))


def gpu_operator_names(application_graph: Path) -> list[str]:
    """Return GPU node names, in graph order, from the raw DOT application graph."""
    names = []
    for line in application_graph.read_text().splitlines():
        if "type=GPU" not in line:
            continue
        match = re.match(r'^\s*"?([\w-]+)"?\s*\[', line)
        if match:
            names.append(match.group(1))
    if not names:
        raise ValueError(f"No GPU nodes found in {application_graph}")
    return names


def load_gpu_execution_profiles(profile_csv: Path,
                                graph_gpu_operators: list[str]) -> list[Operator]:
    """Load `Operator,Resources,Time` rows for GPU nodes present in the graph.

    The CSV is authoritative: graph GPU nodes without rows are intentionally not
    partitioned, and CSV rows for nodes absent from the graph are rejected.
    """
    profiles: dict[str, dict[int, float]] = {}
    with profile_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Operator", "Resources", "Time"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Profile CSV must have Operator,Resources,Time columns")
        for row in reader:
            name = row["Operator"].strip()
            if name not in graph_gpu_operators:
                raise ValueError(f"Profile contains GPU operator absent from graph: {name}")
            resources = int(row["Resources"])
            if resources <= 0:
                raise ValueError(f"Profile has non-positive SM allocation for {name}")
            profiles.setdefault(name, {})[resources] = float(row["Time"])

    if not profiles:
        raise ValueError("Profile CSV contains no GPU execution-time rows")
    return [Operator(name, profiles[name]) for name in graph_gpu_operators if name in profiles]


# Compiled WCRT evaluator


def expression_multiplicities(expression: str) -> Counter[str]:
    """Return the counted WCET multiplicity of each node in an expression."""
    terms = expression.split("+")
    counted_terms = terms[:-1]
    if not terms[-1].endswith("!"):
        counted_terms.append(terms[-1])
    return Counter(term.split("_", 1)[0] for term in counted_terms)


@dataclass(frozen=True)
class CompiledWcrtEvaluator:
    """Vectorized max-of-affine-functions representation of TG-DFS."""

    operator_names: tuple[str, ...]
    multiplicities: np.ndarray
    static_costs: np.ndarray
    expression_count: int

    @property
    def row_count(self) -> int:
        return len(self.static_costs)

    @classmethod
    def compile(cls, expressions: list[str], static_wcets: dict[str, int],
                operator_names: list[str]) -> "CompiledWcrtEvaluator":
        partitioned = set(operator_names)
        known = set(static_wcets) | partitioned
        compiled: dict[tuple[int, ...], int] = {}
        for expression in expressions:
            counts = expression_multiplicities(expression)
            unknown = set(counts) - known
            if unknown:
                raise KeyError(
                    f"Expression references nodes without WCETs: {sorted(unknown)}"
                )
            coefficients = tuple(counts[name] for name in operator_names)
            static_cost = sum(
                count * static_wcets[name]
                for name, count in counts.items()
                if name not in partitioned
            )
            previous = compiled.get(coefficients)
            if previous is None or static_cost > previous:
                compiled[coefficients] = static_cost
        if not compiled:
            raise ValueError("Cannot compile an empty TG-DFS expression set")
        return cls(
            operator_names=tuple(operator_names),
            multiplicities=np.asarray(list(compiled), dtype=np.int64),
            static_costs=np.asarray(list(compiled.values()), dtype=np.int64),
            expression_count=len(expressions),
        )

    def evaluate_times(self, execution_times) -> int:
        times = np.asarray(execution_times, dtype=np.int64)
        if times.shape != (len(self.operator_names),):
            raise ValueError(
                f"Expected {len(self.operator_names)} execution times, got {times.shape}"
            )
        return int(np.max(self.static_costs + self.multiplicities @ times))


# Algorithm 1: coarse-to-fine search


def closest_partitions(partition: list[int], granularity: int,
                       depth: int) -> list[tuple[float, list[int]]]:
    """Return up to `depth` positive, granularity-aligned partitions nearest to p."""
    operator_count = len(partition)
    total_resources = sum(partition)
    if total_resources % granularity:
        raise ValueError("Partition sum must be divisible by granularity")

    # Re-express the allocation in units of `granularity`, preserving positivity.
    total_units = total_resources // granularity - operator_count
    scaled = [value / granularity - 1 for value in partition]
    floors = [int(value // 1) for value in scaled]
    remainder = total_units - sum(floors)
    fractions = ((scaled[i] - floors[i], i) for i in range(operator_count))
    for _, index in sorted(fractions, reverse=True)[:remainder]:
        floors[index] += 1
    initial = tuple(value + 1 for value in floors)
    target = [value / granularity for value in partition]

    def squared_distance(candidate: tuple[int, ...]) -> float:
        return sum((target[i] - candidate[i]) ** 2 for i in range(operator_count))

    queue = [(squared_distance(initial), initial)]
    visited = {initial}
    candidates = []
    while queue and len(candidates) < depth:
        distance, candidate = heapq.heappop(queue)
        candidates.append((distance, [units * granularity for units in candidate]))
        for recipient in range(operator_count):
            for donor in range(operator_count):
                if recipient == donor or candidate[donor] == 1:
                    continue
                neighbor = list(candidate)
                neighbor[recipient] += 1
                neighbor[donor] -= 1
                neighbor = tuple(neighbor)
                if neighbor not in visited:
                    visited.add(neighbor)
                    heapq.heappush(queue, (squared_distance(neighbor), neighbor))
    return candidates


def run_partition_search(operators: list[Operator], expressions,
                         static_wcets: dict[str, int], p_initial: list[int],
                         g_start: int, g_target: int, depth: int,
                         total_sms: int, csv_filename: Path | None,
                         statistics: dict | None = None):
    """Evaluate Algorithm 1 and return runtime, best partition, and WCRT in ms."""
    start_time = time.perf_counter()
    best_wcrt = float("inf")
    best_partition = list(p_initial)
    granularity = g_start
    partition_cache = {}
    candidate_evaluations = 0
    refinement_rounds = 0
    evaluator = CompiledWcrtEvaluator.compile(
        expressions,
        static_wcets,
        [operator.name for operator in operators],
    )

    log_stream = None
    log_writer = None
    if csv_filename is not None:
        log_stream = csv_filename.open("w", newline="")
        log_writer = csv.writer(log_stream)
        log_writer.writerow(("Iteration-G", "Distance", "Partition", "WCRT (ms)"))

    while granularity >= g_target:
        refinement_rounds += 1
        improved = False
        for distance, partition in closest_partitions(best_partition, granularity, depth):
            candidate_evaluations += 1
            partition_key = tuple(partition)
            if partition_key in partition_cache:
                wcrt = partition_cache[partition_key]
            else:
                execution_times = [
                    operator.get_execution_time(resources)
                    for operator, resources in zip(operators, partition)
                ]
                if any(value == float("inf") for value in execution_times):
                    wcrt = float("inf")
                else:
                    wcrt = evaluator.evaluate_times(execution_times)
                partition_cache[partition_key] = wcrt
            if log_writer is not None:
                log_writer.writerow(
                    (granularity, distance, partition, wcrt / 1000.0)
                )
            # Algorithm 1 updates only for a strictly lower WCRT.
            if wcrt < best_wcrt:
                best_wcrt = wcrt
                best_partition = partition
                improved = True

        if not improved:
            granularity //= 2
            # The paper's 142-SM case is not divisible by every coarse
            # granularity. Preserve the existing implementation's top-up rule.
            if granularity >= g_target:
                usable_total = (total_sms // granularity) * granularity
                extra = usable_total - sum(best_partition)
                if extra > 0:
                    largest = max(range(len(best_partition)), key=best_partition.__getitem__)
                    best_partition[largest] += extra

    if log_stream is not None:
        log_stream.close()
    if statistics is not None:
        statistics.update({
            "candidate_evaluations": candidate_evaluations,
            "unique_partitions": len(partition_cache),
            "feasible_unique_partitions": sum(
                value != float("inf") for value in partition_cache.values()
            ),
            "refinement_rounds": refinement_rounds,
        })
    return time.perf_counter() - start_time, best_partition, best_wcrt / 1000.0


def setup_environment(dot_file: Path, profile_csv: Path):
    """Create exactly the Algorithm 1 inputs from the two raw input files."""
    graph_operators = gpu_operator_names(dot_file)
    operators = load_gpu_execution_profiles(profile_csv, graph_operators)
    expressions = response_time_analysis.run_algorithm(dot_file)
    static_wcets = response_time_analysis.extract_wcet(dot_file)
    partitioned = {operator.name for operator in operators}
    for name in graph_operators:
        if name not in partitioned:
            static_wcets[name] = 0
    return operators, expressions, static_wcets


# Exhaustive reference search


def apply_cpu_profile(static_wcets: dict[str, int], profile_csv: Path,
                      column: str) -> dict[str, int]:
    """Replace graph CPU WCETs with one measured CPU-profile column."""
    result = static_wcets.copy()
    with profile_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or {"Node", column} - set(reader.fieldnames):
            raise ValueError(f"{profile_csv} must contain Node and {column}")
        for row in reader:
            node = row["Node"].strip()
            if node not in result:
                raise ValueError(f"CPU profile node is absent from graph: {node}")
            result[node] = math.ceil(float(row[column]) * 1000)
    return result


def binomial_table(n: int, k: int) -> np.ndarray:
    """Return C(i, j) for 0 <= i <= n and 0 <= j <= k."""
    table = np.zeros((n + 1, k + 1), dtype=np.int64)
    table[:, 0] = 1
    for i in range(1, n + 1):
        for j in range(1, min(i, k) + 1):
            table[i, j] = table[i - 1, j - 1] + table[i - 1, j]
    return table


@njit(parallel=True, cache=True)
def compositions_from_colex_ranks(start_rank: int, count: int,
                                  total_units: int, part_count: int,
                                  combinations: np.ndarray) -> np.ndarray:
    """Unrank consecutive separator combinations into positive compositions."""
    separator_count = part_count - 1
    separator_positions = total_units - 1
    units = np.empty((count, part_count), dtype=np.int16)

    for batch_index in prange(count):
        residual = start_rank + batch_index
        separators = np.empty(separator_count, dtype=np.int16)
        high = separator_positions - 1

        # Combinatorial-number-system (colex) unranking.  A chosen value c
        # denotes separator position c + 1 in the range [1, total_units - 1].
        for order in range(separator_count, 0, -1):
            low = order - 1
            upper = high
            chosen = low
            while low <= upper:
                middle = (low + upper) // 2
                if combinations[middle, order] <= residual:
                    chosen = middle
                    low = middle + 1
                else:
                    upper = middle - 1
            separators[order - 1] = chosen + 1
            residual -= combinations[chosen, order]
            high = chosen - 1

        previous = 0
        for index in range(separator_count):
            separator = separators[index]
            units[batch_index, index] = separator - previous
            previous = separator
        units[batch_index, part_count - 1] = total_units - previous

    return units


def profile_lookup(operators, total_sms: int,
                   granularity: int) -> np.ndarray:
    """Build operator-by-allocation-unit execution-time lookup table."""
    total_units = total_sms // granularity
    lookup = np.full((len(operators), total_units + 1), -1, dtype=np.int64)
    for operator_index, operator in enumerate(operators):
        for units in range(1, total_units + 1):
            resources = units * granularity
            execution_time = operator.execution_times.get(resources)
            if execution_time is not None:
                lookup[operator_index, units] = int(execution_time)
    return lookup


def exhaustive_batched_minimum(multiplicities: np.ndarray,
                               static_costs: np.ndarray,
                               execution_time_lookup: np.ndarray,
                               total_units: int,
                               batch_size: int,
                               max_partitions: int | None = None,
                               progress_seconds: float = 10.0) -> dict:
    """Evaluate every requested composition and return the minimum WCRT."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    operator_count = execution_time_lookup.shape[0]
    if multiplicities.shape[1] != operator_count:
        raise ValueError("multiplicity and execution-time operator counts differ")
    separator_count = operator_count - 1
    if np.any(multiplicities < 0) or np.any(static_costs < 0):
        raise ValueError("TG-DFS affine model must have nonnegative costs")
    partition_count = math.comb(total_units - 1, separator_count)
    requested_count = partition_count
    if max_partitions is not None:
        if max_partitions <= 0:
            raise ValueError("max_partitions must be positive")
        requested_count = min(partition_count, max_partitions)

    combinations = binomial_table(total_units - 1, separator_count)
    if combinations[total_units - 1, separator_count] != partition_count:
        raise AssertionError("binomial table does not match partition count")

    # All inputs are integer microseconds.  Float64 GEMM is exact for integer
    # sums below 2^53 and is substantially faster than NumPy integer matmul.
    maximum_times = np.max(execution_time_lookup[:, 1:], axis=1)
    if np.any(maximum_times < 0):
        raise ValueError("execution-time lookup has an operator with no profile")
    maximum_possible = np.max(
        static_costs + multiplicities @ maximum_times
    )
    if maximum_possible >= 2 ** 53:
        raise ValueError("WCRT values are too large for exact float64 GEMM")
    coefficients = np.ascontiguousarray(multiplicities, dtype=np.float64)
    offsets = np.ascontiguousarray(static_costs, dtype=np.float64)

    # Compile the Numba unranking kernel before starting the search timer.
    compositions_from_colex_ranks(
        0, min(8, requested_count), total_units, operator_count, combinations
    )

    best_wcrt = math.inf
    best_units = None
    evaluated = 0
    started = time.perf_counter()
    last_progress = started

    while evaluated < requested_count:
        count = min(batch_size, requested_count - evaluated)
        units = compositions_from_colex_ranks(
            evaluated, count, total_units, operator_count, combinations
        )
        if np.any(units <= 0) or np.any(np.sum(units, axis=1) != total_units):
            raise AssertionError("composition unranking produced an invalid partition")

        execution_times = np.empty((operator_count, count), dtype=np.float64)
        for operator_index in range(operator_count):
            selected = execution_time_lookup[
                operator_index, units[:, operator_index]
            ]
            if np.any(selected < 0):
                raise ValueError("GPU profile does not cover an enumerated allocation")
            execution_times[operator_index] = selected

        path_values = coefficients @ execution_times
        path_values += offsets[:, None]
        batch_wcrts = np.max(path_values, axis=0)
        batch_index = int(np.argmin(batch_wcrts))
        batch_best = float(batch_wcrts[batch_index])
        if not batch_best.is_integer():
            raise AssertionError("float64 matrix evaluation lost integer exactness")
        if batch_best < best_wcrt:
            best_wcrt = batch_best
            best_units = units[batch_index].astype(np.int64).copy()

        evaluated += count
        now = time.perf_counter()
        if progress_seconds > 0 and (
                now - last_progress >= progress_seconds
                or evaluated == requested_count):
            elapsed = now - started
            print(
                f"Evaluated {evaluated:,} / {requested_count:,} partitions "
                f"({evaluated / elapsed:,.0f}/s); "
                f"best {best_wcrt / 1000.0:.3f} ms",
                flush=True,
            )
            last_progress = now

    elapsed = time.perf_counter() - started
    if best_units is None:
        raise AssertionError("no partition was evaluated")
    return {
        "full_partition_count": partition_count,
        "partitions_evaluated": evaluated,
        "exhaustive": evaluated == partition_count,
        "best_wcrt_us": int(best_wcrt),
        "best_partition_units": best_units.tolist(),
        "search_seconds": elapsed,
        "partitions_per_second": evaluated / elapsed,
        "batch_size": batch_size,
    }
