#!/usr/bin/env python3
"""Regenerate the paper's memory-contention Table VI."""

import argparse
import csv
import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from partition_search import (
    CompiledWcrtEvaluator,
    apply_cpu_profile,
    exhaustive_batched_minimum,
    profile_lookup,
    run_partition_search,
    setup_environment,
)


CPU_COLUMN = "lockstep_max_ms"
DEFAULT_BATCH_SIZE = 250_000

PAPER_SEARCHES = tuple(
    (depth, g_start)
    for depth in (100, 1_000, 10_000)
    for g_start in (8, 4, 2)
)

def balanced_partition(total_sms: int, granularity: int,
                       operator_count: int) -> list[int]:
    """Distribute usable SMs evenly in operator order."""
    units, remainder = divmod(total_sms // granularity, operator_count)
    return [
        (units + (index < remainder)) * granularity
        for index in range(operator_count)
    ]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_report(graph: Path, gpu_profile: Path, cpu_profile: Path,
                    total_sms: int, granularity: int,
                    batch_size: int = DEFAULT_BATCH_SIZE,
                    progress_seconds: float = 15.0) -> dict:
    """Run the paper's nine heuristic searches and exhaustive reference."""
    operators, expressions, graph_wcets = setup_environment(graph, gpu_profile)
    static_wcets = apply_cpu_profile(graph_wcets, cpu_profile, CPU_COLUMN)
    operator_names = [operator.name for operator in operators]
    evaluator = CompiledWcrtEvaluator.compile(
        expressions, static_wcets, operator_names
    )

    rows = []
    for depth, g_start in PAPER_SEARCHES:
        statistics = {}
        elapsed, partition, wcrt_ms = run_partition_search(
            operators=operators,
            expressions=expressions,
            static_wcets=static_wcets,
            p_initial=balanced_partition(
                total_sms, g_start, len(operators)
            ),
            g_start=g_start,
            g_target=granularity,
            depth=depth,
            total_sms=total_sms,
            csv_filename=None,
            statistics=statistics,
        )
        rows.append({
            "search": "Algorithm 1",
            "depth": depth,
            "g_start": g_start,
            "evaluations": statistics["unique_partitions"],
            "wcrt_ms": wcrt_ms,
            "runtime_seconds": elapsed,
            "best_partition": partition,
            "proven_optimal": False,
        })

    lookup = profile_lookup(operators, total_sms, granularity)
    exhaustive = exhaustive_batched_minimum(
        evaluator.multiplicities,
        evaluator.static_costs,
        lookup,
        total_sms // granularity,
        batch_size,
        progress_seconds=progress_seconds,
    )
    allocation = [
        units * granularity
        for units in exhaustive["best_partition_units"]
    ]
    execution_times = [
        int(lookup[index, resources // granularity])
        for index, resources in enumerate(allocation)
    ]
    checked_wcrt = evaluator.evaluate_times(execution_times)
    if checked_wcrt != exhaustive["best_wcrt_us"]:
        raise AssertionError(
            f"Exhaustive result {exhaustive['best_wcrt_us']} != direct "
            f"evaluation {checked_wcrt}"
        )
    rows.append({
        "search": "Exhaustive",
        "depth": None,
        "g_start": None,
        "evaluations": exhaustive["partitions_evaluated"],
        "wcrt_ms": exhaustive["best_wcrt_us"] / 1000.0,
        "runtime_seconds": exhaustive["search_seconds"],
        "best_partition": allocation,
        "proven_optimal": exhaustive["exhaustive"],
    })
    return {
        "table": "VI",
        "case": "memory contention",
        "inputs_sha256": {
            "application_graph": _file_sha256(graph),
            "gpu_profile": _file_sha256(gpu_profile),
            "cpu_profile": _file_sha256(cpu_profile),
        },
        "cpu_profile_column": CPU_COLUMN,
        "total_sms": total_sms,
        "granularity": granularity,
        "operator_order": operator_names,
        "tg_dfs_expression_count": len(expressions),
        "compiled_affine_rows": evaluator.row_count,
        "batch_size": batch_size,
        "runtime_source": "Measured during this analysis run.",
        "rows": rows,
    }


def _write_csv(report: dict, output: Path) -> None:
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow((
            "search", "depth", "g_start", "evaluations", "wcrt_ms",
            "runtime_seconds", "best_partition", "proven_optimal",
        ))
        for row in report["rows"]:
            writer.writerow((
                row["search"],
                "" if row["depth"] is None else row["depth"],
                "" if row["g_start"] is None else row["g_start"],
                row["evaluations"],
                f"{row['wcrt_ms']:.3f}",
                f"{row['runtime_seconds']:.2f}",
                " ".join(map(str, row["best_partition"])),
                str(row["proven_optimal"]).lower(),
            ))


def _latex_integer(value: int) -> str:
    return f"{value:,}".replace(",", "{,}")


def _paper_ms(value: float) -> str:
    """Format milliseconds with the paper's conventional half-up rounding."""
    return str(Decimal(str(value)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    ))


def _write_tex(report: dict, output: Path) -> None:
    best_wcrt = min(row["wcrt_ms"] for row in report["rows"])
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Partition-search runtime and WCRT.}",
        r"\label{tab:analysis-runtime}",
        r"\begin{tabular}{@{}rrrr@{}}",
        r"\toprule",
        r"$d$ & $g_{\mathit{start}}$ & $r^*$ (ms) & \textbf{Runtime (s)} \\",
        r"\midrule",
    ]
    for index, row in enumerate(report["rows"]):
        if index in (3, 6, 9):
            lines.append(r"\midrule")
        depth = "" if row["depth"] is None else _latex_integer(row["depth"])
        g_start = "" if row["g_start"] is None else str(row["g_start"])
        wcrt = _paper_ms(row["wcrt_ms"])
        if row["wcrt_ms"] == best_wcrt:
            wcrt = rf"\textbf{{{wcrt}}}"
        if row["search"] == "Exhaustive":
            lines.append(
                rf"\multicolumn{{2}}{{c}}{{Exhaustive}} & {wcrt} & "
                f"{row['runtime_seconds']:.2f} \\\\"
            )
        else:
            lines.append(
                f"{depth} & {g_start} & {wcrt} & "
                f"{row['runtime_seconds']:.2f} \\\\"
            )
    lines.extend((
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ))
    output.write_text("\n".join(lines), encoding="utf-8")


def _write_exhaustive_json(report: dict, output: Path) -> None:
    row = report["rows"][-1]
    exhaustive = {
        "method": "exhaustive_batched_matrix_search",
        "cpu_profile": report["cpu_profile_column"],
        "total_sms": report["total_sms"],
        "granularity": report["granularity"],
        "operator_order": report["operator_order"],
        "tg_dfs_expression_count": report["tg_dfs_expression_count"],
        "compiled_affine_rows": report["compiled_affine_rows"],
        "best_partition": row["best_partition"],
        "best_wcrt_ms": row["wcrt_ms"],
        "full_partition_count": row["evaluations"],
        "partitions_evaluated": row["evaluations"],
        "exhaustive": row["proven_optimal"],
        "search_seconds": row["runtime_seconds"],
        "runtime_source": report["runtime_source"],
        "batch_size": report["batch_size"],
    }
    output.write_text(
        json.dumps(exhaustive, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_outputs(report: dict, output: Path) -> None:
    """Write stable CSV, JSON, TeX, and legacy exhaustive JSON outputs."""
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(report, output / "table_6.csv")
    (output / "table_6.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_tex(report, output / "table_6.tex")
    _write_exhaustive_json(report, output / "exhaustive.json")


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--graph", type=Path, default=root / "src" / "analysis" / "application.dot"
    )
    parser.add_argument(
        "--gpu-profile", type=Path,
        default=(
            root / "results" / "saved" / "tables" / "table_7" /
            "memory_contention_lockstep_max_gpu_profiles.csv"
        ),
    )
    parser.add_argument(
        "--cpu-profile", type=Path,
        default=(
            root / "results" / "saved" / "tables" / "table_7" /
            "lockstep_cpu_execution_profiles.csv"
        ),
    )
    parser.add_argument(
        "--output", type=Path,
        default=root / "results" / "saved" / "tables" / "table_6"
    )
    parser.add_argument(
        "--platform", type=Path,
        help="Table VII platform.json describing total SMs and granularity",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--progress-seconds", type=float, default=15.0)
    args = parser.parse_args()

    platform_path = args.platform or args.gpu_profile.parent / "platform.json"
    for path in (args.graph, args.gpu_profile, args.cpu_profile, platform_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    platform = json.loads(platform_path.read_text(encoding="utf-8"))
    total_sms = int(platform["total_sms"])
    granularity = int(platform["granularity"])
    if platform.get("schema") != 1 or total_sms <= 0 or granularity <= 0:
        raise ValueError(f"invalid platform metadata: {platform_path}")
    report = generate_report(
        args.graph,
        args.gpu_profile,
        args.cpu_profile,
        total_sms,
        granularity,
        batch_size=args.batch_size,
        progress_seconds=args.progress_seconds,
    )
    write_outputs(report, args.output)
    for row in report["rows"]:
        print(
            f"{row['search']}: {row['evaluations']:,} evaluations, "
            f"{row['wcrt_ms']:.3f} ms"
        )
    print(f"Results written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
