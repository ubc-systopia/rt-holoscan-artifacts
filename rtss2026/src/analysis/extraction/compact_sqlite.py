#!/usr/bin/env python3
"""Build the compact Nsight SQLite dataset shipped with the artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path


TABLES = {
    "gc_benchmark": {
        "NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_KERNEL", "StringIds",
    },
    "isolated_sm_sweep": {
        "NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_RUNTIME",
        "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
    },
    "memory_contention_sm_sweep": {
        "NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_RUNTIME",
        "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
        "CUPTI_ACTIVITY_KIND_MEMCPY",
    },
    "random_offset_cpu": {
        "NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_RUNTIME",
        "CUPTI_ACTIVITY_KIND_GRAPH_TRACE", "StringIds",
    },
    "submitted_final_partition": {"NVTX_EVENTS"},
    "revised_final_partition": {"NVTX_EVENTS"},
}

NVTX_WHERE = {
    "gc_benchmark": "text LIKE 'tick codelet:%' OR text LIKE '%::launch'",
    "isolated_sm_sweep": "text LIKE 'tick codelet:%'",
    "memory_contention_sm_sweep": (
        "text LIKE 'tick codelet:%' OR text LIKE 'memory_hammer:%' "
        "OR text IN ('app_context_sync:target','app_stream_sync:holoviz')"
    ),
    "random_offset_cpu": (
        "text LIKE 'random_offset.%' OR text LIKE 'tick codelet:%'"
    ),
    "submitted_final_partition": (
        "text IN ('tick codelet: replayer','tick codelet: holoviz')"
    ),
    "revised_final_partition": (
        "text IN ('tick codelet: replayer','tick codelet: holoviz')"
    ),
}

TABLE_ORDER = (
    "StringIds", "NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_RUNTIME",
    "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
    "CUPTI_ACTIVITY_KIND_MEMCPY",
)


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def table_filter(family: str, table: str) -> str | None:
    if table == "NVTX_EVENTS":
        return NVTX_WHERE[family]
    if family == "isolated_sm_sweep" and table == "CUPTI_ACTIVITY_KIND_RUNTIME":
        return (
            "globalTid IN (SELECT DISTINCT globalTid FROM src.NVTX_EVENTS "
            "WHERE text LIKE 'tick codelet:%') "
            "AND start >= (SELECT MIN(start) FROM src.NVTX_EVENTS "
            "WHERE text LIKE 'tick codelet:%') "
            "AND end <= (SELECT MAX(end) FROM src.NVTX_EVENTS "
            "WHERE text LIKE 'tick codelet:%') "
            "AND correlationId IN (SELECT correlationId "
            "FROM src.CUPTI_ACTIVITY_KIND_KERNEL)"
        )
    if family == "isolated_sm_sweep" and table == "CUPTI_ACTIVITY_KIND_KERNEL":
        return (
            "correlationId IN (SELECT correlationId "
            "FROM main.CUPTI_ACTIVITY_KIND_RUNTIME)"
        )
    if family == "random_offset_cpu" and table == "CUPTI_ACTIVITY_KIND_RUNTIME":
        return (
            "start >= (SELECT MIN(start) FROM src.NVTX_EVENTS "
            "WHERE text LIKE 'random_offset.barrier_release%') "
            "AND start <= (SELECT MAX(end) FROM src.NVTX_EVENTS "
            "WHERE text LIKE 'random_offset.compute%')"
        )
    if (family == "memory_contention_sm_sweep"
            and table == "CUPTI_ACTIVITY_KIND_RUNTIME"):
        return (
            "correlationId IN (SELECT correlationId "
            "FROM src.CUPTI_ACTIVITY_KIND_KERNEL) "
            "OR correlationId IN (SELECT correlationId "
            "FROM src.CUPTI_ACTIVITY_KIND_GRAPH_TRACE) "
            "OR correlationId IN (SELECT correlationId "
            "FROM src.CUPTI_ACTIVITY_KIND_MEMCPY) "
            "OR nameId IN (SELECT id FROM src.StringIds "
            "WHERE value LIKE 'cudaDeviceSynchronize%')"
        )
    return None


def compact_one(source: Path, output: Path, family: str) -> dict:
    started = time.time()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    source_uri = f"file:{source.resolve()}?mode=ro&immutable=1"
    connection = sqlite3.connect(output)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute("PRAGMA locking_mode=EXCLUSIVE")
        connection.execute("ATTACH DATABASE ? AS src", (source_uri,))
        source_check = connection.execute("PRAGMA src.quick_check").fetchone()[0]
        if source_check != "ok":
            raise RuntimeError(f"source quick_check failed: {source_check}")

        available = {
            row[0] for row in connection.execute(
                "SELECT name FROM src.sqlite_master WHERE type='table'"
            )
        }
        missing = TABLES[family] - available
        if missing:
            raise RuntimeError(f"missing required tables: {sorted(missing)}")

        rows = {}
        for table in TABLE_ORDER:
            if table not in TABLES[family]:
                continue
            schema = connection.execute(
                "SELECT sql FROM src.sqlite_master WHERE type='table' AND name=?",
                (table,),
            ).fetchone()[0]
            connection.execute(schema)
            where = table_filter(family, table)
            query = (
                f"INSERT INTO main.{quote(table)} SELECT * FROM src.{quote(table)}"
                + (f" WHERE {where}" if where else "")
            )
            connection.execute(query)
            source_rows = connection.execute(
                f"SELECT COUNT(*) FROM src.{quote(table)}"
            ).fetchone()[0]
            compact_rows = connection.execute(
                f"SELECT COUNT(*) FROM main.{quote(table)}"
            ).fetchone()[0]
            rows[table] = {"source": source_rows, "compact": compact_rows}
        connection.commit()
        connection.execute("DETACH DATABASE src")
        compact_check = connection.execute("PRAGMA quick_check").fetchone()[0]
        if compact_check != "ok":
            raise RuntimeError(f"compact quick_check failed: {compact_check}")
    except Exception:
        connection.close()
        output.unlink(missing_ok=True)
        raise
    finally:
        try:
            connection.close()
        except Exception:
            pass

    os.chmod(output, 0o444)
    return {
        "family": family,
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "source_sha256": sha256(source),
        "compact": str(output),
        "compact_bytes": output.stat().st_size,
        "compact_sha256": sha256(output),
        "tables": rows,
        "elapsed_seconds": round(time.time() - started, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=sorted(TABLES))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()

    receipt = compact_one(args.source, args.output, args.family)
    receipt_path = args.receipt or args.output.with_suffix(".compact-receipt.json")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
