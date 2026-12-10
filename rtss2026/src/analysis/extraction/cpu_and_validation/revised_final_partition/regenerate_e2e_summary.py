#!/usr/bin/env python3
"""Regenerate RTA-selected GC validation from raw SQLite."""

from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))
from e2e_summary import cli  # noqa: E402


EXPECTED = {
    "paper_event_pGC_memory_contention": (1, 2, 3),
}
MANIFEST = Path(__file__).resolve().parent / "manifests/raw_profiles.json"


if __name__ == "__main__":
    raise SystemExit(cli(EXPECTED, "rta_selected_gc_e2e_summary.csv", MANIFEST))
