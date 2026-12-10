#!/usr/bin/env python3
"""Regenerate no-GC validation, with legacy saved-data compatibility."""

from pathlib import Path
import json
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))
from e2e_summary import cli  # noqa: E402


LEGACY_SAVED_EXPECTED = {
    "paper_event_nGC": (1, 2, 3),
    "paper_event_pGC_handpicked": (1, 2, 3),
    "paper_event_pGC_alg_v2": (1, 2, 3),
}
CAPTURED_EXPECTED = {"paper_event_nGC": (1, 2, 3)}
MANIFEST = Path(__file__).resolve().parent / "manifests/raw_profiles.json"


if __name__ == "__main__":
    if "--captured" in sys.argv[1:]:
        expected = CAPTURED_EXPECTED
    else:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        names = {item["path"] for item in manifest.get("files", [])}
        expected = (
            LEGACY_SAVED_EXPECTED
            if any("pGC_alg_v2" in name or "pGC_handpicked" in name for name in names)
            else CAPTURED_EXPECTED
        )
    raise SystemExit(cli(expected, "no_gc_e2e_summary.csv", MANIFEST))
