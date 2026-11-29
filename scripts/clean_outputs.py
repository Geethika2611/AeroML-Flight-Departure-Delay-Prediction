"""Delete every generated artefact so that a reproduction starts from nothing.

The repository ships the original results (tables, figures, report, notebooks) so that readers can
inspect them without hours of computation. An *independent reproduction* must not reuse them; this
script removes them, including the final-test lock file.

Removing the lock is legitimate here. The lock protects the test period from repeated use *within
one line of development*. A clean reproduction re-executes the whole protocol in order (tuning ->
benchmark -> model + threshold selection -> one final test), so the test set is still used exactly once
per reproduction.

The committed originals stay in git and are the reference for ``scripts/compare_with_reference.py``.

Usage::

    python -m scripts.clean_outputs --dry-run   # list what would be deleted
    python -m scripts.clean_outputs --yes       # delete
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.utils.config import PROJECT_ROOT

# Generated artefacts (globs relative to the project root).
GENERATED = [
    "outputs/tables/*",
    "outputs/figures/*",
    "outputs/models/*",
    "outputs/experiments/*.json",
    "outputs/experiments/*.csv",
    "outputs/experiments/runs.jsonl",
    "outputs/experiments/FINAL_TEST_DONE",
    "outputs/experiments/predictions/*",
    "reports/final_report.pdf",
    "reports/final_report.md",
    "notebooks/*.ipynb",
    "data/processed/*.parquet",
    "data/processed/*.csv",
]

# Kept on purpose: documented history of this project, not reproducible outputs.
KEEP = {
    "outputs/experiments/selected_model_v1_superseded.json",
    "outputs/logs/final_test_attempt1_crashed.log",
}


def targets() -> list[Path]:
    files = set()
    for pattern in GENERATED:
        files.update(p for p in PROJECT_ROOT.glob(pattern) if p.is_file())
    return sorted(f for f in files if f.relative_to(PROJECT_ROOT).as_posix() not in KEEP)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--yes", action="store_true", help="really delete")
    args = ap.parse_args()
    files = targets()
    for f in files:
        print(("would delete  " if args.dry_run else "deleting  ") + f.relative_to(PROJECT_ROOT).as_posix())
        if args.yes:
            f.unlink()
    if args.yes:   # marker used by compare_with_reference.py to prove results were recomputed
        from datetime import datetime, timezone

        marker = PROJECT_ROOT / "outputs" / "reproduction_started.txt"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(datetime.now(timezone.utc).isoformat())
    print(f"{len(files)} generated files {'would be ' if args.dry_run else ''}removed. Raw downloads in data/raw are kept "
          "(delete them too for a fully independent run).")


if __name__ == "__main__":
    main()
