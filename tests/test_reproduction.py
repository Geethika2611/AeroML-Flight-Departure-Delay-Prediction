"""The fresh-reproduction clean step removes every generated result (incl. the test lock) and nothing else."""
from src.utils.config import PROJECT_ROOT

from scripts.clean_outputs import KEEP, targets


def _rel(paths):
    return {p.relative_to(PROJECT_ROOT).as_posix() for p in paths}


def test_clean_removes_generated_results_and_lock():
    t = _rel(targets())
    for must in ("outputs/tables/benchmark_summary.csv", "outputs/tables/test_final_model.json",
                 "outputs/experiments/selected_model.json", "outputs/experiments/FINAL_TEST_DONE",
                 "reports/final_report.pdf"):
        if (PROJECT_ROOT / must).exists():
            assert must in t, f"{must} would survive a fresh reproduction"


def test_clean_keeps_code_docs_raw_data_and_history():
    t = _rel(targets())
    assert not any(p.endswith(".py") or p.endswith("README.md") for p in t)
    assert not any(p.startswith(("data/raw/", "src/", "scripts/", "tests/", "config/", "docs/")) for p in t)
    assert not (t & KEEP)
